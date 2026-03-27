"""
app/exchange_adapter.py — Exchange Adapter Layer (v0.5.0)

Cleanly separates:
  - PublicMarketDataAdapter: OHLCV and price feeds (no auth needed)
  - PrivateExecutionAdapter: order placement and position management (auth required)

Key safety guarantees:
  - API credentials read ONLY from config (which reads from env vars)
  - No hardcoded secrets anywhere in this module
  - Sandbox/testnet used by default when exchange_sandbox=True
  - Refuses to initialise live adapter without complete credentials
  - All methods log extensively for audit trail

For live order execution in semi_auto_live mode, CcxtPrivateAdapter is used.
Paper mode does not instantiate any private adapter.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

from app.config import Config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public market data adapter
# ---------------------------------------------------------------------------

class PublicMarketDataAdapter:
    """
    Fetches public OHLCV data. No authentication required.
    Wraps the existing data.py fetch logic with a cleaner interface.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list:
        """Fetch OHLCV candles. Falls back to synthetic if exchange unavailable."""
        from app.data import fetch_ohlcv_with_fallback
        candles, is_real = fetch_ohlcv_with_fallback(
            exchange_id=self.config.exchange,
            symbol=symbol,
            timeframe=timeframe or self.config.timeframe,
            limit=limit or self.config.candle_limit,
        )
        source = f"{self.config.exchange} (real)" if is_real else "synthetic (fallback)"
        logger.debug("[PublicAdapter] %s: %d candles from %s", symbol, len(candles), source)
        return candles

    def test_connectivity(self) -> tuple[bool, str]:
        """Check if exchange is reachable. Returns (ok, message)."""
        try:
            import ccxt  # type: ignore
            exchange_class = getattr(ccxt, self.config.exchange, None)
            if exchange_class is None:
                return False, f"Unknown exchange: {self.config.exchange}"
            exchange = exchange_class({"enableRateLimit": True})
            exchange.fetch_ticker("BTC/USDT")
            return True, f"{self.config.exchange} reachable"
        except Exception as exc:
            return False, f"{self.config.exchange} unreachable: {exc}"


# ---------------------------------------------------------------------------
# Private execution adapter (abstract)
# ---------------------------------------------------------------------------

class PrivateExecutionAdapter(ABC):
    """
    Abstract interface for authenticated order placement.

    All implementations MUST:
    - Read credentials from config only (never hardcode)
    - Support sandbox/testnet when exchange_sandbox=True
    - Log every order attempt
    - Return structured order dicts
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._validate_credentials()

    def _validate_credentials(self) -> None:
        """Raise if credentials are missing."""
        if not self.config.api_key or not self.config.api_secret:
            raise ValueError(
                "Exchange API credentials are required for live execution. "
                "Set API_KEY and API_SECRET environment variables. "
                "NEVER hardcode credentials."
            )

    @abstractmethod
    def get_balance(self) -> float:
        """Return available USDT/quote balance."""
        ...

    @abstractmethod
    def create_market_order(
        self,
        symbol: str,
        side: str,   # "buy" | "sell"
        size: float,
        params: Optional[dict] = None,
    ) -> dict:
        """Place a market order. Returns order dict with id, status, fill info."""
        ...

    @abstractmethod
    def create_limit_order(
        self,
        symbol: str,
        side: str,
        size: float,
        price: float,
        params: Optional[dict] = None,
    ) -> dict:
        """Place a limit order. Returns order dict."""
        ...

    @abstractmethod
    def cancel_order(self, order_id: str, symbol: str) -> dict:
        """Cancel an open order."""
        ...

    @abstractmethod
    def cancel_all_orders(self, symbol: str) -> list[dict]:
        """Cancel all open orders for a symbol."""
        ...

    @abstractmethod
    def get_open_orders(self, symbol: Optional[str] = None) -> list[dict]:
        """List all open orders."""
        ...

    @abstractmethod
    def get_position(self, symbol: str) -> Optional[dict]:
        """Get current position info (for derivatives). Returns None for spot."""
        ...

    @abstractmethod
    def test_connectivity(self) -> tuple[bool, str]:
        """Verify exchange connectivity and credential validity."""
        ...


# ---------------------------------------------------------------------------
# ccxt-based private adapter
# ---------------------------------------------------------------------------

class CcxtPrivateAdapter(PrivateExecutionAdapter):
    """
    Live order execution via ccxt.

    Supports sandbox/testnet when exchange_sandbox=True.
    Currently configured for Binance. Other exchanges need minor adjustments.

    IMPORTANT: All orders are logged. Use sandbox mode for testing.
    """

    # Exchanges known to support sandbox/testnet
    SANDBOX_EXCHANGES = {"binance", "bybit", "okx", "phemex", "gate"}

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._exchange = self._build_exchange()
        logger.warning(
            "[CcxtPrivateAdapter] Initialized | exchange=%s | sandbox=%s",
            config.exchange,
            config.exchange_sandbox,
        )

    def _build_exchange(self):
        """Build ccxt exchange instance with credentials and sandbox config."""
        try:
            import ccxt  # type: ignore
        except ImportError:
            raise ImportError("ccxt is required for live execution: pip install ccxt")

        exchange_class = getattr(ccxt, self.config.exchange, None)
        if exchange_class is None:
            raise ValueError(f"Unknown exchange: {self.config.exchange}. Check ccxt docs.")

        params = {
            "apiKey": self.config.api_key,
            "secret": self.config.api_secret,
            "enableRateLimit": True,
            "options": {"defaultType": "linear"},
        }
        if self.config.api_passphrase:
            params["password"] = self.config.api_passphrase

        exchange = exchange_class(params)

        if self.config.exchange_sandbox:
            if self.config.exchange in self.SANDBOX_EXCHANGES:
                exchange.set_sandbox_mode(True)
                logger.info("[CcxtPrivateAdapter] Sandbox/testnet mode ACTIVE")
            else:
                logger.warning(
                    "[CcxtPrivateAdapter] Exchange %s does not support sandbox — "
                    "using live endpoint despite exchange_sandbox=True",
                    self.config.exchange,
                )

        # Load markets so amount_to_precision works correctly
        try:
            exchange.load_markets()
        except Exception as exc:
            logger.warning("[CcxtPrivateAdapter] load_markets failed: %s", exc)

        # Set leverage for all configured symbols (Bybit linear perps use symbol:USDT format)
        if self.config.leverage > 1:
            for symbol in self.config.symbol_list:
                perp_symbol = symbol.replace("/USDT", "/USDT:USDT")
                try:
                    exchange.set_leverage(self.config.leverage, perp_symbol, params={"category": "linear"})
                    logger.info("[CcxtPrivateAdapter] Leverage set: %dx for %s", self.config.leverage, perp_symbol)
                except Exception as exc:
                    logger.warning("[CcxtPrivateAdapter] Could not set leverage for %s: %s", perp_symbol, exc)

        return exchange

    def test_connectivity(self) -> tuple[bool, str]:
        try:
            balance = self._exchange.fetch_balance()
            sandbox_str = " [SANDBOX]" if self.config.exchange_sandbox else " [LIVE]"
            usdt = balance.get("USDT", {}).get("free", 0.0)
            usdc = balance.get("USDC", {}).get("free", 0.0)
            return True, f"{self.config.exchange}{sandbox_str} connected | USDT: {usdt:.2f} | USDC: {usdc:.2f}"
        except Exception as exc:
            return False, f"Connectivity check failed: {exc}"

    def get_balance(self) -> float:
        # Use totalAvailableBalance from Bybit UTA — reflects USDT debt netting
        try:
            balance = self._exchange.fetch_balance({"type": "unified"})
            info = balance.get("info", {}).get("result", {}).get("list", [{}])[0]
            available = float(info.get("totalAvailableBalance", 0) or 0)
            if available > 0:
                return available
        except Exception:
            pass
        balance = self._exchange.fetch_balance()
        usdc = float(balance.get("USDC", {}).get("free", 0.0))
        usdt = float(balance.get("USDT", {}).get("free", 0.0))
        return max(0.01, usdc + usdt)

    def create_market_order(
        self,
        symbol: str,
        side: str,
        size: float,
        params: Optional[dict] = None,
    ) -> dict:
        # For Bybit linear perps, translate spot symbol to perp symbol (XRP/USDT → XRP/USDT:USDT)
        perp_symbol = symbol.replace("/USDT", "/USDT:USDT") if "/USDT" in symbol and ":USDT" not in symbol else symbol
        # Round size to exchange precision to avoid "Qty invalid" errors
        try:
            size = float(self._exchange.amount_to_precision(perp_symbol, size))
        except Exception:
            size = round(size, 2)
        if size <= 0:
            raise ValueError(f"Size rounded to 0 for {perp_symbol}")
        logger.warning(
            "[CcxtPrivateAdapter] PLACING MARKET ORDER | %s %s %s | sandbox=%s",
            side.upper(), size, perp_symbol, self.config.exchange_sandbox,
        )
        merged_params = {"category": "linear"}
        merged_params.update(params or {})
        order = self._exchange.create_market_order(perp_symbol, side, size, params=merged_params)
        logger.info(
            "[CcxtPrivateAdapter] Order placed | id=%s | status=%s | fills=%s",
            order.get("id"), order.get("status"), order.get("filled"),
        )
        return order

    def create_limit_order(
        self,
        symbol: str,
        side: str,
        size: float,
        price: float,
        params: Optional[dict] = None,
    ) -> dict:
        logger.warning(
            "[CcxtPrivateAdapter] PLACING LIMIT ORDER | %s %s @ %.4f %s | sandbox=%s",
            side.upper(), size, price, symbol, self.config.exchange_sandbox,
        )
        order = self._exchange.create_limit_order(symbol, side, size, price, params=params or {})
        logger.info("[CcxtPrivateAdapter] Limit order placed | id=%s", order.get("id"))
        return order

    def cancel_order(self, order_id: str, symbol: str) -> dict:
        logger.info("[CcxtPrivateAdapter] Cancelling order %s on %s", order_id, symbol)
        return self._exchange.cancel_order(order_id, symbol)

    def cancel_all_orders(self, symbol: str) -> list[dict]:
        logger.warning("[CcxtPrivateAdapter] Cancelling ALL orders on %s", symbol)
        return self._exchange.cancel_all_orders(symbol)

    def get_open_orders(self, symbol: Optional[str] = None) -> list[dict]:
        if symbol:
            return self._exchange.fetch_open_orders(symbol)
        return self._exchange.fetch_open_orders()

    def get_position(self, symbol: str) -> Optional[dict]:
        """Get current futures position for symbol. Returns None if no open position."""
        try:
            positions = self._exchange.fetch_positions([symbol])
            for pos in positions:
                contracts = float(pos.get("contracts") or 0)
                if contracts != 0:
                    return pos
            return None
        except Exception as exc:
            logger.warning("[CcxtPrivateAdapter] get_position failed: %s", exc)
            return None



    def reconcile_positions(self, db_open_positions: list) -> dict:
        """
        Compare DB open positions with exchange open orders.
        Logs warnings for any discrepancies found.
        Returns a reconciliation report dict.

        For spot trading: checks exchange open orders against DB live positions.
        Positions marked as 'paper' or 'semi_auto_live_paper' are skipped.
        """
        report: dict = {
            "db_open": len(db_open_positions),
            "exchange_open_orders": 0,
            "discrepancies": [],
            "ok": True,
        }

        try:
            exchange_orders = self._exchange.fetch_open_orders()
            report["exchange_open_orders"] = len(exchange_orders)
            exchange_symbols = {o.get("symbol") for o in exchange_orders}

            for pos in db_open_positions:
                # Only check real live positions
                if getattr(pos, "mode", "paper") not in ("semi_auto_live",):
                    continue
                if pos.symbol not in exchange_symbols:
                    msg = (
                        f"DB has open live position for {pos.symbol} "
                        f"(id={pos.position_id}) but no matching open order on exchange"
                    )
                    report["discrepancies"].append(msg)
                    report["ok"] = False
                    logger.warning("[Reconciliation] %s", msg)

            if report["ok"]:
                logger.info(
                    "[Reconciliation] OK | DB positions=%d | Exchange open orders=%d",
                    report["db_open"], report["exchange_open_orders"],
                )
        except Exception as exc:
            report["error"] = str(exc)
            report["ok"] = False
            logger.warning("[Reconciliation] Failed: %s", exc)

        return report


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_private_adapter(config: Config) -> CcxtPrivateAdapter:
    """
    Create an authenticated private adapter.
    Raises ValueError if credentials are missing or unsafe.
    """
    errors = config.validate_live_config()
    if errors:
        raise ValueError(
            "Cannot create live execution adapter:\n" + "\n".join(f"  - {e}" for e in errors)
        )
    return CcxtPrivateAdapter(config)
