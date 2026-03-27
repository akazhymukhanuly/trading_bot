"""
app/options.py — Bybit Crypto Options Module (v0.3.0)

Independent options scanner — runs separately from spot strategies.

Signals for option buys:
  - RSI < 28 (extreme oversold) → Call (bounce)
  - RSI > 72 (extreme overbought) → Put (pullback)
  - Bullish trend + RSI 40-55 (trend pullback) → Call
  - Bearish trend + RSI 45-60 (bounce in trend) → Put
  - Sideways: price at lower BB → Call
  - Sideways: price at upper BB → Put

Exchange-truthfulness guarantees (v0.3.0):
  - Telegram alerts are NEVER sent before the exchange has responded.
  - States: signal_found → candidate_prepared → order_submitted →
            order_accepted | order_rejected | order_error
  - "✅ Order accepted" only fires after Bybit confirms the order.
  - "❌ Order failed" fires with the parsed rejection reason.
  - In paper mode: signal noted as analysis-only, no real execution attempted.

Balance-aware sizing:
  - Never spend more than options_max_premium_pct (default 5%) of USDC balance.
  - If budget < Bybit minimum ($5), the trade is blocked and a clear alert fires.
  - Required minimum USDC: Bybit_min / max_premium_pct (e.g. $5 / 0.05 = $100).

Anti-overtrading:
  - Per-underlying cooldown (default 4 hours)
  - Max concurrent open option positions
  - Balance check before any exchange call
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_STATE_FILE = Path("data/options_state.json")

# Bybit minimum option order cost (USDC)
BYBIT_MIN_COST = 5.0


# ---------------------------------------------------------------------------
# Trade state constants
# ---------------------------------------------------------------------------

class OptionsTradeState:
    """Explicit states for the options execution pipeline."""
    SKIPPED            = "skipped"           # no signal or cooldown
    SIGNAL_FOUND       = "signal_found"      # signal detected, not yet executed
    CANDIDATE_PREPARED = "candidate_prepared" # contract selected, size computed
    PAPER_MODE         = "paper_mode"        # paper/simulation — no real order
    BALANCE_TOO_LOW    = "balance_too_low"   # insufficient USDC
    NO_CONTRACT        = "no_contract"       # no valid contract found
    ORDER_SUBMITTED    = "order_submitted"   # request sent to exchange
    ORDER_ACCEPTED     = "order_accepted"    # exchange confirmed fill
    ORDER_REJECTED     = "order_rejected"    # exchange rejected the order
    ORDER_ERROR        = "order_error"       # exception placing order


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class OptionContract:
    symbol: str
    underlying: str
    option_type: str      # call | put
    strike: float
    expiry: datetime
    bid: float = 0.0
    ask: float = 0.0
    mark_price: float = 0.0
    open_interest: float = 0.0
    current_spot: float = 0.0

    @property
    def mid_price(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2
        return self.mark_price

    @property
    def days_to_expiry(self) -> float:
        return max(0.0, (self.expiry - datetime.utcnow()).total_seconds() / 86400)

    @property
    def moneyness(self) -> str:
        if self.current_spot <= 0:
            return "?"
        pct = (self.strike - self.current_spot) / self.current_spot * 100
        if abs(pct) < 1:
            return "ATM"
        if self.option_type == "call":
            return f"OTM+{pct:.1f}%" if pct > 0 else f"ITM{pct:.1f}%"
        else:
            return f"OTM{pct:.1f}%" if pct < 0 else f"ITM+{pct:.1f}%"

    def summary(self) -> str:
        return (
            f"{self.symbol} | {self.moneyness} | "
            f"Strike={self.strike:,.0f} | DTE={self.days_to_expiry:.0f}d | "
            f"Mark={self.mark_price:.4f} | Bid={self.bid:.4f} Ask={self.ask:.4f}"
        )


@dataclass
class OptionSignal:
    underlying: str
    option_type: str     # call | put
    reason: str
    rsi: float
    regime: str
    confidence: float = 1.0


@dataclass
class OptionsResult:
    found: bool = False
    signal: Optional[OptionSignal] = None
    contract: Optional[OptionContract] = None
    order: Optional[dict] = None
    error: str = ""
    skipped_reason: str = ""
    # Explicit trade state for operator visibility
    trade_state: str = OptionsTradeState.SKIPPED
    # Human-readable parsed exchange rejection reason
    exchange_rejection_reason: str = ""


# ---------------------------------------------------------------------------
# State management (cooldown)
# ---------------------------------------------------------------------------

def _load_state() -> dict:
    try:
        if _STATE_FILE.exists():
            return json.loads(_STATE_FILE.read_text())
    except Exception:
        pass
    return {}


def _save_state(state: dict) -> None:
    try:
        _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _STATE_FILE.write_text(json.dumps(state, indent=2))
    except Exception as exc:
        logger.warning("[Options] Could not save state: %s", exc)


def _is_on_cooldown(underlying: str, cooldown_hours: float) -> tuple[bool, str]:
    state = _load_state()
    key = f"last_trade_{underlying}"
    last_ts = state.get(key)
    if not last_ts:
        return False, ""
    last_dt = datetime.fromisoformat(last_ts)
    wait_until = last_dt + timedelta(hours=cooldown_hours)
    if datetime.utcnow() < wait_until:
        remaining = (wait_until - datetime.utcnow()).total_seconds() / 60
        return True, f"Cooldown: next trade in {remaining:.0f} min"
    return False, ""


def _record_trade(underlying: str) -> None:
    state = _load_state()
    state[f"last_trade_{underlying}"] = datetime.utcnow().isoformat()
    _save_state(state)


# ---------------------------------------------------------------------------
# Signal detection (independent from spot strategies)
# ---------------------------------------------------------------------------

def _compute_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [d if d > 0 else 0.0 for d in deltas]
    losses = [-d if d < 0 else 0.0 for d in deltas]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    return 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))


def _compute_bb(closes: list[float], period: int = 20, std_mult: float = 2.0) -> tuple[float, float, float]:
    """Returns (lower, mid, upper)."""
    window = closes[-period:]
    mid = sum(window) / len(window)
    variance = sum((x - mid) ** 2 for x in window) / len(window)
    std = variance ** 0.5
    return mid - std_mult * std, mid, mid + std_mult * std


def _compute_ema(closes: list[float], period: int) -> float:
    if len(closes) < period:
        return closes[-1]
    k = 2.0 / (period + 1)
    ema = sum(closes[:period]) / period
    for p in closes[period:]:
        ema = p * k + ema * (1 - k)
    return ema


def detect_options_signal(closes: list[float]) -> Optional[OptionSignal]:
    """
    Analyze price action and return an options signal.
    Independent from main spot strategies.
    """
    if len(closes) < 30:
        return None

    rsi = _compute_rsi(closes, 14)
    bb_lower, bb_mid, bb_upper = _compute_bb(closes, 20)
    ema_fast = _compute_ema(closes, 9)
    ema_slow = _compute_ema(closes, 21)
    price = closes[-1]

    if ema_fast > ema_slow * 1.001:
        regime = "bullish"
    elif ema_fast < ema_slow * 0.999:
        regime = "bearish"
    else:
        regime = "neutral"

    bb_range = bb_upper - bb_lower
    bb_pos = (price - bb_lower) / bb_range if bb_range > 0 else 0.5

    # 1. Extreme oversold → Call (bounce)
    if rsi < 25:
        return OptionSignal(
            underlying="",
            option_type="call",
            reason=f"RSI={rsi:.1f} extreme oversold, expect bounce",
            rsi=rsi,
            regime=regime,
            confidence=0.85,
        )

    # 2. Extreme overbought → Put (pullback)
    if rsi > 75:
        return OptionSignal(
            underlying="",
            option_type="put",
            reason=f"RSI={rsi:.1f} extreme overbought, expect pullback",
            rsi=rsi,
            regime=regime,
            confidence=0.85,
        )

    # 3. Bullish trend + EMA pullback → Call (trend continuation)
    if regime == "bullish" and 38 <= rsi <= 52 and bb_pos < 0.45:
        return OptionSignal(
            underlying="",
            option_type="call",
            reason=f"Bullish trend + pullback (RSI={rsi:.1f}, BB pos={bb_pos:.2f}) → Call",
            rsi=rsi,
            regime=regime,
            confidence=0.75,
        )

    # 4. Bearish trend + EMA bounce → Put (trend continuation)
    if regime == "bearish" and 48 <= rsi <= 62 and bb_pos > 0.55:
        return OptionSignal(
            underlying="",
            option_type="put",
            reason=f"Bearish trend + bounce (RSI={rsi:.1f}, BB pos={bb_pos:.2f}) → Put",
            rsi=rsi,
            regime=regime,
            confidence=0.75,
        )

    # 5. Sideways: price at lower BB → Call
    if regime == "neutral" and bb_pos <= 0.08 and 30 <= rsi <= 45:
        return OptionSignal(
            underlying="",
            option_type="call",
            reason=f"Range + lower BB touch (RSI={rsi:.1f}, BB pos={bb_pos:.2f}) → Call",
            rsi=rsi,
            regime=regime,
            confidence=0.65,
        )

    # 6. Sideways: price at upper BB → Put
    if regime == "neutral" and bb_pos >= 0.92 and 55 <= rsi <= 70:
        return OptionSignal(
            underlying="",
            option_type="put",
            reason=f"Range + upper BB touch (RSI={rsi:.1f}, BB pos={bb_pos:.2f}) → Put",
            rsi=rsi,
            regime=regime,
            confidence=0.65,
        )

    return None


# ---------------------------------------------------------------------------
# Exchange error parsing
# ---------------------------------------------------------------------------

def _parse_exchange_error(exc: Exception) -> str:
    """
    Extract a human-readable rejection reason from a ccxt exception.
    Used to surface the specific exchange constraint that caused the failure.
    """
    msg = str(exc).lower()
    if "minimum" in msg or ("min" in msg and ("qty" in msg or "size" in msg or "amount" in msg or "notional" in msg)):
        return f"Below exchange minimum size/notional — {str(exc)[:120]}"
    if "insufficient" in msg and ("balance" in msg or "margin" in msg or "fund" in msg):
        return f"Insufficient balance/margin — {str(exc)[:120]}"
    if "invalid" in msg and ("symbol" in msg or "instrument" in msg or "contract" in msg):
        return f"Invalid symbol/instrument (may have expired) — {str(exc)[:120]}"
    if "not found" in msg or "does not exist" in msg or "no market" in msg:
        return f"Instrument not found (expired or delisted) — {str(exc)[:120]}"
    if "permission" in msg or "not authorized" in msg or "forbidden" in msg or "api key" in msg:
        return f"API permission denied — {str(exc)[:120]}"
    if "rate limit" in msg or "too many request" in msg:
        return f"Rate limit — {str(exc)[:120]}"
    if "timeout" in msg or "timed out" in msg or "connection" in msg:
        return f"Network timeout/connection error — {str(exc)[:120]}"
    if "reject" in msg or "cancel" in msg:
        return f"Order rejected by exchange — {str(exc)[:120]}"
    if "option" in msg and ("not" in msg or "unavail" in msg):
        return f"Options not available/enabled on this account — {str(exc)[:120]}"
    return str(exc)[:200]


# ---------------------------------------------------------------------------
# Bybit Options Scanner
# ---------------------------------------------------------------------------

class BybitOptionsScanner:
    MIN_SIZE = {"BTC": 0.01, "ETH": 0.1, "SOL": 1.0}

    def __init__(self, api_key: str, api_secret: str) -> None:
        try:
            import ccxt  # type: ignore
        except ImportError:
            raise ImportError("ccxt required: pip install ccxt")

        self._exchange = ccxt.bybit({
            "apiKey": api_key,
            "secret": api_secret,
            "enableRateLimit": True,
            "options": {"defaultType": "option"},
        })
        self._spot = ccxt.bybit({"enableRateLimit": True})

    def get_spot_price(self, underlying: str) -> float:
        try:
            t = self._spot.fetch_ticker(f"{underlying}/USDT")
            return float(t.get("last") or t.get("close") or 0)
        except Exception as exc:
            logger.warning("[Options] Spot price %s unavailable: %s", underlying, exc)
            return 0.0

    def get_ohlcv_closes(self, underlying: str, timeframe: str = "1h", limit: int = 60) -> list[float]:
        try:
            data = self._spot.fetch_ohlcv(f"{underlying}/USDT", timeframe, limit=limit)
            return [float(c[4]) for c in data]
        except Exception as exc:
            logger.warning("[Options] OHLCV %s unavailable: %s", underlying, exc)
            return []

    def get_usdc_balance(self) -> float:
        try:
            b = self._exchange.fetch_balance()
            return float(b.get("USDC", {}).get("free", 0))
        except Exception as exc:
            logger.warning("[Options] Balance unavailable: %s", exc)
            return 0.0

    def count_open_positions(self) -> int:
        try:
            positions = self._exchange.fetch_positions(params={"type": "option"})
            return sum(1 for p in positions if abs(float(p.get("contracts", 0) or 0)) > 0)
        except Exception:
            return 0

    def find_best_contract(
        self,
        underlying: str,
        option_type: str,
        min_dte: int = 3,
        max_dte: int = 30,
        otm_pct: float = 0.02,
    ) -> Optional[OptionContract]:
        spot = self.get_spot_price(underlying)
        if spot <= 0:
            return None

        target_strike = spot * (1 + otm_pct) if option_type == "call" else spot * (1 - otm_pct)

        try:
            markets = self._exchange.fetch_markets({"type": "option"})
        except Exception as exc:
            logger.error("[Options] Markets unavailable: %s", exc)
            return None

        now = datetime.utcnow()
        candidates: list[OptionContract] = []

        for m in markets:
            try:
                if m.get("base", "").upper() != underlying.upper():
                    continue

                opt_type = m.get("optionType", "").lower()
                if not opt_type:
                    sym = m.get("symbol", "")
                    opt_type = "call" if sym.endswith("-C") else "put" if sym.endswith("-P") else ""
                if opt_type != option_type:
                    continue

                expiry_ts = (
                    m.get("expiry")
                    or m.get("info", {}).get("deliveryTime")
                    or m.get("info", {}).get("expiry")
                )
                if not expiry_ts:
                    continue

                if isinstance(expiry_ts, str):
                    expiry_dt = datetime.fromisoformat(expiry_ts.replace("Z", "")).replace(tzinfo=None)
                else:
                    expiry_dt = datetime.utcfromtimestamp(int(expiry_ts) / 1000)

                dte = (expiry_dt - now).total_seconds() / 86400
                if not (min_dte <= dte <= max_dte):
                    continue

                strike = float(m.get("strike") or m.get("info", {}).get("strike", 0) or 0)
                if strike <= 0:
                    continue

                candidates.append(OptionContract(
                    symbol=m["symbol"],
                    underlying=underlying,
                    option_type=option_type,
                    strike=strike,
                    expiry=expiry_dt,
                    current_spot=spot,
                ))
            except Exception:
                continue

        if not candidates:
            logger.warning("[Options] No contracts for %s %s (DTE %d-%d)", underlying, option_type, min_dte, max_dte)
            return None

        # Nearest expiry first, then closest strike to target
        nearest_expiry = min(c.expiry for c in candidates)
        same_day_candidates = [c for c in candidates if c.expiry == nearest_expiry]
        best = min(same_day_candidates, key=lambda c: abs(c.strike - target_strike))

        try:
            t = self._exchange.fetch_ticker(best.symbol)
            best.bid = float(t.get("bid") or 0)
            best.ask = float(t.get("ask") or 0)
            best.mark_price = float(t.get("markPrice") or t.get("last") or t.get("close") or 0)
            best.open_interest = float(t.get("openInterest") or 0)
        except Exception as exc:
            logger.warning("[Options] Ticker %s unavailable: %s", best.symbol, exc)

        logger.info("[Options] Selected contract: %s", best.summary())
        return best

    def buy_option(self, contract: OptionContract, size: float) -> dict:
        logger.warning(
            "[Options] SUBMITTING BUY | %s | size=%s | mark=%.4f | spot=%.2f",
            contract.symbol, size, contract.mark_price, contract.current_spot,
        )
        order = self._exchange.create_market_buy_order(
            contract.symbol, size, params={"orderType": "Market"}
        )
        logger.info("[Options] Exchange response | id=%s | status=%s", order.get("id"), order.get("status"))

        # Bybit may return a rejected order without raising an exception.
        # Treat any non-open/filled status as a hard failure so callers never
        # mistake a rejection for a successful fill.
        status = str(order.get("status", "")).lower()
        if status in ("rejected", "canceled", "cancelled", "expired", "failed"):
            info = order.get("info", {})
            ret_code = info.get("retCode") or info.get("ret_code") or ""
            ret_msg = info.get("retMsg") or info.get("ret_msg") or ""
            raise Exception(
                f"Order rejected by exchange: status={order.get('status')}"
                + (f" retCode={ret_code}" if ret_code else "")
                + (f" retMsg={ret_msg}" if ret_msg else "")
            )

        return order


# ---------------------------------------------------------------------------
# Telegram notifications
# ---------------------------------------------------------------------------

def _send_telegram(
    config,
    underlying: str,
    signal: OptionSignal,
    contract: Optional[OptionContract],
    balance: float,
    state: str = OptionsTradeState.SIGNAL_FOUND,
    note: str = "",
    order_id: str = "",
) -> None:
    """
    Send options Telegram notification reflecting the ACTUAL trade state.

    This function must only be called AFTER the exchange has responded
    (for order_accepted / order_rejected / order_error states).
    It must never be called with state=order_accepted before the order attempt.

    States and their semantics:
      signal_found       — signal detected, no execution attempted yet
      paper_mode         — signal found, paper mode active, no real order
      balance_too_low    — signal found but USDC budget insufficient
      candidate_prepared — contract selected and sized, about to submit
      no_contract        — signal found but no valid contract in range
      order_accepted     — exchange confirmed order fill
      order_rejected     — exchange explicitly rejected the order
      order_error        — exception during order placement
    """
    if not config.has_telegram():
        return
    try:
        import requests  # type: ignore
        emoji = "📈" if signal.option_type == "call" else "📉"
        opt_label = "CALL ↑" if signal.option_type == "call" else "PUT ↓"

        state_display = {
            OptionsTradeState.SIGNAL_FOUND:       ("🔍", "Signal detected (no execution)"),
            OptionsTradeState.PAPER_MODE:         ("🔍", "Signal detected — paper mode, no real order placed"),
            OptionsTradeState.BALANCE_TOO_LOW:    ("⚠️", f"Balance too low — {note}"),
            OptionsTradeState.CANDIDATE_PREPARED: ("📋", "Candidate prepared, submitting to exchange…"),
            OptionsTradeState.NO_CONTRACT:        ("⚠️", f"No valid contract found — {note}"),
            OptionsTradeState.ORDER_ACCEPTED:     ("✅", f"Order accepted by Bybit{(' | ID: ' + order_id) if order_id else ''}"),
            OptionsTradeState.ORDER_REJECTED:     ("❌", f"Order rejected by exchange — {note}"),
            OptionsTradeState.ORDER_ERROR:        ("❌", f"Order error — {note}"),
        }
        state_emoji, status_text = state_display.get(state, ("ℹ️", note or state))

        contract_info = ""
        if contract:
            contract_info = (
                f"📌 Contract: <code>{contract.symbol}</code>\n"
                f"💰 Strike: ${contract.strike:,.0f} ({contract.moneyness})\n"
                f"📅 Expiry: {contract.expiry.strftime('%d %b %Y')} ({contract.days_to_expiry:.0f}d)\n"
                f"📊 Mark: {contract.mark_price:.4f} | Ask: {contract.ask:.4f}\n"
            )

        msg = (
            f"{emoji} <b>OPTIONS {underlying} {opt_label}</b>\n"
            f"━━━━━━━━━━━━━━━━\n"
            f"{contract_info}"
            f"🧠 Reason: {signal.reason}\n"
            f"📈 RSI: {signal.rsi:.1f} | Trend: {signal.regime}\n"
            f"🏦 USDC balance: {balance:.2f}\n"
            f"━━━━━━━━━━━━━━━━\n"
            f"Status: {state_emoji} {status_text}"
        )
        requests.post(
            f"https://api.telegram.org/bot{config.telegram_bot_token}/sendMessage",
            json={"chat_id": config.telegram_chat_id, "text": msg, "parse_mode": "HTML"},
            timeout=10,
        )
    except Exception as exc:
        logger.warning("[Options] Telegram send failed: %s", exc)


# ---------------------------------------------------------------------------
# Independent options cycle (main entry point)
# ---------------------------------------------------------------------------

def run_independent_options_cycle(config) -> list[OptionsResult]:
    """
    Independently scans configured underlyings for options signals.
    Called every main bot cycle.

    Exchange-truthfulness: no Telegram alert implies a trade until Bybit confirms.
    Paper mode: signals are noted for analysis but no real orders are placed.
    Balance-aware: will not attempt an order when budget < Bybit minimum.
    """
    if not config.options_enabled:
        return []

    # Determine trading mode safely (handles TradingMode enum or plain string)
    _mode_obj = getattr(config, "trading_mode", "paper")
    _mode_str = _mode_obj.value if hasattr(_mode_obj, "value") else str(_mode_obj)
    is_paper = _mode_str.lower() == "paper"
    has_creds = bool(getattr(config, "api_key", "") and getattr(config, "api_secret", ""))

    if is_paper and not has_creds:
        logger.info(
            "[Options] Paper mode without API credentials — options cycle skipped "
            "(no exchange connection available)"
        )
        return []

    underlyings = [u.strip().upper() for u in config.options_underlying.split(",")]
    results = []

    try:
        scanner = BybitOptionsScanner(config.api_key, config.api_secret)
    except Exception as exc:
        logger.error("[Options] Scanner init failed: %s", exc)
        return [OptionsResult(error=f"Scanner init failed: {exc}", trade_state=OptionsTradeState.ORDER_ERROR)]

    # Get balance and positions (failures return safe defaults, not hard errors)
    usdc_balance = scanner.get_usdc_balance()
    open_positions = scanner.count_open_positions()
    max_positions = getattr(config, "options_max_positions", 2)

    tf = getattr(config, "options_signal_timeframe", "1h")
    max_premium_pct = getattr(config, "options_max_premium_pct", 0.05)
    min_balance_for_options = BYBIT_MIN_COST / max_premium_pct

    logger.info(
        "[Options] Cycle | mode=%s | USDC=%.2f | min_needed=%.2f | "
        "positions=%d/%d | max_premium=%.0f%% | tf=%s",
        _mode_str, usdc_balance, min_balance_for_options,
        open_positions, max_positions, max_premium_pct * 100, tf,
    )

    if open_positions >= max_positions:
        logger.info("[Options] Position limit reached (%d), skipping", max_positions)
        return [OptionsResult(skipped_reason=f"Position limit {max_positions}", trade_state=OptionsTradeState.SKIPPED)]

    for underlying in underlyings:
        result = _scan_underlying(config, scanner, underlying, usdc_balance, is_paper)
        results.append(result)

    return results


def _scan_underlying(
    config,
    scanner: BybitOptionsScanner,
    underlying: str,
    usdc_balance: float,
    is_paper: bool,
) -> OptionsResult:
    """
    Full options pipeline for one underlying.

    Pipeline stages (in order):
      1. Cooldown check
      2. OHLCV fetch + signal detection
      3. Paper mode gate (analysis only)
      4. Balance checks (conservative max_premium_pct sizing)
      5. Contract selection
      6. Order size computation
      7. Order submission to exchange
      8. Telegram notification with ACTUAL result

    Telegram is ONLY sent AFTER the exchange responds (stages 3-7 gate it correctly).
    """
    # --- Stage 1: Cooldown ---
    cooldown_hours = getattr(config, "options_cooldown_hours", 4.0)
    on_cd, cd_msg = _is_on_cooldown(underlying, cooldown_hours)
    if on_cd:
        logger.info("[Options][%s] %s", underlying, cd_msg)
        return OptionsResult(skipped_reason=cd_msg, trade_state=OptionsTradeState.SKIPPED)

    # --- Stage 2: Signal detection ---
    tf = getattr(config, "options_signal_timeframe", "1h")
    limit = getattr(config, "options_signal_limit", 100)
    closes = scanner.get_ohlcv_closes(underlying, timeframe=tf, limit=limit)
    if len(closes) < 30:
        logger.warning("[Options][%s] Insufficient candles (%d)", underlying, len(closes))
        return OptionsResult(error=f"Insufficient data for {underlying}", trade_state=OptionsTradeState.SKIPPED)

    signal = detect_options_signal(closes)
    if not signal:
        spot = closes[-1]
        rsi = _compute_rsi(closes, 14)
        logger.info("[Options][%s] No signal | spot=%.4f | RSI=%.1f", underlying, spot, rsi)
        return OptionsResult(found=False, skipped_reason="No signal", trade_state=OptionsTradeState.SKIPPED)

    signal.underlying = underlying
    logger.info(
        "[Options][%s] SIGNAL FOUND: %s | conf=%.2f | %s",
        underlying, signal.option_type.upper(), signal.confidence, signal.reason,
    )

    # --- Stage 3: Paper mode gate ---
    # In paper mode, signal is noted for analysis but NO real order is placed.
    if is_paper:
        logger.info(
            "[Options][%s] Paper mode — signal noted for analysis, no real order placed",
            underlying,
        )
        _send_telegram(
            config, underlying, signal, None, usdc_balance,
            state=OptionsTradeState.PAPER_MODE,
        )
        return OptionsResult(
            found=True,
            signal=signal,
            skipped_reason="Paper mode: options analysis only, no real execution",
            trade_state=OptionsTradeState.PAPER_MODE,
        )

    # --- Stage 4: Balance checks ---
    max_premium_pct = getattr(config, "options_max_premium_pct", 0.05)
    options_min_usdc = getattr(config, "options_min_usdc", 1.0)

    if usdc_balance < options_min_usdc:
        msg = f"USDC {usdc_balance:.2f} < minimum {options_min_usdc:.2f}"
        logger.warning("[Options][%s] Balance too low: %s", underlying, msg)
        _send_telegram(config, underlying, signal, None, usdc_balance,
                       state=OptionsTradeState.BALANCE_TOO_LOW, note=msg)
        return OptionsResult(
            found=True, signal=signal,
            skipped_reason=msg,
            trade_state=OptionsTradeState.BALANCE_TOO_LOW,
        )

    # Conservative budget: never exceed max_premium_pct of balance per trade
    max_spend = usdc_balance * max_premium_pct
    min_balance_for_trade = BYBIT_MIN_COST / max_premium_pct

    if max_spend < BYBIT_MIN_COST:
        msg = (
            f"Budget ${max_spend:.2f} ({max_premium_pct*100:.0f}% of ${usdc_balance:.2f}) "
            f"< Bybit minimum ${BYBIT_MIN_COST:.0f}. "
            f"Need ≥${min_balance_for_trade:.0f} USDC for safe options trading "
            f"(at {max_premium_pct*100:.0f}% max premium per trade)."
        )
        logger.warning("[Options][%s] %s", underlying, msg)
        _send_telegram(config, underlying, signal, None, usdc_balance,
                       state=OptionsTradeState.BALANCE_TOO_LOW, note=msg)
        return OptionsResult(
            found=True, signal=signal,
            skipped_reason=msg,
            trade_state=OptionsTradeState.BALANCE_TOO_LOW,
        )

    # --- Stage 5: Contract selection ---
    contract = scanner.find_best_contract(
        underlying=underlying,
        option_type=signal.option_type,
        min_dte=config.options_min_dte,
        max_dte=config.options_max_dte,
        otm_pct=config.options_otm_pct,
    )

    if not contract:
        msg = f"No {signal.option_type} contract found for {underlying} (DTE {config.options_min_dte}-{config.options_max_dte})"
        logger.warning("[Options][%s] %s", underlying, msg)
        _send_telegram(config, underlying, signal, None, usdc_balance,
                       state=OptionsTradeState.NO_CONTRACT, note=msg)
        return OptionsResult(
            found=True, signal=signal,
            skipped_reason=msg,
            trade_state=OptionsTradeState.NO_CONTRACT,
        )

    mark = contract.ask if contract.ask > 0 else contract.mark_price
    if mark <= 0:
        msg = "Contract has no valid price (mark=0, ask=0)"
        logger.warning("[Options][%s] %s | %s", underlying, msg, contract.symbol)
        return OptionsResult(
            found=True, signal=signal, contract=contract,
            skipped_reason=msg,
            trade_state=OptionsTradeState.NO_CONTRACT,
        )

    # --- Stage 6: Conservative size computation ---
    # Base size from config; scale to fit within conservative budget
    base_size = config.options_size.get(underlying, 1.0)
    estimated_cost = mark * base_size

    if estimated_cost > max_spend:
        # Scale down to fit within budget
        size = max_spend / mark
        estimated_cost = mark * size
        logger.info(
            "[Options][%s] Scaled down size: %.6f (mark=%.4f, cost=$%.4f, budget=$%.4f)",
            underlying, size, mark, estimated_cost, max_spend,
        )
    elif estimated_cost < BYBIT_MIN_COST:
        # Need to scale up to meet minimum — check if it fits within budget
        min_size = BYBIT_MIN_COST / mark * 1.05  # 5% buffer above minimum
        min_cost = mark * min_size
        if min_cost > max_spend:
            msg = (
                f"Min viable order ${min_cost:.2f} exceeds budget ${max_spend:.2f} "
                f"({max_premium_pct*100:.0f}% of ${usdc_balance:.2f} USDC). "
                f"Need ≥${min_cost / max_premium_pct:.0f} USDC."
            )
            logger.warning("[Options][%s] %s", underlying, msg)
            _send_telegram(config, underlying, signal, contract, usdc_balance,
                           state=OptionsTradeState.BALANCE_TOO_LOW, note=msg)
            return OptionsResult(
                found=True, signal=signal, contract=contract,
                skipped_reason=msg,
                trade_state=OptionsTradeState.BALANCE_TOO_LOW,
            )
        size = min_size
        estimated_cost = min_cost
        logger.info(
            "[Options][%s] Scaled up to meet minimum: size=%.6f cost=$%.4f",
            underlying, size, estimated_cost,
        )
    else:
        size = base_size

    logger.info(
        "[Options][%s] CANDIDATE PREPARED | contract=%s | size=%.6f | "
        "mark=%.4f | cost=$%.4f | budget=$%.4f | balance=$%.2f",
        underlying, contract.symbol, size, mark, estimated_cost, max_spend, usdc_balance,
    )

    # --- Stage 7: Submit order to exchange ---
    # Telegram is sent ONLY after the exchange responds.
    # No "trade opened" alert is sent before exchange acceptance.

    # Fresh balance check immediately before order submission.
    # The balance fetched at cycle start may be stale if other trades ran concurrently.
    fresh_balance = scanner.get_usdc_balance()
    if fresh_balance < estimated_cost:
        if fresh_balance <= 0:
            msg = f"Insufficient USDC: balance={fresh_balance:.2f}, need≈{estimated_cost:.2f}"
        else:
            # Try to scale size down to what we can actually afford
            affordable_size = (fresh_balance * 0.99) / mark  # 1% buffer for fees
            min_viable = BYBIT_MIN_COST / mark * 1.05
            if affordable_size < min_viable:
                msg = (
                    f"Insufficient USDC: balance={fresh_balance:.2f}, "
                    f"need≈{estimated_cost:.2f} (min viable cost ${BYBIT_MIN_COST:.0f})"
                )
            else:
                size = affordable_size
                estimated_cost = mark * size
                fresh_balance = fresh_balance  # keep updated value for logging
                logger.warning(
                    "[Options][%s] Balance reduced since cycle start: "
                    "scaling size %.6f → %.6f (fresh_balance=%.2f USDC)",
                    underlying, base_size if size != base_size else size, size, fresh_balance,
                )
                msg = ""

        if msg:
            logger.error("[Options][%s] %s — order skipped", underlying, msg)
            _send_telegram(config, underlying, signal, contract, fresh_balance,
                           state=OptionsTradeState.BALANCE_TOO_LOW, note=msg)
            return OptionsResult(
                found=True, signal=signal, contract=contract,
                skipped_reason=msg,
                trade_state=OptionsTradeState.BALANCE_TOO_LOW,
            )

    logger.warning(
        "[Options][%s] SUBMITTING ORDER | %s | contract=%s | size=%.6f",
        underlying, signal.option_type.upper(), contract.symbol, size,
    )

    try:
        order = scanner.buy_option(contract, size)

        order_id = str(order.get("id", ""))
        order_status = str(order.get("status", "unknown"))

        # Exchange accepted — record cooldown and send truthful alert
        _record_trade(underlying)

        logger.warning(
            "[Options][%s] ORDER ACCEPTED | id=%s | status=%s | contract=%s | cost≈$%.4f",
            underlying, order_id, order_status, contract.symbol, estimated_cost,
        )
        _send_telegram(
            config, underlying, signal, contract, usdc_balance,
            state=OptionsTradeState.ORDER_ACCEPTED,
            order_id=order_id,
        )
        return OptionsResult(
            found=True,
            signal=signal,
            contract=contract,
            order=order,
            trade_state=OptionsTradeState.ORDER_ACCEPTED,
        )

    except Exception as exc:
        rejection_reason = _parse_exchange_error(exc)
        logger.error(
            "[Options][%s] ORDER FAILED | contract=%s | parsed_reason=%s | raw=%s",
            underlying, contract.symbol, rejection_reason, exc,
        )
        # Send truthful failure alert with actual reason
        _send_telegram(
            config, underlying, signal, contract, usdc_balance,
            state=OptionsTradeState.ORDER_ERROR,
            note=rejection_reason,
        )
        return OptionsResult(
            found=True,
            signal=signal,
            contract=contract,
            error=str(exc),
            trade_state=OptionsTradeState.ORDER_ERROR,
            exchange_rejection_reason=rejection_reason,
        )


# ---------------------------------------------------------------------------
# Backward compatibility stub
# ---------------------------------------------------------------------------

def run_options_scan(config, underlying: str, direction: str, spot_price: float, telegram_hook=None) -> OptionsResult:
    """Stub — superseded by run_independent_options_cycle."""
    return OptionsResult(skipped_reason="use run_independent_options_cycle", trade_state=OptionsTradeState.SKIPPED)
