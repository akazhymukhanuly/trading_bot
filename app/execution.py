"""
app/execution.py — Order Execution Engine (v0.5.0)

Three execution modes:
  - PaperExecutionEngine: realistic simulation with fees, slippage, structured fills
  - SemiAutoLiveEngine: real trade candidates with Telegram approval gate before execution
  - LiveExecutionEngine: autonomous (stub — not enabled without explicit unlock)

Architecture:
  Signal + RiskCheckResult → ExecutionEngine → Position
                                    ↓
                           ReportHook (Telegram, Log)
                                    ↓
                           Database (fills + trades)
"""

from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

from app.config import Config
from app.risk import RiskCheckResult
from app.types import Candle, Position, PositionStatus, Signal, SignalDirection, TradingMode

if TYPE_CHECKING:
    from app.db import Database
    from app.approval import ApprovalManager
    from app.exchange_adapter import CcxtPrivateAdapter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Report hooks
# ---------------------------------------------------------------------------

class ReportHook(ABC):
    @abstractmethod
    def on_trade_opened(self, position: Position) -> None: ...
    @abstractmethod
    def on_trade_closed(self, position: Position) -> None: ...
    @abstractmethod
    def on_regime_change(self, old_regime: str, new_regime: str) -> None: ...
    @abstractmethod
    def on_error(self, error: str) -> None: ...
    def on_summary(self, summary: str) -> None:
        pass


class LogReportHook(ReportHook):
    def on_trade_opened(self, position: Position) -> None:
        logger.info(
            "[HOOK] Opened | %s %s @ %.4f | stop=%.4f | size=%.6f | mode=%s",
            position.direction.value.upper(), position.symbol,
            position.entry_price, position.stop_loss, position.size, position.mode,
        )

    def on_trade_closed(self, position: Position) -> None:
        sign = "+" if position.pnl >= 0 else ""
        logger.info(
            "[HOOK] Closed | %s %s | PnL=%s%.4f | exit=%.4f | reason=%s",
            position.direction.value.upper(), position.symbol,
            sign, position.pnl, position.exit_price or 0, position.close_reason,
        )

    def on_regime_change(self, old_regime: str, new_regime: str) -> None:
        logger.info("[HOOK] Regime: %s → %s", old_regime, new_regime)

    def on_error(self, error: str) -> None:
        logger.error("[HOOK] Error: %s", error)

    def on_summary(self, summary: str) -> None:
        logger.info("[HOOK] Summary:\n%s", summary)


class TelegramReportHook(ReportHook):
    """
    Telegram notifications for trade events.
    Uses stdlib only — no extra dependencies.
    """

    def __init__(self, bot_token: str, chat_id: str) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        logger.info("[TelegramHook] ready (chat_id=%s)", chat_id)

    def on_trade_opened(self, position: Position) -> None:
        mode_label = f" [{position.mode.upper()}]" if position.mode != "paper" else ""
        target_line = f"Target: {position.take_profit:.4f}\n" if position.take_profit else ""
        msg = (
            f"🟢 <b>TRADE OPENED{mode_label}</b>\n"
            f"Symbol: {position.symbol}\n"
            f"Side: {position.direction.value.upper()}\n"
            f"Entry: {position.entry_price:.4f}\n"
            f"Stop: {position.stop_loss:.4f}\n"
            + target_line
            + f"Size: {position.size:.6f}\n"
            f"Strategy: {position.strategy_name}"
        )
        self._send(msg)

    def on_trade_closed(self, position: Position) -> None:
        emoji = "✅" if position.pnl >= 0 else "❌"
        msg = (
            f"{emoji} <b>TRADE CLOSED</b>\n"
            f"Symbol: {position.symbol}\n"
            f"PnL: {position.pnl:+.4f} USDT\n"
            f"Exit: {(position.exit_price or 0.0):.4f}\n"
            f"Reason: {position.close_reason}"
        )
        self._send(msg)

    def on_regime_change(self, old_regime: str, new_regime: str) -> None:
        self._send(f"📊 <b>Regime:</b> {old_regime} → {new_regime}")

    def on_error(self, error: str) -> None:
        self._send(f"⚠️ <b>ERROR:</b> {error}")

    def on_summary(self, summary: str) -> None:
        self._send(f"📈 <b>Session Summary</b>\n\n{summary}")

    def _send(self, message: str) -> None:
        import json
        import urllib.error
        import urllib.request
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = json.dumps({
            "chat_id": self.chat_id,
            "text": message,
            "parse_mode": "HTML",
        }).encode()
        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10):
                pass
        except urllib.error.HTTPError as exc:
            logger.warning("[TelegramHook] HTTP %s: %s", exc.code, exc.read().decode()[:200])
        except Exception as exc:
            logger.warning("[TelegramHook] Send failed: %s", exc)


# ---------------------------------------------------------------------------
# Base execution engine
# ---------------------------------------------------------------------------

class BaseExecutionEngine(ABC):
    def __init__(self, config: Config, db: Optional["Database"] = None) -> None:
        self.config = config
        self.db = db
        self.open_positions: list[Position] = []
        self.hooks: list[ReportHook] = [LogReportHook()]

        if config.telegram_enabled and config.telegram_bot_token:
            self.hooks.append(
                TelegramReportHook(config.telegram_bot_token, config.telegram_chat_id)
            )

    @abstractmethod
    def submit_order(
        self,
        signal: Signal,
        risk_result: RiskCheckResult,
        symbol: str,
    ) -> Optional[Position]:
        ...

    @abstractmethod
    def check_exits(self, current_candle: Candle) -> list[Position]:
        ...

    def add_hook(self, hook: ReportHook) -> None:
        self.hooks.append(hook)

    def _notify_opened(self, position: Position) -> None:
        for hook in self.hooks:
            try:
                hook.on_trade_opened(position)
            except Exception as exc:
                logger.warning("[Engine] Hook on_trade_opened error: %s", exc)

    def _notify_closed(self, position: Position) -> None:
        for hook in self.hooks:
            try:
                hook.on_trade_closed(position)
            except Exception as exc:
                logger.warning("[Engine] Hook on_trade_closed error: %s", exc)

    def _notify_regime(self, old: str, new: str) -> None:
        for hook in self.hooks:
            try:
                hook.on_regime_change(old, new)
            except Exception:
                pass

    def notify_summary(self, summary: str) -> None:
        for hook in self.hooks:
            try:
                hook.on_summary(summary)
            except Exception as exc:
                logger.warning("[Engine] Hook on_summary error: %s", exc)


# ---------------------------------------------------------------------------
# Paper execution engine (improved)
# ---------------------------------------------------------------------------

class PaperExecutionEngine(BaseExecutionEngine):
    """
    Realistic paper trading simulation.

    Features:
    - Entry slippage (configurable)
    - Taker fees both legs
    - Exit slippage on stop/TP fills
    - Structured fill records persisted to DB
    - Open/close reasons tracked
    """

    def submit_order(
        self,
        signal: Signal,
        risk_result: RiskCheckResult,
        symbol: str,
    ) -> Optional[Position]:
        if not risk_result.approved or risk_result.position_size <= 0:
            return None
        if signal.direction == SignalDirection.NONE:
            return None

        size = risk_result.position_size
        slip = self.config.paper_slippage_pct
        fee_pct = self.config.paper_fee_pct

        # Entry slippage: LONG buys higher, SHORT sells lower
        if signal.direction == SignalDirection.LONG:
            effective_entry = signal.entry_price * (1.0 + slip)
        else:
            effective_entry = signal.entry_price * (1.0 - slip)

        slippage_cost = abs(effective_entry - signal.entry_price) * size
        fee_entry = effective_entry * size * fee_pct

        position = Position(
            symbol=symbol,
            direction=signal.direction,
            entry_price=effective_entry,
            size=size,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            strategy_name=signal.strategy_name,
            fee_entry=fee_entry,
            slippage=slippage_cost,
            mode="paper",
        )
        self.open_positions.append(position)

        # Persist trade record
        if self.db:
            try:
                self.db.upsert_trade(position)
                self.db.insert_fill(
                    trade_id=position.position_id,
                    symbol=symbol,
                    direction=signal.direction.value,
                    requested_price=signal.entry_price,
                    fill_price=effective_entry,
                    requested_size=size,
                    fill_size=size,
                    fee=fee_entry,
                    slippage=slippage_cost,
                    fill_type="entry",
                    fill_source="paper",
                )
            except Exception as exc:
                logger.warning("[Paper] DB write failed: %s", exc)

        self._notify_opened(position)

        logger.info(
            "[PAPER] Opened: %s %s @ %.4f (slip=%.4f fee=%.4f) | stop=%.4f | size=%.6f",
            signal.direction.value.upper(), symbol, effective_entry,
            slippage_cost, fee_entry, signal.stop_loss, size,
        )
        return position

    def check_exits(self, current_candle: Candle) -> list[Position]:
        """Check stops and take-profits against current candle high/low."""
        closed: list[Position] = []
        remaining: list[Position] = []
        fee_pct = self.config.paper_fee_pct
        exit_slip = self.config.paper_exit_slippage_pct

        for position in self.open_positions:
            exit_price, reason = self._check_exit(position, current_candle)
            if exit_price is not None:
                # Apply exit slippage (worse fill)
                if exit_slip > 0:
                    if position.direction == SignalDirection.LONG:
                        exit_price = exit_price * (1.0 - exit_slip)
                    else:
                        exit_price = exit_price * (1.0 + exit_slip)

                position.fee_exit = exit_price * position.size * fee_pct
                position.close(exit_price, reason)
                closed.append(position)

                # Persist
                if self.db:
                    try:
                        self.db.upsert_trade(position)
                        self.db.insert_fill(
                            trade_id=position.position_id,
                            symbol=position.symbol,
                            direction=position.direction.value,
                            requested_price=position.stop_loss if "stop" in reason else (position.take_profit or exit_price),
                            fill_price=exit_price,
                            requested_size=position.size,
                            fill_size=position.size,
                            fee=position.fee_exit,
                            slippage=abs(exit_price - (position.stop_loss if "stop" in reason else (position.take_profit or exit_price))) * position.size,
                            fill_type="exit",
                            fill_source="paper",
                        )
                    except Exception as exc:
                        logger.warning("[Paper] DB exit write failed: %s", exc)

                self._notify_closed(position)
                logger.info(
                    "[PAPER] Closed: %s @ %.4f | reason=%s | PnL=%.4f | fees=%.4f",
                    position.symbol, exit_price, reason, position.pnl,
                    position.fee_entry + position.fee_exit,
                )
            else:
                remaining.append(position)

        self.open_positions = remaining
        return closed

    def _check_exit(
        self, position: Position, candle: Candle
    ) -> tuple[Optional[float], str]:
        if position.direction == SignalDirection.LONG:
            if candle.low <= position.stop_loss:
                return position.stop_loss, "stop_loss"
            if position.take_profit and candle.high >= position.take_profit:
                return position.take_profit, "take_profit"
        elif position.direction == SignalDirection.SHORT:
            if candle.high >= position.stop_loss:
                return position.stop_loss, "stop_loss"
            if position.take_profit and candle.low <= position.take_profit:
                return position.take_profit, "take_profit"
        return None, ""


# ---------------------------------------------------------------------------
# Semi-auto live engine
# ---------------------------------------------------------------------------

class SemiAutoLiveEngine(BaseExecutionEngine):
    """
    Semi-automatic execution with mandatory Telegram approval gate.

    Flow:
      1. Signal passes risk checks in main.py
      2. This engine sends approval request via Telegram
      3. Blocks and polls for operator response (within timeout)
      4. Only if APPROVED → places real order via CcxtPrivateAdapter
      5. If REJECTED or EXPIRED → logs and returns None
      6. All outcomes persisted to DB

    Paper mode is used as fallback if exchange adapter is unavailable.
    """

    def __init__(
        self,
        config: Config,
        db: Optional["Database"] = None,
        approval_manager: Optional["ApprovalManager"] = None,
        exchange_adapter: Optional["CcxtPrivateAdapter"] = None,
    ) -> None:
        super().__init__(config, db)
        self.approval_manager = approval_manager
        self.exchange_adapter = exchange_adapter
        self._paper_fallback = PaperExecutionEngine(config, db)
        self._paper_fallback.hooks = []  # avoid double notifications

        if exchange_adapter is None:
            logger.warning(
                "[SemiAutoLive] No exchange adapter — approved trades will be PAPER simulated. "
                "Set API credentials for real execution."
            )

    def submit_order(
        self,
        signal: Signal,
        risk_result: RiskCheckResult,
        symbol: str,
    ) -> Optional[Position]:
        if not risk_result.approved or risk_result.position_size <= 0:
            return None

        balance = 0.0
        # Try to get live balance; fall back to risk_manager estimate
        if self.exchange_adapter:
            try:
                balance = self.exchange_adapter.get_balance()
            except Exception:
                balance = 0.0

        risk_pct = self.config.max_risk_per_trade
        regime = getattr(signal, "_regime", "unknown")

        if self.approval_manager is None:
            logger.error("[SemiAutoLive] No approval_manager — cannot request approval")
            return None

        # Request operator approval
        approval_req = self.approval_manager.request_approval(
            signal=signal,
            position_size=risk_result.position_size,
            regime=regime,
            risk_pct=risk_pct,
            balance=balance,
        )

        # Wait for response
        status = self.approval_manager.wait_for_approval(approval_req)

        logger.info(
            "[SemiAutoLive] Approval %s → %s", approval_req.approval_id[:8], status.value
        )

        if status.value != "approved":
            return None

        # Approved — attempt real execution
        position = self._execute_approved(signal, risk_result, symbol, approval_req.approval_id)
        return position

    def _execute_approved(
        self,
        signal: Signal,
        risk_result: RiskCheckResult,
        symbol: str,
        approval_id: str,
    ) -> Optional[Position]:
        """Place real order after approval. Paper fallback only when no exchange adapter."""
        size = risk_result.position_size
        side = "buy" if signal.direction == SignalDirection.LONG else "sell"

        if self.exchange_adapter:
            # Pre-flight balance check: reduce size to what we can actually afford
            try:
                available = self.exchange_adapter.get_balance()
                if signal.entry_price > 0:
                    # Reserve 1% buffer to cover taker fees
                    max_affordable = (available / signal.entry_price) * 0.99
                    if max_affordable <= 0:
                        logger.error(
                            "[SemiAutoLive] Insufficient balance: %.2f USDT available, "
                            "need ~%.2f USDT for %s — order skipped",
                            available, size * signal.entry_price, symbol,
                        )
                        for hook in self.hooks:
                            try:
                                hook.on_error(
                                    f"Insufficient balance: {available:.2f} USDT available, "
                                    f"need ~{size * signal.entry_price:.2f} USDT for {symbol} — order skipped"
                                )
                            except Exception:
                                pass
                        return None
                    if max_affordable < size:
                        logger.warning(
                            "[SemiAutoLive] Balance limited: reducing size %.6f → %.6f "
                            "(available=%.2f USDT, entry=%.4f)",
                            size, max_affordable, available, signal.entry_price,
                        )
                        size = max_affordable
            except Exception as exc:
                logger.warning(
                    "[SemiAutoLive] Balance pre-check failed: %s — proceeding with original size", exc
                )

            try:
                order = self.exchange_adapter.create_market_order(symbol, side, size)
                fill_price = float(order.get("average") or order.get("price") or signal.entry_price)
                fill_size = float(order.get("filled") or size)
                fee = float(order.get("fee", {}).get("cost", 0.0) if isinstance(order.get("fee"), dict) else 0.0)

                # Handle zero fill
                if fill_size <= 0:
                    logger.error(
                        "[SemiAutoLive] Zero fill received for %s — no position created", symbol
                    )
                    for hook in self.hooks:
                        try:
                            hook.on_error(f"Zero fill for {symbol} — no position created")
                        except Exception:
                            pass
                    return None

                if fill_size < size * 0.99:
                    logger.warning(
                        "[SemiAutoLive] PARTIAL FILL | requested=%.6f filled=%.6f (%.1f%%) | %s",
                        size, fill_size, fill_size / size * 100, symbol,
                    )

                position = Position(
                    symbol=symbol,
                    direction=signal.direction,
                    entry_price=fill_price,
                    size=fill_size,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    strategy_name=signal.strategy_name,
                    fee_entry=fee,
                    slippage=abs(fill_price - signal.entry_price) * fill_size,
                    mode="semi_auto_live",
                    approval_id=approval_id,
                )
                self.open_positions.append(position)

                if self.db:
                    try:
                        self.db.upsert_trade(position)
                        self.db.insert_fill(
                            trade_id=position.position_id,
                            symbol=symbol,
                            direction=signal.direction.value,
                            requested_price=signal.entry_price,
                            fill_price=fill_price,
                            requested_size=size,
                            fill_size=fill_size,
                            fee=fee,
                            slippage=position.slippage,
                            fill_type="entry",
                            fill_source=self.config.exchange,
                        )
                    except Exception as exc:
                        logger.warning("[SemiAutoLive] DB write failed: %s", exc)

                # Notify ONLY after confirmed fill from exchange
                self._notify_opened(position)
                logger.warning(
                    "[SEMI_AUTO_LIVE] REAL ORDER PLACED: %s %s %s @ %.4f | size=%.6f",
                    side.upper(), symbol, "SANDBOX" if self.config.exchange_sandbox else "LIVE",
                    fill_price, fill_size,
                )
                return position

            except Exception as exc:
                logger.error("[SemiAutoLive] Exchange order failed: %s — order NOT placed", exc)
                for hook in self.hooks:
                    try:
                        hook.on_error(f"Order failed for {symbol}: {exc}")
                    except Exception:
                        pass
                return None

        # Paper fallback (no exchange adapter configured at startup)
        logger.warning("[SemiAutoLive] No exchange adapter — executing as PAPER")
        pos = self._paper_fallback.submit_order(signal, risk_result, symbol)
        if pos:
            pos.mode = "semi_auto_live_paper"
            pos.approval_id = approval_id
            self.open_positions.append(pos)
            self._notify_opened(pos)
        return pos

    def check_exits(self, current_candle: Candle) -> list[Position]:
        """
        Check exits for all open positions.
        - For live positions (mode='semi_auto_live'): places real close orders on exchange.
        - For paper fallback positions: simulates exit with slippage.
        Exit detection uses candle high/low (candle-close granularity).
        """
        closed: list[Position] = []
        remaining: list[Position] = []
        fee_pct = self.config.paper_fee_pct
        exit_slip = self.config.paper_exit_slippage_pct

        for position in self.open_positions:
            estimated_exit, reason = self._check_exit_condition(position, current_candle)
            if estimated_exit is None:
                remaining.append(position)
                continue

            # Determine actual exit price
            if self.exchange_adapter and position.mode == "semi_auto_live":
                actual_exit = self._place_close_order(position, estimated_exit, reason)
                fill_source = self.config.exchange
            else:
                # Paper slippage
                if exit_slip > 0:
                    if position.direction == SignalDirection.LONG:
                        actual_exit = estimated_exit * (1.0 - exit_slip)
                    else:
                        actual_exit = estimated_exit * (1.0 + exit_slip)
                else:
                    actual_exit = estimated_exit
                fill_source = "paper"

            fee = actual_exit * position.size * fee_pct
            position.fee_exit = fee
            position.close(actual_exit, reason)

            if self.db:
                try:
                    self.db.upsert_trade(position)
                    self.db.insert_fill(
                        trade_id=position.position_id,
                        symbol=position.symbol,
                        direction=position.direction.value,
                        requested_price=estimated_exit,
                        fill_price=actual_exit,
                        requested_size=position.size,
                        fill_size=position.size,
                        fee=fee,
                        slippage=abs(actual_exit - estimated_exit) * position.size,
                        fill_type="exit",
                        fill_source=fill_source,
                    )
                except Exception as exc:
                    logger.warning("[SemiAutoLive] DB exit write failed: %s", exc)

            self._notify_closed(position)
            logger.info(
                "[SEMI_AUTO_LIVE] Closed: %s @ %.4f | reason=%s | PnL=%.4f",
                position.symbol, actual_exit, reason, position.pnl,
            )
            closed.append(position)

        self.open_positions = remaining
        return closed

    def _check_exit_condition(
        self, position: Position, candle: Candle
    ) -> tuple[Optional[float], str]:
        """Check if position should be exited based on current candle OHLC."""
        if position.direction == SignalDirection.LONG:
            if position.stop_loss > 0 and candle.low <= position.stop_loss:
                return position.stop_loss, "stop_loss"
            if position.take_profit and candle.high >= position.take_profit:
                return position.take_profit, "take_profit"
        elif position.direction == SignalDirection.SHORT:
            if position.stop_loss > 0 and candle.high >= position.stop_loss:
                return position.stop_loss, "stop_loss"
            if position.take_profit and candle.low <= position.take_profit:
                return position.take_profit, "take_profit"
        return None, ""

    def _place_close_order(
        self, position: Position, estimated_price: float, reason: str
    ) -> float:
        """
        Place a real market close order on the exchange.
        Returns actual fill price; falls back to estimated_price on failure.
        """
        close_side = "sell" if position.direction == SignalDirection.LONG else "buy"
        sandbox_label = "SANDBOX" if self.config.exchange_sandbox else "LIVE"
        try:
            logger.warning(
                "[SemiAutoLive] Placing close order | %s %s %s | size=%.6f | reason=%s",
                close_side.upper(), position.symbol, sandbox_label,
                position.size, reason,
            )
            order = self.exchange_adapter.create_market_order(
                position.symbol, close_side, position.size
            )
            fill_price = float(
                order.get("average") or order.get("price") or estimated_price
            )
            logger.info(
                "[SemiAutoLive] Close order filled | %s @ %.4f | id=%s",
                position.symbol, fill_price, order.get("id"),
            )
            return fill_price
        except Exception as exc:
            logger.error(
                "[SemiAutoLive] Close order FAILED for %s: %s — using estimated price %.4f",
                position.symbol, exc, estimated_price,
            )
            return estimated_price


# ---------------------------------------------------------------------------
# Live engine (stub — blocked by default)
# ---------------------------------------------------------------------------

class LiveExecutionEngine(BaseExecutionEngine):
    """
    Autonomous live execution — no approval gate.

    Requires LIVE_MODE_UNLOCK=I_UNDERSTAND_THE_RISKS_OF_LIVE_TRADING.
    Falls back to paper simulation if exchange adapter is unavailable or order fails.
    """

    def __init__(
        self,
        config: Config,
        db: Optional["Database"] = None,
        exchange_adapter: Optional["CcxtPrivateAdapter"] = None,
    ) -> None:
        super().__init__(config, db)
        if not config.is_live_unlocked():
            raise RuntimeError(
                "LiveExecutionEngine requires LIVE_MODE_UNLOCK='I_UNDERSTAND_THE_RISKS_OF_LIVE_TRADING'. "
                "Use TRADING_MODE=semi_auto_live for human-in-the-loop trading."
            )
        self.exchange_adapter = exchange_adapter
        self._paper_fallback = PaperExecutionEngine(config, db)
        self._paper_fallback.hooks = []
        logger.critical(
            "⚠ LIVE AUTONOMOUS MODE ACTIVE. Real money. No approval gate. "
            "Ensure strategy is thoroughly validated in paper and semi_auto_live first."
        )

    def submit_order(self, signal: Signal, risk_result: RiskCheckResult, symbol: str) -> Optional[Position]:
        if not risk_result.approved or risk_result.position_size <= 0:
            return None

        size = risk_result.position_size
        side = "buy" if signal.direction == SignalDirection.LONG else "sell"

        if self.exchange_adapter:
            # Pre-flight balance check: reduce size to what we can actually afford
            try:
                available = self.exchange_adapter.get_balance()
                if signal.entry_price > 0:
                    max_affordable = (available * self.config.leverage / signal.entry_price) * 0.95
                    if max_affordable <= 0:
                        logger.error(
                            "[Live] Insufficient balance: %.2f USDT available, "
                            "need ~%.2f USDT for %s — order skipped",
                            available, size * signal.entry_price, symbol,
                        )
                        for hook in self.hooks:
                            try:
                                hook.on_error(
                                    f"Insufficient balance: {available:.2f} USDT available, "
                                    f"need ~{size * signal.entry_price:.2f} USDT for {symbol} — order skipped"
                                )
                            except Exception:
                                pass
                        return None
                    if max_affordable < size:
                        logger.warning(
                            "[Live] Balance limited: reducing size %.6f → %.6f "
                            "(available=%.2f USDT, entry=%.4f)",
                            size, max_affordable, available, signal.entry_price,
                        )
                        size = max_affordable
            except Exception as exc:
                logger.warning("[Live] Balance pre-check failed: %s — proceeding with original size", exc)

            try:
                order = self.exchange_adapter.create_market_order(symbol, side, size)
                fill_price = float(order.get("average") or order.get("price") or signal.entry_price)
                fill_size = float(order.get("filled") or size)
                fee = float(order.get("fee", {}).get("cost", 0.0) if isinstance(order.get("fee"), dict) else 0.0)

                if fill_size <= 0:
                    logger.error("[Live] Zero fill for %s — no position created", symbol)
                    for hook in self.hooks:
                        try:
                            hook.on_error(f"Zero fill for {symbol} — no position created")
                        except Exception:
                            pass
                    return None

                position = Position(
                    symbol=symbol,
                    direction=signal.direction,
                    entry_price=fill_price,
                    size=fill_size,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    strategy_name=signal.strategy_name,
                    fee_entry=fee,
                    slippage=abs(fill_price - signal.entry_price) * fill_size,
                    mode="live",
                )
                self.open_positions.append(position)

                if self.db:
                    try:
                        self.db.upsert_trade(position)
                        self.db.insert_fill(
                            trade_id=position.position_id,
                            symbol=symbol,
                            direction=signal.direction.value,
                            requested_price=signal.entry_price,
                            fill_price=fill_price,
                            requested_size=size,
                            fill_size=fill_size,
                            fee=fee,
                            slippage=position.slippage,
                            fill_type="entry",
                            fill_source=self.config.exchange,
                        )
                    except Exception as exc:
                        logger.warning("[Live] DB write failed: %s", exc)

                # Notify ONLY after confirmed fill from exchange
                self._notify_opened(position)
                logger.critical(
                    "[LIVE] REAL ORDER PLACED: %s %s @ %.6f | size=%.6f",
                    side.upper(), symbol, fill_price, fill_size,
                )
                return position

            except Exception as exc:
                logger.error("[Live] Exchange order failed: %s — order NOT placed", exc)
                for hook in self.hooks:
                    try:
                        hook.on_error(f"Order failed for {symbol}: {exc}")
                    except Exception:
                        pass
                return None

        # Paper fallback (no exchange adapter configured at startup)
        logger.warning("[Live] No exchange adapter — PAPER fallback")
        pos = self._paper_fallback.submit_order(signal, risk_result, symbol)
        if pos:
            pos.mode = "live_paper_fallback"
            self.open_positions.append(pos)
            self._notify_opened(pos)
        return pos

    def check_exits(self, current_candle: Candle) -> list[Position]:
        """Check exits: real close orders for live positions, paper for fallback."""
        closed: list[Position] = []
        remaining: list[Position] = []

        for position in self.open_positions:
            exit_price, reason = self._paper_fallback._check_exit(position, current_candle)
            if exit_price is None:
                remaining.append(position)
                continue

            if self.exchange_adapter and position.mode == "live":
                try:
                    close_side = "sell" if position.direction == SignalDirection.LONG else "buy"
                    order = self.exchange_adapter.create_market_order(position.symbol, close_side, position.size, params={"reduce_only": True})
                    fill_price = float(order.get("average") or order.get("price") or exit_price)
                    fee = float(order.get("fee", {}).get("cost", 0.0) if isinstance(order.get("fee"), dict) else 0.0)
                    position.fee_exit = fee
                    position.close(fill_price, reason)
                    logger.critical("[LIVE] CLOSED: %s @ %.6f | reason=%s | PnL=%.4f", position.symbol, fill_price, reason, position.pnl)
                except Exception as exc:
                    logger.error("[Live] Close order failed: %s — using candle price", exc)
                    position.fee_exit = exit_price * position.size * self.config.paper_fee_pct
                    position.close(exit_price, reason)
            else:
                slip = self.config.paper_exit_slippage_pct
                if position.direction == SignalDirection.LONG:
                    exit_price *= (1.0 - slip)
                else:
                    exit_price *= (1.0 + slip)
                position.fee_exit = exit_price * position.size * self.config.paper_fee_pct
                position.close(exit_price, reason)

            closed.append(position)
            if self.db:
                try:
                    self.db.upsert_trade(position)
                except Exception as exc:
                    logger.warning("[Live] DB exit write failed: %s", exc)
            self._notify_closed(position)

        self.open_positions = remaining
        return closed


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_execution_engine(
    config: Config,
    db: Optional["Database"] = None,
    approval_manager=None,
    exchange_adapter=None,
) -> BaseExecutionEngine:
    """Create the appropriate execution engine based on trading mode."""
    if config.trading_mode == TradingMode.PAPER:
        logger.info(
            "[Factory] PaperExecutionEngine | fee=%.3f%% | slip=%.4f%%",
            config.paper_fee_pct * 100, config.paper_slippage_pct * 100,
        )
        return PaperExecutionEngine(config, db=db)

    elif config.trading_mode == TradingMode.SEMI_AUTO_LIVE:
        logger.warning(
            "[Factory] SemiAutoLiveEngine | approval_timeout=%.0fs | sandbox=%s",
            config.approval_timeout_seconds, config.exchange_sandbox,
        )
        return SemiAutoLiveEngine(
            config,
            db=db,
            approval_manager=approval_manager,
            exchange_adapter=exchange_adapter,
        )

    elif config.trading_mode == TradingMode.LIVE:
        logger.critical("[Factory] LiveExecutionEngine — AUTONOMOUS LIVE MODE")
        return LiveExecutionEngine(config, db=db, exchange_adapter=exchange_adapter)

    else:
        raise ValueError(f"Unknown trading_mode: {config.trading_mode}")
