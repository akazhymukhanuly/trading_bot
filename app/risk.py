"""
app/risk.py — Risk Manager (v0.5.0)

Strong risk guardrails. Every trade candidate passes through here.
The system must explain exactly why a trade was allowed or blocked.

Checks (in order):
  1. Bot state — paused or kill-switch active
  2. Max drawdown guard
  3. Daily loss limit
  4. Loss streak cooldown
  5. Max open positions
  6. Signal actionable & has stop-loss
  7. Signal staleness (age check)
  8. Minimum confidence
  9. R:R ratio (min reward / risk)
  10. Max symbol exposure
  11. Max portfolio exposure
  12. Position size calculation

All rejections include the check name so they can be persisted and displayed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional

from app.config import Config
from app.types import Position, PositionStatus, Signal, SignalDirection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class RiskCheckResult:
    """Result of a risk check. Includes detailed explanation for audit trail."""
    approved: bool
    position_size: float = 0.0
    rejection_reason: str = ""
    check_name: str = ""       # Which check failed (or "sizing" if approved)
    details: dict = field(default_factory=dict)

    def __str__(self) -> str:
        if self.approved:
            return f"APPROVED | size={self.position_size:.6f} [{self.check_name}]"
        return f"REJECTED [{self.check_name}] | {self.rejection_reason}"


# ---------------------------------------------------------------------------
# Risk Manager
# ---------------------------------------------------------------------------

class RiskManager:
    """
    Central risk manager. Approves or rejects signals with full explanation.

    Usage:
        rm = RiskManager(config)
        result = rm.check(signal, open_positions)
        if result.approved:
            execute_order(signal, result.position_size)
        else:
            log_rejection(result)
    """

    MIN_RR_RATIO = 1.5   # Minimum reward / risk ratio

    def __init__(self, config: Config, initial_balance: Optional[float] = None) -> None:
        self.config = config
        self.initial_balance = initial_balance or config.initial_balance
        self.current_balance = self.initial_balance
        self.peak_balance = self.initial_balance

        # Daily stats
        self._daily_pnl: float = 0.0
        self._daily_reset_date: date = datetime.utcnow().date()

        # Loss streak tracking
        self._consecutive_losses: int = 0
        self._loss_streak_cooldown_until: Optional[datetime] = None

        # Kill switch
        self._consecutive_errors: int = 0
        self._kill_switch_active: bool = False
        self._kill_switch_reason: str = ""

        # Pause state
        self._is_paused: bool = False
        self._pause_reason: str = ""

        # History
        self.closed_positions: list[Position] = []

        logger.info(
            "RiskManager ready | balance=$%.2f | risk/trade=%.1f%% | max_dd=%.1f%% | "
            "daily_limit=%.1f%% | max_positions=%d | loss_streak_cooldown=%d after %d losses",
            self.current_balance,
            config.max_risk_per_trade * 100,
            config.max_drawdown_pct * 100,
            config.daily_loss_limit_pct * 100,
            config.max_open_positions,
            config.loss_streak_cooldown_hours,
            config.max_consecutive_losses,
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def check(
        self,
        signal: Signal,
        open_positions: list[Position],
        current_price: Optional[float] = None,
    ) -> RiskCheckResult:
        """
        Validate signal against all risk rules.
        Returns approved RiskCheckResult with position size, or rejected with reason.
        """
        self._refresh_daily_stats()

        # 1. Kill switch
        if self._kill_switch_active:
            return RiskCheckResult(
                approved=False,
                rejection_reason=f"Kill switch active: {self._kill_switch_reason}",
                check_name="kill_switch",
            )

        # 2. Pause state
        if self._is_paused:
            return RiskCheckResult(
                approved=False,
                rejection_reason=f"Trading paused: {self._pause_reason}",
                check_name="paused",
            )

        # 3. Signal actionable
        if not signal.is_actionable():
            return RiskCheckResult(
                approved=False,
                rejection_reason="Signal not actionable (NONE direction)",
                check_name="signal_none",
            )

        # 4. Max drawdown guard
        dd = self.current_drawdown_pct
        limit = self.config.max_drawdown_pct
        if dd >= limit:
            return RiskCheckResult(
                approved=False,
                rejection_reason=(
                    f"Drawdown {dd*100:.1f}% >= limit {limit*100:.0f}% — trading halted"
                ),
                check_name="max_drawdown",
            )

        # 5. Daily loss limit
        daily_loss_pct = -self._daily_pnl / self.initial_balance
        if daily_loss_pct >= self.config.daily_loss_limit_pct:
            return RiskCheckResult(
                approved=False,
                rejection_reason=(
                    f"Daily loss {daily_loss_pct*100:.1f}% >= limit "
                    f"{self.config.daily_loss_limit_pct*100:.0f}%"
                ),
                check_name="daily_loss_limit",
            )

        # 6. Loss streak cooldown
        if self._loss_streak_cooldown_until and datetime.utcnow() < self._loss_streak_cooldown_until:
            remaining = (self._loss_streak_cooldown_until - datetime.utcnow()).total_seconds() / 3600
            return RiskCheckResult(
                approved=False,
                rejection_reason=(
                    f"Loss streak cooldown active ({self._consecutive_losses} consecutive losses). "
                    f"Resumes in {remaining:.1f}h"
                ),
                check_name="loss_streak_cooldown",
            )

        # 7. Max open positions
        active = [p for p in open_positions if p.status == PositionStatus.OPEN]
        if len(active) >= self.config.max_open_positions:
            return RiskCheckResult(
                approved=False,
                rejection_reason=(
                    f"Max open positions reached: {len(active)}/{self.config.max_open_positions}"
                ),
                check_name="max_open_positions",
            )

        # 7b. Anti-hedge — don't open opposite position on same symbol
        symbol = signal.symbol or ""
        if symbol:
            for p in active:
                if p.symbol == symbol:
                    existing_dir = p.direction.value if hasattr(p.direction, 'value') else str(p.direction)
                    signal_dir = signal.direction.value if hasattr(signal.direction, 'value') else str(signal.direction)
                    # Check for opposite directions
                    opposite = (
                        (existing_dir.lower() == "long" and signal_dir.lower() == "short") or
                        (existing_dir.lower() == "short" and signal_dir.lower() == "long")
                    )
                    if opposite:
                        return RiskCheckResult(
                            approved=False,
                            rejection_reason=(
                                f"Anti-hedge: already have {existing_dir} on {symbol}, "
                                f"refusing to open opposing {signal_dir}"
                            ),
                            check_name="anti_hedge",
                        )

        # 8. Stop-loss required
        if signal.stop_loss <= 0:
            return RiskCheckResult(
                approved=False,
                rejection_reason="No stop-loss — signal rejected",
                check_name="no_stop_loss",
            )

        # 9. Signal staleness
        max_age = self.config.signal_max_age_seconds
        age = signal.age_seconds()
        if signal.is_stale(max_age):
            return RiskCheckResult(
                approved=False,
                rejection_reason=f"Signal is stale: {age:.0f}s old (max {max_age:.0f}s)",
                check_name="stale_signal",
            )

        # 10. Minimum confidence
        if signal.confidence < self.config.min_signal_confidence:
            return RiskCheckResult(
                approved=False,
                rejection_reason=(
                    f"Signal confidence {signal.confidence:.2f} < minimum "
                    f"{self.config.min_signal_confidence:.2f}"
                ),
                check_name="low_confidence",
            )

        # 11. R:R ratio
        if signal.take_profit is not None:
            risk = signal.risk_per_unit
            if risk == 0:
                return RiskCheckResult(
                    approved=False,
                    rejection_reason="Risk = 0 (entry == stop)",
                    check_name="zero_risk",
                )
            rr = abs(signal.take_profit - signal.entry_price) / risk
            min_rr = self.MIN_RR_RATIO
            if rr < min_rr:
                return RiskCheckResult(
                    approved=False,
                    rejection_reason=f"R:R = {rr:.2f} < minimum {min_rr} — not worthwhile",
                    check_name="low_rr_ratio",
                    details={"rr": rr, "min_rr": min_rr},
                )

        # 12. Symbol exposure
        symbol = signal.symbol or ""
        if symbol and current_price and current_price > 0:
            symbol_exposure = sum(
                p.notional_value() for p in active
                if p.symbol == symbol
            )
            # We're about to add position_size * entry_price more exposure
            risk_amount = self.current_balance * self.config.max_risk_per_trade
            risk_per_unit = signal.risk_per_unit
            prospective_size = (risk_amount / risk_per_unit * signal.confidence) if risk_per_unit > 0 else 0
            prospective_notional = prospective_size * signal.entry_price
            new_symbol_exposure = symbol_exposure + prospective_notional
            max_symbol_notional = self.current_balance * self.config.max_symbol_exposure_pct
            if new_symbol_exposure > max_symbol_notional:
                return RiskCheckResult(
                    approved=False,
                    rejection_reason=(
                        f"Symbol exposure ${new_symbol_exposure:,.0f} would exceed "
                        f"limit ${max_symbol_notional:,.0f} "
                        f"({self.config.max_symbol_exposure_pct*100:.0f}% of balance)"
                    ),
                    check_name="max_symbol_exposure",
                )

        # 13. Portfolio exposure
        total_notional = sum(p.notional_value() for p in active)
        max_portfolio_notional = self.current_balance * self.config.max_portfolio_exposure_pct
        if total_notional >= max_portfolio_notional:
            return RiskCheckResult(
                approved=False,
                rejection_reason=(
                    f"Portfolio exposure ${total_notional:,.0f} >= "
                    f"limit ${max_portfolio_notional:,.0f} "
                    f"({self.config.max_portfolio_exposure_pct*100:.0f}% of balance)"
                ),
                check_name="max_portfolio_exposure",
            )

        # 14. Position size
        position_size = self._calculate_position_size(signal)
        if position_size <= 0:
            return RiskCheckResult(
                approved=False,
                rejection_reason=f"Position size = 0 (balance=${self.current_balance:.2f} too small)",
                check_name="zero_position_size",
            )

        rr_val = signal.rr_ratio
        return RiskCheckResult(
            approved=True,
            position_size=position_size,
            check_name="sizing",
            details={
                "rr_ratio": rr_val,
                "risk_amount": self.current_balance * self.config.max_risk_per_trade,
                "drawdown_pct": dd,
                "daily_loss_pct": daily_loss_pct,
                "open_positions": len(active),
                "signal_age_sec": age,
            },
        )

    # ------------------------------------------------------------------
    # State updates
    # ------------------------------------------------------------------

    def record_closed_position(self, position: Position) -> None:
        """Update balance and streak tracking after a position closes."""
        if position.status != PositionStatus.CLOSED:
            return

        self.closed_positions.append(position)
        self.current_balance += position.pnl
        self._daily_pnl += position.pnl

        if self.current_balance > self.peak_balance:
            self.peak_balance = self.current_balance

        # Loss streak tracking
        if position.pnl < 0:
            self._consecutive_losses += 1
            if self._consecutive_losses >= self.config.max_consecutive_losses:
                cooldown_hours = self.config.loss_streak_cooldown_hours
                self._loss_streak_cooldown_until = (
                    datetime.utcnow() + timedelta(hours=cooldown_hours)
                )
                logger.warning(
                    "Loss streak cooldown activated: %d consecutive losses, "
                    "pausing until %s",
                    self._consecutive_losses,
                    self._loss_streak_cooldown_until.isoformat(),
                )
        else:
            self._consecutive_losses = 0

        logger.info(
            "Position closed: PnL=$%.2f | Balance=$%.2f | DD=%.1f%% | "
            "Consecutive losses=%d",
            position.pnl,
            self.current_balance,
            self.current_drawdown_pct * 100,
            self._consecutive_losses,
        )

    def record_execution_error(self) -> bool:
        """
        Count an execution error. Returns True if kill switch was triggered.
        """
        self._consecutive_errors += 1
        if self._consecutive_errors >= self.config.kill_switch_on_errors:
            self._kill_switch_active = True
            self._kill_switch_reason = (
                f"{self._consecutive_errors} consecutive execution errors"
            )
            logger.error(
                "KILL SWITCH ACTIVATED: %s", self._kill_switch_reason
            )
            return True
        return False

    def reset_error_count(self) -> None:
        """Reset consecutive error count after a successful execution."""
        self._consecutive_errors = 0

    def pause(self, reason: str = "") -> None:
        self._is_paused = True
        self._pause_reason = reason or "manual pause"
        logger.warning("Trading PAUSED: %s", self._pause_reason)

    def resume(self) -> None:
        self._is_paused = False
        self._pause_reason = ""
        logger.info("Trading RESUMED")

    def deactivate_kill_switch(self, reason: str = "") -> None:
        """Manually deactivate kill switch (operator action)."""
        self._kill_switch_active = False
        self._kill_switch_reason = ""
        self._consecutive_errors = 0
        logger.warning("Kill switch deactivated: %s", reason or "operator action")

    def restore_state(self, realized_pnl: float, closed_count: int) -> None:
        """
        Restore balance state from persisted data after a bot restart.
        Recalculates current_balance and peak_balance from realized PnL.
        Called by TradingBot after loading DB state on startup.
        """
        self.current_balance = self.initial_balance + realized_pnl
        if self.current_balance > self.peak_balance:
            self.peak_balance = self.current_balance
        logger.info(
            "RiskManager state restored from DB: realized_pnl=%.2f | "
            "balance=%.2f | peak=%.2f | closed_trades=%d",
            realized_pnl, self.current_balance, self.peak_balance, closed_count,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _calculate_position_size(self, signal: Signal) -> float:
        """
        Fixed Fractional Position Sizing.
        size = (balance × risk_pct) / risk_per_unit × confidence
        """
        risk_amount = self.current_balance * self.config.max_risk_per_trade
        risk_per_unit = signal.risk_per_unit
        if risk_per_unit <= 0:
            return 0.0
        size = (risk_amount / risk_per_unit) * signal.confidence
        return round(size, 8)

    def _refresh_daily_stats(self) -> None:
        today = datetime.utcnow().date()
        if today > self._daily_reset_date:
            logger.info("New trading day — resetting daily loss limit")
            self._daily_pnl = 0.0
            self._daily_reset_date = today

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def current_drawdown_pct(self) -> float:
        if self.peak_balance <= 0:
            return 0.0
        return max(0.0, (self.peak_balance - self.current_balance) / self.peak_balance)

    @property
    def total_pnl(self) -> float:
        return self.current_balance - self.initial_balance

    @property
    def total_pnl_pct(self) -> float:
        return self.total_pnl / self.initial_balance if self.initial_balance else 0.0

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    @property
    def is_killed(self) -> bool:
        return self._kill_switch_active

    @property
    def in_loss_streak_cooldown(self) -> bool:
        return (
            self._loss_streak_cooldown_until is not None
            and datetime.utcnow() < self._loss_streak_cooldown_until
        )

    @property
    def consecutive_losses(self) -> int:
        return self._consecutive_losses

    @property
    def consecutive_errors(self) -> int:
        return self._consecutive_errors

    def safety_status(self) -> dict:
        """Full safety status for dashboard display."""
        dd = self.current_drawdown_pct
        daily_loss = -self._daily_pnl / self.initial_balance if self.initial_balance else 0.0
        return {
            "kill_switch_active": self._kill_switch_active,
            "kill_switch_reason": self._kill_switch_reason,
            "is_paused": self._is_paused,
            "pause_reason": self._pause_reason,
            "drawdown_pct": round(dd * 100, 2),
            "drawdown_limit_pct": self.config.max_drawdown_pct * 100,
            "drawdown_ok": dd < self.config.max_drawdown_pct,
            "daily_loss_pct": round(daily_loss * 100, 2),
            "daily_loss_limit_pct": self.config.daily_loss_limit_pct * 100,
            "daily_loss_ok": daily_loss < self.config.daily_loss_limit_pct,
            "consecutive_losses": self._consecutive_losses,
            "max_consecutive_losses": self.config.max_consecutive_losses,
            "loss_streak_cooldown_until": (
                self._loss_streak_cooldown_until.isoformat()
                if self._loss_streak_cooldown_until else None
            ),
            "in_loss_streak_cooldown": self.in_loss_streak_cooldown,
            "consecutive_errors": self._consecutive_errors,
            "kill_switch_threshold": self.config.kill_switch_on_errors,
        }

    def stats_summary(self) -> str:
        trades = len(self.closed_positions)
        wins = sum(1 for p in self.closed_positions if p.pnl > 0)
        win_rate = wins / trades if trades > 0 else 0.0
        return (
            f"Balance=${self.current_balance:,.2f} | PnL=${self.total_pnl:+,.2f} "
            f"({self.total_pnl_pct*100:+.1f}%) | DD={self.current_drawdown_pct*100:.1f}% | "
            f"Trades={trades} | WinRate={win_rate*100:.0f}% | "
            f"Losses streak={self._consecutive_losses}"
        )
