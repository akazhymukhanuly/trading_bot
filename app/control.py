"""
app/control.py — Bot Control & Status Layer (v0.5.0)

Centralizes:
  - Runtime state (paused, killed, iteration count, uptime)
  - Operator commands (pause/resume/flatten)
  - Status reporting (for dashboard and Telegram)
  - Safety state summary
  - Recent trade and error history
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional, TYPE_CHECKING

from app.config import Config
from app.types import OperatorAction, OperatorActionType, Position, TradingMode

if TYPE_CHECKING:
    from app.db import Database
    from app.execution import BaseExecutionEngine
    from app.risk import RiskManager

logger = logging.getLogger(__name__)


class BotControl:
    """
    Central control hub for the bot.

    Holds runtime state and provides control methods used by:
    - ApprovalManager (Telegram commands → pause/resume/flatten)
    - TradingBot (checks pause/kill state before each cycle)
    - Dashboard (read-only status queries)
    - Startup checker (initial state setup)
    """

    VERSION = "0.5.0"

    def __init__(
        self,
        config: Config,
        db: Optional["Database"] = None,
        risk_manager: Optional["RiskManager"] = None,
        engine: Optional["BaseExecutionEngine"] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.risk_manager = risk_manager
        self.engine = engine

        self.startup_time = datetime.utcnow()
        self.last_run_time: Optional[datetime] = None
        self.total_iterations: int = 0
        self.total_trades_opened: int = 0
        self.total_trades_closed: int = 0
        self.total_errors: int = 0

        # Runtime flags (mirrored from risk_manager for convenience)
        self._current_mode: TradingMode = config.trading_mode

        logger.info("[BotControl] Initialized | mode=%s | version=%s",
                    config.trading_mode.value, self.VERSION)

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------

    @property
    def is_paused(self) -> bool:
        if self.risk_manager:
            return self.risk_manager.is_paused
        return False

    @property
    def is_killed(self) -> bool:
        if self.risk_manager:
            return self.risk_manager.is_killed
        return False

    @property
    def current_mode(self) -> TradingMode:
        return self._current_mode

    @property
    def open_positions(self) -> list[Position]:
        if self.engine:
            return self.engine.open_positions
        return []

    @property
    def uptime_seconds(self) -> float:
        return (datetime.utcnow() - self.startup_time).total_seconds()

    @property
    def uptime_str(self) -> str:
        sec = int(self.uptime_seconds)
        h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
        if h > 0:
            return f"{h}h {m}m"
        return f"{m}m {s}s"

    # ------------------------------------------------------------------
    # Operator controls
    # ------------------------------------------------------------------

    def pause(self, reason: str = "") -> None:
        """Pause all new trade entry."""
        if self.risk_manager:
            self.risk_manager.pause(reason)
        self._log_action(OperatorActionType.PAUSE, reason)
        logger.warning("[BotControl] PAUSED | reason: %s", reason)

    def resume(self) -> None:
        """Resume trading."""
        if self.risk_manager:
            self.risk_manager.resume()
        self._log_action(OperatorActionType.RESUME, "")
        logger.info("[BotControl] RESUMED")

    def flatten_all(self, reason: str = "operator_flatten") -> None:
        """
        Close all open positions at current market price (paper) or via exchange (live).
        NOTE: For live mode, this places real orders. Use with care.
        """
        if not self.engine:
            logger.warning("[BotControl] flatten_all: no engine")
            return

        positions = list(self.engine.open_positions)
        count = len(positions)
        if count == 0:
            logger.info("[BotControl] flatten_all: no open positions")
            return

        logger.warning("[BotControl] FLATTEN ALL: closing %d positions", count)

        for pos in positions:
            try:
                # Use a simulated close at entry price (flat) for paper mode
                # For live mode, this needs real market orders (not yet implemented here)
                pos.close(pos.entry_price, reason)
                if self.db:
                    self.db.upsert_trade(pos)
                if self.risk_manager:
                    self.risk_manager.record_closed_position(pos)
            except Exception as exc:
                logger.error("[BotControl] flatten error for %s: %s", pos.symbol, exc)

        self.engine.open_positions.clear()
        self._log_action(OperatorActionType.FLATTEN_ALL, f"Closed {count} positions")
        logger.info("[BotControl] Flatten complete: %d positions closed", count)

    def kill(self, reason: str) -> None:
        """Activate kill switch — no new trades accepted."""
        if self.risk_manager:
            self.risk_manager._kill_switch_active = True
            self.risk_manager._kill_switch_reason = reason
        self._log_action(OperatorActionType.KILL_SWITCH, reason)
        if self.db:
            try:
                self.db.insert_error_raw("kill_switch", reason, level="kill_switch")
            except Exception:
                pass
        logger.error("[BotControl] KILL SWITCH: %s", reason)

    def record_iteration(self) -> None:
        """Call at the end of each bot cycle."""
        self.total_iterations += 1
        self.last_run_time = datetime.utcnow()

    def record_trade_opened(self) -> None:
        self.total_trades_opened += 1

    def record_trade_closed(self) -> None:
        self.total_trades_closed += 1

    def record_error(self) -> None:
        self.total_errors += 1

    # ------------------------------------------------------------------
    # Status reporting
    # ------------------------------------------------------------------

    def get_status(self) -> dict:
        """Full status dict for Telegram and dashboard."""
        rm = self.risk_manager
        balance = rm.current_balance if rm else self.config.initial_balance
        initial = rm.initial_balance if rm else self.config.initial_balance
        pnl = balance - initial
        pnl_pct = pnl / initial * 100 if initial > 0 else 0.0
        dd_pct = rm.current_drawdown_pct * 100 if rm else 0.0

        open_count = len(self.open_positions)

        # Pending approvals from DB
        pending_count = 0
        if self.db:
            try:
                pending_df = self.db.get_pending_approvals()
                pending_count = len(pending_df)
            except Exception:
                pass

        safety = rm.safety_status() if rm else {}

        return {
            "mode": self._current_mode.value,
            "version": self.VERSION,
            "startup_time": self.startup_time.isoformat(),
            "uptime_str": self.uptime_str,
            "last_run_time": self.last_run_time.isoformat() if self.last_run_time else None,
            "total_iterations": self.total_iterations,
            "balance": round(balance, 4),
            "initial_balance": initial,
            "pnl": round(pnl, 4),
            "pnl_pct": round(pnl_pct, 2),
            "open_positions": open_count,
            "drawdown_pct": round(dd_pct, 2),
            "is_paused": self.is_paused,
            "is_killed": self.is_killed,
            "pending_approvals": pending_count,
            "total_trades_opened": self.total_trades_opened,
            "total_trades_closed": self.total_trades_closed,
            "total_errors": self.total_errors,
            "safety": safety,
        }

    def get_positions_summary(self) -> list[dict]:
        """List of open positions as dicts."""
        result = []
        for p in self.open_positions:
            result.append({
                "id": p.position_id,
                "symbol": p.symbol,
                "direction": p.direction.value,
                "entry_price": p.entry_price,
                "stop_loss": p.stop_loss,
                "take_profit": p.take_profit,
                "size": p.size,
                "notional": p.notional_value(),
                "opened_at": p.opened_at.isoformat(),
                "strategy": p.strategy_name,
                "mode": p.mode,
            })
        return result

    def mode_safety_checks(self) -> list[dict]:
        """
        Return a list of safety checks with pass/fail status.
        Used by dashboard 'Safety Status' panel.
        """
        checks = []

        def chk(name: str, passed: bool, message: str, severity: str = "critical") -> None:
            checks.append({
                "name": name,
                "passed": passed,
                "message": message,
                "severity": severity,
            })

        mode = self._current_mode
        cfg = self.config
        rm = self.risk_manager

        chk("Trading mode", True, f"Mode: {mode.value.upper()}", "info")

        creds_ok = not cfg.requires_exchange_credentials() or cfg.has_exchange_credentials()
        if cfg.has_exchange_credentials():
            creds_msg = f"API_KEY and API_SECRET present"
        elif cfg.requires_exchange_credentials():
            creds_msg = "Missing API credentials (required for live/semi_auto_live)"
        else:
            creds_msg = "Not required in paper mode"
        chk("Exchange credentials", creds_ok, creds_msg)

        chk(
            "Telegram configured",
            cfg.has_telegram(),
            "Telegram bot configured" if cfg.has_telegram()
            else "Telegram not configured (required for semi_auto_live approvals)",
            "critical" if mode == TradingMode.SEMI_AUTO_LIVE else "warning",
        )

        if mode == TradingMode.LIVE:
            chk(
                "Live mode unlock",
                cfg.is_live_unlocked(),
                "LIVE_MODE_UNLOCK set correctly" if cfg.is_live_unlocked()
                else "LIVE_MODE_UNLOCK missing — autonomous live execution blocked",
            )

        if rm:
            chk(
                "Kill switch",
                not rm.is_killed,
                "No kill switch active" if not rm.is_killed
                else f"KILL SWITCH ACTIVE: {rm._kill_switch_reason}",
            )
            chk(
                "Drawdown",
                rm.current_drawdown_pct < cfg.max_drawdown_pct,
                f"Drawdown {rm.current_drawdown_pct*100:.1f}% / limit {cfg.max_drawdown_pct*100:.0f}%",
                "warning",
            )
            chk(
                "Trading pause",
                not rm.is_paused,
                "Trading active" if not rm.is_paused else f"PAUSED: {rm._pause_reason}",
                "warning",
            )
            chk(
                "Loss streak",
                not rm.in_loss_streak_cooldown,
                f"Loss streak: {rm.consecutive_losses} (max {cfg.max_consecutive_losses})",
                "warning",
            )

        return checks

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log_action(self, action_type: OperatorActionType, detail: str = "") -> None:
        action = OperatorAction(action_type=action_type, detail=detail, operator="system")
        if self.db:
            try:
                self.db.insert_operator_action(action)
            except Exception as exc:
                logger.warning("[BotControl] DB operator action failed: %s", exc)
