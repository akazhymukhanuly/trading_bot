"""
app/types.py — Shared data types (v0.5.0)

All core data structures used between modules.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Optional


# ---------------------------------------------------------------------------
# Market Regimes
# ---------------------------------------------------------------------------

class RegimeType(Enum):
    TREND = "trend"
    RANGE = "range"
    HIGH_VOLATILITY = "high_vol"
    NO_TRADE = "no_trade"


class TrendDirection(Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


# ---------------------------------------------------------------------------
# Market Data
# ---------------------------------------------------------------------------

@dataclass
class Candle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    symbol: str = "UNKNOWN"

    @property
    def body_size(self) -> float:
        return abs(self.close - self.open)

    @property
    def range_size(self) -> float:
        return self.high - self.low


@dataclass
class MarketSnapshot:
    candle: Candle
    atr: float = 0.0
    adx: float = 0.0
    bb_width: float = 0.0
    ema_fast: float = 0.0
    ema_slow: float = 0.0
    volume_ratio: float = 1.0


# ---------------------------------------------------------------------------
# Trade Signals
# ---------------------------------------------------------------------------

class SignalDirection(Enum):
    LONG = "long"
    SHORT = "short"
    CLOSE = "close"
    NONE = "none"


@dataclass
class Signal:
    direction: SignalDirection
    entry_price: float
    stop_loss: float
    take_profit: Optional[float] = None
    confidence: float = 1.0
    strategy_name: str = "unknown"
    reason: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    symbol: str = ""

    @property
    def risk_per_unit(self) -> float:
        return abs(self.entry_price - self.stop_loss)

    @property
    def rr_ratio(self) -> Optional[float]:
        if self.take_profit is None or self.risk_per_unit == 0:
            return None
        reward = abs(self.take_profit - self.entry_price)
        return reward / self.risk_per_unit

    def is_actionable(self) -> bool:
        return self.direction not in (SignalDirection.NONE,) and self.stop_loss > 0

    def age_seconds(self) -> float:
        return (datetime.utcnow() - self.timestamp).total_seconds()

    def is_stale(self, max_age_seconds: float) -> bool:
        return self.age_seconds() > max_age_seconds


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

class PositionStatus(Enum):
    OPEN = auto()
    CLOSED = auto()
    CANCELLED = auto()


@dataclass
class Position:
    symbol: str
    direction: SignalDirection
    entry_price: float
    size: float
    stop_loss: float
    take_profit: Optional[float] = None
    status: PositionStatus = PositionStatus.OPEN
    opened_at: datetime = field(default_factory=datetime.utcnow)
    closed_at: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: float = 0.0
    strategy_name: str = "unknown"
    position_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    fee_entry: float = 0.0
    fee_exit: float = 0.0
    slippage: float = 0.0
    close_reason: str = ""
    mode: str = "paper"           # paper | semi_auto_live | live
    approval_id: Optional[str] = None  # Linked approval request if semi_auto_live

    def close(self, exit_price: float, reason: str = "") -> None:
        """Close position at given price, computing net P&L."""
        self.exit_price = exit_price
        self.closed_at = datetime.utcnow()
        self.status = PositionStatus.CLOSED
        self.close_reason = reason
        multiplier = 1 if self.direction == SignalDirection.LONG else -1
        gross_pnl = multiplier * (exit_price - self.entry_price) * self.size
        self.pnl = gross_pnl - self.fee_entry - self.fee_exit

    def notional_value(self) -> float:
        """Current notional exposure of this position."""
        return self.entry_price * self.size

    def unrealized_pnl(self, current_price: float) -> float:
        """Estimate unrealized P&L at current_price."""
        if self.status != PositionStatus.OPEN or current_price <= 0:
            return 0.0
        multiplier = 1 if self.direction == SignalDirection.LONG else -1
        return multiplier * (current_price - self.entry_price) * self.size


# ---------------------------------------------------------------------------
# Trading Mode
# ---------------------------------------------------------------------------

class TradingMode(Enum):
    PAPER = "paper"                    # Simulation — default, always safe
    SEMI_AUTO_LIVE = "semi_auto_live"  # Real candidates, human approval required
    LIVE = "live"                      # Autonomous — blocked by default


# ---------------------------------------------------------------------------
# Approval Workflow
# ---------------------------------------------------------------------------

class ApprovalStatus(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


@dataclass
class ApprovalRequest:
    """A pending trade approval waiting for operator action."""
    approval_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    symbol: str = ""
    direction: SignalDirection = SignalDirection.NONE
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: Optional[float] = None
    size: float = 0.0
    regime: str = ""
    strategy_name: str = ""
    confidence: float = 0.0
    risk_pct: float = 0.0
    rr_ratio: Optional[float] = None
    reason: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    status: ApprovalStatus = ApprovalStatus.PENDING
    telegram_msg_id: Optional[int] = None
    operator_note: str = ""

    @property
    def is_pending(self) -> bool:
        return self.status == ApprovalStatus.PENDING

    def check_expiry(self) -> bool:
        """Returns True if the request has expired (updates status in place)."""
        if self.status != ApprovalStatus.PENDING:
            return False
        if self.expires_at and datetime.utcnow() > self.expires_at:
            self.status = ApprovalStatus.EXPIRED
            return True
        return False


# ---------------------------------------------------------------------------
# Operator Actions
# ---------------------------------------------------------------------------

class OperatorActionType(Enum):
    PAUSE = "pause"
    RESUME = "resume"
    FLATTEN_ALL = "flatten_all"
    APPROVE_TRADE = "approve_trade"
    REJECT_TRADE = "reject_trade"
    SET_MODE = "set_mode"
    KILL_SWITCH = "kill_switch"
    STATUS_REQUEST = "status_request"


@dataclass
class OperatorAction:
    action_type: OperatorActionType
    detail: str = ""
    operator: str = "telegram"
    ts: datetime = field(default_factory=datetime.utcnow)
    action_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


# ---------------------------------------------------------------------------
# Risk & Error Types
# ---------------------------------------------------------------------------

@dataclass
class RiskRejection:
    symbol: str
    direction: str
    strategy: str
    entry_price: float
    reason: str
    check_name: str
    ts: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ExecutionError:
    source: str
    message: str
    level: str = "error"             # error | kill_switch | warning
    traceback_str: Optional[str] = None
    ts: datetime = field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

@dataclass
class TradeSummary:
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    sharpe_ratio: Optional[float] = None
    start_balance: float = 0.0
    end_balance: float = 0.0
    total_fees: float = 0.0

    def compute_win_rate(self) -> None:
        if self.total_trades > 0:
            self.win_rate = self.winning_trades / self.total_trades
