"""
app/db.py — SQLite persistence layer (v0.5.0)

Full audit trail for operator-grade trading system:
  - signals, regime decisions, strategy decisions
  - risk rejections (with check names)
  - approvals / rejections / expirations
  - trades, fills / execution attempts
  - open and closed positions
  - operator actions, mode changes
  - bot run summaries
  - errors / kill-switch events

All writes are INSERT-only or UPSERT — no data is ever deleted programmatically.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator, Optional

logger = logging.getLogger(__name__)

import pandas as pd

from app.types import (
    ApprovalRequest,
    ApprovalStatus,
    ExecutionError,
    OperatorAction,
    Position,
    PositionStatus,
    RiskRejection,
)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA = """
-- Market regime snapshots
CREATE TABLE IF NOT EXISTS regime_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT    NOT NULL,
    symbol     TEXT    NOT NULL,
    regime     TEXT    NOT NULL,
    direction  TEXT    NOT NULL,
    confidence REAL    NOT NULL DEFAULT 0.0,
    adx        REAL,
    atr_ratio  REAL,
    bb_width   REAL,
    reason     TEXT
);

-- All generated signals (including NONE)
CREATE TABLE IF NOT EXISTS signals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    regime        TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    direction     TEXT NOT NULL,
    entry_price   REAL NOT NULL,
    stop_loss     REAL,
    take_profit   REAL,
    confidence    REAL NOT NULL DEFAULT 1.0,
    reason        TEXT
);

-- Trade positions (open and closed)
CREATE TABLE IF NOT EXISTS trades (
    id            TEXT PRIMARY KEY,
    opened_at     TEXT NOT NULL,
    closed_at     TEXT,
    symbol        TEXT NOT NULL,
    direction     TEXT NOT NULL,
    entry_price   REAL NOT NULL,
    exit_price    REAL,
    size          REAL NOT NULL,
    pnl           REAL DEFAULT 0.0,
    pnl_pct       REAL DEFAULT 0.0,
    fee_entry     REAL DEFAULT 0.0,
    fee_exit      REAL DEFAULT 0.0,
    slippage      REAL DEFAULT 0.0,
    stop_loss     REAL,
    take_profit   REAL,
    strategy_name TEXT,
    close_reason  TEXT,
    status        TEXT NOT NULL DEFAULT 'OPEN',
    mode          TEXT NOT NULL DEFAULT 'paper',
    approval_id   TEXT
);

-- Bot run snapshots (per symbol per cycle)
CREATE TABLE IF NOT EXISTS bot_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                TEXT NOT NULL,
    symbol            TEXT NOT NULL,
    regime            TEXT NOT NULL,
    direction         TEXT NOT NULL,
    regime_confidence REAL DEFAULT 0.0,
    signal_direction  TEXT,
    risk_approved     INTEGER DEFAULT 0,
    balance           REAL NOT NULL,
    open_positions    INTEGER NOT NULL DEFAULT 0,
    notes             TEXT
);

-- Approval requests and outcomes
CREATE TABLE IF NOT EXISTS approvals (
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    resolved_at     TEXT,
    symbol          TEXT NOT NULL,
    direction       TEXT NOT NULL,
    entry_price     REAL NOT NULL,
    stop_loss       REAL NOT NULL,
    take_profit     REAL,
    size            REAL NOT NULL,
    regime          TEXT NOT NULL,
    strategy_name   TEXT NOT NULL,
    confidence      REAL NOT NULL DEFAULT 0.0,
    risk_pct        REAL NOT NULL DEFAULT 0.0,
    rr_ratio        REAL,
    reason          TEXT,
    status          TEXT NOT NULL DEFAULT 'pending',
    telegram_msg_id INTEGER,
    operator_note   TEXT
);

-- Operator actions (pause, resume, flatten, etc.)
CREATE TABLE IF NOT EXISTS operator_actions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    action      TEXT NOT NULL,
    detail      TEXT,
    operator    TEXT DEFAULT 'telegram',
    action_id   TEXT
);

-- Mode change history
CREATE TABLE IF NOT EXISTS mode_changes (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,
    from_mode    TEXT NOT NULL,
    to_mode      TEXT NOT NULL,
    reason       TEXT,
    triggered_by TEXT DEFAULT 'system'
);

-- Detailed risk rejections
CREATE TABLE IF NOT EXISTS risk_rejections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    direction   TEXT NOT NULL,
    strategy    TEXT NOT NULL,
    entry_price REAL NOT NULL,
    reason      TEXT NOT NULL,
    check_name  TEXT NOT NULL
);

-- Execution errors and kill-switch events
CREATE TABLE IF NOT EXISTS errors (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    level       TEXT NOT NULL,
    source      TEXT NOT NULL,
    message     TEXT NOT NULL,
    traceback   TEXT
);

-- Fill records (each execution attempt)
CREATE TABLE IF NOT EXISTS fills (
    id              TEXT PRIMARY KEY,
    trade_id        TEXT NOT NULL,
    ts              TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    direction       TEXT NOT NULL,
    requested_price REAL NOT NULL,
    fill_price      REAL NOT NULL,
    requested_size  REAL NOT NULL,
    fill_size       REAL NOT NULL,
    fee             REAL NOT NULL DEFAULT 0.0,
    slippage        REAL NOT NULL DEFAULT 0.0,
    fill_type       TEXT NOT NULL,
    fill_source     TEXT NOT NULL DEFAULT 'paper',
    status          TEXT NOT NULL DEFAULT 'filled'
);

-- Session-level summaries (per bot run / iteration)
CREATE TABLE IF NOT EXISTS session_summaries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    mode          TEXT NOT NULL,
    symbols       TEXT NOT NULL,
    duration_sec  REAL NOT NULL DEFAULT 0.0,
    cycles        INTEGER NOT NULL DEFAULT 1,
    balance_start REAL NOT NULL,
    balance_end   REAL NOT NULL,
    trades_opened INTEGER NOT NULL DEFAULT 0,
    trades_closed INTEGER NOT NULL DEFAULT 0,
    net_pnl       REAL NOT NULL DEFAULT 0.0,
    errors_count  INTEGER NOT NULL DEFAULT 0,
    summary_text  TEXT
);

-- Indices for dashboard queries
CREATE INDEX IF NOT EXISTS idx_trades_symbol    ON trades        (symbol);
CREATE INDEX IF NOT EXISTS idx_trades_status    ON trades        (status);
CREATE INDEX IF NOT EXISTS idx_trades_opened    ON trades        (opened_at);
CREATE INDEX IF NOT EXISTS idx_regime_symbol    ON regime_log    (symbol);
CREATE INDEX IF NOT EXISTS idx_regime_ts        ON regime_log    (ts);
CREATE INDEX IF NOT EXISTS idx_bot_runs_symbol  ON bot_runs      (symbol);
CREATE INDEX IF NOT EXISTS idx_bot_runs_ts      ON bot_runs      (ts);
CREATE INDEX IF NOT EXISTS idx_signals_ts       ON signals       (ts);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals     (status);
CREATE INDEX IF NOT EXISTS idx_errors_ts        ON errors        (ts);
CREATE INDEX IF NOT EXISTS idx_risk_rej_ts      ON risk_rejections (ts);
"""


# ---------------------------------------------------------------------------
# Database class
# ---------------------------------------------------------------------------

class Database:
    """
    Thin SQLite wrapper. WAL mode for concurrent reads from dashboard.
    All public write methods are safe to call from the single bot loop thread.
    Dashboard reads use separate read-only connections.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            # Migrate: add columns that were added after initial release
            self._migrate(conn)

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Add missing columns to existing tables (idempotent)."""
        existing = {
            row[1]
            for row in conn.execute("PRAGMA table_info(trades)").fetchall()
        }
        for col, definition in [
            ("mode", "TEXT NOT NULL DEFAULT 'paper'"),
            ("approval_id", "TEXT"),
            ("stop_loss", "REAL"),
            ("take_profit", "REAL"),
        ]:
            if col not in existing:
                conn.execute(f"ALTER TABLE trades ADD COLUMN {col} {definition}")
                logger.info("DB migration: added trades.%s", col)

    def health_check(self) -> bool:
        """Return True if DB is accessible and writable."""
        try:
            with self._conn() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Write: regime
    # ------------------------------------------------------------------

    def insert_regime(
        self,
        symbol: str,
        regime: str,
        direction: str,
        confidence: float,
        adx: Optional[float] = None,
        atr_ratio: Optional[float] = None,
        bb_width: Optional[float] = None,
        reason: str = "",
    ) -> None:
        sql = """
        INSERT INTO regime_log
            (ts, symbol, regime, direction, confidence, adx, atr_ratio, bb_width, reason)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                datetime.utcnow().isoformat(),
                symbol, regime, direction, confidence,
                adx, atr_ratio, bb_width, reason,
            ))

    # ------------------------------------------------------------------
    # Write: signals
    # ------------------------------------------------------------------

    def insert_signal(
        self,
        symbol: str,
        regime: str,
        strategy_name: str,
        direction: str,
        entry_price: float,
        stop_loss: Optional[float],
        take_profit: Optional[float],
        confidence: float,
        reason: str = "",
    ) -> None:
        sql = """
        INSERT INTO signals
            (ts, symbol, regime, strategy_name, direction,
             entry_price, stop_loss, take_profit, confidence, reason)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                datetime.utcnow().isoformat(),
                symbol, regime, strategy_name, direction,
                entry_price, stop_loss, take_profit, confidence, reason,
            ))

    # ------------------------------------------------------------------
    # Write: trades
    # ------------------------------------------------------------------

    def upsert_trade(self, position: Position) -> None:
        """Insert or update a trade record from a Position object."""
        cost_basis = position.entry_price * position.size
        pnl_pct = (position.pnl / cost_basis) if cost_basis > 0 else 0.0
        sql = """
        INSERT INTO trades
            (id, opened_at, closed_at, symbol, direction, entry_price,
             exit_price, size, pnl, pnl_pct, fee_entry, fee_exit,
             slippage, stop_loss, take_profit, strategy_name, close_reason,
             status, mode, approval_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            closed_at    = excluded.closed_at,
            exit_price   = excluded.exit_price,
            pnl          = excluded.pnl,
            pnl_pct      = excluded.pnl_pct,
            fee_exit     = excluded.fee_exit,
            close_reason = excluded.close_reason,
            status       = excluded.status
        """
        with self._conn() as conn:
            conn.execute(sql, (
                position.position_id,
                position.opened_at.isoformat(),
                position.closed_at.isoformat() if position.closed_at else None,
                position.symbol,
                position.direction.value,
                position.entry_price,
                position.exit_price,
                position.size,
                position.pnl,
                pnl_pct,
                position.fee_entry,
                position.fee_exit,
                position.slippage,
                position.stop_loss,
                position.take_profit,
                position.strategy_name,
                position.close_reason,
                position.status.name,
                getattr(position, "mode", "paper"),
                getattr(position, "approval_id", None),
            ))

    # ------------------------------------------------------------------
    # Write: fills
    # ------------------------------------------------------------------

    def insert_fill(
        self,
        trade_id: str,
        symbol: str,
        direction: str,
        requested_price: float,
        fill_price: float,
        requested_size: float,
        fill_size: float,
        fee: float,
        slippage: float,
        fill_type: str,  # entry | exit
        fill_source: str = "paper",
        status: str = "filled",
    ) -> None:
        import uuid
        fill_id = uuid.uuid4().hex[:16]
        sql = """
        INSERT INTO fills
            (id, trade_id, ts, symbol, direction, requested_price, fill_price,
             requested_size, fill_size, fee, slippage, fill_type, fill_source, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                fill_id, trade_id, datetime.utcnow().isoformat(),
                symbol, direction, requested_price, fill_price,
                requested_size, fill_size, fee, slippage,
                fill_type, fill_source, status,
            ))

    # ------------------------------------------------------------------
    # Write: bot runs
    # ------------------------------------------------------------------

    def insert_run(
        self,
        symbol: str,
        regime: str,
        direction: str,
        regime_confidence: float,
        signal_direction: str,
        risk_approved: bool,
        balance: float,
        open_positions: int,
        notes: str = "",
    ) -> None:
        sql = """
        INSERT INTO bot_runs
            (ts, symbol, regime, direction, regime_confidence,
             signal_direction, risk_approved, balance, open_positions, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                datetime.utcnow().isoformat(),
                symbol, regime, direction, regime_confidence,
                signal_direction, int(risk_approved),
                balance, open_positions, notes,
            ))

    # ------------------------------------------------------------------
    # Write: approvals
    # ------------------------------------------------------------------

    def insert_approval(self, req: ApprovalRequest) -> None:
        """Persist a new approval request."""
        sql = """
        INSERT OR IGNORE INTO approvals
            (id, created_at, symbol, direction, entry_price, stop_loss, take_profit,
             size, regime, strategy_name, confidence, risk_pct, rr_ratio, reason,
             status, telegram_msg_id, operator_note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                req.approval_id,
                req.created_at.isoformat(),
                req.symbol,
                req.direction.value,
                req.entry_price,
                req.stop_loss,
                req.take_profit,
                req.size,
                req.regime,
                req.strategy_name,
                req.confidence,
                req.risk_pct,
                req.rr_ratio,
                req.reason,
                req.status.value,
                req.telegram_msg_id,
                req.operator_note,
            ))

    def update_approval_status(
        self,
        approval_id: str,
        status: ApprovalStatus,
        operator_note: str = "",
    ) -> None:
        """Update approval outcome."""
        sql = """
        UPDATE approvals
        SET status = ?, resolved_at = ?, operator_note = ?
        WHERE id = ?
        """
        with self._conn() as conn:
            conn.execute(sql, (
                status.value,
                datetime.utcnow().isoformat(),
                operator_note,
                approval_id,
            ))

    # ------------------------------------------------------------------
    # Write: operator actions
    # ------------------------------------------------------------------

    def insert_operator_action(self, action: OperatorAction) -> None:
        sql = """
        INSERT INTO operator_actions (ts, action, detail, operator, action_id)
        VALUES (?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                action.ts.isoformat(),
                action.action_type.value,
                action.detail,
                action.operator,
                action.action_id,
            ))

    # ------------------------------------------------------------------
    # Write: mode changes
    # ------------------------------------------------------------------

    def insert_mode_change(
        self,
        from_mode: str,
        to_mode: str,
        reason: str = "",
        triggered_by: str = "system",
    ) -> None:
        sql = """
        INSERT INTO mode_changes (ts, from_mode, to_mode, reason, triggered_by)
        VALUES (?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                datetime.utcnow().isoformat(),
                from_mode, to_mode, reason, triggered_by,
            ))

    # ------------------------------------------------------------------
    # Write: risk rejections
    # ------------------------------------------------------------------

    def insert_risk_rejection(self, rejection: RiskRejection) -> None:
        sql = """
        INSERT INTO risk_rejections (ts, symbol, direction, strategy, entry_price, reason, check_name)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                rejection.ts.isoformat(),
                rejection.symbol,
                rejection.direction,
                rejection.strategy,
                rejection.entry_price,
                rejection.reason,
                rejection.check_name,
            ))

    # ------------------------------------------------------------------
    # Write: errors
    # ------------------------------------------------------------------

    def insert_error(self, error: ExecutionError) -> None:
        sql = """
        INSERT INTO errors (ts, level, source, message, traceback)
        VALUES (?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                error.ts.isoformat(),
                error.level,
                error.source,
                error.message,
                error.traceback_str,
            ))

    def insert_error_raw(
        self,
        source: str,
        message: str,
        level: str = "error",
        traceback_str: Optional[str] = None,
    ) -> None:
        sql = """
        INSERT INTO errors (ts, level, source, message, traceback)
        VALUES (?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                datetime.utcnow().isoformat(),
                level, source, message, traceback_str,
            ))

    # ------------------------------------------------------------------
    # Write: session summaries
    # ------------------------------------------------------------------

    def insert_session_summary(
        self,
        mode: str,
        symbols: str,
        duration_sec: float,
        balance_start: float,
        balance_end: float,
        trades_opened: int = 0,
        trades_closed: int = 0,
        net_pnl: float = 0.0,
        errors_count: int = 0,
        cycles: int = 1,
        summary_text: str = "",
    ) -> None:
        sql = """
        INSERT INTO session_summaries
            (ts, mode, symbols, duration_sec, cycles, balance_start, balance_end,
             trades_opened, trades_closed, net_pnl, errors_count, summary_text)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._conn() as conn:
            conn.execute(sql, (
                datetime.utcnow().isoformat(),
                mode, symbols, duration_sec, cycles,
                balance_start, balance_end,
                trades_opened, trades_closed, net_pnl,
                errors_count, summary_text,
            ))

    # ------------------------------------------------------------------
    # Read: trades
    # ------------------------------------------------------------------

    def get_trades(
        self,
        symbol: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 500,
    ) -> pd.DataFrame:
        parts = []
        params: list = []
        if symbol:
            parts.append("symbol = ?")
            params.append(symbol)
        if status:
            parts.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(parts)) if parts else ""
        sql = f"SELECT * FROM trades {where} ORDER BY opened_at DESC LIMIT ?"
        params.append(limit)
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def get_open_trades(self) -> pd.DataFrame:
        return self.get_trades(status="OPEN", limit=100)

    # ------------------------------------------------------------------
    # Read: regime log
    # ------------------------------------------------------------------

    def get_regime_log(
        self,
        symbol: Optional[str] = None,
        limit: int = 300,
    ) -> pd.DataFrame:
        where = "WHERE symbol = ?" if symbol else ""
        params: list = ([symbol, limit] if symbol else [limit])
        sql = f"SELECT * FROM regime_log {where} ORDER BY ts DESC LIMIT ?"
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def get_latest_regime_per_symbol(self) -> pd.DataFrame:
        sql = """
        SELECT r.*
        FROM regime_log r
        INNER JOIN (
            SELECT symbol, MAX(ts) AS max_ts FROM regime_log GROUP BY symbol
        ) latest ON r.symbol = latest.symbol AND r.ts = latest.max_ts
        """
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn)

    # ------------------------------------------------------------------
    # Read: bot runs
    # ------------------------------------------------------------------

    def get_runs(
        self,
        symbol: Optional[str] = None,
        limit: int = 200,
    ) -> pd.DataFrame:
        where = "WHERE symbol = ?" if symbol else ""
        params: list = ([symbol, limit] if symbol else [limit])
        sql = f"SELECT * FROM bot_runs {where} ORDER BY ts DESC LIMIT ?"
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=params)

    # ------------------------------------------------------------------
    # Read: approvals
    # ------------------------------------------------------------------

    def get_pending_approvals(self) -> pd.DataFrame:
        sql = "SELECT * FROM approvals WHERE status = 'pending' ORDER BY created_at DESC"
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn)

    def get_approvals(self, limit: int = 100) -> pd.DataFrame:
        sql = "SELECT * FROM approvals ORDER BY created_at DESC LIMIT ?"
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=[limit])

    # ------------------------------------------------------------------
    # Read: risk rejections
    # ------------------------------------------------------------------

    def get_risk_rejections(self, limit: int = 100) -> pd.DataFrame:
        sql = "SELECT * FROM risk_rejections ORDER BY ts DESC LIMIT ?"
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=[limit])

    # ------------------------------------------------------------------
    # Read: operator actions
    # ------------------------------------------------------------------

    def get_operator_actions(self, limit: int = 50) -> pd.DataFrame:
        sql = "SELECT * FROM operator_actions ORDER BY ts DESC LIMIT ?"
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=[limit])

    # ------------------------------------------------------------------
    # Read: errors
    # ------------------------------------------------------------------

    def get_errors(self, limit: int = 50, level: Optional[str] = None) -> pd.DataFrame:
        where = f"WHERE level = '{level}'" if level else ""
        sql = f"SELECT * FROM errors {where} ORDER BY ts DESC LIMIT ?"
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=[limit])

    # ------------------------------------------------------------------
    # Read: signals
    # ------------------------------------------------------------------

    def get_signals(self, limit: int = 100, symbol: Optional[str] = None) -> pd.DataFrame:
        where = "WHERE symbol = ?" if symbol else ""
        params: list = ([symbol, limit] if symbol else [limit])
        sql = f"SELECT * FROM signals {where} ORDER BY ts DESC LIMIT ?"
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=params)

    # ------------------------------------------------------------------
    # Read: session summaries
    # ------------------------------------------------------------------

    def get_session_summaries(self, limit: int = 20) -> pd.DataFrame:
        sql = "SELECT * FROM session_summaries ORDER BY ts DESC LIMIT ?"
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=[limit])

    # ------------------------------------------------------------------
    # Read: aggregates
    # ------------------------------------------------------------------

    def get_summary_stats(self, symbol: Optional[str] = None) -> dict:
        where = "WHERE status = 'CLOSED'"
        params: list = []
        if symbol:
            where += " AND symbol = ?"
            params.append(symbol)
        sql = f"""
        SELECT
            COUNT(*)                                                AS total_trades,
            COALESCE(SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END), 0) AS wins,
            COALESCE(SUM(CASE WHEN pnl <= 0 THEN 1 ELSE 0 END), 0) AS losses,
            COALESCE(SUM(pnl), 0.0)                                AS total_pnl,
            COALESCE(SUM(fee_entry + fee_exit), 0.0)               AS total_fees,
            COALESCE(MIN(pnl), 0.0)                                AS worst_trade,
            COALESCE(MAX(pnl), 0.0)                                AS best_trade,
            COALESCE(AVG(pnl), 0.0)                                AS avg_pnl
        FROM trades
        {where}
        """
        with sqlite3.connect(self.path) as conn:
            row = conn.execute(sql, params).fetchone()
        if not row:
            return {}
        keys = ["total_trades", "wins", "losses", "total_pnl",
                "total_fees", "worst_trade", "best_trade", "avg_pnl"]
        return dict(zip(keys, row))

    def get_balance_series(self, limit: int = 500) -> pd.DataFrame:
        sql = """
        SELECT ts, symbol, balance
        FROM bot_runs
        ORDER BY ts DESC
        LIMIT ?
        """
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=[limit])

    def get_daily_pnl(self, symbol: Optional[str] = None) -> pd.DataFrame:
        where = "WHERE status = 'CLOSED'"
        params: list = []
        if symbol:
            where += " AND symbol = ?"
            params.append(symbol)
        sql = f"""
        SELECT
            DATE(closed_at) AS trade_date,
            symbol,
            SUM(pnl)        AS daily_pnl,
            COUNT(*)        AS trade_count
        FROM trades
        {where}
        GROUP BY DATE(closed_at), symbol
        ORDER BY trade_date DESC
        """
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def get_symbols(self) -> list[str]:
        sql = "SELECT DISTINCT symbol FROM bot_runs ORDER BY symbol"
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute(sql).fetchall()
        return [r[0] for r in rows]

    def get_exposure_by_symbol(self) -> pd.DataFrame:
        """Notional exposure (entry_price * size) for all open trades by symbol."""
        sql = """
        SELECT symbol,
               COUNT(*) AS positions,
               SUM(entry_price * size) AS notional,
               SUM(fee_entry) AS fees_paid
        FROM trades
        WHERE status = 'OPEN'
        GROUP BY symbol
        ORDER BY notional DESC
        """
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(sql, conn)

    def get_open_positions_as_objects(self) -> "list[Position]":
        """
        Load open positions from DB as Position objects.
        Used to restore in-memory state after bot restart.
        Stop-loss values are restored from the trades table.
        """
        from app.types import Position, PositionStatus, SignalDirection

        sql = "SELECT * FROM trades WHERE status = 'OPEN' ORDER BY opened_at ASC"
        with self._conn() as conn:
            rows = conn.execute(sql).fetchall()

        positions: list[Position] = []
        for row in rows:
            try:
                direction = SignalDirection(row["direction"])
                pos = Position(
                    symbol=row["symbol"],
                    direction=direction,
                    entry_price=float(row["entry_price"]),
                    size=float(row["size"]),
                    stop_loss=float(row["stop_loss"]) if row["stop_loss"] else 0.0,
                    take_profit=float(row["take_profit"]) if row["take_profit"] else None,
                    status=PositionStatus.OPEN,
                    opened_at=datetime.fromisoformat(row["opened_at"]),
                    strategy_name=row["strategy_name"] or "unknown",
                    fee_entry=float(row["fee_entry"] or 0),
                    fee_exit=float(row["fee_exit"] or 0),
                    slippage=float(row["slippage"] or 0),
                    mode=row["mode"] or "paper",
                )
                pos.position_id = row["id"]
                if row["approval_id"]:
                    pos.approval_id = row["approval_id"]
                positions.append(pos)
            except Exception as exc:
                logger.warning("Failed to restore position %s: %s", row["id"], exc)

        return positions

    def get_realized_stats(self) -> dict:
        """
        Return aggregate stats from closed trades for RiskManager state restoration.
        Returns total realized PnL and count of closed trades.
        """
        sql = """
        SELECT
            COALESCE(SUM(pnl), 0.0) AS total_pnl,
            COUNT(*)                AS closed_count
        FROM trades
        WHERE status = 'CLOSED'
        """
        with self._conn() as conn:
            row = conn.execute(sql).fetchone()
        return {
            "total_pnl": float(row[0]) if row else 0.0,
            "closed_count": int(row[1]) if row else 0,
        }

    def get_portfolio_metrics(self, initial_balance: float = 10_000.0) -> dict:
        """
        Compute portfolio-level performance metrics from closed trades.
        Returns dict with: sharpe_ratio, profit_factor, max_drawdown_usd,
        max_drawdown_pct, calmar_ratio, avg_trade_duration_hours, total_closed_trades.
        """
        import math
        import statistics

        with sqlite3.connect(self.path) as conn:
            rows = conn.execute(
                "SELECT pnl FROM trades WHERE status = 'CLOSED' ORDER BY closed_at ASC"
            ).fetchall()
            avg_dur_row = conn.execute(
                """SELECT AVG((julianday(closed_at) - julianday(opened_at)) * 24)
                   FROM trades
                   WHERE status = 'CLOSED' AND closed_at IS NOT NULL AND opened_at IS NOT NULL"""
            ).fetchone()
            daily_rows = conn.execute(
                """SELECT DATE(closed_at) AS d, SUM(pnl)
                   FROM trades
                   WHERE status = 'CLOSED' AND closed_at IS NOT NULL
                   GROUP BY d
                   ORDER BY d ASC"""
            ).fetchall()

        pnl_series = [r[0] for r in rows if r[0] is not None]
        n_trades = len(pnl_series)

        if n_trades == 0:
            return {
                "sharpe_ratio": None,
                "profit_factor": None,
                "max_drawdown_usd": 0.0,
                "max_drawdown_pct": 0.0,
                "calmar_ratio": None,
                "avg_trade_duration_hours": None,
                "total_closed_trades": 0,
                "win_rate": 0.0,
            }

        gross_wins = sum(p for p in pnl_series if p > 0)
        gross_losses = sum(abs(p) for p in pnl_series if p < 0)
        profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else None

        wins = sum(1 for p in pnl_series if p > 0)
        win_rate = wins / n_trades

        peak = 0.0
        max_dd = 0.0
        cum = 0.0
        for p in pnl_series:
            cum += p
            if cum > peak:
                peak = cum
            dd = peak - cum
            if dd > max_dd:
                max_dd = dd
        max_dd_pct = max_dd / initial_balance if initial_balance > 0 else 0.0

        daily_returns = [(dpnl / initial_balance) for _, dpnl in daily_rows if dpnl is not None]
        sharpe = None
        if len(daily_returns) >= 2:
            try:
                std = statistics.stdev(daily_returns)
                if std > 0:
                    mean_ret = statistics.mean(daily_returns)
                    sharpe = round((mean_ret / std) * math.sqrt(252), 4)
            except Exception:
                pass

        calmar = None
        if len(daily_rows) >= 1 and max_dd_pct > 0:
            n_days = max(1, len(daily_rows))
            total_pnl = sum(pnl_series)
            ann_return = (total_pnl / initial_balance) * (252 / n_days)
            calmar = round(ann_return / max_dd_pct, 4)

        avg_dur = avg_dur_row[0] if avg_dur_row and avg_dur_row[0] is not None else None

        return {
            "sharpe_ratio": sharpe,
            "profit_factor": round(profit_factor, 4) if profit_factor is not None else None,
            "max_drawdown_usd": round(max_dd, 4),
            "max_drawdown_pct": round(max_dd_pct, 6),
            "calmar_ratio": calmar,
            "avg_trade_duration_hours": round(avg_dur, 2) if avg_dur is not None else None,
            "total_closed_trades": n_trades,
            "win_rate": round(win_rate, 4),
        }
