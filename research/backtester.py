"""
research/backtester.py — Historical backtest with realistic fees & slippage

Replays OHLCV data, applies the rule-based strategy signals derived from
feature data, and optionally filters them with an ML model.

This is the research/offline backtest — not the live paper engine.
It operates on precomputed feature DataFrames (from features.build_features())
rather than live candles.

Signal generation in the backtester uses a simplified heuristic derived from
the same indicators used by the live strategies (EMA crossover, BB bands),
giving results comparable to live paper trading.

Fees & slippage:
    - Entry fee:       0.10% (taker)
    - Exit fee:        0.10% (taker)
    - Entry slippage:  0.05% (fill worse than close)
    - Exit slippage:   0.02% (TP/SL fills slightly worse)
    These are configurable and match the live paper defaults.

Output:
    BacktestResult with equity curve, trade log, and summary metrics.

Limitations:
    - Signals are detected from bar closes — no intra-bar price path modelling.
    - Stop-loss and take-profit are checked on the *next* bar's OHLC, not tick-by-tick.
    - Short selling is modelled but many spot exchanges don't allow it.
    - Backtest metrics (Sharpe, profit factor) overfit to the tested period.
      Always use out-of-sample (test split) data or walk-forward results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default cost model matching live paper engine defaults
_FEE_PCT = 0.001      # 0.10% taker fee per side
_ENTRY_SLIP = 0.0005  # 0.05% entry slippage
_EXIT_SLIP = 0.0002   # 0.02% exit slippage


@dataclass
class Trade:
    entry_ts: str
    exit_ts: str
    direction: Literal["long", "short"]
    entry_price: float
    exit_price: float
    size: float          # position size in base currency
    pnl: float           # net PnL in quote currency after fees
    fee_total: float
    slippage_total: float
    close_reason: Literal["tp", "sl", "end_of_data"]
    ml_filtered: bool    # True if ML gate was applied


@dataclass
class BacktestResult:
    symbol: str
    timeframe: str
    n_bars: int
    start_date: str
    end_date: str
    initial_balance: float
    final_balance: float
    total_pnl: float
    total_pnl_pct: float
    n_trades: int
    n_wins: int
    n_losses: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: Optional[float]
    max_drawdown_pct: float
    sharpe_ratio: Optional[float]
    total_fees: float
    total_slippage: float
    ml_filter_applied: bool
    ml_threshold: float
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)

    def summary(self) -> str:
        wl = f"{self.n_wins}W / {self.n_losses}L"
        pf = f"{self.profit_factor:.2f}" if self.profit_factor else "—"
        sr = f"{self.sharpe_ratio:.2f}" if self.sharpe_ratio else "—"
        ml_note = f" | ML gate={self.ml_threshold:.2f}" if self.ml_filter_applied else ""
        return (
            f"Backtest: {self.symbol} {self.timeframe} "
            f"({self.start_date} → {self.end_date}){ml_note}\n"
            f"  Balance:     ${self.initial_balance:.2f} → ${self.final_balance:.2f}"
            f"  ({self.total_pnl_pct:+.1f}%)\n"
            f"  Trades:      {self.n_trades} ({wl})  Win rate: {self.win_rate:.1%}\n"
            f"  Profit factor: {pf}  |  Sharpe: {sr}\n"
            f"  Max drawdown: {self.max_drawdown_pct:.1%}\n"
            f"  Avg win: ${self.avg_win:.4f}  |  Avg loss: ${self.avg_loss:.4f}\n"
            f"  Total fees: ${self.total_fees:.4f}  |  Slippage: ${self.total_slippage:.4f}\n"
            f"\n  ⚠ Backtest results reflect past conditions only."
        )


def run_backtest(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str = "1h",
    initial_balance: float = 500.0,
    risk_per_trade: float = 0.02,
    fee_pct: float = _FEE_PCT,
    entry_slip_pct: float = _ENTRY_SLIP,
    exit_slip_pct: float = _EXIT_SLIP,
    ml_model=None,           # optional: (clf, feature_names, threshold) tuple
    ml_threshold: float = 0.55,
    stop_atr_mult: float = 1.5,
    tp_atr_mult: float = 3.0,
) -> BacktestResult:
    """
    Run a backtest on the given feature DataFrame.

    Args:
        df:               Feature DataFrame from features.build_features()
                          Must include OHLCV columns and feat_* columns.
        symbol:           Symbol string (informational).
        timeframe:        Timeframe (informational).
        initial_balance:  Starting account balance in quote currency.
        risk_per_trade:   Fraction of balance to risk per trade (0.02 = 2%).
        fee_pct:          Taker fee per side.
        entry_slip_pct:   Entry slippage fraction.
        exit_slip_pct:    Exit slippage fraction.
        ml_model:         Optional (clf, feature_names, threshold) from trainer.load_model().
                          If provided, signals are passed through the ML gate.
        ml_threshold:     Probability threshold for ML gate (if ml_model is provided).
        stop_atr_mult:    ATR multiplier for stop-loss distance.
        tp_atr_mult:      ATR multiplier for take-profit distance.

    Returns:
        BacktestResult with full trade log and equity curve.
    """
    if len(df) < 60:
        raise ValueError("Need at least 60 bars for backtest")

    closes = df["close"].values.astype(float)
    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    n = len(df)

    ml_filter_applied = ml_model is not None
    trades: list[Trade] = []
    equity_curve: list[float] = []
    balance = initial_balance

    # Position state
    in_trade = False
    pos_direction: Literal["long", "short"] = "long"
    pos_entry_price = 0.0
    pos_size = 0.0
    pos_stop = 0.0
    pos_tp: Optional[float] = None
    pos_entry_ts = ""
    pos_fee_entry = 0.0
    pos_ml_filtered = False

    # Signal generation: EMA crossover (simplified from live strategies.py)
    feat_ema_fast = df.get("feat_ema_fast", pd.Series(dtype=float)).values
    feat_ema_slow = df.get("feat_ema_slow", pd.Series(dtype=float)).values
    feat_atr = df.get("feat_atr", pd.Series(dtype=float)).values
    feat_bb_z = df.get("feat_bb_z", pd.Series(dtype=float)).values
    feat_adx = df.get("feat_adx", pd.Series(dtype=float)).values

    feat_matrix: Optional[np.ndarray] = None
    feat_names: Optional[list[str]] = None
    if ml_filter_applied:
        clf, feat_names, saved_threshold = ml_model
        ml_threshold = saved_threshold
        from research.features import get_feature_names
        names = get_feature_names(df)
        if names:
            feat_matrix = df[names].values
            feat_names = names

    for i in range(1, n):
        price = closes[i]
        high = highs[i]
        low = lows[i]
        atr = feat_atr[i] if i < len(feat_atr) else price * 0.01
        if np.isnan(atr) or atr <= 0:
            atr = price * 0.01
        ts = str(df.index[i])

        # ── Exit check (check current bar OHLC for SL/TP hit) ────────────
        if in_trade:
            hit_sl = False
            hit_tp = False
            exit_price = price
            exit_reason: Literal["tp", "sl", "end_of_data"] = "end_of_data"

            if pos_direction == "long":
                if pos_stop > 0 and low <= pos_stop:
                    hit_sl = True
                    exit_price = pos_stop * (1 - exit_slip_pct)
                    exit_reason = "sl"
                elif pos_tp is not None and high >= pos_tp:
                    hit_tp = True
                    exit_price = pos_tp * (1 - exit_slip_pct)
                    exit_reason = "tp"
            else:  # short
                if pos_stop > 0 and high >= pos_stop:
                    hit_sl = True
                    exit_price = pos_stop * (1 + exit_slip_pct)
                    exit_reason = "sl"
                elif pos_tp is not None and low <= pos_tp:
                    hit_tp = True
                    exit_price = pos_tp * (1 + exit_slip_pct)
                    exit_reason = "tp"

            if hit_sl or hit_tp:
                fee_exit = pos_size * exit_price * fee_pct
                if pos_direction == "long":
                    gross_pnl = (exit_price - pos_entry_price) * pos_size
                else:
                    gross_pnl = (pos_entry_price - exit_price) * pos_size
                net_pnl = gross_pnl - pos_fee_entry - fee_exit
                balance += net_pnl

                trades.append(Trade(
                    entry_ts=pos_entry_ts, exit_ts=ts,
                    direction=pos_direction,
                    entry_price=pos_entry_price, exit_price=exit_price,
                    size=pos_size, pnl=net_pnl,
                    fee_total=pos_fee_entry + fee_exit,
                    slippage_total=pos_size * pos_entry_price * entry_slip_pct
                                   + pos_size * exit_price * exit_slip_pct,
                    close_reason=exit_reason,
                    ml_filtered=pos_ml_filtered,
                ))
                in_trade = False

        equity_curve.append(balance)

        # ── Entry check ────────────────────────────────────────────────────
        if in_trade or balance <= 0:
            continue

        # Skip warm-up period
        if i < 50:
            continue

        # Generate signal from EMAs and BBs
        ema_fast = feat_ema_fast[i] if i < len(feat_ema_fast) else np.nan
        ema_fast_prev = feat_ema_fast[i - 1] if i - 1 < len(feat_ema_fast) else np.nan
        ema_slow = feat_ema_slow[i] if i < len(feat_ema_slow) else np.nan
        ema_slow_prev = feat_ema_slow[i - 1] if i - 1 < len(feat_ema_slow) else np.nan
        bb_z = feat_bb_z[i] if i < len(feat_bb_z) else np.nan
        adx = feat_adx[i] if i < len(feat_adx) else np.nan

        signal_dir: Optional[Literal["long", "short"]] = None

        # EMA golden/death cross in trending market
        if (not any(np.isnan(x) for x in [ema_fast, ema_fast_prev, ema_slow, ema_slow_prev, adx])
                and adx > 20):
            if ema_fast_prev <= ema_slow_prev and ema_fast > ema_slow:
                signal_dir = "long"
            elif ema_fast_prev >= ema_slow_prev and ema_fast < ema_slow:
                signal_dir = "short"

        # BB mean-reversion in low-ADX market
        if signal_dir is None and not np.isnan(bb_z) and not np.isnan(adx) and adx < 20:
            if bb_z < -1.8:
                signal_dir = "long"
            elif bb_z > 1.8:
                signal_dir = "short"

        if signal_dir is None:
            continue

        # ── ML gate ────────────────────────────────────────────────────────
        ml_pass = True
        if ml_filter_applied and feat_matrix is not None and feat_names is not None:
            row = feat_matrix[i]
            if not np.any(np.isnan(row)):
                try:
                    prob = clf.predict_proba(row.reshape(1, -1))[0, 1]
                    # For shorts, we want low probability (market going down)
                    if signal_dir == "short":
                        prob = 1.0 - prob
                    ml_pass = prob >= ml_threshold
                    if not ml_pass:
                        continue
                except Exception:
                    pass

        # ── Position sizing (fixed fractional risk) ────────────────────────
        stop_dist = atr * stop_atr_mult
        risk_amount = balance * risk_per_trade
        size = risk_amount / stop_dist if stop_dist > 0 else 0.0
        if size <= 0:
            continue

        entry_price = price * (1 + entry_slip_pct) if signal_dir == "long" else price * (1 - entry_slip_pct)
        fee_entry = size * entry_price * fee_pct

        if fee_entry > balance * 0.50:
            continue  # position too large

        stop = entry_price - stop_dist if signal_dir == "long" else entry_price + stop_dist
        tp = entry_price + atr * tp_atr_mult if signal_dir == "long" else entry_price - atr * tp_atr_mult

        in_trade = True
        pos_direction = signal_dir
        pos_entry_price = entry_price
        pos_size = size
        pos_stop = stop
        pos_tp = tp
        pos_entry_ts = ts
        pos_fee_entry = fee_entry
        pos_ml_filtered = ml_filter_applied

    # Close any open position at end of data
    if in_trade:
        exit_price = closes[-1]
        fee_exit = pos_size * exit_price * fee_pct
        if pos_direction == "long":
            gross_pnl = (exit_price - pos_entry_price) * pos_size
        else:
            gross_pnl = (pos_entry_price - exit_price) * pos_size
        net_pnl = gross_pnl - pos_fee_entry - fee_exit
        balance += net_pnl
        trades.append(Trade(
            entry_ts=pos_entry_ts, exit_ts=str(df.index[-1]),
            direction=pos_direction,
            entry_price=pos_entry_price, exit_price=exit_price,
            size=pos_size, pnl=net_pnl,
            fee_total=pos_fee_entry + fee_exit,
            slippage_total=0.0,
            close_reason="end_of_data",
            ml_filtered=pos_ml_filtered,
        ))

    # ── Compute summary metrics ────────────────────────────────────────────
    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    win_rate = len(wins) / len(pnls) if pnls else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    profit_factor = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else None

    # Drawdown
    eq = np.array(equity_curve + [balance]) if equity_curve else np.array([initial_balance, balance])
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak
    max_dd = float(dd.max()) if len(dd) > 0 else 0.0

    # Sharpe (annualised, based on per-bar returns)
    sharpe = None
    if len(equity_curve) > 10:
        eq_arr = np.array(equity_curve)
        bar_rets = np.diff(eq_arr) / eq_arr[:-1]
        if bar_rets.std() > 0:
            # Bars per year approximation
            tf_hours = {"1m": 1/60, "5m": 5/60, "15m": 0.25, "1h": 1, "4h": 4, "1d": 24}
            h = tf_hours.get(timeframe, 1)
            bars_per_year = 365 * 24 / h
            sharpe = round(float(bar_rets.mean() / bar_rets.std() * np.sqrt(bars_per_year)), 4)

    total_fees = sum(t.fee_total for t in trades)
    total_slip = sum(t.slippage_total for t in trades)
    total_pnl = balance - initial_balance
    total_pnl_pct = total_pnl / initial_balance

    start_date = str(df.index[0])[:10] if len(df) > 0 else "—"
    end_date = str(df.index[-1])[:10] if len(df) > 0 else "—"

    return BacktestResult(
        symbol=symbol, timeframe=timeframe,
        n_bars=n, start_date=start_date, end_date=end_date,
        initial_balance=initial_balance, final_balance=round(balance, 4),
        total_pnl=round(total_pnl, 4), total_pnl_pct=round(total_pnl_pct, 4),
        n_trades=len(trades), n_wins=len(wins), n_losses=len(losses),
        win_rate=round(win_rate, 4),
        avg_win=round(avg_win, 4), avg_loss=round(avg_loss, 4),
        profit_factor=round(profit_factor, 4) if profit_factor else None,
        max_drawdown_pct=round(max_dd, 4),
        sharpe_ratio=sharpe,
        total_fees=round(total_fees, 4),
        total_slippage=round(total_slip, 4),
        ml_filter_applied=ml_filter_applied,
        ml_threshold=ml_threshold,
        trades=trades,
        equity_curve=equity_curve,
    )
