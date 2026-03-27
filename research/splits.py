"""
research/splits.py — Time-aware train/validation/test splits & walk-forward CV

All splits are strictly temporal — no future data leaks into training.
An embargo gap is enforced between train and val/test to prevent
label contamination from correlated nearby bars.

Key functions:
    train_val_test_split()  — Single 3-way split with embargo
    walk_forward_splits()   — Generator of (train, val) fold DataFrames
    describe_splits()       — Print split summary for inspection

Limitations:
    - Walk-forward uses fixed train/val windows (expanding is optional).
    - Embargo is bar-count based, not calendar-based — adjust for your timeframe.
    - Very short DataFrames may not yield any valid folds.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SplitInfo:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_rows: int
    val_rows: int
    test_rows: int
    train_from: str
    train_to: str
    val_from: str
    val_to: str
    test_from: str
    test_to: str
    embargo_bars: int


@dataclass
class WalkForwardFold:
    fold_idx: int
    train: pd.DataFrame
    val: pd.DataFrame
    train_from: str
    train_to: str
    val_from: str
    val_to: str


def train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    embargo_bars: int = 20,
) -> SplitInfo:
    """
    Split a sorted DataFrame into train / val / test with an embargo gap.

    The test set is always the final (1 - train_ratio - val_ratio) fraction.
    Embargo bars are removed from the *beginning* of val and test to prevent
    leakage from label look-ahead (forward returns) at the boundary.

    Args:
        df:             Time-sorted DataFrame (oldest first).
        train_ratio:    Fraction for training (e.g. 0.60).
        val_ratio:      Fraction for validation (e.g. 0.20).
        embargo_bars:   Bars to drop at train→val and val→test boundaries.

    Returns:
        SplitInfo with .train, .val, .test DataFrames.
    """
    n = len(df)
    test_ratio = 1.0 - train_ratio - val_ratio
    assert test_ratio > 0, "train_ratio + val_ratio must be < 1.0"

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end]
    val = df.iloc[train_end + embargo_bars : val_end]
    test = df.iloc[val_end + embargo_bars :]

    logger.info(
        "Splits — train: %d bars (%s → %s) | val: %d bars (%s → %s) | "
        "test: %d bars (%s → %s) | embargo: %d bars",
        len(train), _ts(train, 0), _ts(train, -1),
        len(val), _ts(val, 0), _ts(val, -1),
        len(test), _ts(test, 0), _ts(test, -1),
        embargo_bars,
    )

    return SplitInfo(
        train=train, val=val, test=test,
        train_rows=len(train), val_rows=len(val), test_rows=len(test),
        train_from=_ts(train, 0), train_to=_ts(train, -1),
        val_from=_ts(val, 0), val_to=_ts(val, -1),
        test_from=_ts(test, 0), test_to=_ts(test, -1),
        embargo_bars=embargo_bars,
    )


def walk_forward_splits(
    df: pd.DataFrame,
    n_folds: int = 5,
    train_bars: int = 2000,
    val_bars: int = 500,
    step_bars: int | None = None,
    embargo_bars: int = 20,
    expanding: bool = False,
) -> Iterator[WalkForwardFold]:
    """
    Generate walk-forward (rolling or expanding) train/val folds.

    In rolling mode (default): the training window slides forward each fold,
    keeping a fixed number of training bars. This simulates how a model
    would be retrained periodically in production.

    In expanding mode: the training window grows with each fold, starting
    from the beginning of the data. This is useful when you have limited
    data or want to use all available history.

    Args:
        df:           Time-sorted DataFrame.
        n_folds:      Number of folds to generate.
        train_bars:   Training window size in bars.
        val_bars:     Validation window size in bars.
        step_bars:    How far to advance the window each fold.
                      Defaults to val_bars (non-overlapping val sets).
        embargo_bars: Bars dropped between train end and val start.
        expanding:    If True, use expanding (anchored) training window.

    Yields:
        WalkForwardFold with .train and .val DataFrames for each fold.
    """
    if step_bars is None:
        step_bars = val_bars

    n = len(df)
    required = train_bars + embargo_bars + val_bars
    if n < required:
        logger.warning(
            "Not enough data for walk-forward: have %d bars, need %d "
            "(train=%d + embargo=%d + val=%d)",
            n, required, train_bars, embargo_bars, val_bars,
        )
        return

    # Calculate start positions for each fold
    # Last fold's val set ends at the last bar
    last_val_end = n
    last_train_end = last_val_end - val_bars - embargo_bars

    fold_positions = []
    for i in range(n_folds):
        val_end = last_val_end - i * step_bars
        val_start = val_end - val_bars + embargo_bars
        if expanding:
            train_start = 0
        else:
            train_start = val_start - embargo_bars - train_bars
        train_end = val_start - embargo_bars

        if train_start < 0:
            break

        fold_positions.append((train_start, train_end, val_start, val_end))

    fold_positions = list(reversed(fold_positions))

    for fold_idx, (t0, t1, v0, v1) in enumerate(fold_positions):
        train = df.iloc[t0:t1]
        val = df.iloc[v0:v1]

        if len(train) == 0 or len(val) == 0:
            continue

        fold = WalkForwardFold(
            fold_idx=fold_idx,
            train=train, val=val,
            train_from=_ts(train, 0), train_to=_ts(train, -1),
            val_from=_ts(val, 0), val_to=_ts(val, -1),
        )
        logger.info(
            "Walk-forward fold %d/%d | train: %d bars (%s → %s) | val: %d bars (%s → %s)",
            fold_idx + 1, len(fold_positions),
            len(train), fold.train_from, fold.train_to,
            len(val), fold.val_from, fold.val_to,
        )
        yield fold


def describe_splits(info: SplitInfo) -> str:
    """Return a human-readable summary of a SplitInfo."""
    lines = [
        "━━━ Split Summary ━━━",
        f"  Train : {info.train_rows:>6} bars  {info.train_from} → {info.train_to}",
        f"  [embargo: {info.embargo_bars} bars]",
        f"  Val   : {info.val_rows:>6} bars  {info.val_from} → {info.val_to}",
        f"  [embargo: {info.embargo_bars} bars]",
        f"  Test  : {info.test_rows:>6} bars  {info.test_from} → {info.test_to}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts(df: pd.DataFrame, idx: int) -> str:
    if len(df) == 0:
        return "—"
    val = df.index[idx]
    if hasattr(val, "strftime"):
        return val.strftime("%Y-%m-%d")
    return str(val)
