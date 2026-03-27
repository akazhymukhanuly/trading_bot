"""
research/features.py — Feature engineering for ML research pipeline

Computes a rich set of technical features from OHLCV data suitable for
training a signal-quality classifier.

Feature groups:
    REGIME      — ADX, ATR ratio, Bollinger Band width, EMA separation
    MOMENTUM    — Returns at multiple horizons, RSI, Rate-of-Change
    VOLATILITY  — Realized vol (multiple windows), ATR/price, vol-of-vol
    MEAN_REV    — BB z-score, distance from moving averages, Hurst exponent proxy
    VOLUME      — Volume ratio, volume momentum
    LABELS      — Forward returns at 1/3/5/10/20 bars; binary direction label

Limitations:
    - All features are computed in-sample; use splits.py to avoid look-ahead.
    - Label quality depends on the forward horizon; shorter = noisier.
    - Features are normalized per rolling window; live feature computation
      must use identical logic (see app/ml_scorer.py).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default parameters (match bot's live config defaults)
_EMA_FAST = 9
_EMA_SLOW = 21
_BB_PERIOD = 20
_BB_STD = 2.0
_ATR_PERIOD = 14
_ADX_PERIOD = 14
_RSI_PERIOD = 14
_VOLUME_MA = 20
_REALIZED_VOL_WINDOWS = [5, 10, 20]
_RETURN_HORIZONS = [1, 3, 5, 10, 20]
_LABEL_HORIZON = 5   # bars forward for primary label
_MIN_BARS = 60       # minimum bars needed before first valid row


def build_features(
    df: pd.DataFrame,
    label_horizon: int = _LABEL_HORIZON,
    drop_na: bool = True,
) -> pd.DataFrame:
    """
    Build full feature DataFrame from OHLCV input.

    Args:
        df:             DataFrame with columns [open, high, low, close, volume],
                        DatetimeIndex sorted ascending.
        label_horizon:  Bars forward to compute the binary label.
        drop_na:        If True, drop rows with NaN features (the warm-up period).

    Returns:
        DataFrame with all features + label columns added.
        The 'label' column is 1 (long profitable) / 0 (flat) / -1 (short profitable)
        based on sign of forward close return.
        'label_binary' is 1 if close[t+N] > close[t] else 0 (for binary classifiers).
    """
    df = df.copy()
    _validate_ohlcv(df)

    closes = df["close"].values.astype(float)
    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    volumes = df["volume"].values.astype(float)

    # ── Regime features ──────────────────────────────────────────────────
    df["feat_ema_fast"] = _ema(closes, _EMA_FAST)
    df["feat_ema_slow"] = _ema(closes, _EMA_SLOW)
    df["feat_ema_gap_pct"] = (df["feat_ema_fast"] - df["feat_ema_slow"]) / df["feat_ema_slow"]

    atr = _atr(highs, lows, closes, _ATR_PERIOD)
    atr_ma = _rolling_mean(atr, 50)
    df["feat_atr"] = atr
    df["feat_atr_ratio"] = np.where(atr_ma > 0, atr / atr_ma, 1.0)
    df["feat_atr_pct"] = np.where(closes > 0, atr / closes, 0.0)

    adx_vals = _adx(highs, lows, closes, _ADX_PERIOD)
    df["feat_adx"] = adx_vals

    bb_mid, bb_upper, bb_lower = _bollinger(closes, _BB_PERIOD, _BB_STD)
    df["feat_bb_width"] = np.where(bb_mid > 0, (bb_upper - bb_lower) / bb_mid, 0.0)
    df["feat_bb_z"] = np.where(
        (bb_upper - bb_lower) > 0,
        (closes - bb_mid) / ((bb_upper - bb_lower) / 2),
        0.0,
    )
    df["feat_bb_pct_b"] = np.where(
        (bb_upper - bb_lower) > 0,
        (closes - bb_lower) / (bb_upper - bb_lower),
        0.5,
    )

    # ── Momentum features ─────────────────────────────────────────────────
    for h in _RETURN_HORIZONS:
        df[f"feat_ret_{h}"] = pd.Series(closes, index=df.index).pct_change(h)

    rsi = _rsi(closes, _RSI_PERIOD)
    df["feat_rsi"] = rsi
    df["feat_rsi_norm"] = (rsi - 50.0) / 50.0   # normalised to [-1, +1]

    df["feat_roc_5"] = pd.Series(closes, index=df.index).pct_change(5)
    df["feat_roc_10"] = pd.Series(closes, index=df.index).pct_change(10)

    # Trend strength: slope of EMA fast over last 5 bars
    ema_fast_s = pd.Series(df["feat_ema_fast"].values, index=df.index)
    df["feat_ema_slope_5"] = ema_fast_s.diff(5) / ema_fast_s.shift(5)

    # ── Volatility features ───────────────────────────────────────────────
    log_ret = np.log(closes[1:] / closes[:-1])
    log_ret = np.concatenate([[np.nan], log_ret])
    log_ret_s = pd.Series(log_ret, index=df.index)

    for w in _REALIZED_VOL_WINDOWS:
        df[f"feat_rvol_{w}"] = log_ret_s.rolling(w).std() * np.sqrt(252 * 24)  # annualised hourly

    # Volatility regime: current vol vs longer-term vol
    if "feat_rvol_5" in df.columns and "feat_rvol_20" in df.columns:
        df["feat_rvol_ratio"] = df["feat_rvol_5"] / df["feat_rvol_20"].replace(0, np.nan)

    # ── Mean-reversion features ───────────────────────────────────────────
    ma_20 = _rolling_mean(closes, 20)
    ma_50 = _rolling_mean(closes, 50)
    df["feat_dist_ma20"] = np.where(ma_20 > 0, (closes - ma_20) / ma_20, 0.0)
    df["feat_dist_ma50"] = np.where(ma_50 > 0, (closes - ma_50) / ma_50, 0.0)

    # Z-score vs 20-bar window
    roll_mean = pd.Series(closes, index=df.index).rolling(20).mean()
    roll_std = pd.Series(closes, index=df.index).rolling(20).std()
    df["feat_zscore_20"] = (pd.Series(closes, index=df.index) - roll_mean) / roll_std.replace(0, np.nan)

    # Hurst exponent proxy: variance ratio (R/S approximation over 10 bars)
    df["feat_hurst_proxy"] = _hurst_proxy(closes, window=20)

    # ── Volume features ────────────────────────────────────────────────────
    vol_ma = _rolling_mean(volumes, _VOLUME_MA)
    df["feat_vol_ratio"] = np.where(vol_ma > 0, volumes / vol_ma, 1.0)
    df["feat_vol_ret"] = pd.Series(volumes, index=df.index).pct_change(3)

    # OBV delta
    obv = _obv(closes, volumes)
    obv_s = pd.Series(obv, index=df.index)
    df["feat_obv_trend"] = obv_s.diff(5) / (obv_s.abs().rolling(5).mean() + 1e-9)

    # ── Labels ─────────────────────────────────────────────────────────────
    close_s = pd.Series(closes, index=df.index)
    for h in _RETURN_HORIZONS:
        df[f"label_fwd_{h}"] = close_s.shift(-h) / close_s - 1.0

    fwd_ret = df[f"label_fwd_{label_horizon}"]
    df["label"] = np.sign(fwd_ret)
    df["label_binary"] = (fwd_ret > 0).astype(int)

    # Drop the last `label_horizon` rows — no forward label available
    df = df.iloc[:-label_horizon]

    if drop_na:
        before = len(df)
        df = df.dropna(subset=_feature_cols(df))
        dropped = before - len(df)
        if dropped > 0:
            logger.debug("Dropped %d rows with NaN features (warm-up period)", dropped)

    return df


def get_feature_names(df: pd.DataFrame) -> list[str]:
    """Return list of feature column names (feat_*)."""
    return [c for c in df.columns if c.startswith("feat_")]


def get_label_names(df: pd.DataFrame) -> list[str]:
    """Return list of label column names (label_*)."""
    return [c for c in df.columns if c.startswith("label")]


def compute_live_features(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    volumes: list[float],
) -> Optional[dict[str, float]]:
    """
    Compute the last row of features from live candle lists.
    Returns a dict suitable for model.predict() or None if not enough data.

    This mirrors build_features() but returns only the most recent row,
    making it suitable for real-time signal scoring in app/ml_scorer.py.
    """
    if len(closes) < _MIN_BARS:
        return None

    import pandas as _pd
    idx = _pd.date_range(end="2000-01-01", periods=len(closes), freq="1h")
    df_tmp = _pd.DataFrame({
        "open": closes,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    }, index=idx)

    try:
        feat_df = build_features(df_tmp, label_horizon=1, drop_na=False)
        if len(feat_df) == 0:
            return None
        last = feat_df.iloc[-1]
        return {col: float(last[col]) for col in get_feature_names(feat_df)}
    except Exception as exc:
        logger.warning("compute_live_features failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Technical indicator helpers (pure numpy, no extra deps)
# ---------------------------------------------------------------------------

def _validate_ohlcv(df: pd.DataFrame) -> None:
    """Raise ValueError if required OHLCV columns are missing."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError("Empty DataFrame")


def _ema(arr: np.ndarray, period: int) -> np.ndarray:
    k = 2.0 / (period + 1)
    result = np.full(len(arr), np.nan)
    # seed with SMA of first `period` bars
    if len(arr) < period:
        return result
    result[period - 1] = arr[:period].mean()
    for i in range(period, len(arr)):
        result[i] = arr[i] * k + result[i - 1] * (1 - k)
    return result


def _rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    result = np.full(len(arr), np.nan)
    for i in range(window - 1, len(arr)):
        result[i] = arr[i - window + 1 : i + 1].mean()
    return result


def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> np.ndarray:
    tr = np.maximum(highs[1:] - lows[1:],
         np.maximum(np.abs(highs[1:] - closes[:-1]),
                    np.abs(lows[1:] - closes[:-1])))
    tr = np.concatenate([[highs[0] - lows[0]], tr])
    return _ema(tr, period)


def _rsi(closes: np.ndarray, period: int) -> np.ndarray:
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    result = np.full(len(closes), 50.0)
    if len(gains) < period:
        return result

    avg_gain = gains[:period].mean()
    avg_loss = losses[:period].mean()

    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            result[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            result[i + 1] = 100.0 - (100.0 / (1.0 + rs))

    return result


def _bollinger(
    closes: np.ndarray, period: int, std_mult: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mid = _rolling_mean(closes, period)
    variance = np.full(len(closes), np.nan)
    for i in range(period - 1, len(closes)):
        window = closes[i - period + 1 : i + 1]
        variance[i] = window.var()
    std = np.sqrt(variance)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return mid, upper, lower


def _adx(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int
) -> np.ndarray:
    """Approximate ADX (Wilder smoothed). Returns values in [0, 100]."""
    n = len(closes)
    result = np.full(n, np.nan)
    if n < period * 2 + 2:
        return result

    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    tr_arr = np.zeros(n)

    for i in range(1, n):
        up = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]
        plus_dm[i] = up if (up > down and up > 0) else 0.0
        minus_dm[i] = down if (down > up and down > 0) else 0.0
        tr_arr[i] = max(highs[i] - lows[i],
                        abs(highs[i] - closes[i - 1]),
                        abs(lows[i] - closes[i - 1]))

    smooth_plus = np.full(n, np.nan)
    smooth_minus = np.full(n, np.nan)
    smooth_tr = np.full(n, np.nan)

    smooth_plus[period] = plus_dm[1 : period + 1].sum()
    smooth_minus[period] = minus_dm[1 : period + 1].sum()
    smooth_tr[period] = tr_arr[1 : period + 1].sum()

    for i in range(period + 1, n):
        smooth_plus[i] = smooth_plus[i - 1] - smooth_plus[i - 1] / period + plus_dm[i]
        smooth_minus[i] = smooth_minus[i - 1] - smooth_minus[i - 1] / period + minus_dm[i]
        smooth_tr[i] = smooth_tr[i - 1] - smooth_tr[i - 1] / period + tr_arr[i]

    di_plus = np.where(smooth_tr > 0, 100 * smooth_plus / smooth_tr, 0.0)
    di_minus = np.where(smooth_tr > 0, 100 * smooth_minus / smooth_tr, 0.0)
    di_sum = di_plus + di_minus
    dx = np.where(di_sum > 0, 100 * np.abs(di_plus - di_minus) / di_sum, 0.0)

    # Smooth DX into ADX
    adx_arr = np.full(n, np.nan)
    start = period * 2
    if start < n:
        adx_arr[start] = dx[period + 1 : start + 1].mean()
        for i in range(start + 1, n):
            adx_arr[i] = (adx_arr[i - 1] * (period - 1) + dx[i]) / period

    return adx_arr


def _obv(closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    result = np.zeros(len(closes))
    for i in range(1, len(closes)):
        if closes[i] > closes[i - 1]:
            result[i] = result[i - 1] + volumes[i]
        elif closes[i] < closes[i - 1]:
            result[i] = result[i - 1] - volumes[i]
        else:
            result[i] = result[i - 1]
    return result


def _hurst_proxy(closes: np.ndarray, window: int = 20) -> np.ndarray:
    """
    Approximate Hurst exponent via R/S over a rolling window.
    H > 0.5 → trending; H < 0.5 → mean-reverting; H ~ 0.5 → random walk.
    This is a coarse proxy — not a rigorous Hurst estimator.
    """
    result = np.full(len(closes), np.nan)
    for i in range(window, len(closes)):
        subseq = closes[i - window : i]
        mean = subseq.mean()
        deviations = np.cumsum(subseq - mean)
        r = deviations.max() - deviations.min()
        s = subseq.std()
        if s > 0 and r > 0:
            result[i] = np.log(r / s) / np.log(window)
    return result


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("feat_")]
