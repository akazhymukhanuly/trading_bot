"""
research/data_collector.py — Historical OHLCV data collection & storage

Fetches OHLCV candles from a ccxt exchange (public API, no key needed) and
stores them as Parquet files under data/research/ohlcv/.

Supports incremental updates — only fetches bars that are missing.

Storage layout:
    data/research/ohlcv/<exchange>/<symbol_safe>/<timeframe>.parquet

Usage:
    python -m research.run_research collect --symbol BTC/USDT --timeframe 1h --days 365
    python -m research.run_research collect --all-symbols --timeframe 15m --days 90

Limitations:
    - Rate limits are respected but long histories may take minutes.
    - Free ccxt endpoints return up to 1000 bars per request; older data
      requires multiple paginated calls and may be unavailable on some exchanges.
    - Data quality depends on the exchange. Gaps are preserved (not filled).
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_EXCHANGE = "bybit"
_DEFAULT_TIMEFRAME = "1h"
_DEFAULT_DAYS = 365
_MAX_BARS_PER_REQUEST = 1000
_RATE_LIMIT_SLEEP = 0.5   # seconds between paginated calls
_BASE_DIR = Path("data/research/ohlcv")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def collect_ohlcv(
    symbol: str,
    timeframe: str = _DEFAULT_TIMEFRAME,
    days: int = _DEFAULT_DAYS,
    exchange_id: str = _DEFAULT_EXCHANGE,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch OHLCV data for one symbol and store/update the local Parquet file.

    Returns the full stored DataFrame after the update.
    """
    import ccxt  # type: ignore[import]

    out_path = _parquet_path(exchange_id, symbol, timeframe)
    existing = _load_existing(out_path)

    # Determine start time: resume from last stored candle or go back `days`
    since_ms = _since_ms(existing, days)

    exchange = _make_exchange(exchange_id)

    logger.info(
        "Collecting %s %s from %s (exchange=%s, since=%s)",
        symbol, timeframe, "scratch" if existing is None else "last candle",
        exchange_id, _ms_to_str(since_ms),
    )

    new_bars: list[list] = []
    fetched = 0

    while True:
        try:
            raw = exchange.fetch_ohlcv(
                symbol,
                timeframe=timeframe,
                since=since_ms,
                limit=_MAX_BARS_PER_REQUEST,
            )
        except ccxt.BadSymbol:
            logger.error("Symbol %s not found on %s", symbol, exchange_id)
            break
        except ccxt.NetworkError as exc:
            logger.warning("Network error fetching %s: %s — skipping", symbol, exc)
            break
        except Exception as exc:
            logger.error("Unexpected error fetching %s: %s", symbol, exc)
            break

        if not raw:
            break

        new_bars.extend(raw)
        fetched += len(raw)

        last_ts = raw[-1][0]
        since_ms = last_ts + _timeframe_ms(timeframe)

        if len(raw) < _MAX_BARS_PER_REQUEST:
            break  # no more pages

        time.sleep(_RATE_LIMIT_SLEEP)

    logger.info("Fetched %d new bars for %s", fetched, symbol)

    if not new_bars:
        return existing if existing is not None else pd.DataFrame()

    new_df = _raw_to_df(new_bars)
    combined = _merge(existing, new_df)
    _save(combined, out_path)
    logger.info("Saved %d total bars to %s", len(combined), out_path)
    return combined


def load_ohlcv(
    symbol: str,
    timeframe: str = _DEFAULT_TIMEFRAME,
    exchange_id: str = _DEFAULT_EXCHANGE,
) -> Optional[pd.DataFrame]:
    """Load stored OHLCV data (returns None if not yet collected)."""
    path = _parquet_path(exchange_id, symbol, timeframe)
    return _load_existing(path)


def available_datasets() -> list[dict]:
    """List all stored OHLCV datasets with row counts and date ranges."""
    results = []
    for p in sorted(_BASE_DIR.rglob("*.parquet")):
        try:
            df = pd.read_parquet(p)
            parts = p.relative_to(_BASE_DIR).parts
            results.append({
                "exchange": parts[0] if len(parts) > 0 else "?",
                "symbol": parts[1].replace("_", "/") if len(parts) > 1 else "?",
                "timeframe": p.stem,
                "rows": len(df),
                "from": str(df.index[0]) if len(df) else "—",
                "to": str(df.index[-1]) if len(df) else "—",
                "path": str(p),
            })
        except Exception as exc:
            logger.warning("Could not read %s: %s", p, exc)
    return results


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _parquet_path(exchange_id: str, symbol: str, timeframe: str) -> Path:
    safe_symbol = symbol.replace("/", "_")
    return _BASE_DIR / exchange_id / safe_symbol / f"{timeframe}.parquet"


def _load_existing(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        # Ensure DatetimeIndex
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)
        return df.sort_index()
    except Exception as exc:
        logger.warning("Could not load %s: %s", path, exc)
        return None


def _since_ms(existing: Optional[pd.DataFrame], days: int) -> int:
    if existing is not None and len(existing) > 0:
        last_ts = existing.index[-1]
        if isinstance(last_ts, pd.Timestamp):
            return int(last_ts.timestamp() * 1000)
    cutoff = datetime.now(tz=timezone.utc).timestamp() - days * 86400
    return int(cutoff * 1000)


def _raw_to_df(raw: list[list]) -> pd.DataFrame:
    df = pd.DataFrame(raw, columns=["ts_ms", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df = df.drop(columns=["ts_ms"])
    df = df[~df.index.duplicated(keep="last")]
    return df.sort_index()


def _merge(existing: Optional[pd.DataFrame], new_df: pd.DataFrame) -> pd.DataFrame:
    if existing is None or len(existing) == 0:
        return new_df
    combined = pd.concat([existing, new_df])
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", compression="snappy")


def _make_exchange(exchange_id: str):
    import ccxt  # type: ignore[import]
    cls = getattr(ccxt, exchange_id, None)
    if cls is None:
        raise ValueError(f"Unknown ccxt exchange: {exchange_id}")
    ex = cls({"enableRateLimit": True})
    ex.load_markets()
    return ex


def _timeframe_ms(timeframe: str) -> int:
    """Convert timeframe string to milliseconds."""
    unit_map = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
    for suffix, ms in unit_map.items():
        if timeframe.endswith(suffix):
            try:
                return int(timeframe[:-1]) * ms
            except ValueError:
                pass
    return 3_600_000  # fallback: 1h


def _ms_to_str(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
