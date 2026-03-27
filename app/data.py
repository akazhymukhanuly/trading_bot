"""
app/data.py — Market Data Fetcher

Fetches public OHLCV data via ccxt (no API key required).
Falls back to synthetic candles if the exchange is unreachable.

Usage:
    from app.data import fetch_ohlcv
    candles = fetch_ohlcv("binance", "BTC/USDT", "1h", limit=200)
"""

from __future__ import annotations

import logging
import math
import random
from datetime import datetime, timedelta
from typing import Optional

from app.types import Candle

logger = logging.getLogger(__name__)


def fetch_ohlcv(
    exchange_id: str = "binance",
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    limit: int = 200,
) -> list[Candle]:
    """
    Fetch real OHLCV candles from a public ccxt exchange endpoint.

    No API key is required — uses public market data only.
    Raises on failure so callers can decide on fallback strategy.

    Args:
        exchange_id: ccxt exchange id, e.g. "binance", "kraken", "bybit"
        symbol:      Trading pair, e.g. "BTC/USDT"
        timeframe:   Candle interval, e.g. "1m", "5m", "1h", "1d"
        limit:       Number of candles to fetch (max depends on exchange)

    Returns:
        List of Candle objects sorted oldest-first.
    """
    try:
        import ccxt  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("ccxt is required: pip install ccxt") from exc

    exchange_class = getattr(ccxt, exchange_id, None)
    if exchange_class is None:
        raise ValueError(f"Unknown ccxt exchange: '{exchange_id}'")

    exchange = exchange_class({"enableRateLimit": True})

    logger.info("Fetching %d %s candles for %s from %s…", limit, timeframe, symbol, exchange_id)
    raw = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)

    candles: list[Candle] = []
    for row in raw:
        ts_ms, o, h, l, c, v = row
        candles.append(
            Candle(
                timestamp=datetime.utcfromtimestamp(ts_ms / 1000.0),
                open=float(o),
                high=float(h),
                low=float(l),
                close=float(c),
                volume=float(v),
                symbol=symbol,
            )
        )

    logger.info("Fetched %d candles (%s → %s)", len(candles), candles[0].timestamp, candles[-1].timestamp)
    return candles


def fetch_ohlcv_with_fallback(
    exchange_id: str = "binance",
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    limit: int = 200,
) -> tuple[list[Candle], bool]:
    """
    Try to fetch real candles; on any error fall back to synthetic data.

    Returns:
        (candles, is_real) — is_real=False means synthetic fallback was used.
    """
    try:
        candles = fetch_ohlcv(exchange_id, symbol, timeframe, limit)
        return candles, True
    except Exception as exc:
        logger.warning("Real data fetch failed (%s); using synthetic fallback.", exc)
        candles = _generate_synthetic_candles(limit, symbol)
        return candles, False


# ---------------------------------------------------------------------------
# Synthetic fallback
# ---------------------------------------------------------------------------

def _generate_synthetic_candles(
    n: int = 200,
    symbol: str = "BTC/USDT",
    base_price: float = 50_000.0,
    seed: int = 32,
) -> list[Candle]:
    """Generate synthetic OHLCV candles for offline testing.

    Default scenario (seed=32) produces a TREND/bullish regime with an EMA golden cross
    at the final bar, so --synthetic and --backtest always yield at least one actionable
    LONG signal.  Pass a different ``seed`` to explore other market scenarios.
    """
    random.seed(seed)
    candles: list[Candle] = []
    price = base_price
    now = datetime.utcnow()

    for i in range(n):
        drift = 0.0003
        noise = random.gauss(0, 0.015)
        price = price * (1 + drift + noise)

        high = price * (1 + abs(random.gauss(0, 0.005)))
        low = price * (1 - abs(random.gauss(0, 0.005)))
        open_ = price * (1 + random.gauss(0, 0.003))
        volume = random.uniform(100, 1000)

        candles.append(
            Candle(
                timestamp=now - timedelta(hours=n - i),
                open=open_,
                high=max(open_, price, high),
                low=min(open_, price, low),
                close=price,
                volume=volume,
                symbol=symbol,
            )
        )

    logger.info("Generated %d synthetic candles for %s", n, symbol)
    return candles
