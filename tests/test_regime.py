"""
tests/test_regime.py — Тесты детектора рыночного режима
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest

from app.config import Config
from app.market_regime import RegimeDetector, _compute_atr, _compute_ema
from app.types import Candle, RegimeType


# ---------------------------------------------------------------------------
# Фикстуры / Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config() -> Config:
    return Config(
        trading_mode="paper",
        regime_lookback=50,
        adx_trend_threshold=25.0,
        atr_volatility_multiplier=2.5,
        bb_period=20,
        bb_std=2.0,
        ema_fast_period=9,
        ema_slow_period=21,
    )


def make_candles(
    prices: list[float],
    symbol: str = "BTC/USDT",
    noise: float = 0.001,
) -> list[Candle]:
    """Вспомогательная функция: создать свечи по списку цен закрытия."""
    now = datetime.utcnow()
    candles = []
    for i, price in enumerate(prices):
        candles.append(Candle(
            timestamp=now + timedelta(hours=i),
            open=price * (1 - noise),
            high=price * (1 + noise * 2),
            low=price * (1 - noise * 2),
            close=price,
            volume=100.0,
            symbol=symbol,
        ))
    return candles


def make_trending_candles(n: int = 100, start: float = 100.0, slope: float = 0.5) -> list[Candle]:
    """Свечи с явным трендом (равномерный рост)."""
    prices = [start + slope * i for i in range(n)]
    return make_candles(prices, noise=0.001)


def make_ranging_candles(n: int = 100, center: float = 100.0, amplitude: float = 2.0) -> list[Candle]:
    """Свечи в боковом диапазоне (синусоида)."""
    prices = [center + amplitude * math.sin(i * 0.3) for i in range(n)]
    return make_candles(prices, noise=0.0005)


def make_volatile_candles(n: int = 100, start: float = 100.0) -> list[Candle]:
    """Свечи с резко выросшей волатильностью в конце."""
    # Первые 70 — спокойные, последние 30 — очень волатильные
    prices_calm = [start + 0.01 * i for i in range(70)]
    prices_volatile = [
        start + 0.01 * 70 + (10.0 if i % 2 == 0 else -10.0) * (i + 1)
        for i in range(30)
    ]
    return make_candles(prices_calm + prices_volatile, noise=0.0)


# ---------------------------------------------------------------------------
# Тесты / Tests
# ---------------------------------------------------------------------------

class TestComputeAtr:
    def test_returns_same_length(self):
        candles = make_candles([100.0] * 20)
        result = _compute_atr(candles, period=14)
        assert len(result) == 20

    def test_first_values_zero(self):
        candles = make_candles([100.0] * 20)
        result = _compute_atr(candles, period=14)
        assert result[0] == 0.0

    def test_atr_positive_for_volatile(self):
        candles = make_volatile_candles(50)
        result = _compute_atr(candles, period=14)
        # ATR должен быть > 0 к концу серии
        assert any(v > 0 for v in result[14:])

    def test_empty_input(self):
        result = _compute_atr([], period=14)
        assert result == []


class TestComputeEma:
    def test_ema_follows_trend(self):
        # EMA должна следовать за восходящим трендом
        prices = [float(i) for i in range(1, 51)]
        result = _compute_ema(prices, period=10)
        # EMA должна быть меньше последней цены (лаг)
        assert result[-1] < prices[-1]
        # Но должна расти
        assert result[-1] > result[-10]

    def test_insufficient_data(self):
        prices = [100.0, 101.0]
        result = _compute_ema(prices, period=10)
        assert len(result) == 2


class TestRegimeDetector:
    def test_no_trade_insufficient_data(self, config):
        detector = RegimeDetector(config)
        candles = make_candles([100.0] * 10)  # Меньше чем lookback=50
        result = detector.detect(candles)
        assert result.regime == RegimeType.NO_TRADE
        assert "Недостаточно данных" in result.reason

    def test_detects_something_with_enough_data(self, config):
        detector = RegimeDetector(config)
        candles = make_trending_candles(100)
        result = detector.detect(candles)
        # С достаточными данными должен вернуть какой-то режим
        assert result.regime in (RegimeType.TREND, RegimeType.RANGE, RegimeType.NO_TRADE)

    def test_regime_result_has_required_fields(self, config):
        detector = RegimeDetector(config)
        candles = make_ranging_candles(100)
        result = detector.detect(candles)
        assert result.confidence >= 0.0
        assert result.confidence <= 1.0
        assert result.regime is not None
        assert result.reason != ""

    def test_str_representation(self, config):
        detector = RegimeDetector(config)
        candles = make_candles([100.0] * 60)
        result = detector.detect(candles)
        s = str(result)
        assert "Regime=" in s
        assert "ADX=" in s
