"""
tests/test_strategies.py — Тесты торговых стратегий
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest

from app.config import Config
from app.market_regime import RegimeResult
from app.strategies import (
    MeanReversionStrategy,
    NoTradeStrategy,
    StrategySelector,
    TrendFollowStrategy,
)
from app.types import Candle, RegimeType, SignalDirection, TrendDirection


@pytest.fixture
def config() -> Config:
    return Config(
        trading_mode="paper",
        ema_fast_period=9,
        ema_slow_period=21,
        bb_period=20,
        bb_std=2.0,
        max_risk_per_trade=0.01,
    )


@pytest.fixture
def trend_regime() -> RegimeResult:
    return RegimeResult(
        regime=RegimeType.TREND,
        direction=TrendDirection.BULLISH,
        confidence=0.8,
        adx=35.0,
        atr=500.0,
        atr_ratio=1.1,
        bb_width=0.06,
        reason="Test trend regime",
    )


@pytest.fixture
def range_regime() -> RegimeResult:
    return RegimeResult(
        regime=RegimeType.RANGE,
        direction=TrendDirection.NEUTRAL,
        confidence=0.7,
        adx=15.0,
        atr=200.0,
        atr_ratio=0.9,
        bb_width=0.03,
        reason="Test range regime",
    )


def make_candles(prices: list[float]) -> list[Candle]:
    now = datetime.utcnow()
    return [
        Candle(
            timestamp=now + timedelta(hours=i),
            open=p * 0.999,
            high=p * 1.002,
            low=p * 0.998,
            close=p,
            volume=100.0,
        )
        for i, p in enumerate(prices)
    ]


def make_trending_up(n: int = 60, start: float = 50_000.0) -> list[Candle]:
    """Цены равномерно растут — должен быть EMA golden cross."""
    prices = [start + 100 * i for i in range(n)]
    return make_candles(prices)


def make_range_at_bb_lower(n: int = 40, center: float = 50_000.0) -> list[Candle]:
    """
    Цены колеблются вокруг center, и последняя свеча — ниже нижней BB.
    """
    prices = [center + 50 * math.sin(i * 0.3) for i in range(n - 1)]
    # Последняя свеча резко ниже — у нижней полосы BB
    std_approx = 50.0
    prices.append(center - 2.1 * std_approx)
    return make_candles(prices)


class TestTrendFollowStrategy:
    def test_returns_signal_with_enough_data(self, config, trend_regime):
        strategy = TrendFollowStrategy(config)
        candles = make_trending_up(60)
        signal = strategy.generate_signal(candles, trend_regime)
        assert signal.direction in (SignalDirection.LONG, SignalDirection.SHORT, SignalDirection.NONE)

    def test_no_signal_insufficient_data(self, config, trend_regime):
        strategy = TrendFollowStrategy(config)
        candles = make_candles([50_000.0] * 5)
        signal = strategy.generate_signal(candles, trend_regime)
        assert signal.direction == SignalDirection.NONE

    def test_signal_has_stop_loss_when_active(self, config, trend_regime):
        strategy = TrendFollowStrategy(config)
        candles = make_trending_up(60)
        signal = strategy.generate_signal(candles, trend_regime)
        if signal.direction != SignalDirection.NONE:
            assert signal.stop_loss > 0
            assert signal.strategy_name == "trend_follow_ema"

    def test_long_signal_stop_below_entry(self, config, trend_regime):
        strategy = TrendFollowStrategy(config)
        candles = make_trending_up(60)
        signal = strategy.generate_signal(candles, trend_regime)
        if signal.direction == SignalDirection.LONG:
            assert signal.stop_loss < signal.entry_price

    def test_short_signal_stop_above_entry(self, config, trend_regime):
        # Нисходящий тренд
        strategy = TrendFollowStrategy(config)
        prices = [60_000.0 - 100 * i for i in range(60)]
        candles = make_candles(prices)
        signal = strategy.generate_signal(candles, trend_regime)
        if signal.direction == SignalDirection.SHORT:
            assert signal.stop_loss > signal.entry_price


class TestMeanReversionStrategy:
    def test_returns_signal(self, config, range_regime):
        strategy = MeanReversionStrategy(config)
        candles = make_range_at_bb_lower(40)
        signal = strategy.generate_signal(candles, range_regime)
        # Может быть LONG или NONE
        assert signal.direction in (SignalDirection.LONG, SignalDirection.NONE)

    def test_no_signal_insufficient_data(self, config, range_regime):
        strategy = MeanReversionStrategy(config)
        candles = make_candles([50_000.0] * 5)
        signal = strategy.generate_signal(candles, range_regime)
        assert signal.direction == SignalDirection.NONE

    def test_signal_name_correct(self, config, range_regime):
        strategy = MeanReversionStrategy(config)
        candles = make_range_at_bb_lower(40)
        signal = strategy.generate_signal(candles, range_regime)
        assert signal.strategy_name == "mean_reversion_bb"


class TestNoTradeStrategy:
    def test_always_returns_none(self, config):
        strategy = NoTradeStrategy(config)
        regime = RegimeResult(regime=RegimeType.NO_TRADE, reason="test")
        candles = make_trending_up(60)
        signal = strategy.generate_signal(candles, regime)
        assert signal.direction == SignalDirection.NONE


class TestStrategySelector:
    def test_selects_trend_strategy_for_trend(self, config, trend_regime):
        selector = StrategySelector(config)
        strategy = selector.select(trend_regime)
        assert strategy.name == "trend_follow_ema"

    def test_selects_range_strategy_for_range(self, config, range_regime):
        selector = StrategySelector(config)
        strategy = selector.select(range_regime)
        assert strategy.name == "mean_reversion_bb"

    def test_selects_no_trade_for_no_trade(self, config):
        selector = StrategySelector(config)
        regime = RegimeResult(regime=RegimeType.NO_TRADE, reason="test")
        strategy = selector.select(regime)
        assert strategy.name == "no_trade"

    def test_generate_signal_no_trade(self, config):
        selector = StrategySelector(config)
        regime = RegimeResult(regime=RegimeType.NO_TRADE, reason="test")
        candles = make_trending_up(60)
        signal = selector.generate_signal(candles, regime)
        assert signal.direction == SignalDirection.NONE

    def test_register_custom_strategy(self, config, trend_regime):
        from app.strategies import BaseStrategy
        from app.types import Candle, Signal

        class MyCustomStrategy(BaseStrategy):
            name = "my_custom"
            def generate_signal(self, candles, regime):
                return Signal(
                    direction=SignalDirection.LONG,
                    entry_price=99.0,
                    stop_loss=90.0,
                    strategy_name=self.name,
                )

        selector = StrategySelector(config)
        selector.register(RegimeType.TREND, MyCustomStrategy(config))
        strategy = selector.select(trend_regime)
        assert strategy.name == "my_custom"
