"""
tests/test_risk.py — Тесты риск-менеджера
"""

from __future__ import annotations

from datetime import datetime

import pytest

from app.config import Config
from app.risk import RiskManager
from app.types import Position, PositionStatus, Signal, SignalDirection


@pytest.fixture
def config() -> Config:
    return Config(
        trading_mode="paper",
        initial_balance=10_000.0,
        max_risk_per_trade=0.01,   # 1% на сделку
        max_drawdown_pct=0.10,     # 10% max drawdown
        daily_loss_limit_pct=0.03, # 3% дневной лимит
        max_open_positions=3,
    )


@pytest.fixture
def rm(config) -> RiskManager:
    return RiskManager(config)


def make_long_signal(
    entry: float = 50_000.0,
    stop: float = 49_000.0,
    tp: float = 52_000.0,
    confidence: float = 1.0,
) -> Signal:
    return Signal(
        direction=SignalDirection.LONG,
        entry_price=entry,
        stop_loss=stop,
        take_profit=tp,
        confidence=confidence,
        strategy_name="test",
    )


def make_short_signal(
    entry: float = 50_000.0,
    stop: float = 51_000.0,
    tp: float = 48_000.0,
) -> Signal:
    return Signal(
        direction=SignalDirection.SHORT,
        entry_price=entry,
        stop_loss=stop,
        take_profit=tp,
        strategy_name="test",
    )


def make_open_position() -> Position:
    return Position(
        symbol="BTC/USDT",
        direction=SignalDirection.LONG,
        entry_price=50_000.0,
        size=0.01,
        stop_loss=49_000.0,
    )


class TestRiskManagerInit:
    def test_initial_balance(self, rm, config):
        assert rm.current_balance == config.initial_balance
        assert rm.peak_balance == config.initial_balance

    def test_zero_drawdown_initially(self, rm):
        assert rm.current_drawdown_pct == 0.0

    def test_zero_pnl_initially(self, rm):
        assert rm.total_pnl == 0.0


class TestPositionSizing:
    def test_position_size_is_positive(self, rm):
        signal = make_long_signal(entry=50_000, stop=49_000)
        result = rm.check(signal, [])
        assert result.approved
        assert result.position_size > 0

    def test_position_size_limits_risk(self, rm, config):
        """Проверяем: size * risk_per_unit ≈ balance * max_risk_per_trade."""
        signal = make_long_signal(entry=50_000, stop=49_000)
        result = rm.check(signal, [])
        risk_amount = result.position_size * signal.risk_per_unit
        expected_risk = rm.current_balance * config.max_risk_per_trade
        assert abs(risk_amount - expected_risk) < 1.0  # Допуск $1

    def test_confidence_scales_size(self, rm):
        signal_full = make_long_signal(confidence=1.0)
        signal_half = make_long_signal(confidence=0.5)
        result_full = rm.check(signal_full, [])
        result_half = rm.check(signal_half, [])
        assert result_full.position_size > result_half.position_size

    def test_no_signal_rejected(self, rm):
        signal = Signal(
            direction=SignalDirection.NONE,
            entry_price=50_000.0,
            stop_loss=49_000.0,
        )
        result = rm.check(signal, [])
        assert not result.approved


class TestDrawdownGuard:
    def test_stops_at_max_drawdown(self, rm, config):
        # Симулируем просадку: уменьшаем баланс руками
        rm.peak_balance = 10_000.0
        rm.current_balance = 8_900.0  # 11% просадка > 10% лимита

        signal = make_long_signal()
        result = rm.check(signal, [])
        assert not result.approved
        assert "просадк" in result.rejection_reason.lower() or "drawdown" in result.rejection_reason.lower()

    def test_allows_under_max_drawdown(self, rm):
        rm.peak_balance = 10_000.0
        rm.current_balance = 9_500.0  # 5% просадка — допустимо

        signal = make_long_signal()
        result = rm.check(signal, [])
        assert result.approved


class TestMaxPositions:
    def test_blocks_when_max_positions_reached(self, rm, config):
        open_positions = [make_open_position() for _ in range(config.max_open_positions)]
        signal = make_long_signal()
        result = rm.check(signal, open_positions)
        assert not result.approved
        assert str(config.max_open_positions) in result.rejection_reason

    def test_allows_when_under_limit(self, rm, config):
        open_positions = [make_open_position() for _ in range(config.max_open_positions - 1)]
        signal = make_long_signal()
        result = rm.check(signal, open_positions)
        assert result.approved


class TestRRRatio:
    def test_blocks_bad_rr_ratio(self, rm):
        # Стоп 1000, тейк 500 → R:R = 0.5 < 1.5
        signal = make_long_signal(entry=50_000, stop=49_000, tp=50_500)
        result = rm.check(signal, [])
        assert not result.approved
        assert "R:R" in result.rejection_reason or "невыгодно" in result.rejection_reason

    def test_allows_good_rr_ratio(self, rm):
        # Стоп 1000, тейк 2000 → R:R = 2.0 > 1.5
        signal = make_long_signal(entry=50_000, stop=49_000, tp=52_000)
        result = rm.check(signal, [])
        assert result.approved

    def test_no_tp_skips_rr_check(self, rm):
        signal = Signal(
            direction=SignalDirection.LONG,
            entry_price=50_000,
            stop_loss=49_000,
            take_profit=None,  # Нет тейка — проверка R:R пропускается
            strategy_name="test",
        )
        result = rm.check(signal, [])
        assert result.approved


class TestStopLossRequired:
    def test_blocks_zero_stop_loss(self, rm):
        signal = Signal(
            direction=SignalDirection.LONG,
            entry_price=50_000,
            stop_loss=0.0,
            strategy_name="test",
        )
        result = rm.check(signal, [])
        assert not result.approved


class TestRecordClosedPosition:
    def test_updates_balance_on_win(self, rm):
        initial = rm.current_balance
        pos = Position(
            symbol="BTC/USDT",
            direction=SignalDirection.LONG,
            entry_price=50_000.0,
            size=0.01,
            stop_loss=49_000.0,
        )
        pos.close(51_000.0)  # PnL = (51000 - 50000) * 0.01 = 10.0
        rm.record_closed_position(pos)
        assert rm.current_balance == pytest.approx(initial + 10.0)

    def test_updates_balance_on_loss(self, rm):
        initial = rm.current_balance
        pos = Position(
            symbol="BTC/USDT",
            direction=SignalDirection.LONG,
            entry_price=50_000.0,
            size=0.01,
            stop_loss=49_000.0,
        )
        pos.close(49_000.0)  # PnL = (49000 - 50000) * 0.01 = -10.0
        rm.record_closed_position(pos)
        assert rm.current_balance == pytest.approx(initial - 10.0)

    def test_updates_peak_balance(self, rm):
        pos = Position(
            symbol="BTC/USDT",
            direction=SignalDirection.LONG,
            entry_price=50_000.0,
            size=1.0,
            stop_loss=49_000.0,
        )
        pos.close(60_000.0)  # +10000 profit
        rm.record_closed_position(pos)
        assert rm.peak_balance == rm.current_balance


class TestStatsSummary:
    def test_summary_returns_string(self, rm):
        s = rm.stats_summary()
        assert isinstance(s, str)
        assert "Balance" in s
        assert "PnL" in s
