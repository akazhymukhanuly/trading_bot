"""
app/strategies.py — Торговые стратегии / Trading Strategies

Архитектура / Architecture:
    - BaseStrategy — абстрактный интерфейс, который должна реализовать каждая стратегия
    - TrendFollowStrategy — EMA crossover для TREND режима
    - MeanReversionStrategy — торговля от Bollinger Bands для RANGE режима
    - HighVolatilityStrategy — осторожная торговля при высокой волатильности
    - StrategySelector — выбирает подходящую стратегию по текущему режиму

Чтобы добавить новую стратегию:
    1. Наследуй от BaseStrategy
    2. Реализуй метод generate_signal()
    3. Зарегистрируй в StrategySelector._registry
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Sequence

from app.config import Config
from app.market_regime import RegimeResult
from app.types import Candle, RegimeType, Signal, SignalDirection, TrendDirection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Базовый класс / Base class
# ---------------------------------------------------------------------------

class BaseStrategy(ABC):
    """
    Интерфейс торговой стратегии.
    Каждая стратегия получает историю свечей и результат анализа режима,
    и возвращает торговый сигнал.
    """

    name: str = "base"

    def __init__(self, config: Config) -> None:
        self.config = config

    @abstractmethod
    def generate_signal(
        self,
        candles: Sequence[Candle],
        regime: RegimeResult,
    ) -> Signal:
        """
        Сгенерировать торговый сигнал на основе текущих данных.
        Возвращает Signal с direction=NONE если нет сигнала.
        """
        ...

    def _no_signal(self, reason: str = "") -> Signal:
        """Вспомогательный метод: вернуть пустой сигнал."""
        candle_price = 0.0  # Будет заполнено выше в стеке при необходимости
        return Signal(
            direction=SignalDirection.NONE,
            entry_price=candle_price,
            stop_loss=0.0,
            strategy_name=self.name,
            reason=reason or "Нет сигнала",
        )


# ---------------------------------------------------------------------------
# Стратегии / Strategies
# ---------------------------------------------------------------------------

class TrendFollowStrategy(BaseStrategy):
    """
    Стратегия следования тренду (EMA Crossover + Pullback).

    Логика / Logic:
    - LONG crossover: быстрая EMA пересекает медленную снизу вверх
    - SHORT crossover: быстрая EMA пересекает медленную сверху вниз
    - LONG pullback: тренд бычий + цена откатилась к быстрой EMA + RSI < 55
    - SHORT pullback: тренд медвежий + цена отскочила к быстрой EMA + RSI > 45
    - Стоп-лосс: ATR * 1.5 от точки входа
    - Тейк-профит: ATR * 3.0 (соотношение риск/доход 1:2)

    Рекомендован для: TREND режима.
    """

    name = "trend_follow_ema"

    def generate_signal(self, candles: Sequence[Candle], regime: RegimeResult) -> Signal:
        if len(candles) < self.config.ema_slow_period + 5:
            return self._no_signal("Недостаточно свечей для EMA")

        closes = [c.close for c in candles]
        current_price = closes[-1]
        atr = regime.atr if regime.atr > 0 else current_price * 0.01

        fast_p = self.config.ema_fast_period
        slow_p = self.config.ema_slow_period
        ema_fast_now = _simple_ema_last(closes, fast_p)
        ema_slow_now = _simple_ema_last(closes, slow_p)
        ema_fast_prev = _simple_ema_last(closes[:-1], fast_p)
        ema_slow_prev = _simple_ema_last(closes[:-1], slow_p)
        ema200 = _simple_ema_last(closes, min(200, len(closes)))

        stop_distance = atr * 2.0
        tp_distance = atr * 4.0

        # 1. Золотой крест / Golden cross → LONG
        if ema_fast_prev <= ema_slow_prev and ema_fast_now > ema_slow_now and current_price > ema200:
            return Signal(
                direction=SignalDirection.LONG,
                entry_price=current_price,
                stop_loss=current_price - stop_distance,
                take_profit=current_price + tp_distance,
                confidence=regime.confidence,
                strategy_name=self.name,
                reason=f"EMA golden cross: fast={ema_fast_now:.2f} > slow={ema_slow_now:.2f}",
            )

        # 2. Мёртвый крест / Death cross → SHORT
        if ema_fast_prev >= ema_slow_prev and ema_fast_now < ema_slow_now and current_price < ema200:
            return Signal(
                direction=SignalDirection.SHORT,
                entry_price=current_price,
                stop_loss=current_price + stop_distance,
                take_profit=current_price - tp_distance,
                confidence=regime.confidence,
                strategy_name=self.name,
                reason=f"EMA death cross: fast={ema_fast_now:.2f} < slow={ema_slow_now:.2f}",
            )

        # 3. Pullback entry в направлении тренда (без пересечения)
        rsi = _compute_rsi(closes, period=14)
        pullback_zone = atr * 0.6  # Чуть шире — больше качественных откатов

        # Бычий тренд: откат к EMA + RSI нейтральный (не перекуплен, не перепродан)
        if (
            regime.direction == TrendDirection.BULLISH
            and ema_fast_now > ema_slow_now
            and abs(current_price - ema_fast_now) <= pullback_zone
            and rsi < 50  # строже чем раньше (было 55) — ждём реального отката
            and current_price > ema200
        ):
            return Signal(
                direction=SignalDirection.LONG,
                entry_price=current_price,
                stop_loss=current_price - stop_distance,
                take_profit=current_price + tp_distance,
                confidence=regime.confidence * 0.8,
                strategy_name=self.name,
                reason=f"Pullback LONG: цена {current_price:.2f} у EMA {ema_fast_now:.2f}, RSI={rsi:.1f}",
            )

        # Медвежий тренд: отскок к EMA + RSI нейтральный (не перепродан, не перекуплен)
        if (
            regime.direction == TrendDirection.BEARISH
            and ema_fast_now < ema_slow_now
            and abs(current_price - ema_fast_now) <= pullback_zone
            and rsi > 50  # строже чем раньше (было 45) — ждём реального отскока
            and current_price < ema200
        ):
            return Signal(
                direction=SignalDirection.SHORT,
                entry_price=current_price,
                stop_loss=current_price + stop_distance,
                take_profit=current_price - tp_distance,
                confidence=regime.confidence * 0.8,
                strategy_name=self.name,
                reason=f"Pullback SHORT: цена {current_price:.2f} у EMA {ema_fast_now:.2f}, RSI={rsi:.1f}",
            )

        return self._no_signal(
            f"Нет сигнала: EMA gap={abs(current_price - ema_fast_now):.2f} > zone={pullback_zone:.2f}, RSI={rsi:.1f}"
        )


class MeanReversionStrategy(BaseStrategy):
    """
    Стратегия возврата к среднему (Bollinger Bands).

    Логика / Logic:
    - LONG: цена касается нижней полосы BB + RSI < 30 (oversold)
    - SHORT: цена касается верхней полосы BB + RSI > 70 (overbought)
    - Стоп-лосс: за пределами полосы + 0.5 ATR
    - Тейк-профит: средняя линия BB (mean reversion target)

    Рекомендован для: RANGE режима.
    """

    name = "mean_reversion_bb"

    def generate_signal(self, candles: Sequence[Candle], regime: RegimeResult) -> Signal:
        if len(candles) < self.config.bb_period + 1:
            return self._no_signal("Недостаточно свечей для BB")

        closes = [c.close for c in candles]
        current_price = closes[-1]
        atr = regime.atr if regime.atr > 0 else current_price * 0.01

        # Расчёт Bollinger Bands
        window = closes[-self.config.bb_period :]
        bb_mid = sum(window) / len(window)
        variance = sum((x - bb_mid) ** 2 for x in window) / len(window)
        bb_std = variance ** 0.5
        bb_upper = bb_mid + self.config.bb_std * bb_std
        bb_lower = bb_mid - self.config.bb_std * bb_std

        # EMA50 slope filter — avoid fading strong trends
        ema50 = _simple_ema_last(closes, 50)
        ema50_prev = _simple_ema_last(closes[:-10], 50) if len(closes) > 60 else ema50
        ema_slope_pct = (ema50 - ema50_prev) / ema50_prev if ema50_prev > 0 else 0.0
        SLOPE_THRESHOLD = 0.003  # 0.3% — немного шире, больше сигналов в range

        # Volume filter — skip if volume is spiking (breakout, not reversion)
        volumes = [c.volume for c in candles]
        avg_vol_20 = sum(volumes[-21:-1]) / 20 if len(volumes) >= 21 else volumes[-1]
        vol_ratio = volumes[-1] / avg_vol_20 if avg_vol_20 > 0 else 1.0
        if vol_ratio > 2.5:  # было 2.0 — чуть мягче фильтр объёма
            return self._no_signal(f"Volume spike {vol_ratio:.1f}x — potential breakout, skip reversion")

        rsi = _compute_rsi(closes, period=14)

        # Цена у нижней полосы + RSI перепродан → LONG
        if current_price <= bb_lower and rsi < 30 and ema_slope_pct < SLOPE_THRESHOLD:
            return Signal(
                direction=SignalDirection.LONG,
                entry_price=current_price,
                stop_loss=bb_lower - atr * 0.5,
                take_profit=bb_mid,       # Возврат к среднему
                confidence=regime.confidence * 0.9,
                strategy_name=self.name,
                reason=f"BB LONG: цена {current_price:.2f} у нижней BB {bb_lower:.2f}, RSI={rsi:.1f}, цель: {bb_mid:.2f}",
            )

        # Цена у верхней полосы + RSI перекуплен → SHORT
        if current_price >= bb_upper and rsi > 70 and ema_slope_pct > -SLOPE_THRESHOLD:
            return Signal(
                direction=SignalDirection.SHORT,
                entry_price=current_price,
                stop_loss=bb_upper + atr * 0.5,
                take_profit=bb_mid,
                confidence=regime.confidence * 0.9,
                strategy_name=self.name,
                reason=f"BB SHORT: цена {current_price:.2f} у верхней BB {bb_upper:.2f}, RSI={rsi:.1f}, цель: {bb_mid:.2f}",
            )

        return self._no_signal(f"Цена {current_price:.2f} внутри BB [{bb_lower:.2f}, {bb_upper:.2f}], RSI={rsi:.1f}")


class HighVolatilityStrategy(BaseStrategy):
    """
    Стратегия для высокой волатильности — торговля пробоев (Breakout).

    Логика:
    - LONG: цена пробивает максимум последних N свечей вверх
    - SHORT: цена пробивает минимум последних N свечей вниз
    - Стоп-лосс: ATR * 1.0 (тесный стоп при волатильности)
    - Тейк-профит: ATR * 2.0

    Рекомендован для: HIGH_VOLATILITY режима.
    """

    name = "high_vol_breakout"
    LOOKBACK = 10  # Период для поиска пробоя

    def generate_signal(self, candles: Sequence[Candle], regime: RegimeResult) -> Signal:
        if len(candles) < self.LOOKBACK + 2:
            return self._no_signal("Недостаточно свечей для breakout")

        # При очень высокой волатильности (ATR ratio > 3.5) — не торгуем
        if regime.atr_ratio > 3.5:
            logger.info(
                "HIGH_VOLATILITY экстремальная (ATR ratio=%.2f) — пропускаем",
                regime.atr_ratio,
            )
            return self._no_signal(
                f"Экстремальная волатильность (ATR ratio={regime.atr_ratio:.2f}) — слишком рискованно"
            )

        current = candles[-1]
        prev_candles = candles[-(self.LOOKBACK + 1):-1]
        atr = regime.atr if regime.atr > 0 else current.close * 0.01

        high_n = max(c.high for c in prev_candles)
        low_n = min(c.low for c in prev_candles)
        stop_distance = atr * 1.0
        tp_distance = atr * 2.0

        # Пробой вверх
        if current.close > high_n:
            return Signal(
                direction=SignalDirection.LONG,
                entry_price=current.close,
                stop_loss=current.close - stop_distance,
                take_profit=current.close + tp_distance,
                confidence=regime.confidence * 0.7,
                strategy_name=self.name,
                reason=f"Breakout LONG: цена {current.close:.2f} > максимум {high_n:.2f} за {self.LOOKBACK} баров",
            )

        # Пробой вниз
        if current.close < low_n:
            return Signal(
                direction=SignalDirection.SHORT,
                entry_price=current.close,
                stop_loss=current.close + stop_distance,
                take_profit=current.close - tp_distance,
                confidence=regime.confidence * 0.7,
                strategy_name=self.name,
                reason=f"Breakout SHORT: цена {current.close:.2f} < минимум {low_n:.2f} за {self.LOOKBACK} баров",
            )

        return self._no_signal(
            f"Нет пробоя: цена {current.close:.2f} в диапазоне [{low_n:.2f}, {high_n:.2f}]"
        )


class MomentumSpikeStrategy(BaseStrategy):
    """
    Импульсная стратегия на объёмном спайке (для альткоинов).

    Логика / Logic:
    - Ловит начало сильных направленных движений с подтверждением объёма.
    - LONG: объём > 2× среднего + RSI 55-78 + цена выше EMA fast
    - SHORT: объём > 2× среднего + RSI 22-45 + цена ниже EMA fast
    - Стоп-лосс: ATR * 1.2 (тесный — движение должно идти сразу)
    - Тейк-профит: ATR * 2.5

    Рекомендован для: TREND и HIGH_VOLATILITY режимов.
    Особенно эффективен для альткоинов с сильными импульсами.
    """

    name = "momentum_spike"
    VOLUME_LOOKBACK = 20
    VOLUME_SPIKE_MULT = 2.0  # было 2.5 — ловим больше импульсов

    def generate_signal(self, candles: Sequence[Candle], regime: RegimeResult) -> Signal:
        if len(candles) < self.VOLUME_LOOKBACK + 5:
            return self._no_signal("Недостаточно свечей для расчёта объёма")

        closes = [c.close for c in candles]
        volumes = [c.volume for c in candles]
        current_price = closes[-1]
        current_volume = volumes[-1]

        avg_volume = sum(volumes[-(self.VOLUME_LOOKBACK + 1):-1]) / self.VOLUME_LOOKBACK
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1.0

        if volume_ratio < self.VOLUME_SPIKE_MULT:
            return self._no_signal(
                f"Нет объёмного спайка: {volume_ratio:.2f}x < {self.VOLUME_SPIKE_MULT}x среднего"
            )

        rsi = _compute_rsi(closes, period=14)
        ema_fast = _simple_ema_last(closes, self.config.ema_fast_period)
        ema200 = _simple_ema_last(closes, min(200, len(closes)))
        atr = regime.atr if regime.atr > 0 else current_price * 0.01

        # Momentum LONG: RSI в зоне роста + цена выше EMA + выше EMA200 (с трендом)
        if 60 <= rsi <= 75 and current_price > ema_fast and current_price > ema200:
            confidence = min(
                0.95,
                0.60
                + min(volume_ratio - self.VOLUME_SPIKE_MULT, 3.0) * 0.06
                + (rsi - 58) * 0.005,
            )
            return Signal(
                direction=SignalDirection.LONG,
                entry_price=current_price,
                stop_loss=current_price - atr * 1.2,
                take_profit=current_price + atr * 2.5,
                confidence=confidence,
                strategy_name=self.name,
                reason=(
                    f"Momentum LONG: RSI={rsi:.1f}, объём={volume_ratio:.1f}x, "
                    f"цена={current_price:.4f} > EMA={ema_fast:.4f}, EMA200={ema200:.4f}"
                ),
            )

        # Momentum SHORT: RSI в зоне падения + цена ниже EMA + ниже EMA200 (с трендом)
        # RSI диапазон сужен (был 25-42), требуем подтверждение EMA200
        if 22 <= rsi <= 36 and current_price < ema_fast and current_price < ema200:
            confidence = min(
                0.95,
                0.60
                + min(volume_ratio - self.VOLUME_SPIKE_MULT, 3.0) * 0.06
                + (38 - rsi) * 0.005,
            )
            return Signal(
                direction=SignalDirection.SHORT,
                entry_price=current_price,
                stop_loss=current_price + atr * 1.2,
                take_profit=current_price - atr * 2.5,
                confidence=confidence,
                strategy_name=self.name,
                reason=(
                    f"Momentum SHORT: RSI={rsi:.1f}, объём={volume_ratio:.1f}x, "
                    f"цена={current_price:.4f} < EMA={ema_fast:.4f}, EMA200={ema200:.4f}"
                ),
            )

        return self._no_signal(
            f"Объём {volume_ratio:.1f}x, но RSI={rsi:.1f} не в импульсной зоне"
        )


class RSIReversalStrategy(BaseStrategy):
    """
    Контртрендовая стратегия на экстремальных значениях RSI.

    Логика:
    - LONG: RSI < 20 (экстремальная перепроданность) — ждём отскок
    - SHORT: RSI > 80 (экстремальная перекупленность) — ждём разворот вниз
    - Стоп-лосс: ATR * 2.0 (широкий — волатильность высокая при разворотах)
    - Тейк-профит: ATR * 3.0

    Применяется как конкурент в TREND режиме когда основная стратегия не даёт сигнал.
    """

    name = "rsi_reversal"

    def generate_signal(self, candles: Sequence[Candle], regime: RegimeResult) -> Signal:
        if len(candles) < 20:
            return self._no_signal("Недостаточно свечей")

        closes = [c.close for c in candles]
        current_price = closes[-1]
        atr = regime.atr if regime.atr > 0 else current_price * 0.01
        rsi = _compute_rsi(closes, period=14)

        stop_distance = atr * 1.8
        tp_distance = atr * 3.0

        if rsi < 15:
            return Signal(
                direction=SignalDirection.LONG,
                entry_price=current_price,
                stop_loss=current_price - stop_distance,
                take_profit=current_price + tp_distance,
                confidence=0.60,
                strategy_name=self.name,
                reason=f"RSI экстремально перепродан: {rsi:.1f} < 15, ожидаем отскок",
            )

        if rsi > 85:
            return Signal(
                direction=SignalDirection.SHORT,
                entry_price=current_price,
                stop_loss=current_price + stop_distance,
                take_profit=current_price - tp_distance,
                confidence=0.60,
                strategy_name=self.name,
                reason=f"RSI экстремально перекуплен: {rsi:.1f} > 85, ожидаем разворот",
            )

        return self._no_signal(f"RSI={rsi:.1f} не в зоне экстремума")


class NoTradeStrategy(BaseStrategy):
    """
    Стратегия для неопределённого режима.
    Всегда возвращает NONE — рынок непонятен, не торгуем.
    """

    name = "no_trade"

    def generate_signal(self, candles: Sequence[Candle], regime: RegimeResult) -> Signal:
        return self._no_signal("NO_TRADE режим — нет подходящего рыночного контекста")


# ---------------------------------------------------------------------------
# Селектор стратегий / Strategy Selector
# ---------------------------------------------------------------------------

class StrategySelector:
    """
    Выбирает стратегию на основе текущего рыночного режима.

    Для каждого режима запускаются все применимые стратегии,
    побеждает та, что даёт сигнал с наибольшей уверенностью (confidence).
    MomentumSpikeStrategy дополнительно проверяется в TREND и HIGH_VOLATILITY.

    Optional ML gate (hybrid mode):
        If an MLScorer (or NoOpScorer) is injected via set_ml_scorer(),
        the best rule-based signal is passed through it before being returned.
        The scorer can suppress the signal (return NONE) or scale its confidence.
        See app/ml_scorer.py and research/trainer.py for details.
    """

    # Режимы, в которых MomentumSpike конкурирует с основной стратегией
    _MOMENTUM_REGIMES = {RegimeType.TREND, RegimeType.HIGH_VOLATILITY}
    # Режимы, в которых RSIReversal конкурирует (перехватывает при экстремальном RSI)
    _REVERSAL_REGIMES = {RegimeType.RANGE, RegimeType.HIGH_VOLATILITY}

    def __init__(self, config: Config) -> None:
        self.config = config
        self._registry: dict[RegimeType, BaseStrategy] = {
            RegimeType.TREND: TrendFollowStrategy(config),
            RegimeType.RANGE: MeanReversionStrategy(config),
            RegimeType.HIGH_VOLATILITY: HighVolatilityStrategy(config),
            RegimeType.NO_TRADE: NoTradeStrategy(config),
        }
        self._momentum = MomentumSpikeStrategy(config)
        self._rsi_reversal = RSIReversalStrategy(config)
        # ML scorer — replaced at runtime via set_ml_scorer() if enabled
        self._ml_scorer = None  # type: ignore[assignment]

    def set_ml_scorer(self, scorer) -> None:
        """
        Inject an MLScorer or NoOpScorer for hybrid mode.
        Called once during bot initialisation if ML_SCORER_ENABLED=true.
        Safe to call at any time; replaces the previous scorer.
        """
        self._ml_scorer = scorer
        scorer_name = type(scorer).__name__
        logger.info("ML scorer set: %s", scorer_name)

    def select(self, regime: RegimeResult) -> BaseStrategy:
        """Вернуть основную стратегию для режима."""
        strategy = self._registry.get(regime.regime, self._registry[RegimeType.NO_TRADE])
        logger.debug("Основная стратегия: %s для режима %s", strategy.name, regime.regime.value)
        return strategy

    def generate_signal(
        self,
        candles: Sequence[Candle],
        regime: RegimeResult,
    ) -> Signal:
        """
        Запустить все применимые стратегии и вернуть сигнал с наибольшей уверенностью.
        Если несколько дают сигнал — побеждает наиболее уверенный.
        """
        candidates: list[Signal] = []

        # Основная стратегия режима
        primary = self.select(regime)
        primary_signal = primary.generate_signal(candles, regime)
        candidates.append(primary_signal)

        # Momentum конкурирует в подходящих режимах
        if regime.regime in self._MOMENTUM_REGIMES:
            momentum_signal = self._momentum.generate_signal(candles, regime)
            candidates.append(momentum_signal)

        # RSI Reversal конкурирует при экстремальных значениях RSI
        if regime.regime in self._REVERSAL_REGIMES:
            reversal_signal = self._rsi_reversal.generate_signal(candles, regime)
            candidates.append(reversal_signal)

        # Фильтруем реальные сигналы (не NONE), берём с макс. confidence
        actionable = [s for s in candidates if s.direction != SignalDirection.NONE]
        if actionable:
            best = max(actionable, key=lambda s: s.confidence)
            if len(actionable) > 1:
                others = ", ".join(
                    f"{s.strategy_name}({s.confidence:.2f})"
                    for s in actionable if s is not best
                )
                logger.info(
                    "Выбран лучший сигнал: %s(conf=%.2f) обошёл: %s",
                    best.strategy_name, best.confidence, others,
                )
            signal = best
        else:
            signal = primary_signal  # NONE от основной стратегии

        logger.info(
            "Сигнал: %s от %s | %s",
            signal.direction.value,
            signal.strategy_name,
            signal.reason,
        )

        # Trend alignment filter: в TREND режиме блокируем контр-трендовые сигналы.
        # Все 6 LONG сделок в медвежьем рынке были убыточны → блокируем.
        if (
            regime.regime == RegimeType.TREND
            and signal.direction != SignalDirection.NONE
            and regime.direction != TrendDirection.NEUTRAL
        ):
            counter_trend = (
                (regime.direction == TrendDirection.BEARISH and signal.direction == SignalDirection.LONG)
                or (regime.direction == TrendDirection.BULLISH and signal.direction == SignalDirection.SHORT)
            )
            if counter_trend:
                logger.info(
                    "Trend alignment filter: заблокирован %s от %s в %s тренде",
                    signal.direction.value, signal.strategy_name, regime.direction.value,
                )
                signal = Signal(
                    direction=SignalDirection.NONE,
                    entry_price=signal.entry_price,
                    stop_loss=0.0,
                    strategy_name="trend_alignment",
                    reason=(
                        f"Контр-трендовый сигнал заблокирован: "
                        f"{signal.direction.value} в {regime.direction.value} тренде"
                    ),
                )

        # Optional ML gate — only active if set_ml_scorer() was called with a real scorer
        if self._ml_scorer is not None and signal.direction != SignalDirection.NONE:
            signal = self._ml_scorer.apply(candles, signal)  # type: ignore[assignment]

        return signal

    def register(self, regime: RegimeType, strategy: BaseStrategy) -> None:
        """Зарегистрировать кастомную стратегию для режима."""
        self._registry[regime] = strategy
        logger.info("Зарегистрирована стратегия %s для режима %s", strategy.name, regime.value)


# ---------------------------------------------------------------------------
# Вспомогательные функции / Helpers
# ---------------------------------------------------------------------------

def _simple_ema_last(prices: list[float], period: int) -> float:
    """EMA последнего значения — для быстрого расчёта без накопления всей серии."""
    if len(prices) < period:
        return prices[-1] if prices else 0.0
    k = 2.0 / (period + 1)
    ema = sum(prices[:period]) / period
    for price in prices[period:]:
        ema = price * k + ema * (1 - k)
    return ema


def _compute_rsi(prices: list[float], period: int = 14) -> float:
    """RSI последнего значения (Wilder's smoothing). Возвращает 0-100."""
    if len(prices) < period + 1:
        return 50.0  # Нейтральное значение при нехватке данных

    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains = [d if d > 0 else 0.0 for d in deltas]
    losses = [-d if d < 0 else 0.0 for d in deltas]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))
