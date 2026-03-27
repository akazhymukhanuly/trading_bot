"""
app/market_regime.py — Детектор рыночного режима / Market Regime Detector

Определяет текущий режим рынка на основе технических индикаторов:
- ADX (Average Directional Index) → сила тренда
- ATR (Average True Range)       → волатильность
- BB Width (Bollinger Bands)      → сжатие/расширение диапазона
- EMA cross                       → направление тренда

Схема принятия решений / Decision flow:
    if ATR >> historical_atr → HIGH_VOLATILITY
    elif ADX > threshold     → TREND (bullish/bearish по EMA)
    elif BB_width < tight    → RANGE (консолидация)
    else                     → NO_TRADE
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

from app.config import Config
from app.types import Candle, MarketSnapshot, RegimeType, TrendDirection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Результат детекции / Detection result
# ---------------------------------------------------------------------------

@dataclass
class RegimeResult:
    """Результат анализа режима рынка."""
    regime: RegimeType
    direction: TrendDirection = TrendDirection.NEUTRAL
    confidence: float = 1.0          # 0.0 — 1.0
    adx: float = 0.0
    atr: float = 0.0
    atr_ratio: float = 1.0           # текущий ATR / исторический средний ATR
    bb_width: float = 0.0
    reason: str = ""                  # Объяснение решения / Explanation

    def __str__(self) -> str:
        return (
            f"Regime={self.regime.value} dir={self.direction.value} "
            f"conf={self.confidence:.2f} ADX={self.adx:.1f} "
            f"ATR_ratio={self.atr_ratio:.2f} | {self.reason}"
        )


# ---------------------------------------------------------------------------
# Вспомогательные расчёты / Helper calculations
# ---------------------------------------------------------------------------

def _compute_atr(candles: Sequence[Candle], period: int = 14) -> list[float]:
    """
    Простой расчёт ATR без внешних библиотек.
    Возвращает список ATR-значений той же длины, что и входные данные.
    Первые `period` элементов равны NaN (0.0 как заглушка).
    """
    if len(candles) < 2:
        return [0.0] * len(candles)

    true_ranges: list[float] = [0.0]  # первое значение — нет предыдущей свечи
    for i in range(1, len(candles)):
        prev_close = candles[i - 1].close
        c = candles[i]
        tr = max(
            c.high - c.low,
            abs(c.high - prev_close),
            abs(c.low - prev_close),
        )
        true_ranges.append(tr)

    # Экспоненциальное сглаживание (Wilder's smoothing)
    atrs: list[float] = [0.0] * len(true_ranges)
    if len(true_ranges) >= period:
        atrs[period - 1] = sum(true_ranges[:period]) / period
        k = 1.0 / period
        for i in range(period, len(true_ranges)):
            atrs[i] = true_ranges[i] * k + atrs[i - 1] * (1 - k)

    return atrs


def _compute_ema(prices: list[float], period: int) -> list[float]:
    """Простая EMA без pandas."""
    if len(prices) < period:
        return [0.0] * len(prices)
    emas = [0.0] * len(prices)
    emas[period - 1] = sum(prices[:period]) / period
    k = 2.0 / (period + 1)
    for i in range(period, len(prices)):
        emas[i] = prices[i] * k + emas[i - 1] * (1 - k)
    return emas


def _compute_bb_width(prices: list[float], period: int = 20, std_mult: float = 2.0) -> list[float]:
    """
    Bollinger Band Width = (Upper - Lower) / Middle.
    Высокие значения → расширение, низкие → сжатие (консолидация).
    """
    widths = [0.0] * len(prices)
    for i in range(period - 1, len(prices)):
        window = prices[i - period + 1 : i + 1]
        mean = sum(window) / period
        variance = sum((x - mean) ** 2 for x in window) / period
        std = variance ** 0.5
        if mean > 0:
            widths[i] = (std_mult * 2 * std) / mean
    return widths


def _compute_adx(candles: Sequence[Candle], period: int = 14) -> list[float]:
    """
    Proper Wilder's ADX (Average Directional Index).

    Steps:
      1. True Range, +DM, -DM per bar
      2. Wilder's smoothing (rolling sum initialised with simple sum)
      3. DI+ = 100 * smooth(+DM) / smooth(TR)
         DI- = 100 * smooth(-DM) / smooth(TR)
         DX  = 100 * |DI+ - DI-| / (DI+ + DI-)
      4. ADX = Wilder's smoothing of DX, warm-up starts at index 2*period-2

    Returns list same length as `candles`; first 2*period-2 values are 0.
    """
    n = len(candles)
    if n < period + 1:
        return [0.0] * n

    tr_list: list[float] = [0.0]
    pdm_list: list[float] = [0.0]
    mdm_list: list[float] = [0.0]

    for i in range(1, n):
        h = candles[i].high
        lo = candles[i].low
        pc = candles[i - 1].close
        tr = max(h - lo, abs(h - pc), abs(lo - pc))
        tr_list.append(tr)

        up = candles[i].high - candles[i - 1].high
        dn = candles[i - 1].low - candles[i].low
        pdm_list.append(up if (up > dn and up > 0) else 0.0)
        mdm_list.append(dn if (dn > up and dn > 0) else 0.0)

    def _wilder_smooth(values: list[float]) -> list[float]:
        """Wilder's smoothing: init = sum of first `period`, then rolling."""
        out = [0.0] * n
        if n < period:
            return out
        out[period - 1] = sum(values[:period])
        for i in range(period, n):
            out[i] = out[i - 1] - (out[i - 1] / period) + values[i]
        return out

    atr_w = _wilder_smooth(tr_list)
    pdm_w = _wilder_smooth(pdm_list)
    mdm_w = _wilder_smooth(mdm_list)

    # DX values
    dx_list = [0.0] * n
    for i in range(period - 1, n):
        if atr_w[i] == 0:
            continue
        di_plus = 100.0 * pdm_w[i] / atr_w[i]
        di_minus = 100.0 * mdm_w[i] / atr_w[i]
        di_sum = di_plus + di_minus
        dx_list[i] = 100.0 * abs(di_plus - di_minus) / di_sum if di_sum > 0 else 0.0

    # ADX = Wilder's smoothing of DX, starting at index 2*period-2
    adx = [0.0] * n
    start = 2 * period - 2
    if start >= n:
        return adx

    dx_window = dx_list[period - 1: 2 * period - 1]
    if len(dx_window) < period:
        return adx

    adx[start] = sum(dx_window) / period
    for i in range(start + 1, n):
        adx[i] = (adx[i - 1] * (period - 1) + dx_list[i]) / period

    return adx


# ---------------------------------------------------------------------------
# Главный детектор / Main Detector
# ---------------------------------------------------------------------------

class RegimeDetector:
    """
    Определяет текущий рыночный режим по набору свечей.

    Использование / Usage:
        detector = RegimeDetector(config)
        result = detector.detect(candles)
        print(result.regime)  # RegimeType.TREND
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def detect(self, candles: Sequence[Candle]) -> RegimeResult:
        """
        Главный метод: принимает историю свечей, возвращает текущий режим.
        Минимум lookback свечей для надёжного определения.
        """
        n = len(candles)
        min_required = self.config.regime_lookback

        if n < min_required:
            logger.warning(
                "Недостаточно свечей для детекции режима: %d < %d (нужно минимум)",
                n, min_required,
            )
            return RegimeResult(
                regime=RegimeType.NO_TRADE,
                reason=f"Недостаточно данных ({n}/{min_required} свечей)",
            )

        closes = [c.close for c in candles]
        atrs = _compute_atr(candles, period=self.config.atr_period)
        adxs = _compute_adx(candles, period=self.config.atr_period)
        bb_widths = _compute_bb_width(closes, period=self.config.bb_period, std_mult=self.config.bb_std)
        emas_fast = _compute_ema(closes, self.config.ema_fast_period)
        emas_slow = _compute_ema(closes, self.config.ema_slow_period)

        # Текущие значения (последний индекс)
        current_atr = atrs[-1]
        current_adx = adxs[-1]
        current_bb_width = bb_widths[-1]
        current_ema_fast = emas_fast[-1]
        current_ema_slow = emas_slow[-1]

        # Исторический средний ATR (за lookback период) — для сравнения
        historical_atrs = [v for v in atrs[-min_required:] if v > 0]
        historical_avg_atr = sum(historical_atrs) / len(historical_atrs) if historical_atrs else 1.0
        atr_ratio = current_atr / historical_avg_atr if historical_avg_atr > 0 else 1.0

        snapshot = MarketSnapshot(
            candle=candles[-1],
            atr=current_atr,
            adx=current_adx,
            bb_width=current_bb_width,
            ema_fast=current_ema_fast,
            ema_slow=current_ema_slow,
        )

        return self._classify(snapshot, atr_ratio)

    def _classify(self, snap: MarketSnapshot, atr_ratio: float) -> RegimeResult:
        """
        Дерево решений для классификации режима.
        Порядок проверок важен: HIGH_VOL → TREND → RANGE → NO_TRADE
        """
        atr = snap.atr
        adx = snap.adx
        bb_width = snap.bb_width
        ema_fast = snap.ema_fast
        ema_slow = snap.ema_slow

        # 1. Высокая волатильность — торговать опасно
        if atr_ratio > self.config.atr_volatility_multiplier:
            return RegimeResult(
                regime=RegimeType.HIGH_VOLATILITY,
                confidence=min(1.0, (atr_ratio - self.config.atr_volatility_multiplier) / 2.0 + 0.5),
                adx=adx,
                atr=atr,
                atr_ratio=atr_ratio,
                bb_width=bb_width,
                reason=f"ATR ratio={atr_ratio:.2f} > порог {self.config.atr_volatility_multiplier}",
            )

        # 2. Тренд — ADX выше порога
        if adx >= self.config.adx_trend_threshold:
            direction = (
                TrendDirection.BULLISH if ema_fast > ema_slow else TrendDirection.BEARISH
            )
            confidence = min(1.0, (adx - self.config.adx_trend_threshold) / 25.0 + 0.5)
            return RegimeResult(
                regime=RegimeType.TREND,
                direction=direction,
                confidence=confidence,
                adx=adx,
                atr=atr,
                atr_ratio=atr_ratio,
                bb_width=bb_width,
                reason=f"ADX={adx:.1f} >= {self.config.adx_trend_threshold}, EMA {direction.value}",
            )

        # 3. Боковик — BB Width сужен (сжатие волатильности)
        # Порог BB Width зависит от инструмента; 0.05 типично для крипты
        bb_range_threshold = self.config.bb_width_threshold
        if bb_width < bb_range_threshold and bb_width > 0:
            return RegimeResult(
                regime=RegimeType.RANGE,
                confidence=max(0.3, 1.0 - bb_width / bb_range_threshold),
                adx=adx,
                atr=atr,
                atr_ratio=atr_ratio,
                bb_width=bb_width,
                reason=f"BB_width={bb_width:.4f} < {bb_range_threshold} (узкий диапазон)",
            )

        # 4. Неопределённость — торговля запрещена
        return RegimeResult(
            regime=RegimeType.NO_TRADE,
            confidence=0.5,
            adx=adx,
            atr=atr,
            atr_ratio=atr_ratio,
            bb_width=bb_width,
            reason="Нет чёткого режима — ADX слабый, BB не сужен, ATR нормальный",
        )
