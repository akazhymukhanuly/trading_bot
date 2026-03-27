"""
app/ml_scorer.py — ML signal filter for hybrid rule-based + ML trading

Loads a pre-trained GradientBoosting model (produced by research/trainer.py)
and scores incoming signals from the rule-based strategies.

The ML scorer acts as a "no-trade gate" or confidence adjuster — it does NOT
generate signals on its own. The decision pipeline remains:

    OHLCV → Regime → Strategy (rule-based) → [ML gate] → Risk → Execution

How the gate works:
    1. Strategy generates a Signal with a direction (LONG/SHORT/NONE)
    2. MLScorer.score(candles, signal) is called
    3. If direction is NONE, score is skipped (returns signal unchanged)
    4. Otherwise, compute features from recent candles
    5. Model predicts P(forward_return_matches_direction)
    6. If P < threshold → signal confidence is reduced to 0 (converted to NONE)
    7. If P >= threshold → signal confidence is optionally scaled by P

Model must be trained with research/trainer.py and saved to:
    data/research/models/<symbol_safe>_<timeframe>.joblib

Enable via environment variable (keeps live/paper safety intact):
    ML_SCORER_ENABLED=true in .env

Explicit limitations:
    - Model is trained offline on historical data; distributional shift degrades it.
    - Feature computation requires ≥60 candles; gate is a no-op with fewer bars.
    - Model does not know current news, funding rates, or order book state.
    - A high ML probability is NOT a guarantee of profit.
    - The gate can only suppress signals (no-trade bias) — it will never
      generate a trade the rule-based strategies wouldn't have.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

_MODELS_DIR = Path("data/research/models")
_MIN_CANDLES_FOR_SCORING = 60


class MLScorer:
    """
    Optional ML confidence gate for rule-based signals.

    Usage:
        scorer = MLScorer.load("BTC/USDT", "15m")
        if scorer:
            signal = scorer.apply(candles, signal)
    """

    def __init__(self, clf, feature_names: list[str], threshold: float, symbol: str, timeframe: str):
        self._clf = clf
        self._feature_names = feature_names
        self._threshold = threshold
        self.symbol = symbol
        self.timeframe = timeframe
        self._score_count = 0
        self._gate_count = 0
        logger.info(
            "MLScorer loaded for %s %s | features=%d | threshold=%.2f",
            symbol, timeframe, len(feature_names), threshold,
        )

    @classmethod
    def load(cls, symbol: str, timeframe: str) -> Optional["MLScorer"]:
        """
        Load a trained model for the given symbol/timeframe.
        Returns None if no model exists (gate is disabled).
        """
        try:
            import joblib  # type: ignore[import]
        except ImportError:
            logger.warning("joblib not available — ML scorer disabled. pip install scikit-learn")
            return None

        safe = symbol.replace("/", "_")
        model_path = _MODELS_DIR / f"{safe}_{timeframe}.joblib"
        if not model_path.exists():
            logger.debug("No ML model at %s — scorer disabled for %s %s", model_path, symbol, timeframe)
            return None

        try:
            bundle = joblib.load(model_path)
            return cls(
                clf=bundle["clf"],
                feature_names=bundle["feature_names"],
                threshold=bundle["threshold"],
                symbol=symbol,
                timeframe=timeframe,
            )
        except Exception as exc:
            logger.warning("Failed to load ML model from %s: %s — scorer disabled", model_path, exc)
            return None

    def apply(self, candles: Sequence, signal) -> object:
        """
        Apply the ML gate to a signal. Returns the (possibly suppressed) signal.

        Args:
            candles:  Recent candles (app.types.Candle objects).
            signal:   app.types.Signal object from a rule-based strategy.

        Returns:
            The same signal, or a NONE signal if the ML gate blocks it.
        """
        from app.types import SignalDirection

        # Don't score NONE signals
        if signal.direction == SignalDirection.NONE:
            return signal

        if len(candles) < _MIN_CANDLES_FOR_SCORING:
            logger.debug(
                "ML scorer: not enough candles (%d < %d) — passing signal through",
                len(candles), _MIN_CANDLES_FOR_SCORING,
            )
            return signal

        features = self._compute_features(candles)
        if features is None:
            return signal  # computation failed, pass through

        prob = self._predict_proba(features, signal.direction)
        if prob is None:
            return signal

        self._score_count += 1

        if prob < self._threshold:
            self._gate_count += 1
            logger.info(
                "ML gate BLOCKED %s signal for %s | P=%.3f < threshold=%.2f "
                "(gated %d/%d = %.1f%%)",
                signal.direction.value, self.symbol,
                prob, self._threshold,
                self._gate_count, self._score_count,
                100 * self._gate_count / self._score_count,
            )
            # Return NONE signal preserving strategy_name for logging
            from app.types import Signal
            return Signal(
                direction=SignalDirection.NONE,
                entry_price=signal.entry_price,
                stop_loss=0.0,
                strategy_name=signal.strategy_name,
                reason=(
                    f"ML gate: P({signal.direction.value})={prob:.3f} < "
                    f"threshold={self._threshold:.2f} — suppressed"
                ),
            )

        # Scale confidence by ML probability (optional boost)
        scaled_conf = min(signal.confidence * (0.5 + prob * 0.5), 0.95)
        logger.debug(
            "ML gate PASSED %s | P=%.3f >= %.2f | conf: %.2f → %.2f",
            signal.direction.value, prob, self._threshold,
            signal.confidence, scaled_conf,
        )

        # Return signal with adjusted confidence
        from app.types import Signal
        return Signal(
            direction=signal.direction,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            confidence=scaled_conf,
            strategy_name=signal.strategy_name,
            reason=signal.reason + f" [ML P={prob:.2f}]",
        )

    def gate_rate(self) -> float:
        """Fraction of scored signals that were blocked by the ML gate."""
        if self._score_count == 0:
            return 0.0
        return self._gate_count / self._score_count

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _compute_features(self, candles: Sequence) -> Optional[dict]:
        """Compute live feature dict from candle sequence."""
        try:
            closes = [c.close for c in candles]
            highs = [c.high for c in candles]
            lows = [c.low for c in candles]
            volumes = [c.volume for c in candles]
        except AttributeError:
            logger.debug("ML scorer: unexpected candle format")
            return None

        try:
            from research.features import compute_live_features
            return compute_live_features(closes, highs, lows, volumes)
        except ImportError:
            logger.debug("research.features not importable — ML scorer disabled")
            return None
        except Exception as exc:
            logger.debug("compute_live_features error: %s", exc)
            return None

    def _predict_proba(self, features: dict, direction) -> Optional[float]:
        """Run model inference and return P(profitable) for the given direction."""
        from app.types import SignalDirection
        import numpy as np

        try:
            # Build feature vector in the correct order
            row = []
            for name in self._feature_names:
                val = features.get(name, float("nan"))
                row.append(val)

            row_arr = np.array(row, dtype=float)
            if np.any(np.isnan(row_arr)):
                missing = [n for n, v in zip(self._feature_names, row) if np.isnan(v)]
                logger.debug("ML scorer: NaN in features %s — passing through", missing[:3])
                return None

            prob = self._clf.predict_proba(row_arr.reshape(1, -1))[0, 1]

            # Model is trained on label_binary = 1 means price goes UP.
            # For SHORT signals, we want P(price goes DOWN) = 1 - P(price goes UP)
            if direction == SignalDirection.SHORT:
                prob = 1.0 - prob

            return float(prob)

        except Exception as exc:
            logger.debug("ML predict_proba error: %s", exc)
            return None


class NoOpScorer:
    """
    Drop-in replacement when ML is disabled.
    Returns signals unchanged — no scoring overhead.
    """

    def apply(self, candles: Sequence, signal) -> object:
        return signal

    def gate_rate(self) -> float:
        return 0.0


def build_scorer(symbol: str, timeframe: str, enabled: bool = False) -> MLScorer | NoOpScorer:
    """
    Factory: return an MLScorer if enabled and model exists, else NoOpScorer.

    The StrategySelector uses this to optionally inject ML filtering.

    Args:
        symbol:     Trading symbol
        timeframe:  Candle timeframe
        enabled:    Read from config.ml_scorer_enabled (env: ML_SCORER_ENABLED)
    """
    if not enabled:
        return NoOpScorer()

    scorer = MLScorer.load(symbol, timeframe)
    if scorer is None:
        logger.info(
            "ML_SCORER_ENABLED=true but no model found for %s %s — "
            "running without ML filter. Train with: "
            "python -m research.run_research train --symbol %s --timeframe %s",
            symbol, timeframe, symbol, timeframe,
        )
        return NoOpScorer()

    return scorer
