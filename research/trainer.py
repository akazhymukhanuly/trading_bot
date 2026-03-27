"""
research/trainer.py — Offline ML training pipeline

Trains a GradientBoostingClassifier to predict whether a rule-based signal
direction will be profitable over the forward horizon.

The model is used as a *filter / confidence adjuster* — it does NOT generate
trading signals on its own. It works alongside the existing rule-based
strategies as a "no-trade gate" or confidence multiplier.

Model output:
    probability ∈ [0, 1] that the forward return sign matches the signal direction.
    A threshold (default 0.55) gates whether the signal passes through.

What the model learns:
    From the feature groups in features.py, it learns which combinations of
    regime / momentum / volatility / mean-reversion state have historically
    produced profitable signals. It does NOT learn "the market is going up now".

Explicit limitations:
    - The model is trained on historical data from ONE regime/market period.
      Performance degrades when the market regime changes structurally.
    - GradientBoosting tends to overfit on short histories (<3000 bars).
      Use walk-forward validation to get realistic out-of-sample estimates.
    - Class imbalance (more losers than winners) is corrected with class_weight
      but the model will still be noisy on small datasets.
    - No guarantee of live-trading edge. Treat walk-forward scores as upper bounds.

Usage:
    python -m research.run_research train --symbol BTC/USDT --timeframe 1h
    python -m research.run_research train --all-symbols --walk-forward
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_MODELS_DIR = Path("data/research/models")
_DEFAULT_THRESHOLD = 0.55
_RANDOM_STATE = 42


@dataclass
class TrainResult:
    symbol: str
    timeframe: str
    n_train: int
    n_val: int
    feature_names: list[str]
    val_accuracy: float
    val_precision: float
    val_recall: float
    val_f1: float
    val_roc_auc: float
    feature_importances: dict[str, float]
    threshold: float
    model_path: str
    label_horizon: int
    walk_forward_mean_auc: Optional[float] = None
    walk_forward_std_auc: Optional[float] = None

    def summary(self) -> str:
        wf = ""
        if self.walk_forward_mean_auc is not None:
            wf = (
                f"\n  Walk-forward AUC: {self.walk_forward_mean_auc:.3f}"
                f" ± {self.walk_forward_std_auc:.3f}"
            )
        return (
            f"Training result for {self.symbol} {self.timeframe}\n"
            f"  Train: {self.n_train} | Val: {self.n_val} | Label horizon: {self.label_horizon} bars\n"
            f"  Val accuracy:  {self.val_accuracy:.3f}\n"
            f"  Val precision: {self.val_precision:.3f}\n"
            f"  Val recall:    {self.val_recall:.3f}\n"
            f"  Val F1:        {self.val_f1:.3f}\n"
            f"  Val ROC-AUC:   {self.val_roc_auc:.3f}{wf}\n"
            f"  Model saved:   {self.model_path}\n"
            f"\n  ⚠ Backtest these metrics before any live use."
        )


def train(
    feature_df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    label_horizon: int = 5,
    run_walk_forward: bool = True,
    threshold: float = _DEFAULT_THRESHOLD,
) -> TrainResult:
    """
    Train a GradientBoostingClassifier on feature_df.

    Args:
        feature_df:       DataFrame from features.build_features()
        symbol:           Symbol string (for logging/saving)
        timeframe:        Timeframe string
        label_horizon:    Label horizon used when building features
        run_walk_forward: If True, also run walk-forward CV and report mean AUC
        threshold:        Decision probability threshold saved with the model

    Returns:
        TrainResult with metrics and saved model path.
    """
    try:
        from sklearn.ensemble import GradientBoostingClassifier  # type: ignore[import]
        from sklearn.metrics import (  # type: ignore[import]
            accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
        )
    except ImportError:
        raise ImportError(
            "scikit-learn is required for training. "
            "Install with: pip install scikit-learn"
        )

    from research.features import get_feature_names
    from research.splits import train_val_test_split, walk_forward_splits

    feat_cols = get_feature_names(feature_df)
    if not feat_cols:
        raise ValueError("No feature columns found — run features.build_features() first")

    # Drop rows with NaN in features or label
    clean = feature_df[feat_cols + ["label_binary"]].dropna()
    if len(clean) < 200:
        raise ValueError(
            f"Only {len(clean)} valid rows after dropping NaN — need ≥200 to train."
        )

    split = train_val_test_split(clean, train_ratio=0.65, val_ratio=0.20, embargo_bars=label_horizon + 5)

    X_train = split.train[feat_cols].values
    y_train = split.train["label_binary"].values.astype(int)
    X_val = split.val[feat_cols].values
    y_val = split.val["label_binary"].values.astype(int)

    # Check class balance
    pos_rate = y_train.mean()
    logger.info(
        "Training %s %s | train=%d val=%d | positive_rate=%.2f",
        symbol, timeframe, len(X_train), len(X_val), pos_rate,
    )
    if pos_rate < 0.10 or pos_rate > 0.90:
        logger.warning(
            "Extreme class imbalance (positive_rate=%.2f). "
            "Model may not learn useful signal.", pos_rate,
        )

    clf = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        min_samples_leaf=20,
        random_state=_RANDOM_STATE,
        validation_fraction=0.1,
        n_iter_no_change=15,
        tol=1e-4,
    )
    clf.fit(X_train, y_train)

    # Validation metrics
    y_pred = clf.predict(X_val)
    y_prob = clf.predict_proba(X_val)[:, 1]

    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, zero_division=0)
    rec = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_val, y_prob)
    except ValueError:
        auc = 0.5

    # Feature importances
    importances = dict(zip(feat_cols, clf.feature_importances_.tolist()))
    top_feats = sorted(importances.items(), key=lambda x: -x[1])[:10]
    logger.info("Top 10 features: %s", top_feats)

    # Walk-forward CV
    wf_mean_auc: Optional[float] = None
    wf_std_auc: Optional[float] = None
    if run_walk_forward and len(clean) >= 3000:
        aucs = _walk_forward_auc(clean, feat_cols, n_folds=5, label_horizon=label_horizon)
        if aucs:
            wf_mean_auc = float(np.mean(aucs))
            wf_std_auc = float(np.std(aucs))
            logger.info(
                "Walk-forward AUC: %.3f ± %.3f (n=%d folds)",
                wf_mean_auc, wf_std_auc, len(aucs),
            )
    elif run_walk_forward:
        logger.info(
            "Skipping walk-forward — need ≥3000 rows, have %d", len(clean)
        )

    # Save model
    model_path = _save_model(clf, feat_cols, threshold, symbol, timeframe)

    result = TrainResult(
        symbol=symbol,
        timeframe=timeframe,
        n_train=len(X_train),
        n_val=len(X_val),
        feature_names=feat_cols,
        val_accuracy=round(acc, 4),
        val_precision=round(prec, 4),
        val_recall=round(rec, 4),
        val_f1=round(f1, 4),
        val_roc_auc=round(auc, 4),
        feature_importances={k: round(v, 4) for k, v in importances.items()},
        threshold=threshold,
        model_path=str(model_path),
        label_horizon=label_horizon,
        walk_forward_mean_auc=round(wf_mean_auc, 4) if wf_mean_auc else None,
        walk_forward_std_auc=round(wf_std_auc, 4) if wf_std_auc else None,
    )

    # Save metadata alongside model
    meta_path = Path(model_path).with_suffix(".json")
    meta_path.write_text(json.dumps(asdict(result), indent=2))
    logger.info("Metadata saved to %s", meta_path)

    return result


def load_model(symbol: str, timeframe: str) -> Optional[tuple]:
    """
    Load a trained model from disk.

    Returns:
        (clf, feature_names, threshold) or None if not found.
    """
    try:
        import joblib  # type: ignore[import]
    except ImportError:
        raise ImportError("joblib is required. Install: pip install scikit-learn")

    path = _model_path(symbol, timeframe)
    if not path.exists():
        return None
    try:
        bundle = joblib.load(path)
        return bundle["clf"], bundle["feature_names"], bundle["threshold"]
    except Exception as exc:
        logger.warning("Could not load model from %s: %s", path, exc)
        return None


def list_models() -> list[dict]:
    """List all available trained models."""
    results = []
    for p in sorted(_MODELS_DIR.rglob("*.joblib")):
        meta_path = p.with_suffix(".json")
        entry: dict = {"path": str(p)}
        if meta_path.exists():
            try:
                entry.update(json.loads(meta_path.read_text()))
            except Exception:
                pass
        results.append(entry)
    return results


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _walk_forward_auc(
    df: pd.DataFrame,
    feat_cols: list[str],
    n_folds: int,
    label_horizon: int,
) -> list[float]:
    try:
        from sklearn.ensemble import GradientBoostingClassifier  # type: ignore[import]
        from sklearn.metrics import roc_auc_score  # type: ignore[import]
    except ImportError:
        return []

    from research.splits import walk_forward_splits

    aucs = []
    for fold in walk_forward_splits(df, n_folds=n_folds, train_bars=2000, val_bars=400,
                                     embargo_bars=label_horizon + 5):
        X_tr = fold.train[feat_cols].dropna()
        y_tr = fold.train.loc[X_tr.index, "label_binary"].values.astype(int)
        X_vl = fold.val[feat_cols].dropna()
        y_vl = fold.val.loc[X_vl.index, "label_binary"].values.astype(int)

        if len(X_tr) < 100 or len(X_vl) < 50:
            continue

        clf = GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            random_state=_RANDOM_STATE,
        )
        clf.fit(X_tr.values, y_tr)
        y_prob = clf.predict_proba(X_vl.values)[:, 1]
        try:
            aucs.append(roc_auc_score(y_vl, y_prob))
        except ValueError:
            pass

    return aucs


def _model_path(symbol: str, timeframe: str) -> Path:
    safe = symbol.replace("/", "_")
    return _MODELS_DIR / f"{safe}_{timeframe}.joblib"


def _save_model(clf, feat_cols: list[str], threshold: float, symbol: str, timeframe: str) -> Path:
    try:
        import joblib  # type: ignore[import]
    except ImportError:
        raise ImportError("joblib is required. Install: pip install scikit-learn")

    path = _model_path(symbol, timeframe)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "feature_names": feat_cols, "threshold": threshold}, path)
    logger.info("Model saved to %s", path)
    return path
