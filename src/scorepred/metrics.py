"""Regression metrics (+ two essay-scoring-specific extras)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (cohen_kappa_score, make_scorer, mean_absolute_error,
                             mean_squared_error, r2_score)

from scorepred.config import load_config


def clip_scores(pred) -> np.ndarray:
    lo, hi = load_config()["score_range"]
    return np.clip(np.asarray(pred, dtype=float), lo, hi)


def regression_report(y_true, y_pred) -> dict[str, float]:
    """MAE, MSE, RMSE, R² on clipped predictions, plus QWK and ±1 accuracy.

    QWK (quadratic weighted kappa) is the standard agreement statistic for
    automated essay scoring; it is computed on predictions rounded to the
    nearest valid score. It is supplementary, not used for model selection.
    """
    y_true = np.asarray(y_true, dtype=float)
    p = clip_scores(y_pred)
    mse = mean_squared_error(y_true, p)
    r = np.rint(p).astype(int)
    return {
        "MAE": float(mean_absolute_error(y_true, p)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, p)),
        "QWK": float(cohen_kappa_score(y_true.astype(int), r, weights="quadratic")),
        "exact_acc": float(np.mean(r == y_true)),
        "within1_acc": float(np.mean(np.abs(r - y_true) <= 1)),
    }


def _clipped_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, clip_scores(y_pred))))


clipped_rmse_scorer = make_scorer(_clipped_rmse, greater_is_better=False)
