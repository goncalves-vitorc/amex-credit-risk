"""Official Amex competition metric and evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import DEFAULT_RATE_TOP_PCT, NEG_CLASS_WEIGHT


def _weighted_gini(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute unnormalized weighted Gini using 20x weight for negative class."""
    order = np.argsort(y_pred, kind="mergesort")[::-1]
    y_sorted = y_true[order]
    weights = np.where(y_sorted == 0, NEG_CLASS_WEIGHT, 1.0)

    total_weight = np.sum(weights)
    random_cum = np.cumsum(weights) / total_weight

    total_pos = np.sum(y_sorted * weights)
    if total_pos == 0:
        return 0.0

    lorentz = np.cumsum(y_sorted * weights) / total_pos
    return float(np.sum((lorentz - random_cum) * weights))


def compute_amex_components(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute Amex metric, its subcomponents (Normalized Gini, D@4%), and ROC-AUC."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)

    order = np.argsort(y_pred_arr, kind="mergesort")[::-1]
    y_sorted = y_true_arr[order]
    weights = np.where(y_sorted == 0, NEG_CLASS_WEIGHT, 1.0)

    cutoff = int(DEFAULT_RATE_TOP_PCT * np.sum(weights))
    top_mask = np.cumsum(weights) <= cutoff
    total_pos = np.sum(y_sorted)
    default_rate_4pct = (
        float(np.sum(y_sorted[top_mask]) / total_pos) if total_pos > 0 else 0.0
    )

    gini_max = _weighted_gini(y_true_arr, y_true_arr)
    gini_pred = _weighted_gini(y_true_arr, y_pred_arr)
    normalized_gini = float(gini_pred / gini_max) if gini_max != 0 else 0.0

    amex_score = 0.5 * (normalized_gini + default_rate_4pct)
    auc = float(roc_auc_score(y_true_arr, y_pred_arr))

    return {
        "amex_metric": amex_score,
        "normalized_gini": normalized_gini,
        "default_rate_4pct": default_rate_4pct,
        "roc_auc": auc,
    }


def amex_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the official Amex competition score."""
    return compute_amex_components(y_true, y_pred)["amex_metric"]


def lgb_amex_eval(
    y_pred: np.ndarray,
    dataset,
) -> tuple[str, float, bool]:
    """LightGBM custom evaluation callback for the official Amex metric."""
    y_true = dataset.get_label()
    score = amex_metric(y_true, y_pred)
    return "amex_metric", score, True
