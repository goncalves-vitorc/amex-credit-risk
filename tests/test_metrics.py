"""Unit tests for official Amex metric and ROC-AUC evaluation."""

import numpy as np
import pytest

from src.metrics import amex_metric, compute_amex_components


def test_perfect_predictions() -> None:
    rng = np.random.default_rng(42)
    y_true = np.zeros(1000, dtype=np.int64)
    y_true[:20] = 1
    rng.shuffle(y_true)
    y_pred = y_true.astype(np.float64) + rng.uniform(0, 0.01, size=1000)

    res = compute_amex_components(y_true, y_pred)
    assert res["normalized_gini"] == pytest.approx(1.0, abs=1e-6)
    assert res["default_rate_4pct"] == pytest.approx(1.0, abs=1e-6)
    assert res["amex_metric"] == pytest.approx(1.0, abs=1e-6)
    assert res["roc_auc"] == pytest.approx(1.0, abs=1e-6)


def test_inverted_predictions_score_below_zero() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0] * 20)
    y_pred = 1.0 - y_true.astype(np.float64)

    res = compute_amex_components(y_true, y_pred)
    assert res["normalized_gini"] < 0.0
    assert res["default_rate_4pct"] == 0.0
    assert amex_metric(y_true, y_pred) < 0.0
