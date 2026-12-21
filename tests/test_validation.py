"""Unit tests for customer-grouped and temporal cutoff validation utilities."""

import numpy as np

from src.validation import (
    build_backward_cutoffs,
    build_forward_cutoffs,
    build_rolling_windows,
    make_customer_holdout_split,
    make_group_folds,
)


def test_group_folds_disjoint_customers() -> None:
    ids = np.array([f"c_{i}" for i in range(100)])
    targets = np.array([0] * 75 + [1] * 25)
    folds = make_group_folds(ids, targets, n_splits=5, seed=42)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}


def test_customer_holdout_split_disjoint() -> None:
    ids = np.array([f"c_{i}" for i in range(100)])
    targets = np.array([0] * 75 + [1] * 25)
    train_ids, val_ids = make_customer_holdout_split(ids, targets, val_size=0.2, seed=42)
    assert len(train_ids) == 80
    assert len(val_ids) == 20
    assert set(train_ids).isdisjoint(set(val_ids))


def test_temporal_window_builders() -> None:
    months = ["2017-03", "2017-04", "2017-05", "2017-06"]
    assert build_forward_cutoffs(months) == [
        ["2017-03"],
        ["2017-03", "2017-04"],
        ["2017-03", "2017-04", "2017-05"],
        ["2017-03", "2017-04", "2017-05", "2017-06"],
    ]
    assert build_backward_cutoffs(months) == [
        ["2017-06"],
        ["2017-05", "2017-06"],
        ["2017-04", "2017-05", "2017-06"],
        ["2017-03", "2017-04", "2017-05", "2017-06"],
    ]
    assert build_rolling_windows(months, window_size=2) == [
        ["2017-03", "2017-04"],
        ["2017-04", "2017-05"],
        ["2017-05", "2017-06"],
    ]
