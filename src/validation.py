"""Group-based cross-validation and temporal cutoff utilities by customer_ID."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.config import N_FOLDS, RANDOM_SEED


def make_group_folds(
    customer_ids: np.ndarray,
    targets: np.ndarray,
    n_splits: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Assign each row to a fold using StratifiedGroupKFold grouped by customer_ID."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.empty(len(targets), dtype=np.int8)
    dummy_x = np.zeros(len(targets), dtype=np.int8)

    for fold_idx, (_, val_idx) in enumerate(sgkf.split(dummy_x, targets, groups=customer_ids)):
        folds[val_idx] = fold_idx

    return folds


def make_customer_holdout_split(
    customer_ids: np.ndarray,
    targets: np.ndarray,
    val_size: float = 0.2,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Split unique customer_IDs into stratified disjoint train and validation sets."""
    train_ids, val_ids = train_test_split(
        customer_ids,
        test_size=val_size,
        stratify=targets,
        random_state=seed,
    )
    return train_ids, val_ids


def build_forward_cutoffs(months: list[str]) -> list[list[str]]:
    """Return expanding forward windows: [m1], [m1, m2], ..., [m1..mN]."""
    ordered = sorted(months)
    return [ordered[: i + 1] for i in range(len(ordered))]


def build_backward_cutoffs(months: list[str]) -> list[list[str]]:
    """Return expanding backward windows from latest month: [mN], [mN-1, mN], ..., [m1..mN]."""
    ordered = sorted(months)
    return [ordered[-(i + 1) :] for i in range(len(ordered))]


def build_rolling_windows(months: list[str], window_size: int = 2) -> list[list[str]]:
    """Return fixed-size rolling windows over sorted months."""
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    ordered = sorted(months)
    return [
        ordered[i : i + window_size]
        for i in range(len(ordered) - window_size + 1)
    ]
