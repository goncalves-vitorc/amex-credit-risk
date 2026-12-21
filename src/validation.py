"""Group-based cross-validation and split utilities by customer_ID."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.config import N_FOLDS, RANDOM_SEED


def make_group_folds(
    customer_ids: np.ndarray,
    targets: np.ndarray,
    n_splits: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Assign each row to a fold using StratifiedGroupKFold grouped by customer_ID.

    Returns an integer array of fold indices in [0, n_splits - 1].
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.empty(len(targets), dtype=np.int8)
    dummy_x = np.zeros(len(targets), dtype=np.int8)

    for fold_idx, (_, val_idx) in enumerate(sgkf.split(dummy_x, targets, groups=customer_ids)):
        folds[val_idx] = fold_idx

    return folds
