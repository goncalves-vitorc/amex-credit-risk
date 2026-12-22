"""LightGBM cross-validation training and OOF SHAP importance utilities."""

from __future__ import annotations

import gc
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import N_FOLDS, RANDOM_SEED
from src.metrics import compute_amex_components, lgb_amex_eval
from src.validation import make_group_folds

DEFAULT_LGB_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 2.0,
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
    "verbose": -1,
}


def train_lgbm_cv(
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray,
    customer_ids: np.ndarray,
    feature_names: list[str],
    params: dict[str, Any] | None = None,
    n_splits: int = N_FOLDS,
    num_boost_round: int = 1500,
    early_stopping_rounds: int = 75,
    compute_shap: bool = False,
    folds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train LightGBM with StratifiedGroupKFold and optionally compute OOF TreeSHAP."""
    lgb_params = {**DEFAULT_LGB_PARAMS, **(params or {})}
    if folds is None:
        folds = make_group_folds(customer_ids, y, n_splits=n_splits, seed=RANDOM_SEED)

    X_arr = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
    oof_preds = np.zeros(len(y), dtype=np.float64)
    shap_abs_sum = np.zeros(len(feature_names), dtype=np.float64) if compute_shap else None
    shap_oof_chunks: list[np.ndarray] = [] if compute_shap else []
    fold_metrics: list[dict[str, float]] = []

    for fold in range(n_splits):
        val_mask = folds == fold
        trn_mask = ~val_mask

        dtrain = lgb.Dataset(X_arr[trn_mask], label=y[trn_mask], feature_name=feature_names)
        dval = lgb.Dataset(X_arr[val_mask], label=y[val_mask], feature_name=feature_names, reference=dtrain)

        model = lgb.train(
            lgb_params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            feval=lgb_amex_eval,
            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
        )

        val_preds = model.predict(X_arr[val_mask], num_iteration=model.best_iteration)
        oof_preds[val_mask] = val_preds

        trn_preds = model.predict(X_arr[trn_mask], num_iteration=model.best_iteration)
        val_comp = compute_amex_components(y[val_mask], val_preds)
        trn_comp = compute_amex_components(y[trn_mask], trn_preds)
        fold_metrics.append(
            {
                "fold": fold,
                "best_iteration": int(model.best_iteration),
                "train_amex": trn_comp["amex_metric"],
                "train_auc": trn_comp["roc_auc"],
                "val_amex": val_comp["amex_metric"],
                "val_gini": val_comp["normalized_gini"],
                "val_d4": val_comp["default_rate_4pct"],
                "val_auc": val_comp["roc_auc"],
            }
        )

        if compute_shap and shap_abs_sum is not None:
            contrib = model.predict(X_arr[val_mask], num_iteration=model.best_iteration, pred_contrib=True)
            abs_shap = np.abs(contrib[:, :-1]).astype(np.float32)
            shap_abs_sum += abs_shap.sum(axis=0)
            shap_oof_chunks.append(abs_shap)

        del dtrain, dval, model
        gc.collect()

    oof_comp = compute_amex_components(y, oof_preds)
    result: dict[str, Any] = {
        "oof_preds": oof_preds,
        "oof_metrics": oof_comp,
        "fold_metrics": pd.DataFrame(fold_metrics),
    }

    if compute_shap and shap_oof_chunks:
        all_abs_shap = np.vstack(shap_oof_chunks)
        shap_df = pd.DataFrame(
            {
                "feature": feature_names,
                "shap_mean": all_abs_shap.mean(axis=0),
                "shap_p25": np.percentile(all_abs_shap, 25, axis=0),
                "shap_p75": np.percentile(all_abs_shap, 75, axis=0),
                "shap_p90": np.percentile(all_abs_shap, 90, axis=0),
            }
        ).sort_values("shap_mean", ascending=False).reset_index(drop=True)
        result["shap_df"] = shap_df

    return result
