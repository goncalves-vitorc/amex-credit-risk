"""Feature selection (OOF bootstrap + binary search) and anti-overfitting Optuna tuning."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import pandas as pd

from src.config import RANDOM_SEED
from src.metrics import compute_amex_components
from src.train import DEFAULT_LGB_PARAMS, train_lgbm_cv

optuna.logging.set_verbosity(optuna.logging.WARNING)

REGULARIZED_SEARCH_PARAMS: dict[str, Any] = {
    **DEFAULT_LGB_PARAMS,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 100,
    "lambda_l2": 10.0,
    "feature_fraction": 0.6,
}


def bootstrap_oof_metric(
    y_true: np.ndarray,
    oof_preds: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Bootstrap customer-level OOF predictions to estimate metric confidence intervals."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    amex_samples = np.empty(n_bootstrap, dtype=np.float64)
    auc_samples = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        comp = compute_amex_components(y_true[idx], oof_preds[idx])
        amex_samples[i] = comp["amex_metric"]
        auc_samples[i] = comp["roc_auc"]

    return {
        "amex_mean": float(amex_samples.mean()),
        "amex_std": float(amex_samples.std()),
        "amex_p2_5": float(np.percentile(amex_samples, 2.5)),
        "amex_p5": float(np.percentile(amex_samples, 5.0)),
        "amex_p50": float(np.percentile(amex_samples, 50.0)),
        "amex_p95": float(np.percentile(amex_samples, 95.0)),
        "auc_mean": float(auc_samples.mean()),
        "auc_p5": float(np.percentile(auc_samples, 5.0)),
    }


def binary_search_features(
    X_df: pd.DataFrame,
    y: np.ndarray,
    customer_ids: np.ndarray,
    ranked_features: list[str],
    min_amex_threshold: float,
    min_k: int = 20,
    params: dict[str, Any] | None = None,
) -> tuple[int, list[str], pd.DataFrame]:
    """Find the smallest top-k SHAP subset meeting min_amex_threshold via binary search."""
    eval_params = params or REGULARIZED_SEARCH_PARAMS
    cache: dict[int, dict[str, float]] = {}

    def _eval_k(k: int) -> dict[str, float]:
        if k in cache:
            return cache[k]
        cols = ranked_features[:k]
        X_sub = X_df[cols].to_numpy(dtype=np.float32)
        res = train_lgbm_cv(X_sub, y, customer_ids, feature_names=cols, params=eval_params)
        oof = res["oof_metrics"]
        train_amex = float(res["fold_metrics"]["train_amex"].mean())
        entry = {
            "k": k,
            "oof_amex": oof["amex_metric"],
            "oof_auc": oof["roc_auc"],
            "train_amex": train_amex,
            "gap": train_amex - oof["amex_metric"],
            "meets_threshold": float(oof["amex_metric"] >= min_amex_threshold),
        }
        cache[k] = entry
        return entry

    low = min_k
    high = len(ranked_features)
    best_k = high

    while low <= high:
        mid = (low + high) // 2
        res_mid = _eval_k(mid)
        if res_mid["oof_amex"] >= min_amex_threshold:
            best_k = mid
            high = mid - 1
        else:
            low = mid + 1

    # Local neighborhood check to guard against non-monotonicity
    for offset in (-20, -10, 10, 20):
        cand = best_k + offset
        if min_k <= cand <= len(ranked_features):
            res_cand = _eval_k(cand)
            if res_cand["oof_amex"] >= min_amex_threshold and cand < best_k:
                best_k = cand

    history_df = pd.DataFrame(cache.values()).sort_values("k").reset_index(drop=True)
    return best_k, ranked_features[:best_k], history_df


def optimize_lgbm_optuna(
    X: np.ndarray,
    y: np.ndarray,
    customer_ids: np.ndarray,
    feature_names: list[str],
    n_trials: int = 25,
    gap_penalty: float = 0.20,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Tune LightGBM hyperparameters with Optuna, explicitly penalizing train-val gap."""

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            **DEFAULT_LGB_PARAMS,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.05, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 45),
            "max_depth": trial.suggest_int("max_depth", 4, 7),
            "min_child_samples": trial.suggest_int("min_child_samples", 80, 300),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.01, 1.0, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.35, 0.75),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.60, 0.90),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 5),
            "lambda_l1": trial.suggest_float("lambda_l1", 0.5, 20.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1.0, 50.0, log=True),
            "extra_trees": trial.suggest_categorical("extra_trees", [False, True]),
        }
        res = train_lgbm_cv(X, y, customer_ids, feature_names=feature_names, params=params)
        oof_amex = float(res["oof_metrics"]["amex_metric"])
        oof_auc = float(res["oof_metrics"]["roc_auc"])
        mean_train = float(res["fold_metrics"]["train_amex"].mean())
        gap = max(0.0, mean_train - oof_amex)
        penalized_score = oof_amex - gap_penalty * gap

        trial.set_user_attr("oof_amex", oof_amex)
        trial.set_user_attr("oof_auc", oof_auc)
        trial.set_user_attr("mean_train_amex", mean_train)
        trial.set_user_attr("gap", gap)
        return penalized_score

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    trials_df = pd.DataFrame(
        [
            {
                "trial": t.number,
                "penalized_score": t.value,
                **t.user_attrs,
                **t.params,
            }
            for t in study.trials
        ]
    ).sort_values("penalized_score", ascending=False).reset_index(drop=True)

    best_params = {**DEFAULT_LGB_PARAMS, **study.best_params}
    return best_params, trials_df
