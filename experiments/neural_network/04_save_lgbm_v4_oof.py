"""NN Step 4: generate and save aligned LightGBM v4 5-fold OOF predictions."""

from __future__ import annotations

import json

import numpy as np

from src.config import OUTPUT_DIR, RANDOM_SEED
from src.data import load_sample_data
from src.features import (
    add_v3_domain_features,
    build_baseline_features,
    build_interaction_features,
    build_temporal_trend_features,
)
from src.train import train_lgbm_cv
from src.validation import make_group_folds

LGBM_V4_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "max_depth": 7,
    "min_child_samples": 150,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 2.0,
    "lambda_l2": 10.0,
    "extra_trees": False,
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
    "verbose": -1,
}


def main() -> None:
    nn_dir = OUTPUT_DIR / "nn"
    v4_features = json.loads((OUTPUT_DIR / "v3" / "v3_final_features.json").read_text())
    v4_features = [f for f in v4_features if f != "D_44__last_minus_prev"]
    fe_cfg = json.loads((OUTPUT_DIR / "fe" / "fe_config.json").read_text())

    df_raw, labels = load_sample_data()
    base_df = build_baseline_features(df_raw)
    trend_df = build_temporal_trend_features(df_raw, fe_cfg["top_base_cols"])
    full_df = (
        base_df.join(trend_df, on="customer_ID", how="inner")
        .pipe(build_interaction_features, fe_cfg["top_last_cols"])
    )
    full_df = add_v3_domain_features(df_raw, full_df).join(labels, on="customer_ID", how="inner")
    del df_raw

    X = full_df.select(v4_features).to_numpy().astype(np.float32)
    y = full_df["target"].to_numpy()
    customer_ids = full_df["customer_ID"].to_numpy()

    mlp_b = np.load(nn_dir / "mlp_b_oof.npz", allow_pickle=True)
    assert np.array_equal(customer_ids, mlp_b["customer_ID"]), "customer_ID order mismatch!"
    assert np.array_equal(y, mlp_b["target"]), "target mismatch!"
    folds = mlp_b["folds"]

    res = train_lgbm_cv(
        X,
        y,
        customer_ids,
        feature_names=v4_features,
        params=LGBM_V4_PARAMS,
        num_boost_round=3500,
        early_stopping_rounds=120,
        folds=folds,
    )
    print("LightGBM v4 OOF Metrics:", {k: round(v, 5) for k, v in res["oof_metrics"].items()})

    np.savez(
        nn_dir / "lgbm_v4_oof.npz",
        customer_ID=customer_ids,
        folds=folds,
        target=y,
        oof_preds=res["oof_preds"],
    )
    print("Verified exact customer_ID, fold, and target alignment with mlp_b_oof.npz!")


if __name__ == "__main__":
    main()
