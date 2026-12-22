"""Step 1 of v3 improvements: rescue high-p90 SHAP features + categoricals and run baseline."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR
from src.data import load_sample_data
from src.features import (
    build_baseline_features,
    build_interaction_features,
    build_temporal_trend_features,
)
from src.selection import REGULARIZED_SEARCH_PARAMS
from src.train import train_lgbm_cv


def main() -> None:
    v3_dir = OUTPUT_DIR / "v3"
    v3_dir.mkdir(parents=True, exist_ok=True)

    selected_v2 = json.loads((OUTPUT_DIR / "final" / "selected_features.json").read_text())
    fe_cfg = json.loads((OUTPUT_DIR / "fe" / "fe_config.json").read_text())
    shap_fe = pd.read_csv(OUTPUT_DIR / "fe" / "shap_fe_importance.csv")

    # Rescue top 25 features by shap_p90 that were dropped from selected_v2
    p90_candidates = [
        f
        for f in shap_fe.sort_values("shap_p90", ascending=False)["feature"].tolist()
        if f not in selected_v2
    ][:25]

    # Ensure key banking categoricals and n_statements are included
    must_keep_cats = [
        "n_statements",
        "B_30__last",
        "B_38__last",
        "D_63__last",
        "D_64__last",
        "D_68__last",
        "D_114__last",
        "D_117__last",
        "D_120__last",
        "D_126__last",
    ]
    pool_v3 = list(dict.fromkeys([*selected_v2, *p90_candidates, *must_keep_cats]))

    df_raw, labels = load_sample_data()
    base_df = build_baseline_features(df_raw)
    trend_df = build_temporal_trend_features(df_raw, fe_cfg["top_base_cols"])
    del df_raw

    full_df = (
        base_df.join(trend_df, on="customer_ID", how="inner")
        .pipe(build_interaction_features, fe_cfg["top_last_cols"])
        .join(labels, on="customer_ID", how="inner")
    )

    pool_v3 = [c for c in pool_v3 if c in full_df.columns]
    (v3_dir / "v3_pool_p90.json").write_text(json.dumps(pool_v3, indent=2))

    X = full_df.select(pool_v3).to_numpy().astype(np.float32)
    y = full_df["target"].to_numpy()
    customer_ids = full_df["customer_ID"].to_numpy()

    print(f"V3 rescued pool: {X.shape} (v2={len(selected_v2)} + p90_rescued={len(p90_candidates)} + cats)")
    res = train_lgbm_cv(
        X,
        y,
        customer_ids,
        feature_names=pool_v3,
        params=REGULARIZED_SEARCH_PARAMS,
        compute_shap=True,
    )
    print("V3 Baseline OOF Metrics:", {k: round(v, 5) for k, v in res["oof_metrics"].items()})
    print("V3 Mean Train Amex:", round(float(res["fold_metrics"]["train_amex"].mean()), 5))

    shap_df = res["shap_df"]
    shap_df.to_csv(v3_dir / "v3_baseline_shap.csv", index=False)
    print("\nTop 30 Features (V3 Baseline with p90 rescue):")
    print(shap_df.head(30).to_string(index=False))

    print("\nRescued p90 / Categorical Features Ranking:")
    rescued_only = shap_df[shap_df["feature"].isin([*p90_candidates, *must_keep_cats])]
    print(rescued_only.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
