"""Step 2 of v3 improvements: test SHAP-guided cross-domain interactions & last-prev diffs."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from src.config import OUTPUT_DIR
from src.data import load_sample_data
from src.features import (
    build_baseline_features,
    build_interaction_features,
    build_temporal_trend_features,
)
from src.selection import REGULARIZED_SEARCH_PARAMS
from src.train import train_lgbm_cv

LAG1_COLS = ["P_2", "B_1", "B_3", "B_4", "B_7", "D_39", "D_44", "D_48", "R_1", "S_3"]


def add_v3_domain_features(df_raw: pl.DataFrame, feat_df: pl.DataFrame) -> pl.DataFrame:
    """Add lag-1 diffs (last - prev) and SHAP-guided cross-domain (S/B, P/S, P/D, R/D) features."""
    eps = 1e-4
    lag_exprs = [
        pl.when(pl.len() >= 2)
        .then(pl.col(c).last() - pl.col(c).tail(2).first())
        .otherwise(None)
        .cast(pl.Float32)
        .alias(f"{c}__last_minus_prev")
        for c in LAG1_COLS
    ]
    lag_df = (
        df_raw.select(["customer_ID", "S_2", *LAG1_COLS])
        .sort(["customer_ID", "S_2"])
        .group_by("customer_ID", maintain_order=True)
        .agg(lag_exprs)
    )
    out = feat_df.join(lag_df, on="customer_ID", how="inner")

    cross_exprs = [
        # Spend vs Balance (utilization / spend-to-balance)
        (pl.col("S_3__mean") / (pl.col("B_1__last").abs() + eps)).cast(pl.Float32).alias("cx__S3m_div_B1"),
        (pl.col("S_3__mean") / (pl.col("B_7__last").abs() + eps)).cast(pl.Float32).alias("cx__S3m_div_B7"),
        (pl.col("S_3__mean") - pl.col("B_4__std")).cast(pl.Float32).alias("cx__S3m_minus_B4std"),
        # Payment vs Spend (payment coverage)
        (pl.col("P_2__last") - pl.col("S_3__mean")).cast(pl.Float32).alias("cx__P2_minus_S3m"),
        (pl.col("P_2__mean") / (pl.col("S_3__mean").abs() + eps)).cast(pl.Float32).alias("cx__P2m_div_S3m"),
        (pl.col("P_2__last3_mean") - pl.col("S_3__last3_mean")).cast(pl.Float32).alias("cx__P2l3_minus_S3l3"),
        # Payment vs Delinquency
        (pl.col("P_2__last") - pl.col("D_45__mean")).cast(pl.Float32).alias("cx__P2_minus_D45m"),
        (pl.col("P_2__mean") / (pl.col("D_45__mean").abs() + eps)).cast(pl.Float32).alias("cx__P2m_div_D45m"),
        (pl.col("P_2__last") - pl.col("D_51__mean")).cast(pl.Float32).alias("cx__P2_minus_D51m"),
        (pl.col("P_2__last") - pl.col("D_50__max")).cast(pl.Float32).alias("cx__P2_minus_D50max"),
        # Risk vs Delinquency
        (pl.col("R_1__last") * pl.col("D_45__mean")).cast(pl.Float32).alias("cx__R1_mul_D45m"),
        (pl.col("R_1__last") * pl.col("D_39__last3_mean")).cast(pl.Float32).alias("cx__R1_mul_D39l3"),
    ]
    return out.with_columns(cross_exprs)


def main() -> None:
    v3_dir = OUTPUT_DIR / "v3"
    pool_v3 = json.loads((v3_dir / "v3_pool_p90.json").read_text())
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

    new_cols = [
        *[f"{c}__last_minus_prev" for c in LAG1_COLS],
        "cx__S3m_div_B1", "cx__S3m_div_B7", "cx__S3m_minus_B4std",
        "cx__P2_minus_S3m", "cx__P2m_div_S3m", "cx__P2l3_minus_S3l3",
        "cx__P2_minus_D45m", "cx__P2m_div_D45m", "cx__P2_minus_D51m", "cx__P2_minus_D50max",
        "cx__R1_mul_D45m", "cx__R1_mul_D39l3",
    ]
    all_v3_cols = list(dict.fromkeys([*pool_v3, *new_cols]))
    (v3_dir / "v3_final_features.json").write_text(json.dumps(all_v3_cols, indent=2))

    X = full_df.select(all_v3_cols).to_numpy().astype(np.float32)
    y = full_df["target"].to_numpy()
    customer_ids = full_df["customer_ID"].to_numpy()

    print(f"V3 + Cross-Domain matrix: {X.shape}")
    res = train_lgbm_cv(
        X, y, customer_ids, feature_names=all_v3_cols, params=REGULARIZED_SEARCH_PARAMS, compute_shap=True
    )
    print("V3 + Cross-Domain OOF Metrics:", {k: round(v, 5) for k, v in res["oof_metrics"].items()})
    print("V3 + Cross-Domain Mean Train Amex:", round(float(res["fold_metrics"]["train_amex"].mean()), 5))

    shap_df = res["shap_df"]
    shap_df.to_csv(v3_dir / "v3_fe_shap.csv", index=False)
    print("\nNew Cross-Domain / Lag-1 Features SHAP Ranking:")
    print(shap_df[shap_df["feature"].isin(new_cols)].to_string(index=False))


if __name__ == "__main__":
    main()
