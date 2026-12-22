"""Customer-level feature engineering and aggregations using Polars."""

from __future__ import annotations

import polars as pl

from src.config import CATEGORICAL_FEATURES


def build_baseline_features(df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate monthly statement rows into customer-level baseline features.

    For numerical columns: last, mean, std, min, max.
    For categorical columns: last, n_unique.
    Also includes n_statements (statement count per customer).
    """
    excluded = {"customer_ID", "S_2", *CATEGORICAL_FEATURES}
    num_cols = [c for c in df.columns if c not in excluded]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    agg_exprs: list[pl.Expr] = [pl.len().cast(pl.Float32).alias("n_statements")]

    for col in num_cols:
        agg_exprs.extend(
            [
                pl.col(col).last().cast(pl.Float32).alias(f"{col}__last"),
                pl.col(col).mean().cast(pl.Float32).alias(f"{col}__mean"),
                pl.col(col).std().cast(pl.Float32).alias(f"{col}__std"),
                pl.col(col).min().cast(pl.Float32).alias(f"{col}__min"),
                pl.col(col).max().cast(pl.Float32).alias(f"{col}__max"),
            ]
        )

    for col in cat_cols:
        agg_exprs.extend(
            [
                pl.col(col).last().cast(pl.Float32).alias(f"{col}__last"),
                pl.col(col).n_unique().cast(pl.Float32).alias(f"{col}__nunique"),
            ]
        )

    return df.sort(["customer_ID", "S_2"]).group_by("customer_ID", maintain_order=True).agg(agg_exprs)


def build_temporal_trend_features(
    df: pl.DataFrame,
    target_cols: list[str],
) -> pl.DataFrame:
    """Compute recency, trend, slope, and growth-rate features per customer_ID."""
    eps = 1e-4
    sorted_df = (
        df.select(["customer_ID", "S_2", *target_cols])
        .sort(["customer_ID", "S_2"])
        .with_columns(
            pl.int_range(0, pl.len()).cast(pl.Float32).over("customer_ID").alias("_t_idx")
        )
    )

    agg_exprs: list[pl.Expr] = []
    for col in target_cols:
        c = pl.col(col)
        last_v = c.last()
        first_v = c.first()
        mean_v = c.mean()
        prev_v = c.tail(2).first()
        last3_mean_v = c.tail(3).mean()
        slope_v = (
            pl.when(pl.len() >= 2)
            .then(pl.cov(pl.col("_t_idx"), c) / (pl.col("_t_idx").var() + 1e-6))
            .otherwise(None)
        )

        agg_exprs.extend(
            [
                (last_v - mean_v).cast(pl.Float32).alias(f"{col}__last_minus_mean"),
                (last_v - first_v).cast(pl.Float32).alias(f"{col}__last_minus_first"),
                last3_mean_v.cast(pl.Float32).alias(f"{col}__last3_mean"),
                (last_v - last3_mean_v).cast(pl.Float32).alias(f"{col}__last_minus_last3"),
                pl.when(pl.len() >= 2)
                .then((last_v - prev_v) / (prev_v.abs() + eps))
                .otherwise(None)
                .cast(pl.Float32)
                .alias(f"{col}__growth_last_prev"),
                ((last_v - mean_v) / (mean_v.abs() + eps))
                .cast(pl.Float32)
                .alias(f"{col}__growth_last_mean"),
                slope_v.cast(pl.Float32).alias(f"{col}__slope"),
            ]
        )

    return sorted_df.group_by("customer_ID", maintain_order=True).agg(agg_exprs)


def build_interaction_features(
    feat_df: pl.DataFrame,
    top_last_cols: list[str],
) -> pl.DataFrame:
    """Create pairwise difference, product, and safe-ratio interactions among top features."""
    eps = 1e-4
    cols = [c for c in top_last_cols if c in feat_df.columns]
    exprs: list[pl.Expr] = []

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            a_short = a.replace("__last", "")
            b_short = b.replace("__last", "")
            exprs.extend(
                [
                    (pl.col(a) - pl.col(b)).cast(pl.Float32).alias(f"ix__{a_short}_minus_{b_short}"),
                    (pl.col(a) * pl.col(b)).cast(pl.Float32).alias(f"ix__{a_short}_mul_{b_short}"),
                    (pl.col(a) / (pl.col(b).abs() + eps))
                    .cast(pl.Float32)
                    .alias(f"ix__{a_short}_div_{b_short}"),
                ]
            )

    return feat_df.with_columns(exprs)


V3_LAG1_COLS = ["P_2", "B_1", "B_3", "B_4", "B_7", "D_39", "D_44", "D_48", "R_1", "S_3"]


def add_v3_domain_features(df_raw: pl.DataFrame, feat_df: pl.DataFrame) -> pl.DataFrame:
    """Add lag-1 diffs (last - prev) and SHAP-guided cross-domain (S/B, P/S, P/D, R/D) features."""
    eps = 1e-4
    lag_exprs = [
        pl.when(pl.len() >= 2)
        .then(pl.col(c).last() - pl.col(c).tail(2).first())
        .otherwise(None)
        .cast(pl.Float32)
        .alias(f"{c}__last_minus_prev")
        for c in V3_LAG1_COLS
    ]
    lag_df = (
        df_raw.select(["customer_ID", "S_2", *V3_LAG1_COLS])
        .sort(["customer_ID", "S_2"])
        .group_by("customer_ID", maintain_order=True)
        .agg(lag_exprs)
    )
    out = feat_df.join(lag_df, on="customer_ID", how="inner")

    cross_exprs = [
        (pl.col("S_3__mean") / (pl.col("B_1__last").abs() + eps)).cast(pl.Float32).alias("cx__S3m_div_B1"),
        (pl.col("S_3__mean") / (pl.col("B_7__last").abs() + eps)).cast(pl.Float32).alias("cx__S3m_div_B7"),
        (pl.col("S_3__mean") - pl.col("B_4__std")).cast(pl.Float32).alias("cx__S3m_minus_B4std"),
        (pl.col("P_2__last") - pl.col("S_3__mean")).cast(pl.Float32).alias("cx__P2_minus_S3m"),
        (pl.col("P_2__mean") / (pl.col("S_3__mean").abs() + eps)).cast(pl.Float32).alias("cx__P2m_div_S3m"),
        (pl.col("P_2__last3_mean") - pl.col("S_3__last3_mean")).cast(pl.Float32).alias("cx__P2l3_minus_S3l3"),
        (pl.col("P_2__last") - pl.col("D_45__mean")).cast(pl.Float32).alias("cx__P2_minus_D45m"),
        (pl.col("P_2__mean") / (pl.col("D_45__mean").abs() + eps)).cast(pl.Float32).alias("cx__P2m_div_D45m"),
        (pl.col("P_2__last") - pl.col("D_51__mean")).cast(pl.Float32).alias("cx__P2_minus_D51m"),
        (pl.col("P_2__last") - pl.col("D_50__max")).cast(pl.Float32).alias("cx__P2_minus_D50max"),
        (pl.col("R_1__last") * pl.col("D_45__mean")).cast(pl.Float32).alias("cx__R1_mul_D45m"),
        (pl.col("R_1__last") * pl.col("D_39__last3_mean")).cast(pl.Float32).alias("cx__R1_mul_D39l3"),
    ]
    return out.with_columns(cross_exprs)
