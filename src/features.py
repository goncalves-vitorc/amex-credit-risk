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
