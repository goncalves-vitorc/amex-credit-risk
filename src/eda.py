"""Exploratory data analysis helpers for temporal trends and bivariate target analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import ks_2samp

from src.config import CATEGORICAL_FEATURES


def get_feature_family(col_name: str) -> str:
    """Return the Amex domain prefix (D, S, P, B, R) or OTHER."""
    prefix = col_name.split("_", 1)[0]
    return prefix if prefix in {"D", "S", "P", "B", "R"} else "OTHER"


def compute_missing_profile(df: pl.DataFrame) -> pd.DataFrame:
    """Compute missing rate and feature family for every feature column."""
    feature_cols = [c for c in df.columns if c not in {"customer_ID", "S_2"}]
    null_counts = df.select([pl.col(c).null_count().alias(c) for c in feature_cols]).to_dicts()[0]
    n_rows = df.height

    rows = [
        {
            "feature": col,
            "family": get_feature_family(col),
            "is_categorical": col in CATEGORICAL_FEATURES,
            "missing_rate": null_counts[col] / n_rows,
        }
        for col in feature_cols
    ]
    return pd.DataFrame(rows).sort_values("missing_rate", ascending=False).reset_index(drop=True)


def compute_bivariate_ranking(
    df: pl.DataFrame,
    labels: pl.DataFrame,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Rank numerical features on the latest statement by KS statistic and Information Value (IV)."""
    last_df = (
        df.sort(["customer_ID", "S_2"])
        .group_by("customer_ID")
        .last()
        .join(labels, on="customer_ID", how="inner")
    )

    excluded = {"customer_ID", "S_2", "target", *CATEGORICAL_FEATURES}
    num_cols = [c for c in last_df.columns if c not in excluded]

    pdf = last_df.select(["target", *num_cols]).to_pandas()
    y = pdf["target"].to_numpy()
    pos_mask = y == 1
    neg_mask = y == 0
    total_pos = max(int(pos_mask.sum()), 1)
    total_neg = max(int(neg_mask.sum()), 1)

    results: list[dict[str, float | str]] = []
    for col in num_cols:
        vals = pdf[col].to_numpy(dtype=np.float64)
        valid = ~np.isnan(vals)
        if valid.sum() < 100:
            continue

        v_pos = vals[valid & pos_mask]
        v_neg = vals[valid & neg_mask]
        if len(v_pos) < 10 or len(v_neg) < 10:
            continue

        ks_stat = float(ks_2samp(v_pos, v_neg).statistic)

        # Quantile-binned Information Value (treating missing as its own bin)
        try:
            bins = pd.qcut(vals[valid], q=n_bins, duplicates="drop")
            bin_series = pd.Series(bins, index=np.where(valid)[0], dtype="object")
            full_bins = pd.Series("MISSING", index=np.arange(len(vals)), dtype="object")
            full_bins.iloc[bin_series.index] = bin_series.astype(str)
        except ValueError:
            full_bins = pd.Series(np.where(valid, "VALID", "MISSING"))

        ct = pd.crosstab(full_bins, y)
        pos_dist = (ct.get(1, pd.Series(0, index=ct.index)) + 0.5) / (total_pos + 0.5 * len(ct))
        neg_dist = (ct.get(0, pd.Series(0, index=ct.index)) + 0.5) / (total_neg + 0.5 * len(ct))
        iv = float(np.sum((pos_dist - neg_dist) * np.log(pos_dist / neg_dist)))

        results.append(
            {
                "feature": col,
                "family": get_feature_family(col),
                "missing_rate_last": float(1.0 - valid.mean()),
                "ks": ks_stat,
                "iv": iv,
            }
        )

    return pd.DataFrame(results).sort_values("iv", ascending=False).reset_index(drop=True)


def compute_temporal_stats(
    df: pl.DataFrame,
    labels: pl.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Compute monthly (S_2) mean, median, and missing rate overall and by target."""
    joined = df.select(["customer_ID", "S_2", *features]).join(
        labels, on="customer_ID", how="inner"
    )
    joined = joined.with_columns(pl.col("S_2").cast(pl.String).str.slice(0, 7).alias("ym"))

    agg_exprs: list[pl.Expr] = []
    for col in features:
        agg_exprs.extend(
            [
                pl.col(col).mean().alias(f"{col}__mean"),
                pl.col(col).median().alias(f"{col}__median"),
                pl.col(col).null_count().truediv(pl.len()).alias(f"{col}__missing"),
            ]
        )

    overall = joined.group_by("ym").agg(agg_exprs).sort("ym").to_pandas()
    overall["segment"] = "All"

    by_target = (
        joined.group_by(["ym", "target"])
        .agg(agg_exprs)
        .sort(["ym", "target"])
        .to_pandas()
    )
    by_target["segment"] = by_target["target"].map({0: "Target=0", 1: "Target=1"})
    by_target = by_target.drop(columns=["target"])

    return pd.concat([overall, by_target], ignore_index=True)
