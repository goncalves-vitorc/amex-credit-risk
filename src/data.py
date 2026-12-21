"""Data loading, type optimization, and customer-stratified sampling utilities."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from sklearn.model_selection import train_test_split

from src.config import (
    RANDOM_SEED,
    SAMPLE_LABELS_CSV,
    SAMPLE_N_CUSTOMERS,
    SAMPLE_PARQUET,
    TRAIN_LABELS_CSV,
    TRAIN_PARQUET,
)


def sample_customer_labels(
    labels_path: Path = TRAIN_LABELS_CSV,
    n_customers: int = SAMPLE_N_CUSTOMERS,
    seed: int = RANDOM_SEED,
) -> pl.DataFrame:
    """Select a stratified sample of unique customer_IDs by target."""
    labels_df = pl.read_csv(labels_path)
    if n_customers >= labels_df.height:
        return labels_df

    ids = labels_df["customer_ID"].to_numpy()
    targets = labels_df["target"].to_numpy()

    sampled_ids, _, sampled_targets, _ = train_test_split(
        ids,
        targets,
        train_size=n_customers,
        stratify=targets,
        random_state=seed,
    )
    return pl.DataFrame({"customer_ID": sampled_ids, "target": sampled_targets})


def _cast_float64_to_float32(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Downcast Float64 columns to Float32 to keep memory within 16 GB RAM."""
    schema = lf.collect_schema()
    float64_cols = [name for name, dtype in schema.items() if dtype == pl.Float64]
    if not float64_cols:
        return lf
    return lf.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols])


def build_local_sample(
    train_parquet: Path = TRAIN_PARQUET,
    labels_csv: Path = TRAIN_LABELS_CSV,
    out_parquet: Path = SAMPLE_PARQUET,
    out_labels_csv: Path = SAMPLE_LABELS_CSV,
    n_customers: int = SAMPLE_N_CUSTOMERS,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Create a customer-stratified Parquet sample and return temporal/size diagnostics."""
    sampled_labels = sample_customer_labels(
        labels_path=labels_csv,
        n_customers=n_customers,
        seed=seed,
    )
    sampled_labels.write_csv(out_labels_csv)

    customer_ids = sampled_labels["customer_ID"].implode()
    lf = pl.scan_parquet(train_parquet).filter(pl.col("customer_ID").is_in(customer_ids))
    lf = _cast_float64_to_float32(lf)

    df = lf.collect()
    df.write_parquet(out_parquet, compression="zstd")

    s2_ym = (
        df.select(pl.col("S_2").cast(pl.String).str.slice(0, 7).alias("ym"))
        .group_by("ym")
        .len()
        .sort("ym")
    )
    per_cust = (
        df.group_by("customer_ID")
        .agg(
            pl.len().alias("n_statements"),
            pl.col("S_2").max().cast(pl.String).str.slice(0, 7).alias("last_ym"),
        )
    )
    last_ym_dist = per_cust.group_by("last_ym").len().sort("last_ym")
    n_stmt_dist = per_cust.group_by("n_statements").len().sort("n_statements")

    return {
        "n_rows": df.height,
        "n_cols": df.width,
        "n_customers": sampled_labels.height,
        "target_rate": float(sampled_labels["target"].mean()),
        "parquet_mb": round(out_parquet.stat().st_size / (1024 * 1024), 2),
        "s2_min": str(df["S_2"].min()),
        "s2_max": str(df["S_2"].max()),
        "s2_ym": s2_ym.to_dicts(),
        "last_ym_dist": last_ym_dist.to_dicts(),
        "n_stmt_dist": n_stmt_dist.to_dicts(),
    }


def load_sample_data() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load the local 50k sample features and labels."""
    return pl.read_parquet(SAMPLE_PARQUET), pl.read_csv(SAMPLE_LABELS_CSV)


if __name__ == "__main__":
    summary = build_local_sample()
    for key, value in summary.items():
        print(f"{key}: {value}")
