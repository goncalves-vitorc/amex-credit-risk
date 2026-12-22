"""NN Step 1 diagnostic: skewness/missingness profile and Mutual Information ranking on v4 pool."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, OUTPUT_DIR
from src.data import load_sample_data
from src.features import (
    add_v3_domain_features,
    build_baseline_features,
    build_interaction_features,
    build_temporal_trend_features,
)
from src.nn_preproc import TabularPreprocessor, compute_mutual_information


def main() -> None:
    nn_dir = OUTPUT_DIR / "nn"
    nn_dir.mkdir(parents=True, exist_ok=True)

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

    pdf = full_df.select(["customer_ID", "target", *v4_features]).to_pandas()
    y = pdf["target"].to_numpy()

    cat_cols = [f for f in v4_features if f.endswith("__last") and f.split("__")[0] in CATEGORICAL_FEATURES]
    num_cols = [f for f in v4_features if f not in cat_cols]

    num_arr = pdf[num_cols].to_numpy(dtype=np.float64)
    num_arr[~np.isfinite(num_arr)] = np.nan
    n_with_nan = int(np.isnan(num_arr).any(axis=0).sum())
    skews = pd.DataFrame(num_arr, columns=num_cols).skew(skipna=True).abs()

    print(f"V4 pool: {len(v4_features)} features ({len(num_cols)} numeric, {len(cat_cols)} categorical)")
    print(f"Numeric features with NaN/Inf: {n_with_nan} / {len(num_cols)}")
    print(f"Absolute skewness -> median: {skews.median():.2f} | p90: {skews.quantile(0.90):.2f} | max: {skews.max():.2f}")

    # Verify TabularPreprocessor on 1 fold
    prep = TabularPreprocessor(num_cols=num_cols, cat_cols=cat_cols, scale_method="quantile", add_missing_flags=True)
    x_num, x_cat = prep.fit_transform(pdf.iloc[:40000])
    print(f"Preprocessed shapes (40k train fold): x_num={x_num.shape}, x_cat={x_cat.shape}, cat_cardinalities={prep.cat_cardinalities}")

    mi_df = compute_mutual_information(pdf, y, num_cols)
    mi_df.to_csv(nn_dir / "mi_ranking.csv", index=False)
    print("\nTop 20 Numeric Features by Mutual Information:")
    print(mi_df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
