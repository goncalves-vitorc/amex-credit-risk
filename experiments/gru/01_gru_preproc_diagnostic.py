"""GRU Step 1 diagnostic: raw sequence skewness, memory footprint, and scaler timing on 50k."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR
from src.data import load_sample_data
from src.gru_data import build_sequence_dataframe, pack_left_padded_sequences
from src.gru_preproc import SequencePreprocessor


def main() -> None:
    fe_cfg = json.loads((OUTPUT_DIR / "fe" / "fe_config.json").read_text())
    top_delta_cols = fe_cfg["top_base_cols"]

    df_raw, labels = load_sample_data()
    t0 = time.perf_counter()
    sorted_df, num_cols, cat_cols = build_sequence_dataframe(df_raw, top_delta_cols=top_delta_cols)
    cust_order = labels["customer_ID"].to_numpy()
    x_num, x_cat, mask = pack_left_padded_sequences(sorted_df, cust_order, num_cols, cat_cols, max_len=13)
    del df_raw, sorted_df
    dt_pack = time.perf_counter() - t0

    mem_mb = (x_num.nbytes + x_cat.nbytes + mask.nbytes) / (1024 * 1024)
    print(f"Sequence tensors built in {dt_pack:.2f}s | x_num={x_num.shape}, x_cat={x_cat.shape} | RAM={mem_mb:.1f} MB")

    valid_vals = x_num[mask]
    valid_vals[~np.isfinite(valid_vals)] = np.nan
    skews = pd.DataFrame(valid_vals).skew(skipna=True).abs()
    nan_cols = int(np.isnan(valid_vals).any(axis=0).sum())
    print(f"Channels with NaN/Inf: {nan_cols} / {len(num_cols)}")
    print(f"Absolute skewness -> median: {skews.median():.2f} | p90: {skews.quantile(0.90):.2f} | max: {skews.max():.2f}")

    for method in ("zscore", "quantile"):
        t1 = time.perf_counter()
        prep = SequencePreprocessor(scale_method=method, add_missing_flags=False)
        xn, xc = prep.fit_transform(x_num[:40000], x_cat[:40000], mask[:40000])
        dt = time.perf_counter() - t1
        print(f"Scaler={method:8s} | fit_transform(40k)={dt:.2f}s | out_shape={xn.shape}, cat_cards={prep.cat_cardinalities}")


if __name__ == "__main__":
    main()
