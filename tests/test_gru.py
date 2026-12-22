"""Unit tests for left-padded sequence packing and BiGRUClassifier forward pass."""

import numpy as np
import polars as pl
import torch

from src.gru_data import (
    SequenceDataset,
    build_sequence_dataframe,
    pack_left_padded_sequences,
)
from src.gru_model import BiGRUClassifier


def test_left_padding_and_bigru_forward() -> None:
    df = pl.DataFrame(
        {
            "customer_ID": ["c1", "c1", "c2", "c2", "c2"],
            "S_2": ["2018-02-01", "2018-03-01", "2018-01-01", "2018-02-01", "2018-03-01"],
            "P_2": [0.5, 0.4, 0.9, 0.85, 0.8],
            "B_30": [1.0, 2.0, 0.0, 0.0, 1.0],
        }
    )
    sorted_df, num_cols, cat_cols = build_sequence_dataframe(df, top_delta_cols=["P_2"])
    cust_order = np.array(["c1", "c2"])
    x_num, x_cat, mask = pack_left_padded_sequences(sorted_df, cust_order, num_cols, cat_cols, max_len=4)

    assert x_num.shape == (2, 4, 2)  # P_2 + P_2__delta1
    assert x_cat.shape == (2, 4, 1)
    assert mask.shape == (2, 4)
    # c1 has 2 statements -> slots [2, 3] valid, latest P_2=0.4 at slot 3
    assert mask[0].tolist() == [False, False, True, True]
    assert np.isclose(x_num[0, 3, 0], 0.4)
    assert np.isclose(x_num[0, 3, 1], -0.1)  # 0.4 - 0.5

    x_num_clean = np.nan_to_num(x_num, nan=0.0)
    x_cat_codes = np.where(np.isnan(x_cat), 0, x_cat + 1).astype(np.int64)
    ds = SequenceDataset(x_num_clean, x_cat_codes, mask, y=np.array([1.0, 0.0], dtype=np.float32))
    assert len(ds) == 2

    model = BiGRUClassifier(num_continuous=2, cat_cardinalities=[4], proj_dim=16, hidden_size=16, dropout=0.1)
    logits = model(
        torch.as_tensor(x_num_clean),
        torch.as_tensor(x_cat_codes),
        torch.as_tensor(mask),
    )
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()
