"""Sequence tensor construction (left-padded 13-month windows) and PyTorch Dataset for BiGRU."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import CATEGORICAL_FEATURES

MAX_SEQ_LEN = 13


def build_sequence_dataframe(
    df: pl.DataFrame,
    top_delta_cols: list[str],
) -> tuple[pl.DataFrame, list[str], list[str]]:
    """Sort statements chronologically per customer and append month-over-month deltas."""
    num_cols = [c for c in df.columns if c not in {"customer_ID", "S_2", *CATEGORICAL_FEATURES}]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    sorted_df = df.sort(["customer_ID", "S_2"])
    delta_exprs = [
        (pl.col(c) - pl.col(c).shift(1).over("customer_ID")).cast(pl.Float32).alias(f"{c}__delta1")
        for c in top_delta_cols
        if c in num_cols
    ]
    if delta_exprs:
        sorted_df = sorted_df.with_columns(delta_exprs)

    all_num_cols = num_cols + [f"{c}__delta1" for c in top_delta_cols if c in num_cols]
    return sorted_df, all_num_cols, cat_cols


def pack_left_padded_sequences(
    sorted_df: pl.DataFrame,
    customer_order: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    max_len: int = MAX_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack statement rows into left-padded (N, max_len, F) arrays aligned to customer_order."""
    n_cust = len(customer_order)
    cust_to_idx = {cid: idx for idx, cid in enumerate(customer_order)}

    # Keep at most the latest max_len statements per customer, numbered 0..len-1 from left
    with_pos = sorted_df.with_columns(
        pl.len().over("customer_ID").alias("_seq_len"),
        pl.int_range(0, pl.len()).over("customer_ID").alias("_pos_in_seq"),
    ).with_columns(
        (pl.col("_pos_in_seq") + (max_len - pl.col("_seq_len"))).alias("_t_slot")
    ).filter(pl.col("_t_slot") >= 0)

    row_cids = with_pos["customer_ID"].to_numpy()
    row_idx = np.fromiter((cust_to_idx[c] for c in row_cids), dtype=np.int64, count=len(row_cids))
    t_slot = with_pos["_t_slot"].to_numpy().astype(np.int64)

    x_num = np.full((n_cust, max_len, len(num_cols)), np.nan, dtype=np.float32)
    x_cat = np.full((n_cust, max_len, len(cat_cols)), np.nan, dtype=np.float32)
    mask = np.zeros((n_cust, max_len), dtype=bool)

    x_num[row_idx, t_slot] = with_pos.select(num_cols).to_numpy().astype(np.float32)
    if cat_cols:
        x_cat[row_idx, t_slot] = with_pos.select(cat_cols).to_numpy().astype(np.float32)
    mask[row_idx, t_slot] = True

    return x_num, x_cat, mask


class SequenceDataset(Dataset):
    """PyTorch Dataset holding 3D continuous sequences, categorical codes, valid masks, and optional targets."""

    def __init__(
        self,
        x_num: np.ndarray,
        x_cat: np.ndarray,
        mask: np.ndarray,
        y: np.ndarray | None = None,
    ) -> None:
        self.x_num = torch.as_tensor(x_num, dtype=torch.float32)
        self.x_cat = torch.as_tensor(x_cat, dtype=torch.long)
        self.mask = torch.as_tensor(mask, dtype=torch.bool)
        self.y = torch.as_tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self) -> int:
        return len(self.x_num)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        if self.y is None:
            return self.x_num[idx], self.x_cat[idx], self.mask[idx]
        return self.x_num[idx], self.x_cat[idx], self.mask[idx], self.y[idx]


def make_sequence_dataloader(
    x_num: np.ndarray,
    x_cat: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray | None = None,
    batch_size: int = 256,
    shuffle: bool = False,
) -> DataLoader:
    """Create a PyTorch DataLoader for sequence tensors."""
    ds = SequenceDataset(x_num=x_num, x_cat=x_cat, mask=mask, y=y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)
