"""PyTorch Dataset and DataLoader utilities for tabular credit risk modeling."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TabularDataset(Dataset):
    """PyTorch Dataset holding continuous features, categorical indices, and optional targets."""

    def __init__(
        self,
        x_num: np.ndarray,
        x_cat: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> None:
        self.x_num = torch.as_tensor(x_num, dtype=torch.float32)
        if x_cat is not None and x_cat.shape[1] > 0:
            self.x_cat = torch.as_tensor(x_cat, dtype=torch.long)
        else:
            self.x_cat = torch.empty((len(x_num), 0), dtype=torch.long)
        self.y = torch.as_tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self) -> int:
        return len(self.x_num)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        if self.y is None:
            return self.x_num[idx], self.x_cat[idx]
        return self.x_num[idx], self.x_cat[idx], self.y[idx]


def make_dataloader(
    x_num: np.ndarray,
    x_cat: np.ndarray | None = None,
    y: np.ndarray | None = None,
    batch_size: int = 512,
    shuffle: bool = False,
) -> DataLoader:
    """Create a PyTorch DataLoader from numpy arrays."""
    ds = TabularDataset(x_num=x_num, x_cat=x_cat, y=y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)
