"""Unit tests for PyTorch tabular dataset and MLP model."""

import numpy as np
import torch

from src.nn_data import TabularDataset, make_dataloader
from src.nn_model import TabularMLP, set_nn_seed


def test_tabular_dataset_and_mlp_forward() -> None:
    set_nn_seed(42)
    rng = np.random.default_rng(42)
    x_num = rng.normal(size=(32, 10)).astype(np.float32)
    x_cat = rng.integers(0, 4, size=(32, 2), dtype=np.int64)
    y = rng.integers(0, 2, size=32).astype(np.float32)

    ds = TabularDataset(x_num, x_cat, y)
    assert len(ds) == 32

    loader = make_dataloader(x_num, x_cat, y, batch_size=16, shuffle=False)
    xb_num, xb_cat, yb = next(iter(loader))
    assert xb_num.shape == (16, 10)
    assert xb_cat.shape == (16, 2)
    assert yb.shape == (16,)

    model = TabularMLP(num_continuous=10, cat_cardinalities=[4, 4], hidden_dims=(32, 16), dropout=0.1)
    logits = model(xb_num, xb_cat)
    assert logits.shape == (16,)
    assert torch.isfinite(logits).all()
