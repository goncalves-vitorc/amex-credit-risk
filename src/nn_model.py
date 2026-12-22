"""Tabular MLP architecture with entity embeddings for categorical features."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn


def set_nn_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularMLP(nn.Module):
    """Multi-Layer Perceptron for tabular data with categorical embeddings, BatchNorm, and Dropout."""

    def __init__(
        self,
        num_continuous: int,
        cat_cardinalities: list[int] | None = None,
        hidden_dims: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_total_dim = 0
        for card in cat_cardinalities or []:
            emb_dim = min(16, max(2, (card + 1) // 2))
            self.embeddings.append(nn.Embedding(card, emb_dim))
            emb_total_dim += emb_dim

        in_dim = num_continuous + emb_total_dim
        layers: list[nn.Module] = [nn.BatchNorm1d(in_dim)]
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch_size,)."""
        if len(self.embeddings) > 0:
            embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
            x = torch.cat([x_num, *embs], dim=1)
        else:
            x = x_num
        return self.net(x).squeeze(-1)
