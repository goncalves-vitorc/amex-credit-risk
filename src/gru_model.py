"""Bidirectional GRU with categorical embeddings and masked [last, mean, max] pooling."""

from __future__ import annotations

import torch
from torch import nn


class BiGRUClassifier(nn.Module):
    """2-layer Bidirectional GRU for left-padded monthly credit statement sequences."""

    def __init__(
        self,
        num_continuous: int,
        cat_cardinalities: list[int] | None = None,
        proj_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_total_dim = 0
        for card in cat_cardinalities or []:
            emb_dim = min(12, max(2, (card + 1) // 2))
            self.embeddings.append(nn.Embedding(card, emb_dim, padding_idx=0))
            emb_total_dim += emb_dim

        in_dim = num_continuous + emb_total_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=proj_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        pooled_dim = hidden_size * 2 * 3  # [h_last, mean_pool, max_pool]
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        x_num: torch.Tensor,
        x_cat: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return raw logits of shape (batch_size,)."""
        if len(self.embeddings) > 0:
            embs = [emb(x_cat[:, :, i]) for i, emb in enumerate(self.embeddings)]
            x = torch.cat([x_num, *embs], dim=-1)
        else:
            x = x_num

        h_in = self.input_proj(x)
        h_seq, _ = self.gru(h_in)  # (B, T, 2*H)

        # Left-padding guarantees latest statement is always at t = -1
        h_last = h_seq[:, -1, :]

        mask_f = mask.unsqueeze(-1).float()
        mean_pool = (h_seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        h_masked = h_seq.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_pool = h_masked.max(dim=1).values

        pooled = torch.cat([h_last, mean_pool, max_pool], dim=-1)
        return self.head(pooled).squeeze(-1)
