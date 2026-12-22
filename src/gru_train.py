"""5-fold StratifiedGroupKFold PyTorch training loop for BiGRUClassifier."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import N_FOLDS, RANDOM_SEED
from src.gru_data import make_sequence_dataloader
from src.gru_model import BiGRUClassifier
from src.gru_preproc import SequencePreprocessor
from src.metrics import compute_amex_components
from src.nn_model import set_nn_seed
from src.validation import make_group_folds


def _predict_gru_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            xb_num, xb_cat, xb_mask = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            probs = torch.sigmoid(model(xb_num, xb_cat, xb_mask)).cpu().numpy()
            preds.append(probs)
    return np.concatenate(preds)


def train_gru_cv(
    x_num: np.ndarray,
    x_cat: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray,
    customer_ids: np.ndarray,
    scale_method: str = "quantile",
    add_missing_flags: bool = False,
    proj_dim: int = 128,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    max_epochs: int = 20,
    patience: int = 5,
    n_splits: int = N_FOLDS,
    seeds: tuple[int, ...] = (RANDOM_SEED,),
    folds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train BiGRUClassifier with fold-safe SequencePreprocessor across StratifiedGroupKFold."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if folds is None:
        folds = make_group_folds(customer_ids, y, n_splits=n_splits, seed=RANDOM_SEED)

    oof_preds = np.zeros(len(y), dtype=np.float64)
    fold_rows: list[dict[str, float]] = []
    history_rows: list[dict[str, float]] = []

    for fold in range(n_splits):
        val_mask = folds == fold
        trn_mask = ~val_mask

        prep = SequencePreprocessor(
            scale_method=scale_method,
            add_missing_flags=add_missing_flags,
            seed=RANDOM_SEED,
        )
        xn_trn, xc_trn = prep.fit_transform(x_num[trn_mask], x_cat[trn_mask], mask[trn_mask])
        xn_val, xc_val = prep.transform(x_num[val_mask], x_cat[val_mask], mask[val_mask])
        m_trn, m_val = mask[trn_mask], mask[val_mask]
        y_trn, y_val = y[trn_mask], y[val_mask]

        val_loader = make_sequence_dataloader(xn_val, xc_val, m_val, y_val, batch_size=512, shuffle=False)
        trn_eval_loader = make_sequence_dataloader(xn_trn, xc_trn, m_trn, y_trn, batch_size=512, shuffle=False)

        seed_val_preds: list[np.ndarray] = []
        seed_trn_amex: list[float] = []
        best_epoch_last = 0

        for seed in seeds:
            set_nn_seed(seed + fold)
            trn_loader = make_sequence_dataloader(xn_trn, xc_trn, m_trn, y_trn, batch_size=batch_size, shuffle=True)
            model = BiGRUClassifier(
                num_continuous=prep.num_output_dim,
                cat_cardinalities=prep.cat_cardinalities,
                proj_dim=proj_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
            ).to(device)

            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=2
            )

            best_val_amex = -1.0
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = 0
            no_improve = 0

            for epoch in range(1, max_epochs + 1):
                model.train()
                total_loss = 0.0
                for xb_n, xb_c, xb_m, yb in trn_loader:
                    xb_n, xb_c, xb_m, yb = xb_n.to(device), xb_c.to(device), xb_m.to(device), yb.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb_n, xb_c, xb_m), yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    total_loss += float(loss.item()) * len(yb)

                val_p = _predict_gru_loader(model, val_loader, device)
                val_comp = compute_amex_components(y_val, val_p)
                val_amex = val_comp["amex_metric"]
                scheduler.step(val_amex)

                if seed == seeds[0]:
                    history_rows.append(
                        {
                            "fold": fold,
                            "epoch": epoch,
                            "train_loss": total_loss / len(y_trn),
                            "val_amex": val_amex,
                            "val_auc": val_comp["roc_auc"],
                        }
                    )

                if val_amex > best_val_amex:
                    best_val_amex = val_amex
                    best_state = copy.deepcopy(model.state_dict())
                    best_epoch = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

            model.load_state_dict(best_state)
            seed_val_preds.append(_predict_gru_loader(model, val_loader, device))
            trn_p = _predict_gru_loader(model, trn_eval_loader, device)
            seed_trn_amex.append(compute_amex_components(y_trn, trn_p)["amex_metric"])
            best_epoch_last = best_epoch

        fold_val_preds = np.mean(seed_val_preds, axis=0)
        oof_preds[val_mask] = fold_val_preds
        val_comp = compute_amex_components(y_val, fold_val_preds)
        fold_rows.append(
            {
                "fold": fold,
                "best_epoch": best_epoch_last,
                "train_amex": float(np.mean(seed_trn_amex)),
                "val_amex": val_comp["amex_metric"],
                "val_gini": val_comp["normalized_gini"],
                "val_d4": val_comp["default_rate_4pct"],
                "val_auc": val_comp["roc_auc"],
            }
        )
        print(f"Fold {fold} -> best_epoch={best_epoch_last} | val_amex={val_comp['amex_metric']:.5f} | val_auc={val_comp['roc_auc']:.5f}")

    return {
        "oof_preds": oof_preds,
        "folds": folds,
        "oof_metrics": compute_amex_components(y, oof_preds),
        "fold_metrics": pd.DataFrame(fold_rows),
        "history": pd.DataFrame(history_rows),
    }
