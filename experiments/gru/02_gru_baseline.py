"""GRU Step 2: 5-fold BiGRU baseline on 50k sample (188 raw + 60 deltas, 1 seed)."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import OUTPUT_DIR
from src.data import load_sample_data
from src.gru_data import build_sequence_dataframe, pack_left_padded_sequences
from src.gru_train import train_gru_cv


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    gru_dir = OUTPUT_DIR / "gru"
    gru_dir.mkdir(parents=True, exist_ok=True)

    fe_cfg = json.loads((OUTPUT_DIR / "fe" / "fe_config.json").read_text())
    lgb_ref = np.load(OUTPUT_DIR / "nn" / "lgbm_v4_oof.npz", allow_pickle=True)
    cust_order = lgb_ref["customer_ID"]
    folds = lgb_ref["folds"]
    y = lgb_ref["target"]

    df_raw, _ = load_sample_data()
    sorted_df, num_cols, cat_cols = build_sequence_dataframe(df_raw, top_delta_cols=fe_cfg["top_base_cols"])
    x_num, x_cat, mask = pack_left_padded_sequences(sorted_df, cust_order, num_cols, cat_cols, max_len=13)
    del df_raw, sorted_df

    res = train_gru_cv(
        x_num=x_num,
        x_cat=x_cat,
        mask=mask,
        y=y,
        customer_ids=cust_order,
        scale_method="quantile",
        add_missing_flags=False,
        proj_dim=128,
        hidden_size=128,
        num_layers=2,
        dropout=0.25,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=256,
        max_epochs=20,
        patience=5,
        folds=folds,
    )

    oof_m = res["oof_metrics"]
    mean_trn = float(res["fold_metrics"]["train_amex"].mean())
    print("\nBiGRU 5-Fold OOF Metrics:", {k: round(v, 5) for k, v in oof_m.items()})
    print(f"Mean Train Amex: {mean_trn:.5f} | Train-OOF Gap: {mean_trn - oof_m['amex_metric']:.5f}")
    print(res["fold_metrics"].to_string(index=False))

    res["fold_metrics"].to_csv(gru_dir / "gru_fold_metrics.csv", index=False)
    np.savez(
        gru_dir / "gru_oof.npz",
        customer_ID=cust_order,
        folds=folds,
        target=y,
        oof_preds=res["oof_preds"],
    )

    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.lineplot(data=hist, x="epoch", y="train_loss", hue="fold", palette="tab10", ax=axes[0])
    axes[0].set_title("BiGRU Baseline — Train BCE Loss by Fold")
    sns.lineplot(data=hist, x="epoch", y="val_amex", hue="fold", palette="tab10", ax=axes[1])
    axes[1].set_title("BiGRU Baseline — Validation Amex Metric by Fold")
    plt.tight_layout()
    fig.savefig(gru_dir / "01_gru_training_curves.png", dpi=150)


if __name__ == "__main__":
    main()
