"""NN Step 3: 5-fold TabularMLP on larger pool (b) (~956 features) vs Pool (a) vs LightGBM v4."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CATEGORICAL_FEATURES, OUTPUT_DIR
from src.data import load_sample_data
from src.features import (
    add_v3_domain_features,
    build_baseline_features,
    build_interaction_features,
    build_temporal_trend_features,
)
from src.nn_train import train_mlp_cv


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    nn_dir = OUTPUT_DIR / "nn"

    top200 = json.loads((OUTPUT_DIR / "baseline" / "top200_features.json").read_text())
    fe_cfg = json.loads((OUTPUT_DIR / "fe" / "fe_config.json").read_text())

    df_raw, labels = load_sample_data()
    base_df = build_baseline_features(df_raw)
    trend_df = build_temporal_trend_features(df_raw, fe_cfg["top_base_cols"])

    # Keep Top 200 baseline + all categoricals + all trend/interaction/v3 features
    cat_last_cols = [f"{c}__last" for c in CATEGORICAL_FEATURES if f"{c}__last" in base_df.columns]
    base_keep = list(dict.fromkeys(["customer_ID", *top200, *cat_last_cols]))

    full_df = (
        base_df.select(base_keep)
        .join(trend_df, on="customer_ID", how="inner")
        .pipe(build_interaction_features, fe_cfg["top_last_cols"])
    )
    full_df = add_v3_domain_features(df_raw, full_df).join(labels, on="customer_ID", how="inner")
    del df_raw

    pool_b_cols = [c for c in full_df.columns if c not in {"customer_ID", "target", "D_44__last_minus_prev"}]
    pdf = full_df.select(["customer_ID", "target", *pool_b_cols]).to_pandas()
    y = pdf["target"].to_numpy()
    customer_ids = pdf["customer_ID"].to_numpy()

    cat_cols = [f for f in pool_b_cols if f.endswith("__last") and f.split("__")[0] in CATEGORICAL_FEATURES]
    num_cols = [f for f in pool_b_cols if f not in cat_cols]
    print(f"Pool (b) shape: ({len(pdf)}, {len(pool_b_cols)}) -> {len(num_cols)} numeric, {len(cat_cols)} categorical")

    res_b = train_mlp_cv(
        df=pdf,
        y=y,
        customer_ids=customer_ids,
        num_cols=num_cols,
        cat_cols=cat_cols,
        scale_method="quantile",
        add_missing_flags=True,
        hidden_dims=(384, 192, 64),
        dropout=0.30,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=512,
        max_epochs=30,
        patience=6,
    )

    oof_b = res_b["oof_metrics"]
    trn_b = float(res_b["fold_metrics"]["train_amex"].mean())
    print("MLP Pool (b) 5-Fold OOF Metrics:", {k: round(v, 5) for k, v in oof_b.items()})
    print(f"Mean Train Amex: {trn_b:.5f} | Train-OOF Gap: {trn_b - oof_b['amex_metric']:.5f}")

    res_b["fold_metrics"].to_csv(nn_dir / "mlp_b_fold_metrics.csv", index=False)
    np.savez(
        nn_dir / "mlp_b_oof.npz",
        customer_ID=customer_ids,
        folds=res_b["folds"],
        target=y,
        oof_preds=res_b["oof_preds"],
    )

    # Compare Pool (a), Pool (b), and LightGBM v4 on 50k 5-fold OOF
    mlp_a_folds = pd.read_csv(nn_dir / "mlp_a_fold_metrics.csv")
    comp_df = pd.DataFrame(
        [
            {
                "model": "MLP Pool (a) [122 feat]",
                "amex_metric": 0.77120,
                "roc_auc": 0.95564,
                "gap": float(mlp_a_folds["train_amex"].mean()) - 0.77120,
            },
            {
                "model": f"MLP Pool (b) [{len(pool_b_cols)} feat]",
                "amex_metric": oof_b["amex_metric"],
                "roc_auc": oof_b["roc_auc"],
                "gap": trn_b - oof_b["amex_metric"],
            },
            {
                "model": "LightGBM v4 [122 feat]",
                "amex_metric": 0.77570,
                "roc_auc": 0.95802,
                "gap": 0.88593 - 0.77570,
            },
        ]
    )
    comp_df.to_csv(nn_dir / "pool_comparison.csv", index=False)
    print("\nModel Comparison (50k 5-Fold OOF):")
    print(comp_df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.barplot(data=comp_df, x="model", y="amex_metric", hue="model", palette="Set2", legend=False, ax=axes[0])
    axes[0].set_ylim(0.76, 0.785)
    axes[0].set_title("5-Fold OOF Amex Metric: Pool (a) vs Pool (b) vs LightGBM v4")
    axes[0].tick_params(axis="x", rotation=12)
    for i, v in enumerate(comp_df["amex_metric"]):
        axes[0].text(i, v + 0.0005, f"{v:.5f}", ha="center", fontsize=9, fontweight="bold")

    sns.barplot(data=comp_df, x="model", y="roc_auc", hue="model", palette="Set2", legend=False, ax=axes[1])
    axes[1].set_ylim(0.95, 0.962)
    axes[1].set_title("5-Fold OOF ROC-AUC: Pool (a) vs Pool (b) vs LightGBM v4")
    axes[1].tick_params(axis="x", rotation=12)
    for i, v in enumerate(comp_df["roc_auc"]):
        axes[1].text(i, v + 0.0002, f"{v:.5f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig.savefig(nn_dir / "02_mlp_pool_a_vs_b_vs_lgbm.png", dpi=150)


if __name__ == "__main__":
    main()
