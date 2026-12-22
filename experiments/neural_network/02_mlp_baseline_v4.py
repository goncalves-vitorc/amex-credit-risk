"""NN Step 2: 5-fold TabularMLP baseline on v4 122-feature pool (50k sample, 1 seed)."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
    nn_dir.mkdir(parents=True, exist_ok=True)

    v4_features = json.loads((OUTPUT_DIR / "v3" / "v3_final_features.json").read_text())
    v4_features = [f for f in v4_features if f != "D_44__last_minus_prev"]
    fe_cfg = json.loads((OUTPUT_DIR / "fe" / "fe_config.json").read_text())

    df_raw, labels = load_sample_data()
    base_df = build_baseline_features(df_raw)
    trend_df = build_temporal_trend_features(df_raw, fe_cfg["top_base_cols"])
    full_df = (
        base_df.join(trend_df, on="customer_ID", how="inner")
        .pipe(build_interaction_features, fe_cfg["top_last_cols"])
    )
    full_df = add_v3_domain_features(df_raw, full_df).join(labels, on="customer_ID", how="inner")
    del df_raw

    pdf = full_df.select(["customer_ID", "target", *v4_features]).to_pandas()
    y = pdf["target"].to_numpy()
    customer_ids = pdf["customer_ID"].to_numpy()

    cat_cols = [f for f in v4_features if f.endswith("__last") and f.split("__")[0] in CATEGORICAL_FEATURES]
    num_cols = [f for f in v4_features if f not in cat_cols]

    res = train_mlp_cv(
        df=pdf,
        y=y,
        customer_ids=customer_ids,
        num_cols=num_cols,
        cat_cols=cat_cols,
        scale_method="quantile",
        add_missing_flags=True,
        hidden_dims=(256, 128, 64),
        dropout=0.25,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=512,
        max_epochs=30,
        patience=6,
    )

    oof_m = res["oof_metrics"]
    mean_trn = float(res["fold_metrics"]["train_amex"].mean())
    print("MLP Pool (a) 5-Fold OOF Metrics:", {k: round(v, 5) for k, v in oof_m.items()})
    print(f"Mean Train Amex: {mean_trn:.5f} | Train-OOF Gap: {mean_trn - oof_m['amex_metric']:.5f}")
    print(res["fold_metrics"].to_string(index=False))

    res["fold_metrics"].to_csv(nn_dir / "mlp_a_fold_metrics.csv", index=False)
    np.savez(
        nn_dir / "mlp_a_oof.npz",
        customer_ID=customer_ids,
        folds=res["folds"],
        target=y,
        oof_preds=res["oof_preds"],
    )

    hist = res["history"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.lineplot(data=hist, x="epoch", y="train_loss", hue="fold", palette="tab10", ax=axes[0])
    axes[0].set_title("MLP Pool (a) — Train BCE Loss by Fold")
    sns.lineplot(data=hist, x="epoch", y="val_amex", hue="fold", palette="tab10", ax=axes[1])
    axes[1].set_title("MLP Pool (a) — Validation Amex Metric by Fold")
    plt.tight_layout()
    fig.savefig(nn_dir / "01_mlp_a_training_curves.png", dpi=150)


if __name__ == "__main__":
    main()
