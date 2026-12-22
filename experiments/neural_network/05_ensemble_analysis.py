"""NN Step 5: Nested-CV ensemble analysis (mean, weighted average, logistic stacking) + visual diagnostics."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.special import logit
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression

from src.config import OUTPUT_DIR
from src.metrics import amex_metric, compute_amex_components


def _clip_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    nn_dir = OUTPUT_DIR / "nn"

    lgb_data = np.load(nn_dir / "lgbm_v4_oof.npz", allow_pickle=True)
    mlp_data = np.load(nn_dir / "mlp_b_oof.npz", allow_pickle=True)

    assert np.array_equal(lgb_data["customer_ID"], mlp_data["customer_ID"])
    assert np.array_equal(lgb_data["folds"], mlp_data["folds"])
    assert np.array_equal(lgb_data["target"], mlp_data["target"])

    y = lgb_data["target"]
    folds = lgb_data["folds"]
    p_lgb = lgb_data["oof_preds"]
    p_mlp = mlp_data["oof_preds"]

    pearson_r, _ = pearsonr(p_lgb, p_mlp)
    spearman_r, _ = spearmanr(p_lgb, p_mlp)
    print(f"OOF Prediction Correlation -> Pearson: {pearson_r:.5f} | Spearman: {spearman_r:.5f}")

    # Nested CV for Weighted Average and Logistic Regression Stacking (zero leakage)
    weights_grid = np.linspace(0.0, 1.0, 51)
    oof_weighted = np.zeros_like(p_lgb)
    oof_logreg_prob = np.zeros_like(p_lgb)
    oof_logreg_logit = np.zeros_like(p_lgb)
    fold_weights = []
    logreg_coefs = []

    X_prob = np.column_stack([p_lgb, p_mlp])
    X_logit = np.column_stack([_clip_logit(p_lgb), _clip_logit(p_mlp)])

    for f in np.unique(folds):
        val_m = folds == f
        trn_m = ~val_m

        # 1. Weighted average tuned strictly on inner 4 folds
        best_w = 0.5
        best_s = -1.0
        for w in weights_grid:
            s = amex_metric(y[trn_m], w * p_lgb[trn_m] + (1.0 - w) * p_mlp[trn_m])
            if s > best_s:
                best_s = s
                best_w = float(w)
        fold_weights.append(best_w)
        oof_weighted[val_m] = best_w * p_lgb[val_m] + (1.0 - best_w) * p_mlp[val_m]

        # 2. Logistic Regression on raw probabilities
        lr_prob = LogisticRegression(C=1.0)
        lr_prob.fit(X_prob[trn_m], y[trn_m])
        oof_logreg_prob[val_m] = lr_prob.predict_proba(X_prob[val_m])[:, 1]

        # 3. Logistic Regression on log-odds (logit)
        lr_logit = LogisticRegression(C=1.0)
        lr_logit.fit(X_logit[trn_m], y[trn_m])
        oof_logreg_logit[val_m] = lr_logit.predict_proba(X_logit[val_m])[:, 1]
        logreg_coefs.append([float(lr_logit.intercept_[0]), float(lr_logit.coef_[0, 0]), float(lr_logit.coef_[0, 1])])

    oof_simple = 0.5 * p_lgb + 0.5 * p_mlp
    mean_w = float(np.mean(fold_weights))
    mean_coefs = np.mean(logreg_coefs, axis=0)
    print(f"Nested CV optimal LightGBM weights per fold: {[round(w, 2) for w in fold_weights]} (mean={mean_w:.3f})")
    print(f"Logistic Stacking (log-odds) mean coefs -> intercept={mean_coefs[0]:.3f}, beta_lgb={mean_coefs[1]:.3f}, beta_mlp={mean_coefs[2]:.3f}")

    rows = []
    for name, preds in [
        ("LightGBM v4 (alone)", p_lgb),
        ("MLP Pool (b) (alone)", p_mlp),
        ("Simple Average (50/50)", oof_simple),
        (f"Weighted Average (Nested CV, w~{mean_w:.2f})", oof_weighted),
        ("Logistic Stacking [prob] (Nested CV)", oof_logreg_prob),
        ("Logistic Stacking [logit] (Nested CV)", oof_logreg_logit),
    ]:
        comp = compute_amex_components(y, preds)
        rows.append({"model": name, **comp})

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(nn_dir / "ensemble_comparison.csv", index=False)
    print("\nEnsemble Comparison (50k 5-Fold OOF):")
    print(comp_df.to_string(index=False))

    # --- Visual Diagnostics (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # Panel 1: Scatter plot (LightGBM vs MLP colored by target)
    rng = np.random.default_rng(42)
    idx_sub = rng.choice(len(y), size=min(8000, len(y)), replace=False)
    for t_val, clr, lbl in [(0, "#1f77b4", "Target=0"), (1, "#d62728", "Target=1")]:
        m = y[idx_sub] == t_val
        axes[0, 0].scatter(p_lgb[idx_sub][m], p_mlp[idx_sub][m], s=8, alpha=0.35, color=clr, label=lbl)
    axes[0, 0].plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6)
    axes[0, 0].set_title(f"OOF Predictions: LightGBM vs MLP (Pearson={pearson_r:.4f}, Spearman={spearman_r:.4f})")
    axes[0, 0].set_xlabel("LightGBM v4 Probability")
    axes[0, 0].set_ylabel("MLP Pool (b) Probability")
    axes[0, 0].legend()

    # Panel 2: Distributions by Class
    sns.kdeplot(p_lgb[y == 0], ax=axes[0, 1], color="#1f77b4", linestyle="-", label="LGBM Target=0", fill=True, alpha=0.15)
    sns.kdeplot(p_lgb[y == 1], ax=axes[0, 1], color="#d62728", linestyle="-", label="LGBM Target=1", fill=True, alpha=0.15)
    sns.kdeplot(p_mlp[y == 0], ax=axes[0, 1], color="#17becf", linestyle="--", linewidth=2, label="MLP Target=0")
    sns.kdeplot(p_mlp[y == 1], ax=axes[0, 1], color="#ff7f0e", linestyle="--", linewidth=2, label="MLP Target=1")
    axes[0, 1].set_title("Predicted Probability Distributions by Class")
    axes[0, 1].set_xlabel("Predicted Probability")
    axes[0, 1].legend(fontsize=8)

    # Panel 3: Weight Sensitivity Curve
    w_scores = [amex_metric(y, w * p_lgb + (1.0 - w) * p_mlp) for w in weights_grid]
    axes[1, 0].plot(weights_grid, w_scores, linewidth=2.5, color="#2ca02c")
    axes[1, 0].axvline(0.5, color="gray", linestyle=":", label="w=0.50 (Simple Avg)")
    axes[1, 0].axvline(mean_w, color="#d62728", linestyle="--", label=f"Nested CV mean w*={mean_w:.2f}")
    axes[1, 0].set_title("Ensemble Amex Metric vs. LightGBM Weight (w)")
    axes[1, 0].set_xlabel("LightGBM Weight w  (0 = pure MLP, 1 = pure LightGBM)")
    axes[1, 0].set_ylabel("OOF Amex Metric")
    axes[1, 0].legend()

    # Panel 4: Logistic Regression Decision Surface (Heatmap)
    lr_full = LogisticRegression(C=1.0).fit(X_logit, y)
    grid = np.linspace(0.01, 0.99, 100)
    gx, gy = np.meshgrid(grid, grid)
    g_logit = np.column_stack([_clip_logit(gx.ravel()), _clip_logit(gy.ravel())])
    gz = lr_full.predict_proba(g_logit)[:, 1].reshape(gx.shape)

    im = axes[1, 1].contourf(gx, gy, gz, levels=20, cmap="RdYlBu_r", alpha=0.85)
    cs = axes[1, 1].contour(gx, gy, gz, levels=[0.5], colors="black", linewidths=2, linestyles="--")
    axes[1, 1].clabel(cs, fmt={0.5: "P=0.50"}, fontsize=9)
    fig.colorbar(im, ax=axes[1, 1], label="Logistic Ensemble P(default)")
    axes[1, 1].set_title(
        f"Logistic Stacking Surface (logit): coef_LGBM={mean_coefs[1]:.2f}, coef_MLP={mean_coefs[2]:.2f}"
    )
    axes[1, 1].set_xlabel("LightGBM v4 Probability")
    axes[1, 1].set_ylabel("MLP Pool (b) Probability")

    plt.tight_layout()
    fig.savefig(nn_dir / "03_ensemble_visual_analysis.png", dpi=150)


if __name__ == "__main__":
    main()
