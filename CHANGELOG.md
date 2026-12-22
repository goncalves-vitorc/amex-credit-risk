# Changelog

All notable changes, experimental decisions, metric baselines, and schema updates for the **Amex Behaviour Score** project are documented here.

## [Step 0] - 2026-12-21 (`exp/step-0-setup`)
### Added
- Project configuration in `src/config.py` supporting both local Mac (16 GB RAM) and Kaggle kernel execution (`vitorgoncalves/amex-credit-risk-baseline`).
- Official Amex competition metric (`0.5 * (Normalized Gini + Default Rate @ 4%)` with 20x negative-class weight) and ROC-AUC logging in `src/metrics.py`.
- Customer-grouped cross-validation (`StratifiedGroupKFold` by `customer_ID`) in `src/validation.py`.
- Unit tests for metrics in `tests/test_metrics.py`.
- Installed Python data science stack in `.venv` (`polars`, `pyarrow`, `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `shap`, `optuna`, `matplotlib`, `seaborn`, `pytest`).

### Decisions
- Repository code, comments, notebooks, commits, and changelog are written in English.
- Training runs without row-level class weights; 20x negative-class weight is applied strictly in `amex_metric`.

## [Step 1] - 2026-12-21 (`exp/step-1-sample`)
### Added
- Customer-stratified sampling and `Float64 -> Float32` downcasting pipeline in `src/data.py`.
- Generated local sample `data/sample_50k.parquet` (144.93 MB) and `data/sample_50k_labels.csv`.

### Findings (Data-Gated Resolution)
- **Sample size:** 50,000 unique `customer_ID`s, 602,911 rows, 190 columns, `target_rate = 0.25894`.
- **Temporal span (`S_2`):** `2017-03-01` to `2018-03-31` (13 monthly statements).
- **Last statement month (`last_ym`):** 100% of sampled customers (50,000 / 50,000) have their latest statement in `2018-03`. Therefore, Step 6 temporal validation (forward/backward/rolling) will use `S_2` observation cutoffs evaluated on disjoint `customer_ID` splits rather than `last_s2` cohorts.
- **Statement counts (`n_statements`):** 42,106 customers (84.2%) have 13 statements; 7,894 (15.8%) have 1–12 statements (`n_statements` will be included as a feature).

## [Step 2] - 2026-12-21 (`exp/step-2-eda`)
### Added
- EDA helper module `src/eda.py` (`compute_missing_profile`, `compute_bivariate_ranking`, `compute_temporal_stats`).
- Notebook `notebooks/01_eda.ipynb` generating 5 diagnostic charts and summary tables in `outputs/eda/`.

### Findings
- **Feature families (188 total):** `D` (96 features, 11.97% mean missing), `B` (40 features, 8.74% mean missing), `R` (28 features, 0.08% mean missing), `S` (21 features, 5.53% mean missing), `P` (3 features, 2.11% mean missing).
- **Strongest latest-statement univariate predictors:** `P_2` (`IV=3.67`, `KS=0.69`), `D_48` (`IV=2.38`, `KS=0.61`), `B_18` (`IV=2.07`, `KS=0.60`), `B_7` (`IV=2.07`, `KS=0.58`), `D_61` (`IV=2.06`, `KS=0.56`), `B_23` (`IV=2.03`, `KS=0.57`).
- **Temporal separation (`S_2`):** `Target=0` and `Target=1` show clear, persistent separation across all 13 months (`2017-03` to `2018-03`), with `Target=1` deteriorating further (e.g., `P_2` trending down, `D_48` / `B_7` / `B_23` trending up) as `2018-03` approaches.
- **`n_statements` signal:** Customers with all 13 statements have a `23.28%` default rate, compared to `30%–48%` for customers with 1–12 statements.

## [Step 3] - 2026-12-21 (`exp/step-3-oot-design`)
### Added
- Temporal window builders (`build_forward_cutoffs`, `build_backward_cutoffs`, `build_rolling_windows`) and disjoint `make_customer_holdout_split` in `src/validation.py`.
- Unit tests in `tests/test_validation.py`.

### Decisions
- Official Kaggle `test_data` (Apr 2018–Oct 2019) has no public labels; all local temporal validation uses `S_2` observation cutoffs evaluated strictly on disjoint `customer_ID` holdouts.

## [Step 4] - 2026-12-21 (`exp/step-4-baseline-shap`)
### Added
- Customer-level baseline feature engineering (`last`, `mean`, `std`, `min`, `max` for numericals; `last`, `nunique` for categoricals; `n_statements`) in `src/features.py` (908 features total).
- 5-fold `StratifiedGroupKFold` LightGBM training and OOF TreeSHAP (`pred_contrib=True`) in `src/train.py`.
- Notebook `notebooks/02_baseline_shap.ipynb` exporting `outputs/baseline/shap_importance.csv`, `top200_features.json`, and `01_shap_top25_percentiles.png`.

### Baseline Metrics (50k sample, 908 features, 5-fold OOF)
- **`amex_metric`:** `0.77510` (`normalized_gini = 0.91462`, `default_rate_4pct = 0.63559`)
- **`roc_auc`:** `0.95731`
- **Overfitting note:** Mean `train_amex` (`~0.941`) vs `val_amex` (`~0.778`) confirms room for regularization in Step 8 Optuna tuning.
- **SHAP findings:** `P_2__last` (`mean=0.979`) dominates globally, followed by `B_1__last`, `P_2__min`, `P_2__mean`, `D_39__last`. Niche-signal features (`D_42__mean` with `p90/mean = 3.23x`, `D_64__last` `2.83x`, `S_16__mean` `2.71x`) show strong localized impact for specific customer segments.

## [Step 5] - 2026-12-21 (`exp/step-5-sample-size`)
### Added
- Notebook `notebooks/03_sample_size.ipynb` evaluating Top 200 SHAP features across `n_train` in `[1k, 2.5k, 5k, 10k, 20k, 30k, 40k]` (3 seeds each) on a fixed 10k disjoint validation holdout.
- Exported `outputs/sample_size/sample_size_curve.csv` and `01_sample_size_learning_curve.png`.

### Findings
- **Validation ROC-AUC** improves monotonically up to 40k (`0.94678` at 1k → `0.95623` at 10k → `0.95885` at 40k), beating the 908-feature baseline (`0.95731`).
- **Validation Amex Metric** rises steeply up to 20k (`0.73370` at 1k → `0.78000` at 20k) and plateaus around `0.7775–0.7800` at 20k–40k.
- **Train–Val gap** narrows steadily as sample size increases (`0.265 → 0.189` on Amex; `0.053 → 0.036` on AUC), confirming both that 50k is a solid local sample size and that full 459k data on Kaggle will benefit the final model.

## [Step 6] - 2026-12-21 (`exp/step-6-temporal-validation`)
### Added
- Notebook `notebooks/04_temporal_validation.ipynb` evaluating Forward (13 windows), Backward (13 windows), and Rolling 2-month (12 windows) schemes across disjoint `32k` Train / `8k` Test / `10k` Simulated OOT customer splits.
- Exported `outputs/temporal_val/temporal_validation_results.csv` and `01_temporal_validation_curves.png`.

### Findings (Checkpoint 4 Decision)
- **Forward:** `test_amex` climbs monotonically from `0.62959` (`2017-03`) to `0.77885` (`2017-03..2018-03`), and `test_auc` from `0.91546` to `0.95960`.
- **Backward:** Expanding backward from `2018-03` improves `test_amex` from `0.77298` (1m) to `0.78640` (12m, `2017-04..2018-03`) and `0.77885` (13m), with `test_auc` reaching `0.95967`.
- **Rolling 2-month:** `test_amex` climbs smoothly from `0.62934` to `0.76658` and `oot_amex` (`2018-03`) from `0.71951` to `0.76609`.
- **Decision:** Keep **all 13 months (`2017-03..2018-03`)** for customer-level feature engineering in Step 7, adding recency/trend features (e.g., last 3m vs full 13m) rather than dropping early months.

## [Step 7] - 2026-12-21 (`exp/step-7-feature-engineering`)
### Added
- `build_temporal_trend_features` (`last_minus_mean`, `last_minus_first`, `last3_mean`, `last_minus_last3`, `growth_last_prev`, `growth_last_mean`, `slope`) and `build_interaction_features` (pairwise diff, product, safe ratio) in `src/features.py`.
- Notebook `notebooks/05_feature_engineering.ipynb` exporting `outputs/fe/fe_config.json`, `fe_comparison.csv`, `shap_fe_importance.csv`, and `01_fe_comparison_and_shap.png`.

### Findings (5-fold OOF on 50k sample)
- **V0 (Baseline Top 200, 200 cols):** `oof_amex = 0.77591` | `oof_auc = 0.95784`
- **V1 (+ Trends & Growth on Top 60, 620 cols):** `oof_amex = 0.77696` | `oof_auc = 0.95766`
- **V2 (+ Pairwise Interactions on Top 15 `__last`, 935 cols):** `oof_amex = 0.77722` | `oof_auc = 0.95791`
- **Top Engineered Signals:** Cross-domain `P_2` vs `B_*`/`R_1` interactions (`ix__P_2_minus_B_1`, `ix__P_2_minus_B_7`, `ix__P_2_minus_B_3`, `ix__P_2_mul_B_2`, `ix__P_2_div_B_4`) and temporal features (`D_41__last_minus_first`, `P_2__last3_mean`, `B_4__slope`, `D_44__last_minus_mean`) rose to the top of the OOF SHAP ranking.

## [Step 8] - 2026-12-21 (`exp/step-8-final-selection-optuna`)
### Added
- `src/selection.py`: `bootstrap_oof_metric` (1,000-iteration customer-level OOF CI), `binary_search_features` (regularized 5-fold CV + local neighborhood check), and `optimize_lgbm_optuna` (`oof_amex - 0.20 * gap` objective with `extra_trees`).
- Notebook `notebooks/06_final_model.ipynb` exporting `outputs/final/selected_features.json`, `best_params.json`, `binary_search_history.csv`, `optuna_trials.csv`, and `01_selection_and_optuna.png`.
- Slim Kaggle-ready production notebook `notebook.ipynb`.

### Final Model Results (50k sample, 5-fold OOF)
- **Full V2 Pool (935 features, regularized):** `amex_metric = 0.77902` | `roc_auc = 0.95806` | Bootstrap `p5` floor = `0.77264`.
- **Binary Search Selection:** Pruned `935 → 66` features (`93%` reduction) while staying above `p5` (`0.77359`).
- **Optuna Anti-Overfitting Tuning (`25` trials):** Selected `extra_trees=True`, `max_depth=4`, `num_leaves=21`, `min_child_samples=120`, `lambda_l1=4.78`, `lambda_l2=1.73`.
- **Final 66-Feature Tuned Model:** `oof_amex = 0.77291` (`gini = 0.91317`, `d4 = 0.63266`) | `oof_auc = 0.95658` | `mean_train_amex = 0.79250` | **Train–OOF gap reduced from `0.197` (Step 7) to `0.01959`**.

### Changed (Repository Structure)
- Reorganized model prototypes into `experiments/lightgbm/` (`notebooks/`, `notebook.ipynb`, `kernel-metadata.json`) and created `experiments/neural_network/README.md` for the upcoming neural network prototype, keeping shared core modules (`src/`) and unit tests (`tests/`) at the repository root.

## [V3 Improvements] - 2026-12-22 (`exp/lgbm-v3-improvements`)
### Added
- `experiments/lightgbm/v3_p90_baseline.py`: Rescued top 25 `SHAP p90` niche features + 9 categoricals + `n_statements` (`101` features, `0.77326` OOF Amex).
- `experiments/lightgbm/v3_fe_test.py`: Added lag-1 diffs (`last_minus_prev`) and SHAP-guided cross-domain banking features (`S/B`, `P/S`, `P/D`, `R/D`), reaching `122` lean features (`0.77609` OOF Amex / `0.95776` AUC on 50k sample).
- Updated `experiments/lightgbm/notebook.ipynb` for Kaggle Version 3: 122 features, full-dataset Optuna tuning (`15` trials on 20% stratified holdout penalizing `0.15 * gap`), final 5-fold CV (`lr=0.025`), and OOF SHAP Top 25 plot.

### Fixed
- Kaggle Version 3 failed with `LightGBMError` when Optuna reused the same `lgb.Dataset` across trials with different `min_child_samples`; fixed with `feature_pre_filter=False` (Version 4).

### Kaggle Leaderboard Results (4,876 teams)
| Version | Features | Private | Public | Rank |
|---|---:|---:|---:|---|
| v2 | 66 | 0.78798 | 0.77863 | #3521 (Top 72.21%) |
| v4 | 122 | **0.79392** | **0.78597** | #2827 (Top 57.98%) |

- Gain from v2 to v4: `+0.00594` Private / `+0.00734` Public, `+694` leaderboard positions. Competition median is `0.79617`, top 1 is `0.80203`.

## [NN Step 0] - 2026-12-22 (`exp/nn-step-0-setup`)
### Added
- Installed `torch==2.2.2` (`numpy<2`) in dedicated Python 3.12 environment `.venv-nn` for local tabular MLP prototyping.
- `src/nn_data.py`: `TabularDataset` and `make_dataloader` for continuous + categorical PyTorch tensors.
- `src/nn_model.py`: `TabularMLP` (BatchNorm, SiLU, Dropout, entity embeddings) and `set_nn_seed`.
- `tests/test_nn.py`: unit tests verifying dataset shapes and MLP forward pass.

## [NN Step 1] - 2026-12-22 (`exp/nn-step-1-preproc`)
### Added
- `src/nn_preproc.py`: fold-safe `TabularPreprocessor` (median imputation, `is_missing` flags, `[0.5%, 99.5%]` clipping, `zscore` or `quantile` scaling, train-only categorical vocabularies with `0=UNK`) and `compute_mutual_information`.
- `tests/test_nn_preproc.py`: anti-leakage unit test verifying train statistics are unaffected by extreme validation values/unseen categories (`7 passed`).
- `experiments/neural_network/01_preproc_mi_diagnostic.py`: skewness, missingness, and MI diagnostic exporting `outputs/nn/mi_ranking.csv`.

### Decisions (Data-Gated Resolution)
- **Scaling:** `QuantileTransformer(output_distribution="normal")` selected over plain `zscore` due to heavy-tailed ratios (`|skew|` median `2.40`, `p90 = 34.88`, `max = 184.32`).
- **Missingness:** Keep `add_missing_flags=True` (`87/112` numeric features contain `NaN/Inf`, expanding numeric inputs to `199` + `10` categorical embeddings).

## [NN Step 2] - 2026-12-22 (`exp/nn-step-2-mlp-a`)
### Added
- `src/nn_train.py`: 5-fold `StratifiedGroupKFold` PyTorch training loop with fold-safe `TabularPreprocessor`, `AdamW`, `ReduceLROnPlateau`, and early stopping.
- `experiments/neural_network/02_mlp_baseline_v4.py`: MLP baseline on v4 122-feature pool (50k sample, 1 seed, no Optuna), saving `outputs/nn/mlp_a_oof.npz`, `mlp_a_fold_metrics.csv`, and `01_mlp_a_training_curves.png`.

### Results & Decision Trigger Check
- **MLP Pool (a) 5-Fold OOF:** `amex_metric = 0.77120` (`gini = 0.91129`, `d4 = 0.63111`) | `roc_auc = 0.95564` | `mean_train_amex = 0.78954` | **Train–OOF gap = `0.01834`**.
- **Trigger check vs LightGBM v4 (`0.77570`):** Difference is `-0.00450` (well within the `0.01` threshold) — **PASS**, proceeding to Step 3 (larger pool comparison).

## [NN Step 3] - 2026-12-22 (`exp/nn-step-3-mlp-b`)
### Added
- `experiments/neural_network/03_mlp_pool_b_compare.py`: trained 5-fold `TabularMLP` (`384-192-64`, `dropout=0.30`) on expanded Pool (b) (`965` features: Top 200 baseline + all categoricals + trends/growth + interactions + v3 cross-domain) and compared against Pool (a) and LightGBM v4.
- Exported `outputs/nn/mlp_b_oof.npz`, `pool_comparison.csv`, and `02_mlp_pool_a_vs_b_vs_lgbm.png`.

### Results (50k 5-Fold OOF)
- **MLP Pool (a) [122 feat]:** `amex_metric = 0.77120` | `roc_auc = 0.95564` | `gap = 0.01834`
- **MLP Pool (b) [965 feat]:** `amex_metric = 0.77427` | `roc_auc = 0.95648` | `gap = 0.02041`
- **LightGBM v4 [122 feat]:** `amex_metric = 0.77570` | `roc_auc = 0.95802` | `gap = 0.11023`
- **Decision:** Pool (b) improved MLP by `+0.00307` Amex with minimal gap increase (`0.02041`), landing within `-0.00143` of LightGBM v4 before any Optuna tuning. Selected **Pool (b)** for the NN going forward (also comparing both in Step 5 ensemble if useful).

## [NN Step 4] - 2026-12-22 (`exp/nn-step-4-oof`)
### Added
- `src/train.py`: optional `folds` parameter in `train_lgbm_cv` to guarantee identical fold assignments across `.venv` and `.venv-nn`.
- `experiments/neural_network/04_save_lgbm_v4_oof.py`: generated `outputs/nn/lgbm_v4_oof.npz` strictly aligned on `customer_ID`, `folds`, and `target` with `mlp_b_oof.npz` (`LightGBM v4 OOF: amex_metric = 0.77687, roc_auc = 0.95800`).

## [NN Step 5] - 2026-12-22 (`exp/nn-step-5-ensemble`)
### Added
- `experiments/neural_network/05_ensemble_analysis.py`: nested-CV ensemble evaluation (simple 50/50 average, weighted average, logistic regression stacking on probabilities and log-odds) and 4-panel visual diagnostic (`outputs/nn/03_ensemble_visual_analysis.png`).

### Results (50k 5-Fold Aligned OOF)
- **Correlation:** Pearson `0.97708`, Spearman `0.94754`.
- **LightGBM v4 (alone):** `0.77688` Amex | `0.95800` AUC
- **MLP Pool (b) (alone):** `0.77427` Amex | `0.95648` AUC
- **Simple Average (50/50):** **`0.78141` Amex (`+0.00453` gain)** | `0.95879` AUC (`D@4%` jumped `0.63775 → 0.64525`)
- **Weighted Average (Nested CV, `w~0.53`):** `0.77935` Amex | `0.95878` AUC
- **Logistic Stacking [prob / logit] (Nested CV):** `0.78088` / `0.77937` Amex | `0.95845` / **`0.95883`** AUC (`beta_lgb=0.671, beta_mlp=0.326` on log-odds).

## [NN Step 6] - 2026-12-22 (`exp/nn-step-6-kaggle`)
### Added
- `experiments/neural_network/kernel-metadata.json`: Kaggle kernel config `vitorgoncalves/amex-credit-risk-nn-ensemble` with `enable_gpu: true`.
- `experiments/neural_network/notebook.ipynb`: self-contained Kaggle GPU notebook building Pool (b) + V4 LightGBM features in Polars, running 12-trial Optuna for `TabularMLP` on full 459k data, training 5-fold MLP (3 seeds/fold) + 5-fold LightGBM v4 on identical folds, and exporting `submission_nn.csv`, `submission_ensemble_logreg.csv`, and `submission.csv` (50/50 ensemble).
- Verified locally with `sample_50k` smoke test (`Pool (b) + V4 LGBM` matrix build passed).

## [GRU Step 0] - 2026-12-22 (`exp/gru-step-0-setup`)
### Added
- `src/gru_data.py`: chronological month-over-month delta builder (`build_sequence_dataframe`), left-padded 3D sequence packer (`pack_left_padded_sequences`), and `SequenceDataset`.
- `src/gru_model.py`: `BiGRUClassifier` (2-layer Bidirectional GRU with categorical embeddings and masked `[h_last, mean_pool, max_pool]` pooling).
- `tests/test_gru.py`: unit tests verifying left-padding alignment, delta calculation, and BiGRU forward pass.

## [GRU Step 1] - 2026-12-22 (`exp/gru-step-1-preproc`)
### Added
- `src/gru_preproc.py`: fold-safe `SequencePreprocessor` fitting strictly on valid (`mask=True`) training steps and zeroing padded positions (`~mask`) after scaling.
- `tests/test_gru_preproc.py`: anti-leakage and padding-zero verification (`9 passed`).
- `experiments/gru/01_gru_preproc_diagnostic.py`: 50k sequence diagnostic (`x_num=(50000, 13, 237)`, `x_cat=(50000, 13, 11)`, `615.5 MB` RAM, packed in `3.59s`).

### Decisions (Data-Gated Resolution)
- **Scaling:** `QuantileTransformer(output_distribution="normal")` (`34.09s` per 40k fold) chosen over `zscore` (`13.11s`) due to extreme raw/delta skewness (`|skew|` median `3.25`, `p90 = 50.62`, `max = 482.36`).
- **Missing flags:** Keep `add_missing_flags=False` to keep 3D tensor RAM lean (`237` channels vs `362`).

## [GRU Step 2] - 2026-12-22 (`exp/gru-step-2-baseline`)
### Added
- `src/gru_train.py`: 5-fold `StratifiedGroupKFold` PyTorch training loop for `BiGRUClassifier` with fold-safe `SequencePreprocessor`, `AdamW`, gradient clipping (`1.0`), `ReduceLROnPlateau`, and early stopping.
- `experiments/gru/02_gru_baseline.py`: 50k baseline BiGRU run (1 seed, aligned to `lgbm_v4_oof.npz` folds), saving `outputs/gru/gru_oof.npz`, `gru_fold_metrics.csv`, and `01_gru_training_curves.png`.

### Results & Calibration Finding
- **Mean across 5 folds:** `val_amex = 0.77459` (`Fold 0: 0.78096`, `Fold 1: 0.76427`, `Fold 2: 0.76078`, `Fold 3: 0.77897`, `Fold 4: 0.78797`), `mean_train_amex = 0.79195`.
- **OOF Calibration Note:** Raw pooled OOF (`0.75992`) suffered from probability scale shift across folds stopping at different epochs (`4–7`); per-fold rank normalization recovers **`0.77396` Amex / `0.95647` AUC** (per-fold z-logit: `0.77358`).
- **Trigger check vs LightGBM v4 (`0.77688`):** Difference is `-0.00292` (well within the `0.01` threshold) — **PASS**.

## [GRU Step 4] - 2026-12-22 (`exp/gru-step-4-ensemble`)
### Added
- `experiments/gru/04_gru_ensemble_analysis.py`: nested-CV ensemble analysis (BiGRU + LightGBM v4) with per-fold logit calibration and 4-panel visual diagnostics (`outputs/gru/02_gru_lgbm_ensemble_visual.png`).

### Results (50k 5-Fold Aligned OOF)
- **Correlation (LGBM vs Calibrated BiGRU):** Pearson `0.91595`, Spearman `0.95949`.
- **LightGBM v4 (alone):** `0.77688` Amex | `0.95800` AUC
- **BiGRU (fold-calibrated, 1 seed):** `0.77358` Amex | `0.95586` AUC
- **Simple Average (50/50):** `0.77956` Amex | `0.95872` AUC
- **Logistic Stacking `[logit]` (Nested CV):** **`0.78135` Amex (`+0.00448` gain)** | `0.91807` Gini | **`0.95904` AUC** (`beta_lgb=0.619, beta_gru=1.264`).

## [GRU Step 5] - 2026-12-22 (`exp/gru-step-5-kaggle`)
### Added
- `experiments/gru/kernel-metadata.json`: Kaggle GPU kernel config `vitorgoncalves/amex-credit-risk-gru-ensemble` (`enable_gpu: true`).
- `experiments/gru/notebook.ipynb`: self-contained memory-safe Kaggle GPU notebook using disk-backed `np.memmap` for 13-month sequences, 10-trial Optuna on Fold 0, 5-fold BiGRU (3 seeds/fold) + 5-fold LightGBM v4, chunked `test` inference (`200k` customers/chunk), and Logistic Stacking `[logit]` ensemble exporting `submission_gru.csv`, `submission_ensemble_50_50.csv`, and `submission.csv`.
- Verified locally with `sample_50k` smoke test (`seq=(50000, 13, 237)` memmap, `lgb=(50000, 122)`, forward pass passed).
