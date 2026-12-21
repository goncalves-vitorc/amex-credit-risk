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
