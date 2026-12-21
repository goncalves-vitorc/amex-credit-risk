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
