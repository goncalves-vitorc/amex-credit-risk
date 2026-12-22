"""Leak-free tabular preprocessing (fit per fold) and Mutual Information diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from src.config import RANDOM_SEED


class TabularPreprocessor:
    """Fold-safe preprocessor for continuous and categorical tabular features.

    All statistics (medians, clip bounds, scalers, category vocabularies) are
    fitted strictly on the training split to prevent validation leakage.
    """

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str] | None = None,
        scale_method: str = "quantile",
        add_missing_flags: bool = True,
        clip_quantiles: tuple[float, float] = (0.005, 0.995),
        seed: int = RANDOM_SEED,
    ) -> None:
        if scale_method not in {"zscore", "quantile"}:
            raise ValueError("scale_method must be 'zscore' or 'quantile'")
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols or [])
        self.scale_method = scale_method
        self.add_missing_flags = add_missing_flags
        self.clip_quantiles = clip_quantiles
        self.seed = seed

        self.medians_: np.ndarray | None = None
        self.clip_low_: np.ndarray | None = None
        self.clip_high_: np.ndarray | None = None
        self.missing_flag_cols_: list[int] = []
        self.scaler_: StandardScaler | QuantileTransformer | None = None
        self.cat_maps_: list[dict[float | str, int]] = []
        self.cat_cardinalities: list[int] = []
        self.num_output_dim: int = 0

    def _clean_numeric(self, df: pd.DataFrame) -> np.ndarray:
        arr = df[self.num_cols].to_numpy(dtype=np.float32, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        return arr

    def fit(self, df_train: pd.DataFrame) -> TabularPreprocessor:
        """Fit medians, clip bounds, scaler, and categorical vocabularies on df_train only."""
        arr = self._clean_numeric(df_train)
        self.medians_ = np.nanmedian(arr, axis=0).astype(np.float32)
        self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_).astype(np.float32)

        if self.add_missing_flags:
            has_nan = np.isnan(arr).any(axis=0)
            self.missing_flag_cols_ = np.where(has_nan)[0].tolist()
        else:
            self.missing_flag_cols_ = []

        filled = np.where(np.isnan(arr), self.medians_[None, :], arr)
        low_q, high_q = self.clip_quantiles
        self.clip_low_ = np.nanpercentile(filled, low_q * 100.0, axis=0).astype(np.float32)
        self.clip_high_ = np.nanpercentile(filled, high_q * 100.0, axis=0).astype(np.float32)
        clipped = np.clip(filled, self.clip_low_[None, :], self.clip_high_[None, :])

        if self.scale_method == "zscore":
            self.scaler_ = StandardScaler()
        else:
            self.scaler_ = QuantileTransformer(
                n_quantiles=min(1000, len(df_train)),
                output_distribution="normal",
                random_state=self.seed,
            )
        self.scaler_.fit(clipped)
        self.num_output_dim = len(self.num_cols) + len(self.missing_flag_cols_)

        self.cat_maps_ = []
        self.cat_cardinalities = []
        for col in self.cat_cols:
            vals = df_train[col].dropna().unique().tolist()
            mapping = {v: idx + 1 for idx, v in enumerate(sorted(vals, key=str))}
            self.cat_maps_.append(mapping)
            self.cat_cardinalities.append(len(mapping) + 1)  # 0 reserved for UNK/missing

        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Transform df using statistics fitted strictly on train."""
        if self.medians_ is None or self.scaler_ is None:
            raise RuntimeError("TabularPreprocessor must be fitted before transform()")

        arr = self._clean_numeric(df)
        missing_flags = (
            np.isnan(arr[:, self.missing_flag_cols_]).astype(np.float32)
            if self.missing_flag_cols_
            else np.empty((len(df), 0), dtype=np.float32)
        )

        filled = np.where(np.isnan(arr), self.medians_[None, :], arr)
        clipped = np.clip(filled, self.clip_low_[None, :], self.clip_high_[None, :])
        scaled = self.scaler_.transform(clipped).astype(np.float32)
        x_num = np.hstack([scaled, missing_flags]).astype(np.float32)

        if self.cat_cols:
            cat_cols_arr = []
            for col, mapping in zip(self.cat_cols, self.cat_maps_):
                mapped = df[col].map(lambda v, m=mapping: m.get(v, 0) if pd.notna(v) else 0)
                cat_cols_arr.append(mapped.to_numpy(dtype=np.int64))
            x_cat = np.column_stack(cat_cols_arr)
        else:
            x_cat = np.empty((len(df), 0), dtype=np.int64)

        return x_num, x_cat

    def fit_transform(self, df_train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.fit(df_train).transform(df_train)


def compute_mutual_information(
    df: pd.DataFrame,
    y: np.ndarray,
    feature_cols: list[str],
    max_rows: int = 15_000,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compute Mutual Information against target on a stratified subsample."""
    rng = np.random.default_rng(seed)
    if len(df) > max_rows:
        idx = rng.choice(len(df), size=max_rows, replace=False)
        sub_df = df.iloc[idx]
        sub_y = y[idx]
    else:
        sub_df = df
        sub_y = y

    arr = sub_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    medians = np.nanmedian(arr, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    arr = np.where(np.isnan(arr), medians[None, :], arr)

    mi_scores = mutual_info_classif(arr, sub_y, random_state=seed)
    return (
        pd.DataFrame({"feature": feature_cols, "mutual_info": mi_scores})
        .sort_values("mutual_info", ascending=False)
        .reset_index(drop=True)
    )
