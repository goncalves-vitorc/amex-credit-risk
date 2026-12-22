"""Leak-free 3D sequence preprocessing fitted strictly on valid training statements."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from src.config import RANDOM_SEED


class SequencePreprocessor:
    """Fold-safe preprocessor for (N, T, F) continuous and categorical sequence tensors.

    Statistics are fitted strictly on valid (mask=True) steps of training customers.
    Padded steps (mask=False) are zeroed out after scaling (0 for continuous, 0=PAD for categorical).
    """

    def __init__(
        self,
        scale_method: str = "zscore",
        add_missing_flags: bool = False,
        clip_quantiles: tuple[float, float] = (0.005, 0.995),
        seed: int = RANDOM_SEED,
    ) -> None:
        if scale_method not in {"zscore", "quantile"}:
            raise ValueError("scale_method must be 'zscore' or 'quantile'")
        self.scale_method = scale_method
        self.add_missing_flags = add_missing_flags
        self.clip_quantiles = clip_quantiles
        self.seed = seed

        self.medians_: np.ndarray | None = None
        self.clip_low_: np.ndarray | None = None
        self.clip_high_: np.ndarray | None = None
        self.missing_flag_cols_: list[int] = []
        self.scaler_: StandardScaler | QuantileTransformer | None = None
        self.cat_maps_: list[dict[float, int]] = []
        self.cat_cardinalities: list[int] = []
        self.num_output_dim: int = 0

    def fit(
        self,
        x_num_trn: np.ndarray,
        x_cat_trn: np.ndarray,
        mask_trn: np.ndarray,
    ) -> SequencePreprocessor:
        """Fit statistics strictly on valid (mask_trn=True) training rows."""
        valid_num = x_num_trn[mask_trn].astype(np.float32, copy=True)
        valid_num[~np.isfinite(valid_num)] = np.nan

        self.medians_ = np.nanmedian(valid_num, axis=0).astype(np.float32)
        self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_).astype(np.float32)

        if self.add_missing_flags:
            self.missing_flag_cols_ = np.where(np.isnan(valid_num).any(axis=0))[0].tolist()
        else:
            self.missing_flag_cols_ = []

        filled = np.where(np.isnan(valid_num), self.medians_[None, :], valid_num)
        low_q, high_q = self.clip_quantiles
        self.clip_low_ = np.nanpercentile(filled, low_q * 100.0, axis=0).astype(np.float32)
        self.clip_high_ = np.nanpercentile(filled, high_q * 100.0, axis=0).astype(np.float32)
        clipped = np.clip(filled, self.clip_low_[None, :], self.clip_high_[None, :])

        if self.scale_method == "zscore":
            self.scaler_ = StandardScaler()
            self.scaler_.fit(clipped)
        else:
            rng = np.random.default_rng(self.seed)
            sub_idx = rng.choice(len(clipped), size=min(50_000, len(clipped)), replace=False)
            self.scaler_ = QuantileTransformer(
                n_quantiles=min(1000, len(sub_idx)),
                output_distribution="normal",
                random_state=self.seed,
            )
            self.scaler_.fit(clipped[sub_idx])

        self.num_output_dim = x_num_trn.shape[2] + len(self.missing_flag_cols_)

        self.cat_maps_ = []
        self.cat_cardinalities = []
        if x_cat_trn.shape[2] > 0:
            valid_cat = x_cat_trn[mask_trn]
            for c_idx in range(valid_cat.shape[1]):
                col_vals = valid_cat[:, c_idx]
                uniq = np.unique(col_vals[~np.isnan(col_vals)]).tolist()
                mapping = {float(v): i + 1 for i, v in enumerate(sorted(uniq))}
                self.cat_maps_.append(mapping)
                self.cat_cardinalities.append(len(mapping) + 1)  # 0 = PAD / UNK

        return self

    def transform(
        self,
        x_num: np.ndarray,
        x_cat: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform 3D sequence tensors and zero out padded positions (~mask)."""
        if self.medians_ is None or self.scaler_ is None:
            raise RuntimeError("SequencePreprocessor must be fitted before transform()")

        n, t, f_num = x_num.shape
        out_num = np.zeros((n, t, self.num_output_dim), dtype=np.float32)

        valid_num = x_num[mask].astype(np.float32, copy=True)
        valid_num[~np.isfinite(valid_num)] = np.nan
        flags = (
            np.isnan(valid_num[:, self.missing_flag_cols_]).astype(np.float32)
            if self.missing_flag_cols_
            else np.empty((len(valid_num), 0), dtype=np.float32)
        )
        filled = np.where(np.isnan(valid_num), self.medians_[None, :], valid_num)
        clipped = np.clip(filled, self.clip_low_[None, :], self.clip_high_[None, :])
        scaled = self.scaler_.transform(clipped).astype(np.float32)
        out_num[mask] = np.hstack([scaled, flags]).astype(np.float32)

        f_cat = x_cat.shape[2]
        out_cat = np.zeros((n, t, f_cat), dtype=np.int64)
        if f_cat > 0:
            valid_cat = x_cat[mask]
            mapped_cat = np.zeros_like(valid_cat, dtype=np.int64)
            for c_idx, mapping in enumerate(self.cat_maps_):
                col_v = valid_cat[:, c_idx]
                for val, code in mapping.items():
                    mapped_cat[col_v == val, c_idx] = code
            out_cat[mask] = mapped_cat

        return out_num, out_cat

    def fit_transform(
        self,
        x_num_trn: np.ndarray,
        x_cat_trn: np.ndarray,
        mask_trn: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.fit(x_num_trn, x_cat_trn, mask_trn).transform(x_num_trn, x_cat_trn, mask_trn)
