"""Unit tests verifying leak-free sequence preprocessing and left-padding zeroing."""

import numpy as np

from src.gru_preproc import SequencePreprocessor


def test_sequence_preprocessor_no_leakage_and_padding_zeros() -> None:
    x_num_trn = np.array(
        [
            [[0.0, 0.0], [1.0, 10.0], [2.0, np.nan]],
            [[3.0, 30.0], [4.0, 40.0], [5.0, 50.0]],
        ],
        dtype=np.float32,
    )
    x_cat_trn = np.array(
        [
            [[np.nan], [1.0], [2.0]],
            [[1.0], [2.0], [1.0]],
        ],
        dtype=np.float32,
    )
    mask_trn = np.array([[False, True, True], [True, True, True]], dtype=bool)

    x_num_val_ext = np.array([[[0.0, 0.0], [1e7, -1e7], [np.inf, np.nan]]], dtype=np.float32)
    x_cat_val_ext = np.array([[[np.nan], [999.0], [1.0]]], dtype=np.float32)
    mask_val = np.array([[False, True, True]], dtype=bool)

    prep1 = SequencePreprocessor(scale_method="zscore", add_missing_flags=True)
    trn_num1, _ = prep1.fit_transform(x_num_trn, x_cat_trn, mask_trn)

    prep2 = SequencePreprocessor(scale_method="zscore", add_missing_flags=True)
    prep2.fit(x_num_trn, x_cat_trn, mask_trn)
    val_num, val_cat = prep2.transform(x_num_val_ext, x_cat_val_ext, mask_val)

    np.testing.assert_allclose(prep1.medians_, prep2.medians_)
    # Padded step (slot 0 of sample 0) must stay exact 0.0
    assert np.all(trn_num1[0, 0, :] == 0.0)
    assert np.all(val_num[0, 0, :] == 0.0)
    assert val_cat[0, 0, 0] == 0
    # Unseen category 999.0 maps to 0 (UNK)
    assert val_cat[0, 1, 0] == 0
    assert val_cat[0, 2, 0] > 0
    assert np.isfinite(val_num).all()
