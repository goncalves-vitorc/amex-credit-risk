"""Unit tests verifying leak-free preprocessing and unseen category handling."""

import numpy as np
import pandas as pd

from src.nn_preproc import TabularPreprocessor


def test_preprocessor_no_val_leakage_and_unseen_cats() -> None:
    df_train = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, np.nan, 5.0, 6.0],
            "f2": [10.0, 20.0, 30.0, 40.0, 50.0, np.inf],
            "cat": [1.0, 2.0, 1.0, np.nan, 2.0, 1.0],
        }
    )
    df_val_mild = pd.DataFrame(
        {
            "f1": [2.0, 3.0],
            "f2": [20.0, 30.0],
            "cat": [1.0, 2.0],
        }
    )
    df_val_extreme = pd.DataFrame(
        {
            "f1": [1e7, -1e7],
            "f2": [np.nan, 1e9],
            "cat": [999.0, np.nan],
        }
    )

    prep1 = TabularPreprocessor(["f1", "f2"], ["cat"], scale_method="zscore")
    prep1.fit(df_train)
    x_num_trn1, _ = prep1.transform(df_train)

    prep2 = TabularPreprocessor(["f1", "f2"], ["cat"], scale_method="zscore")
    prep2.fit(df_train)
    x_num_val_ext, x_cat_val_ext = prep2.transform(df_val_extreme)
    x_num_val_mild, _ = prep1.transform(df_val_mild)

    # Fitted train stats must be unaffected by validation data
    np.testing.assert_allclose(prep1.medians_, prep2.medians_)
    np.testing.assert_allclose(x_num_trn1, prep2.transform(df_train)[0])
    assert np.isfinite(x_num_val_ext).all()
    assert np.isfinite(x_num_val_mild).all()
    # Unseen category (999.0) and NaN must both map to index 0 (UNK)
    assert (x_cat_val_ext[:, 0] == 0).all()
    # Both f1 and f2 had non-finite values in train -> 2 missing flags added
    assert prep1.num_output_dim == 4
