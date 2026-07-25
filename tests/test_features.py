import numpy as np
import pandas as pd

from ml.features import build_preprocessor, split_column_types


def _mixed_frame():
    return pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
            "cat": ["a", "b", "a", None, "b", "a"],
        }
    )


def test_column_types_are_detected():
    numeric, categorical = split_column_types(_mixed_frame())
    assert numeric == ["num"]
    assert categorical == ["cat"]


def test_preprocessor_imputes_and_encodes():
    X = _mixed_frame()
    out = build_preprocessor(X).fit_transform(X)
    arr = out.toarray() if hasattr(out, "toarray") else out
    # no NaNs should survive imputation, and one-hot adds columns
    assert not np.isnan(arr).any()
    assert arr.shape[0] == len(X)
    assert arr.shape[1] >= 2


def test_unseen_category_does_not_crash_at_inference():
    X = _mixed_frame()
    pre = build_preprocessor(X).fit(X)
    unseen = pd.DataFrame({"num": [3.0], "cat": ["zzz_never_seen"]})
    assert pre.transform(unseen).shape[0] == 1
