import pandas as pd
import pytest

from ml.data import class_balance, load_demo_dataset, split_features_target, validate_dataset


def test_demo_dataset_is_binary_and_labelled():
    df = load_demo_dataset()
    assert "target" in df.columns
    assert set(df["target"].unique()) == {0, 1}
    assert len(df) > 500


def test_positive_class_is_the_minority():
    # the pipeline assumes 1 = the rarer, costly event
    balance = class_balance(load_demo_dataset()["target"])
    assert balance["positive_rate"] < 0.5


def test_validate_rejects_missing_target():
    with pytest.raises(ValueError, match="not found"):
        validate_dataset(pd.DataFrame({"a": [1, 2, 3]}), "target")


def test_validate_rejects_single_class():
    df = pd.DataFrame({"a": range(60), "target": [1] * 60})
    with pytest.raises(ValueError, match="at least two classes"):
        validate_dataset(df, "target")


def test_validate_rejects_nan_target():
    df = pd.DataFrame({"a": range(60), "target": [1, 0] * 29 + [None, 1]})
    with pytest.raises(ValueError):
        validate_dataset(df, "target")


def test_split_features_target_removes_target_column():
    X, y = split_features_target(load_demo_dataset(), "target")
    assert "target" not in X.columns
    assert len(X) == len(y)
