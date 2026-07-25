"""Dataset loading and validation.

The pipeline is dataset-agnostic: point it at any CSV with a target column, or
use the bundled scikit-learn dataset for a reproducible demo that needs no
download.
"""
from __future__ import annotations
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_demo_dataset() -> pd.DataFrame:
    """Breast Cancer Wisconsin - a real, mildly imbalanced binary problem
    (~37% positive) that ships with scikit-learn, so results are reproducible
    offline and by anyone who clones the repo."""
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    # sklearn encodes 0 = malignant. Flip so 1 = malignant = the class we care
    # about detecting; "positive class = the rare, costly event" is the
    # convention the rest of the pipeline assumes.
    df["target"] = 1 - df["target"]
    return df


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{path} contains no rows")
    return df


def validate_dataset(df: pd.DataFrame, target_column: str) -> None:
    """Fail loudly and early on the mistakes that silently ruin a model."""
    if target_column not in df.columns:
        raise ValueError(f"target column '{target_column}' not found in dataframe")

    n_classes = df[target_column].nunique(dropna=True)
    if n_classes < 2:
        raise ValueError("target column must contain at least two classes")
    if n_classes > 2:
        raise ValueError("this pipeline handles binary classification only")

    if df[target_column].isna().any():
        raise ValueError("target column contains missing values")

    if len(df) < 50:
        raise ValueError("dataset too small to train and evaluate meaningfully")


def split_features_target(
    df: pd.DataFrame, target_column: str
) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[target_column])
    y = df[target_column].astype(int)
    return X, y


def class_balance(y) -> dict:
    counts = pd.Series(y).value_counts().to_dict()
    total = sum(counts.values())
    return {
        "n_samples": int(total),
        "n_positive": int(counts.get(1, 0)),
        "n_negative": int(counts.get(0, 0)),
        "positive_rate": round(counts.get(1, 0) / total, 4) if total else 0.0,
    }
