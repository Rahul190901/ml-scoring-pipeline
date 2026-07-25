"""Preprocessing pipeline.

Everything lives inside a scikit-learn Pipeline rather than being applied to
the dataframe up front. That matters: it means imputation and scaling are
fitted on the training fold only, so cross-validation scores are not inflated
by information leaking from the validation fold.
"""
from __future__ import annotations
from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_column_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric, categorical = split_column_types(X)

    numeric_pipe = Pipeline(
        [
            # median rather than mean: robust to the skewed distributions and
            # outliers common in real tabular data
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            # ignore unseen categories at inference instead of crashing
            ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)),
        ]
    )

    transformers = []
    if numeric:
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        transformers.append(("categorical", categorical_pipe, categorical))

    if not transformers:
        raise ValueError("no usable feature columns found")

    return ColumnTransformer(transformers=transformers, remainder="drop")
