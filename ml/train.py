"""Training orchestration with MLflow tracking.

Each candidate model is trained as a nested MLflow run so runs stay comparable
in the UI, and the winner is logged to the parent run and optionally promoted
to the model registry.
"""
from __future__ import annotations
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .config import Config
from .data import class_balance, split_features_target, validate_dataset
from .evaluate import (
    best_threshold_by_f1,
    compute_metrics,
    save_confusion_matrix,
    save_pr_curve,
)
from .features import build_preprocessor
from .models import build_model


@dataclass
class RunResult:
    model_name: str
    cv_score: float
    cv_std: float
    test_metrics: Dict[str, float]
    threshold: float


def _log_model_compat(pipeline: Pipeline, artifact_name: str, registered_name: Optional[str] = None):
    """Log a fitted pipeline, tolerating API differences across MLflow versions.

    Two compatibility points:
    * MLflow 3 renamed `artifact_path` to `name`.
    * MLflow 3 defaults to skops serialisation, which refuses to serialise
      numpy dtypes inside a ColumnTransformer. Cloudpickle handles the whole
      sklearn Pipeline, so it is pinned explicitly rather than left to default.
    """
    kwargs = {
        "sk_model": pipeline,
        "serialization_format": mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    }
    if registered_name:
        kwargs["registered_model_name"] = registered_name
    try:
        return mlflow.sklearn.log_model(name=artifact_name, **kwargs)
    except TypeError:
        return mlflow.sklearn.log_model(artifact_path=artifact_name, **kwargs)


def train(df: pd.DataFrame, config: Config, tracking_uri: Optional[str] = None) -> RunResult:
    config.validate()
    validate_dataset(df, config.target_column)

    # Default to a local SQLite backend rather than the ./mlruns file store:
    # MLflow has put the file store into maintenance mode, and the model
    # registry requires a database backend anyway.
    mlflow.set_tracking_uri(
        tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
    )
    mlflow.set_experiment(config.experiment_name)

    X, y = split_features_target(df, config.target_column)
    balance = class_balance(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.split.test_size,
        random_state=config.split.random_state,
        stratify=y if config.split.stratify else None,
    )

    results: List[RunResult] = []
    fitted: Dict[str, Pipeline] = {}

    with mlflow.start_run(run_name="model-selection") as parent:
        mlflow.log_params(
            {
                "n_features": X.shape[1],
                "cv_folds": config.training.cv_folds,
                "cv_scoring": config.training.scoring,
                "handle_imbalance": config.training.handle_imbalance,
                "test_size": config.split.test_size,
            }
        )
        mlflow.log_metrics({f"data_{k}": v for k, v in balance.items()})

        cv = StratifiedKFold(
            n_splits=config.training.cv_folds,
            shuffle=True,
            random_state=config.training.random_state,
        )

        for name in config.models:
            with mlflow.start_run(run_name=name, nested=True):
                pipeline = Pipeline(
                    [
                        ("preprocess", build_preprocessor(X_train)),
                        ("model", build_model(name, config.training.handle_imbalance,
                                              config.training.random_state)),
                    ]
                )

                # Cross-validate on the training split only; the test split stays
                # untouched until the winner is chosen.
                scores = cross_val_score(
                    pipeline, X_train, y_train, cv=cv,
                    scoring=config.training.scoring, n_jobs=-1
                )

                pipeline.fit(X_train, y_train)
                proba = pipeline.predict_proba(X_test)[:, 1]
                threshold, _ = best_threshold_by_f1(y_test, proba)
                preds = (proba >= threshold).astype(int)
                metrics = compute_metrics(y_test, preds, proba)

                mlflow.log_params({"model_type": name, "decision_threshold": round(threshold, 4)})
                mlflow.log_metrics(
                    {"cv_mean": float(scores.mean()), "cv_std": float(scores.std()), **metrics}
                )

                with tempfile.TemporaryDirectory() as tmp:
                    mlflow.log_artifact(save_confusion_matrix(y_test, preds, Path(tmp) / "confusion_matrix.png"))
                    mlflow.log_artifact(save_pr_curve(y_test, proba, Path(tmp) / "pr_curve.png"))

                _log_model_compat(pipeline, f"model-{name}")

                results.append(RunResult(name, float(scores.mean()), float(scores.std()), metrics, threshold))
                fitted[name] = pipeline

        # Select on cross-validated score, not test score, to avoid choosing a
        # model because it happened to suit this particular test split.
        best = max(results, key=lambda r: r.cv_score)
        mlflow.log_params({"best_model": best.model_name})
        mlflow.log_metrics({f"best_{k}": v for k, v in best.test_metrics.items()})
        mlflow.log_metric("best_cv_mean", best.cv_score)

        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "results.json"
            summary.write_text(json.dumps([asdict(r) for r in results], indent=2))
            mlflow.log_artifact(str(summary))

        registered = config.registry.model_name if config.registry.promote_if_better else None
        _log_model_compat(fitted[best.model_name], "model", registered_name=registered)

        print(f"\nbest model: {best.model_name}  (cv {config.training.scoring} = {best.cv_score:.4f})")
        print(f"parent run id: {parent.info.run_id}")

    return best
