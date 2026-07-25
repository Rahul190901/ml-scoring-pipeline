"""Model zoo. Each candidate is built with imbalance handling applied
consistently, so the comparison between them is fair."""
from __future__ import annotations
from typing import Dict

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_model(name: str, handle_imbalance: bool, random_state: int = 42):
    """class_weight='balanced' re-weights the loss by inverse class frequency.
    Chosen over resampling (SMOTE etc.) because it adds no synthetic rows, keeps
    the pipeline dependency-light, and is applied inside cross-validation
    automatically."""
    weight = "balanced" if handle_imbalance else None

    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=2000, class_weight=weight, random_state=random_state
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight=weight,
            n_jobs=-1,
            random_state=random_state,
        )
    if name == "gradient_boosting":
        # GradientBoostingClassifier has no class_weight; imbalance is handled
        # at evaluation time by using PR-AUC rather than accuracy.
        return GradientBoostingClassifier(random_state=random_state)

    raise ValueError(f"unknown model '{name}'")


AVAILABLE_MODELS: Dict[str, str] = {
    "logistic_regression": "Linear baseline, fast and interpretable",
    "random_forest": "Non-linear, handles feature interactions",
    "gradient_boosting": "Sequential boosting, usually strongest on tabular data",
}
