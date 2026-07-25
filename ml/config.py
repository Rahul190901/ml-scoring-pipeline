"""Load and validate training configuration."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import yaml


@dataclass
class SplitConfig:
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True


@dataclass
class TrainingConfig:
    cv_folds: int = 5
    scoring: str = "average_precision"
    handle_imbalance: bool = True
    random_state: int = 42


@dataclass
class RegistryConfig:
    model_name: str = "risk-classifier"
    promote_if_better: bool = True


@dataclass
class Config:
    experiment_name: str = "tabular-risk-classifier"
    target_column: str = "target"
    positive_label: int = 1
    split: SplitConfig = field(default_factory=SplitConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    registry: RegistryConfig = field(default_factory=RegistryConfig)
    models: List[str] = field(default_factory=lambda: ["logistic_regression", "random_forest"])

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(
            experiment_name=raw.get("experiment_name", "tabular-risk-classifier"),
            target_column=raw.get("target_column", "target"),
            positive_label=raw.get("positive_label", 1),
            split=SplitConfig(**raw.get("split", {})),
            training=TrainingConfig(**raw.get("training", {})),
            registry=RegistryConfig(**raw.get("registry", {})),
            models=raw.get("models", ["logistic_regression", "random_forest"]),
        )

    def validate(self) -> None:
        if not 0 < self.split.test_size < 1:
            raise ValueError("split.test_size must be between 0 and 1")
        if self.training.cv_folds < 2:
            raise ValueError("training.cv_folds must be at least 2")
        if not self.models:
            raise ValueError("at least one model must be configured")
