from ml.config import Config
from ml.data import load_demo_dataset
from ml.train import train


def test_training_produces_a_usable_model(tmp_path):
    config = Config.from_yaml("config.yaml")
    # keep the test fast: two models, fewer folds
    config.models = ["logistic_regression", "random_forest"]
    config.training.cv_folds = 3
    config.registry.promote_if_better = False  # no registry in tests

    best = train(load_demo_dataset(), config, tracking_uri=f"sqlite:///{tmp_path}/mlflow.db")

    assert best.model_name in config.models
    # a real signal, not a coin flip
    assert best.test_metrics["roc_auc"] > 0.9
    assert best.test_metrics["pr_auc"] > 0.9
    assert 0.0 < best.threshold < 1.0


def test_config_validation_rejects_bad_values():
    config = Config()
    config.split.test_size = 1.5
    try:
        config.validate()
    except ValueError:
        return
    raise AssertionError("expected ValueError for invalid test_size")
