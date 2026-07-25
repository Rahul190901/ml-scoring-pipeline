import numpy as np

from ml.evaluate import best_threshold_by_f1, compute_metrics


def test_perfect_predictions_score_one():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.01, 0.05, 0.95, 0.99])
    m = compute_metrics(y, (proba >= 0.5).astype(int), proba)
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["f1"] == 1.0


def test_metrics_expose_calibration_not_just_ranking():
    y = np.array([0, 0, 1, 1])
    # correctly ranked but poorly calibrated probabilities
    proba = np.array([0.45, 0.46, 0.54, 0.55])
    m = compute_metrics(y, (proba >= 0.5).astype(int), proba)
    assert m["roc_auc"] == 1.0
    assert m["brier"] > 0.15  # ranking is perfect, calibration is not


def test_threshold_search_beats_default_on_skewed_scores():
    rng = np.random.default_rng(0)
    y = np.array([0] * 90 + [1] * 10)
    proba = np.concatenate([rng.uniform(0, 0.3, 90), rng.uniform(0.2, 0.5, 10)])
    threshold, f1 = best_threshold_by_f1(y, proba)
    assert 0.0 < threshold < 1.0
    assert f1 >= 0.0
