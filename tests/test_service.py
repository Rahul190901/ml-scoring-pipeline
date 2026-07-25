"""Service tests.

These use a directly-injected model rather than the MLflow registry so the API
contract can be tested without needing a trained model on disk.
"""
import warnings

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml.data import load_demo_dataset, split_features_target
from ml.features import build_preprocessor
from service.main import app, holder

warnings.filterwarnings("ignore")


def _fit_small_model() -> Pipeline:
    df = load_demo_dataset().head(200)
    X, y = split_features_target(df, "target")
    pipe = Pipeline(
        [("preprocess", build_preprocessor(X)), ("model", LogisticRegression(max_iter=1000))]
    )
    return pipe.fit(X, y)


def test_predict_requires_a_loaded_model():
    holder.model, holder.source = None, None
    with TestClient(app) as client:
        assert client.post("/predict", json={"records": [{"a": 1}]}).status_code == 503


def test_predict_returns_probability_and_label():
    holder.model, holder.source = _fit_small_model(), "test-fixture"
    records = load_demo_dataset().drop(columns=["target"]).head(3).to_dict(orient="records")

    with TestClient(app) as client:
        resp = client.post("/predict", json={"records": records, "threshold": 0.5})
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["predictions"]) == 3
        for p in body["predictions"]:
            assert 0.0 <= p["probability"] <= 1.0
            assert p["prediction"] in (0, 1)
        assert body["threshold_used"] == 0.5


def test_threshold_changes_the_label_not_the_probability():
    holder.model, holder.source = _fit_small_model(), "test-fixture"
    records = load_demo_dataset().drop(columns=["target"]).head(5).to_dict(orient="records")

    with TestClient(app) as client:
        low = client.post("/predict", json={"records": records, "threshold": 0.01}).json()
        high = client.post("/predict", json={"records": records, "threshold": 0.99}).json()

    probs_low = [p["probability"] for p in low["predictions"]]
    probs_high = [p["probability"] for p in high["predictions"]]
    assert probs_low == probs_high  # same model, same scores
    assert sum(p["prediction"] for p in low["predictions"]) >= sum(
        p["prediction"] for p in high["predictions"]
    )


def test_empty_records_rejected():
    holder.model, holder.source = _fit_small_model(), "test-fixture"
    with TestClient(app) as client:
        assert client.post("/predict", json={"records": []}).status_code == 400


def test_malformed_records_return_400_not_500():
    holder.model, holder.source = _fit_small_model(), "test-fixture"
    with TestClient(app) as client:
        resp = client.post("/predict", json={"records": [{"totally": "wrong"}]})
        assert resp.status_code == 400
