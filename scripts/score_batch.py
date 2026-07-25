"""Batch scoring: read a CSV, write predictions to a CSV.

    python -m scripts.score_batch --input data/new.csv --output scored.csv
"""
from __future__ import annotations
import argparse
import os

import mlflow
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description="Score a CSV with the registered model")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-uri", default=os.getenv("MODEL_URI", "models:/risk-classifier/latest"))
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    model = mlflow.sklearn.load_model(args.model_uri)
    frame = pd.read_csv(args.input)

    proba = model.predict_proba(frame)[:, 1]
    frame["probability"] = proba
    frame["prediction"] = (proba >= args.threshold).astype(int)
    frame.to_csv(args.output, index=False)

    print(f"scored {len(frame)} rows -> {args.output}")
    print(f"flagged positive: {int(frame['prediction'].sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
