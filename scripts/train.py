"""CLI entry point for training.

    python -m scripts.train                       # demo dataset
    python -m scripts.train --csv data/my.csv     # your own data
"""
from __future__ import annotations
import argparse

from ml.config import Config
from ml.data import load_csv, load_demo_dataset
from ml.train import train


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the tabular classifier")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--csv", default=None, help="CSV path; omit to use the demo dataset")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI")
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    df = load_csv(args.csv) if args.csv else load_demo_dataset()
    print(f"training on {len(df)} rows x {df.shape[1] - 1} features")

    best = train(df, config, tracking_uri=args.tracking_uri)

    print("\ntest-set metrics for the selected model:")
    for k, v in best.test_metrics.items():
        print(f"  {k:>10}: {v:.4f}")
    print(f"  {'threshold':>10}: {best.threshold:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
