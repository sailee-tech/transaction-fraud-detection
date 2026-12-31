"""Same method on the public ULB credit card dataset (download creditcard.csv from Kaggle).
Run: python -m fraud.benchmark_real creditcard.csv"""
import json
import sys

import pandas as pd

from .train import fit_and_evaluate


def benchmark(path):
    df = pd.read_csv(path).sort_values("Time")
    features = [c for c in df.columns if c not in ("Time", "Class")]
    return fit_and_evaluate(df, features, "Class", features, [])[0]


if __name__ == "__main__":
    print(json.dumps(benchmark(sys.argv[1]), indent=2))
