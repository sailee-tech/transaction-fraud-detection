"""Writes sample transactions and predictions: python -m fraud.export_samples"""
import json
from pathlib import Path

import joblib
import pandas as pd

from .data import FEATURES, generate
from .train import train

out = Path("sample_data")
out.mkdir(exist_ok=True)
if not Path("artifacts/model.joblib").exists():
    train()
df = generate()
test = df.iloc[int(len(df) * 0.8):]
sample = test[test.is_fraud == 1].head(25)
sample = pd.concat([test[test.is_fraud == 0].head(175), sample]).sort_index()
bundle = joblib.load("artifacts/model.joblib")
scores = bundle["model"].predict_proba(sample[FEATURES])[:, 1]
sample = sample.assign(fraud_score=scores.round(4),
                       decision=["REVIEW" if s >= bundle["threshold"] else "APPROVE" for s in scores])
sample.to_csv(out / "scored_transactions.csv", index=False)
(out / "example_request.json").write_text(json.dumps(
    json.loads(sample[sample.is_fraud == 1][FEATURES].head(1).to_json(orient="records"))[0], indent=2))
