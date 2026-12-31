"""Time-series CV -> refit -> calibrate -> cost threshold -> one test evaluation.
Run: python -m fraud.train"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, average_precision_score,
                             brier_score_loss, confusion_matrix, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC, TARGET, generate
from .monitor import reference_profile

COST_MISSED_FRAUD, COST_FALSE_ALERT = 25, 1  # assumed business costs


def make(model, smote=False, numeric=NUMERIC, categorical=CATEGORICAL):
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)])
    steps = [("prep", prep)]
    if smote:  # applied during fit only
        steps.append(("smote", SMOTE(sampling_strategy=0.2, random_state=42)))
    return Pipeline(steps + [("model", model)])


def candidates(numeric=NUMERIC, categorical=CATEGORICAL):
    forest = lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=20,
                                            random_state=42, n_jobs=-1)
    boost = lambda: HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=200, max_leaf_nodes=15, min_samples_leaf=100,
        l2_regularization=1.0, early_stopping=False, random_state=42)
    cols = dict(numeric=numeric, categorical=categorical)
    return {
        "logistic": make(LogisticRegression(max_iter=2000), **cols),
        "logistic_smote": make(LogisticRegression(max_iter=2000), True, **cols),
        "random_forest": make(forest(), **cols),
        "random_forest_smote": make(forest(), True, **cols),
        "gradient_boosting": make(boost(), **cols),
        "gradient_boosting_smote": make(boost(), True, **cols),
    }


def best_threshold(y, p):
    grid = np.linspace(0.005, 0.5, 100)
    costs = [COST_MISSED_FRAUD * ((y == 1) & (p < t)).sum()
             + COST_FALSE_ALERT * ((y == 0) & (p >= t)).sum() for t in grid]
    return float(round(grid[int(np.argmin(costs))], 3))


def bootstrap_ci(y, p, n=200):
    rng = np.random.default_rng(0)
    scores = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum():
            scores.append(average_precision_score(y[i], p[i]))
    return [round(float(v), 4) for v in np.percentile(scores, [2.5, 97.5])]


def fit_and_evaluate(df, features, target, numeric, categorical):
    """df must be in time order. 65% develop, 15% calibrate, 20% test."""
    a, b = int(len(df) * 0.65), int(len(df) * 0.8)
    dev, cal, te = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    cv = {}
    for name, pipe in candidates(numeric, categorical).items():
        scores = []
        for i, j in TimeSeriesSplit(n_splits=3).split(dev):
            m = clone(pipe).fit(dev.iloc[i][features], dev.iloc[i][target])
            scores.append(average_precision_score(
                dev.iloc[j][target], m.predict_proba(dev.iloc[j][features])[:, 1]))
        cv[name] = {"mean": round(float(np.mean(scores)), 4), "std": round(float(np.std(scores)), 4)}
    best = max(cv, key=lambda k: cv[k]["mean"])

    base = candidates(numeric, categorical)[best].fit(dev[features], dev[target])
    model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
    model.fit(cal[features], cal[target])
    threshold = best_threshold(cal[target].to_numpy(), model.predict_proba(cal[features])[:, 1])

    y = te[target].to_numpy()
    p = model.predict_proba(te[features])[:, 1]
    pred = p >= threshold
    metrics = {
        "model": best, "threshold": threshold, "cv_pr_auc": cv,
        "test": {
            "rows": len(te), "fraud_cases": int(y.sum()),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "pr_auc_95ci": bootstrap_ci(y, p),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 5),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred)), 4),
            "confusion_matrix": confusion_matrix(y, pred).tolist(),
        },
    }
    return metrics, model, base, dev, (y, p, pred)


def train(n=60000, out="artifacts"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics, model, base, dev, (y, p, pred) = fit_and_evaluate(
        generate(n), FEATURES, TARGET, NUMERIC, CATEGORICAL)
    joblib.dump({"model": model, "base": base, "name": metrics["model"],
                 "threshold": metrics["threshold"],
                 "background": dev[FEATURES].sample(100, random_state=1),
                 "reference": reference_profile(dev)}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for file, plot in [("pr_curve", lambda: PrecisionRecallDisplay.from_predictions(y, p)),
                       ("calibration", lambda: CalibrationDisplay.from_predictions(y, p, n_bins=8, strategy="quantile")),
                       ("confusion_matrix", lambda: ConfusionMatrixDisplay.from_predictions(
                           y, pred, display_labels=["genuine", "fraud"]))]:
        plot()
        plt.savefig(out / f"{file}.png", dpi=120)
        plt.close("all")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
