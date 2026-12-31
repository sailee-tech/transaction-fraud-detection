import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import create_app
from fraud.benchmark_real import benchmark
from fraud.data import generate
from fraud.monitor import drift, reference_profile

from .test_fraud import RISKY, trained  # noqa: F401  (fixture)


def test_drift_detects_a_shift():
    ref = reference_profile(generate(5000, seed=1))
    same, shifted = generate(5000, seed=2), generate(5000, seed=2)
    shifted["amount"] *= 5
    assert drift(same, ref)["amount"]["level"] == "stable"
    assert drift(shifted, ref)["amount"]["level"] == "drift"


def test_reasons_batch_and_drift_endpoints(trained):
    with TestClient(create_app(str(trained[0] / "model.joblib"))) as c:
        assert len(c.post("/predict", json=RISKY).json()["reasons"]) == 3
        assert len(c.post("/predict/batch", json={"transactions": [RISKY] * 3}).json()["results"]) == 3
        assert c.post("/drift", json={"transactions": [RISKY] * 5}).status_code == 422
        assert c.post("/drift", json={"transactions": [RISKY] * 100}).json()["amount"]["level"] == "drift"


def test_real_data_loader_on_a_tiny_fake_file(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.05, 3000)
    pd.DataFrame({"Time": range(3000), "V1": rng.normal(size=3000) + 2 * y,
                  "Amount": rng.exponential(50, 3000), "Class": y}).to_csv(tmp_path / "c.csv", index=False)
    assert benchmark(tmp_path / "c.csv")["test"]["pr_auc"] > 0.2
