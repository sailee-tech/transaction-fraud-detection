import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from fraud.data import TARGET, generate
from fraud.train import train

RISKY = dict(amount=45000, hour=2, distance_km=300, txns_last_24h=9, account_age_days=30,
             is_new_device=1, is_international=1, channel="CARD", merchant_category="electronics")
NORMAL = dict(RISKY, amount=400, hour=14, distance_km=3, txns_last_24h=1, account_age_days=2000,
              is_new_device=0, is_international=0, merchant_category="grocery")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("m")
    return out, train(n=20000, out=out)


def test_data_is_imbalanced_and_reproducible():
    df = generate(5000)
    assert 0 < df[TARGET].mean() < 0.1
    assert df.equals(generate(5000))


def test_model_beats_random_ranking(trained):
    test = trained[1]["test"]
    assert test["pr_auc"] > 3 * test["fraud_cases"] / test["rows"]


def test_api(trained):
    with TestClient(create_app(str(trained[0] / "model.joblib"))) as c:
        risky = c.post("/predict", json=RISKY).json()
        normal = c.post("/predict", json=NORMAL).json()
        assert risky["fraud_score"] > normal["fraud_score"]
        assert risky["decision"] == "REVIEW" and normal["decision"] == "APPROVE"
        assert c.post("/predict", json=dict(RISKY, amount=-1)).status_code == 422
        assert c.post("/predict", json=dict(RISKY, extra=1)).status_code == 422
