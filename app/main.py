import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from fraud.data import FEATURES
from fraud.explain import build_explainer, reasons
from fraud.monitor import drift


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    amount: float = Field(gt=0, le=1e8)
    hour: int = Field(ge=0, le=23)
    distance_km: float = Field(ge=0, le=20000)
    txns_last_24h: int = Field(ge=0, le=1000)
    account_age_days: int = Field(ge=0, le=40000)
    is_new_device: Literal[0, 1]
    is_international: Literal[0, 1]
    channel: Literal["UPI", "CARD", "NETBANKING"]
    merchant_category: Literal["grocery", "electronics", "travel", "gaming", "utilities"]


class Batch(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=5000)


def create_app(model_path: str | None = None) -> FastAPI:
    path = model_path or os.getenv("MODEL_PATH", "artifacts/model.joblib")

    @asynccontextmanager
    async def lifespan(app):
        if not Path(path).exists():
            raise RuntimeError("No model found. Run: python -m fraud.train")
        app.state.bundle = joblib.load(path)  # load only files you created yourself
        app.state.explainer = build_explainer(app.state.bundle)
        yield

    app = FastAPI(title="Fraud Detection API", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": app.state.bundle["name"]}

    def score(items):
        b = app.state.bundle
        frame = pd.DataFrame([t.model_dump() for t in items])[FEATURES]
        scores = b["model"].predict_proba(frame)[:, 1]
        return frame, [{"fraud_score": round(float(s), 4), "threshold": b["threshold"],
                        "decision": "REVIEW" if s >= b["threshold"] else "APPROVE"} for s in scores]

    @app.post("/predict")
    def predict(txn: Transaction):
        frame, results = score([txn])
        return results[0] | {"reasons": reasons(app.state.explainer, app.state.bundle, frame)}

    @app.post("/predict/batch")
    def predict_batch(body: Batch):
        return {"results": score(body.transactions)[1]}

    @app.post("/drift")
    def check_drift(body: Batch):
        if len(body.transactions) < 100:
            raise HTTPException(422, "Send at least 100 transactions for a drift check.")
        frame = pd.DataFrame([t.model_dump() for t in body.transactions])
        return drift(frame, app.state.bundle["reference"])

    return app


app = create_app()
