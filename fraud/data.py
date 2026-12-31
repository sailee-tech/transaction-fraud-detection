"""Synthetic card transactions. Fraud depends on several noisy signals, not one rule."""
import numpy as np
import pandas as pd

NUMERIC = ["amount", "hour", "distance_km", "txns_last_24h", "account_age_days",
           "is_new_device", "is_international"]
CATEGORICAL = ["channel", "merchant_category"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "is_fraud"


def generate(n=60000, seed=42) -> pd.DataFrame:
    """Rows are in time order."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "amount": rng.lognormal(7.2, 1.1, n).round(2),
        "hour": rng.integers(0, 24, n),
        "distance_km": rng.exponential(20, n).round(1),
        "txns_last_24h": rng.poisson(3, n),
        "account_age_days": rng.integers(1, 3000, n),
        "is_new_device": rng.binomial(1, 0.08, n),
        "is_international": rng.binomial(1, 0.05, n),
        "channel": rng.choice(["UPI", "CARD", "NETBANKING"], n, p=[0.5, 0.35, 0.15]),
        "merchant_category": rng.choice(["grocery", "electronics", "travel", "gaming", "utilities"],
                                        n, p=[0.35, 0.15, 0.1, 0.1, 0.3]),
    })
    score = (-6.2
             + 1.6 * (df.amount > 6000) + 2.2 * df.is_new_device + 1.6 * df.is_international
             + 1.3 * (df.hour < 5) + 1.4 * (df.distance_km > 60) + 1.2 * (df.txns_last_24h > 6)
             + 0.8 * (df.account_age_days < 90) + 1.0 * df.merchant_category.isin(["gaming", "electronics"])
             + 1.5 * (df.is_new_device & (df.amount > 3000)))
    df[TARGET] = rng.binomial(1, 1 / (1 + np.exp(-score)))
    return df
