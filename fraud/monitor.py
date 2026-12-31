"""Population Stability Index: has incoming data drifted from training data?"""
import numpy as np

from .data import CATEGORICAL, NUMERIC


def _shares(values, spec):
    if "edges" in spec:
        idx = np.searchsorted(spec["edges"], values, side="right")
        counts = np.bincount(idx, minlength=len(spec["edges"]) + 1)
    else:
        counts = np.array([(values == c).sum() for c in spec["values"]])
    return np.clip(counts / len(values), 1e-4, None)


def reference_profile(df):
    profile = {}
    for col in NUMERIC + CATEGORICAL:
        v = df[col].to_numpy()
        spec = ({"values": sorted(set(v))} if col in CATEGORICAL
                else {"edges": np.unique(np.quantile(v, np.linspace(0.1, 0.9, 9))).tolist()})
        if col in ("is_new_device", "is_international"):
            spec = {"values": [0, 1]}
        profile[col] = spec | {"shares": _shares(v, spec).tolist()}
    return profile


def drift(df, profile):
    report = {}
    for col, spec in profile.items():
        now, ref = _shares(df[col].to_numpy(), spec), np.array(spec["shares"])
        psi = float(((now - ref) * np.log(now / ref)).sum())
        report[col] = {"psi": round(psi, 4),
                       "level": "stable" if psi < 0.1 else "watch" if psi < 0.25 else "drift"}
    return report
