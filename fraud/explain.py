"""SHAP reasons for one prediction (contributions to the uncalibrated model)."""
import numpy as np
import shap


def build_explainer(bundle):
    prep, model = bundle["base"]["prep"], bundle["base"]["model"]
    if bundle["name"].startswith("logistic"):
        return shap.LinearExplainer(model, prep.transform(bundle["background"]))
    return shap.TreeExplainer(model)


def reasons(explainer, bundle, row, top=3):
    prep = bundle["base"]["prep"]
    values = np.asarray(explainer.shap_values(prep.transform(row)))
    if values.ndim == 3:  # random forest: rows, features, classes
        values = values[:, :, 1]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    totals = {}
    for name, v in zip(names, values[0]):
        base = next((c for c in ("channel", "merchant_category") if name.startswith(c)), name)
        totals[base] = totals.get(base, 0.0) + float(v)
    ranked = sorted(totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top]
    return [{"feature": f, "effect": "raises risk" if v > 0 else "lowers risk",
             "contribution": round(v, 4)} for f, v in ranked]
