# Financial Transaction Fraud Detection
**Python · Pandas · Scikit-learn · SMOTE · FastAPI**

A classification pipeline for imbalanced transaction data, with honest evaluation and a prediction API.

> The data is synthetic. Results show the method, not real-world performance.

## 1. Business problem
Fraud is rare, so a model that approves everything looks highly accurate and catches nothing. Teams must balance missed fraud against the cost of reviewing genuine transactions.

## 2. Solution overview
- Compare logistic regression, random forest and gradient boosting, each with and without SMOTE.
- Select by expanding-window time-series cross-validation.
- Calibrate probabilities, then choose a cost-based threshold on a separate period.
- Report test results with a bootstrap 95% interval.
- Explain each prediction with SHAP, score batches and check for data drift.

## 3. Architecture
```mermaid
flowchart TD
  D[Time-ordered data] --> CV[Time-series CV on first 65%] --> B[Best model]
  B --> C[Calibration and threshold on next 15%] --> T[Test on last 20%]
  C --> API[FastAPI]
  API --> P[predict + SHAP reasons]
  API --> BA[batch]
  API --> DR[drift PSI]
```

## 4. Demo
![Scoring a transaction](docs/screenshots/result.png)

![Precision recall](docs/pr_curve.png)

![Calibration](docs/calibration.png)

![Confusion matrix](docs/confusion_matrix.png)

## 5. Results
| Model | CV PR-AUC (mean ± std) |
|---|---|
| Gradient boosting | **0.281 ± 0.038** |
| Random forest | 0.248 ± 0.015 |
| Random forest + SMOTE | 0.245 ± 0.035 |
| Gradient boosting + SMOTE | 0.244 ± 0.025 |
| Logistic regression | 0.213 ± 0.041 |
| Logistic + SMOTE | 0.205 ± 0.035 |

**Test (12,000 rows, 204 fraud):** PR-AUC 0.268 (95% interval 0.215 to 0.329), ROC-AUC 0.876, precision 11.8%, recall 64.7% at threshold 0.025.

The cost assumption favours catching fraud, so most alerts are false. SMOTE did not help any of the three model families on mean PR-AUC.

## 6. Key decisions
| Decision | Reason |
|---|---|
| PR-AUC, not accuracy | Focuses on the rare class |
| SMOTE inside the pipeline | Prevents synthetic rows leaking into evaluation |
| Time-based split | Mimics predicting future transactions |
| Cost-based threshold | A missed fraud is assumed to cost 25 times a false alert |

## 7. Why these technologies?
Pandas for data handling, scikit-learn for pipelines and metrics, imbalanced-learn for SMOTE, FastAPI for validated predictions, pytest and Docker for repeatability.

## 8. Project structure
```text
├── fraud/     # Data generation and training
├── app/       # API and web page
├── tests/
├── docs/      # Metrics, plots, screenshot
└── .github/workflows/
```

## 9. Run locally
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m fraud.train
uvicorn app.main:app --reload
pytest -v
```
Open http://127.0.0.1:8000 or `/docs`. Endpoints: `/predict`, `/predict/batch`, `/drift` (at least 100 transactions).

**Public data benchmark:** download the ULB credit card fraud dataset (`creditcard.csv`) from Kaggle, then run `python -m fraud.benchmark_real creditcard.csv`. It has not been run for these results. Do not commit the file.

## 10. Limitations and next steps
- Synthetic data with a hand-written fraud rule.
- SHAP values explain the uncalibrated model and are not causes.
- Drift is checked on request; there is no scheduled monitoring or alerting.
- No authentication. Activity features arrive in the request; production needs a feature store.

## 11. Sample data
`sample_data/scored_transactions.csv` holds 200 synthetic test-period transactions with true labels, model scores and decisions. Fraud is deliberately over-represented (25 of 200), so do not compute performance from this file. `example_request.json` can be posted to `/predict`. Regenerate with `python -m fraud.export_samples`. Test results are in `TEST_RESULTS.txt`.
