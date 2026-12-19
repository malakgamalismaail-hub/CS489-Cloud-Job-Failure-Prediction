# Integration contract

The dashboard uses the first verified scheduled task execution from Google Cluster Trace 2019 Cell A. The expanded experiment evaluates explicit FAIL versus FINISH within 60 minutes. Scores are positive-class model probabilities; external calibration has not been established.

| Input | Type | Validation |
|---|---|---|
| requested_cpu | JSON number | finite, nonnegative, normalized compute units |
| requested_ram | JSON number | finite, nonnegative, normalized memory units |
| priority | JSON integer | scheduler code |
| scheduling_class | JSON integer | 0, 1, 2, or 3 |

All four inputs are required. Unknown fields, strings, booleans, nulls and malformed inputs are rejected with 422. Resource values are trace-normalized rather than physical cores or bytes.

- GET / renders the dashboard and archived results.
- GET /live returns 200 while the process can respond.
- GET /health returns 200 when both verified pipelines have loaded and passed a startup prediction, or 503 when unavailable.
- POST /predict returns the XGBoost decision at the top level: integer prediction, numeric failure_probability in [0,1], risk_level, threshold, horizon_minutes and models (baseline and proposed, each with prediction, failure_probability, threshold and risk_level).
- POST /explain accepts the same workload and returns model, unit (log-odds), and contributions (feature and contribution). The existing explainer selects the five largest absolute transformed-feature contributions.
- Valid requests with unavailable artifacts receive 503. Unexpected model execution errors receive 500 and are logged.

Frozen thresholds come from verified metadata. A probability greater than or equal to its threshold flags class 1. Low is below 0.30, Medium is 0.30 through below 0.70, High is 0.70 or higher. A Low-risk XGBoost score can still flag an operational alert. Recommendations are generic advisory suggestions and do not modify workloads.

The application reads the three inference artifacts using the default boto3 credential chain or an explicit local directory. Every artifact is verified against the repository's independent metrics SHA-256 manifest before either model is deserialized. The release prefix must have matching trusted entries. The dependency lock is verified by bootstrap before installation. SHAP global figures are archived experimental outputs; local SHAP values use the actual classifier and preprocessing pipeline. The service does not retrain models or calculate SHAP during routine prediction requests.
