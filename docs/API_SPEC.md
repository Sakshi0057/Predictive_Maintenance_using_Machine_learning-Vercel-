# Predictive Maintenance API Specification

Base URL (local): `http://127.0.0.1:8000`
Interactive OpenAPI / Swagger UI: `/api/docs`

## Endpoints

### `GET /api/health`
Returns service readiness, whether `models/best_model.pkl` is loaded, active model name, tuned threshold, and total dataset rows. No filesystem paths or secrets are exposed.

### `GET /api/dashboard`
Returns actual dataset statistics computed from `data/ai4i2020.csv` (`dataset_info`, `target_distribution`, `failure_by_type`, `failure_modes`, `feature_summary`, `correlation_matrix`, `feature_distributions`), plus `selected_model`, `decision_threshold`, and `test_metrics_summary`.

### `POST /api/predict`
Accepts JSON telemetry for one machine (either snake_case keys or exact dataset headers):
```json
{
  "type": "L",
  "air_temperature": 303.5,
  "process_temperature": 311.2,
  "rotational_speed": 1290,
  "torque": 64.5,
  "tool_wear": 215
}
```
Validation rules:
- `type`: `"L"`, `"M"`, or `"H"`
- `air_temperature`: `250.0 <= v <= 400.0`
- `process_temperature`: `250.0 <= v <= 450.0`
- `rotational_speed`: `1.0 <= v <= 10000.0`
- `torque`: `0.0 <= v <= 500.0`
- `tool_wear`: `0.0 <= v <= 1000.0`

Returns `failure_probability`, `prediction` (`"Normal"` | `"Failure"` via tuned threshold), `risk_level` (`Low`, `Moderate`, `High`, `Critical`), `suggested_action`, and `shap_contributions`.

### `POST /api/predict/bulk`
Accepts multipart `.csv` upload (`file`) requiring columns:
`Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.
Validates structure and per-row sensor bounds, scores all valid rows, reports any `invalid_rows`, and returns `normal_predictions`, `failure_predictions`, and row-level results.

### `GET /api/model-performance`
Returns untouched 20% test evaluation metrics (`accuracy`, `precision`, `recall`, `f1_score`, `f2_score`, `roc_auc`, `pr_auc`), confusion matrix, classification report, validation 9-model comparison table, threshold sweep curve, and ROC / Precision-Recall curve points.

### `GET /api/explainability`
Returns SHAP global feature importance, beeswarm summary distribution points, representative individual test-set machine explanations, and plain-language feature guides.
