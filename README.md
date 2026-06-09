# ML Deployment Pipeline

> **Module 07** of the [Data Science Learning Track](https://github.com/AbubakarMA)
> Part of a 12-project GitHub portfolio in quantitative finance, data science, and AgriTech.

End-to-end ML pipeline for crop yield prediction: feature engineering, MLflow experiment tracking, FastAPI REST serving, and data drift monitoring. Production-ready architecture.

---

## Architecture

```
Raw CSV → Feature Engineering → Preprocessing (sklearn Pipeline)
    ↓
MLflow Experiment Tracking
    ├── Ridge (baseline)
    ├── RandomForest    R² = 0.9786
    ├── GradientBoosting R² = 0.9799  ← best
    └── XGBoost         R² = 0.9753
    ↓
Artifact Storage (joblib)
    ↓
FastAPI REST API (/predict, /predict/batch, /health)
    ↓
Drift Monitor (KS test + PSI)
```

---

## Key results

| Model | RMSE (kg/ha) | MAE | R² | MAPE |
|---|---|---|---|---|
| Ridge | 6,442 | 4,632 | -0.11 | 77.6% |
| RandomForest | 895 | 533 | 0.9786 | 8.1% |
| **GradientBoosting** | **868** | **516** | **0.9799** | **7.8%** |
| XGBoost | 962 | 531 | 0.9753 | 7.8% |

Ridge fails because yield is highly non-linear (crop type creates 5 distinct sub-distributions). Tree ensembles handle this naturally.

**Drift monitoring:** injecting +50% rainfall and +3.5°C temperature shift triggers CRITICAL alerts on both KS test and PSI — the monitor correctly detects the distribution change before it degrades predictions.

---

## Project structure

```
ml-deployment-pipeline/
├── src/
│   ├── data/
│   │   └── pipeline.py         # Feature engineering, preprocessing, train/test split
│   ├── models/
│   │   ├── trainer.py          # MLflow-tracked training for 4 models
│   │   └── predictor.py        # PredictionService — loads model, serves predictions
│   ├── api/
│   │   └── app.py              # FastAPI app with Pydantic validation
│   └── monitoring/
│       ├── drift.py            # DriftMonitor — KS test + PSI
│       └── plots.py            # 5 visualisation functions
├── tests/
│   └── test_pipeline.py        # 32 unit tests
├── configs/
│   └── config.yaml             # Centralised configuration
├── data/
│   └── raw/crop_yield.csv      # 2,000-row synthetic agri dataset
├── artifacts/                  # Saved model joblib files
├── mlruns/                     # MLflow tracking data
├── main.py                     # Pipeline orchestrator
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/AbubakarMA/ml-deployment-pipeline
cd ml-deployment-pipeline
pip install -r requirements.txt

# Run full pipeline (train + track + visualise)
python main.py

# Launch MLflow UI
mlflow ui --backend-store-uri mlruns
# → open http://localhost:5000

# Start prediction API
uvicorn src.api.app:app --reload
# → open http://localhost:8000/docs

# Run tests
pytest tests/ -v    # 32 tests
```

---

## API usage

```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "soil_ph": 6.5, "organic_matter": 3.5,
    "nitrogen_kg_ha": 80, "phosphorus": 45,
    "rainfall_mm": 200, "temperature_c": 26,
    "solar_rad": 19, "crop_type": "Maize",
    "irrigation": 1, "variety_improved": 1,
    "region": "Accra", "season": "Major"
  }'
# → {"status":"ok","prediction_kg_ha":3241.5,"ci_lower_kg_ha":2917.4,"ci_upper_kg_ha":3565.7,...}

# Batch prediction
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"records": [...]}'

# Auto-generated docs
open http://localhost:8000/docs
```

---

## Why log-transform the target?

`yield_kg_ha` spans 200–35,000 — a 175× range driven by crop type.
Without transformation, MSE penalises large absolute errors on high-yield crops
(Cassava, Tomato) disproportionately. With `log1p(y)`:
- All crops contribute equally to the loss
- Residuals are symmetric and normally distributed
- RMSE in log-space = RMSE in relative (%) terms

---

## Drift monitoring

```python
from src.monitoring.drift import DriftMonitor

monitor = DriftMonitor(train_df[numeric_cols])
monitor.fit()

alerts = monitor.check(new_production_data)
report = monitor.report(alerts)
# → {"overall": "CRITICAL", "critical": 2, "warnings": 1, ...}
```

PSI thresholds (industry standard):
- `< 0.10` → stable, no action
- `0.10–0.25` → monitor closely
- `> 0.25` → retrain model

---

## Tests

```
32 passed in 3.43s

TestDataPipeline (10) — shape, nulls, yield positive, feature engineering,
  water_stress sign, soil_fertility range, train/test sizes, log-transform bounds,
  stratified split, preprocessor serialisation
TestTrainer (3)       — evaluate keys, R²>0.5, RMSE<50% of mean
TestDriftMonitor (7)  — fit stats, stable no critical, drift triggers alerts,
  report keys, PSI non-negative, reference_stats df, status values
TestPredictionService (4) — returns dict, prediction positive, CI ordering, batch
TestAPI (7)           — root 200, health model_loaded, predict valid, invalid crop 422,
  invalid pH 422, batch predict, model info
```

---

## Related modules

- **Module 05**: [Analytics Toolkit](../analytics-toolkit) — Profiler + Cleaner used in data preparation
- **Module 09**: [Crop Yield Predictor v2](../crop-yield-predictor-v2) — SHAP explainability added on top of this pipeline
- **Module 11**: [Agri-Finance Dashboard](../agri-finance-dashboard) — this API powers live yield forecasts in the dashboard

---

## Author

**Abubakar Mamudu Alutiba**
MSc Financial Engineering, WorldQuant University
Data Analyst, Broad Spectrum Limited, Ghana
[github.com/AbubakarMA](https://github.com/AbubakarMA) · [linkedin.com/in/abubakarma](https://linkedin.com/in/abubakarma)
