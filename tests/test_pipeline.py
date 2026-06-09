"""
Tests for the ML deployment pipeline.
Run: pytest tests/ -v
"""
import numpy as np
import pandas as pd
import pytest
import sys, os, joblib
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.pipeline  import load_raw, engineer_features, prepare_data, build_preprocessor
from src.monitoring.drift import DriftMonitor


@pytest.fixture(scope="module")
def raw_df():
    return load_raw()


@pytest.fixture(scope="module")
def prepared():
    return prepare_data()


@pytest.fixture(scope="module")
def engineered(raw_df):
    return engineer_features(raw_df)


# ── Data pipeline ─────────────────────────────────────────────────────────────
class TestDataPipeline:
    def test_load_shape(self, raw_df):
        assert raw_df.shape == (2000, 13)

    def test_no_nulls(self, raw_df):
        assert raw_df.isnull().sum().sum() == 0

    def test_yield_positive(self, raw_df):
        assert (raw_df["yield_kg_ha"] > 0).all()

    def test_engineer_adds_columns(self, engineered):
        for col in ["water_stress", "soil_fertility", "mgmt_score"]:
            assert col in engineered.columns

    def test_water_stress_positive(self, engineered):
        assert (engineered["water_stress"] > 0).all()

    def test_soil_fertility_range(self, engineered):
        assert engineered["soil_fertility"].between(0, 5).all()

    def test_prepare_shapes(self, prepared):
        X_train, X_test, y_train, y_test, pre, names = prepared
        assert X_train.shape[0] + X_test.shape[0] == 2000
        assert X_train.shape[1] == X_test.shape[1]

    def test_target_log_transformed(self, prepared):
        _, _, y_train, y_test, _, _ = prepared
        # log1p(yield) should be bounded and unimodal
        assert y_train.min() > 0
        assert y_train.max() < 15   # log1p(35000) ≈ 10.46

    def test_train_test_stratified(self, prepared):
        """Rough check: test split is ~20% of total."""
        X_train, X_test, *_ = prepared
        total = X_train.shape[0] + X_test.shape[0]
        test_ratio = X_test.shape[0] / total
        assert 0.18 <= test_ratio <= 0.22

    def test_preprocessor_saved(self):
        assert Path("data/processed/preprocessor.joblib").exists()

    def test_preprocessor_loadable(self):
        pre = joblib.load("data/processed/preprocessor.joblib")
        assert hasattr(pre, "transform")


# ── Trainer (lightweight — no MLflow for speed) ───────────────────────────────
class TestTrainer:
    def test_evaluate_returns_keys(self, prepared):
        from sklearn.ensemble import GradientBoostingRegressor
        from src.models.trainer import evaluate
        X_train, X_test, y_train, y_test, _, _ = prepared
        model = GradientBoostingRegressor(n_estimators=20, random_state=42)
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        for k in ["rmse","mae","r2","mape"]:
            assert k in metrics

    def test_r2_positive(self, prepared):
        from sklearn.ensemble import GradientBoostingRegressor
        from src.models.trainer import evaluate
        X_train, X_test, y_train, y_test, _, _ = prepared
        model = GradientBoostingRegressor(n_estimators=20, random_state=42)
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        assert metrics["r2"] > 0.5   # should be decent even with 20 trees

    def test_rmse_in_reasonable_range(self, prepared):
        from sklearn.ensemble import GradientBoostingRegressor
        from src.models.trainer import evaluate
        X_train, X_test, y_train, y_test, _, _ = prepared
        model = GradientBoostingRegressor(n_estimators=20, random_state=42)
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        # RMSE should be less than 50% of mean yield (~6600)
        assert metrics["rmse"] < 6600 * 0.5


# ── Drift monitor ─────────────────────────────────────────────────────────────
class TestDriftMonitor:
    @pytest.fixture
    def monitor(self, engineered):
        cols = ["soil_ph","organic_matter","rainfall_mm","temperature_c","nitrogen_kg_ha"]
        m = DriftMonitor(engineered[cols], numeric_cols=cols)
        m.fit()
        return m

    def test_fit_populates_stats(self, monitor):
        assert len(monitor._ref_stats) > 0
        assert len(monitor._bin_edges) > 0

    def test_stable_data_no_critical(self, monitor, engineered):
        cols = list(monitor._ref_stats.keys())
        sample = engineered[cols].sample(300, replace=True, random_state=1)
        alerts = monitor.check(sample)
        report = monitor.report(alerts)
        # Same distribution should have few or no critical alerts
        assert report["critical"] == 0

    def test_drifted_data_triggers_alerts(self, monitor, engineered):
        cols = list(monitor._ref_stats.keys())
        drifted = engineered[cols].copy().sample(300, replace=True, random_state=2)
        drifted["rainfall_mm"] *= 3.0   # extreme shift
        drifted["temperature_c"] += 10
        alerts = monitor.check(drifted)
        report = monitor.report(alerts)
        assert report["warnings"] + report["critical"] > 0

    def test_report_keys(self, monitor, engineered):
        cols = list(monitor._ref_stats.keys())
        sample = engineered[cols].sample(100, random_state=0)
        alerts = monitor.check(sample)
        report = monitor.report(alerts)
        for k in ["timestamp","total_tests","critical","warnings","ok","overall","details"]:
            assert k in report

    def test_psi_nonneg(self, monitor, engineered):
        cols = list(monitor._ref_stats.keys())
        sample = engineered[cols].sample(200, random_state=0)
        alerts = monitor.check(sample)
        psi_alerts = [a for a in alerts if a.test == "PSI"]
        assert all(a.statistic >= 0 for a in psi_alerts)

    def test_reference_stats_df(self, monitor):
        df = monitor.reference_stats()
        assert "mean" in df.columns
        assert "std"  in df.columns

    def test_overall_status_values(self, monitor, engineered):
        cols = list(monitor._ref_stats.keys())
        sample = engineered[cols].sample(100, random_state=0)
        report = monitor.report(monitor.check(sample))
        assert report["overall"] in {"OK","WARNING","CRITICAL"}


# ── Prediction service ────────────────────────────────────────────────────────
class TestPredictionService:
    @pytest.fixture(scope="class")
    def predictor(self):
        # Train a quick model if artifacts don't exist
        art_path = Path("artifacts/gradientboosting_model.joblib")
        if not art_path.exists():
            from sklearn.ensemble import GradientBoostingRegressor
            X_train, X_test, y_train, y_test, _, _ = prepare_data()
            model = GradientBoostingRegressor(n_estimators=30, random_state=42)
            model.fit(X_train, y_train)
            art_path.parent.mkdir(exist_ok=True)
            joblib.dump(model, art_path)
        from src.models.predictor import PredictionService
        return PredictionService()

    def test_predict_returns_dict(self, predictor):
        result = predictor.predict({
            "soil_ph":6.0,"organic_matter":3.0,"nitrogen_kg_ha":60.0,
            "phosphorus":40.0,"rainfall_mm":150.0,"temperature_c":27.0,
            "solar_rad":18.0,"crop_type":"Maize","irrigation":1,
            "variety_improved":1,"region":"Accra","season":"Major",
        })
        assert "prediction_kg_ha" in result

    def test_prediction_positive(self, predictor):
        result = predictor.predict({
            "soil_ph":6.5,"organic_matter":4.0,"nitrogen_kg_ha":80.0,
            "phosphorus":50.0,"rainfall_mm":200.0,"temperature_c":26.0,
            "solar_rad":20.0,"crop_type":"Rice","irrigation":0,
            "variety_improved":0,"region":"Kumasi","season":"Minor",
        })
        assert result["prediction_kg_ha"] > 0

    def test_ci_ordering(self, predictor):
        result = predictor.predict({
            "soil_ph":6.2,"organic_matter":2.5,"nitrogen_kg_ha":45.0,
            "phosphorus":30.0,"rainfall_mm":100.0,"temperature_c":28.0,
            "solar_rad":17.0,"crop_type":"Soybean","irrigation":0,
            "variety_improved":1,"region":"Tamale","season":"Major",
        })
        assert result["ci_lower_kg_ha"] <= result["prediction_kg_ha"] <= result["ci_upper_kg_ha"]

    def test_batch_prediction(self, predictor):
        records = [
            {"soil_ph":6.0,"organic_matter":3.0,"nitrogen_kg_ha":60.0,
             "phosphorus":40.0,"rainfall_mm":150.0,"temperature_c":27.0,
             "solar_rad":18.0,"crop_type":"Maize","irrigation":1,
             "variety_improved":1,"region":"Accra","season":"Major"},
            {"soil_ph":5.8,"organic_matter":2.0,"nitrogen_kg_ha":40.0,
             "phosphorus":25.0,"rainfall_mm":90.0,"temperature_c":29.0,
             "solar_rad":19.0,"crop_type":"Cassava","irrigation":0,
             "variety_improved":0,"region":"Tamale","season":"Minor"},
        ]
        preds = predictor.predict_batch(records)
        assert len(preds) == 2
        for p in preds:
            assert "prediction_kg_ha" in p
            assert p["prediction_kg_ha"] > 0


# ── FastAPI endpoints ─────────────────────────────────────────────────────────
class TestAPI:
    @pytest.fixture(scope="class")
    def client(self):
        # Ensure model exists
        art_path = Path("artifacts/gradientboosting_model.joblib")
        if not art_path.exists():
            from sklearn.ensemble import GradientBoostingRegressor
            X_train, *rest = prepare_data()
            model = GradientBoostingRegressor(n_estimators=30, random_state=42)
            model.fit(X_train, rest[2])
            joblib.dump(model, art_path)
        from fastapi.testclient import TestClient
        from src.api.app import app, _predictor
        import src.api.app as app_module
        app_module._predictor = None  # reset
        return TestClient(app)

    def test_root_200(self, client):
        r = client.get("/")
        assert r.status_code == 200

    def test_health_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True

    def test_predict_valid_input(self, client):
        r = client.post("/predict", json={
            "soil_ph":6.0,"organic_matter":3.0,"nitrogen_kg_ha":60.0,
            "phosphorus":40.0,"rainfall_mm":150.0,"temperature_c":27.0,
            "solar_rad":18.0,"crop_type":"Maize","irrigation":1,
            "variety_improved":1,"region":"Accra","season":"Major",
        })
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["prediction_kg_ha"] > 0

    def test_predict_invalid_crop(self, client):
        r = client.post("/predict", json={
            "soil_ph":6.0,"organic_matter":3.0,"nitrogen_kg_ha":60.0,
            "phosphorus":40.0,"rainfall_mm":150.0,"temperature_c":27.0,
            "solar_rad":18.0,"crop_type":"Wheat","irrigation":1,  # invalid
            "variety_improved":1,"region":"Accra","season":"Major",
        })
        assert r.status_code == 422   # Pydantic validation error

    def test_predict_invalid_ph(self, client):
        r = client.post("/predict", json={
            "soil_ph":15.0,  # out of range
            "organic_matter":3.0,"nitrogen_kg_ha":60.0,
            "phosphorus":40.0,"rainfall_mm":150.0,"temperature_c":27.0,
            "solar_rad":18.0,"crop_type":"Maize","irrigation":1,
            "variety_improved":1,"region":"Accra","season":"Major",
        })
        assert r.status_code == 422

    def test_batch_predict(self, client):
        r = client.post("/predict/batch", json={"records": [
            {"soil_ph":6.0,"organic_matter":3.0,"nitrogen_kg_ha":60.0,
             "phosphorus":40.0,"rainfall_mm":150.0,"temperature_c":27.0,
             "solar_rad":18.0,"crop_type":"Maize","irrigation":1,
             "variety_improved":1,"region":"Accra","season":"Major"},
            {"soil_ph":5.5,"organic_matter":2.0,"nitrogen_kg_ha":40.0,
             "phosphorus":25.0,"rainfall_mm":80.0,"temperature_c":30.0,
             "solar_rad":16.0,"crop_type":"Cassava","irrigation":0,
             "variety_improved":0,"region":"Tamale","season":"Minor"},
        ]})
        assert r.status_code == 200
        data = r.json()
        assert data["n_records"] == 2
        assert len(data["predictions"]) == 2

    def test_model_info(self, client):
        r = client.get("/model/info")
        assert r.status_code == 200
        data = r.json()
        assert "model_type" in data
        assert "features"   in data
