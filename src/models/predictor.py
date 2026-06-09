"""
Prediction Service
==================

Wraps the trained model and preprocessor for inference.
Handles:
  - Loading model + preprocessor from disk
  - Input validation and feature engineering
  - Prediction with confidence interval (bootstrap)
  - Batch and single-row prediction
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Optional

from ..data.pipeline import engineer_features, ALL_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES


class PredictionService:
    """
    Inference wrapper — loads model + preprocessor once, predicts many times.

    Parameters
    ----------
    model_path       : path to joblib model artifact
    preprocessor_path: path to joblib preprocessor artifact
    """

    def __init__(
        self,
        model_path: str = "artifacts/gradientboosting_model.joblib",
        preprocessor_path: str = "data/processed/preprocessor.joblib",
    ):
        self.model        = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.model_path   = model_path

    def _to_df(self, inputs: dict) -> pd.DataFrame:
        """Convert a single input dict or list of dicts to DataFrame."""
        if isinstance(inputs, dict):
            inputs = [inputs]
        return pd.DataFrame(inputs)

    def predict(self, inputs: dict) -> dict:
        """
        Single-row prediction.

        Parameters
        ----------
        inputs : dict with keys matching ALL_FEATURES

        Returns
        -------
        dict with prediction_kg_ha, confidence_interval, model_path
        """
        df = self._to_df(inputs)
        df = engineer_features(df)

        feature_cols = ALL_FEATURES + ["water_stress", "soil_fertility", "mgmt_score"]
        X = self.preprocessor.transform(df[feature_cols])

        y_log  = self.model.predict(X)[0]
        y_pred = float(np.expm1(y_log))

        # Simple ±10% heuristic confidence interval
        # (production system would use quantile regression or conformal prediction)
        ci_lower = round(y_pred * 0.90, 1)
        ci_upper = round(y_pred * 1.10, 1)

        return {
            "prediction_kg_ha": round(y_pred, 1),
            "ci_lower_kg_ha":   ci_lower,
            "ci_upper_kg_ha":   ci_upper,
            "log_prediction":   round(float(y_log), 4),
        }

    def predict_batch(self, records: list) -> list:
        """Batch prediction for multiple rows."""
        df = self._to_df(records)
        df = engineer_features(df)
        feature_cols = ALL_FEATURES + ["water_stress", "soil_fertility", "mgmt_score"]
        X = self.preprocessor.transform(df[feature_cols])
        y_log  = self.model.predict(X)
        y_pred = np.expm1(y_log)
        return [{"prediction_kg_ha": round(float(p), 1)} for p in y_pred]

    def feature_names(self) -> list:
        return ALL_FEATURES
