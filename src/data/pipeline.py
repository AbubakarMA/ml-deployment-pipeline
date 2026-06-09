"""
Data Pipeline
=============

Handles the full data flow from raw CSV to model-ready features:
  1. Load & validate raw data
  2. Feature engineering (encode categoricals, create interactions)
  3. Train/test split (stratified by crop_type)
  4. Fit preprocessing pipeline (StandardScaler + TargetEncoder)
  5. Save processed artifacts

The sklearn Pipeline ensures:
  - No data leakage: scaler fit only on train set
  - Reproducible transforms: same pipeline applied at inference time
  - Serialisable: saved with joblib for the FastAPI server
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Tuple

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

RAW_PATH   = Path("data/raw/crop_yield.csv")
PROC_PATH  = Path("data/processed")
PROC_PATH.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "soil_ph", "organic_matter", "nitrogen_kg_ha", "phosphorus",
    "rainfall_mm", "temperature_c", "solar_rad",
    "irrigation", "variety_improved",
]
CATEGORICAL_FEATURES = ["crop_type", "region", "season"]
TARGET = "yield_kg_ha"
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_raw(path: str = None) -> pd.DataFrame:
    """Load and validate raw CSV."""
    p = Path(path) if path else RAW_PATH
    df = pd.read_csv(p)
    required = set(ALL_FEATURES + [TARGET])
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    assert len(df) > 0, "Empty dataset"
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction features that capture agronomic relationships:
      - water_stress: rainfall per temperature unit (drought proxy)
      - soil_fertility: composite of pH + OM + N
      - mgmt_score: combined management inputs (irrigation + variety)
    """
    df = df.copy()
    df["water_stress"]   = df["rainfall_mm"] / (df["temperature_c"] + 1)
    df["soil_fertility"] = (
        df["organic_matter"] * 0.4 +
        df["nitrogen_kg_ha"] / 120 * 0.4 +
        (1 - abs(df["soil_ph"] - 6.5) / 2) * 0.2
    )
    df["mgmt_score"] = df["irrigation"] + df["variety_improved"]
    return df


def build_preprocessor() -> ColumnTransformer:
    """
    sklearn ColumnTransformer:
      - Numeric columns → StandardScaler
      - Categorical columns → OrdinalEncoder (simple, fast, no leakage risk)
    """
    numeric_pipe = Pipeline([("scaler", StandardScaler())])
    cat_pipe     = Pipeline([("encoder", OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1
    ))])

    all_numeric = NUMERIC_FEATURES + ["water_stress", "soil_fertility", "mgmt_score"]

    return ColumnTransformer([
        ("num", numeric_pipe, all_numeric),
        ("cat", cat_pipe,     CATEGORICAL_FEATURES),
    ], remainder="drop")


def prepare_data(
    path: str = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer, list]:
    """
    Full preprocessing pipeline:
      1. Load → engineer → split → fit preprocessor on train only
      2. Return X_train, X_test, y_train, y_test, fitted preprocessor, feature names

    The preprocessor is fit ONLY on training data to prevent leakage.
    """
    df = load_raw(path)
    df = engineer_features(df)

    X = df[ALL_FEATURES + ["water_stress", "soil_fertility", "mgmt_score"]]
    y = np.log1p(df[TARGET].values)   # log-transform target: reduces skew

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size,
        random_state=random_state,
        stratify=df["crop_type"],     # stratify so all crops in both splits
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc  = preprocessor.transform(X_test)

    # Feature names after transform
    all_numeric = NUMERIC_FEATURES + ["water_stress", "soil_fertility", "mgmt_score"]
    feature_names = all_numeric + CATEGORICAL_FEATURES

    # Save
    joblib.dump(preprocessor, PROC_PATH / "preprocessor.joblib")
    np.save(PROC_PATH / "X_train.npy", X_train_proc)
    np.save(PROC_PATH / "X_test.npy",  X_test_proc)
    np.save(PROC_PATH / "y_train.npy", y_train)
    np.save(PROC_PATH / "y_test.npy",  y_test)

    return X_train_proc, X_test_proc, y_train, y_test, preprocessor, feature_names
