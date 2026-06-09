"""
Model Trainer with MLflow Experiment Tracking
==============================================

Trains four models with MLflow tracking:
  - Ridge Regression (linear baseline)
  - Random Forest (ensemble, handles non-linearity)
  - Gradient Boosting (sequential ensemble, often best tabular)
  - XGBoost (gradient boosting with regularisation)

MLflow records for each run:
  - Parameters: hyperparameters used
  - Metrics: RMSE, MAE, R², MAPE on test set (in original units)
  - Artifacts: serialised model + feature importance plot
  - Tags: dataset version, model type, engineer name

The best model is registered to the MLflow Model Registry.

Why log-transform the target?
  - yield_kg_ha is right-skewed (range 200–35000)
  - Log transform makes errors more symmetric
  - Models trained on log(y) minimise relative error
  - We expm1() predictions back to original scale for metrics
"""

import numpy as np
import pandas as pd
import joblib
import json
import os
from pathlib import Path
from typing import Dict

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)
MLFLOW_URI    = "mlruns"
EXPERIMENT    = "crop-yield-prediction"


def rmse(y_true, y_pred): return float(np.sqrt(mean_squared_error(y_true, y_pred)))
def mae(y_true, y_pred):  return float(mean_absolute_error(y_true, y_pred))
def r2(y_true, y_pred):   return float(r2_score(y_true, y_pred))
def mape(y_true, y_pred):
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100)


def evaluate(model, X_test: np.ndarray, y_test_log: np.ndarray) -> dict:
    """
    Evaluate in ORIGINAL units (after reversing log transform).
    Returns metrics dict.
    """
    y_pred_log  = model.predict(X_test)
    y_pred_orig = np.expm1(y_pred_log)
    y_true_orig = np.expm1(y_test_log)

    return {
        "rmse":  rmse(y_true_orig, y_pred_orig),
        "mae":   mae(y_true_orig,  y_pred_orig),
        "r2":    r2(y_true_orig,   y_pred_orig),
        "mape":  mape(y_true_orig, y_pred_orig),
        # Also log-space metrics (what model optimises)
        "rmse_log": rmse(y_test_log, y_pred_log),
        "r2_log":   r2(y_test_log,   y_pred_log),
    }


def get_feature_importance(model, feature_names: list) -> pd.DataFrame:
    """Extract feature importances from tree models; coefficients from linear."""
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_)
    else:
        return pd.DataFrame()
    return (
        pd.DataFrame({"feature": feature_names, "importance": imp})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def train_and_track(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
    feature_names: list,
    verbose: bool = True,
) -> dict:
    """
    Train all models with MLflow tracking. Returns dict of results.
    """
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    models_config = {
        "Ridge": (
            Ridge(alpha=10.0),
            {"alpha": 10.0}
        ),
        "RandomForest": (
            RandomForestRegressor(
                n_estimators=200, max_depth=12,
                min_samples_leaf=4, random_state=42, n_jobs=-1
            ),
            {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 4}
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.08,
                max_depth=5, subsample=0.8, random_state=42
            ),
            {"n_estimators": 200, "learning_rate": 0.08, "max_depth": 5}
        ),
    }

    if HAS_XGB:
        models_config["XGBoost"] = (
            XGBRegressor(
                n_estimators=200, learning_rate=0.08, max_depth=5,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0,
                random_state=42, verbosity=0
            ),
            {"n_estimators": 200, "learning_rate": 0.08, "max_depth": 5}
        )

    results = {}

    for name, (model, params) in models_config.items():
        with mlflow.start_run(run_name=name):
            # Tags
            mlflow.set_tags({
                "model_type":  name,
                "dataset":     "crop_yield_v1",
                "engineer":    "Abubakar Mamudu Alutiba",
                "target_transform": "log1p",
            })

            # Train
            model.fit(X_train, y_train)

            # Evaluate
            metrics = evaluate(model, X_test, y_test)

            # Log params & metrics
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            # Log model with signature
            sample_input = X_train[:5]
            signature    = infer_signature(sample_input, model.predict(sample_input))
            mlflow.sklearn.log_model(
                model, artifact_path="model",
                signature=signature,
                registered_model_name=f"CropYield_{name}",
            )

            # Save model locally
            model_path = ARTIFACTS_DIR / f"{name.lower()}_model.joblib"
            joblib.dump(model, model_path)
            mlflow.log_artifact(str(model_path))

            # Feature importance
            fi = get_feature_importance(model, feature_names)
            if not fi.empty:
                fi_path = ARTIFACTS_DIR / f"{name.lower()}_feature_importance.csv"
                fi.to_csv(fi_path, index=False)
                mlflow.log_artifact(str(fi_path))

            run_id = mlflow.active_run().info.run_id
            results[name] = {
                "model":   model,
                "metrics": metrics,
                "run_id":  run_id,
                "fi":      fi,
            }

            if verbose:
                print(f"\n  {name}:")
                print(f"    RMSE  = {metrics['rmse']:>8,.1f} kg/ha")
                print(f"    MAE   = {metrics['mae']:>8,.1f} kg/ha")
                print(f"    R²    = {metrics['r2']:.4f}")
                print(f"    MAPE  = {metrics['mape']:.2f}%")
                print(f"    Run   : {run_id[:8]}...")

    # Save comparison JSON
    comparison = {
        name: {k: round(v, 4) for k, v in r["metrics"].items()}
        for name, r in results.items()
    }
    with open(ARTIFACTS_DIR / "model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    # Identify best model by R²
    best_name = max(results, key=lambda n: results[n]["metrics"]["r2"])
    if verbose:
        print(f"\n  Best model: {best_name}  "
              f"(R²={results[best_name]['metrics']['r2']:.4f})")

    return results
