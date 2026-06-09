"""
main.py — ML Deployment Pipeline Orchestrator
==============================================

Runs the complete pipeline end-to-end:
  1. Data preparation (feature engineering + preprocessing)
  2. MLflow experiment tracking for all 4 models
  3. Best model selection and artifact saving
  4. Drift monitoring simulation
  5. All visualisations

Usage:
    python main.py               # full pipeline
    python main.py --train-only  # skip API test
    python main.py --serve       # start FastAPI server (blocking)
"""

import argparse
import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from src.data.pipeline      import prepare_data, load_raw, engineer_features
from src.models.trainer     import train_and_track
from src.monitoring.drift   import DriftMonitor
from src.monitoring.plots   import (plot_model_comparison, plot_feature_importance,
                                    plot_actual_vs_predicted, plot_drift_report,
                                    plot_mlflow_runs)

OUT = Path("data/outputs")
OUT.mkdir(parents=True, exist_ok=True)


def run_pipeline(args):
    print("\n" + "="*60)
    print("  ML Deployment Pipeline — Crop Yield Prediction")
    print("="*60)

    # ── 1. Data preparation ───────────────────────────────────────────────────
    print("\n── 1. Data Preparation ──────────────────────────────────────")
    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_data()
    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"  Target: log1p(yield_kg_ha) — mean={y_train.mean():.3f}  std={y_train.std():.3f}")
    print(f"  Features ({len(feature_names)}): {', '.join(feature_names[:6])}...")

    # ── 2. Train with MLflow ──────────────────────────────────────────────────
    print("\n── 2. Training Models with MLflow Tracking ──────────────────")
    results = train_and_track(X_train, X_test, y_train, y_test, feature_names)

    # ── 3. Best model ─────────────────────────────────────────────────────────
    best_name = max(results, key=lambda n: results[n]["metrics"]["r2"])
    best      = results[best_name]
    print(f"\n── 3. Best Model: {best_name} ───────────────────────────────")
    for k, v in best["metrics"].items():
        print(f"  {k:12s} = {v:.4f}" if "r2" in k or "log" in k
              else f"  {k:12s} = {v:,.1f}")

    # ── 4. Drift monitoring ───────────────────────────────────────────────────
    print("\n── 4. Drift Monitoring ──────────────────────────────────────")
    df_raw   = load_raw()
    df_eng   = engineer_features(df_raw)
    numeric  = ["soil_ph","organic_matter","nitrogen_kg_ha","phosphorus",
                "rainfall_mm","temperature_c","solar_rad"]

    monitor  = DriftMonitor(df_eng[numeric], numeric_cols=numeric)
    monitor.fit()

    # Simulate two scenarios: stable production + drifted production
    np.random.seed(99)
    n_prod = 200
    stable_prod = df_eng[numeric].sample(n_prod, replace=True, random_state=99)
    drifted_prod = stable_prod.copy()
    drifted_prod["rainfall_mm"] *= 1.5     # simulate drought → more rain (shift)
    drifted_prod["temperature_c"] += 3.5   # simulate warming

    stable_alerts  = monitor.check(stable_prod)
    drifted_alerts = monitor.check(drifted_prod)
    stable_report  = monitor.report(stable_alerts)
    drifted_report = monitor.report(drifted_alerts)

    print(f"  Stable data:  {stable_report['overall']}  "
          f"(warnings={stable_report['warnings']}, critical={stable_report['critical']})")
    print(f"  Drifted data: {drifted_report['overall']}  "
          f"(warnings={drifted_report['warnings']}, critical={drifted_report['critical']})")

    # Save drift report
    with open(OUT / "drift_report.json", "w") as f:
        json.dump(drifted_report, f, indent=2)

    # ── 5. Visualisations ─────────────────────────────────────────────────────
    print("\n── 5. Generating Plots ──────────────────────────────────────")

    plot_model_comparison(results,
                          save_path=str(OUT / "model_comparison.png"))

    if not best["fi"].empty:
        plot_feature_importance(best["fi"], best_name, top_n=12,
                                save_path=str(OUT / "feature_importance.png"))

    plot_actual_vs_predicted(best["model"], X_test, y_test, best_name,
                             save_path=str(OUT / "actual_vs_predicted.png"))

    plot_drift_report(drifted_report,
                      save_path=str(OUT / "drift_report.png"))

    plot_mlflow_runs(results,
                     save_path=str(OUT / "mlflow_runs.png"))

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Pipeline complete.")
    print(f"  Best model : {best_name}")
    print(f"  R²         : {best['metrics']['r2']:.4f}")
    print(f"  RMSE       : {best['metrics']['rmse']:,.0f} kg/ha")
    print(f"  Artifacts  : ./artifacts/")
    print(f"  MLflow UI  : mlflow ui --backend-store-uri mlruns")
    print(f"  API server : uvicorn src.api.app:app --reload")
    print(f"{'='*60}\n")


def serve():
    import uvicorn
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=True)


def main():
    parser = argparse.ArgumentParser(description="ML Deployment Pipeline")
    parser.add_argument("--serve",      action="store_true", help="Start API server")
    parser.add_argument("--train-only", action="store_true", help="Train only, no plots")
    args = parser.parse_args()

    if args.serve:
        serve()
    else:
        run_pipeline(args)


if __name__ == "__main__":
    main()
