"""
Model Monitoring — Data Drift & Performance Tracking
=====================================================

Production ML models degrade when the input distribution shifts
(data drift) or when the relationship between features and target
changes (concept drift).

This module implements:
  1. Statistical drift detection (KS test, PSI)
  2. Performance monitoring over rolling windows
  3. Alert generation when drift exceeds thresholds

Population Stability Index (PSI):
  PSI = Σ (actual% - expected%) * ln(actual% / expected%)
  PSI < 0.10 → stable
  PSI 0.10–0.25 → minor shift (monitor)
  PSI > 0.25 → major shift (retrain)

Kolmogorov-Smirnov Test:
  H0: two samples from same distribution
  p < 0.05 → significant drift detected
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path
import json
from datetime import datetime


@dataclass
class DriftAlert:
    feature:    str
    test:       str
    statistic:  float
    p_value:    Optional[float]
    threshold:  float
    is_alert:   bool
    severity:   str   # 'ok' | 'warning' | 'critical'
    timestamp:  str   = field(default_factory=lambda: datetime.now().isoformat())


class DriftMonitor:
    """
    Monitors data drift between a reference dataset (training) and
    production data using KS tests and PSI.

    Usage
    -----
    monitor = DriftMonitor(reference_data)
    monitor.fit()

    # When new production data arrives:
    alerts = monitor.check(new_data)
    report = monitor.report(alerts)
    """

    def __init__(
        self,
        reference: pd.DataFrame,
        numeric_cols: List[str] = None,
        psi_buckets: int = 10,
        ks_alpha: float = 0.05,
        psi_warning: float = 0.10,
        psi_critical: float = 0.25,
    ):
        self.reference    = reference
        self.numeric_cols = numeric_cols or reference.select_dtypes(include=np.number).columns.tolist()
        self.psi_buckets  = psi_buckets
        self.ks_alpha     = ks_alpha
        self.psi_warning  = psi_warning
        self.psi_critical = psi_critical
        self._bin_edges: dict = {}
        self._ref_stats: dict = {}

    def fit(self) -> "DriftMonitor":
        """Compute reference statistics and bin edges from training data."""
        for col in self.numeric_cols:
            s = self.reference[col].dropna()
            self._ref_stats[col] = {
                "mean":   float(s.mean()),
                "std":    float(s.std()),
                "min":    float(s.min()),
                "max":    float(s.max()),
                "p5":     float(s.quantile(0.05)),
                "p95":    float(s.quantile(0.95)),
            }
            # Bin edges for PSI
            _, edges = np.histogram(s, bins=self.psi_buckets)
            self._bin_edges[col] = edges
        return self

    def _psi(self, col: str, production: np.ndarray) -> float:
        """Compute PSI for one feature."""
        edges = self._bin_edges.get(col)
        if edges is None:
            return 0.0

        ref_hist, _ = np.histogram(self.reference[col].dropna(), bins=edges)
        prod_hist,_ = np.histogram(production,                   bins=edges)

        ref_pct  = (ref_hist  + 1e-6) / (ref_hist.sum()  + 1e-6 * len(ref_hist))
        prod_pct = (prod_hist + 1e-6) / (prod_hist.sum() + 1e-6 * len(prod_hist))

        psi = float(np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct)))
        return max(psi, 0.0)

    def check(self, production: pd.DataFrame) -> List[DriftAlert]:
        """Run all drift tests on new production data. Returns list of alerts."""
        alerts = []
        for col in self.numeric_cols:
            if col not in production.columns:
                continue
            ref_vals  = self.reference[col].dropna().values
            prod_vals = production[col].dropna().values

            # KS Test
            ks_stat, ks_p = ks_2samp(ref_vals, prod_vals)
            ks_alert = ks_p < self.ks_alpha
            alerts.append(DriftAlert(
                feature   = col,
                test      = "KS",
                statistic = round(float(ks_stat), 4),
                p_value   = round(float(ks_p), 4),
                threshold = self.ks_alpha,
                is_alert  = ks_alert,
                severity  = "warning" if ks_alert else "ok",
            ))

            # PSI
            psi_val = self._psi(col, prod_vals)
            severity = ("critical" if psi_val > self.psi_critical
                        else "warning" if psi_val > self.psi_warning
                        else "ok")
            alerts.append(DriftAlert(
                feature   = col,
                test      = "PSI",
                statistic = round(psi_val, 4),
                p_value   = None,
                threshold = self.psi_warning,
                is_alert  = psi_val > self.psi_warning,
                severity  = severity,
            ))

        return alerts

    def report(self, alerts: List[DriftAlert]) -> dict:
        """Summarise alerts into a monitoring report."""
        n_critical = sum(1 for a in alerts if a.severity == "critical")
        n_warning  = sum(1 for a in alerts if a.severity == "warning")
        n_ok       = sum(1 for a in alerts if a.severity == "ok")

        return {
            "timestamp":   datetime.now().isoformat(),
            "total_tests": len(alerts),
            "critical":    n_critical,
            "warnings":    n_warning,
            "ok":          n_ok,
            "overall":     "CRITICAL" if n_critical > 0
                           else "WARNING" if n_warning > 0
                           else "OK",
            "details": [
                {
                    "feature":   a.feature,
                    "test":      a.test,
                    "statistic": a.statistic,
                    "p_value":   a.p_value,
                    "severity":  a.severity,
                }
                for a in alerts
            ],
        }

    def reference_stats(self) -> pd.DataFrame:
        """Return reference distribution statistics as DataFrame."""
        return pd.DataFrame(self._ref_stats).T
