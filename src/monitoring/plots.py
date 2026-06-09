"""
Visualisation for ML pipeline: model comparison, feature importance, drift plots.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

C = {"gb":"#185FA5","rf":"#1D9E75","xgb":"#D85A30","ridge":"#BA7517",
     "good":"#1D9E75","warn":"#BA7517","crit":"#E24B4A","band":"#B5D4F4"}

def _style():
    plt.rcParams.update({
        "figure.facecolor":"white","axes.facecolor":"white",
        "axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":True,"grid.alpha":0.22,"grid.linestyle":"--",
        "font.family":"sans-serif","font.size":11,
    })


def plot_model_comparison(results: dict, save_path: str = None):
    """Bar chart comparing RMSE, R², MAPE across models."""
    _style()
    names   = list(results.keys())
    metrics = ["rmse","r2","mape"]
    labels  = ["RMSE (kg/ha)","R²","MAPE (%)"]
    colors  = [C["gb"],C["rf"],C["xgb"],C["ridge"]][:len(names)]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Model Comparison — Test Set Performance",
                 fontsize=13, fontweight="normal", y=1.01)

    for ax, metric, label in zip(axes, metrics, labels):
        vals  = [results[n]["metrics"][metric] for n in names]
        bars  = ax.bar(names, vals, color=colors, alpha=0.85, width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01,
                    f"{v:.3f}" if metric=="r2" else f"{v:,.0f}" if metric=="rmse" else f"{v:.1f}%",
                    ha="center", fontsize=9, fontweight="500")
        ax.set_title(label, fontsize=11)
        ax.set_ylabel(label)
        plt.sca(ax); plt.xticks(rotation=20, ha="right")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig


def plot_feature_importance(fi_df: pd.DataFrame, model_name: str,
                             top_n: int = 15, save_path: str = None):
    """Horizontal bar chart of top-N feature importances."""
    _style()
    df = fi_df.head(top_n).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.45)))
    fig.suptitle(f"Feature Importance — {model_name}",
                 fontsize=13, fontweight="normal", y=1.01)

    colors = [C["gb"] if i >= len(df)-3 else C["band"] for i in range(len(df))]
    bars = ax.barh(df["feature"], df["importance"], color=colors, alpha=0.88)
    for bar, v in zip(bars, df["importance"]):
        ax.text(bar.get_width()+0.001, bar.get_y()+bar.get_height()/2,
                f"{v:.3f}", va="center", fontsize=8)

    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} features", fontsize=10)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig


def plot_actual_vs_predicted(model, X_test: np.ndarray, y_test_log: np.ndarray,
                              model_name: str, save_path: str = None):
    """Actual vs predicted scatter + residual distribution."""
    _style()
    y_pred_log  = model.predict(X_test)
    y_pred_orig = np.expm1(y_pred_log)
    y_true_orig = np.expm1(y_test_log)
    residuals   = y_true_orig - y_pred_orig

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Actual vs Predicted — {model_name}",
                 fontsize=13, fontweight="normal", y=1.01)

    # Scatter
    ax = axes[0]
    ax.scatter(y_true_orig, y_pred_orig, alpha=0.25, s=12, color=C["gb"])
    lim = [min(y_true_orig.min(), y_pred_orig.min()),
           max(y_true_orig.max(), y_pred_orig.max())]
    ax.plot(lim, lim, color=C["crit"], linewidth=1.5, linestyle="--", label="Perfect fit")
    ax.set_xlabel("Actual yield (kg/ha)")
    ax.set_ylabel("Predicted yield (kg/ha)")
    ax.set_title("Actual vs Predicted", fontsize=10)
    ax.legend(fontsize=9)

    # Residuals
    ax2 = axes[1]
    ax2.hist(residuals, bins=50, color=C["gb"], alpha=0.75, edgecolor="white", linewidth=0.3)
    ax2.axvline(0, color=C["crit"], linewidth=1.5, linestyle="--")
    ax2.axvline(residuals.mean(), color=C["warn"], linewidth=1.5,
                label=f"Mean residual = {residuals.mean():,.0f}")
    ax2.set_xlabel("Residual (kg/ha)")
    ax2.set_ylabel("Count")
    ax2.set_title(f"Residual Distribution\n"
                  f"Mean={residuals.mean():,.0f}  Std={residuals.std():,.0f}", fontsize=10)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig


def plot_drift_report(report: dict, save_path: str = None):
    """Traffic-light drift monitoring dashboard."""
    _style()
    details = pd.DataFrame(report["details"])
    ks_df   = details[details["test"]=="KS"].reset_index(drop=True)
    psi_df  = details[details["test"]=="PSI"].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Data Drift Monitor — Overall Status: {report['overall']}",
                 fontsize=13, fontweight="normal", y=1.01)

    # KS p-values
    ax = axes[0]
    colors = [C["crit"] if v < 0.05 else C["good"] for v in ks_df["p_value"]]
    ax.barh(ks_df["feature"], ks_df["p_value"], color=colors, alpha=0.85)
    ax.axvline(0.05, color=C["crit"], linewidth=1.5, linestyle="--", label="α=0.05")
    ax.set_xlabel("KS p-value")
    ax.set_title("KS Test p-values\n(red = drift detected)", fontsize=10)
    ax.legend(fontsize=9)

    # PSI values
    ax2 = axes[1]
    colors2 = [C["crit"] if v > 0.25 else C["warn"] if v > 0.10 else C["good"]
               for v in psi_df["statistic"]]
    ax2.barh(psi_df["feature"], psi_df["statistic"], color=colors2, alpha=0.85)
    ax2.axvline(0.10, color=C["warn"], linewidth=1.5, linestyle="--", label="Warning (0.10)")
    ax2.axvline(0.25, color=C["crit"], linewidth=1.5, linestyle=":",  label="Critical (0.25)")
    ax2.set_xlabel("PSI")
    ax2.set_title("Population Stability Index\n(green<0.10 | amber<0.25 | red≥0.25)", fontsize=10)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig


def plot_mlflow_runs(results: dict, save_path: str = None):
    """Parallel coordinates-style MLflow run comparison."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("MLflow Experiment — All Runs Comparison",
                 fontsize=13, fontweight="normal", y=1.01)

    names  = list(results.keys())
    colors = [C["gb"],C["rf"],C["xgb"],C["ridge"]][:len(names)]
    metric_pairs = [
        ("rmse",    "RMSE (kg/ha)", False),
        ("r2",      "R²",           True),
        ("mape",    "MAPE (%)",     False),
        ("rmse_log","RMSE (log)",   False),
    ]

    for ax, (metric, label, higher_better) in zip(axes.flatten(), metric_pairs):
        vals = [results[n]["metrics"][metric] for n in names]
        best_idx = (np.argmax(vals) if higher_better else np.argmin(vals))
        bar_colors = [colors[i] if i == best_idx else "#D3D3D3"
                      for i in range(len(names))]
        bars = ax.bar(names, vals, color=bar_colors, alpha=0.88, width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01,
                    f"{v:.4f}" if metric in ("r2","rmse_log") else f"{v:,.0f}",
                    ha="center", fontsize=9)
        ax.set_title(f"{label}\n({'higher better' if higher_better else 'lower better'})",
                     fontsize=10)
        ax.set_ylabel(label)
        plt.sca(ax); plt.xticks(rotation=20, ha="right")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig
