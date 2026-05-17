"""
evaluation.py
=============
Stage 1 – Evaluation & Interpretability Module (v2)

Supports **both regression and classification** models.

New in v2:
    * Stage-1 score distribution histogram
    * Pass / fail histogram
    * Dual metric tables (regression + classification)

Usage
-----
    from evaluation import evaluate_and_explain
    evaluate_and_explain(results, X, y_score, y_class, feature_names)
"""

from __future__ import annotations

import logging
import os
import warnings
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
    mean_squared_error, r2_score,
)

logger = logging.getLogger(__name__)

try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False
    logger.warning("SHAP not installed – using sklearn feature importances only.")


# ---------------------------------------------------------------------------
# Plot: ROC curves (classification models only)
# ---------------------------------------------------------------------------

def _plot_roc_curves(results, X, y, output_dir):
    if len(np.unique(y)) < 2:
        logger.warning("ROC curve skipped — only one class in y.")
        return None
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random (AUC=0.50)")

    for name, info in results.items():
        if info["task"] != "classification":
            continue
        model = info["model"]
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X)
        else:
            continue
        try:
            fpr, tpr, _ = roc_curve(y, y_prob)
            auc_val = roc_auc_score(y, y_prob)
        except Exception as e:
            logger.warning("ROC failed for %s: %s", name, e)
            continue
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves – Stage 1 Substrate Screening")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(output_dir, "roc_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved ROC curves → %s", path)
    return path


# ---------------------------------------------------------------------------
# Plot: CV metric comparison
# ---------------------------------------------------------------------------

def _plot_cv_comparison(results, output_dir):
    rows = []
    for name, info in results.items():
        for metric, val in info["cv_metrics"].items():
            rows.append({"Model": name, "Metric": metric, "Score": val})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(data=df, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_title("Cross-Validation Metric Comparison (Regression + Classification)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(output_dir, "cv_metric_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved CV comparison → %s", path)
    return path


# ---------------------------------------------------------------------------
# Plot: Stage-1 score distribution + pass/fail histogram (NEW)
# ---------------------------------------------------------------------------

def _plot_score_distribution(y_score, y_class, output_dir):
    """Two-panel plot: score histogram + pass/fail bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1 – continuous score distribution
    ax1 = axes[0]
    ax1.hist(y_score, bins=30, color="#3b82f6", edgecolor="white", alpha=0.85)
    ax1.axvline(0.52, color="red", linestyle="--", linewidth=1.5, label="Pass threshold (0.52)")
    ax1.set_xlabel("Stage-1 Score")
    ax1.set_ylabel("Count")
    ax1.set_title("Distribution of Stage-1 Scores")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Panel 2 – pass / fail counts
    ax2 = axes[1]
    counts = pd.Series(y_class).value_counts().sort_index()
    labels = ["FAIL (0)", "PASS (1)"]
    colors = ["#ef4444", "#22c55e"]
    bars = ax2.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=colors, edgecolor="white")
    for bar, cnt in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                 str(cnt), ha="center", fontweight="bold")
    ax2.set_ylabel("Count")
    ax2.set_title("Pass / Fail Distribution")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(output_dir, "stage1_score_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved score distribution → %s", path)
    return path


# ---------------------------------------------------------------------------
# Feature importance helpers
# ---------------------------------------------------------------------------

def _sklearn_feature_importance(model, feature_names):
    estimator = model
    if hasattr(model, "named_steps"):
        estimator = list(model.named_steps.values())[-1]
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_).ravel()
    else:
        return pd.DataFrame()
    return pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)


def _shap_analysis(model, X, feature_names, output_dir, model_name, max_samples=200):
    if not _SHAP_AVAILABLE:
        return pd.DataFrame()
    estimator = model
    if hasattr(model, "named_steps"):
        estimator = list(model.named_steps.values())[-1]
    X_sample = X[:max_samples]
    try:
        if hasattr(estimator, "feature_importances_"):
            explainer = shap.TreeExplainer(estimator)
        else:
            explainer = shap.LinearExplainer(estimator, X_sample)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        fig, _ = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                          show=False, max_display=20)
        plt.title(f"SHAP Feature Importance – {model_name}")
        plt.tight_layout()
        path = os.path.join(output_dir, f"shap_{model_name.lower().replace(' ', '_')}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close("all")
        logger.info("Saved SHAP plot → %s", path)
        mean_abs = np.abs(shap_values).mean(axis=0)
        return pd.DataFrame(
            {"feature": feature_names, "mean_abs_shap": mean_abs}
        ).sort_values("mean_abs_shap", ascending=False)
    except Exception as exc:
        logger.warning("SHAP analysis failed for %s: %s", model_name, exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_and_explain(
    results: Dict[str, Dict[str, Any]],
    X: pd.DataFrame | np.ndarray,
    y_score: pd.Series | np.ndarray,
    y_class: pd.Series | np.ndarray,
    feature_names: List[str],
    output_dir: str = "outputs",
    primary_model: str = "Reg_GradientBoosting",
) -> Dict[str, Any]:
    """
    Full evaluation for both regression and classification models.

    Parameters
    ----------
    results : dict
        Output of :func:`model_training.train_models`.
    X : array-like
        Feature matrix.
    y_score : array-like
        Continuous stage1_score.
    y_class : array-like
        Binary PASS_STAGE1.
    feature_names : list[str]
    output_dir : str
    primary_model : str
        Model name for SHAP analysis.

    Returns
    -------
    dict with metrics_summary, feature_importance, plots
    """
    os.makedirs(output_dir, exist_ok=True)
    X_arr = np.asarray(X, dtype=float)
    y_s = np.asarray(y_score, dtype=float).ravel()
    y_c = np.asarray(y_class, dtype=int).ravel()

    # ---- 1. Metric summary table -------------------------------------------
    summary_rows = []
    for name, info in results.items():
        row = {"model": name, "task": info["task"]}
        row.update(info["cv_metrics"])
        summary_rows.append(row)
    metrics_df = pd.DataFrame(summary_rows)
    logger.info("CV metrics summary prepared (%d models).", len(metrics_df))

    # ---- 2. Classification reports ------------------------------------------
    for name, info in results.items():
        if info["task"] != "classification":
            continue
        model = info["model"]
        y_pred = model.predict(X_arr)
        logger.info(
            "\n%s – Full-Data Classification Report:\n%s",
            name, classification_report(y_c, y_pred, zero_division=0),
        )

    # ---- 3. ROC curves ------------------------------------------------------
    plots: list[str] = []
    plots.append(_plot_roc_curves(results, X_arr, y_c, output_dir))
    plots.append(_plot_cv_comparison(results, output_dir))

    # ---- 4. Score distribution + pass/fail histogram (NEW) ------------------
    plots.append(_plot_score_distribution(y_s, y_c, output_dir))

    # ---- 5. Feature importance (sklearn) ------------------------------------
    importance_frames = {}
    for name, info in results.items():
        fi = _sklearn_feature_importance(info["model"], feature_names)
        if not fi.empty:
            importance_frames[name] = fi
            fi_path = os.path.join(output_dir, f"feature_importance_{name}.csv")
            fi.to_csv(fi_path, index=False)
            logger.info("Saved feature importance → %s", fi_path)

    # ---- 6. SHAP (primary model) --------------------------------------------
    shap_df = pd.DataFrame()
    if primary_model in results:
        shap_df = _shap_analysis(
            results[primary_model]["model"], X_arr, feature_names,
            output_dir, primary_model,
        )
        if not shap_df.empty:
            shap_path = os.path.join(output_dir, "shap_importance.csv")
            shap_df.to_csv(shap_path, index=False)
            logger.info("Saved SHAP importance → %s", shap_path)

    best_importance = (
        shap_df if not shap_df.empty
        else importance_frames.get(primary_model, pd.DataFrame())
    )

    # ---- 7. Top features bar chart ------------------------------------------
    if not best_importance.empty:
        col_name = "mean_abs_shap" if "mean_abs_shap" in best_importance.columns else "importance"
        top = best_importance.head(20)
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(top["feature"], top[col_name])
        ax.set_xlabel("Importance")
        ax.set_title(f"Top 20 Features – {primary_model}")
        ax.invert_yaxis()
        fig.tight_layout()
        bar_path = os.path.join(output_dir, "top_features.png")
        fig.savefig(bar_path, dpi=150)
        plt.close(fig)
        plots.append(bar_path)

    return {
        "metrics_summary": metrics_df,
        "feature_importance": best_importance,
        "plots": plots,
    }


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from data_collection import collect_data
    from feature_engineering import engineer_features
    from label_generation import generate_labels
    from model_training import train_models

    raw = collect_data(mp_api_key=os.getenv("MP_API_KEY"))
    labelled = generate_labels(raw)
    X, feat_names = engineer_features(labelled)
    y_score = labelled["stage1_score"]
    y_class = labelled["PASS_STAGE1"]
    results = train_models(X, y_score, y_class)
    evaluate_and_explain(results, X, y_score, y_class, feat_names)
