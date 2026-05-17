"""
stage2_evaluation.py
====================
Stage 2 – Evaluation & Visualisation Module

Generates diagnostic plots and exports cross-validation metrics for
the Stage-2 substrate–coating compatibility models.

Outputs
-------
* ``roc_curves_stage2.png``                    – ROC curves for classifiers
* ``feature_importance_stage2.png``             – top feature importances (regression)
* ``stage2_score_distribution.png``             – histogram of stage2_score by PASS/FAIL
* ``thermal_mismatch_vs_stage2_score.png``      – thermal stress vs compatibility
* ``corrosion_risk_vs_stage2_score.png``         – corrosion risk vs compatibility
* ``cv_metrics_stage2.csv``                     – tabulated CV metrics
"""

from __future__ import annotations

import logging
import os
from typing import Optional, List

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, roc_curve, auc

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_and_plot(
    results: dict,
    X: pd.DataFrame,
    y_score: pd.Series,
    y_class: pd.Series,
    feature_names: List[str],
    output_dir: str = "outputs_stage2",
    labelled: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Generate evaluation artefacts for Stage-2 models.

    Parameters
    ----------
    results : dict
        Model results dict from :func:`stage2_model_training.train_models`.
    X : pd.DataFrame
        Feature matrix.
    y_score : pd.Series
        Continuous target.
    y_class : pd.Series
        Binary target.
    feature_names : list[str]
        Feature column names.
    output_dir : str
        Directory for plots and metrics CSV.

    Returns
    -------
    pd.DataFrame
        Cross-validation metrics summary.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ==================================================================
    # 1. ROC Curves (classifiers only)
    # ==================================================================
    fig, ax = plt.subplots(figsize=(8, 6))
    clf_names = [n for n in results if n.startswith("Clf_")]
    has_roc = False
    for name in clf_names:
        info = results[name]
        proba = info.get("cv_proba")
        if proba is not None and proba.ndim == 2 and proba.shape[1] >= 2:
            try:
                fpr, tpr, _ = roc_curve(y_class, proba[:, 1])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc:.3f})")
                has_roc = True
            except (ValueError, IndexError):
                logger.warning("Could not compute ROC for %s", name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Stage-2  –  ROC Curves (Coating Compatibility)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    roc_path = os.path.join(output_dir, "roc_curves_stage2.png")
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    if has_roc:
        logger.info("Saved ROC curves → %s", roc_path)
    else:
        logger.warning("ROC curves empty (single-class or no probabilities)")

    # ==================================================================
    # 2. Feature Importance (best regression model)
    # ==================================================================
    reg_name = "Reg_GradientBoosting"
    if reg_name not in results:
        reg_name = [n for n in results if n.startswith("Reg_")][0]
    importances = results[reg_name]["model"].feature_importances_
    sorted_idx = np.argsort(importances)[::-1][:15]  # top 15

    fig, ax = plt.subplots(figsize=(10, 6))
    top_names = [feature_names[i] for i in sorted_idx]
    top_vals = importances[sorted_idx]
    colours = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_names)))
    ax.barh(range(len(top_names)), top_vals[::-1], color=colours[::-1])
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1])
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Stage-2 – Top Feature Importances ({reg_name})")
    ax.grid(axis="x", alpha=0.3)
    fi_path = os.path.join(output_dir, "feature_importance_stage2.png")
    fig.tight_layout()
    fig.savefig(fi_path, dpi=150)
    plt.close(fig)
    logger.info("Saved feature importance → %s", fi_path)

    # ==================================================================
    # 3. Score Distribution
    # ==================================================================
    fig, ax = plt.subplots(figsize=(8, 5))
    pass_scores = y_score[y_class == 1]
    fail_scores = y_score[y_class == 0]
    ax.hist(pass_scores, bins=20, alpha=0.65, label="PASS", color="#2ecc71", edgecolor="white")
    ax.hist(fail_scores, bins=20, alpha=0.65, label="FAIL", color="#e74c3c", edgecolor="white")
    ax.axvline(0.65, color="black", ls="--", lw=1.2, label="Threshold (0.65)")
    ax.set_xlabel("stage2_score")
    ax.set_ylabel("Count")
    ax.set_title("Stage-2  –  Score Distribution (PASS vs FAIL)")
    ax.legend()
    ax.grid(alpha=0.3)
    dist_path = os.path.join(output_dir, "stage2_score_distribution.png")
    fig.tight_layout()
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    logger.info("Saved score distribution → %s", dist_path)

    # ==================================================================
    # 4. Thermal Mismatch vs Stage-2 Score
    # ==================================================================
    if "thermal_stress_index" in X.columns:
        fig, ax = plt.subplots(figsize=(8, 6))
        colours_scatter = ["#2ecc71" if p == 1 else "#e74c3c" for p in y_class]
        ax.scatter(
            X["thermal_stress_index"], y_score,
            c=colours_scatter, alpha=0.6, edgecolors="white", s=50,
        )
        ax.set_xlabel("Thermal Stress Index  (E × Δα²)")
        ax.set_ylabel("stage2_score")
        ax.set_title("Stage-2  –  Thermal Stress vs Compatibility Score")
        ax.axhline(0.65, color="black", ls="--", lw=1, label="Pass threshold")
        ax.legend()
        ax.grid(alpha=0.3)
        tm_path = os.path.join(output_dir, "thermal_mismatch_vs_stage2_score.png")
        fig.tight_layout()
        fig.savefig(tm_path, dpi=150)
        plt.close(fig)
        logger.info("Saved thermal mismatch plot → %s", tm_path)

    # ==================================================================
    # 5. Corrosion Risk vs Stage-2 Score
    # ==================================================================
    if "corrosion_risk" in X.columns:
        fig, ax = plt.subplots(figsize=(8, 6))
        colours_scatter = ["#2ecc71" if p == 1 else "#e74c3c" for p in y_class]
        ax.scatter(
            X["corrosion_risk"], y_score,
            c=colours_scatter, alpha=0.6, edgecolors="white", s=50,
        )
        ax.set_xlabel("Corrosion Risk")
        ax.set_ylabel("stage2_score")
        ax.set_title("Stage-2  –  Corrosion Risk vs Compatibility Score")
        ax.axhline(0.65, color="black", ls="--", lw=1, label="Pass threshold")
        ax.legend()
        ax.grid(alpha=0.3)
        cr_path = os.path.join(output_dir, "corrosion_risk_vs_stage2_score.png")
        fig.tight_layout()
        fig.savefig(cr_path, dpi=150)
        plt.close(fig)
        logger.info("Saved corrosion risk plot → %s", cr_path)

    # ==================================================================
    # 4. Cross-validation metrics CSV
    # ==================================================================
    rows = []
    for name, info in results.items():
        row = {"model": name}
        row.update(info["cv_metrics"])
        rows.append(row)
    metrics_df = pd.DataFrame(rows)
    metrics_path = os.path.join(output_dir, "cv_metrics_stage2.csv")
    metrics_df.to_csv(metrics_path, index=False)
    logger.info("Saved CV metrics → %s", metrics_path)

    return metrics_df


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from stage2_dataset_builder import build_dataset
    from stage2_feature_engineering import engineer_features
    from stage2_label_generation import generate_labels
    from stage2_model_training import train_models

    pairs = build_dataset()
    X, names = engineer_features(pairs)
    labelled = generate_labels(pairs, X)
    results = train_models(X, labelled["stage2_score"], labelled["PASS_STAGE2"])
    metrics = evaluate_and_plot(results, X, labelled["stage2_score"], labelled["PASS_STAGE2"], names)
    print(metrics.to_string(index=False))
