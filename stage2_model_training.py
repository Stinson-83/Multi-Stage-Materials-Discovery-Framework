"""
stage2_model_training.py
========================
Stage 2 – Model Training Module

Trains four models for the substrate–coating compatibility task:

* **Regression** (target: ``physics_score``):
  - RandomForest regressor
  - GradientBoosting regressor

* **Classification** (target: ``PASS_STAGE2``):
  - RandomForest classifier
  - GradientBoosting classifier

All models are evaluated with stratified / standard 5-fold
cross-validation.

Regression metrics : RMSE, R²
Classification metrics : Accuracy, F1, ROC_AUC

Handles edge cases where one class may be missing (e.g. 100% pass).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import cross_val_predict, StratifiedKFold, KFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Capacity-constrained hyper-parameters to avoid leakage
# ---------------------------------------------------------------------------
_RF_PARAMS = dict(n_estimators=150, max_depth=4, random_state=42, n_jobs=-1)
_GB_PARAMS = dict(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_models(
    X: pd.DataFrame,
    y_score: pd.Series,
    y_class: pd.Series,
    cv_folds: int = 5,
    output_dir: Optional[str] = None,
) -> dict:
    """
    Train regression + classification models with cross-validation.

    Handles single-class edge cases gracefully by skipping classification
    if only one class is present. 
    """
    results: dict = {}

    # ------------------------------------------------------------------
    # Model definitions
    # ------------------------------------------------------------------
    reg_models = {
        "Reg_RandomForest": RandomForestRegressor(**_RF_PARAMS),
        "Reg_GradientBoosting": GradientBoostingRegressor(**_GB_PARAMS),
    }
    clf_models = {
        "Clf_RandomForest": RandomForestClassifier(**_RF_PARAMS),
        "Clf_GradientBoosting": GradientBoostingClassifier(**_GB_PARAMS),
    }

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # ------------------------------------------------------------------
    # Regression models
    # ------------------------------------------------------------------
    for name, model in reg_models.items():
        logger.info("Training %s (%d-fold CV) …", name, cv_folds)

        cv_preds = cross_val_predict(model, X, y_score, cv=kf)

        rmse = float(np.sqrt(mean_squared_error(y_score, cv_preds)))
        r2 = float(r2_score(y_score, cv_preds))

        logger.info("  %s  →  RMSE=%.4f  R²=%.4f", name, rmse, r2)

        # Fit on full data for downstream ranking
        model.fit(X, y_score)

        results[name] = {
            "model": model,
            "cv_metrics": {"RMSE": rmse, "R2": r2},
            "cv_predictions": cv_preds,
        }

    # ------------------------------------------------------------------
    # Classification models  (skip if single-class)
    # ------------------------------------------------------------------
    n_classes = len(np.unique(y_class))
    if n_classes < 2:
        logger.warning(
            "⚠  Only %d class(es) found in y_class — skipping classification models. "
            "This usually means the label threshold is too lenient (all PASS) "
            "or too strict (all FAIL).",
            n_classes,
        )
        # Create dummy classifier results so downstream code doesn't break
        for name, model in clf_models.items():
            model.fit(X, y_class)
            results[name] = {
                "model": model,
                "cv_metrics": {"Accuracy": 1.0 if n_classes == 1 else 0.0,
                               "F1": float("nan"), "ROC_AUC": float("nan")},
                "cv_predictions": y_class.values.copy(),
                "cv_proba": None,
            }
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            for name, info in results.items():
                path = os.path.join(output_dir, f"model_stage2_{name}.joblib")
                joblib.dump(info["model"], path)
                logger.info("Saved model → %s", path)
        return results

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    for name, model in clf_models.items():
        logger.info("Training %s (%d-fold CV) …", name, cv_folds)

        cv_preds = cross_val_predict(model, X, y_class, cv=skf)
        cv_proba = cross_val_predict(
            model, X, y_class, cv=skf, method="predict_proba"
        )

        acc = float(accuracy_score(y_class, cv_preds))
        f1 = float(f1_score(y_class, cv_preds, zero_division=0))

        # ROC AUC requires probability of the positive class
        try:
            if cv_proba.ndim == 2 and cv_proba.shape[1] >= 2:
                roc = float(roc_auc_score(y_class, cv_proba[:, 1]))
            else:
                roc = float("nan")
        except (ValueError, IndexError):
            roc = float("nan")

        logger.info("  %s  →  Accuracy=%.4f  F1=%.4f  ROC_AUC=%.4f", name, acc, f1, roc)

        # Fit on full data
        model.fit(X, y_class)

        results[name] = {
            "model": model,
            "cv_metrics": {"Accuracy": acc, "F1": f1, "ROC_AUC": roc},
            "cv_predictions": cv_preds,
            "cv_proba": cv_proba,
        }

    # ------------------------------------------------------------------
    # Persist models
    # ------------------------------------------------------------------
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for name, info in results.items():
            path = os.path.join(output_dir, f"model_stage2_{name}.joblib")
            joblib.dump(info["model"], path)
            logger.info("Saved model → %s", path)

    return results


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from stage2_dataset_builder import build_dataset
    from stage2_feature_engineering import engineer_stage2_features
    from stage2_label_generation import generate_stage2_labels

    pairs = build_dataset()
    X, _ = engineer_stage2_features(pairs)
    labelled = generate_stage2_labels(pairs, X)
    results = train_models(
        X, labelled["physics_score"], labelled["PASS_STAGE2"],
        output_dir="outputs_stage2",
    )
    for name, info in results.items():
        print(f"{name}: {info['cv_metrics']}")
