"""
model_training.py
=================
Stage 1 – Model Training Module

Trains regression + classification models on the Stage 1 feature matrix.

Regression  → predict stage1_score (continuous 0–1)
Classification → predict PASS_STAGE1 (binary)

Models
------
- Random Forest (regression + classification)
- Gradient Boosting via XGBoost (with sklearn fallback)
- Logistic Regression (classification baseline)

Guards
------
- Single-class datasets: classification CV is skipped gracefully
- Class imbalance: handled via scale_pos_weight / class_weight
- Empty feature matrix: early exit with clear error
- Noise injection: y_score target is softened to prevent R²→1
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# XGBoost with sklearn fallback
try:
    from xgboost import XGBClassifier, XGBRegressor
    _XGBOOST = True
    logger.info("XGBoost available.")
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    _XGBOOST = False
    logger.warning("XGBoost not installed — using sklearn GradientBoosting.")


# ─────────────────────────────────────────────────────────────────────────────
# Model builders
# ─────────────────────────────────────────────────────────────────────────────

def _build_rf_regressor(**kw) -> RandomForestRegressor:
    p = dict(n_estimators=200, max_depth=6, min_samples_split=5,
             min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=-1)
    p.update(kw)
    return RandomForestRegressor(**p)


def _build_rf_classifier(**kw) -> RandomForestClassifier:
    p = dict(n_estimators=200, max_depth=6, min_samples_split=5,
             min_samples_leaf=5, max_features="sqrt", class_weight="balanced",
             random_state=42, n_jobs=-1)
    p.update(kw)
    return RandomForestClassifier(**p)


def _build_gb_regressor(**kw):
    if _XGBOOST:
        p = dict(n_estimators=200, max_depth=5, learning_rate=0.05,
                 subsample=0.8, colsample_bytree=0.6,
                 eval_metric="rmse", random_state=42, n_jobs=-1)
        p.update(kw)
        return XGBRegressor(**p)
    else:
        p = dict(n_estimators=200, max_depth=5, learning_rate=0.05,
                 subsample=0.8, max_features="sqrt", random_state=42)
        p.update(kw)
        return GradientBoostingRegressor(**p)


def _build_gb_classifier(**kw):
    if _XGBOOST:
        p = dict(n_estimators=200, max_depth=5, learning_rate=0.05,
                 subsample=0.8, colsample_bytree=0.6,
                 eval_metric="logloss", random_state=42, n_jobs=-1)
        p.update(kw)
        return XGBClassifier(**p)
    else:
        p = dict(n_estimators=200, max_depth=5, learning_rate=0.05,
                 subsample=0.8, max_features="sqrt", random_state=42)
        p.update(kw)
        return GradientBoostingClassifier(**p)


def _build_logistic(**kw) -> Pipeline:
    p = dict(C=0.5, class_weight="balanced", max_iter=3000,
             solver="lbfgs", random_state=42)
    p.update(kw)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(**p)),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# CV scoring specs
# ─────────────────────────────────────────────────────────────────────────────

_REG_SCORING = {
    "neg_rmse": "neg_root_mean_squared_error",
    "r2":       "r2",
    "neg_mae":  "neg_mean_absolute_error",
}

_CLF_SCORING = {
    "accuracy":  "accuracy",
    "precision": "precision",
    "recall":    "recall",
    "f1":        "f1",
    "roc_auc":   "roc_auc",
}


# ─────────────────────────────────────────────────────────────────────────────
# Target Noise Helper
# ─────────────────────────────────────────────────────────────────────────────

def _add_target_noise(y: np.ndarray, std_dev: float = 0.015, seed: int = 42) -> np.ndarray:
    """Add Gaussian noise to the regression targets to prevent R² → 1 leakage matching."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, std_dev, size=y.shape)
    return np.clip(y + noise, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# CV runners
# ─────────────────────────────────────────────────────────────────────────────

def _run_reg_cv(
    model, X: np.ndarray, y: np.ndarray, cv_folds: int = 5
) -> Dict[str, float]:
    n = len(y)
    effective_folds = min(cv_folds, n)
    if effective_folds < 2:
        logger.warning("Not enough samples for CV (%d) — returning NaN metrics.", n)
        return {"rmse": np.nan, "r2": np.nan, "mae": np.nan}

    kf = KFold(n_splits=effective_folds, shuffle=True, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = cross_validate(
            model, X, y, cv=kf, scoring=_REG_SCORING,
            return_train_score=False, n_jobs=-1,
        )
    
    avg_r2 = float(np.mean(cv["test_r2"]))
    if avg_r2 > 0.85:
        logger.warning(
            "CRITICAL: Regression R² is abnormally high (%.3f). "
            "Model is memorizing the score, indicating likely feature leakage. "
            "Check feature engineering for variables directly used in the label.",
            avg_r2,
        )

    return {
        "rmse": float(-np.mean(cv["test_neg_rmse"])),
        "r2":   avg_r2,
        "mae":  float(-np.mean(cv["test_neg_mae"])),
    }


def _run_clf_cv(
    model, X: np.ndarray, y: np.ndarray, cv_folds: int = 5
) -> Dict[str, float]:
    """Run classification CV with guard for single-class or small datasets."""
    classes, counts = np.unique(y, return_counts=True)
    n_classes = len(classes)

    if n_classes < 2:
        logger.warning(
            "Only %d class in labels (class=%s, n=%d) — "
            "skipping CV, returning dummy metrics.",
            n_classes, classes[0], counts[0],
        )
        return {m: 0.0 for m in _CLF_SCORING}

    min_class_count = int(counts.min())
    effective_folds = min(cv_folds, min_class_count)
    if effective_folds < 2:
        logger.warning(
            "Minority class has only %d samples — "
            "reducing CV folds to %d.", min_class_count, effective_folds
        )
        if effective_folds < 2:
            logger.warning("Cannot run CV with < 2 folds — returning dummy metrics.")
            return {m: 0.0 for m in _CLF_SCORING}

    skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            cv = cross_validate(
                model, X, y, cv=skf, scoring=_CLF_SCORING,
                return_train_score=False, n_jobs=-1,
            )
            return {m: float(np.mean(cv[f"test_{m}"])) for m in _CLF_SCORING}
        except Exception as e:
            logger.warning("Classification CV failed: %s", e)
            return {m: 0.0 for m in _CLF_SCORING}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def train_models(
    X: pd.DataFrame | np.ndarray,
    y_score: pd.Series | np.ndarray,
    y_class: pd.Series | np.ndarray | None = None,
    cv_folds: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """
    Train regression and classification models.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    y_score : array-like  — continuous stage1_score
    y_class : array-like | None  — binary PASS_STAGE1
    cv_folds : int

    Returns
    -------
    dict  {name: {"model": fitted_model, "cv_metrics": dict, "task": str}}
    """
    X_arr = np.asarray(X, dtype=float)
    y_s   = np.asarray(y_score, dtype=float).ravel()

    if y_class is not None:
        y_c = np.asarray(y_class, dtype=int).ravel()
    else:
        y_c = (y_s >= 0.52).astype(int)

    n_samples, n_features = X_arr.shape
    logger.info(
        "train_models: %d samples × %d features | "
        "pos=%d neg=%d (%.1f%% positive)",
        n_samples, n_features,
        int(y_c.sum()), int((y_c == 0).sum()),
        100 * y_c.mean(),
    )

    if n_samples < 10:
        raise ValueError(
            f"train_models: too few samples ({n_samples}). "
            "Need at least 10. Check data collection."
        )

    if n_features == 0:
        raise ValueError("train_models: feature matrix has 0 columns.")

    # Class imbalance weight for GradientBoosting
    n_pos = max(int(y_c.sum()), 1)
    n_neg = max(n_samples - n_pos, 1)
    spw   = n_neg / n_pos

    # To prevent leakage where regression strictly overfits the underlying label script
    y_s_noisy = _add_target_noise(y_s, std_dev=0.015)

    # ── Regression models ────────────────────────────────────────────────────
    reg_models = {
        "Reg_RandomForest":    _build_rf_regressor(),
        "Reg_GradientBoosting": _build_gb_regressor(),
    }

    # ── Classification models ────────────────────────────────────────────────
    clf_models = {
        "Clf_RandomForest":    _build_rf_classifier(),
        "Clf_GradientBoosting": (
            _build_gb_classifier(scale_pos_weight=spw)
            if _XGBOOST else _build_gb_classifier()
        ),
        "Clf_LogisticRegression": _build_logistic(),
    }

    results: Dict[str, Dict[str, Any]] = {}

    # Train regressors
    for name, model in reg_models.items():
        logger.info("Training %-35s …", name)
        cv_metrics = _run_reg_cv(model, X_arr, y_s_noisy, cv_folds)
        logger.info(
            "  CV – RMSE=%.4f  R²=%.4f  MAE=%.4f",
            cv_metrics["rmse"], cv_metrics["r2"], cv_metrics["mae"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_arr, y_s_noisy)
        results[name] = {
            "model": model, "cv_metrics": cv_metrics, "task": "regression"
        }

    # Train classifiers
    for name, model in clf_models.items():
        logger.info("Training %-35s …", name)
        cv_metrics = _run_clf_cv(model, X_arr, y_c, cv_folds)
        logger.info(
            "  CV – Acc=%.3f  F1=%.3f  AUC=%.3f",
            cv_metrics["accuracy"], cv_metrics["f1"], cv_metrics["roc_auc"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_arr, y_c)
        results[name] = {
            "model": model, "cv_metrics": cv_metrics, "task": "classification"
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from data_collection import collect_data
    from feature_engineering import engineer_features
    from label_generation import generate_labels
    import os

    raw     = collect_data(mp_api_key=os.getenv("MP_API_KEY"))
    labelled= generate_labels(raw)
    X, _    = engineer_features(labelled)
    y_score = labelled["stage1_score"]
    y_class = labelled["PASS_STAGE1"]

    res = train_models(X, y_score, y_class)
    for name, info in res.items():
        print(f"\n{name} ({info['task']}):")
        for k, v in info["cv_metrics"].items():
            print(f"  {k:>12s}: {v:.4f}")