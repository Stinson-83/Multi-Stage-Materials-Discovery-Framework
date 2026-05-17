"""
candidate_ranking.py
====================
Stage 1 – Candidate Ranking Module (v2)

Combines **regression** (predicted stage1_score) and **classification**
(pass probability) into a single rank score:

    rank_score = 0.7 × predicted_stage1_score + 0.3 × classification_probability

Output table schema
-------------------
    material_name | composition | predicted_stage1_score |
    classification_probability | rank_score | key_properties

Usage
-----
    from candidate_ranking import rank_candidates
    ranked = rank_candidates(reg_model, clf_model, df, X, feature_names)
"""

from __future__ import annotations

import logging
import os
from typing import Any, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def rank_candidates(
    reg_model: Any,
    clf_model: Any,
    raw_df: pd.DataFrame,
    X: pd.DataFrame | np.ndarray,
    feature_names: List[str],
    top_n: int = 50,
    w_reg: float = 0.7,
    w_clf: float = 0.3,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Rank materials using combined regression + classification scores.

    Parameters
    ----------
    reg_model : fitted regressor
        Predicts continuous stage1_score.
    clf_model : fitted classifier
        Predicts binary PASS_STAGE1 probability.
    raw_df : pd.DataFrame
        Original material property DataFrame (for display columns).
    X : array-like
        Feature matrix.
    feature_names : list[str]
    top_n : int
        Number of top candidates.
    w_reg, w_clf : float
        Weights for rank_score = w_reg × reg_pred + w_clf × clf_prob.
    output_path : str | None
        Save path for CSV.

    Returns
    -------
    pd.DataFrame  ranked candidate table.
    """
    X_arr = np.asarray(X, dtype=float)

    # Regression predictions (continuous 0–1)
    pred_score = np.clip(reg_model.predict(X_arr), 0.0, 1.0)

    # Classification probabilities
    if hasattr(clf_model, "predict_proba"):
        clf_prob = clf_model.predict_proba(X_arr)[:, 1]
    elif hasattr(clf_model, "decision_function"):
        raw_scores = clf_model.decision_function(X_arr)
        clf_prob = 1 / (1 + np.exp(-raw_scores))
    else:
        raise ValueError("clf_model does not support probability prediction.")

    # Combined rank score
    rank_score = w_reg * pred_score + w_clf * clf_prob
    
    # Calculate uncertainty spread (absolute diff between normalized reg and clf)
    uncertainty_spread = np.abs(pred_score - clf_prob)

    # Build output table
    out = pd.DataFrame({
        "material_name": raw_df["formula"].values
        if "formula" in raw_df.columns
        else raw_df.index.astype(str),
        "material_id": raw_df["material_id"].values
        if "material_id" in raw_df.columns
        else range(len(raw_df)),
        "composition": raw_df["composition"].apply(
            lambda c: _format_composition(c) if c is not None and str(c) != "None" else ""
        ).values
        if "composition" in raw_df.columns
        else "",
        "predicted_stage1_score": np.round(pred_score, 4),
        "classification_probability": np.round(clf_prob, 4),
        "rank_score": np.round(rank_score, 4),
        "uncertainty_spread": np.round(uncertainty_spread, 4),
    })

    # Guard against completely collapsed scores
    if out["rank_score"].std() < 1e-4:
         logger.warning("CRITICAL: All candidates have effectively the same rank_score! "
                        "The models may have collapsed or features were all NA.")

    # Key properties for quick reference
    key_cols = [
        ("thermal_conductivity_W_mK", "thermal_k (W/m·K)"),
        ("tensile_strength_MPa", "tensile (MPa)"),
        ("yield_strength_MPa", "yield (MPa)"),
        ("youngs_modulus_GPa", "E (GPa)"),
        ("density_g_cm3", "density (g/cm³)"),
        ("melting_temperature_K", "T_melt (K)"),
        ("pugh_ratio", "pugh_ratio"),
        ("elastic_anisotropy", "elastic_anisotropy"),
        ("band_gap_eV", "band_gap_eV"),
        ("fermi_energy_eV", "fermi_energy_eV"),
    ]
    for src_col, display_name in key_cols:
        if src_col in raw_df.columns:
            out[display_name] = raw_df[src_col].values

    # True labels if available
    if "stage1_score" in raw_df.columns:
        out["actual_stage1_score"] = raw_df["stage1_score"].values
    if "PASS_STAGE1" in raw_df.columns:
        out["actual_pass"] = raw_df["PASS_STAGE1"].values

    # Sort by rank_score descending
    out.sort_values("rank_score", ascending=False, inplace=True)
    out.reset_index(drop=True, inplace=True)

    ranked = out.head(top_n).copy()
    ranked.index = range(1, len(ranked) + 1)
    ranked.index.name = "rank"

    logger.info(
        "Top %d candidates (rank_score range: %.3f – %.3f)",
        len(ranked),
        ranked["rank_score"].min(),
        ranked["rank_score"].max(),
    )

    if output_path:
        ranked.to_csv(output_path)
        logger.info("Saved ranked candidates → %s", output_path)

    return ranked


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_composition(comp) -> str:
    if isinstance(comp, str):
        return comp
    if not isinstance(comp, dict):
        return str(comp)
    parts = []
    for el, frac in sorted(comp.items(), key=lambda x: -x[1]):
        if frac >= 0.01:
            parts.append(f"{el}:{frac:.2f}")
    return " ".join(parts)


def print_candidate_table(ranked: pd.DataFrame, max_rows: int = 20) -> None:
    """Pretty-print the candidate ranking table."""
    display_cols = [
        "material_name", "composition",
        "predicted_stage1_score", "classification_probability",
        "rank_score", "uncertainty_spread",
    ]
    for col in ranked.columns:
        if col not in display_cols and col not in (
            "material_id", "actual_pass", "actual_stage1_score"
        ):
            display_cols.append(col)

    try:
        from tabulate import tabulate
        print(tabulate(
            ranked[display_cols].head(max_rows),
            headers="keys", tablefmt="github", floatfmt=".4f", showindex=True,
        ))
    except ImportError:
        print(ranked[display_cols].head(max_rows).to_string())


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from data_collection import collect_data
    from feature_engineering import engineer_features
    from label_generation import generate_labels
    from model_training import train_models

    raw = collect_data(use_api=False)
    labelled = generate_labels(raw)
    X, feat_names = engineer_features(labelled)
    results = train_models(X, labelled["stage1_score"], labelled["PASS_STAGE1"])

    reg_model = results["Reg_GradientBoosting"]["model"]
    clf_model = results["Clf_GradientBoosting"]["model"]
    ranked = rank_candidates(reg_model, clf_model, labelled, X, feat_names,
                             output_path="candidates.csv")
    print_candidate_table(ranked)
