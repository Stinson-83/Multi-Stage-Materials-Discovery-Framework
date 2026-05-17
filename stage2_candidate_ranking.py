"""
stage2_candidate_ranking.py
===========================
Stage 2 – Candidate Ranking Module

Computes a composite ranking score for each substrate–coating pair
and exports the final sorted shortlist.

This blends the regression model's continuous quality estimate with
the deterministic physics-based calculation, ensuring physical 
plausibility while leveraging ML pattern recognition.
"""

from __future__ import annotations

import logging
import os
from typing import Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def rank_candidates(
    reg_model,
    clf_model,
    df_labelled: pd.DataFrame,
    X: pd.DataFrame,
    system_score: Optional[str] = None, 
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Rank substrate–coating pairs by predicted compatibility.

    Parameters
    ----------
    reg_model
        Fitted regression model (predicts ``stage2_score``).
    clf_model
        Fitted classification model (predicts ``PASS_STAGE2``).
    df_labelled : pd.DataFrame
        Labelled pair dataset (for substrate/coating metadata).
    X : pd.DataFrame
        Feature matrix aligned with *df_labelled*.
    output_path : str, optional
        Path to save the final CSV.

    Returns
    -------
    pd.DataFrame
        Sorted DataFrame with ranking columns.
    """
    logger.info("Ranking %d substrate–coating pairs …", len(X))

    predicted_score = reg_model.predict(X)
    proba = clf_model.predict_proba(X)
    if proba.ndim == 2 and proba.shape[1] >= 2:
        clf_proba = proba[:, 1]
    else:
        # Single-class model - use the regression score as fallback
        clf_proba = predicted_score

    ranked = df_labelled[["substrate", "coating"]].copy()
    ranked["predicted_stage2_score"] = predicted_score
    ranked["physics_score"] = df_labelled["physics_score"].values

    # --- Mechanical score (normalized) ---
    ts = pd.to_numeric(df_labelled["tensile_strength"], errors="coerce").fillna(0)

    # normalize roughly (scale based on your data range)
    mechanical_score = ts / (ts.max() + 1e-6)
    mechanical_score = np.clip(mechanical_score, 0, 1)

    df_labelled["mechanical_score"] = mechanical_score

    mechanical_penalty = np.clip(0.5 - df_labelled["mechanical_score"], 0, 1)
    # Add system score if available
    if system_score is not None:
        ranked["system_score"] = system_score
    else:
        ranked["system_score"] = 0.0
    ranked["rank_score"] = (
        0.4 * ranked["predicted_stage2_score"]
        + 0.3 * ranked["physics_score"]
        + 0.2 * clf_proba
        + 0.1 * ranked["system_score"]
        - 0.1 * mechanical_penalty
    )

    ranked.sort_values("rank_score", ascending=False, inplace=True)
    ranked.reset_index(drop=True, inplace=True)

    # Keep top 25% of candidates
    top_fraction = 0.25
    top_k = max(int(len(ranked) * top_fraction), 10)
    ranked = ranked.head(top_k).copy()
    ranked.reset_index(drop=True, inplace=True)
    ranked.index += 1  # 1-based rank
    ranked.index.name = "rank"

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        ranked.to_csv(output_path)
        logger.info("Saved final candidate ranking → %s", output_path)

    return ranked


def print_top_candidates(ranked: pd.DataFrame, n: int = 10) -> None:
    """Pretty-print the top-N substrate–coating systems."""
    top = ranked.head(n)
    header = (
        f"\n{'Rank':<6}{'Substrate':<35}{'Coating':<18}"
        f"{'Pred Score':>12}{'Physics Sc':>12}{'Rank Score':>12}"
    )
    print(header)
    print("─" * len(header))
    for rank, row in top.iterrows():
        print(
            f"{rank:<6}{row['substrate']:<35}{row['coating']:<18}"
            f"{row['predicted_stage2_score']:>12.4f}"
            f"{row['physics_score']:>12.4f}"
            f"{row['rank_score']:>12.4f}"
        )
    print()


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
    X, _ = engineer_features(pairs)
    labelled = generate_labels(pairs, X)
    results = train_models(X, labelled["stage2_score"], labelled["PASS_STAGE2"])
    ranked = rank_candidates(
        results["Reg_GradientBoosting"]["model"],
        results["Clf_GradientBoosting"]["model"],
        labelled, X,
        output_path="outputs_stage2/final_substrate_coating_candidates.csv",
    )
    print_top_candidates(ranked)
