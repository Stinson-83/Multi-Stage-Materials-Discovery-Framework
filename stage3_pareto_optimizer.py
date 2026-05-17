"""
stage3_pareto_optimizer.py
==========================
Stage 3 – Pareto Optimization Module

Computes the Pareto front of non-dominated material systems across
6 competing engineering objectives:
    V = (Durability, Electrical, Thermal, Mechanical, Weight, Cost)

A system dominates another if it is better or equal in ALL objectives,
and strictly better in at least one. By identifying the Pareto front,
we discard objectively inferior systems while preserving trade-offs
(e.g., highly durable but heavy vs. light but fragile).

Also computes a balanced score (weighted sum) to rank the front
and guards against "Pareto collapse" (>80% candidates on the front).
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Definition of Objectives (Larger is better for all)
# ---------------------------------------------------------------------------

OBJECTIVE_COLS = [
    "obj_durability",
    "obj_electrical",
    "obj_thermal",
    "obj_mechanical",
    "obj_weight",
    "obj_cost",
]

# Weights for final ranked list sorting (must sum to 1.0)
WEIGHTS = {
    "obj_durability": 0.25,  # Needs to survive acidic fuel cell environment
    "obj_electrical": 0.20,  # Needs to conduct electrons efficiently
    "obj_thermal":    0.15,  # Needs to dissipate reaction heat
    "obj_mechanical": 0.15,  # Needs to withstand clamping pressure
    "obj_weight":     0.10,  # Lighter stacks for transport apps
    "obj_cost":       0.15,  # Commercial viability
}

# ---------------------------------------------------------------------------
# Pareto Logic
# ---------------------------------------------------------------------------

def _dominates(a: np.ndarray, b: np.ndarray, epsilon: float = 0.03) -> bool:
    """
    Check if vector `a` ε-dominates vector `b`.
    (Larger is better for all objectives).
    
    ε-dominance requires a to be better by at least epsilon
    in the strictly-better dimension, preventing trivially
    non-dominated solutions from inflating the Pareto front.
    """
    return np.all(a >= b) and np.any(a > b + epsilon)


def compute_pareto_front(
    df: pd.DataFrame,
    objective_cols: List[str] = OBJECTIVE_COLS,
) -> Tuple[pd.DataFrame, float]:
    """
    Identify non-dominated rows using O(N^2) comparison.
    Since N is typically 200–500 pairs, O(N^2) is extremely fast.
    """
    logger.info("Computing Pareto front for %d systems…", len(df))
    n = len(df)
    
    # Extract objective matrix
    missing = [c for c in objective_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing objective columns: {missing}")

    obj_matrix = df[objective_cols].values
    
    is_pareto = np.ones(n, dtype=bool)
    
    # O(N^2) domination check
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(obj_matrix[j], obj_matrix[i]):
                is_pareto[i] = False
                break  # Once dominated, no need to check further

    front_df = df[is_pareto].copy()
    pareto_fraction = len(front_df) / n
    
    logger.info("Found %d Pareto-optimal systems (%.1f%% of candidates).", 
                len(front_df), pareto_fraction * 100)
    
    # Enforce coating diversity: max 4 systems per coating on the front
    if "coating" in front_df.columns:
        diverse_rows = []
        coat_counts = {}
        for idx, row in front_df.iterrows():
            coat = row.get("coating", "")
            coat_counts[coat] = coat_counts.get(coat, 0) + 1
            if coat_counts[coat] <= 4:
                diverse_rows.append(idx)
        if len(diverse_rows) < len(front_df):
            removed = len(front_df) - len(diverse_rows)
            front_df = front_df.loc[diverse_rows]
            logger.info("Coating diversity filter: removed %d redundant systems (max 4 per coating)", removed)
    
    pareto_fraction = len(front_df) / n
    
    if pareto_fraction > 0.5:
        logger.warning(
            "Pareto front still large (%.1f%%). Consider strengthening objective conflicts.",
            pareto_fraction * 100
        )

    return front_df, pareto_fraction


def _balanced_score(row: pd.Series) -> float:
    """Calculate weighted sum of objectives."""
    return sum(row[col] * weight for col, weight in WEIGHTS.items() if col in row)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def optimize_systems(
    obj_df: pd.DataFrame,
    output_front_path: str | None = None,
    output_ranked_path: str | None = None,
) -> pd.DataFrame:
    """
    Run Pareto optimization and rank the non-dominated set.
    """
    df = obj_df.copy()

    # 1. Compute Pareto Front
    front_df, frac = compute_pareto_front(df)

    # 2. Compute balanced rank score for the front
    front_df["balanced_score"] = front_df.apply(_balanced_score, axis=1)

    # 3. Sort by balanced score descending
    front_df.sort_values(by="balanced_score", ascending=False, inplace=True)
    front_df.reset_index(drop=True, inplace=True)
    front_df.index = range(1, len(front_df) + 1)
    front_df.index.name = "rank"

    # Log summary
    logger.info("Top 5 Balanced Systems on Pareto Front:")
    for i in range(1, min(6, len(front_df) + 1)):
        row = front_df.loc[i]
        logger.info(
            "  %d. %s + %s (Score: %.3f | Dur: %.2f, Elec: %.2f, Therm: %.2f, Mech: %.2f, Cost: %.2f)",
            i, row["substrate"], row["coating"], row["balanced_score"],
            row["obj_durability"], row["obj_electrical"], row["obj_thermal"],
            row["obj_mechanical"], row["obj_cost"],
        )

    if output_front_path:
        front_df.to_csv(output_front_path)
        logger.info("Saved Pareto front → %s", output_front_path)
        
    if output_ranked_path:
        # Save a condensed summary
        cols = [
            "system_id", "substrate", "coating", "balanced_score",
            "obj_durability", "obj_electrical", "obj_thermal", 
            "obj_mechanical", "obj_weight", "obj_cost"
        ]
        front_df[cols].to_csv(output_ranked_path)
        logger.info("Saved ranked summary → %s", output_ranked_path)

    return front_df

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = pd.read_csv("outputs_stage3/objective_matrix.csv")
    front = optimize_systems(df, output_front_path="outputs_stage3/pareto_front.csv")
    print(f"\nFinal Systems: {len(front)}")
