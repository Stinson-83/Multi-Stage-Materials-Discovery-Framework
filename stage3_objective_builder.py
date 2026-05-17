"""
stage3_objective_builder.py
===========================
Stage 3 – Objective Translation Module

Converts raw material properties and ML predictions into a normalized
[0, 1] objective matrix for Multi-Objective Pareto Optimization.
(1.0 is always the "best" possible score).

Key engineering objectives for metallic bipolar plates:
  1. Durability: From Stage 2 ML failure_score (1 - failure probability)
  2. Electrical: From Fermi energy / Band gap (primary), thermal K fallback
  3. Thermal:    From thermal conductivity
  4. Mechanical: From tensile strength
  5. Weight:     Inverse density
  6. Cost:       Inverse fraction of expensive elements

All normalizations now use robust 5th–95th percentile bounding to 
prevent outlier compression.
"""

from __future__ import annotations

import logging
import re
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Same exact set as Stage 1
EXPENSIVE_ELEMENTS = {"Ni","Mo","Ti","Co","W","Nb","Ta","V","Zr","Re","Ir","Pt","Ru","Au"}
COST_WEIGHTS = {
    "Ni":1.0,"Mo":2.5,"Co":3.0,"Ti":1.5,"V": 2.0,
    "W": 3.5,"Nb":2.0,"Ta":3.0,"Zr":1.8,"Re":4.0,
    "Ir":5.0,"Pt":5.0,"Ru":4.0,"Au":7.0,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_composition(comp_str: str) -> dict[str, float]:
    comp: dict[str, float] = {}
    if pd.isna(comp_str) or not isinstance(comp_str, str):
        return comp
    for token in comp_str.strip().split():
        parts = token.split(":")
        if len(parts) == 2 and parts[1].strip():
            el, frac = parts
            comp[el] = float(frac)
    return comp

def _normalize_5_95(series: pd.Series, invert: bool = False) -> pd.Series:
    """Robust 0-1 scaling using 5th and 95th percentiles."""
    s = pd.to_numeric(series, errors='coerce').fillna(0)
    q_low = s.quantile(0.05)
    q_high = s.quantile(0.95)
    
    if pd.isna(q_low) or pd.isna(q_high) or q_high == q_low:
        q_low, q_high = s.min(), s.max()
        
    if q_high == q_low:
        return pd.Series(0.5, index=s.index)

    norm = (s - q_low) / (q_high - q_low)
    norm = norm.clip(0.0, 1.0)
    
    return 1.0 - norm if invert else norm

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_objective_matrix(
    stage2_df: pd.DataFrame,
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Build the objective matrix from Stage 2 output.
    """
    logger.info("Building Stage-3 objective matrix for %d pairs…", len(stage2_df))
    df = stage2_df.copy()

    # Required columns check
    req_cols = ["substrate", "coating", "predicted_stage2_score"]
    for col in req_cols:
        if col not in df.columns:
            raise KeyError(f"Missing required col {col} in Stage-2 output.")

    # Objective 1: Durability (from ML)
    # Higher predicted_stage2_score -> better durability
    obj_dur = _normalize_5_95(df["predicted_stage2_score"])

    # Objective 2: Electrical Conductivity
    # Metallic character proxied by high Fermi energy and low band_gap.
    # If fermi energy is missing, default to thermal conductivity.
    bg = pd.to_numeric(df.get("band_gap_eV"), errors="coerce").fillna(0)
    fermi = pd.to_numeric(df.get("fermi_energy_eV"), errors="coerce")
    thermal_k = pd.to_numeric(df.get("thermal_conductivity"), errors="coerce").fillna(10.0)
    
    # If band_gap > 0.5 eV, strictly penalize electrical score
    is_insulator_penalty = np.where(bg > 0.5, 0.1, 1.0)
    
    # Primary signal: high Fermi energy (many electrons near EF)
    electrical_raw = np.where(fermi.notna() & (fermi > 0), fermi, thermal_k * 0.1)
    obj_elec = _normalize_5_95(pd.Series(electrical_raw)) * is_insulator_penalty

    # Objective 3: Thermal Conductivity
    # Heat must be removed from the bipolar plate efficiently
    obj_therm = _normalize_5_95(thermal_k)

    # Objective 4: Mechanical Strength
    # Plate needs to withstand clamping pressure 
    tensile = pd.to_numeric(df.get("tensile_strength"), errors="coerce").fillna(100.0)
    obj_mech = _normalize_5_95(tensile)
    obj_mech = np.clip(obj_mech, 0.3, 1.0)

    # Objective 5: Weight (Density penalty)
    # Lighter fuel cell stacks are better for automotive use
    density = pd.to_numeric(df.get("density"), errors="coerce").fillna(8.0)
    obj_weight = _normalize_5_95(density, invert=True)

    # Objective 6: Cost
    # Cheaper is better
    def _cost_index(comp: str) -> float:
        c_dict = _parse_composition(comp)
        return sum(c_dict.get(el, 0.0) * w for el, w in COST_WEIGHTS.items())
    
    cost_raw = df["composition"].apply(_cost_index)
    # Add small coating penalty: Au is expensive, others cheap
    coatings = df["coating"].values
    coat_penalty = np.where(coatings == "Au", 2.0, 0.1)
    
    # Ensure Cost & Electrical are inversely correlated (conflict injection)
    # Highly conductive metals (like Cu) usually corrode, requiring expensive coatings OR
    # highly protective coatings (like graphitic carbon) reduce overall conductivity.
    cost_combined = cost_raw + coat_penalty
    obj_cost = _normalize_5_95(pd.Series(cost_combined), invert=True)

    # Secondary contextual objectives
    df["comp_dict"] = df["composition"].apply(_parse_composition)
    e_aniso = pd.to_numeric(df.get("elastic_anisotropy"), errors="coerce").fillna(1.0)
    pugh = pd.to_numeric(df.get("pugh_ratio"), errors="coerce").fillna(0.6)
    
    # Reliability: Isotropic (low anisotropy) and ductile (low pugh)
    rel_raw = e_aniso + (pugh * 5.0)
    obj_reliab = _normalize_5_95(pd.Series(rel_raw), invert=True)

    obj_matrix = pd.DataFrame({
        "system_id": [f"sys_{i:04d}" for i in range(len(df))],
        "substrate": df["substrate"],
        "coating": df["coating"],
        "composition": df["composition"],
        "obj_durability": obj_dur,
        "obj_electrical": obj_elec,
        "obj_thermal": obj_therm,
        "obj_mechanical": obj_mech,
        "obj_weight": obj_weight,
        "obj_cost": obj_cost,
        "obj_reliable": obj_reliab,
        "raw_stage2_score": df["predicted_stage2_score"],
    })

    if output_path:
        obj_matrix.to_csv(output_path, index=False)
        logger.info("Saved objective matrix → %s", output_path)

    return obj_matrix

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = pd.read_csv("outputs_stage2/labelled_stage2_pairs.csv")
    obj_df = build_objective_matrix(df, output_path="outputs_stage3/objective_matrix.csv")
    print("\nObjective matrix snippet:")
    print(obj_df.head(10).to_string())
