"""
stage2_dataset_builder.py
=========================
Stage 2 – Dataset Generation Module

Loads the Stage-1 shortlist (ranked_candidates.csv), takes the top-N
substrates, and cross-joins them with a predefined set of protective
coatings relevant to PEM fuel-cell bipolar plates.

For each substrate the module recomputes composition-derived properties
(avg electronegativity, CTE) and estimates the substrate work function
from its band gap to support the Stage-2 failure model.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Coating property database
# ---------------------------------------------------------------------------

COATINGS: dict[str, dict[str, float]] = {
    "TiN":             {"E": 450, "CTE": 9.4,  "electronegativity": 1.5, "work_function": 4.5},
    "CrN":             {"E": 280, "CTE": 7.2,  "electronegativity": 1.6, "work_function": 4.6},
    "DLC":             {"E": 150, "CTE": 2.0,  "electronegativity": 2.5, "work_function": 4.7},
    "GraphiticCarbon": {"E": 20,  "CTE": 4.5,  "electronegativity": 2.5, "work_function": 5.0},
    "Au":              {"E": 78,  "CTE": 14.2, "electronegativity": 2.4, "work_function": 5.1},
    "Al2O3":           {"E": 380, "CTE": 8.0,  "electronegativity": 1.8, "work_function": 4.8},
    "SiC":             {"E": 410, "CTE": 4.0,  "electronegativity": 2.0, "work_function": 4.9},
    "WC":              {"E": 600, "CTE": 5.2,  "electronegativity": 2.2, "work_function": 5.0},
}
# ---------------------------------------------------------------------------
# Element-level reference data
# ---------------------------------------------------------------------------

_ELECTRONEGATIVITY: dict[str, float] = {
    "H": 2.20, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "Mg": 1.31,
    "Al": 1.61, "Si": 1.90, "Ti": 1.54, "V": 1.63, "Cr": 1.66,
    "Mn": 1.55, "Fe": 1.83, "Co": 1.88, "Ni": 1.91, "Cu": 1.90,
    "Zn": 1.65, "Zr": 1.33, "Nb": 1.60, "Mo": 2.16, "Ta": 1.50,
    "W": 2.36, "Au": 2.54, "Pt": 2.28, "Ir": 2.20, "Os": 2.20,
    "Ru": 2.20, "Rh": 2.28, "Pd": 2.20,
}

_CTE: dict[str, float] = {
    "H": 0.0, "B": 5.0, "C": 1.1, "N": 0.0, "O": 0.0, "Mg": 24.8,
    "Al": 23.1, "Si": 2.6, "Ti": 8.6, "V": 8.4, "Cr": 4.9,
    "Mn": 21.7, "Fe": 11.8, "Co": 13.0, "Ni": 13.4, "Cu": 16.5,
    "Zn": 30.2, "Zr": 5.7, "Nb": 7.3, "Mo": 4.8, "Ta": 6.3,
    "W": 4.5, "Au": 14.2, "Pt": 8.8, "Ir": 6.4, "Os": 5.1,
    "Rh": 8.2, "Pd": 11.8, "Ru": 6.4,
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

def _weighted_avg(comp: dict[str, float], lookup: dict[str, float]) -> float:
    vals, weights = [], []
    for el, frac in comp.items():
        if el in lookup:
            vals.append(lookup[el])
            weights.append(frac)
    if not vals:
        return np.nan
    vals = np.array(vals, dtype=float)
    weights = np.array(weights, dtype=float)
    weights /= weights.sum() + 1e-12
    return float(np.dot(weights, vals))

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_dataset(
    stage1_path: str = "outputs_stage1/ranked_candidates.csv",
    top_n: int = 120,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """Generate all substrate–coating pair combinations."""
    logger.info("Loading Stage-1 shortlist from %s", stage1_path)
    df = pd.read_csv(stage1_path)
    df = df.head(top_n).copy()
    logger.info("Selected top %d substrates", len(df))

    # Parse composition and derive electronegativity + CTE
    df["comp_dict"] = df["composition"].apply(_parse_composition)
    df["avg_electronegativity"] = df["comp_dict"].apply(
        lambda c: _weighted_avg(c, _ELECTRONEGATIVITY)
    )
    df["thermal_expansion"] = df["comp_dict"].apply(
        lambda c: _weighted_avg(c, _CTE)
    )

    # Estimate substrate work function using band gap proxy
    # W-F ≈ 4.8 - 0.4 × Eg for metals/semiconductors 
    df["substrate_work_function"] = df["band_gap_eV"].apply(
        lambda eg: 4.8 - 0.4 * eg if pd.notna(eg) else 4.5
    )

    col_map = {
        "material_name": "substrate",
        "E (GPa)": "youngs_modulus",
        "thermal_k (W/m·K)": "thermal_conductivity",
        "density (g/cm³)": "density",
        "tensile (MPa)": "tensile_strength",
    }
    df.rename(columns=col_map, inplace=True)

    substrate_cols = [
        "substrate", "material_id", "composition",
        "youngs_modulus", "thermal_conductivity", "density",
        "tensile_strength", "avg_electronegativity", "thermal_expansion",
        "substrate_work_function", "pugh_ratio", "elastic_anisotropy",
        "band_gap_eV", "fermi_energy_eV"
    ]
    df_sub = df[[c for c in substrate_cols if c in df.columns]].copy()

    # Cross-join with coatings
    rows = []
    for _, sub_row in df_sub.iterrows():
        for coat_name, coat_props in COATINGS.items():
            row = sub_row.to_dict()
            row["coating"] = coat_name
            row["coating_modulus"] = coat_props["E"]
            row["coating_CTE"] = coat_props["CTE"]
            row["coating_electronegativity"] = coat_props["electronegativity"]
            row["coating_work_function"] = coat_props["work_function"]
            rows.append(row)

    pairs = pd.DataFrame(rows)
    logger.info(
        "Generated %d substrate–coating pairs (%d substrates × %d coatings)",
        len(pairs), len(df_sub), len(COATINGS),
    )

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        pairs.to_csv(output_path, index=False)
        logger.info("Saved pairs dataset → %s", output_path)

    return pairs

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    pairs = build_dataset(output_path="outputs_stage2/substrate_coating_pairs.csv")
    print(pairs.head(10).to_string())
    print(f"\nTotal pairs: {len(pairs)}")
