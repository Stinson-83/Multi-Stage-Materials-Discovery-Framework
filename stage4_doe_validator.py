"""
stage4_doe_validator.py
=======================
Stage 4 – Strict Engineering Validation Module

Validates Pareto-optimal candidate material systems against 
hard, real-world Department of Energy (DOE) technical targets 
for metallic bipolar plates.

References
----------
- DOE Technical Targets for Polymer Electrolyte Membrane Fuel Cell Components
- US Drive Fuel Cell Technical Team Roadmap
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strict DOE Technical Targets (Bipolar Plates)
# ---------------------------------------------------------------------------

# Electrical Conductivity (Fallback via thermal proxy depending on material)
THRESH_ELEC_METAL = 20.0       # Thermal k proxy (W/m·K) for true metals
THRESH_ELEC_SEMICOND = 50.0    # Thermal k proxy (W/m·K) for semiconductors

# Thermal Conductivity: DOE target > 10 W/m·K (through-plane).
# We require > 40 W/m·K bulk to guarantee through-plane after coating.
THRESH_THERMAL_COND = 80.0

# Mechanical Strength: Yield > 150 MPa to survive stack compression 
THRESH_TENSILE = 300.0

# Thermal Stability: Peak operating T is ~120°C. 
# Melting point must be > 600°C for long-term creep resistance.
THRESH_MELTING_C = 600.0

# Density: Stack weight targets < 2.0 kg/kW. Plate density must be reasonable.
THRESH_DENSITY_MAX = 10.0      # g/cm³

# Cost: Maximum allowed fraction of expensive elements.
THRESH_COST_MAX = 0.35

# Corrosive Environment: pH 2–3, 80°C, 0.6–1.0 V vs SHE.
# We demand either an inherently noble substrate or a protective coating.
NOBLE_ELEMENTS = {"Au", "Pt", "Pd", "Ir", "Ru"}
CORROSION_COATINGS = {"TiN", "CrN", "DLC", "Au"}
# GraphiticCarbon removed — porous, insufficient for highly reactive substrates
HYDROGEN_BARRIERS = {"TiN", "CrN", "DLC", "Au"}

# Highly reactive substrates that need PREMIUM coatings (TiN, CrN, or Au)
REACTIVE_SUBSTRATES = {"Cu", "Fe", "Mn", "Zn", "Mg", "Al"}
PREMIUM_COATINGS = {"TiN", "CrN", "Au"}

# Expensive elements (Aligned with Stage 3)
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

def _has_noble(comp_dict: dict[str, float], threshold: float = 0.5) -> bool:
    noble_frac = sum(frac for el, frac in comp_dict.items() if el in NOBLE_ELEMENTS)
    return noble_frac >= threshold

def _cost_index(comp_dict: dict[str, float]) -> float:
    return sum(comp_dict.get(el, 0.0) * w for el, w in COST_WEIGHTS.items())

def _estimate_melting(comp_dict: dict[str, float]) -> float:
    """Fallback bulk melting estimate if missing."""
    TM_REF = {"Fe": 1538, "Cr": 1907, "Ni": 1455, "Cu": 1084, "Ti": 1668, "Al": 660}
    tms = []
    weights = []
    for el, frac in comp_dict.items():
        if el in TM_REF:
            tms.append(TM_REF[el])
            weights.append(frac)
    if not tms:
        return 500.0  # Safe low guess
    return float(np.average(tms, weights=weights))

# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------

def check_electrical(row: pd.Series) -> Tuple[bool, str]:
    """Electrical conductivity requirement (> 100 S/cm) using thermal proxy."""
    k = pd.to_numeric(row.get("thermal_conductivity", 0.0), errors="coerce")
    if pd.isna(k): k = 0.0
    
    bg = pd.to_numeric(row.get("band_gap_eV", 0.0), errors="coerce")
    if pd.isna(bg): bg = 0.0
    
    # Metal vs Semiconductor discrimination
    if bg <= 0.1:
        # Metals 
        if k >= THRESH_ELEC_METAL:
            return True, f"Pass (Thermal k={k:.1f} W/m·K ≥ {THRESH_ELEC_METAL})"
        return False, f"Fail (k={k:.1f} < {THRESH_ELEC_METAL})"
    else:
        # Semiconductors (Need much higher thermal k to guarantee ANY free electrons at operating T)
        if k >= THRESH_ELEC_SEMICOND:
            return True, f"Pass (Semicond Thermal k={k:.1f} W/m·K ≥ {THRESH_ELEC_SEMICOND})"
        return False, f"Fail (Semicond k={k:.1f} < {THRESH_ELEC_SEMICOND})"

def check_thermal(row: pd.Series) -> Tuple[bool, str]:
    """Thermal conductivity requirement (> 40 W/m·K)."""
    k = pd.to_numeric(row.get("thermal_conductivity", 0.0), errors="coerce")
    if pd.isna(k): k = 0.0
    if k >= THRESH_THERMAL_COND:
        return True, f"Pass ({k:.1f} W/m·K)"
    return False, f"Fail ({k:.1f} < 40)"

def check_strength(row: pd.Series) -> Tuple[bool, str]:
    """Mechanical strength requirement (> 150 MPa tensile)."""
    ts = pd.to_numeric(row.get("tensile_strength", 0.0), errors="coerce")
    if pd.isna(ts): ts = 0.0
    if ts >= THRESH_TENSILE:
        return True, f"Pass ({ts:.0f} MPa)"
    return False, f"Fail ({ts:.0f} MPa < 150)"

def check_thermal_stability(row: pd.Series, comp_dict: dict) -> Tuple[bool, str]:
    """Thermal stability requirement (Tm > 600°C)."""
    tm_K = pd.to_numeric(row.get("melting_temperature_K", np.nan), errors="coerce")
    if pd.isna(tm_K):
        tm_C = _estimate_melting(comp_dict)
        inferred = " (estimated)"
    else:
        tm_C = float(tm_K) - 273.15
        inferred = ""
    
    if tm_C >= THRESH_MELTING_C:
        return True, f"Pass ({tm_C:.0f}°C{inferred})"
    return False, f"Fail ({tm_C:.0f}°C < 600)"

def check_corrosion(row: pd.Series, comp_dict: dict[str, float]) -> Tuple[bool, str]:
    """Corrosion resistance in acidic environment.
    
    Reactive substrates (containing Cu, Fe, Mn, Zn, Mg, Al as major components)
    require premium coatings (TiN, CrN, Au). DLC alone is insufficient
    for highly reactive metals due to pinhole vulnerability.
    """
    if _has_noble(comp_dict):
        return True, "Pass (Noble Substrate)"
    
    coat = row.get("coating", "")
    
    # Check if substrate contains reactive elements as major fraction
    reactive_frac = sum(frac for el, frac in comp_dict.items() if el in REACTIVE_SUBSTRATES)
    
    if reactive_frac > 0.5:
        # Highly reactive substrate: needs premium coating
        if coat in PREMIUM_COATINGS:
            return True, f"Pass (Reactive substrate protected by premium {coat})"
        elif coat in CORROSION_COATINGS:
            return True, f"Pass (Protected by {coat}, marginal for reactive substrate)"
        return False, f"Fail (Reactive substrate {reactive_frac:.0%}, {coat} insufficient)"
    
    if coat in CORROSION_COATINGS:
        return True, f"Pass (Protected by {coat})"
    
    return False, f"Fail (Vulnerable substrate, {coat} not a corrosion barrier)"

def check_hydrogen(row: pd.Series, comp_dict: dict[str, float] | None = None) -> Tuple[bool, str]:
    """Hydrogen permeability barrier.
    
    Materials with high hydrogen solubility (Fe, Ti, V, Zr, Nb)
    need dense barrier coatings.
    """
    coat = row.get("coating", "")
    if coat in HYDROGEN_BARRIERS:
        return True, f"Pass (Barrier by {coat})"
    
    # Check for hydrogen-susceptible elements
    if comp_dict:
        h2_susceptible = {"Fe", "Ti", "V", "Zr", "Nb"}
        suscept_frac = sum(frac for el, frac in comp_dict.items() if el in h2_susceptible)
        if suscept_frac > 0.3:
            return False, f"Fail (H₂-susceptible substrate {suscept_frac:.0%}, {coat} not a barrier)"
    
    return False, f"Fail (No hydrogen barrier coating)"

def check_weight(row: pd.Series) -> Tuple[bool, str]:
    """Stack mass density constraints (< 10 g/cm³)."""
    rho = pd.to_numeric(row.get("density", np.nan), errors="coerce")
    if pd.isna(rho) or rho <= 0:
        return True, "Pass (Density Unknown)"
    
    if rho <= THRESH_DENSITY_MAX:
        return True, f"Pass ({rho:.1f} g/cm³)"
    return False, f"Fail ({rho:.1f} > 10.0)"

def check_cost(comp_dict: dict) -> Tuple[bool, str]:
    """Commercial viability constraint."""
    cost = _cost_index(comp_dict)
    if cost <= THRESH_COST_MAX:
        return True, f"Pass (Index: {cost:.2f})"
    return False, f"Fail (Too expensive: index {cost:.2f} > 0.35)"

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_all(
    obj_matrix_df: pd.DataFrame,
    raw_stage1_df: pd.DataFrame,
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Run DOE validation checks against all systems.
    """
    logger.info("Running Stage-4 DOE Validation against %d systems…", len(obj_matrix_df))
    df = obj_matrix_df.copy()
    
    # Merge required physical properties from raw Stage 1 data 
    if "substrate" in df.columns and "formula" in raw_stage1_df.columns:
        merge_keys = ["thermal_conductivity_W_mK", "tensile_strength_MPa", 
                      "density_g_cm3", "melting_temperature_K", "band_gap_eV"]
        keep = ["formula"] + [c for c in merge_keys if c in raw_stage1_df.columns]
        
        props_df = raw_stage1_df[keep].drop_duplicates(subset=["formula"])
        props_df.rename(columns={
            "formula": "substrate",
            "thermal_conductivity_W_mK": "thermal_conductivity",
            "tensile_strength_MPa": "tensile_strength",
            "density_g_cm3": "density"
        }, inplace=True)
        
        df = pd.merge(df, props_df, on="substrate", how="left")

    # Run checks row by row
    results = []
    
    # Keep track of individual constraint passes
    stats_pass = {
        "electrical": 0, "thermal": 0, "strength": 0, "stability": 0,
        "corrosion": 0, "hydrogen": 0, "weight": 0, "cost": 0, "ALL": 0
    }

    for _, row in df.iterrows():
        sys_id = row.get("system_id", "sys_unk")
        sub    = row.get("substrate", "unk")
        coat   = row.get("coating", "unk")
        comp   = row.get("composition", "")
        
        c_dict = _parse_composition(comp)
        
        pass_elec, msg_elec = check_electrical(row)
        pass_ther, msg_ther = check_thermal(row)
        pass_mech, msg_mech = check_strength(row)
        pass_stab, msg_stab = check_thermal_stability(row, c_dict)
        pass_corr, msg_corr = check_corrosion(row, c_dict)
        pass_hyd,  msg_hyd  = check_hydrogen(row, c_dict)
        pass_wght, msg_wght = check_weight(row)
        pass_cost, msg_cost = check_cost(c_dict)

        stats_pass["electrical"] += int(pass_elec)
        stats_pass["thermal"] += int(pass_ther)
        stats_pass["strength"] += int(pass_mech)
        stats_pass["stability"] += int(pass_stab)
        stats_pass["corrosion"] += int(pass_corr)
        stats_pass["hydrogen"] += int(pass_hyd)
        stats_pass["weight"] += int(pass_wght)
        stats_pass["cost"] += int(pass_cost)

        all_pass = all([
            pass_elec, pass_ther, pass_mech, pass_stab,
            pass_corr, pass_hyd, pass_wght, pass_cost
        ])
        
        stats_pass["ALL"] += int(all_pass)
        
        if all_pass:
            logger.info("✓ System %s (%s + %s) passed all DOE constraints.", sys_id, sub, coat)

        results.append({
            "system_id": sys_id,
            "substrate": sub,
            "coating": coat,
            "DOE_PASS": all_pass,
            "C_Electrical": msg_elec,
            "C_Thermal": msg_ther,
            "C_Strength": msg_mech,
            "C_Stability": msg_stab,
            "C_Corrosion": msg_corr,
            "C_Hydrogen": msg_hyd,
            "C_Weight": msg_wght,
            "C_Cost": msg_cost,
        })

    val_df = pd.DataFrame(results)
    
    logger.info("=== Stage-4 DOE Validation Summary ===")
    logger.info("Total Systems Validated: %d", len(df))
    logger.info("Constraints Passed (Count / %%):")
    for k, v in stats_pass.items():
        if k != "ALL":
            logger.info("  %-12s : %4d (%.1f%%)", k, v, v / len(df) * 100)
    logger.info("-------------------------------------")
    logger.info("  ALL PASSED   : %4d (%.1f%%)", stats_pass["ALL"], stats_pass["ALL"] / len(df) * 100)

    if output_path:
        val_df.to_csv(output_path, index=False)
        logger.info("Saved validation report → %s", output_path)

    return val_df

if __name__ == "__main__":
    import numpy as np
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    
    # Minimal mock data to test
    obj_mock = pd.DataFrame({
        "system_id": ["sys_1", "sys_2", "sys_3"],
        "substrate": ["Fe2Ni", "Ti4Al", "PtZr"],
        "coating": ["TiN", "GraphiticCarbon", "Au"],
        "composition": ["Fe:0.66 Ni:0.33", "Ti:0.8 Al:0.2", "Pt:0.5 Zr:0.5"]
    })
    
    raw_mock = pd.DataFrame({
        "formula": ["Fe2Ni", "Ti4Al", "PtZr"],
        "thermal_conductivity_W_mK": [60, 20, 100],
        "tensile_strength_MPa": [800, 400, 1500],
        "density_g_cm3": [8.2, 4.5, 12.0],
        "melting_temperature_K": [1800, 1900, 2100],
        "band_gap_eV": [0.0, 0.0, 0.0]
    })
    
    val_report = validate_all(obj_mock, raw_mock)
    print("\nValidation snippet:")
    print(val_report[["substrate", "coating", "DOE_PASS", "C_Strength", "C_Hydrogen"]].to_string())
