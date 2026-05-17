"""
stage2_feature_engineering.py
=============================
Stage 2 – Feature Engineering Module

Computes physically-derived mismatch features for substrate-coating pairs.
These features describe the likelihood of interface failure under PEM fuel cell
operating conditions (thermal cycling, acidic environment).

Key features:
    - Thermal stress index & CTE ratio
    - Modulus mismatch
    - Galvanic risk (electronegativity mismatch)
    - Work-function mismatch
    - Corrosion & Oxide risk
    - Adhesion proxy score
"""

from __future__ import annotations

import logging
import re
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_elements(comp: str | dict) -> set[str]:
    """Robustly extract elements from composition string or dict."""
    if pd.isna(comp): return set()
    if isinstance(comp, dict): return set(comp.keys())
    s = str(comp)
    if ":" in s: return {p.split(":")[0] for p in s.split()}
    return set(re.findall(r'[A-Z][a-z]*', s))

def _corrosion_risk(comp: str | dict) -> float:
    """Base corrosion susceptibility of the substrate."""
    risk = 0.8
    elements = _parse_elements(comp)
    if not elements: return risk
    if any(m in elements for m in ["Cu", "Fe", "Mn", "Zn", "Mg"]):
        risk += 0.4
    if any(p in elements for p in ["Cr", "Ti", "Nb", "Ta", "Ni"]):
        risk -= 0.5
    return float(np.clip(risk, 0.1, 1.0))

# ---------------------------------------------------------------------------
# Feature logic
# ---------------------------------------------------------------------------

def engineer_stage2_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Compute interface descriptors for substrate-coating pairs.
    """
    logger.info("Engineering Stage-2 interface features for %d pairs…", len(df))
    df = df.copy()

    # 1. Thermal mismatch
    # Operational Delta T ≈ 60 °C (20 °C ambient → 80 °C operating)
    DT = 60.0
    alpha_sub  = pd.to_numeric(df.get("thermal_expansion"), errors="coerce")
    alpha_coat = pd.to_numeric(df.get("coating_CTE"), errors="coerce")
    E_coat     = pd.to_numeric(df.get("coating_modulus"), errors="coerce")
    E_sub      = pd.to_numeric(df.get("youngs_modulus"), errors="coerce")

    # Linear mismatch
    df["thermal_mismatch"] = np.abs(alpha_sub - alpha_coat)
    # Ratio format
    df["cte_ratio"] = np.where(alpha_sub > 0, alpha_coat / alpha_sub, 1.0)
    
    # Quadratic thermal stress index: E_coat * (Delta Alpha * DT)^2
    df["thermal_stress_index"] = E_coat * ((df["thermal_mismatch"] * 1e-6 * DT) ** 2) * 1e9

    # 2. Modulus mismatch (coating stiffness vs substrate compliance)
    df["modulus_mismatch"] = np.abs(E_coat - E_sub) / np.maximum(E_sub, 1.0)

    # 3. Galvanic & Electronic risk
    e_sub = pd.to_numeric(df.get("avg_electronegativity"), errors="coerce")
    e_coat= pd.to_numeric(df.get("coating_electronegativity"), errors="coerce")
    df["galvanic_risk"] = np.abs(e_sub - e_coat)

    wf_sub = pd.to_numeric(df.get("substrate_work_function"), errors="coerce")
    wf_coat= pd.to_numeric(df.get("coating_work_function"), errors="coerce")
    df["work_function_mismatch"] = np.abs(wf_sub - wf_coat)

    # 4. Corrosion & Oxide risk
    df["corrosion_risk_base"] = df.get("composition").apply(_corrosion_risk)

    def _oxide_risk(comp: str | dict) -> float:
        elements = _parse_elements(comp)
        # Ti, Al form highly insulating passivating oxides
        return 1.0 if any(e in elements for e in ["Ti", "Al"]) else 0.0
    
    df["oxide_risk"] = df.get("composition").apply(_oxide_risk)

    # 5. Adhesion proxy
    # Higher difference in density/stiffness implies weaker bonding structurally
    rho_sub = pd.to_numeric(df.get("density"), errors="coerce")
    adhesion = 1.0 / (1.0 + df["modulus_mismatch"] + np.abs(rho_sub - 5.0)*0.1)
    df["adhesion_score"] = np.clip(adhesion, 0.0, 1.0)
    # Convert adhesion to a penalty (1 = bad adhesion, 0 = good)
    df["adhesion_penalty"] = 1.0 - df["adhesion_score"]

    # Extra baseline structural properties 
    ts  = pd.to_numeric(df.get("tensile_strength"), errors="coerce")
    rho = pd.to_numeric(df.get("density"), errors="coerce")
    k   = pd.to_numeric(df.get("thermal_conductivity"), errors="coerce")

    df["specific_strength"] = np.where(rho > 0, ts / rho, np.nan)
    df["thermal_to_density_ratio"] = np.where(rho > 0, k / rho, np.nan)

    # ------------------------------------------------------------------
    # ML Interaction & Non-linear Features (To prevent leakage)
    # ------------------------------------------------------------------
    df["thermal_match"] = np.exp(-df["thermal_mismatch"] * 1e6)
    df["mechanical_match"] = (E_coat / np.maximum(E_sub, 1.0)) * df["adhesion_score"]
    df["electrical_match"] = np.exp(-df["work_function_mismatch"])
    df["corrosion_interaction"] = df["corrosion_risk_base"] * df["oxide_risk"]
    df["log_strength"] = np.log1p(df["specific_strength"].fillna(0))
    
    for c in ["thermal_stability", "bonding_strength", "lattice_mismatch"]:
        if c not in df.columns:
            df[c] = 0.0

    df["interface_energy"] = df["thermal_match"] * df["mechanical_match"]

    df["stability_score"] = df["thermal_stability"] * df["bonding_strength"]

    df["combined_mismatch"] = (
        df["thermal_mismatch"] + df["lattice_mismatch"]
    )
    
    # Categorical pair type
    bg = pd.to_numeric(df.get("band_gap_eV"), errors="coerce").fillna(0)
    sub_type = np.where(bg < 0.1, "metal", "semiconductor")
    df["pair_type"] = sub_type + "_" + df.get("coating", "").astype(str)
    
    # One-hot encode pair_type
    pair_dummies = pd.get_dummies(df["pair_type"], prefix="pair")
    for col in pair_dummies.columns:
        df[col] = pair_dummies[col].astype(float)

    # Clean up
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.select_dtypes(include=[np.number]).median(), inplace=True)

    physics_cols = [
        "thermal_stress_index", "cte_ratio", "modulus_mismatch",
        "galvanic_risk", "work_function_mismatch", 
        "corrosion_risk_base", "oxide_risk", "adhesion_penalty",
        "specific_strength", "thermal_to_density_ratio",
        "elastic_anisotropy"
    ]
    
    ml_cols = [
        "thermal_match", "mechanical_match", "electrical_match",
        "corrosion_interaction", "log_strength",
        "interface_energy", "stability_score", "combined_mismatch"
    ] + list(pair_dummies.columns)
    
    feature_cols = physics_cols + ml_cols
    
    # ensure all exist
    missing = [c for c in feature_cols if c not in df.columns]
    for m in missing:
        df[m] = 0.0

    X = df[feature_cols].copy()
    X.fillna(0.0, inplace=True)
    
    # We will return the combined X (physics + ML). 
    # The pipeline script must drop 'physics_cols' before training the ML models.
    logger.info("Stage-2 feature matrix shape (including physics vars): %s", X.shape)
    
    return X, feature_cols

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from stage2_dataset_builder import build_dataset
    pairs = build_dataset()
    X, feats = engineer_stage2_features(pairs)
    print(f"Features [{len(feats)}]: {feats}")
    print(X.head().to_string())
