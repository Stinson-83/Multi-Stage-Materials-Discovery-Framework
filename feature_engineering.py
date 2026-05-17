"""
feature_engineering.py
=======================
Stage 1 – Feature Engineering Module

Builds an ML-ready feature matrix from the harmonised materials DataFrame.

Feature groups
--------------
1. Composition  — elemental fractions, avg atomic number, electronegativity
                  stats, VEC, atomic radius stats, cost proxy, complexity
2. Physical     — density, elastic moduli, thermal conductivity,
                  melting temperature, tensile strength
3. Derived      — specific strength, specific modulus, thermal/density ratio,
                  yield/tensile ratio, band_gap categories
4. Crystal      — one-hot encoded crystal system

Design rules
------------
- No leakage: scoring columns and raw performance targets (thermal conductivity,
  tensile strength, melting temp, yield strength) are stripped from the feature matrix.
- Only derived ratios (specific strength, thermal/density) are kept.
- All NaNs filled with column medians (robust imputation)
- Low-variance features dropped (configurable threshold)
- Works with partial data (composition-only datasets)
"""

from __future__ import annotations

import logging
import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Element reference tables (same 22-element scope as data_collection)
# ─────────────────────────────────────────────────────────────────────────────

_ATOMIC_NUMBER: dict[str, int] = {
    "H": 1,  "B": 5,  "C": 6,  "N": 7,  "O": 8,
    "Mg": 12,"Al": 13,"Si": 14,"Ti": 22,"V": 23,
    "Cr": 24,"Mn": 25,"Fe": 26,"Co": 27,"Ni": 28,
    "Cu": 29,"Zn": 30,"Zr": 40,"Nb": 41,"Mo": 42,
    "Ta": 73,"W": 74,
}

_ATOMIC_RADIUS_PM: dict[str, float] = {
    "H": 25, "B": 85,  "C": 70, "N": 65, "O": 60,
    "Mg":150,"Al":125, "Si":110,"Ti":140,"V": 135,
    "Cr":140,"Mn":140, "Fe":140,"Co":135,"Ni":135,
    "Cu":135,"Zn":135, "Zr":155,"Nb":145,"Mo":145,
    "Ta":145,"W": 135,
}

_ELECTRONEGATIVITY: dict[str, float] = {
    "H": 2.20,"B": 2.04,"C": 2.55,"N": 3.04,"O": 3.44,
    "Mg":1.31,"Al":1.61,"Si":1.90,"Ti":1.54,"V": 1.63,
    "Cr":1.66,"Mn":1.55,"Fe":1.83,"Co":1.88,"Ni":1.91,
    "Cu":1.90,"Zn":1.65,"Zr":1.33,"Nb":1.60,"Mo":2.16,
    "Ta":1.50,"W": 2.36,
}

_VALENCE_ELECTRONS: dict[str, int] = {
    "H": 1, "B": 3, "C": 4, "N": 5,  "O": 6,
    "Mg":2, "Al":3, "Si":4, "Ti":4,  "V": 5,
    "Cr":6, "Mn":7, "Fe":8, "Co":9,  "Ni":10,
    "Cu":11,"Zn":12,"Zr":4, "Nb":5,  "Mo":6,
    "Ta":5, "W": 6,
}

_ATOMIC_MASS: dict[str, float] = {
    "H": 1.008,"B": 10.81,"C": 12.01,"N": 14.01,"O": 16.00,
    "Mg":24.31,"Al":26.98,"Si":28.09,"Ti":47.87,"V": 50.94,
    "Cr":52.00,"Mn":54.94,"Fe":55.85,"Co":58.93,"Ni":58.69,
    "Cu":63.55,"Zn":65.38,"Zr":91.22,"Nb":92.91,"Mo":95.95,
    "Ta":180.95,"W":183.84,
}

_EXPENSIVE_ELEMENTS = {"Ni","Mo","Ti","Co","W","Nb","Ta","V","Zr","Re","Ir","Pt","Ru"}

_COST_WEIGHTS: dict[str, float] = {
    "Ni":1.0,"Mo":2.5,"Co":3.0,"Ti":1.5,"V": 2.0,
    "W": 3.5,"Nb":2.0,"Ta":3.0,"Zr":1.8,"Re":4.0,
    "Ir":5.0,"Pt":5.0,"Ru":4.0,
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _weighted_stat(
    comp: dict[str, float],
    lookup: dict[str, float],
    stat: str = "mean",
) -> float:
    """Compute a weighted statistic over a composition dict."""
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

    if stat == "mean":
        return float(np.dot(weights, vals))
    if stat == "std":
        mean = np.dot(weights, vals)
        return float(np.sqrt(np.dot(weights, (vals - mean) ** 2)))
    if stat == "min":
        return float(vals.min())
    if stat == "max":
        return float(vals.max())
    if stat == "range":
        return float(vals.max() - vals.min())
    raise ValueError(f"Unknown stat: {stat!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Feature extractors
# ─────────────────────────────────────────────────────────────────────────────

def _composition_features(comp: object) -> dict[str, float]:
    """
    Extract composition-based descriptors from a fractional composition dict.
    Returns a flat {feature_name: value} dict.
    """
    feats: dict[str, float] = {}

    if not isinstance(comp, dict) or not comp:
        # Return zeroed composition features (not NaN) so imputation is trivial
        for el in sorted(_ATOMIC_NUMBER):
            feats[f"frac_{el}"] = 0.0
        for k in [
            "avg_atomic_number","avg_atomic_mass","avg_atomic_radius_pm",
            "range_atomic_radius_pm","avg_electronegativity",
            "std_electronegativity","range_electronegativity",
            "VEC","n_components","n_elements_sq","expensive_element_frac","cost_index",
        ]:
            feats[k] = np.nan
        return feats

    # Elemental fractions
    for el in sorted(_ATOMIC_NUMBER):
        feats[f"frac_{el}"] = float(comp.get(el, 0.0))

    feats["avg_atomic_number"]      = _weighted_stat(comp, _ATOMIC_NUMBER,      "mean")
    feats["avg_atomic_mass"]        = _weighted_stat(comp, _ATOMIC_MASS,        "mean")
    feats["avg_atomic_radius_pm"]   = _weighted_stat(comp, _ATOMIC_RADIUS_PM,   "mean")
    feats["range_atomic_radius_pm"] = _weighted_stat(comp, _ATOMIC_RADIUS_PM,   "range")
    feats["avg_electronegativity"]  = _weighted_stat(comp, _ELECTRONEGATIVITY,  "mean")
    feats["std_electronegativity"]  = _weighted_stat(comp, _ELECTRONEGATIVITY,  "std")
    feats["range_electronegativity"]= _weighted_stat(comp, _ELECTRONEGATIVITY,  "range")
    feats["VEC"]                    = _weighted_stat(comp, _VALENCE_ELECTRONS,  "mean")
    feats["n_components"]           = float(len(comp))
    feats["n_elements_sq"]          = float(len(comp) ** 2)
    feats["expensive_element_frac"] = float(
        sum(comp.get(el, 0.0) for el in _EXPENSIVE_ELEMENTS)
    )
    feats["cost_index"] = float(
        sum(comp.get(el, 0.0) * w for el, w in _COST_WEIGHTS.items())
    )
    return feats


def _physical_features(row: pd.Series) -> dict[str, float]:
    """
    Extract physical and mechanical features from one DataFrame row.
    Uses safe .get() with NaN fallback — never raises KeyError.
    """
    def _get(col: str) -> float:
        v = row.get(col)
        return float(v) if v is not None and pd.notna(v) else np.nan

    feats: dict[str, float] = {}

    # Direct columns
    feats["density"]              = _get("density_g_cm3")
    feats["bulk_modulus"]         = _get("bulk_modulus_GPa")
    feats["shear_modulus"]        = _get("shear_modulus_GPa")
    feats["youngs_modulus"]       = _get("youngs_modulus_GPa")
    feats["poisson_ratio"]        = _get("poisson_ratio")
    feats["pugh_ratio"]           = _get("pugh_ratio")
    feats["formation_energy"]     = _get("formation_energy_per_atom_eV")
    feats["energy_above_hull"]    = _get("energy_above_hull_eV")
    feats["band_gap"]             = _get("band_gap_eV")
    feats["atomic_volume"]        = _get("atomic_volume_A3")
    feats["thermal_conductivity"] = _get("thermal_conductivity_W_mK")
    feats["tensile_strength"]     = _get("tensile_strength_MPa")
    feats["yield_strength"]       = _get("yield_strength_MPa")
    feats["melting_temperature"]  = _get("melting_temperature_K")
    feats["elastic_anisotropy"]   = _get("elastic_anisotropy")
    feats["is_magnetic"]          = _get("is_magnetic")

    rho = feats["density"]
    ts  = feats["tensile_strength"]
    E   = feats["youngs_modulus"]
    k   = feats["thermal_conductivity"]

    # Derived features (physically meaningful ratios)
    feats["specific_strength"] = (
        ts / rho if _both_valid(ts, rho) else np.nan
    )
    feats["specific_modulus"] = (
        E / rho if _both_valid(E, rho) else np.nan
    )
    feats["thermal_to_density_ratio"] = (
        k / rho if _both_valid(k, rho) else np.nan
    )

    # Yield-to-tensile ratio (strain hardening proxy)
    ys = feats["yield_strength"]
    feats["yield_tensile_ratio"] = (
        ys / ts if _both_valid(ys, ts) else np.nan
    )

    # Band gap categorical (metal vs semiconductor vs insulator)
    bg = feats["band_gap"]
    if pd.isna(bg):
        feats["is_metal"] = 0.0
        feats["is_semiconductor"] = 0.0
        feats["is_insulator"] = 0.0
    elif bg <= 0.1:
        feats["is_metal"] = 1.0
        feats["is_semiconductor"] = 0.0
        feats["is_insulator"] = 0.0
    elif bg <= 2.0:
        feats["is_metal"] = 0.0
        feats["is_semiconductor"] = 1.0
        feats["is_insulator"] = 0.0
    else:
        feats["is_metal"] = 0.0
        feats["is_semiconductor"] = 0.0
        feats["is_insulator"] = 1.0

    return feats


def _both_valid(*vals) -> bool:
    return all(v is not None and pd.notna(v) and v != 0 for v in vals)


def _crystal_system_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the crystal_system column."""
    if "crystal_system" not in df.columns:
        return pd.DataFrame(index=df.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dummies = pd.get_dummies(
            df["crystal_system"], prefix="crystal", dtype=float
        )
    return dummies.reindex(df.index, fill_value=0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

# Columns that must NEVER appear in the feature matrix (label leakage)
# Expanded to include raw property values to force model to use composition + derived ratios.
_LEAKAGE_COLS = {
    "stage1_score", "PASS_STAGE1",
    "score_thermal", "score_tensile", "score_melt",
    "score_manuf", "score_density", "score_cost", "score_complexity",
    "youngs_modulus_GPa_source", "thermal_conductivity_W_mK_source",
    # Raw values that directly correlate to the target scores are stripped
    "thermal_conductivity", "tensile_strength", "melting_temperature", "yield_strength"
}


def engineer_features(
    df: pd.DataFrame,
    drop_low_variance: bool = True,
    variance_threshold: float = 1e-5,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Transform raw material data into an ML-ready feature matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Output of collect_data (with or without label columns).
    drop_low_variance : bool
        Remove near-zero-variance features.
    variance_threshold : float
        Variance below this is considered zero.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (n_samples × n_features).
    feature_names : list[str]
        Ordered feature names.
    """
    logger.info("Engineering features for %d materials…", len(df))

    if df.empty:
        logger.warning("engineer_features: empty DataFrame — returning empty matrix.")
        return pd.DataFrame(), []

    # 1. Composition features ─────────────────────────────────────────────────
    comp_feats = df["composition"].apply(
        lambda c: _composition_features(c if isinstance(c, dict) else {})
    )
    comp_df = pd.DataFrame(comp_feats.tolist(), index=df.index)

    # 2. Physical features ────────────────────────────────────────────────────
    phys_feats = df.apply(_physical_features, axis=1)
    phys_df = pd.DataFrame(phys_feats.tolist(), index=df.index)

    # 3. Crystal system one-hot ───────────────────────────────────────────────
    crystal_df = _crystal_system_encoding(df)

    # 4. Concatenate ──────────────────────────────────────────────────────────
    X = pd.concat([comp_df, phys_df, crystal_df], axis=1)

    # 5. Remove leakage columns ───────────────────────────────────────────────
    leakage_present = [c for c in _LEAKAGE_COLS if c in X.columns]
    if leakage_present:
        logger.warning("Removing leakage columns: %s", leakage_present)
        X = X.drop(columns=leakage_present)

    # 6. Impute ───────────────────────────────────────────────────────────────
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Fill with column medians (robust to outliers)
    col_medians = X.median()
    X.fillna(col_medians, inplace=True)
    # If still NaN (all-NaN column), fill with 0
    X.fillna(0.0, inplace=True)

    # 7. Drop low-variance features ───────────────────────────────────────────
    # Temporarily disabled to restore feature diversity
    # if drop_low_variance:
    #     variances = X.var()
    #     keep = variances[variances > variance_threshold].index.tolist()
    #     dropped = set(X.columns) - set(keep)
    #     if dropped:
    #         logger.info(
    #             "Dropped %d low-variance features: %s", len(dropped), sorted(dropped)
    #         )
    #     X = X[keep]

    feature_names = X.columns.tolist()
    logger.info("Feature matrix shape: %s", X.shape)
    return X, feature_names


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from data_collection import collect_data
    import os

    raw = collect_data(mp_api_key=os.getenv("MP_API_KEY"))
    X, names = engineer_features(raw)
    print(f"Features: {len(names)}")
    print(X.head().to_string())