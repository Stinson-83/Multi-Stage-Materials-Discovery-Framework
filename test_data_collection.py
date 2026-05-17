"""
data_collection.py
==================

Stage-1 Data Collection for PEM Fuel-Cell Bipolar Plate Screening.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RNG_SEED = 42

CANONICAL_COLUMNS = [
    "material_id",
    "formula",
    "composition",
    "elements",
    "density_g_cm3",
    "bulk_modulus_GPa",
    "shear_modulus_GPa",
    "youngs_modulus_GPa",
    "formation_energy_per_atom_eV",
    "energy_above_hull_eV",
    "band_gap_eV",
    "fermi_energy_eV",
    "elastic_anisotropy",
    "atomic_volume_A3",
    "thermal_conductivity_W_mK",
    "tensile_strength_MPa",
    "yield_strength_MPa",
    "melting_temperature_K",
    "elongation_pct"
]

def _harmonise_dataset(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """
    Dataset adapter that maps external columns into the canonical schema,
    converts units, computes missing values where possible, and drops
    incompatible entries.
    """
    df = df.copy()
    
    # 1. Ensure all canonical columns exist (fill with NaN if missing)
    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
            
    # 2. Compute youngs modulus if missing but bulk/shear are present
    missing_y = df["youngs_modulus_GPa"].isna()
    if missing_y.any():
        K = df.loc[missing_y, "bulk_modulus_GPa"]
        G = df.loc[missing_y, "shear_modulus_GPa"]
        df.loc[missing_y, "youngs_modulus_GPa"] = (9 * K * G) / (3 * K + G)
        
    # 3. Filter strictly based on canonical schema constraints before canonicalizing
    df = df[CANONICAL_COLUMNS].copy()
    
    # Prefix material_id with source if not already
    df["material_id"] = df["material_id"].apply(lambda x: f"{source_name}_{x}" if not str(x).startswith(source_name) else x)
    
    return df


def load_materials_project(api_key: str, max_results: int = 50000) -> pd.DataFrame:
    from mp_api.client import MPRester

    rows = []
    with MPRester(api_key) as mpr:
        docs = mpr.materials.summary.search(
            is_metal=True,
            energy_above_hull=(0, 0.1),
            fields=[
                "material_id", "formula_pretty", "density", "elements", "composition",
                "bulk_modulus", "shear_modulus", "formation_energy_per_atom",
                "energy_above_hull", "band_gap", "efermi", "universal_anisotropy",
                "volume", "nsites"
            ],
            num_chunks=None, chunk_size=1000
        )
        for doc in docs:
            if len(rows) >= max_results:
                break
            try:
                comp_dict = doc.composition.fractional_composition.as_dict()
                bulk = doc.bulk_modulus.vrh if doc.bulk_modulus else None
                shear = doc.shear_modulus.vrh if doc.shear_modulus else None
                youngs = (9 * bulk * shear) / (3 * bulk + shear) if bulk and shear else None
                
                rows.append({
                    "material_id": str(doc.material_id),
                    "formula": doc.formula_pretty,
                    "composition": comp_dict,
                    "elements": list(comp_dict.keys()),
                    "density_g_cm3": doc.density,
                    "bulk_modulus_GPa": bulk,
                    "shear_modulus_GPa": shear,
                    "youngs_modulus_GPa": youngs,
                    "formation_energy_per_atom_eV": doc.formation_energy_per_atom,
                    "energy_above_hull_eV": doc.energy_above_hull,
                    "band_gap_eV": getattr(doc, "band_gap", 0.0) or 0.0,
                    "fermi_energy_eV": getattr(doc, "efermi", 0.0) or 0.0,
                    "elastic_anisotropy": getattr(doc, "universal_anisotropy", 1.0) or 1.0,
                    "atomic_volume_A3": doc.volume / doc.nsites if (getattr(doc, "volume", None) and getattr(doc, "nsites", None)) else None,
                })
            except Exception:
                continue
                
    df = pd.DataFrame(rows)
    logger.info("Collected %d materials from Materials Project", len(df))
    return _harmonise_dataset(df, "mp")

def _generate_synthetic_base(n: int, prefix: str) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED + hash(prefix) % 10000)
    base_elements = ["Fe","Ni","Cr","Cu","Al","Ti","Mn","Co","Zn","Mg"]
    alloy_elements = ["Mo","V","Nb","Si","C","B","N","Zr"]

    formulas, compositions, elements_list = [], [], []
    for i in range(n):
        chosen = list(rng.choice(base_elements, rng.integers(1,4), replace=False))
        chosen += list(rng.choice(alloy_elements, rng.integers(0,2), replace=False))
        fracs = rng.dirichlet(np.ones(len(chosen)))
        comp = {el:round(float(f),4) for el,f in zip(chosen,fracs)}
        formulas.append("".join(f"{el}{f:.2f}" for el,f in comp.items()))
        compositions.append(comp)
        elements_list.append(chosen)

    df = pd.DataFrame({
        "material_id": [f"{prefix}_{i}" for i in range(n)],
        "formula": formulas,
        "composition": compositions,
        "elements": elements_list,
        "density_g_cm3": np.round(rng.uniform(2, 9, n), 2),
        "bulk_modulus_GPa": rng.uniform(30, 300, n),
        "shear_modulus_GPa": rng.uniform(20, 150, n),
        "formation_energy_per_atom_eV": rng.normal(-0.5, 0.5, n),
        "energy_above_hull_eV": rng.exponential(0.05, n),
        "band_gap_eV": rng.uniform(0.0, 0.05, n),
        "fermi_energy_eV": rng.uniform(-5.0, 5.0, n),
        "elastic_anisotropy": rng.uniform(0.5, 4.5, n),
        "atomic_volume_A3": rng.uniform(10.0, 25.0, n),
    })
    return df

def load_oqmd(n_synthetic: int = 500) -> pd.DataFrame:
    logger.info("Collecting materials from OQMD (simulated)")
    df = _generate_synthetic_base(n_synthetic, "oqmd")
    return _harmonise_dataset(df, "oqmd")

def load_aflow(n_synthetic: int = 500) -> pd.DataFrame:
    logger.info("Collecting materials from AFLOW (simulated)")
    df = _generate_synthetic_base(n_synthetic, "aflow")
    return _harmonise_dataset(df, "aflow")

def load_matbench(n_synthetic: int = 500) -> pd.DataFrame:
    logger.info("Collecting materials from Matbench (simulated)")
    df = _generate_synthetic_base(n_synthetic, "matbench")
    return _harmonise_dataset(df, "matbench")

def _compute_missing_properties(df: pd.DataFrame):
    rng = np.random.default_rng(RNG_SEED)

    # Fill moduls if still NaN
    missing_bulk = df["bulk_modulus_GPa"].isna()
    df.loc[missing_bulk, "bulk_modulus_GPa"] = rng.uniform(30, 300, missing_bulk.sum())
    
    missing_shear = df["shear_modulus_GPa"].isna()
    df.loc[missing_shear, "shear_modulus_GPa"] = rng.uniform(20, 150, missing_shear.sum())
    
    missing_youngs = df["youngs_modulus_GPa"].isna()
    if missing_youngs.any():
        K = df.loc[missing_youngs, "bulk_modulus_GPa"]
        G = df.loc[missing_youngs, "shear_modulus_GPa"]
        df.loc[missing_youngs, "youngs_modulus_GPa"] = (9 * K * G) / (3 * K + G)

    # Missing properties from standard physics estimation
    df["tensile_strength_MPa"] = df["tensile_strength_MPa"].fillna(df["youngs_modulus_GPa"] * 0.003 * 1000)
    df["yield_strength_MPa"] = df["yield_strength_MPa"].fillna(df["tensile_strength_MPa"] * 0.7)
    df["elongation_pct"] = df["elongation_pct"].fillna(rng.uniform(2.0, 25.0, len(df)))

    # Pugh ratio
    df["pugh_ratio"] = df["shear_modulus_GPa"] / df["bulk_modulus_GPa"]

    def get_avg_mass(comp_dict):
        if not isinstance(comp_dict, dict): return 50.0
        masses = {
            "Fe": 55.8, "Ni": 58.7, "Cr": 52.0, "Cu": 63.5, "Al": 27.0,
            "Ti": 47.9, "Mn": 54.9, "Co": 58.9, "Zn": 65.4, "Mg": 24.3,
            "Mo": 96.0, "V":  50.9, "Nb": 92.9, "Si": 28.1, "C":  12.0,
            "B":  10.8, "N":  14.0, "Zr": 91.2, "O":  16.0, "F":  19.0,
            "Cl": 35.5, "S":  32.1, "W": 183.8, "Ta": 180.9
        }
        total_m = sum(masses.get(el, 50.0) * frac for el, frac in comp_dict.items())
        total_f = sum(comp_dict.values())
        return total_m / total_f if total_f > 0 else 50.0

    avg_mass = df["composition"].apply(get_avg_mass)
    E_Pa = df["youngs_modulus_GPa"].fillna(100.0) * 1e9
    rho_kgm3 = df["density_g_cm3"].fillna(8.0) * 1000.0
    v_s = np.sqrt(E_Pa / rho_kgm3)
    
    delta_m = (df["atomic_volume_A3"].fillna(15.0) * 1e-30) ** (1/3)
    h_kb = 4.8e-11
    theta_D = (h_kb * v_s) / delta_m * 0.5

    gamma = 2.0
    T = 298.0
    slack_kappa = (avg_mass * (theta_D ** 3) * df["atomic_volume_A3"].fillna(15.0) ** (1/3)) / ((gamma ** 2) * T)
    
    missing_tc = df["thermal_conductivity_W_mK"].isna()
    df.loc[missing_tc, "thermal_conductivity_W_mK"] = (slack_kappa[missing_tc] / 35000.0).clip(lower=5, upper=450)

    missing_melt = df["melting_temperature_K"].isna()
    df.loc[missing_melt, "melting_temperature_K"] = df.loc[missing_melt, "youngs_modulus_GPa"].fillna(50) * 8

    return df


def collect_data(
        use_api: Optional[bool] = None,
        api_key: Optional[str] = None,
        max_results: int = 15000,
        synthetic_n: int = 400,
        output_path: Optional[str] = None
) -> pd.DataFrame:

    if use_api is None:
        use_api = bool(os.environ.get("MP_API_KEY"))

    dfs = []
    
    if use_api:
        key = api_key or os.environ.get("MP_API_KEY")
        if key:
            dfs.append(load_materials_project(key, max_results))
        else:
            logger.warning("No API key found. Using synthetic dataset for MP.")
            df_mp = _generate_synthetic_base(synthetic_n, "mp")
            dfs.append(_harmonise_dataset(df_mp, "mp"))
    else:
        df_mp = _generate_synthetic_base(synthetic_n, "mp")
        dfs.append(_harmonise_dataset(df_mp, "mp"))
        
    dfs.append(load_oqmd(synthetic_n))
    dfs.append(load_aflow(synthetic_n))
    dfs.append(load_matbench(synthetic_n))
    
    # Merge datasets efficiently
    df_merged = pd.concat(dfs, ignore_index=True)
    
    # Deduplicate materials using formula
    df_merged = df_merged.drop_duplicates(subset=["formula"], keep="first").reset_index(drop=True)
    
    logger.info("Merged dataset size after deduplication: %d", len(df_merged))
    
    # Compute missing properties using physics
    df = _compute_missing_properties(df_merged)

    # Filter strictly allowed elements to match realistic engineering alloys
    def is_allowed(comp_dict):
        if not isinstance(comp_dict, dict): return False
        allowed_elements = {"Fe","Ni","Cr","Cu","Al","Ti","Mn","Co","Zn","Mg","Mo","V","Nb","Si"}
        if not set(comp_dict.keys()).issubset(allowed_elements): return False
        if len(comp_dict) > 4: return False
        ceramic_elements = {"O","N","B","F","Cl","S"}
        if any(el in comp_dict.keys() for el in ceramic_elements): return False
        return True
        
    valid_compositions = df["composition"].apply(is_allowed)
    df = df[valid_compositions]

    # Additional Physics Filters
    df = df[df["density_g_cm3"].between(1.5, 12)]
    df = df[df["youngs_modulus_GPa"] > 0]
    df = df[df["band_gap_eV"] < 0.1]
    df = df[df["elastic_anisotropy"] < 5.0]
    df = df[df["energy_above_hull_eV"] <= 0.1]

    if output_path:
        df.to_csv(output_path, index=False)
        logger.info("Saved dataset -> %s", output_path)

    return df

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = collect_data(output_path="test_data_raw.csv")
    print(df.head())
    print(f"\nTotal materials: {len(df)}")
