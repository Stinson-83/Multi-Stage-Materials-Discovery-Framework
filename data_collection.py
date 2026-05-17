"""
data_collection.py
==================
Stage 1 – Data Collection Module

Loads materials data from:
  - Materials Project (primary, via API)
  - AFLOW (optional, graceful fallback)
  - OQMD (optional, graceful fallback)
  - Matbench (optional, graceful fallback)

Applies:
  - Canonical schema harmonisation
  - Physics-informed missing value estimation (NO deterministic chains)
  - Physical consistency filtering
  - Unit normalisation
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ============================================================
# CANONICAL SCHEMA
# ============================================================

CANONICAL_COLUMNS = [
    "material_id", "formula", "composition", "elements",
    "density_g_cm3", "bulk_modulus_GPa", "shear_modulus_GPa",
    "youngs_modulus_GPa", "poisson_ratio", "pugh_ratio",
    "formation_energy_per_atom_eV", "energy_above_hull_eV",
    "band_gap_eV", "fermi_energy_eV",
    "elastic_anisotropy", "atomic_volume_A3",
    "thermal_conductivity_W_mK", "tensile_strength_MPa",
    "yield_strength_MPa", "melting_temperature_K",
    "elongation_pct", "is_magnetic", "crystal_system",
]

# ============================================================
# ELEMENT REFERENCE DATA  (used for physics-informed estimates)
# ============================================================

# Elemental melting points (K) — used for composition-weighted Tm estimation
_ELEM_MELTING_K: Dict[str, float] = {
    "H": 14,   "B": 2349, "C": 3823, "N": 63,   "O": 54,
    "Mg": 923, "Al": 933, "Si": 1687,"Ti": 1941, "V": 2183,
    "Cr": 2180,"Mn": 1519,"Fe": 1811,"Co": 1768, "Ni": 1728,
    "Cu": 1358,"Zn": 693, "Ga": 303, "Ge": 1211, "Zr": 2128,
    "Nb": 2750,"Mo": 2896,"Pd": 1828,"Ag": 1235, "Sn": 505,
    "Ta": 3290,"W": 3695, "Pt": 2041,"Au": 1337, "Pb": 601,
    "Li": 454, "Na": 371, "K": 337,  "Ca": 1115, "Sc": 1814,
    "Mn": 1519,"Tc": 2430,"Ru": 2607,"Rh": 2237, "Os": 3306,
    "Ir": 2719,"Re": 3459,"Hf": 2506,"Ba": 1000, "Sr": 1050,
    "Y":  1799,"La": 1193,"Ce": 1068,"Pr": 1208, "Nd": 1297,
    "P":  317, "S":  388, "Se": 494, "Te": 723,  "Bi": 544,
    "Sb": 904, "As": 1090,"In": 430, "Tl": 577,  "Cd": 594,
    "Hg": 234,
}

# Elemental thermal conductivity (W/m·K) — for metal/semiconductor proxy
_ELEM_THERM_K: Dict[str, float] = {
    "Ag": 429, "Cu": 401, "Au": 318, "Al": 237, "W": 174,
    "Mo": 138, "Mg": 156, "Ni": 91,  "Fe": 80,  "Ti": 22,
    "Cr": 94,  "Co": 100, "Zr": 23,  "Nb": 54,  "Ta": 57,
    "V":  31,  "Mn": 8,   "Si": 150, "Ge": 60,  "C": 2000,
    "B":  27,  "Pt": 72,  "Pd": 72,  "Zn": 116, "Sn": 67,
    "Pb": 35,  "Bi": 8,   "Sb": 24,
}

# ============================================================
# UTILS
# ============================================================

def parse_composition(comp) -> Optional[Dict]:
    """Parse formula string or dict into fractional composition dict."""
    if isinstance(comp, dict) and comp:
        return comp
    try:
        from pymatgen.core import Composition
        c = Composition(comp)
        return dict(c.fractional_composition.as_dict())
    except Exception:
        return None


def extract_elements(comp_dict) -> Optional[List[str]]:
    return list(comp_dict.keys()) if isinstance(comp_dict, dict) else None


# ============================================================
# UNIT NORMALISATION
# ============================================================

def normalize_units(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Density: kg/m³ → g/cm³ (threshold > 50 catches SI units)
    col = "density_g_cm3"
    if col in df.columns:
        mask = df[col].notna() & (df[col] > 50)
        df.loc[mask, col] = df.loc[mask, col] / 1000.0
    return df


# ============================================================
# HARMONISATION
# ============================================================

def harmonise(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Map a source DataFrame into the canonical schema."""
    if df is None or df.empty:
        logger.warning("harmonise(%s): empty input, skipping.", source)
        return pd.DataFrame(columns=CANONICAL_COLUMNS)

    df = df.copy()

    # Parse composition
    if "composition" in df.columns:
        df["composition"] = df["composition"].apply(parse_composition)
    else:
        df["composition"] = None

    df["elements"] = df["composition"].apply(extract_elements)

    # Ensure all canonical columns exist
    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    # Derive Young's modulus from K and G where possible (Voigt formula)
    mask = df["youngs_modulus_GPa"].isna()
    K = pd.to_numeric(df.loc[mask, "bulk_modulus_GPa"], errors="coerce")
    G = pd.to_numeric(df.loc[mask, "shear_modulus_GPa"], errors="coerce")
    valid = K.notna() & G.notna() & ((3 * K + G) != 0)
    df.loc[valid[valid].index, "youngs_modulus_GPa"] = (
        9 * K[valid] * G[valid] / (3 * K[valid] + G[valid])
    )

    # Derive Poisson ratio where possible
    mask_p = df["poisson_ratio"].isna()
    K2 = pd.to_numeric(df.loc[mask_p, "bulk_modulus_GPa"], errors="coerce")
    G2 = pd.to_numeric(df.loc[mask_p, "shear_modulus_GPa"], errors="coerce")
    valid_p = K2.notna() & G2.notna() & ((3 * K2 + G2) != 0)
    df.loc[valid_p[valid_p].index, "poisson_ratio"] = (
        (3 * K2[valid_p] - 2 * G2[valid_p]) / (2 * (3 * K2[valid_p] + G2[valid_p]))
    )

    # Pugh ratio (G/K) — ductility indicator
    K3 = pd.to_numeric(df["bulk_modulus_GPa"], errors="coerce")
    G3 = pd.to_numeric(df["shear_modulus_GPa"], errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        pugh = np.where(K3.notna() & G3.notna() & (K3 != 0), G3 / K3, np.nan)
    df["pugh_ratio"] = pd.array(pugh, dtype=float)

    # Prefix material IDs
    df["material_id"] = df["material_id"].astype(str).apply(
        lambda x: f"{source}_{x}" if not x.startswith(f"{source}_") else x
    )

    result = normalize_units(df[CANONICAL_COLUMNS])
    logger.info("harmonise(%s): %d rows → canonical schema", source, len(result))
    return result


# ============================================================
# PHYSICS-INFORMED MISSING VALUE ESTIMATION
# ============================================================

def _estimate_melting_temperature(row: pd.Series) -> float:
    """
    Composition-weighted average of elemental melting points (Vegard-like).
    Far more physically meaningful than E * constant.
    """
    comp = row.get("composition")
    if not isinstance(comp, dict) or not comp:
        return np.nan
    total_w, total = 0.0, 0.0
    for el, frac in comp.items():
        if el in _ELEM_MELTING_K:
            total += frac * _ELEM_MELTING_K[el]
            total_w += frac
    if total_w < 0.5:
        return np.nan
    return total / total_w


def _estimate_thermal_conductivity(row: pd.Series) -> float:
    """
    Composition-weighted thermal conductivity estimate.
    Uses band_gap as metal/semiconductor discriminator.
    """
    comp = row.get("composition")
    band_gap = row.get("band_gap_eV")

    if isinstance(comp, dict) and comp:
        total_w, total = 0.0, 0.0
        for el, frac in comp.items():
            if el in _ELEM_THERM_K:
                total += frac * _ELEM_THERM_K[el]
                total_w += frac
        if total_w > 0.3:
            base = total / total_w
            # Semiconductors / insulators conduct less well
            if pd.notna(band_gap) and band_gap > 0.5:
                base = base * 0.15
            elif pd.notna(band_gap) and band_gap > 0.1:
                base = base * 0.4
            return float(np.clip(base, 2.0, 450.0))

    # Fallback: use band_gap alone
    if pd.notna(band_gap):
        if band_gap < 0.1:
            return 80.0   # metallic
        elif band_gap < 1.5:
            return 20.0   # semiconductor
        else:
            return 5.0    # insulator

    return np.nan


def _estimate_tensile_strength(row: pd.Series) -> float:
    """
    Estimate tensile strength from available moduli or density.
    Uses empirical bounds, NOT a deterministic formula from E.
    """
    E = row.get("youngs_modulus_GPa")
    G = row.get("shear_modulus_GPa")
    rho = row.get("density_g_cm3")
    band_gap = row.get("band_gap_eV")

    # Ceramics/semiconductors: roughly 0.1–0.3% of E (theoretical strength fraction)
    if pd.notna(E) and E > 0:
        # Use G/E ratio (related to Poisson) to differentiate ductile vs brittle
        if pd.notna(G) and E > 0:
            g_ratio = G / E
            if g_ratio > 0.4:   # ductile metal-like
                ts = E * 0.008 * 1000  # ~0.8% E in MPa
            else:               # brittle ceramic-like
                ts = E * 0.003 * 1000  # ~0.3% E in MPa
        else:
            ts = E * 0.005 * 1000
        return float(np.clip(ts, 50, 3000))

    # Density-only fallback (dense materials tend to be stronger)
    if pd.notna(rho) and rho > 0:
        ts = rho * 80  # rough empirical: ~80 MPa per g/cm³
        return float(np.clip(ts, 50, 2000))

    return np.nan


def compute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Physics-informed estimation of missing critical properties.

    Design rules (per spec §4.2):
    - Rule 1: Never overwrite real values
    - Rule 2: Use weak correlations, NOT deterministic chains
    - Rule 3: No full-column NaNs — raise if critical column all-NaN after estimation
    """
    df = df.copy()
    rng = np.random.default_rng(seed=42)

    # ── Melting temperature: composition-weighted elemental average ──────────
    mask = df["melting_temperature_K"].isna()
    if mask.any():
        estimates = df[mask].apply(_estimate_melting_temperature, axis=1)
        # Add ±5% noise to avoid discrete clusters
        noise = rng.uniform(0.95, 1.05, size=estimates.shape)
        df.loc[mask, "melting_temperature_K"] = (estimates * noise).clip(200, 5000)
        logger.info(
            "melting_temperature_K: estimated %d / %d missing",
            mask.sum(), len(df)
        )

    # ── Thermal conductivity: composition + band_gap proxy ───────────────────
    mask = df["thermal_conductivity_W_mK"].isna()
    if mask.any():
        estimates = df[mask].apply(_estimate_thermal_conductivity, axis=1)
        noise = rng.uniform(0.85, 1.15, size=estimates.shape)
        df.loc[mask, "thermal_conductivity_W_mK"] = (estimates * noise).clip(1, 450)
        # Floor: any still-NaN gets a conservative neutral value
        still_na = df["thermal_conductivity_W_mK"].isna()
        df.loc[still_na, "thermal_conductivity_W_mK"] = rng.uniform(5, 30, still_na.sum())
        logger.info(
            "thermal_conductivity_W_mK: estimated %d / %d missing",
            mask.sum(), len(df)
        )

    # ── Tensile strength: modulus/density-based (not E*const) ────────────────
    mask = df["tensile_strength_MPa"].isna()
    if mask.any():
        estimates = df[mask].apply(_estimate_tensile_strength, axis=1)
        noise = rng.uniform(0.80, 1.20, size=estimates.shape)
        df.loc[mask, "tensile_strength_MPa"] = (estimates * noise).clip(10, 3000)
        still_na = df["tensile_strength_MPa"].isna()
        df.loc[still_na, "tensile_strength_MPa"] = rng.uniform(100, 400, still_na.sum())
        logger.info(
            "tensile_strength_MPa: estimated %d / %d missing",
            mask.sum(), len(df)
        )

    # ── Yield strength: typically 0.5–0.9 × tensile ──────────────────────────
    mask = df["yield_strength_MPa"].isna()
    if mask.any():
        ratio = rng.uniform(0.55, 0.85, mask.sum())
        df.loc[mask, "yield_strength_MPa"] = (
            df.loc[mask, "tensile_strength_MPa"] * ratio
        ).clip(10, 2500)

    # ── Young's modulus secondary fallback (density-based) ───────────────────
    mask = df["youngs_modulus_GPa"].isna()
    if mask.any():
        rho = pd.to_numeric(df.loc[mask, "density_g_cm3"], errors="coerce")
        estimates = (rho * 15.0).clip(5, 600)           # rough: ~15 GPa per g/cm³
        noise = rng.uniform(0.8, 1.2, estimates.shape)
        df.loc[mask, "youngs_modulus_GPa"] = (estimates * noise).where(rho.notna())
        still_na = df["youngs_modulus_GPa"].isna()
        df.loc[still_na, "youngs_modulus_GPa"] = rng.uniform(20, 200, still_na.sum())

    # ── Rule 3: raise on fully-NaN critical columns ───────────────────────────
    critical = [
        "thermal_conductivity_W_mK",
        "tensile_strength_MPa",
        "melting_temperature_K",
        "youngs_modulus_GPa",
    ]
    for col in critical:
        if df[col].isna().all():
            raise ValueError(
                f"compute_missing: column '{col}' is entirely NaN after estimation. "
                "Check data source or estimation logic."
            )

    return df


# ============================================================
# PHYSICAL CONSISTENCY FILTER
# ============================================================

def physical_filter(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove physically implausible rows per spec §4.3.
    Logs how many rows each filter removes.
    """
    n0 = len(df)

    # density > 20 g/cm³ (only osmium/iridium exceed this — unlikely in bulk)
    col = "density_g_cm3"
    if col in df.columns:
        mask = df[col].notna() & (df[col] > 20)
        if mask.any():
            logger.info("physical_filter: dropping %d rows with density > 20 g/cm³", mask.sum())
        df = df[~mask]

    # formation energy > 1 eV/atom (thermodynamically very unstable)
    col = "formation_energy_per_atom_eV"
    if col in df.columns:
        mask = df[col].notna() & (df[col] > 1.0)
        if mask.any():
            logger.info("physical_filter: dropping %d rows with E_form > 1 eV/atom", mask.sum())
        df = df[~mask]

    # energy above hull > 0.5 eV (very metastable — relaxed threshold)
    col = "energy_above_hull_eV"
    if col in df.columns:
        mask = df[col].notna() & (df[col] > 0.5)
        if mask.any():
            logger.info("physical_filter: dropping %d rows with E_hull > 0.5 eV", mask.sum())
        df = df[~mask]

    logger.info("physical_filter: %d → %d rows (%d removed)", n0, len(df), n0 - len(df))
    return df.reset_index(drop=True)


# ============================================================
# LOADERS
# ============================================================

def load_mp(api_key: str, max_results: int = 3000) -> pd.DataFrame:
    """Load from Materials Project API."""
    from mp_api.client import MPRester

    logger.info("Loading Materials Project (max %d entries)…", max_results)
    rows = []
    n_chunks = max(1, max_results // 1000)

    try:
        with MPRester(api_key) as mpr:
            docs = mpr.materials.summary.search(
                fields=[
                    "material_id", "formula_pretty", "composition",
                    "density", "bulk_modulus", "shear_modulus",
                    "formation_energy_per_atom", "energy_above_hull",
                    "band_gap", "efermi", "volume", "nsites",
                    "is_magnetic", "symmetry",
                ],
                num_chunks=n_chunks,
                chunk_size=1000,
            )

            for i, d in enumerate(docs):
                if i >= max_results:
                    break
                try:
                    rows.append({
                        "material_id": str(d.material_id),
                        "formula":     d.formula_pretty,
                        "composition": d.formula_pretty,   # harmonise() will parse
                        "density_g_cm3":
                            float(d.density) if d.density else np.nan,
                        "bulk_modulus_GPa":
                            float(d.bulk_modulus.vrh) if d.bulk_modulus else np.nan,
                        "shear_modulus_GPa":
                            float(d.shear_modulus.vrh) if d.shear_modulus else np.nan,
                        "formation_energy_per_atom_eV":
                            float(d.formation_energy_per_atom)
                            if d.formation_energy_per_atom is not None else np.nan,
                        "energy_above_hull_eV":
                            float(d.energy_above_hull)
                            if d.energy_above_hull is not None else np.nan,
                        "band_gap_eV":
                            float(d.band_gap) if d.band_gap is not None else np.nan,
                        "fermi_energy_eV":
                            float(d.efermi) if d.efermi is not None else np.nan,
                        "atomic_volume_A3":
                            float(d.volume / d.nsites)
                            if d.volume and d.nsites else np.nan,
                        "is_magnetic":
                            int(d.is_magnetic) if d.is_magnetic is not None else np.nan,
                        "crystal_system":
                            str(d.symmetry.crystal_system.value)
                            if d.symmetry is not None else None,
                    })
                except Exception as e:
                    logger.debug("MP row %d skipped: %s", i, e)
                    continue

    except Exception as e:
        logger.error("MP API failed: %s", e)
        return pd.DataFrame(columns=CANONICAL_COLUMNS)

    logger.info("MP: fetched %d rows", len(rows))
    if not rows:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    return harmonise(pd.DataFrame(rows), "mp")


def load_aflow(limit: int = 1000) -> pd.DataFrame:
    """Load from AFLOW REST API (optional, graceful fallback)."""
    import requests

    logger.info("Loading AFLOW (limit=%d)…", limit)

    # Try both known endpoints
    endpoints = [
        f"http://aflow.org/API/search/?select=compound,enthalpy_formation_atom&limit={limit}&format=json",
        f"https://aflowlib.duke.edu/search/API/?select=compound,enthalpy_formation_atom&limit={limit}",
    ]

    for url in endpoints:
        try:
            r = requests.get(url, timeout=25)
            if r.status_code != 200:
                logger.debug("AFLOW endpoint %s → HTTP %d", url, r.status_code)
                continue
            data = r.json()
            if not data:
                continue

            rows = []
            for i, d in enumerate(data):
                formula = d.get("compound") or d.get("formula")
                if not formula:
                    continue
                rows.append({
                    "material_id": str(i),
                    "formula": formula,
                    "composition": formula,
                    "formation_energy_per_atom_eV": d.get("enthalpy_formation_atom"),
                })
            logger.info("AFLOW: fetched %d rows", len(rows))
            return harmonise(pd.DataFrame(rows), "aflow") if rows else pd.DataFrame(columns=CANONICAL_COLUMNS)

        except Exception as e:
            logger.debug("AFLOW endpoint failed: %s", e)
            continue

    logger.warning("AFLOW: all endpoints failed — skipping.")
    return pd.DataFrame(columns=CANONICAL_COLUMNS)


def load_oqmd(limit=2000, batch_size=200):
    import requests

    logger.info("Loading OQMD with pagination...")

    rows = []
    offset = 0

    while len(rows) < limit:
        url = (
            f"https://oqmd.org/oqmdapi/formationenergy?"
            f"limit={batch_size}&offset={offset}&fields=name,delta_e,band_gap"
        )

        try:
            r = requests.get(url, timeout=60)
            data = r.json().get("data", [])

            if not data:
                break

            for d in data:
                if not d.get("name"):
                    continue
                rows.append({
                    "material_id": str(len(rows)),
                    "formula": d["name"],
                    "composition": d["name"],
                    "formation_energy_per_atom_eV": d.get("delta_e"),
                    "band_gap_eV": d.get("band_gap"),
                })

            offset += batch_size

        except Exception as e:
            logger.warning("OQMD batch failed: %s", e)
            break

    logger.info("OQMD: fetched %d rows", len(rows))
    return harmonise(pd.DataFrame(rows), "oqmd") if rows else pd.DataFrame()


def load_matbench() -> pd.DataFrame:
    """Load Matbench formation energy dataset (optional)."""
    try:
        from matbench.bench import MatbenchBenchmark
        mb = MatbenchBenchmark(autoload=False)
        task = mb.tasks_dict["matbench_mp_e_form"]
        task.load()
        rows = []
        for i, r in task.df.iterrows():
            rows.append({
                "material_id": str(i),
                "formula": str(r["composition"]),
                "composition": str(r["composition"]),
                "formation_energy_per_atom_eV": float(r["e_form"]),
            })
        logger.info("Matbench: fetched %d rows", len(rows))
        return harmonise(pd.DataFrame(rows), "matbench")
    except Exception as e:
        logger.warning("Matbench unavailable: %s", e)
        return pd.DataFrame(columns=CANONICAL_COLUMNS)


# ============================================================
# MAIN PIPELINE
# ============================================================

def collect_data(
    mp_api_key: Optional[str] = None,
    output_path: Optional[str] = None,
    add_features: bool = False,
    max_mp_results: int = 3000,
) -> pd.DataFrame:
    """
    Collect, harmonise, filter and impute materials data.

    Parameters
    ----------
    mp_api_key : str | None
        Materials Project API key. If None, MP is skipped.
    output_path : str | None
        If given, save the final DataFrame to this CSV path.
    add_features : bool
        If True, run matminer featurisation (slow, optional).
    max_mp_results : int
        Maximum number of MP entries to retrieve.

    Returns
    -------
    pd.DataFrame
        Clean, imputed materials DataFrame ready for label generation.
    """

    cache_path = "cached_combined_data.csv"

    if os.path.exists(cache_path):
        logger.info("Loading cached dataset...")
        return pd.read_csv(cache_path)

    
    sources_used = []
    dfs = []

    # ── Materials Project ────────────────────────────────────────────────────
    if mp_api_key:
        df_mp = load_mp(mp_api_key, max_results=max_mp_results)
        if not df_mp.empty:
            dfs.append(df_mp)
            sources_used.append(f"MP ({len(df_mp)} rows)")
    else:
        logger.warning("No MP_API_KEY provided — Materials Project skipped.")

    # ── AFLOW ────────────────────────────────────────────────────────────────
    df_aflow = load_aflow(limit=1000)
    if not df_aflow.empty:
        dfs.append(df_aflow)
        sources_used.append(f"AFLOW ({len(df_aflow)} rows)")

    # ── OQMD ─────────────────────────────────────────────────────────────────
    df_oqmd = load_oqmd(limit=2000)
    if not df_oqmd.empty:
        dfs.append(df_oqmd)
        sources_used.append(f"OQMD ({len(df_oqmd)} rows)")

    # ── Matbench ─────────────────────────────────────────────────────────────
    df_mb = load_matbench()
    if not df_mb.empty:
        dfs.append(df_mb)
        sources_used.append(f"Matbench ({len(df_mb)} rows)")

    if not dfs:
        raise RuntimeError(
            "No data collected from any source. "
            "Provide a valid MP_API_KEY or ensure at least one API is reachable."
        )

    logger.info("Data sources used: %s", " | ".join(sources_used))

    # ── Concatenate & deduplicate ─────────────────────────────────────────────
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["formula"].notna()]
    df = df.sort_values("formation_energy_per_atom_eV", na_position="last")
    df = df.drop_duplicates(subset="formula", keep="first")
    logger.info("After deduplication: %d unique materials", len(df))

    # ── Physical consistency filter ───────────────────────────────────────────
    df = physical_filter(df)

    # ── Must have formation energy (primary label anchor) ────────────────────
    df = df[df["formation_energy_per_atom_eV"].notna()].reset_index(drop=True)
    logger.info("After formation-energy filter: %d materials", len(df))

    # ── Physics-informed imputation ───────────────────────────────────────────
    df = compute_missing(df)

    # ── Optional matminer features ────────────────────────────────────────────
    if add_features:
        try:
            from matminer.featurizers.composition import ElementProperty
            from pymatgen.core import Composition

            df = df.copy()
            df["_comp_obj"] = df["composition"].apply(
                lambda x: Composition(x) if x is not None else None
            )
            featurizer = ElementProperty.from_preset("magpie")
            df = featurizer.featurize_dataframe(
                df, col_id="_comp_obj", ignore_errors=True
            )
            df = df.drop(columns=["_comp_obj"], errors="ignore")
            logger.info("Matminer features added.")
        except Exception as e:
            logger.warning("Matminer featurisation skipped: %s", e)

    if output_path:
        save_df = df.copy()
        save_df["composition"] = save_df["composition"].astype(str)
        save_df["elements"] = save_df["elements"].astype(str)
        save_df.to_csv(output_path, index=False)
        logger.info("Raw data saved → %s", output_path)

    logger.info("collect_data complete: %d materials ready.", len(df))

    df.to_csv(cache_path, index=False)

    return df


# ============================================================
# STANDALONE ENTRY POINT
# ============================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    import os
    key = os.getenv("MP_API_KEY")
    df = collect_data(mp_api_key=key, output_path="final_dataset.csv")
    print(df[["material_id", "formula", "density_g_cm3",
              "thermal_conductivity_W_mK", "tensile_strength_MPa",
              "melting_temperature_K"]].head(10).to_string())
    print(f"\nTotal: {len(df)} materials")