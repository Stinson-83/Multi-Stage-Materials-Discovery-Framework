"""
label_generation.py
===================
Stage 1 – Label Generation Module

Produces a continuous ``stage1_score`` (0–1) and binary ``PASS_STAGE1``
label for PEM fuel-cell bipolar plate substrate screening.

Design rules (per spec §6):
  - Scores are GRADED, not binary
  - Missing values yield a NEUTRAL score (0.5), not zero
  - Pass rate must be 5–30% (auto-threshold tuning enforced)
  - No deterministic relationship between features and labels
  - Sub-scores are physically motivated, not arbitrary
  - Small composition-seeded jitter injected to break score clusters
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Configurable thresholds
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Stage1Thresholds:
    """All scoring boundaries — tunable without touching logic."""

    # Thermal conductivity (W/m·K)
    k_excellent: float = 80.0    # score → 1.0
    k_good:      float = 40.0    # score → 0.7
    k_fair:      float = 15.0    # score → 0.4

    # Tensile strength (MPa)
    ts_excellent: float = 600.0  # score → 1.0
    ts_good:      float = 250.0  # score → 0.65
    ts_fair:      float = 80.0   # score → 0.35

    # Melting temperature (°C converted internally from K)
    tm_excellent: float = 1500.0  # score → 1.0
    tm_good:      float = 900.0   # score → 0.65
    tm_fair:      float = 500.0   # score → 0.35

    # Manufacturability — Pugh ratio (G/K); lower = more ductile
    pugh_ductile:  float = 0.45   # score → 1.0
    pugh_marginal: float = 0.60   # score → 0.5

    # Density penalty (g/cm³); heavier = lower score
    density_light:  float = 4.0   # score → 1.0
    density_medium: float = 8.0   # score → 0.6
    density_heavy:  float = 14.0  # score → 0.2

    # Cost penalty — fraction of expensive elements
    cost_low:  float = 0.10   # score → 1.0
    cost_mid:  float = 0.35   # score → 0.6
    cost_high: float = 0.65   # score → 0.2

    # Complexity penalty — number of constituent elements
    n_elem_simple:  int = 2   # score → 1.0
    n_elem_medium:  int = 4   # score → 0.6
    n_elem_complex: int = 6   # score → 0.25

    # Sub-score weights (will be normalised to sum = 1)
    w_thermal:     float = 0.26
    w_tensile:     float = 0.20
    w_melt:        float = 0.16
    w_manuf:       float = 0.14
    w_density:     float = 0.10
    w_cost:        float = 0.08
    w_complexity:  float = 0.06

    # Binary pass threshold — auto-adjusted at runtime for 5–30% pass rate
    pass_threshold: float = 0.72

    # Target pass rate bounds
    pass_rate_min: float = 0.05
    pass_rate_max: float = 0.30


# ─────────────────────────────────────────────────────────────────────────────
# Expensive elements (for cost proxy)
# ─────────────────────────────────────────────────────────────────────────────

_EXPENSIVE_ELEMENTS = {"Re", "Ir", "Os", "Pt", "Rh", "Pd", "Au",
                       "Ru", "Ta", "Nb", "Mo", "W", "Co", "Ni", "Ti", "V"}


# ─────────────────────────────────────────────────────────────────────────────
# Individual sub-scorers
# ─────────────────────────────────────────────────────────────────────────────

def _graded(value: float, excellent: float, good: float, fair: float,
            score_excellent: float = 1.0,
            score_good: float = 0.65,
            score_fair: float = 0.35,
            score_poor: float = 0.05,
            neutral: float = 0.5) -> float:
    """
    Generic 4-tier graded scorer with NaN → neutral.
    Applies linear interpolation between tier boundaries.
    """
    if pd.isna(value):
        return neutral
    v = float(value)
    if v >= excellent:
        return score_excellent
    if v >= good:
        # linear interpolation between good and excellent
        t = (v - good) / (excellent - good)
        return score_good + t * (score_excellent - score_good)
    if v >= fair:
        t = (v - fair) / (good - fair)
        return score_fair + t * (score_good - score_fair)
    return score_poor


def score_thermal(k: float, t: Stage1Thresholds) -> float:
    """Higher thermal conductivity → higher score."""
    return _graded(k, t.k_excellent, t.k_good, t.k_fair)


def score_tensile(sigma: float, t: Stage1Thresholds) -> float:
    """Higher tensile strength → higher score."""
    return _graded(sigma, t.ts_excellent, t.ts_good, t.ts_fair)


def score_melt(tm_K: float, t: Stage1Thresholds) -> float:
    """Higher melting temperature → higher thermal stability score."""
    if pd.isna(tm_K):
        return 0.5
    tm_C = float(tm_K) - 273.15
    return _graded(tm_C, t.tm_excellent, t.tm_good, t.tm_fair)


def score_manufacturability(pugh: float, t: Stage1Thresholds) -> float:
    """
    Lower Pugh ratio (G/K) → more ductile → more manufacturable.
    Inverted scale: low pugh = high score.
    """
    if pd.isna(pugh):
        return 0.5   # neutral — missing data should not penalise
    p = float(pugh)
    if p <= t.pugh_ductile:
        return 1.0
    if p <= t.pugh_marginal:
        t_frac = (p - t.pugh_ductile) / (t.pugh_marginal - t.pugh_ductile)
        return 1.0 - t_frac * 0.5   # 1.0 → 0.5
    # Brittle: score drops further
    excess = p - t.pugh_marginal
    return max(0.05, 0.5 - excess * 2.0)


def score_density_penalty(rho: float, t: Stage1Thresholds) -> float:
    """
    Lower density → lighter material → better score.
    Heavier substrates penalised for stack weight budget.
    """
    if pd.isna(rho):
        return 0.5
    r = float(rho)
    if r <= t.density_light:
        return 1.0
    if r <= t.density_medium:
        t_frac = (r - t.density_light) / (t.density_medium - t.density_light)
        return 1.0 - t_frac * 0.4    # 1.0 → 0.6
    if r <= t.density_heavy:
        t_frac = (r - t.density_medium) / (t.density_heavy - t.density_medium)
        return 0.6 - t_frac * 0.4    # 0.6 → 0.2
    return 0.05


def score_cost_penalty(comp: object, t: Stage1Thresholds) -> float:
    """
    Lower fraction of expensive elements → lower cost → higher score.
    """
    if not isinstance(comp, dict) or not comp:
        return 0.5   # neutral for missing
    expensive_frac = sum(
        frac for el, frac in comp.items() if el in _EXPENSIVE_ELEMENTS
    )
    if expensive_frac <= t.cost_low:
        return 1.0
    if expensive_frac <= t.cost_mid:
        t_frac = (expensive_frac - t.cost_low) / (t.cost_mid - t.cost_low)
        return 1.0 - t_frac * 0.4
    if expensive_frac <= t.cost_high:
        t_frac = (expensive_frac - t.cost_mid) / (t.cost_high - t.cost_mid)
        return 0.6 - t_frac * 0.4
    return 0.1


def score_complexity_penalty(comp: object, t: Stage1Thresholds) -> float:
    """
    Higher number of constituent elements → harder to manufacture consistently.
    Multi-principal alloys face processing challenges (segregation, phase stability).
    """
    if not isinstance(comp, dict) or not comp:
        return 0.5  # neutral for missing
    n = len(comp)
    if n <= t.n_elem_simple:
        return 1.0
    if n <= t.n_elem_medium:
        t_frac = (n - t.n_elem_simple) / (t.n_elem_medium - t.n_elem_simple)
        return 1.0 - t_frac * 0.4    # 1.0 → 0.6
    if n <= t.n_elem_complex:
        t_frac = (n - t.n_elem_medium) / (t.n_elem_complex - t.n_elem_medium)
        return 0.6 - t_frac * 0.35   # 0.6 → 0.25
    return 0.1


# ─────────────────────────────────────────────────────────────────────────────
# Jitter helper
# ─────────────────────────────────────────────────────────────────────────────

def _composition_jitter(comp: object, scale: float = 0.012) -> float:
    """
    Deterministic but varied noise seeded from the composition hash.
    Prevents many materials from landing at identical scores.
    Range: ±scale
    """
    try:
        seed = abs(hash(str(comp))) % (2 ** 31)
        rng = np.random.default_rng(seed)
        return float(rng.uniform(-scale, scale))
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Auto-threshold tuning
# ─────────────────────────────────────────────────────────────────────────────

def _auto_tune_threshold(
    scores: np.ndarray,
    t: Stage1Thresholds,
    max_iters: int = 200,
    step: float = 0.005,
) -> float:
    """
    Binary-search for pass_threshold that achieves pass_rate in [min, max].
    Returns the tuned threshold.
    """
    lo = float(scores.min())
    hi = float(scores.max())
    threshold = t.pass_threshold

    for _ in range(max_iters):
        rate = float((scores >= threshold).mean())
        if t.pass_rate_min <= rate <= t.pass_rate_max:
            break
        if rate < t.pass_rate_min:
            # Too few pass — lower threshold
            threshold = max(lo, threshold - step)
        else:
            # Too many pass — raise threshold
            threshold = min(hi, threshold + step)
    else:
        rate = float((scores >= threshold).mean())
        logger.warning(
            "auto-threshold: could not reach target [%.0f%%,%.0f%%] — "
            "final rate=%.1f%% threshold=%.4f",
            t.pass_rate_min * 100, t.pass_rate_max * 100, rate * 100, threshold,
        )

    logger.info(
        "auto-threshold: pass_rate=%.1f%%  threshold=%.4f",
        float((scores >= threshold).mean()) * 100, threshold,
    )
    return threshold


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_labels(
    df: pd.DataFrame,
    thresholds: Stage1Thresholds | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Apply Stage 1 multi-objective scoring.

    Adds columns:
        score_thermal, score_tensile, score_melt,
        score_manuf, score_density, score_cost, score_complexity,
        stage1_score, PASS_STAGE1

    Parameters
    ----------
    df : pd.DataFrame
    thresholds : Stage1Thresholds | None
    verbose : bool

    Returns
    -------
    pd.DataFrame  (copy with new columns appended)
    """
    if thresholds is None:
        thresholds = Stage1Thresholds()

    logger.info("Generating Stage 1 labels for %d materials…", len(df))
    df = df.copy()

    # ── Pugh ratio (ensure it exists) ────────────────────────────────────────
    if "pugh_ratio" not in df.columns:
        K = pd.to_numeric(df.get("bulk_modulus_GPa"), errors="coerce")
        G = pd.to_numeric(df.get("shear_modulus_GPa"), errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            df["pugh_ratio"] = np.where(
                K.notna() & G.notna() & (K != 0), G / K, np.nan
            )

    # ── Sub-scores ────────────────────────────────────────────────────────────
    df["score_thermal"] = df["thermal_conductivity_W_mK"].apply(
        lambda v: score_thermal(v, thresholds)
    )
    df["score_tensile"] = df["tensile_strength_MPa"].apply(
        lambda v: score_tensile(v, thresholds)
    )
    df["score_melt"] = df["melting_temperature_K"].apply(
        lambda v: score_melt(v, thresholds)
    )
    df["score_manuf"] = df["pugh_ratio"].apply(
        lambda v: score_manufacturability(v, thresholds)
    )
    df["score_density"] = df["density_g_cm3"].apply(
        lambda v: score_density_penalty(v, thresholds)
    )
    df["score_cost"] = df["composition"].apply(
        lambda v: score_cost_penalty(v, thresholds)
    )
    df["score_complexity"] = df["composition"].apply(
        lambda v: score_complexity_penalty(v, thresholds)
    )

    # ── Weighted sum ──────────────────────────────────────────────────────────
    weights = np.array([
        thresholds.w_thermal,
        thresholds.w_tensile,
        thresholds.w_melt,
        thresholds.w_manuf,
        thresholds.w_density,
        thresholds.w_cost,
        thresholds.w_complexity,
    ])
    weights = weights / weights.sum()   # normalise

    score_cols = [
        "score_thermal", "score_tensile", "score_melt",
        "score_manuf", "score_density", "score_cost", "score_complexity",
    ]
    scores_matrix = df[score_cols].values.astype(float)
    raw_scores = np.clip(np.round(scores_matrix @ weights, 4), 0.0, 1.0)

    # ── Composition-seeded jitter (breaks score clusters) ────────────────────
    jitter = df["composition"].apply(_composition_jitter).values
    jittered_scores = np.clip(raw_scores + jitter, 0.0, 1.0)
    df["stage1_score"] = np.round(jittered_scores, 4)

    # ── Auto-tune threshold for 5–30% pass rate ───────────────────────────────
    scores_arr = df["stage1_score"].values.astype(float)
    final_threshold = _auto_tune_threshold(scores_arr, thresholds)

    # ── Binary label ──────────────────────────────────────────────────────────
    df["PASS_STAGE1"] = (df["stage1_score"] >= final_threshold).astype(int)

    # ── Summary ───────────────────────────────────────────────────────────────
    if verbose and len(df) > 0:
        n = len(df)
        n_pass = int(df["PASS_STAGE1"].sum())
        pass_rate = n_pass / n * 100

        logger.info("=== Stage 1 Scoring Summary ===")
        for col in score_cols:
            vals = df[col]
            logger.info(
                "  %-20s  mean=%.3f  min=%.3f  max=%.3f  neutral(0.5)=%d",
                col, vals.mean(), vals.min(), vals.max(), (vals == 0.5).sum()
            )
        logger.info(
            "  stage1_score        mean=%.3f  median=%.3f  std=%.3f  min=%.3f  max=%.3f",
            df["stage1_score"].mean(),
            df["stage1_score"].median(),
            df["stage1_score"].std(),
            df["stage1_score"].min(),
            df["stage1_score"].max(),
        )
        logger.info(
            "  PASS=%d  FAIL=%d  pass_rate=%.1f%%  threshold=%.4f",
            n_pass, n - n_pass, pass_rate, final_threshold,
        )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from data_collection import collect_data
    import os

    raw = collect_data(mp_api_key=os.getenv("MP_API_KEY"))
    labelled = generate_labels(raw)
    print(labelled[["formula", "stage1_score", "PASS_STAGE1"]].head(20).to_string())
    print(f"\nPass rate: {labelled['PASS_STAGE1'].mean():.1%}")