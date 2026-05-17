"""
stage2_label_generation.py
==========================
Stage 2 – Label Generation Module

Generates physics-informed continuous compatibility scores and
binary labels for substrate-coating pairs.

Uses a **hybrid penalty model**:
  failure = 0.5 × weighted_avg + 0.5 × worst_case_penalty

Auto-threshold finds a PASS cutoff targeting a 30–50% pass rate.

Per-coating percentile normalization prevents single-coating dominance
while preserving physics-based ranking within each coating group.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scoring Weights (Must sum to 1.0)
# ---------------------------------------------------------------------------

WEIGHTS = {
    "thermal_stress":   0.25,
    "mod_mismatch":     0.18,
    "corr_interact":    0.15,
    "galvanic":         0.12,
    "work_function":    0.10,
    "anisotropy":       0.08,
    "oxide":            0.07,
    "adhesion_penalty": 0.05,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_robust(series: pd.Series, low_q: float = 0.02, high_q: float = 0.98) -> pd.Series:
    """Robust 0-1 scaling using quantile clipping."""
    s = series.copy().astype(float)
    q_lo = s.quantile(low_q)
    q_hi = s.quantile(high_q)
    if pd.isna(q_hi) or pd.isna(q_lo) or q_hi <= q_lo:
        q_lo, q_hi = s.min(), s.max()
    if q_hi <= q_lo:
        return pd.Series(0.5, index=s.index)
    s = s.clip(lower=q_lo, upper=q_hi)
    return (s - q_lo) / (q_hi - q_lo)


def _auto_tune_threshold(
    scores: np.ndarray,
    target_min: float = 0.30,
    target_max: float = 0.50,
) -> float:
    """Percentile-based threshold search targeting 30-50% pass rate."""
    for pct in np.arange(40, 85, 1):
        threshold = float(np.percentile(scores, pct))
        rate = float((scores >= threshold).mean())
        if target_min <= rate <= target_max:
            return threshold
    # Fallback: median
    threshold = float(np.median(scores))
    final_rate = float((scores >= threshold).mean())
    logger.warning(
        "auto-threshold: percentile search ended at %.3f (pass_rate=%.1f%%)",
        threshold, final_rate * 100,
    )
    return threshold


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_stage2_labels(
    pairs_df: pd.DataFrame,
    features_df: pd.DataFrame,
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Compute compatibility scores and binary labels for Stage 2 pairs.

    Scoring model:
    1. Normalize each risk component to 0-1 (1 = worst risk)
    2. Weighted average (50%) + worst-case penalty (50%)
    3. Single nonlinear amplification (^1.5)
    4. Per-coating percentile re-ranking to prevent single-coating dominance
    5. Auto-threshold for 30-50% pass rate
    """
    logger.info("Generating Stage-2 target labels for %d pairs…", len(pairs_df))
    df = pairs_df.copy()

    # Verify weights sum to 1.0
    w_sum = sum(WEIGHTS.values())
    if not np.isclose(w_sum, 1.0):
        logger.warning("Stage 2 weights sum to %.3f. Normalising.", w_sum)
        for k in WEIGHTS:
            WEIGHTS[k] /= w_sum

    # ------------------------------------------------------------------
    # Normalise feature columns to 0–1 risk scales (1 = worst risk)
    # ------------------------------------------------------------------
    components = {}
    components["thermal_stress"] = _normalize_robust(
        features_df.get("thermal_stress_index", pd.Series(0, index=df.index))
    )
    components["mod_mismatch"] = _normalize_robust(
        features_df.get("modulus_mismatch", pd.Series(0, index=df.index))
    )
    components["galvanic"] = _normalize_robust(
        features_df.get("galvanic_risk", pd.Series(0, index=df.index))
    )
    components["work_function"] = _normalize_robust(
        features_df.get("work_function_mismatch", pd.Series(0, index=df.index))
    )
    components["corr_interact"] = _normalize_robust(
        features_df.get("corrosion_risk_base", pd.Series(0, index=df.index))
    )
    components["anisotropy"] = _normalize_robust(
        abs(features_df.get("elastic_anisotropy", pd.Series(0, index=df.index)))
    )
    components["oxide"] = features_df.get(
        "oxide_risk", pd.Series(0, index=df.index)
    ).astype(float)
    components["adhesion_penalty"] = features_df.get(
        "adhesion_penalty", pd.Series(0, index=df.index)
    ).astype(float)

    # ------------------------------------------------------------------
    # Hybrid scoring: weighted average + worst-case penalty
    # ------------------------------------------------------------------
    # 1. Weighted average
    weighted_avg = sum(WEIGHTS[k] * components[k] for k in WEIGHTS)

    # 2. Worst-case from critical failure modes
    critical_stack = pd.concat([
        components["thermal_stress"],
        components["corr_interact"],
        components["galvanic"],
        components["mod_mismatch"],
    ], axis=1)
    worst_case = critical_stack.max(axis=1)

    # 3. Combine
    failure_score = 0.50 * weighted_avg + 0.50 * worst_case

    # 4. Single nonlinear amplification to spread scores
    failure_score = failure_score ** 1.5

    # 5. Convert to compatibility score
    physics_score = (1.0 - failure_score).clip(0.0, 1.0)

    # ------------------------------------------------------------------
    # Per-coating percentile normalization (prevents DLC dominance)
    # Within each coating group, re-rank substrates using percentiles.
    # Then blend: 70% physics-based + 30% within-coating rank.
    # This preserves physics ordering but ensures each coating
    # contributes candidates proportionally.
    # ------------------------------------------------------------------
    df["_raw_physics"] = physics_score.values

    # Within-coating percentile rank (0 = worst substrate for this coating, 1 = best)
    within_coat_rank = df.groupby("coating")["_raw_physics"].rank(pct=True)

    # Blend: mostly physics, but boost substrates that are good FOR their coating
    physics_score_blended = 0.70 * df["_raw_physics"] + 0.30 * within_coat_rank

    # Re-normalize to 0-1
    ps_min = physics_score_blended.min()
    ps_max = physics_score_blended.max()
    if ps_max > ps_min:
        physics_score_blended = (physics_score_blended - ps_min) / (ps_max - ps_min)

    df["physics_score"] = physics_score_blended.values
    df.drop(columns=["_raw_physics"], inplace=True)

    # ------------------------------------------------------------------
    # Auto-threshold for 30-50% pass rate
    # ------------------------------------------------------------------
    threshold = _auto_tune_threshold(df["physics_score"].values)
    df["PASS_STAGE2"] = (df["physics_score"] >= threshold).astype(int)

    logger.info("  Auto-threshold: %.4f", threshold)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    n_pass = int(df["PASS_STAGE2"].sum())
    n_fail = len(df) - n_pass
    pass_rate = n_pass / len(df) * 100

    if n_pass > 0 and n_fail > 0:
        corr = np.corrcoef(df["physics_score"], df["PASS_STAGE2"])[0, 1]
        logger.info("Physics vs Label Correlation: %.3f", corr)
    else:
        logger.warning("Physics vs Label Correlation: N/A (single class)")

    logger.info("Pass Rate: %.1f%%", pass_rate)

    # Per-coating pass breakdown
    coat_stats = df.groupby("coating")["PASS_STAGE2"].agg(["sum", "count"])
    coat_stats["rate"] = coat_stats["sum"] / coat_stats["count"] * 100
    logger.info("=== Per-Coating Pass Rates ===")
    for coat, row in coat_stats.iterrows():
        logger.info("  %-18s : %2d/%2d (%.0f%%)", coat, int(row["sum"]), int(row["count"]), row["rate"])

    logger.info("=== Stage-2 Labelling Summary ===")
    logger.info("  physics_score range: %.3f – %.3f (mean: %.3f, std: %.3f)",
                df["physics_score"].min(), df["physics_score"].max(),
                df["physics_score"].mean(), df["physics_score"].std())
    logger.info("  threshold: %.4f", threshold)
    logger.info("  PASS=%d, FAIL=%d, pass_rate=%.1f%%", n_pass, n_fail, pass_rate)

    if output_path:
        df.to_csv(output_path, index=False)
        logger.info("Saved Stage-2 labelled dataset → %s", output_path)

    return df

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from stage2_dataset_builder import build_dataset
    from stage2_feature_engineering import engineer_stage2_features

    pairs = build_dataset()
    X, _ = engineer_stage2_features(pairs)
    labelled = generate_stage2_labels(pairs, X)

    cols = [c for c in ["substrate", "coating", "physics_score", "PASS_STAGE2"] if c in labelled.columns]
    print(labelled[cols].head(15).to_string())
