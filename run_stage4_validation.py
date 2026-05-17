"""
run_stage4_validation.py
========================
Stage 4 – Pipeline Runner

Runs DOE constraint validation on the Pareto-optimal substrate–coating
systems from Stage 3, produces a summary CSV and a bar-chart visualisation.
"""

from __future__ import annotations

import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import stage4_doe_validator as validator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_DIR = "outputs_stage4"
RESULTS_CSV = os.path.join(OUTPUT_DIR, "doe_validation_results.csv")
CHART_PNG = os.path.join(OUTPUT_DIR, "doe_constraint_pass_counts.png")
LOG_FILE = os.path.join(OUTPUT_DIR, "pipeline_stage4.log")

# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_constraint_pass_counts(df: pd.DataFrame, save_path: str) -> None:
    """Generate a bar chart showing how many systems pass each DOE constraint."""
    
    # These match the new output columns from stage4_doe_validator.validate_all()
    constraint_cols = [
        "C_Electrical", "C_Thermal", "C_Strength", "C_Stability",
        "C_Corrosion", "C_Hydrogen", "C_Weight", "C_Cost",
    ]
    labels = [
        "Electrical",
        "Thermal",
        "Mech.\nStrength",
        "Thermal\nStability",
        "Corrosion",
        "H₂ Permeability",
        "Weight",
        "Cost",
    ]

    # Convert string "Pass/Fail" to boolean
    pass_counts = [df[col].astype(str).str.startswith("Pass").sum() for col in constraint_cols]
    total = len(df)

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = []
    for count in pass_counts:
        ratio = count / total if total > 0 else 0
        if ratio >= 0.8:
            colors.append("#2ecc71")   # green
        elif ratio >= 0.5:
            colors.append("#f39c12")   # amber
        else:
            colors.append("#e74c3c")   # red

    bars = ax.bar(labels, pass_counts, color=colors, edgecolor="white",
                  linewidth=1.2, zorder=3)

    for bar, count in zip(bars, pass_counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{count}/{total}",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold",
        )

    ax.set_ylabel("Number of Systems Passing", fontsize=13)
    ax.set_title(
        "DOE Bipolar-Plate Constraint Compliance\n"
        f"(Total {total} Pareto-Optimal Systems)",
        fontsize=15, fontweight="bold",
    )
    ax.set_ylim(0, total + 2)
    ax.axhline(y=total, color="gray", linestyle="--", linewidth=0.8,
               label=f"Total = {total}")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(axis="y", alpha=0.3, zorder=0)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved constraint pass-count chart → %s", save_path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_FILE, mode="w"),
        ],
    )
    logger = logging.getLogger(__name__)

    print("=" * 70)
    print("  STAGE 4 — DOE Bipolar-Plate Constraint Validation")
    print("=" * 70)
    print()

    # ---- Step 1: Load candidates -----------------------------------------
    logger.info("STEP 1 — Loading final candidates …")
    
    pareto_path = "outputs_stage3/pareto_front_candidates.csv"
    raw_stage1_path = "outputs/data_raw.csv"
    
    if not os.path.exists(pareto_path):
        logger.error("Missing Stage 3 output: %s", pareto_path)
        sys.exit(1)
    if not os.path.exists(raw_stage1_path):
        logger.error("Missing Stage 1 raw data: %s", raw_stage1_path)
        sys.exit(1)
        
    df_pareto = pd.read_csv(pareto_path)
    df_raw = pd.read_csv(raw_stage1_path)
    
    logger.info("Loaded %d candidate systems from Pareto front.", len(df_pareto))
    print(f"  Loaded {len(df_pareto)} candidate systems.\n")

    # ---- Step 2: Validate all constraints --------------------------------
    logger.info("STEP 2 — Running DOE constraint checks …")
    report = validator.validate_all(df_pareto, df_raw, RESULTS_CSV)
    logger.info("Validation complete.")

    # ---- Step 3: Summary -------------------------------------------------
    total_checked = len(report)
    total_pass = int(report["DOE_PASS"].sum())

    print("-" * 70)
    print("  SUMMARY")
    print("-" * 70)
    print(f"  Total candidates checked      : {total_checked}")
    print(f"  Total DOE-compliant systems   : {total_pass}")
    print()

    if total_pass > 0:
        compliant = report[report["DOE_PASS"]].copy()
        print("  Top DOE-compliant systems:")
        print("  " + "-" * 50)
        for _, row in compliant.iterrows():
            print(f"    ✓  {row['substrate']}  +  {row['coating']}")
        print()
    else:
        print("  ⚠  No systems satisfy ALL DOE constraints.")
        print("  Showing partial compliance breakdown:\n")

    # ---- Step 4: Visualisation -------------------------------------------
    logger.info("STEP 4 — Generating constraint pass-count chart …")
    plot_constraint_pass_counts(report, CHART_PNG)

    print("=" * 70)
    print(f"  Results saved to:  {RESULTS_CSV}")
    print(f"  Chart saved to:    {CHART_PNG}")
    print("=" * 70)

if __name__ == "__main__":
    main()
