"""
run_stage3_pipeline.py
======================
Stage 3 – Multi-Objective Pareto Optimisation Pipeline

Orchestrates the full Stage-3 workflow:

    1. Load Stage-2 top candidates and merge physical properties.
    2. Compute five normalised engineering objectives.
    3. Identify the Pareto-optimal (non-dominated) set.
    4. Generate trade-off visualisation plots.
    5. Rank Pareto systems by a balanced composite score.
    6. Save outputs and print a console summary.

Run
---
    python run_stage3_pipeline.py

All outputs are written to ``outputs_stage3/``.

What is Pareto optimisation?
----------------------------
When multiple objectives conflict (e.g. high durability vs low cost),
there is no single "best" solution.  Instead, *Pareto optimisation*
finds the **set of solutions where no objective can be improved without
worsening another**.  This set — the *Pareto front* — gives the
decision-maker clear visibility of the design trade-off space.
"""

from __future__ import annotations

import logging
import os
import sys
import time

import pandas as pd

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
OUTPUT_DIR = "outputs_stage3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(OUTPUT_DIR, "pipeline_stage3.log"), mode="w"),
    ],
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Execute the Stage-3 multi-objective optimisation pipeline."""
    t0 = time.time()
    logger.info("=" * 65)
    logger.info("  STAGE 3 — Multi-Objective Pareto Optimisation Pipeline")
    logger.info("=" * 65)

    # ------------------------------------------------------------------
    # Step 1 & 2: Build the objective matrix (load + compute + normalise)
    # ------------------------------------------------------------------
    from stage3_objective_builder import build_objective_matrix

    logger.info("Step 1–2: Building objective matrix from Stage-2 output …")
    candidates = pd.read_csv("outputs_stage2/final_substrate_coating_candidates.csv").head(100)
    stage2_full = pd.read_csv("outputs_stage2/data_labelled_stage2.csv")
    
    stage2_df = candidates.merge(stage2_full, on=["substrate", "coating"], how="left")
    
    obj_df = build_objective_matrix(
        stage2_df=stage2_df,
        output_path=os.path.join(OUTPUT_DIR, "objective_matrix.csv"),
    )
    logger.info("Objective matrix: %d candidates × %d columns", *obj_df.shape)

    # ------------------------------------------------------------------
    # Step 3: Pareto front computation
    # ------------------------------------------------------------------
    from stage3_pareto_optimizer import optimize_systems

    logger.info("Step 3 & 5: Computing Pareto front and Ranking …")
    ranked = optimize_systems(
        obj_df,
        output_front_path=os.path.join(OUTPUT_DIR, "pareto_front_candidates.csv"),
        output_ranked_path=os.path.join(OUTPUT_DIR, "final_material_systems.csv")
    )

    # ------------------------------------------------------------------
    # Step 4: Visualisation
    # ------------------------------------------------------------------
    from stage3_visualization import generate_pareto_plots

    logger.info("Step 4: Generating Pareto trade-off plots …")
    # Merge the is_pareto flag into the full objective matrix for plotting
    obj_df["is_pareto"] = False
    pareto_indices = ranked.index
    obj_df.loc[obj_df.index.isin(pareto_indices), "is_pareto"] = True

    # Fallback: match by substrate+coating if index alignment failed
    if obj_df["is_pareto"].sum() == 0:
        pareto_keys = set(
            zip(ranked["substrate"], ranked["coating"])
        )
        obj_df["is_pareto"] = obj_df.apply(
            lambda r: (r["substrate"], r["coating"]) in pareto_keys, axis=1
        )

    plot_paths = generate_pareto_plots(obj_df, output_dir=OUTPUT_DIR)
    for p in plot_paths:
        logger.info("  • %s", p)

    # Step 5 is already done by optimize_systems above.

    # ------------------------------------------------------------------
    # Step 6: Console summary
    # ------------------------------------------------------------------
    elapsed = time.time() - t0
    logger.info("Pipeline complete in %.1f s.", elapsed)
    logger.info("=" * 65)

    print("\n" + "=" * 65)
    print("  TOP PARETO-OPTIMAL MATERIAL SYSTEMS (balanced ranking)")
    print("=" * 65)
    print(ranked.head(10).to_string())

    print(f"Total Pareto-optimal systems: {len(ranked)}")
    print(f"Outputs saved to: {OUTPUT_DIR}/")
    print(f"  • pareto_front_candidates.csv")
    print(f"  • final_material_systems.csv")
    print(f"  • objective_matrix.csv")
    for p in plot_paths:
        print(f"  • {os.path.basename(p)}")
    print()


if __name__ == "__main__":
    main()
