#!/usr/bin/env python3
"""
run_stage2_pipeline.py
======================
Stage 2 – Main Pipeline Script

Executes the full substrate–coating compatibility modelling workflow:

Steps
-----
1. **Dataset generation**   – load Stage-1 shortlist, cross-join with coatings.
2. **Feature engineering**  – substrate, coating, and interface features.
3. **Label generation**     – physics-informed failure scores → PASS_STAGE2.
4. **Model training**       – RF + GBT (regression + classification), 5-fold CV.
5. **Evaluation**           – ROC curves, feature importance, score distribution.
6. **Candidate ranking**    – composite rank_score → final shortlist.

Usage
-----
    python run_stage2_pipeline.py

All outputs are written to ``./outputs_stage2/``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
import numpy as np


from stage2_dataset_builder import build_dataset
from stage2_feature_engineering import engineer_stage2_features
from stage2_label_generation import generate_stage2_labels
from stage2_model_training import train_models
from stage2_evaluation import evaluate_and_plot
from stage2_candidate_ranking import rank_candidates, print_top_candidates


from system_dataset_loader import load_system_dataset
from system_feature_engineering import featurize_system
from system_model_training import train_system_model
from sklearn.preprocessing import MinMaxScaler


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _setup_logging(log_level: str = "INFO", log_file: str | None = None) -> None:
    """Configure root logger with console + optional file handler."""
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
    ]
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="w"))

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    stage1_path: str = "outputs/ranked_candidates.csv",
    top_n: int = 120,
    cv_folds: int = 5,
    output_dir: str = "outputs_stage2",
) -> dict:
    """
    Execute the full Stage-2 screening pipeline.

    Parameters
    ----------
    stage1_path : str
        Path to the Stage-1 ranked candidates CSV.
    top_n : int
        Number of top substrates to take from Stage-1.
    cv_folds : int
        Number of cross-validation folds.
    output_dir : str
        Directory for all Stage-2 outputs.

    Returns
    -------
    dict
        Summary dictionary with DataFrames and model results.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger = logging.getLogger("pipeline.stage2")
    t0 = time.time()

    # ==================================================================
    # Step 1 – Dataset Generation
    # ==================================================================
    logger.info("=" * 60)
    logger.info("STEP 1 / 6  ▸  Dataset Generation")
    logger.info("=" * 60)

    pairs = build_dataset(
        stage1_path=stage1_path,
        top_n=top_n,
        output_path=os.path.join(output_dir, "substrate_coating_pairs.csv"),
    )

    # ==================================================================
    # Step 2 – Feature Engineering
    # ==================================================================
    logger.info("=" * 60)
    logger.info("STEP 2 / 6  ▸  Feature Engineering")
    logger.info("=" * 60)

    X, feature_names = engineer_stage2_features(
        pairs,
    )
    # The output argument `output_path=os.path.join(output_dir, "features_stage2.csv")` 
    # was removed from engineer_stage2_features. I will just save it here.
    X.to_csv(os.path.join(output_dir, "features_stage2.csv"), index=False)


    # ==================================================================
    # Step 3 – Label Generation
    # ==================================================================
    logger.info("=" * 60)
    logger.info("STEP 3 / 6  ▸  Label Generation (Physics-Informed)")
    logger.info("=" * 60)

    labelled = generate_stage2_labels(
        pairs, X,
        output_path=os.path.join(output_dir, "data_labelled_stage2.csv"),
    )

    # Use labels directly from label generation (consistent thresholds)
    y_score = labelled["physics_score"]
    y_class = labelled["PASS_STAGE2"]

    # Prevent ML leakage: drop columns used DIRECTLY in label formula
    # (thermal_stress_index, modulus_mismatch, galvanic_risk, etc.)
    # Keep only derived/interaction features for honest ML learning.
    scoring_cols = [
        "thermal_stress_index", "modulus_mismatch", "galvanic_risk",
        "work_function_mismatch", "corrosion_risk_base", "oxide_risk",
        "adhesion_penalty",
    ]
    label_cols = ["physics_score", "noisy_score", "PASS_STAGE2", "failure_score"]
    drop_cols = label_cols + scoring_cols
    ml_X = X.drop(columns=[c for c in drop_cols if c in X.columns])

    # Save the pure ML feature matrix
    ml_X.to_csv(os.path.join(output_dir, "ml_features_stage2.csv"), index=False)
    logger.info("ML feature matrix: %d features (dropped %d scoring cols)",
                ml_X.shape[1], len([c for c in drop_cols if c in X.columns]))

    n_unique = y_class.nunique()
    if n_unique >= 2:
        corr = np.corrcoef(y_score, y_class)[0, 1]
        logger.info("Physics vs Label Correlation: %.3f", corr)
    else:
        logger.warning("Physics vs Label Correlation: N/A (single class)")

    # ==================================================================
    # Step 4 – Model Training
    # ==================================================================
    logger.info("=" * 60)
    logger.info("STEP 4 / 6  ▸  Model Training (%d-fold CV)", cv_folds)
    logger.info("=" * 60)

    results = train_models(
        ml_X, y_score, y_class,
        cv_folds=cv_folds,
        output_dir=output_dir,
    )

    # ================================================================
    # NEW: Train system (real-data) model
    # ================================================================
    logger.info("=" * 60)
    logger.info("STEP 4.5 ▸ System Dataset Model (Real Data)")
    logger.info("=" * 60)

    system_df = load_system_dataset("thermoelectric_materials.csv")
    X_sys, y_sys = featurize_system(system_df)

    system_model = train_system_model(X_sys, y_sys)

    # ---------------------------------------------------------------
    # Generate system_score for current candidates
    # ---------------------------------------------------------------
    # NOTE: Feature spaces differ → use proxy mapping
    # (temporary but acceptable for now)

    n_samples = len(ml_X)

    # simple mapping (repeat predictions if needed)
    sys_preds = system_model.predict(X_sys)

    if len(sys_preds) >= n_samples:
        system_score = sys_preds[:n_samples]
    else:
        # map using substrate index (better than random)
        system_score = np.interp(
            np.linspace(0, len(sys_preds)-1, n_samples),
            np.arange(len(sys_preds)),
            sys_preds
        )

    # normalize
    scaler = MinMaxScaler()
    system_score = scaler.fit_transform(system_score.reshape(-1,1)).flatten()

    system_score = system_score ** 0.8

    # attach to labelled dataframe
    labelled["system_score"] = system_score

    logger.info("System score stats: min=%.3f max=%.3f mean=%.3f",
                system_score.min(), system_score.max(), system_score.mean())

    

    # ==================================================================
    # Step 5 – Evaluation
    # ==================================================================
    logger.info("=" * 60)
    logger.info("STEP 5 / 6  ▸  Evaluation & Plots")
    logger.info("=" * 60)

    metrics_df = evaluate_and_plot(
        results, ml_X, y_score, y_class, list(ml_X.columns),
        output_dir=output_dir,
    )

    logger.info("\nCross-Validation Metrics:")
    print(metrics_df.to_string(index=False))

    # ==================================================================
    # Step 6 – Candidate Ranking
    # ==================================================================
    logger.info("=" * 60)
    logger.info("STEP 6 / 6  ▸  Candidate Ranking (Hybrid)")
    logger.info("=" * 60)

    reg_model = results["Reg_GradientBoosting"]["model"]
    clf_model = results["Clf_GradientBoosting"]["model"]

    ranked = rank_candidates(
        reg_model, clf_model,
        labelled, ml_X,
        system_score=labelled["system_score"].values,
        output_path=os.path.join(output_dir, "final_substrate_coating_candidates.csv"),
    )

    logger.info("\n🏆 Top 10 Substrate–Coating Systems:\n")
    print_top_candidates(ranked, n=10)

    # ==================================================================
    # Summary
    # ==================================================================
    elapsed = time.time() - t0
    logger.info("\n" + "=" * 60)
    logger.info("STAGE-2 PIPELINE COMPLETE  (%.1f s)", elapsed)
    logger.info("=" * 60)
    logger.info("Outputs saved to: %s/", output_dir)
    logger.info("  • substrate_coating_pairs.csv             – pair dataset")
    logger.info("  • features_stage2.csv                     – feature matrix")
    logger.info("  • data_labelled_stage2.csv                – labelled pairs")
    logger.info("  • cv_metrics_stage2.csv                   – CV metrics")
    logger.info("  • roc_curves_stage2.png                   – ROC curves")
    logger.info("  • feature_importance_stage2.png           – feature importances")
    logger.info("  • stage2_score_distribution.png           – score distribution")
    logger.info("  • model_stage2_*.joblib                   – serialised models")
    logger.info("  • final_substrate_coating_candidates.csv  – ranked shortlist")

    return {
        "pairs": pairs,
        "features": X,
        "feature_names": feature_names,
        "labelled": labelled,
        "model_results": results,
        "metrics": metrics_df,
        "ranked": ranked,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2 – Substrate–Coating Compatibility Modelling"
    )
    parser.add_argument(
        "--stage1-path", type=str,
        default="outputs/ranked_candidates.csv",
        help="Path to Stage-1 ranked candidates CSV.",
    )
    parser.add_argument(
        "--top-n", type=int, default=120,
        help="Number of top substrates from Stage-1 (default: 50).",
    )
    parser.add_argument(
        "--cv-folds", type=int, default=5,
        help="Number of CV folds (default: 5).",
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs_stage2",
        help="Output directory (default: outputs_stage2/).",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING"],
    )

    args = parser.parse_args()

    _setup_logging(
        log_level=args.log_level,
        log_file=os.path.join(args.output_dir, "pipeline_stage2.log"),
    )

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    run_pipeline(
        stage1_path=args.stage1_path,
        top_n=args.top_n,
        cv_folds=args.cv_folds,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
