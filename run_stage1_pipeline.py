"""
run_stage1_pipeline.py
======================
Stage 1 – Main Pipeline Orchestrator

Steps
-----
1  Data Collection     → raw materials from MP + optional sources
2  Label Generation    → stage1_score + PASS_STAGE1
3  Feature Engineering → ML-ready feature matrix
4  Model Training      → regression + classification
5  Evaluation & SHAP   → CV metrics, plots, feature importance
6  Candidate Ranking   → top-N materials for downstream stages

Output contract (per spec §9)
------------------------------
outputs/data_raw.csv
outputs/data_labelled.csv
outputs/features.csv
outputs/cv_metrics.csv
outputs/ranked_candidates.csv
outputs/model_*.joblib
outputs/pipeline.log
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from data_collection    import collect_data
from feature_engineering import engineer_features
from label_generation   import generate_labels, Stage1Thresholds
from model_training     import train_models
from evaluation         import evaluate_and_explain
from candidate_ranking  import rank_candidates, print_candidate_table


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

def _setup_logging(log_level: str = "INFO", log_file: str | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="w"))
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    use_api: bool = False,
    cv_folds: int = 5,
    top_n: int = 50,
    output_dir: str = "outputs",
    primary_model: str = "Reg_GradientBoosting",
    max_mp_results: int = 3000,
) -> dict:

    os.makedirs(output_dir, exist_ok=True)
    logger = logging.getLogger("pipeline")
    t0 = time.time()

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1 — Data Collection
    # ══════════════════════════════════════════════════════════════════════════
    _log_step(logger, 1, "Data Collection")

    mp_api_key = os.getenv("MP_API_KEY") if use_api else None
    if use_api and not mp_api_key:
        logger.error(
            "MP_API_KEY environment variable not set but --use-api was given. "
            "Export it before running: export MP_API_KEY=your_key"
        )
        sys.exit(1)

    raw_path = os.path.join(output_dir, "data_raw.csv")
    if os.path.exists(raw_path) and not use_api:
        logger.info("Found existing raw data at %s, skipping collection.", raw_path)
        df_raw = pd.read_csv(raw_path)
    else:
        df_raw = collect_data(
            mp_api_key=mp_api_key,
            output_path=raw_path,
            add_features=False,
            max_mp_results=max_mp_results,
        )

    n_raw = len(df_raw)
    logger.info("Collected %d materials from data sources.", n_raw)

    if n_raw < 20:
        logger.error(
            "Only %d materials collected — too few to proceed. "
            "Check your API key, network, or data sources.", n_raw
        )
        sys.exit(1)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2 — Label Generation
    # ══════════════════════════════════════════════════════════════════════════
    _log_step(logger, 2, "Label Generation")

    thresholds = Stage1Thresholds()
    df_labelled = generate_labels(df_raw, thresholds=thresholds)

    n_pass = int(df_labelled["PASS_STAGE1"].sum())
    pass_rate = n_pass / len(df_labelled) * 100
    logger.info(
        "Labels: %d total | %d pass (%.1f%%) | %d fail",
        len(df_labelled), n_pass, pass_rate, len(df_labelled) - n_pass,
    )

    if pass_rate < 1.0:
        logger.warning(
            "Pass rate is very low (%.1f%%). "
            "Check scoring thresholds or data quality.", pass_rate
        )
    elif pass_rate > 50.0:
        logger.warning(
            "Pass rate is high (%.1f%%). "
            "Consider raising pass_threshold in Stage1Thresholds.", pass_rate
        )

    # Save labelled data
    labelled_path = os.path.join(output_dir, "data_labelled.csv")
    _save_df(df_labelled, labelled_path)
    logger.info("Saved labelled data → %s", labelled_path)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3 — Feature Engineering
    # ══════════════════════════════════════════════════════════════════════════
    _log_step(logger, 3, "Feature Engineering")

    X, feature_names = engineer_features(df_labelled)

    y_score = df_labelled["stage1_score"].values
    y_class = df_labelled["PASS_STAGE1"].values

    logger.info(
        "Feature matrix: %d × %d | class balance: %.1f%% PASS",
        X.shape[0], X.shape[1], y_class.mean() * 100,
    )

    features_path = os.path.join(output_dir, "features.csv")
    X.to_csv(features_path, index=False)
    logger.info("Saved features → %s", features_path)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4 — Model Training
    # ══════════════════════════════════════════════════════════════════════════
    _log_step(logger, 4, "Model Training")

    results = train_models(X, y_score, y_class, cv_folds=cv_folds)

    for name, info in results.items():
        model_path = os.path.join(output_dir, f"model_{name}.joblib")
        joblib.dump(info["model"], model_path)
        logger.info("Saved model → %s", model_path)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 5 — Evaluation & SHAP
    # ══════════════════════════════════════════════════════════════════════════
    _log_step(logger, 5, "Evaluation & SHAP")

    eval_output = evaluate_and_explain(
        results, X, y_score, y_class, feature_names,
        output_dir=output_dir,
        primary_model=primary_model,
    )

    print("\nCross-Validation Metrics:")
    print(eval_output["metrics_summary"].to_string(index=False))

    # Save CV metrics
    cv_path = os.path.join(output_dir, "cv_metrics.csv")
    eval_output["metrics_summary"].to_csv(cv_path, index=False)
    logger.info("Saved CV metrics → %s", cv_path)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 6 — Candidate Ranking
    # ══════════════════════════════════════════════════════════════════════════
    _log_step(logger, 6, "Candidate Ranking")

    reg_model = results["Reg_GradientBoosting"]["model"]
    clf_model = results["Clf_GradientBoosting"]["model"]
    ranked_path = os.path.join(output_dir, "ranked_candidates.csv")

    ranked = rank_candidates(
        reg_model, clf_model, df_labelled, X, feature_names,
        top_n=top_n,
        output_path=ranked_path,
    )

    if ranked is not None and not ranked.empty:
        print(f"\nTop {min(20, len(ranked))} Candidates:\n")
        print_candidate_table(ranked, max_rows=20)
        logger.info("Saved ranked candidates → %s", ranked_path)
    else:
        logger.warning(
            "No candidates were ranked. "
            "Check model predictions and PASS_STAGE1 labels."
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════════════════
    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("STAGE 1 COMPLETE  (%.1f s)", elapsed)
    logger.info("Output directory: %s/", output_dir)
    logger.info("=" * 60)

    return {
        "raw_data":         df_raw,
        "labelled_data":    df_labelled,
        "features":         X,
        "feature_names":    feature_names,
        "model_results":    results,
        "evaluation":       eval_output,
        "ranked_candidates": ranked,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _log_step(logger: logging.Logger, step: int, title: str) -> None:
    logger.info("=" * 60)
    logger.info("STEP %d / 6  ▸  %s", step, title)
    logger.info("=" * 60)


def _save_df(df: pd.DataFrame, path: str) -> None:
    """Safely save a DataFrame — converts non-serialisable columns to str."""
    save = df.copy()
    for col in save.columns:
        if save[col].dtype == object:
            save[col] = save[col].astype(str)
    save.to_csv(path, index=False)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1: Materials substrate screening pipeline."
    )
    parser.add_argument(
        "--use-api", action="store_true",
        help="Use Materials Project API (requires MP_API_KEY env var).",
    )
    parser.add_argument("--cv-folds",    type=int,   default=5)
    parser.add_argument("--top-n",       type=int,   default=50)
    parser.add_argument("--output-dir",  type=str,   default="outputs")
    parser.add_argument("--log-level",   type=str,   default="INFO")
    parser.add_argument(
        "--max-mp-results", type=int, default=3000,
        help="Max number of Materials Project entries to fetch.",
    )
    args = parser.parse_args()

    _setup_logging(
        log_level=args.log_level,
        log_file=os.path.join(args.output_dir, "pipeline.log"),
    )
    warnings.filterwarnings("ignore")

    run_pipeline(
        use_api=args.use_api,
        cv_folds=args.cv_folds,
        top_n=args.top_n,
        output_dir=args.output_dir,
        max_mp_results=args.max_mp_results,
    )


if __name__ == "__main__":
    main()