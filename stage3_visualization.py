"""
stage3_visualization.py
=======================
Stage 3 – Pareto Front Visualisation

Generates scatter plots that illustrate the trade-off landscape across
engineering objectives.  Pareto-optimal systems are highlighted in red
so that the engineer can immediately see the efficient frontier.

Plots produced
--------------
1. **Thermal vs Durability** – two performance axes most relevant to PEM
   fuel-cell stack lifetime.
2. **Cost vs Durability** – classic performance-vs-cost trade-off.
3. **Weight vs Conductivity** – important for automotive power-to-weight
   ratio and ohmic losses.
"""

from __future__ import annotations

import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _scatter_with_pareto(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    save_path: str,
) -> None:
    """
    Create a scatter plot with all candidates in grey and Pareto-optimal
    systems highlighted in red.

    Parameters
    ----------
    df : pd.DataFrame
        Full objective matrix; must contain *x_col*, *y_col*, and ``is_pareto``.
    x_col, y_col : str
        Column names for the x and y axes.
    x_label, y_label : str
        Human-readable axis labels.
    title : str
        Plot title.
    save_path : str
        File path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Non-Pareto points (grey, smaller)
    non_pareto = df[~df["is_pareto"]]
    ax.scatter(
        non_pareto[x_col], non_pareto[y_col],
        c="silver", edgecolors="grey", s=40, alpha=0.7,
        label="Dominated",
    )

    # Pareto-optimal points (red, larger)
    pareto = df[df["is_pareto"]]
    ax.scatter(
        pareto[x_col], pareto[y_col],
        c="red", edgecolors="darkred", s=90, alpha=0.9,
        label="Pareto-optimal", zorder=5,
    )

    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved plot → %s", save_path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_pareto_plots(
    df: pd.DataFrame,
    output_dir: str = "outputs_stage3",
) -> list[str]:
    """
    Generate the three standard Pareto trade-off visualisations.

    Parameters
    ----------
    df : pd.DataFrame
        Objective matrix **with** the ``is_pareto`` boolean column
        (as produced by :func:`stage3_pareto_optimizer.compute_pareto_front`
        after merging back into the full set).
    output_dir : str
        Directory to save the PNG files.

    Returns
    -------
    list[str]
        Paths of the saved PNG files.
    """
    plots = [
        # (x_col, y_col, xlabel, ylabel, title, filename)
        (
            "obj_thermal", "obj_durability",
            "Thermal Conductivity Score", "Durability Score",
            "Pareto Front — Thermal vs Durability",
            "pareto_thermal_vs_durability.png",
        ),
        (
            "obj_cost", "obj_durability",
            "Cost Score (higher = cheaper)", "Durability Score",
            "Pareto Front — Cost vs Durability",
            "pareto_cost_vs_durability.png",
        ),
        (
            "obj_weight", "obj_electrical",
            "Weight Score (higher = lighter)", "Electrical Conductivity Score",
            "Pareto Front — Weight vs Conductivity",
            "pareto_weight_vs_conductivity.png",
        ),
    ]

    saved_paths: list[str] = []
    for x_col, y_col, xlabel, ylabel, title, fname in plots:
        path = os.path.join(output_dir, fname)
        _scatter_with_pareto(df, x_col, y_col, xlabel, ylabel, title, path)
        saved_paths.append(path)

    return saved_paths


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from stage3_objective_builder import build_objective_matrix
    from stage3_pareto_optimizer import compute_pareto_front

    obj = build_objective_matrix()
    pareto = compute_pareto_front(obj)
    # Merge is_pareto flag back into full set for plotting
    obj["is_pareto"] = False
    obj.loc[pareto.index, "is_pareto"] = True
    generate_pareto_plots(obj)
