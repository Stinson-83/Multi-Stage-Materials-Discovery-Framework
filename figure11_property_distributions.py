"""
Figure 11: Property distributions for top 25% vs. bottom 25% Stage 1 candidates.
Validates that rankings capture physical performance via statistically significant
separation (p < 10^-4) using Mann-Whitney U tests.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ── Style ────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams.update({
    "font.family": "serif",
    "axes.edgecolor": "#333",
    "axes.linewidth": 0.8,
    "grid.alpha": 0.3,
})

# ── Load data ────────────────────────────────────────────────────────────────
df = pd.read_csv("outputs/data_labelled.csv")

# ── Define quartiles based on stage1_score ───────────────────────────────────
q75 = df["stage1_score"].quantile(0.75)
q25 = df["stage1_score"].quantile(0.25)

top_25 = df[df["stage1_score"] >= q75].copy()
bot_25 = df[df["stage1_score"] <= q25].copy()

top_25["Quartile"] = "Top 25%"
bot_25["Quartile"] = "Bottom 25%"

combined = pd.concat([top_25, bot_25], ignore_index=True)

print(f"Total materials: {len(df)}")
print(f"Top 25% (score >= {q75:.4f}): {len(top_25)} materials")
print(f"Bottom 25% (score <= {q25:.4f}): {len(bot_25)} materials")

# ── Properties to compare ───────────────────────────────────────────────────
properties = {
    "thermal_conductivity_W_mK": "Thermal Conductivity (W/m·K)",
    "tensile_strength_MPa":      "Tensile Strength (MPa)",
    "yield_strength_MPa":        "Yield Strength (MPa)",
    "youngs_modulus_GPa":         "Young's Modulus (GPa)",
    "density_g_cm3":             "Density (g/cm³)",
    "melting_temperature_K":     "Melting Temperature (K)",
}

# ── Palette ──────────────────────────────────────────────────────────────────
palette = {"Top 25%": "#2196F3", "Bottom 25%": "#FF5722"}

# ── Create figure ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle(
    "Figure 11: Property Distributions — Top 25% vs. Bottom 25% Stage 1 Candidates",
    fontsize=14, fontweight="bold", y=0.98,
)

axes_flat = axes.flatten()

for idx, (col, label) in enumerate(properties.items()):
    ax = axes_flat[idx]

    top_vals = top_25[col].dropna()
    bot_vals = bot_25[col].dropna()

    # Mann-Whitney U test
    if len(top_vals) > 5 and len(bot_vals) > 5:
        stat, pval = stats.mannwhitneyu(top_vals, bot_vals, alternative="two-sided")
    else:
        pval = 1.0

    # Seaborn KDE plot with filled area
    sns.kdeplot(
        data=combined, x=col, hue="Quartile",
        fill=True, alpha=0.35, linewidth=2,
        palette=palette, ax=ax, common_norm=False,
        hue_order=["Top 25%", "Bottom 25%"],
        bw_adjust=0.5,
    )

    # Median lines
    ax.axvline(top_vals.median(), color=palette["Top 25%"], ls="--", lw=1.5, alpha=0.85)
    ax.axvline(bot_vals.median(), color=palette["Bottom 25%"], ls="--", lw=1.5, alpha=0.85)

    # Significance annotation
    if pval < 1e-4:
        sig_text = "p < 10⁻⁴ ✓"
        sig_color = "#2e7d32"
        box_color = "#e8f5e9"
    elif pval < 0.01:
        sig_text = f"p = {pval:.1e}"
        sig_color = "#f57f17"
        box_color = "#fff8e1"
    else:
        sig_text = f"p = {pval:.1e} (n.s.)"
        sig_color = "#c62828"
        box_color = "#ffebee"

    ax.text(
        0.97, 0.95, sig_text,
        transform=ax.transAxes, ha="right", va="top",
        fontsize=9, fontweight="bold", color=sig_color,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=box_color, edgecolor=sig_color, alpha=0.9),
    )

    # Median values
    ax.text(
        0.97, 0.78,
        f"Med ↑ {top_vals.median():.1f}\nMed ↓ {bot_vals.median():.1f}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=8, color="#333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#ccc", alpha=0.85),
    )

    ax.set_xlabel(label, fontsize=10, fontweight="bold")
    ax.set_ylabel("Density", fontsize=9)
    ax.get_legend().remove()  # remove per-subplot legends

# ── Shared legend ────────────────────────────────────────────────────────────
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

legend_elements = [
    Patch(facecolor=palette["Top 25%"], alpha=0.45, label="Top 25% candidates"),
    Patch(facecolor=palette["Bottom 25%"], alpha=0.45, label="Bottom 25% candidates"),
    Line2D([0], [0], color=palette["Top 25%"], ls="--", lw=1.5, label="Top 25% median"),
    Line2D([0], [0], color=palette["Bottom 25%"], ls="--", lw=1.5, label="Bottom 25% median"),
]

fig.legend(
    handles=legend_elements,
    loc="lower center", ncol=4,
    fontsize=10, frameon=True,
    edgecolor="#ccc",
    bbox_to_anchor=(0.5, 0.005),
)

plt.tight_layout(rect=[0, 0.06, 1, 0.95])
out_path = "outputs/figure11_property_distributions.png"
plt.savefig(out_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"\nSaved → {out_path}")

# ── Summary table ────────────────────────────────────────────────────────────
print("\n" + "="*75)
print("Statistical Summary: Top 25% vs Bottom 25%")
print("="*75)
print(f"{'Property':<30} {'Top 25% Med':>12} {'Bot 25% Med':>12} {'p-value':>14} {'Sig?':>6}")
print("-"*75)

for col, label in properties.items():
    t = top_25[col].dropna()
    b = bot_25[col].dropna()
    if len(t) > 5 and len(b) > 5:
        _, p = stats.mannwhitneyu(t, b, alternative="two-sided")
    else:
        p = 1.0
    sig = "  ✓" if p < 1e-4 else "  ✗"
    print(f"{label:<30} {t.median():>12.2f} {b.median():>12.2f} {p:>14.2e} {sig:>6}")

print("="*75)
