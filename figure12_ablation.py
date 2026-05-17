"""
Figure 12: Ablation Study – Impact of Removing Pipeline Components
Generates a grouped bar chart comparing S1 AUC, S2 AUC, and DOE-compliant systems
across different ablation configurations.
"""

import matplotlib.pyplot as plt
import numpy as np

# ── Data from Table 9 ──
configs = [
    "Full Pipeline",
    "No Physics\nFeatures",
    "No Interface\nModeling",
    "No Pareto\nOptimization",
    "No DOE\nValidation",
]

s1_auc = [0.953, 0.891, np.nan, np.nan, np.nan]
s2_auc = [0.931, 0.874, 0.712, np.nan, np.nan]
doe_pass = [8, 2, 3, 4, 24]

# ── Plot setup ──
fig, ax1 = plt.subplots(figsize=(12, 6.5))

x = np.arange(len(configs))
bar_w = 0.22

# Color palette
c_s1 = "#3A86FF"
c_s2 = "#8338EC"
c_doe = "#FF006E"

# ── Bars for S1 AUC and S2 AUC (left axis) ──
s1_vals = [v if not np.isnan(v) else 0 for v in s1_auc]
s2_vals = [v if not np.isnan(v) else 0 for v in s2_auc]

bars1 = ax1.bar(x - bar_w, s1_vals, bar_w, label="Stage 1 AUC",
                color=c_s1, edgecolor="white", linewidth=0.8, zorder=3)
bars2 = ax1.bar(x, s2_vals, bar_w, label="Stage 2 AUC",
                color=c_s2, edgecolor="white", linewidth=0.8, zorder=3)

# Mark N/A bars with hatching
for i, v in enumerate(s1_auc):
    if np.isnan(v):
        bars1[i].set_height(0.05)
        bars1[i].set_alpha(0.25)
        bars1[i].set_hatch("///")
        ax1.text(x[i] - bar_w, 0.07, "N/A", ha="center", va="bottom",
                 fontsize=7.5, color=c_s1, fontweight="bold")

for i, v in enumerate(s2_auc):
    if np.isnan(v):
        bars2[i].set_height(0.05)
        bars2[i].set_alpha(0.25)
        bars2[i].set_hatch("///")
        ax1.text(x[i], 0.07, "N/A", ha="center", va="bottom",
                 fontsize=7.5, color=c_s2, fontweight="bold")

ax1.set_ylabel("AUC Score", fontsize=13, fontweight="bold", color="#333")
ax1.set_ylim(0, 1.15)
ax1.set_yticks(np.arange(0, 1.1, 0.1))
ax1.tick_params(axis="y", labelsize=10)

# Value labels on AUC bars
for bar, val in zip(bars1, s1_auc):
    if not np.isnan(val):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
                 color=c_s1)

for bar, val in zip(bars2, s2_auc):
    if not np.isnan(val):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
                 color=c_s2)

# ── Secondary axis for DOE Pass count ──
ax2 = ax1.twinx()
bars3 = ax2.bar(x + bar_w, doe_pass, bar_w, label="DOE-Compliant Systems",
                color=c_doe, edgecolor="white", linewidth=0.8, zorder=3, alpha=0.85)
ax2.set_ylabel("DOE-Compliant Systems", fontsize=13, fontweight="bold", color="#333")
ax2.set_ylim(0, 30)
ax2.tick_params(axis="y", labelsize=10)

# Value labels on DOE bars
for bar, val in zip(bars3, doe_pass):
    label = f"{val}" if val != 24 else f"{val}\n(unfiltered)"
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
             label, ha="center", va="bottom", fontsize=9, fontweight="bold",
             color=c_doe)

# ── X-axis ──
ax1.set_xticks(x)
ax1.set_xticklabels(configs, fontsize=10.5, fontweight="bold")

# ── Highlight full pipeline ──
ax1.axvspan(-0.5, 0.5, color="#E8F5E9", alpha=0.35, zorder=0)

# ── Delta annotations ──
annot_style = dict(fontsize=8.5, fontstyle="italic", color="#555",
                   ha="center", va="top")
ax1.text(x[1] - bar_w, s1_vals[1] - 0.02,
         "−6.5%", **annot_style)
ax1.text(x[1], s2_vals[1] - 0.02,
         "−6.1%", **annot_style)
ax1.text(x[2], 0.712 - 0.02,
         "−23.5%", **annot_style)

# ── Grid & spines ──
ax1.set_axisbelow(True)
ax1.grid(axis="y", linestyle="--", alpha=0.3)
ax1.spines["top"].set_visible(False)
ax2.spines["top"].set_visible(False)

# ── Combined legend ──
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2,
           loc="upper right", framealpha=0.9, fontsize=10,
           edgecolor="#ccc")

# ── Title ──
fig.suptitle("Figure 12: Ablation Study — Impact of Removing Pipeline Components",
             fontsize=14, fontweight="bold", y=0.98, color="#222")

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("/home/kritik/Desktop/222_project/outputs/figure12_ablation_study.png",
            dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig("/home/kritik/Desktop/222_project/outputs/figure12_ablation_study.pdf",
            bbox_inches="tight", facecolor="white")
print("✅ Saved: outputs/figure12_ablation_study.png & .pdf")
plt.show()
