
"""
class_abundance_figure.py
Paired bar chart: GT vs Stage 2 (fine-tuned) predicted class abundance.
All numbers hardcoded from casestudy_bio_combined_coverage.py output.
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="figures/casestudy_bio_class_abundance.pdf")
parser.add_argument("--dpi", type=int, default=300)
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Hardcoded data  (from casestudy_bio_combined_coverage.py, fine-tuned model)
# N_GT = 64 unique spectra in the GT eval; N_PRED = 4307 combined dataset
# gt_pct and s2_pct are already percentages from the script output
# ---------------------------------------------------------------------------
N_GT   = 64
N_PRED = 4307

# (class_name, gt_pct, s2_pct)
# Union of top-15 predicted + GT top-15 extras, de-duped
DATA = [
    # Top-15 by S2 predicted abundance
    ("Organooxygen compounds",           85.9,  56.1),
    ("Organic oxides",                   81.2,  29.0),
    ("Carboxylic acids and derivatives", 62.5,   9.5),
    ("Benzene and substituted derivs.",  59.4,   7.2),
    ("Phenols",                          56.2,   7.6),
    ("Organonitrogen compounds",         25.0,  35.9),
    ("Heteroaromatic compounds",         26.6,  25.4),
    ("Azacyclic compounds",              12.5,  25.5),
    ("Fatty Acyls",                      37.5,   1.5),
    ("Oxacyclic compounds",              21.9,  11.1),
    ("Cinnamic acids and derivatives",   35.9,   0.0),
    ("Naphthalenes",                      4.7,  12.0),
    ("Pyridines and derivatives",         0.0,   9.5),
    ("Unsaturated hydrocarbons",          3.1,   7.7),
    ("Quinolines and derivatives",        0.0,   4.7),
    # GT top-15 extras not in top-15 predicted
    ("Benzopyrans",                      17.2,   2.9),
    ("Pyrans",                           17.2,   1.8),
    ("Hydroxy acids and derivatives",    17.2,   0.4),
    ("Flavonoids",                       15.6,   0.4),
    ("Vinylogous acids",                 15.6,   2.6),
    ("Azoles",                            7.8,   3.8),
]

# Sort by GT pct descending (largest GT at top in horizontal chart)
DATA.sort(key=lambda x: x[1], reverse=False)   # ascending=False for imshow; reversed for barh

classes  = [d[0] for d in DATA]
gt_pct   = np.array([d[1] for d in DATA])
s2_pct   = np.array([d[2] for d in DATA])

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size":         9,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

n  = len(classes)
bh = 0.32          # bar height
gap = 0.06         # gap between the two bars in a group

fig, ax = plt.subplots(figsize=(6.5, 6.5))

y = np.arange(n)

COLOR_GT = "#2166AC"   # blue
COLOR_S2 = "#D6604D"   # coral/red

ax.barh(y + (bh + gap) / 2, gt_pct,  height=bh, color=COLOR_GT, alpha=0.88,
        label="Author annotations",          zorder=3)
ax.barh(y - (bh + gap) / 2, s2_pct,  height=bh, color=COLOR_S2, alpha=0.88,
        label="MSClassifier predicted",     zorder=3)

# Subtle grid
ax.xaxis.grid(True, color="#dddddd", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)

# Y-axis
ax.set_yticks(y)
ax.set_yticklabels(classes, fontsize=8)
ax.set_ylim(-bh * 2.2, n - 1 + bh * 2.2)

# X-axis
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
ax.set_xlabel("Proportion of samples", fontsize=9, labelpad=5)
ax.set_xlim(0, 100)


# Legend
patches = [
    mpatches.Patch(color=COLOR_GT, alpha=0.88, label=f"Author annotations  (n = {N_GT} annotations)"),
    mpatches.Patch(color=COLOR_S2, alpha=0.88, label=f"MSClassifier predicted  (n = {N_PRED} spectra, thr = 0.5)"),
]
ax.legend(handles=patches, loc="lower right", frameon=False,
          fontsize=7.5, handlelength=1.1, handleheight=0.9)

ax.set_title("Chemical class abundance: ground truth vs. predicted\n"
             "Tinte et al. case study",
             fontsize=9.5, pad=9, loc="left")

plt.tight_layout()

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
print(f"Saved → {out}")

if out.suffix == ".pdf":
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    print(f"Preview → {png}")
