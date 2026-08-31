"""
Per-class frequency mirror bar chart for MIST-HMCNF.

Top panel  : bar height = MSG test frequency, color = Stage 2 APmacro (plasma)
Bottom panel: bar height = MSG test frequency (mirrored), color = Stage 1 APmacro (plasma)

Classes are grouped by superclass (ordered by mean Stage 2 AP, high→low),
then sorted high→low MSG test frequency within each group.

Superclass labels appear in a middle band between the two mirror panels,
flanked by tick marks at group boundaries.

Outputs:
  figures/per_class_apmacro_figure.pdf
  figures/per_class_apmacro_figure.png
"""

import json
import os
import pickle

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.utils.eval import get_ontology_dict


PREDS_STAGE2    = "results/20260819_fp_stage2_hmcnf_filtered_eval/preds.pkl"
PREDS_STAGE1    = "results/20260819_fp_stage1_hmcnf_filtered_eval/preds.pkl"
CLASSYFIRE_JSON = "data/classyfire/classyfire.json"
MSG_TSV         = "data/msgym/MassSpecGym.tsv"
OBO_PATH        = "ChemOnt_2_1.obo"
OUTPUT_DIR      = "figures"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading classyfire.json ...")
with open(CLASSYFIRE_JSON) as f:
    classyfire_data = json.load(f)

print("Loading MassSpecGym.tsv ...")
gym_df = pd.read_csv(MSG_TSV, sep="\t")
test_df = gym_df[gym_df["fold"] == "test"].copy()
spec_to_smiles = test_df.set_index("identifier")["smiles"].to_dict()

print("Loading preds (Stage 2) ...")
with open(PREDS_STAGE2, "rb") as f:
    pred_df_s2 = pickle.load(f)

print("Loading preds (Stage 1) ...")
with open(PREDS_STAGE1, "rb") as f:
    pred_df_s1 = pickle.load(f)




print("Building ontology ...")
ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict(OBO_PATH)

name_to_id  = {v["name"]: k for k, v in ontology_dict_by_id.items()}
tier3_ids   = set(tier_to_id[3])
tier3_names = {ontology_dict_by_id[i]["name"] for i in tier3_ids}
tier2_ids   = set(tier_to_id[2])

def get_superclass(class_name):
    node_id = name_to_id.get(class_name)
    if node_id is None:
        return None
    visited = set()
    while node_id:
        if node_id in visited:
            break
        visited.add(node_id)
        if node_id in tier2_ids:
            return ontology_dict_by_id[node_id]["name"]
        node = ontology_dict_by_id.get(node_id)
        if node is None:
            break
        node_id = node.get("is_a")  # plain string or None
    return None


non_class_cols  = {"labels", "eval_level", "spec_id"}
pred_class_cols = [c for c in pred_df_s2.columns if c not in non_class_cols]
eval_classes    = [c for c in pred_class_cols if c in tier3_names]
print(f"  {len(eval_classes)} tier-3 eval classes")


print("Building ground-truth labels ...")
spec_ids = pred_df_s2["spec_id"].tolist()

class_to_gt = {}
for cls in eval_classes:
    gt = np.zeros(len(spec_ids), dtype=np.float32)
    for i, sid in enumerate(spec_ids):
        sm = spec_to_smiles.get(sid)
        if sm and sm in classyfire_data:
            if cls in classyfire_data[sm].get("Ancestors", []):
                gt[i] = 1.0
    class_to_gt[cls] = gt


print("Computing per-class AP ...")

def compute_per_class_ap(pred_df, eval_classes, class_to_gt):
    ap_dict   = {}
    freq_dict = {}
    for cls in eval_classes:
        gt = class_to_gt[cls]
        if gt.sum() == 0:
            continue
        ap_dict[cls]   = average_precision_score(gt, pred_df[cls].to_numpy())
        freq_dict[cls] = int(gt.sum())
    return ap_dict, freq_dict

ap_s2, freq_s2 = compute_per_class_ap(pred_df_s2, eval_classes, class_to_gt)
ap_s1, _       = compute_per_class_ap(pred_df_s1, eval_classes, class_to_gt)

shared_classes = [c for c in ap_s2 if c in ap_s1]
print(f"  {len(shared_classes)} classes with test positives in both models")

class_superclass = {}
for cls in shared_classes:
    sc = get_superclass(cls)
    if sc is not None:
        class_superclass[cls] = sc

superclass_to_classes = {}
for cls, sc in class_superclass.items():
    superclass_to_classes.setdefault(sc, []).append(cls)

sc_mean_ap = {
    sc: np.mean([ap_s2[c] for c in classes])
    for sc, classes in superclass_to_classes.items()
}
ordered_superclasses = sorted(sc_mean_ap, key=sc_mean_ap.get, reverse=True)

ordered_classes = []
sc_boundaries   = []   # (start_idx, end_idx, superclass_name)
idx = 0
for sc in ordered_superclasses:
    # Sort within group by test frequency, high→low
    classes_sorted = sorted(
        superclass_to_classes[sc],
        key=lambda c: freq_s2[c],
        reverse=True,
    )
    sc_boundaries.append((idx, idx + len(classes_sorted), sc))
    ordered_classes.extend(classes_sorted)
    idx += len(classes_sorted)

n = len(ordered_classes)
print(f"  {n} classes across {len(ordered_superclasses)} superclasses")

freq_vals  = np.array([freq_s2[c] for c in ordered_classes], dtype=float)
ap_s2_vals = np.array([ap_s2[c]   for c in ordered_classes])
ap_s1_vals = np.array([ap_s1[c]   for c in ordered_classes])

ap_norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
cmap    = cm.plasma

colors_s2 = [cmap(ap_norm(v)) for v in ap_s2_vals]
colors_s1 = [cmap(ap_norm(v)) for v in ap_s1_vals]

log_freq  = np.log10(np.maximum(freq_vals, 1))
max_log   = log_freq.max()

LABEL_BAND_H = 0.6   # inches for middle label row

fig_width    = max(14, n * 0.12)
bar_panel_h  = 3.5   # inches each panel

fig = plt.figure(figsize=(fig_width, bar_panel_h * 2 + LABEL_BAND_H + 1.0))

gs = fig.add_gridspec(
    3, 1,
    height_ratios=[bar_panel_h, LABEL_BAND_H, bar_panel_h],
    hspace=0,
)

ax_top = fig.add_subplot(gs[0])
ax_mid = fig.add_subplot(gs[1])
ax_bot = fig.add_subplot(gs[2])

x_pos = np.arange(n)
bar_w = 0.85

# Top panel (Stage 2)
ax_top.bar(x_pos, log_freq, width=bar_w, color=colors_s2, linewidth=0)
ax_top.set_xlim(-0.8, n - 0.2)
ax_top.set_ylim(0, max_log + 0.25)
ax_top.set_xticks([])
ax_top.spines["bottom"].set_visible(False)
ax_top.spines["top"].set_visible(False)
ax_top.spines["right"].set_visible(False)
ax_top.set_ylabel("MSG test frequency", fontsize=9, labelpad=4)

# Power-of-10 y ticks
top_ticks = list(range(0, int(np.ceil(max_log)) + 1))
ax_top.set_yticks(top_ticks)
ax_top.set_yticklabels([f"$10^{{{v}}}$" for v in top_ticks], fontsize=7)
ax_top.text(
    0.01, 0.96, "Stage 2 (fine-tuned)",
    transform=ax_top.transAxes, fontsize=8, va="top", style="italic", color="#333333"
)

# Middle label band
ax_mid.set_xlim(-0.8, n - 0.2)
ax_mid.set_ylim(0, 1)
ax_mid.axis("off")

def make_two_line(name):
    """Split a superclass name at a natural word boundary near the middle."""
    words = name.split()
    mid   = len(words) // 2
    return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])

# 1-indexed treatment per position in ordered_superclasses
LABEL_TREATMENT = {
    1:  "number",
    2:  "number",
    3:  "number",
    4:  "number",
    5:  "number",
    6:  "number",
    7:  "number",
    8:  "number",
    9:  "two_line",
    10: "two_line",
    11: "number",
    12: "two_line",
    13: "full",
    14: "full",
    15: "full",
    16: "number",
    17: "number",
    18: "number",
    19: "number",
    20: "number",
}

legend_entries = []   # (number, full_name) for numbered superclasses

for i, (start, end, sc_name) in enumerate(sc_boundaries):
    pos      = i + 1          # 1-indexed
    mid_x    = (start + end - 1) / 2.0
    treatment = LABEL_TREATMENT.get(pos, "full")

    if treatment == "number":
        label_text = str(pos)
        legend_entries.append((pos, sc_name))
        fs = 7
        lh = 1.0
    elif treatment == "two_line":
        label_text = make_two_line(sc_name)
        fs = 5.5
        lh = 1.1
    else:  # full
        label_text = sc_name
        fs = 6.0
        lh = 1.0

    # Tick marks at group edges
    for edge in [start - 0.5, end - 0.5]:
        ax_mid.plot(
            [edge, edge], [0.05, 0.95],
            color="#888888", linewidth=0.8,
            transform=ax_mid.get_xaxis_transform(), clip_on=False,
        )
    # Horizontal lines spanning the group
    for y_frac in [0.05, 0.95]:
        ax_mid.plot(
            [start - 0.5, end - 0.5], [y_frac, y_frac],
            color="#888888", linewidth=0.6,
            transform=ax_mid.get_xaxis_transform(), clip_on=False,
        )
    # Label
    ax_mid.text(
        mid_x, 0.5, label_text,
        ha="center", va="center",
        fontsize=fs, color="#222222",
        linespacing=lh,
        transform=ax_mid.get_xaxis_transform(),
        clip_on=False,
    )

# Numbered superclass legend (top-right whitespace of ax_top)
if legend_entries:
    legend_lines = [f"{num}. {name}" for num, name in legend_entries]
    half = (len(legend_lines) + 1) // 2
    col1_text = "\n".join(legend_lines[:half])
    col2_text = "\n".join(legend_lines[half:])
    # Both columns left-aligned so numbers line up; anchored to top-right whitespace
    ax_top.text(
        0.73, 0.97, col1_text,
        fontsize=6.0, va="top", ha="left",
        family="monospace", color="#333333",
        transform=ax_top.transAxes,
        linespacing=1.4,
    )
    ax_top.text(
        0.87, 0.97, col2_text,
        fontsize=6.0, va="top", ha="left",
        family="monospace", color="#333333",
        transform=ax_top.transAxes,
        linespacing=1.4,
    )

# Bottom panel (Stage 1)
ax_bot.bar(x_pos, log_freq, width=bar_w, color=colors_s1, linewidth=0)
ax_bot.set_xlim(-0.8, n - 0.2)
ax_bot.set_ylim(max_log + 0.25, 0)   # inverted
ax_bot.set_xticks([])
ax_bot.spines["top"].set_visible(False)
ax_bot.spines["bottom"].set_visible(False)
ax_bot.spines["right"].set_visible(False)
ax_bot.set_ylabel("MSG test frequency", fontsize=9, labelpad=4)

bot_ticks = list(range(0, int(np.ceil(max_log)) + 1))
ax_bot.set_yticks(bot_ticks)
ax_bot.set_yticklabels([f"$10^{{{v}}}$" for v in bot_ticks], fontsize=7)
ax_bot.text(
    0.01, 0.04, "Stage 1 (CANOPUS only)",
    transform=ax_bot.transAxes, fontsize=8, va="bottom", style="italic", color="#333333"
)

# Group separators on both bar panels (thin white lines)
for start, _, _ in sc_boundaries:
    if start > 0:
        for ax in (ax_top, ax_bot):
            ax.axvline(x=start - 0.5, color="white", linewidth=0.8, zorder=5)

# Colorbar
sm = cm.ScalarMappable(cmap=cmap, norm=ap_norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=[ax_top, ax_mid, ax_bot], pad=0.01, aspect=40)
cbar.set_label("APmacro (per class)", fontsize=9)
cbar.ax.tick_params(labelsize=8)

# Title
ax_top.set_title(
    "Per-class MassSpecGym test frequency\n"
    "Grouped by superclass;  "
    "within group sorted by frequency;  color = APmacro",
    fontsize=9, pad=6,
)

out_pdf = os.path.join(OUTPUT_DIR, "per_class_apmacro_figure.pdf")
fig.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_pdf}")
plt.close()
