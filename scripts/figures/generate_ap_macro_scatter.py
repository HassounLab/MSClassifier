"""
Two-panel scatter figure for MIST-HMCNF Stage 1 vs Stage 2.

Panel A  : Fine-tuning effect by class frequency
  x = MassSpecGym training frequency (log scale)
  y = ΔAPmacro = Stage 2 − Stage 1
  horizontal line at y = 0
  color = superclass

Panel B  : Stage 1 vs Stage 2 AP
  x = Stage 1 APmacro
  y = Stage 2 APmacro
  diagonal y = x
"""

import json
import os
import pickle

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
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
gym_df   = pd.read_csv(MSG_TSV, sep="\t")
test_df  = gym_df[gym_df["fold"] == "test"].copy()
train_df = gym_df[gym_df["fold"] == "train"].copy()

spec_to_smiles_test  = test_df.set_index("identifier")["smiles"].to_dict()
spec_to_smiles_train = train_df.set_index("identifier")["smiles"].to_dict()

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
        node_id = node.get("is_a")
    return None


non_class_cols  = {"labels", "eval_level", "spec_id"}
pred_class_cols = [c for c in pred_df_s2.columns if c not in non_class_cols]
eval_classes    = [c for c in pred_class_cols if c in tier3_names]
print(f"  {len(eval_classes)} tier-3 eval classes")

print("Building test ground-truth labels ...")
spec_ids_test = pred_df_s2["spec_id"].tolist()

class_to_gt_test = {}
for cls in eval_classes:
    gt = np.zeros(len(spec_ids_test), dtype=np.float32)
    for i, sid in enumerate(spec_ids_test):
        sm = spec_to_smiles_test.get(sid)
        if sm and sm in classyfire_data:
            if cls in classyfire_data[sm].get("Ancestors", []):
                gt[i] = 1.0
    class_to_gt_test[cls] = gt

print("Computing MSG train frequency per class ...")
train_spec_ids = list(spec_to_smiles_train.keys())

class_to_train_freq = {}
for cls in eval_classes:
    count = 0
    for sid in train_spec_ids:
        sm = spec_to_smiles_train.get(sid)
        if sm and sm in classyfire_data:
            if cls in classyfire_data[sm].get("Ancestors", []):
                count += 1
    class_to_train_freq[cls] = count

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


ap_s2, freq_test = compute_per_class_ap(pred_df_s2, eval_classes, class_to_gt_test)
ap_s1, _         = compute_per_class_ap(pred_df_s1, eval_classes, class_to_gt_test)

shared_classes = [c for c in ap_s2 if c in ap_s1]
print(f"  {len(shared_classes)} classes with test positives in both models")

class_superclass = {}
for cls in shared_classes:
    sc = get_superclass(cls)
    if sc is not None:
        class_superclass[cls] = sc

# Order superclasses by mean Stage 2 AP (high → low) for consistent legend
sc_groups = {}
for cls, sc in class_superclass.items():
    sc_groups.setdefault(sc, []).append(cls)

sc_mean_ap = {sc: np.mean([ap_s2[c] for c in classes]) for sc, classes in sc_groups.items()}
ordered_superclasses = sorted(sc_mean_ap, key=sc_mean_ap.get, reverse=True)
n_sc = len(ordered_superclasses)

# Use tab20 for superclasses
base_cmap = plt.get_cmap("tab20")
sc_color  = {sc: base_cmap(i / max(n_sc - 1, 1)) for i, sc in enumerate(ordered_superclasses)}

plot_classes = [c for c in shared_classes if c in class_superclass]

ap2    = np.array([ap_s2[c]                for c in plot_classes])
ap1    = np.array([ap_s1[c]                for c in plot_classes])
delta  = ap2 - ap1
train_freq = np.array([class_to_train_freq[c] for c in plot_classes], dtype=float)
colors = [sc_color[class_superclass[c]]     for c in plot_classes]

# Log train frequency for x-axis; shift 0-freq classes to 0.5 so they appear
log_train = np.log10(np.maximum(train_freq, 0.5))

print(f"  Plotting {len(plot_classes)} classes across {n_sc} superclasses")

fig, (ax_a, ax_b) = plt.subplots(
    1, 2,
    figsize=(14, 5.5),
    gridspec_kw={"width_ratios": [1.1, 1]},
)
fig.subplots_adjust(wspace=0.35)

ALPHA   = 0.72
EDGECOL = "none"

for cls, x, y, c in zip(plot_classes, log_train, delta, colors):
    ax_a.scatter(x, y, s=28, color=c, alpha=ALPHA, edgecolors=EDGECOL, linewidths=0.3)

ax_a.axhline(0, color="#444444", linewidth=0.9, linestyle="--", zorder=2)
ax_a.axvline(3.5, color="#444444", linewidth=0.9, linestyle="--", alpha=0.3, zorder=2)

ax_a.set_xlabel("MassSpecGym training examples (log scale)", fontsize=10)
ax_a.set_ylabel(r"$\Delta$AP$_{\mathrm{macro}}$ (fine-tuned $-$ CANOPUS-only)", fontsize=10)
ax_a.set_title("A  Fine-tuning effect by class frequency", fontsize=10, fontweight="bold", loc="left")

# x ticks: powers of 10 from 0 to max
x_max_exp = int(np.ceil(log_train.max()))
ax_a.set_xticks(range(0, x_max_exp + 1))
ax_a.set_xticklabels([f"$10^{{{v}}}$" for v in range(0, x_max_exp + 1)], fontsize=8)
ax_a.set_xlim(-0.4, x_max_exp + 0.3)
ax_a.tick_params(axis="y", labelsize=8)

# Annotate how many above / below zero
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)
n_pos = int((delta > 0).sum())
n_neg = int((delta < 0).sum())
ax_a.text(0.98, 0.97, f"improved: {n_pos}", transform=ax_a.transAxes,
          fontsize=7.5, va="top", ha="right", color="#1a6e1a")
ax_a.text(0.98, 0.91, f"declined: {n_neg}", transform=ax_a.transAxes,
          fontsize=7.5, va="top", ha="right", color="#b82020")

for cls, x, y, c in zip(plot_classes, ap1, ap2, colors):
    ax_b.scatter(x, y, color=c, alpha=ALPHA, edgecolors=EDGECOL, linewidths=0.3)

# y = x diagonal
diag_lo = min(ap1.min(), ap2.min()) - 0.02
diag_hi = max(ap1.max(), ap2.max()) + 0.02
ax_b.plot([diag_lo, diag_hi], [diag_lo, diag_hi],
          color="#444444", linewidth=0.9, linestyle="--", zorder=2)

ax_b.set_xlabel(r"AP$_{\mathrm{macro}}$ - CANOPUS only", fontsize=10)
ax_b.set_ylabel(r"AP$_{\mathrm{macro}}$ - MSGym fine-tuned", fontsize=10)
ax_b.set_title("B  CANOPUS only vs. MSGym fine-tuned per-class AP", fontsize=10, fontweight="bold", loc="left")
ax_b.set_xlim(diag_lo, diag_hi)
ax_b.set_ylim(diag_lo, diag_hi)
ax_b.set_aspect("equal")
ax_b.tick_params(labelsize=8)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)


legend_handles = [
    mpatches.Patch(color=sc_color[sc], label=sc, alpha=0.85)
    for sc in ordered_superclasses
]
fig.legend(
    handles=legend_handles,
    title="Superclass",
    fontsize=6.5,
    title_fontsize=7.5,
    loc="lower center",
    ncol=min(n_sc, 5),
    bbox_to_anchor=(0.5, -0.18),
    framealpha=0.7,
    handlelength=1.0,
    columnspacing=0.8,
    handletextpad=0.4,
)

fig.suptitle(
    "Per-class effect of fine-tuning on MassSpecGym test set",
    fontsize=10, y=1.01,
)

out_pdf = os.path.join(OUTPUT_DIR, "per_class_apmacro_figure.pdf")
fig.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_pdf}")
plt.close()
