"""
Quick analysis: which superclasses have at least one class with
|ΔAPmacro| >= 0.1 or >= 0.05?

Prints counts and the superclass names at each threshold.
"""

import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.utils.eval import get_ontology_dict


PREDS_STAGE2    = "results/20260819_fp_stage2_hmcnf_filtered_eval/preds.pkl"
PREDS_STAGE1    = "results/20260819_fp_stage1_hmcnf_filtered_eval/preds.pkl"
CLASSYFIRE_JSON = "data/classyfire/classyfire.json"
MSG_TSV         = "data/msgym/MassSpecGym.tsv"
OBO_PATH        = "ChemOnt_2_1.obo"

# ---------------------------------------------------------------------------
print("Loading data ...")
with open(CLASSYFIRE_JSON) as f:
    classyfire_data = json.load(f)

gym_df  = pd.read_csv(MSG_TSV, sep="\t")
test_df = gym_df[gym_df["fold"] == "test"].copy()
spec_to_smiles_test = test_df.set_index("identifier")["smiles"].to_dict()

with open(PREDS_STAGE2, "rb") as f:
    pred_df_s2 = pickle.load(f)
with open(PREDS_STAGE1, "rb") as f:
    pred_df_s1 = pickle.load(f)

# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
print("Building ground-truth labels ...")
spec_ids_test = pred_df_s2["spec_id"].tolist()

class_to_gt = {}
for cls in eval_classes:
    gt = np.zeros(len(spec_ids_test), dtype=np.float32)
    for i, sid in enumerate(spec_ids_test):
        sm = spec_to_smiles_test.get(sid)
        if sm and sm in classyfire_data:
            if cls in classyfire_data[sm].get("Ancestors", []):
                gt[i] = 1.0
    class_to_gt[cls] = gt

# ---------------------------------------------------------------------------
print("Computing per-class AP ...")
ap_s2, ap_s1 = {}, {}
for cls in eval_classes:
    gt = class_to_gt[cls]
    if gt.sum() == 0:
        continue
    ap_s2[cls] = average_precision_score(gt, pred_df_s2[cls].to_numpy())
    ap_s1[cls] = average_precision_score(gt, pred_df_s1[cls].to_numpy())

shared_classes = [c for c in ap_s2 if c in ap_s1]

# ---------------------------------------------------------------------------
print("Assigning superclasses ...")
class_superclass = {}
for cls in shared_classes:
    sc = get_superclass(cls)
    if sc is not None:
        class_superclass[cls] = sc

delta = {cls: ap_s2[cls] - ap_s1[cls] for cls in class_superclass}

# ---------------------------------------------------------------------------
print("\n" + "="*60)
for threshold in [0.1, 0.05]:
    # Which classes exceed threshold
    flagged_classes = {cls for cls, d in delta.items() if abs(d) >= threshold}
    # Which superclasses contain at least one such class
    flagged_sc = {}
    for cls in flagged_classes:
        sc = class_superclass[cls]
        flagged_sc.setdefault(sc, []).append(cls)

    print(f"\n|ΔAPmacro| >= {threshold}:")
    print(f"  Classes:      {len(flagged_classes)} / {len(delta)}")
    print(f"  Superclasses: {len(flagged_sc)} / {len(set(class_superclass.values()))}")
    print(f"  Superclass list:")
    for sc, classes in sorted(flagged_sc.items(), key=lambda x: -len(x[1])):
        max_delta = max(abs(delta[c]) for c in classes)
        print(f"    {sc:45s}  n_classes={len(classes):3d}  max|Δ|={max_delta:.3f}")

print("\n" + "="*60)
