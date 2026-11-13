"""
Build the descendant mask required by CHMCNNHead.

M[i, j] = 1 if node j is a descendant of node i (including i itself).
Shape: (n_total, n_total) where n_total = n_superclass + n_class + n_subclass.
Node ordering matches ClassyFireTransform: superclass names, then class names, then subclass names.

Usage (from SpectraClassifiers root, ms2class_env):
    python scripts/build_descendant_mask.py \
        --obo ChemOnt_2_1.obo \
        --out data/classyfire/descendant_mask.pkl
"""

import pickle
import argparse
from collections import defaultdict
import torch
import sys
import os

sys.path.insert(0, os.getcwd())
from src.utils.eval import get_ontology_dict


def build_mask(obo_path, out_path):
    ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict(obo_path)

    TIER_INT_TO_NAME = {2: 'superclass', 3: 'class', 4: 'subclass'}
    class_tier = [2, 3, 4]

    sc_names, cl_names, sub_names = [], [], []

    for curr_tier in class_tier:
        tier_name = TIER_INT_TO_NAME[curr_tier]
        for ont_id in tier_to_id[curr_tier]:
            name = ontology_dict_by_id[ont_id]['name']
            if tier_name == 'superclass':   sc_names.append(name)
            elif tier_name == 'class':      cl_names.append(name)
            else:                           sub_names.append(name)

    all_names = sc_names + cl_names + sub_names
    name2idx  = {n: i for i, n in enumerate(all_names)}
    n_total   = len(all_names)

    print(f"Nodes: {len(sc_names)} superclass + {len(cl_names)} class + "
          f"{len(sub_names)} subclass = {n_total} total")

    # Build parent -> children map
    children = defaultdict(list)
    for ont_id, data in ontology_dict_by_id.items():
        name = data.get('name')
        if name not in name2idx:
            continue
        parent_id = data.get('is_a')
        if parent_id is None:
            continue
        parent_data = ontology_dict_by_id.get(parent_id)
        if parent_data is None:
            continue
        parent_name = parent_data.get('name')
        if parent_name in name2idx:
            children[parent_name].append(name)

    # BFS from each node to collect all descendants
    mask = torch.zeros(n_total, n_total, dtype=torch.bool)
    for i, name in enumerate(all_names):
        mask[i, i] = True
        queue = list(children[name])
        while queue:
            child = queue.pop()
            if child in name2idx:
                mask[i, name2idx[child]] = True
                queue.extend(children[child])

    n_edges = mask.sum().item() - n_total
    print(f"Descendant relationships (excluding self): {n_edges}")
    print(f"Mask density: {mask.float().mean().item():.4f}")

    out = {
        'mask':      mask,
        'all_names': all_names,
        'sc_names':  sc_names,
        'cl_names':  cl_names,
        'sub_names': sub_names,
    }
    with open(out_path, 'wb') as f:
        pickle.dump(out, f)
    print(f"Saved to {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--obo', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    build_mask(args.obo, args.out)
