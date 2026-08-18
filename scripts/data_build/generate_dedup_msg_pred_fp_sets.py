import pickle
import numpy as np
from collections import defaultdict

MAX_PER_MOLECULE = [384]

# Load full MIST predictions
with open('/cluster/tufts/hassounlab/acolli12/FRIGID/data/msg/mist_msg_fp_preds_all.pkl', 'rb') as f:
    mist_preds = pickle.load(f)

# Build identifier -> inchikey and fold from TSV
identifier_to_inchikey = {}
identifier_to_fold = {}
identifier_order = []  # preserve TSV row order before shuffle

with open('data/msgym/MassSpecGym.tsv', 'r') as f:
    header = f.readline().strip().split('\t')
    id_idx = header.index('identifier')
    ik_idx = header.index('inchikey')
    fold_idx = header.index('fold')

    for line in f:
        cols = line.strip().split('\t')
        fold = cols[fold_idx]
        if fold in ('train', 'val'):
            identifier = cols[id_idx]
            identifier_to_inchikey[identifier] = cols[ik_idx]
            identifier_to_fold[identifier] = fold
            identifier_order.append(identifier)

# Shuffle identifiers with fixed seed for reproducibility
rng = np.random.RandomState(0)
identifier_order = list(rng.permutation(identifier_order))

print(f'Total train+val identifiers: {len(identifier_order)}')

# Generate one pkl per max_per_molecule value
for max_n in MAX_PER_MOLECULE:
    seen_train = defaultdict(int)
    seen_val = defaultdict(int)
    dedup_preds = {}

    for identifier in identifier_order:
        if identifier not in mist_preds:
            continue
        inchikey = identifier_to_inchikey[identifier]
        fold = identifier_to_fold[identifier]

        if fold == 'train' and seen_train[inchikey] < max_n:
            seen_train[inchikey] += 1
            dedup_preds[identifier] = mist_preds[identifier]
        elif fold == 'val' and seen_val[inchikey] < max_n:
            seen_val[inchikey] += 1
            dedup_preds[identifier] = mist_preds[identifier]

    train_total = sum(seen_train.values())
    val_total = sum(seen_val.values())
    print(f'max_per_molecule={max_n}: train={train_total}, val={val_total}, total={len(dedup_preds)}')

    out_path = f'data/msgym/mist_msg_fp_preds_dedup_max{max_n}.pkl'
    with open(out_path, 'wb') as f:
        pickle.dump(dedup_preds, f)
    print(f'  Saved to {out_path}')
