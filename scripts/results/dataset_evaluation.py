import numpy as np
import json
import pickle
import pandas as pd
from collections import defaultdict

# Load data
with open('data/classyfire/classyfire.json') as f:
    cf = json.load(f)

with open('data/canopus_full/labels.pkl', 'rb') as f:
    canopus_labels = pickle.load(f)

msg = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t', usecols=['identifier', 'inchikey', 'smiles', 'fold'])

# Load ontology and get tier 3 class names
from src.utils.eval import get_ontology_dict
ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict('ChemOnt_2_1.obo')
tier3_names = set(ontology_dict_by_id[oid]['name'] for oid in tier_to_id[3])

# Build per-split SMILES sets
train_smiles = set(msg[msg['fold'] == 'train']['smiles'])
val_smiles   = set(msg[msg['fold'] == 'val']['smiles'])
test_smiles  = set(msg[msg['fold'] == 'test']['smiles'])
all_smiles   = train_smiles | val_smiles | test_smiles

def get_classes(smiles_set):
    classes = set()
    for smi in smiles_set:
        if smi in cf:
            for ancestor in cf[smi].get('Ancestors', []):
                if ancestor in tier3_names:
                    classes.add(ancestor)
    return classes

msg_train_classes = get_classes(train_smiles)
msg_val_classes   = get_classes(val_smiles)
msg_test_classes  = get_classes(test_smiles)
msg_all_classes   = get_classes(all_smiles)

test_in_train = msg_test_classes & msg_train_classes
val_in_train  = msg_val_classes  & msg_train_classes

# CANOPUS tier 3 classes
canopus_all_classes = set()
for labels in canopus_labels.values():
    for label in labels:
        if label in tier3_names:
            canopus_all_classes.add(label)

canopus_in_msg_train = canopus_all_classes & msg_train_classes

import numpy as np

# Replicate the FPLabelDataset 95/5 split
all_identifiers = sorted(canopus_labels.keys())
rng = np.random.RandomState(seed=0)
shuffled = rng.permutation(len(all_identifiers))
split_idx = int(0.95 * len(all_identifiers))
train_indices = shuffled[:split_idx]
val_indices = shuffled[split_idx:]

canopus_train_ids = set(all_identifiers[i] for i in train_indices)
canopus_val_ids   = set(all_identifiers[i] for i in val_indices)

def get_canopus_classes(id_set):
    classes = set()
    for identifier in id_set:
        for label in canopus_labels[identifier]:
            if label in tier3_names:
                classes.add(label)
    return classes

canopus_train_classes = get_canopus_classes(canopus_train_ids)
canopus_val_classes   = get_canopus_classes(canopus_val_ids)


print(f"MSG total classes (tier 3):                  {len(msg_all_classes)}")
print(f"MSG train classes (tier 3):                  {len(msg_train_classes)}")
print(f"MSG test classes also in MSG train (tier 3): {len(test_in_train)}")
print(f"MSG val classes also in MSG train (tier 3):  {len(val_in_train)}")
print(f"CANOPUS total classes (tier 3):              {len(canopus_all_classes)}")
print(f"CANOPUS classes also in MSG train (tier 3):  {len(canopus_in_msg_train)}")
print(f"CANOPUS train classes (tier 3): {len(canopus_train_classes)}")
print(f"CANOPUS val classes (tier 3):   {len(canopus_val_classes)}")
print(f"CANOPUS train classes also in MSG train (tier 3): {len(canopus_train_classes & msg_train_classes)}")
print(f"CANOPUS val classes also in MSG train (tier 3):   {len(canopus_val_classes & msg_train_classes)}")
print(f"CANOPUS train size: {len(canopus_train_ids)}")
print(f"CANOPUS val size:   {len(canopus_val_ids)}")
