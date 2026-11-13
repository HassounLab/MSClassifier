"""
generate_class_rep_dict_canopus.py

Builds average Morgan fingerprint per ClassyFire class (tiers 2, 3, 4)
using only the CANOPUS training split (95% by seeded random split).

Computes Morgan fingerprints at the target embedding dimension directly
(nBits=512, radius=2) to avoid lossy PCA compression at model load time.

The 95/5 train/val split mirrors FPLabelDataset exactly:
    rng = np.random.RandomState(seed=0)
    shuffled = rng.permutation(len(all_identifiers))
    train_indices = shuffled[:int(0.95 * len(all_identifiers))]

MSG test InChIKeys are already excluded from data/canopus_filtered/,
so no further test-set filtering is needed here.

Outputs data/classyfire/class_rep_dict_canopus.pkl:
    dict mapping class_name (str) -> mean FP (np.ndarray, float32, shape [n_bits])
    Only classes with >=1 training molecule are included; remaining nodes
    fall back to random init in build_node_features().
"""

import argparse
import pickle
import numpy as np
from collections import defaultdict

import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem

from src.utils.eval import get_ontology_dict


def smiles_to_fp(smi, n_bits=512, radius=2):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    return np.array(fp, dtype=np.float32)


def main(args):
    print("Loading SMILES...")
    with open(args.smiles_pth, 'rb') as f:
        smiles = pickle.load(f)
    print(f"SMILES loaded: {len(smiles)}")

    print("Loading labels...")
    with open(args.labels_pth, 'rb') as f:
        labels = pickle.load(f)
    print(f"Labels loaded: {len(labels)}")

    # Replicate the FPLabelDataset 95/5 split exactly
    all_identifiers = sorted(labels.keys())
    rng = np.random.RandomState(seed=args.seed)
    shuffled = rng.permutation(len(all_identifiers))
    split_idx = int(args.train_frac * len(all_identifiers))
    train_inchikeys = set(all_identifiers[i] for i in shuffled[:split_idx])
    print(f"CANOPUS train split: {len(train_inchikeys)} / {len(all_identifiers)} "
          f"({100*len(train_inchikeys)/len(all_identifiers):.1f}%)")

    print("Loading ontology...")
    ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict(args.chem_ont_pth)
    valid_classes = set()
    for tier in [2, 3, 4]:
        if tier in tier_to_id:
            for ont_id in tier_to_id[tier]:
                valid_classes.add(ontology_dict_by_id[ont_id]['name'])
    print(f"Valid ClassyFire nodes (tiers 2-4): {len(valid_classes)}")

    print(f"Computing online average {args.n_bits}-bit Morgan FPs (train split only)...")
    class_sum   = {}
    class_count = defaultdict(int)
    skipped_val         = 0
    skipped_no_smiles   = 0
    skipped_bad_mol     = 0

    for inchikey, class_list in tqdm.tqdm(labels.items()):
        if inchikey not in train_inchikeys:
            skipped_val += 1
            continue
        if inchikey not in smiles:
            skipped_no_smiles += 1
            continue
        fp = smiles_to_fp(smiles[inchikey], n_bits=args.n_bits, radius=args.radius)
        if fp is None:
            skipped_bad_mol += 1
            continue
        for class_name in class_list:
            if class_name in valid_classes:
                if class_name not in class_sum:
                    class_sum[class_name] = fp.copy()
                else:
                    class_sum[class_name] += fp
                class_count[class_name] += 1

    print(f"Skipped (val split):   {skipped_val}")
    print(f"Skipped (no SMILES):   {skipped_no_smiles}")
    print(f"Skipped (bad mol):     {skipped_bad_mol}")
    print(f"Classes with >=1 mol:  {len(class_sum)}")
    print(f"Classes -> random init:{len(valid_classes) - len(class_sum)}")

    class_rep_dict = {
        name: class_sum[name] / class_count[name]
        for name in class_sum
    }

    print(f"Saving to {args.output_pth} ...")
    with open(args.output_pth, 'wb') as f:
        pickle.dump(class_rep_dict, f)
    print("Done.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smiles_pth',   type=str,  default='data/canopus_filtered/smiles.pkl')
    parser.add_argument('--labels_pth',   type=str,  default='data/canopus_filtered/labels.pkl')
    parser.add_argument('--chem_ont_pth', type=str,  default='ChemOnt_2_1.obo')
    parser.add_argument('--output_pth',   type=str,  default='data/classyfire/class_rep_dict_canopus.pkl')
    parser.add_argument('--n_bits',       type=int,  default=512)
    parser.add_argument('--radius',       type=int,  default=2)
    parser.add_argument('--train_frac',   type=float,default=0.95)
    parser.add_argument('--seed',         type=int,  default=0)
    args = parser.parse_args()
    main(args)
