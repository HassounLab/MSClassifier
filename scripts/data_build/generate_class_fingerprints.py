"""
generate_class_fingerprints.py

Builds average Morgan fingerprint per ClassyFire class (tiers 2, 3, 4)
using only molecules from the training split of MassSpecGym.

Usage:
    python generate_class_fingerprints.py \
        --dataset_pth data/msgym/MassSpecGym.tsv \
        --classyfire_pth data/classyfire/classyfire.json \
        --chem_ont_pth ChemOnt_2_1.obo \
        --output_pth data/classyfire/class_rep_dict.pkl \
        --split_pth null  # uses fold column in TSV if null
 """

import argparse
import json
import pickle
import numpy as np
import pandas as pd
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
import tqdm

from src.utils.eval import get_ontology_dict

RDLogger.DisableLog('rdApp.*')


def get_morgan_fp(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(fp, dtype=np.float32)


def main(args):
    # Load metadata and filter to training split
    print("Loading dataset...")
    metadata = pd.read_csv(args.dataset_pth, sep='\t')
    print(f"Total spectra: {len(metadata)}")

    if args.split_pth and args.split_pth != 'null':
        split_df = pd.read_csv(args.split_pth, sep='\t')
        split_df = split_df.set_index('identifier')['fold']
        metadata['fold'] = metadata['identifier'].map(split_df)
    
    train_metadata = metadata[metadata['fold'] == 'train'].copy()
    print(f"Training spectra: {len(train_metadata)}")

    # Deduplicate by SMILES — one fingerprint per unique molecule
    train_smiles = train_metadata['smiles'].unique().tolist()
    print(f"Unique training molecules: {len(train_smiles)}")

    # Load ClassyFire annotations
    print("Loading ClassyFire annotations...")
    with open(args.classyfire_pth, 'r') as f:
        classyfire_data = json.load(f)

    # Load ontology to get valid tier 2/3/4 class names
    print("Loading ontology...")
    ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict(args.chem_ont_pth)

    valid_classes = set()
    for tier in [2, 3, 4]:
        if tier in tier_to_id:
            for ont_id in tier_to_id[tier]:
                valid_classes.add(ontology_dict_by_id[ont_id]['name'])
    print(f"Valid ClassyFire nodes (tiers 2-4): {len(valid_classes)}")

    # Compute fingerprints for all training molecules
    print("Computing Morgan fingerprints...")
    smiles_to_fp = {}
    failed = 0
    for smi in tqdm.tqdm(train_smiles):
        fp = get_morgan_fp(smi, radius=args.fp_radius, n_bits=args.fp_bits)
        if fp is not None:
            smiles_to_fp[smi] = fp
        else:
            failed += 1
    print(f"Fingerprints computed: {len(smiles_to_fp)}, failed: {failed}")

    # Map molecules to their ClassyFire ancestor classes
    print("Mapping molecules to ClassyFire classes...")
    class_to_fps = defaultdict(list)
    unmatched = 0

    for smi in tqdm.tqdm(train_smiles):
        if smi not in smiles_to_fp:
            continue
        if smi not in classyfire_data:
            unmatched += 1
            continue

        ancestors = classyfire_data[smi].get('Ancestors', [])
        fp = smiles_to_fp[smi]

        for ancestor in ancestors:
            if ancestor in valid_classes:
                class_to_fps[ancestor].append(fp)

    print(f"Molecules without ClassyFire annotation: {unmatched}")
    print(f"Classes with at least one molecule: {len(class_to_fps)}")

    # Average fingerprints per class
    print("Averaging fingerprints per class...")
    class_rep_dict = {}
    empty_classes = []

    for class_name in valid_classes:
        if class_name in class_to_fps and len(class_to_fps[class_name]) > 0:
            fps = np.stack(class_to_fps[class_name])  # [n_mols, n_bits]
            class_rep_dict[class_name] = fps.mean(axis=0)  # [n_bits]
        else:
            empty_classes.append(class_name)

    print(f"Classes with fingerprint representation: {len(class_rep_dict)}")
    print(f"Classes with no training molecules: {len(empty_classes)}")
    if empty_classes:
        print("  These will fall back to random initialization:")
        for c in empty_classes[:10]:
            print(f"    {c}")
        if len(empty_classes) > 10:
            print(f"    ... and {len(empty_classes) - 10} more")

    # Save
    print(f"Saving to {args.output_pth}...")
    with open(args.output_pth, 'wb') as f:
        pickle.dump(class_rep_dict, f)
    print("Done.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_pth',    type=str, default='data/msgym/MassSpecGym.tsv')
    parser.add_argument('--classyfire_pth', type=str, default='data/classyfire/classyfire.json')
    parser.add_argument('--chem_ont_pth',   type=str, default='ChemOnt_2_1.obo')
    parser.add_argument('--output_pth',     type=str, default='data/classyfire/class_rep_dict.pkl')
    parser.add_argument('--split_pth',      type=str, default='null')
    parser.add_argument('--fp_radius',      type=int, default=2)
    parser.add_argument('--fp_bits',        type=int, default=2048)
    args = parser.parse_args()
    main(args)
