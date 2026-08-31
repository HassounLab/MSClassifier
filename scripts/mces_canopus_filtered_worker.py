"""
SLURM job array worker: compute minimum MCES distance from each MSG test
compound to filtered CANOPUS training compounds (1,138 overlapping compounds removed).
"""
import argparse
import os
import pickle
import time

import h5py
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

from massspecgym.utils import MCES

MSGYM_TSV = 'data/msgym/MassSpecGym.tsv'
CANOPUS_SMILES_PKL = 'data/canopus_filtered/smiles.pkl'
CANOPUS_FP_H5 = 'data/canopus_filtered/fingerprints.h5'
CANOPUS_INCHIKEYS_TXT = 'data/canopus_filtered/inchikeys.txt'
OUT_DIR = 'results/mces_canopus_filtered'
MCES_THRESHOLD = 20
TANIMOTO_THRESHOLD = 0.3
SOLVER_OPTIONS = {'msg': 0}
N_BITS = 4096
RADIUS = 2


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def smiles_to_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    arr = np.zeros(N_BITS, dtype=np.float32)
    try:
        on_bits = list(AllChem.GetMorganFingerprintAsBitVect(mol, RADIUS, N_BITS).GetOnBits())
        arr[on_bits] = 1.0
    except Exception:
        return None
    return arr


def tanimoto(query_fp, db_fp):
    inter = db_fp @ query_fp
    union = db_fp.sum(axis=1) + query_fp.sum() - inter
    return inter / np.maximum(union, 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task_id', type=int, required=True)
    parser.add_argument('--n_tasks', type=int, required=True)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f'batch_{args.task_id}.pkl')
    if os.path.exists(out_path):
        log(f"Output already exists: {out_path}, skipping.")
        return

    log("Loading CANOPUS filtered fingerprints...")
    with h5py.File(CANOPUS_FP_H5, 'r') as f:
        fp_packed = f['fingerprints_packed'][:]
    canopus_fp = np.unpackbits(fp_packed, axis=1).astype(np.float32)
    log(f"  Loaded {canopus_fp.shape[0]:,} fingerprints")

    with open(CANOPUS_INCHIKEYS_TXT, 'r') as f:
        canopus_inchikeys = [line.strip() for line in f if line.strip()]
    assert len(canopus_inchikeys) == canopus_fp.shape[0], "Inchikey/FP count mismatch"

    log("Loading CANOPUS filtered SMILES...")
    with open(CANOPUS_SMILES_PKL, 'rb') as f:
        canopus_smiles = pickle.load(f)

    log("Loading MSG test compounds...")
    df = pd.read_csv(MSGYM_TSV, sep='\t')
    test_df = (df[df['fold'] == 'test']
               .drop_duplicates('inchikey')[['inchikey', 'smiles']]
               .reset_index(drop=True))
    log(f"  {len(test_df)} unique test compounds")

    indices = list(range(args.task_id, len(test_df), args.n_tasks))
    log(f"Task {args.task_id}/{args.n_tasks}: handling {len(indices)} test compounds")

    results = {}
    for pos, idx in enumerate(indices):
        row = test_df.iloc[idx]
        test_ik = row['inchikey']
        test_smi = row['smiles']

        test_fp = smiles_to_fp(test_smi)
        if test_fp is None:
            log(f"  [{pos+1}/{len(indices)}] {test_ik}: RDKit failed, skipping")
            results[test_ik] = None
            continue

        tan = tanimoto(test_fp, canopus_fp)
        candidate_mask = tan >= TANIMOTO_THRESHOLD
        n_candidates = int(candidate_mask.sum())

        if n_candidates == 0:
            log(f"  [{pos+1}/{len(indices)}] {test_ik}: no candidates, recording cap ({MCES_THRESHOLD})")
            results[test_ik] = float(MCES_THRESHOLD)
            continue

        candidate_iks = [canopus_inchikeys[i] for i in np.where(candidate_mask)[0]]
        log(f"  [{pos+1}/{len(indices)}] {test_ik}: {n_candidates} candidates")

        min_dist = float(MCES_THRESHOLD)
        t0 = time.time()
        for cand_ik in candidate_iks:
            cand_smi = canopus_smiles.get(cand_ik)
            if cand_smi is None:
                continue
            try:
                _, dist, _, _ = MCES(test_smi, cand_smi,
                                     threshold=MCES_THRESHOLD,
                                     solver_options=SOLVER_OPTIONS)
            except Exception as e:
                log(f"    MCES error ({test_ik} vs {cand_ik}): {e}")
                continue
            if dist < min_dist:
                min_dist = dist
            if min_dist == 0:
                break

        elapsed = time.time() - t0
        log(f"    min_dist={min_dist} in {elapsed:.1f}s")
        results[test_ik] = min_dist

    with open(out_path, 'wb') as f:
        pickle.dump(results, f)
    log(f"Written {len(results)} results to {out_path}")


if __name__ == '__main__':
    main()
