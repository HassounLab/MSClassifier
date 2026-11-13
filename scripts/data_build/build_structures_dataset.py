'''
Resolve InChIKey -> SMILES via PubChem bulk mapping files (CID-InChI-Key.gz,
CID-SMILES.gz), compute 4096-bit Morgan fingerprints, and write:
  - fingerprints.h5   (packed-bit dataset, keyed by row index)
  - inchikeys.txt     (row index -> InChIKey, alignment file for fingerprints.h5)
  - labels.pkl        ({inchikey: [ancestor_name, ...]}, ClassyFire flat ancestor lists)
  - failed_keys.log    (InChIKeys that failed CID lookup, SMILES lookup, or RDKit sanitization)

Usage:
  python scripts/data_build/build_structures_dataset.py \
      --structures_tsv data/canopus_spec/structures.tsv \
      --cid_inchikey_gz data/canopus_spec/CID-InChI-Key.gz \
      --cid_smiles_gz data/canopus_spec/CID-SMILES.gz \
      --out_dir data/canopus_full
'''
import argparse
import gzip
import pickle
import sys
import time

import h5py
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

N_BITS = 4096
RADIUS = 2


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_target_inchikeys(structures_tsv):
    """Load InChIKey -> ancestor-name list from structures.tsv (no header)."""
    log(f"Loading target InChIKeys + labels from {structures_tsv} ...")
    labels = {}
    with open(structures_tsv, 'r') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if not parts or not parts[0]:
                continue
            inchikey = parts[0].strip()
            ancestors = [p.strip() for p in parts[1:] if p.strip()]
            labels[inchikey] = ancestors
    log(f"  {len(labels):,} target InChIKeys loaded")
    return labels


def stream_inchikey_to_cid(cid_inchikey_gz, target_keys):
    """
    Stream CID-InChI-Key.gz, keep only rows whose InChIKey is in target_keys.
    File format (TSV, no header): CID <tab> InChI <tab> InChIKey
    (confirmed via zcat | head: 3 columns, InChIKey is the 3rd column)
    Returns: {inchikey: cid (str)}
    """
    log(f"Streaming {cid_inchikey_gz} for {len(target_keys):,} target InChIKeys ...")
    inchikey_to_cid = {}
    remaining = set(target_keys)
    n_lines = 0
    with gzip.open(cid_inchikey_gz, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            n_lines += 1
            if n_lines % 20_000_000 == 0:
                log(f"  ...{n_lines:,} lines scanned, {len(inchikey_to_cid):,} matched, "
                    f"{len(remaining):,} remaining")
            if not remaining:
                break
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            cid, inchikey = parts[0], parts[2]
            if inchikey in remaining:
                inchikey_to_cid[inchikey] = cid
                remaining.discard(inchikey)
    log(f"  Done. {n_lines:,} lines scanned. "
        f"{len(inchikey_to_cid):,}/{len(target_keys):,} InChIKeys resolved to CID. "
        f"{len(remaining):,} unresolved.")
    return inchikey_to_cid, remaining


def stream_cid_to_smiles(cid_smiles_gz, target_cids):
    """
    Stream CID-SMILES.gz, keep only rows whose CID is in target_cids.
    File format (TSV, no header): CID <tab> SMILES
    Returns: {cid: smiles}
    """
    log(f"Streaming {cid_smiles_gz} for {len(target_cids):,} target CIDs ...")
    cid_to_smiles = {}
    remaining = set(target_cids)
    n_lines = 0
    with gzip.open(cid_smiles_gz, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            n_lines += 1
            if n_lines % 20_000_000 == 0:
                log(f"  ...{n_lines:,} lines scanned, {len(cid_to_smiles):,} matched, "
                    f"{len(remaining):,} remaining")
            if not remaining:
                break
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 2:
                continue
            cid, smiles = parts[0], parts[1]
            if cid in remaining:
                cid_to_smiles[cid] = smiles
                remaining.discard(cid)
    log(f"  Done. {n_lines:,} lines scanned. "
        f"{len(cid_to_smiles):,}/{len(target_cids):,} CIDs resolved to SMILES. "
        f"{len(remaining):,} unresolved.")
    return cid_to_smiles, remaining


def smiles_to_morgan_bits(smiles, radius=RADIUS, n_bits=N_BITS):
    """Returns a packed-bit np.uint8 array of length n_bits/8, or None on failure."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    except Exception:
        return None
    arr = np.zeros((n_bits,), dtype=np.uint8)
    on_bits = list(fp.GetOnBits())
    if on_bits:
        arr[on_bits] = 1
    return np.packbits(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--structures_tsv', required=True)
    ap.add_argument('--cid_inchikey_gz', required=True)
    ap.add_argument('--cid_smiles_gz', required=True)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()

    import os
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()

    labels = load_target_inchikeys(args.structures_tsv)
    target_keys = set(labels.keys())

    inchikey_to_cid, unresolved_to_cid = stream_inchikey_to_cid(
        args.cid_inchikey_gz, target_keys
    )

    target_cids = set(inchikey_to_cid.values())
    cid_to_smiles, unresolved_cids = stream_cid_to_smiles(
        args.cid_smiles_gz, target_cids
    )

    log("Computing Morgan fingerprints ...")
    fingerprints = []  # list of packed-bit arrays, in fixed row order
    row_inchikeys = []  # parallel list of InChIKey per row
    failed = []  # (inchikey, reason)

    n_bytes = N_BITS // 8
    n_processed = 0
    for inchikey in target_keys:
        n_processed += 1
        if n_processed % 100_000 == 0:
            log(f"  ...{n_processed:,}/{len(target_keys):,} processed, "
                f"{len(fingerprints):,} fingerprints written, {len(failed):,} failed")

        cid = inchikey_to_cid.get(inchikey)
        if cid is None:
            failed.append((inchikey, 'no_cid'))
            continue
        smiles = cid_to_smiles.get(cid)
        if smiles is None:
            failed.append((inchikey, 'no_smiles'))
            continue
        packed = smiles_to_morgan_bits(smiles)
        if packed is None:
            failed.append((inchikey, 'rdkit_sanitize_failed'))
            continue
        fingerprints.append(packed)
        row_inchikeys.append(inchikey)

    log(f"Fingerprinting complete: {len(fingerprints):,} succeeded, {len(failed):,} failed "
        f"out of {len(target_keys):,} total")

    # Write fingerprints.h5
    fp_path = os.path.join(args.out_dir, 'fingerprints.h5')
    log(f"Writing {fp_path} ...")
    fp_matrix = np.stack(fingerprints, axis=0)  # shape: (n_molecules, n_bytes), uint8 packed
    with h5py.File(fp_path, 'w') as hf:
        hf.create_dataset(
            'fingerprints_packed', data=fp_matrix, dtype=np.uint8,
            chunks=(min(10_000, fp_matrix.shape[0]), n_bytes), compression='gzip'
        )
        hf.attrs['n_bits'] = N_BITS
        hf.attrs['radius'] = RADIUS
        hf.attrs['fp_type'] = 'morgan'
        hf.attrs['packed'] = True

    # Write inchikeys.txt (row alignment) 
    keys_path = os.path.join(args.out_dir, 'inchikeys.txt')
    with open(keys_path, 'w') as f:
        f.write('\n'.join(row_inchikeys) + '\n')

    # Write labels.pkl (only for resolved molecules)
    labels_path = os.path.join(args.out_dir, 'labels.pkl')
    resolved_labels = {k: labels[k] for k in row_inchikeys}
    with open(labels_path, 'wb') as f:
        pickle.dump(resolved_labels, f)

    # Write failed_keys.log
    failed_path = os.path.join(args.out_dir, 'failed_keys.log')
    with open(failed_path, 'w') as f:
        for inchikey, reason in failed:
            f.write(f"{inchikey}\t{reason}\n")

    elapsed = time.time() - t0
    log(f"Done in {elapsed/60:.1f} min. "
        f"Wrote {fp_path}, {keys_path}, {labels_path}, {failed_path}")
    log(f"Final counts: {len(row_inchikeys):,} resolved / {len(target_keys):,} total "
        f"({len(failed):,} failed)")


if __name__ == '__main__':
    main()
