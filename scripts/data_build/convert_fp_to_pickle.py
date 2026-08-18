"""
Convert fingerprints.h5 (packed-bit) + inchikeys.txt (row alignment) into
a single pickle dict {inchikey: np.uint8 array of shape (n_bits,)} for
FP_Saved / SavedSpecEnc consumption.

Usage:
  python convert_fp_to_pickle.py \
      --fingerprints_h5 data/canopus_full/fingerprints.h5 \
      --inchikeys_txt data/canopus_full/inchikeys.txt \
      --out_pkl data/canopus_full/fp_emb.pkl
"""
import argparse
import pickle

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fingerprints_h5', required=True)
    ap.add_argument('--inchikeys_txt', required=True)
    ap.add_argument('--out_pkl', required=True)
    args = ap.parse_args()

    with open(args.inchikeys_txt, 'r') as f:
        inchikeys = [line.strip() for line in f if line.strip()]

    with h5py.File(args.fingerprints_h5, 'r') as hf:
        packed = hf['fingerprints_packed'][:]  # (n_molecules, n_bytes), uint8
        n_bits = hf.attrs['n_bits']

    assert len(inchikeys) == packed.shape[0], (
        f"row count mismatch: {len(inchikeys)} inchikeys vs {packed.shape[0]} fp rows"
    )

    print(f"Unpacking {packed.shape[0]:,} fingerprints ({n_bits} bits each) ...")
    unpacked = np.unpackbits(packed, axis=1)  # (n_molecules, n_bits), uint8 0/1

    print("Building dict ...")
    spec_id_to_rep = {
        inchikeys[i]: unpacked[i] for i in range(len(inchikeys))
    }

    print(f"Writing {args.out_pkl} ...")
    with open(args.out_pkl, 'wb') as f:
        pickle.dump(spec_id_to_rep, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Done. {len(spec_id_to_rep):,} entries written.")


if __name__ == '__main__':
    main()
