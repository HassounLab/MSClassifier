#!/usr/bin/env python
"""MSClassifier command-line inference. Give exactly one input option.

Fingerprints (the paper setting: MIST-predicted fingerprints from MS/MS spectra)
  python inference.py --fp mist_fp_preds.pkl          # dict {spectrum id: 4096-vector}, as written by MIST
  python inference.py --fp fps.npy --ids ids.txt      # (N, 4096) array
  python inference.py --fp fps.csv                    # id column + 4096 columns, or + one bit-string / on-bit column
  (.npz, .tsv and .parquet also work)

Spectra (.mgf, MassSpecGym-style .tsv): runs MIST first; see "Spectra" in the README.

Structures (RDKit Morgan, radius 2, 4096 bits: the training input)
  python inference.py --smiles "CC(=O)Oc1ccccc1C(=O)O" "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
  python inference.py --smiles molecules.csv          # column 'smiles' (or --struct_col); ids from 'id'/'identifier'/'name'
  python inference.py --inchi inchis.txt              # one per line, optionally "<id><TAB><inchi>"
  python inference.py --sdf molecules.sdf             # ids from the molecule title (or --id_col <property>)

Output (--out): .tsv / .csv (long: id, level, rank, class, probability; or --wide), .parquet,
or .npz (full probability matrices + class names).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msclassifier import ENABLED_LEVELS, MSClassifier, load_fingerprints, mols_to_fp  # noqa: E402


def read_structures(values, kind, struct_col=None, id_col=None):
    """values: literal strings, or a single path to .txt / .csv / .tsv / .smi. Returns (ids, strings)."""
    if len(values) == 1 and os.path.isfile(values[0]):
        path = values[0]
        ext = os.path.splitext(path)[1].lower()
        if ext in (".csv", ".tsv"):
            df = pd.read_csv(path, sep="," if ext == ".csv" else "\t")
            col = struct_col or next((c for c in df.columns if c.lower() == kind), None)
            if col is None:
                raise SystemExit(f"no '{kind}' column in {path}; pass --struct_col")
            idc = id_col or next((c for c in ("id", "identifier", "spec_id", "name") if c in df.columns), None)
            ids = df[idc].tolist() if idc else list(range(len(df)))
            return ids, df[col].tolist()
        ids, strs = [], []
        for i, line in enumerate(l.rstrip("\n") for l in open(path)):
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) >= 2 and kind == "smiles" and ext == ".smi":   # SMILES file: "<smiles> <name>"
                strs.append(parts[0]); ids.append(parts[1])
            elif len(parts) >= 2:                                         # "<id>\t<structure>"
                ids.append(parts[0]); strs.append(parts[1])
            else:
                ids.append(len(ids)); strs.append(parts[0])
        return ids, strs
    return list(values), list(values)


def featurize_structures(args):
    from rdkit import Chem
    if args.sdf:
        mols, ids = [], []
        for i, m in enumerate(Chem.SDMolSupplier(args.sdf)):
            mols.append(m)
            if m is not None and args.id_col and m.HasProp(args.id_col):
                ids.append(m.GetProp(args.id_col))
            elif m is not None and m.HasProp("_Name") and m.GetProp("_Name"):
                ids.append(m.GetProp("_Name"))
            else:
                ids.append(i)
    else:
        kind = "smiles" if args.smiles else "inchi"
        ids, strs = read_structures(args.smiles or args.inchi, kind, args.struct_col, args.id_col)
        parse = Chem.MolFromSmiles if kind == "smiles" else Chem.MolFromInchi
        mols = [parse(s) if isinstance(s, str) and s else None for s in strs]
    X, ok = mols_to_fp(mols)
    if not ok.all():
        bad = [ids[i] for i in np.nonzero(~ok)[0]]
        print(f"[warn] {len(bad)} structure(s) could not be parsed and were skipped: {bad[:10]}"
              f"{' ...' if len(bad) > 10 else ''}", file=sys.stderr)
    return [ids[i] for i in np.nonzero(ok)[0]], X[ok]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fp", help="fingerprint file (.pkl/.npy/.npz/.csv/.tsv/.parquet)")
    src.add_argument("--smiles", nargs="+", help="SMILES strings, or one file of them")
    src.add_argument("--inchi", nargs="+", help="InChI strings, or one file of them")
    src.add_argument("--sdf", help="SDF file")
    p.add_argument("--ids", help="for --fp .npy: text file with one id per row")
    p.add_argument("--id_col", help="id column (tables) or SDF property")
    p.add_argument("--fp_col", help="fingerprint column, if the table stores one fingerprint per cell")
    p.add_argument("--struct_col", help="SMILES / InChI column name in a .csv/.tsv")
    p.add_argument("--model", default=os.environ.get("MSCLASSIFIER_MODEL", os.path.dirname(os.path.abspath(__file__))),
                   help="local model folder or Hub repo id (default: this folder)")
    p.add_argument("--out", default="predictions.tsv")
    p.add_argument("--levels", nargs="+", default=list(ENABLED_LEVELS), choices=ENABLED_LEVELS)
    p.add_argument("--top_k", type=int, default=5, help="classes kept per input in the long output (0 = no cap; with no --threshold that keeps every class)")
    p.add_argument("--threshold", type=float, default=None, help="also keep classes with probability >= this")
    p.add_argument("--wide", action="store_true", help="one column per class instead of the long table")
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    model = MSClassifier.from_pretrained(args.model)
    if args.fp:
        ids, X = load_fingerprints(args.fp, model.config["fp_dim"], args.id_col, args.fp_col, args.ids)
    else:
        ids, X = featurize_structures(args)
    print(f"{len(ids)} inputs, fingerprint shape {X.shape}, value range [{X.min():.3g}, {X.max():.3g}]",
          file=sys.stderr)

    ext = os.path.splitext(args.out)[1].lower()
    if ext == ".npz":
        probs = model.predict(X, batch_size=args.batch_size, device=args.device)
        np.savez_compressed(args.out, ids=np.asarray(ids, dtype=object),
                            **{l: probs[l] for l in args.levels},
                            **{f"{l}_names": np.asarray(model.classes[l], dtype=object) for l in args.levels})
    else:
        df = model.predict_df(X, ids, levels=args.levels, top_k=args.top_k or None,
                              threshold=args.threshold, wide=args.wide,
                              batch_size=args.batch_size, device=args.device)
        if ext == ".parquet":
            df.to_parquet(args.out, index=False)
        else:
            df.to_csv(args.out, sep="," if ext == ".csv" else "\t", index=False)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
