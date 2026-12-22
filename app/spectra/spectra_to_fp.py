#!/usr/bin/env python
"""MS/MS spectra -> MIST 4096-bit fingerprints (optionally -> MSClassifier predictions).

Runs in the FRIGID environment (it imports FRIGID's `mist` package). No SMILES, labels.tsv
or split.tsv are needed: only the spectrum side of MIST is used.

Every spectrum needs an id, the NEUTRAL molecular formula of the precursor (e.g. C16H17NO4,
not the ion formula) and the adduct (e.g. [M+H]+). Then one of:

  --peaks FILE         m/z-intensity pairs, prepared and annotated here exactly as MIST's training data
                       (src/utils/mist_subformulae.py: peaks above the precursor m/z + 1 dropped, scaled to
                       the base peak, square root, 60 most intense kept, subformulae within 20 ppm). FILE is
                         .mgf  with FORMULA= and ADDUCT= (or ION=) per spectrum, or
                         .tsv/.csv in MassSpecGym style: identifier, mzs, intensities
                               (comma-separated), formula, adduct
                       The precursor m/z is read from PEPMASS (.mgf) or a precursor_mz column (.tsv/.csv);
                       if absent it is computed from the formula and adduct.
  --subformula_table FILE
                       subformula-intensity pairs you assigned yourself:
                         .tsv/.csv  columns identifier, formula, adduct, subformulas, intensities
                                    (subformulas / intensities comma-separated, same order), or
                         .jsonl     {"identifier", "formula", "adduct",
                                     "fragments": [{"formula": "C7H7", "intensity": 0.42}, ...]}
  --subformula_dir DIR MIST subformula JSONs (<id>.json with cand_form, cand_ion, output_tbl),
                       e.g. from MIST / SIRIUS-style annotation

Intensities: with --peaks any scale works (raw counts or relative), because each spectrum is scaled to its
base peak before the square root. With --subformula_table the intensities should be relative to the base peak
of the full spectrum; they are square-rooted, as MIST's training data was. --subformula_dir JSONs are used as
given (MIST's own files are already square-rooted). In both, a spectrum with an intensity > 1 is treated as raw
counts, reported, and rescaled by its largest annotated peak (the full spectrum's base peak is not known).

  python app/spectra/spectra_to_fp.py --peaks my_spectra.mgf --out_pkl mist_fp.pkl \
      [--predict_out predictions.tsv] [--frigid_root third_party/frigid]
"""
import argparse
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))           # app/: inference.py, msclassifier.py
sys.path.insert(0, str(HERE.parent.parent))    # repository root: src/ (subformula assignment)

from src.utils.mist_subformulae import assign_subforms, ion_mz  # noqa: E402
from src.utils.frigid import use_mist  # noqa: E402

ID_COLS = ("identifier", "id", "spec_id", "name", "spec")
FORMULA_COLS = ("formula", "precursor_formula", "molecular_formula")
ADDUCT_COLS = ("adduct", "ionization", "ion", "precursor_type")
PRECURSOR_COLS = ("precursor_mz", "precursormz", "pepmass", "parentmass")


def _col(df, names, what, override=None):
    if override:
        return override
    for n in names:
        if n in df.columns:
            return n
    raise SystemExit(f"no {what} column (looked for {names}); columns are {list(df.columns)}")


def _read_table(path):
    return pd.read_csv(path, sep="," if str(path).lower().endswith(".csv") else "\t")


def _split(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return list(v)
    return [t for t in str(v).replace("[", " ").replace("]", " ").replace(",", " ").split() if t]


def _mz(v):
    """First number of a precursor field (an MGF PEPMASS can be "m/z intensity"), or None if empty."""
    try:
        x = float(str(v).split()[0])
    except (IndexError, ValueError):
        return None
    return x if np.isfinite(x) else None


def read_mgf(path, id_field=None, default_adduct=None):
    out, cur, peaks, n = [], {}, [], 0
    for line in open(path):
        line = line.strip()
        if line == "BEGIN IONS":
            cur, peaks = {}, []
        elif line == "END IONS":
            keys = [id_field] if id_field else ["SPECTRUM_ID", "FEATURE_ID", "SCANS", "TITLE", "NAME"]
            sid = next((cur[k] for k in keys if k in cur), str(n))
            adduct = cur.get("ADDUCT") or cur.get("ION") or cur.get("PRECURSORTYPE") or default_adduct
            out.append({"id": sid, "formula": cur.get("FORMULA"), "adduct": adduct,
                        "precursor_mz": _mz(next((cur[k.upper()] for k in PRECURSOR_COLS if k.upper() in cur), None)),
                        "peaks": np.array(peaks, dtype=float).reshape(-1, 2)})
            n += 1
        elif "=" in line and not line[0].isdigit():
            k, v = line.split("=", 1)
            cur[k.strip().upper()] = v.strip()
        elif line and (line[0].isdigit() or line[0] == "."):
            parts = line.replace("\t", " ").split()
            if len(parts) >= 2:
                peaks.append([float(parts[0]), float(parts[1])])
    return out


def read_peak_table(path, a):
    df = _read_table(path)
    ic, fc = _col(df, ID_COLS, "id", a.id_col), _col(df, FORMULA_COLS, "formula", a.formula_col)
    ac = None if a.adduct else _col(df, ADDUCT_COLS, "adduct", a.adduct_col)
    pc = next((c for c in df.columns if c.lower() in PRECURSOR_COLS), None)
    out = []
    for _, r in df.iterrows():
        mz, it = _split(r["mzs"]), _split(r["intensities"])
        out.append({"id": str(r[ic]), "formula": r[fc], "adduct": a.adduct or r[ac],
                    "precursor_mz": _mz(r[pc]) if pc else None,
                    "peaks": np.array([[float(m), float(i)] for m, i in zip(mz, it)]).reshape(-1, 2)})
    return out


def read_subformula_table(path, a):
    rows = []
    if str(path).lower().endswith((".jsonl", ".json")):
        for line in open(path):
            if line.strip():
                d = json.loads(line)
                fr = d.get("fragments", [])
                rows.append({"id": str(d.get("identifier", d.get("id"))), "formula": d["formula"],
                             "adduct": d.get("adduct", a.adduct),
                             "frags": [f["formula"] for f in fr],
                             "intens": [float(f["intensity"]) for f in fr],
                             "mzs": [f.get("mz") for f in fr]})
        return rows
    df = _read_table(path)
    ic, fc = _col(df, ID_COLS, "id", a.id_col), _col(df, FORMULA_COLS, "formula", a.formula_col)
    ac = None if a.adduct else _col(df, ADDUCT_COLS, "adduct", a.adduct_col)
    for _, r in df.iterrows():
        fr, it = _split(r["subformulas"]), [float(x) for x in _split(r["intensities"])]
        if len(fr) != len(it):
            raise SystemExit(f"{r[ic]}: {len(fr)} subformulas but {len(it)} intensities")
        rows.append({"id": str(r[ic]), "formula": r[fc], "adduct": a.adduct or r[ac],
                     "frags": fr, "intens": it, "mzs": [None] * len(fr)})
    return rows


def _norm(x):
    x = np.asarray(x, dtype=float)
    return x / x.max() if x.size and x.max() > 0 else x


def write_from_peaks(spectra, out_dir, thresh):
    ok, skipped = [], []
    for s in spectra:
        if not s["formula"] or not s["adduct"] or len(s["peaks"]) == 0:
            skipped.append((s["id"], "missing formula, adduct or peaks")); continue
        pk = s["peaks"].astype(float).copy()
        if pk[:, 1].max() > 1:                      # raw counts -> base peak of the full spectrum = 1
            pk[:, 1] = _norm(pk[:, 1]); RESCALED["peaks"].append(s["id"])
        form, adduct = str(s["formula"]).strip(), str(s["adduct"]).replace(" ", "")
        try:
            prec = s.get("precursor_mz") or ion_mz(form, adduct)
            res = assign_subforms(form, pk, adduct, precursor_mz=prec, mass_diff_thresh=thresh)
        except Exception as e:  # noqa: BLE001
            skipped.append((s["id"], f"assign_subforms failed: {e!r}")); continue
        if res["output_tbl"] is None:
            skipped.append((s["id"], f"no peak within {thresh} ppm of a subformula")); continue
        json.dump(res, open(os.path.join(out_dir, f"{s['id']}.json"), "w"))
        ok.append((s["id"], res["cand_form"]))
    return ok, skipped


def write_from_table(rows, out_dir):
    ok, skipped = [], []
    for r in rows:
        adduct = str(r["adduct"]).replace(" ", "")
        if not r["formula"] or not r["frags"]:
            skipped.append((r["id"], "missing formula or fragments")); continue
        mono = [ion_mz(f, adduct) for f in r["frags"]]
        mz = [m if m is not None else mo for m, mo in zip(r["mzs"], mono)]
        it = np.asarray(r["intens"], dtype=float)
        if it.size and it.max() > 1:                # raw counts -> largest annotated peak = 1
            it = it / it.max(); RESCALED["subformulae"].append(r["id"])
        tbl = {"mz": mz, "ms2_inten": np.sqrt(it).tolist(), "mono_mass": mono,   # square root, as MIST's training data
               "abs_mass_diff": [abs(a - b) for a, b in zip(mz, mono)], "mass_diff": [0.0] * len(mz),
               "formula": list(r["frags"]), "ions": [adduct] * len(mz)}
        json.dump({"cand_form": str(r["formula"]).strip(), "cand_ion": adduct, "output_tbl": tbl},
                  open(os.path.join(out_dir, f"{r['id']}.json"), "w"))
        ok.append((r["id"], str(r["formula"]).strip()))
    return ok, skipped


RESCALED = {"peaks": [], "subformulae": []}


def guard_subformulae(subform_dir, ids, writable):
    """Make every JSON MIST-ready: cand_form / cand_ion at the top level and intensities <= 1.

    Files with intensities > 1 are rescaled by their largest annotated peak. A read-only input folder
    (--subformula_dir) is never modified: fixed copies go to a temporary folder instead."""
    out_dir = subform_dir
    for i in ids:
        p = os.path.join(subform_dir, f"{i}.json")
        t = json.load(open(p))
        tbl = t.get("output_tbl") or {}
        fixed = False
        for k in ("cand_form", "cand_ion"):            # nested layout written by some older scripts
            if k not in t and k in tbl:
                t[k] = tbl.pop(k); fixed = True
        it = np.asarray(tbl.get("ms2_inten", []), dtype=float)
        if it.size and it.max() > 1:
            tbl["ms2_inten"] = (it / it.max()).tolist(); fixed = True
            RESCALED["subformulae"].append(i)
        if fixed:
            if not writable and out_dir == subform_dir:
                out_dir = tempfile.mkdtemp(prefix="subform_fixed_")
                for f in Path(subform_dir).glob("*.json"):
                    os.symlink(f.resolve(), os.path.join(out_dir, f.name))
            q = os.path.join(out_dir, f"{i}.json")
            if os.path.islink(q):
                os.remove(q)
            json.dump(t, open(q, "w"))
    return out_dir


def report_rescaled():
    for k, how in (("peaks", "the base peak of the full spectrum"),
                   ("subformulae", "the largest ANNOTATED peak (full-spectrum base peak unknown)")):
        ids = RESCALED[k]
        if ids:
            print(f"[intensity] {len(ids)} spectra had intensities > 1 (raw counts, not relative) and were "
                  f"rescaled by {how}: {ids[:5]}{' ...' if len(ids) > 5 else ''}", file=sys.stderr)


def check_adducts(subform_dir, ids):
    from mist.utils.chem_utils import ION_LST
    bad = {}
    for i in ids:
        ion = json.load(open(os.path.join(subform_dir, f"{i}.json")))["cand_ion"]
        if ion not in ION_LST:
            bad.setdefault(ion, []).append(i)
    if bad:
        raise SystemExit(f"adducts MIST does not support: { {k: len(v) for k, v in bad.items()} }; "
                         f"supported: {ION_LST}")


def run_mist(subform_dir, ids_forms, ckpt, device, instrument, batch_size, model=None, progress=True):
    """model: an already-loaded MIST encoder (load_mist_encoder) to reuse across calls."""
    import torch
    from tqdm import tqdm
    from mist.data.data import Spectra
    from src.utils.mist_encoder import get_featurizer, load_mist_encoder

    if model is None:
        model = load_mist_encoder(str(ckpt), torch.device(device))
    feat = get_featurizer(subform_dir).spec_featurizer
    preds = {}
    for k in tqdm(range(0, len(ids_forms), batch_size), desc="MIST", disable=not progress):
        chunk = ids_forms[k:k + batch_size]
        specs = [Spectra(spectra_name=i, spectra_formula=f, instrument=instrument) for i, f in chunk]
        batch = feat.collate_fn([feat.featurize(s, train_mode=False) for s in specs])
        batch = {kk: v.to(device) if isinstance(v, torch.Tensor) else v for kk, v in batch.items()}
        with torch.no_grad():
            fp, _ = model(batch)
        for (i, _), v in zip(chunk, fp.cpu().numpy().astype(np.float32)):
            preds[i] = v
    return preds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--peaks", help=".mgf or MassSpecGym-style .tsv/.csv with m/z-intensity pairs")
    src.add_argument("--subformula_table", help=".tsv/.csv/.jsonl of subformula-intensity pairs")
    src.add_argument("--subformula_dir", help="folder of MIST subformula JSONs")
    p.add_argument("--frigid_root", default=str(HERE.parent.parent / "third_party" / "frigid"),
                   help="folder with FRIGID's src/mist and checkpoints/ (default: third_party/frigid)")
    p.add_argument("--checkpoint", default=None, help="MIST weights (default <frigid_root>/checkpoints/mist_msg.pt)")
    p.add_argument("--out_pkl", required=True, help="{id: 4096-d fingerprint} pickle (input to inference.py --fp)")
    p.add_argument("--predict_out", default=None, help="also run MSClassifier and write predictions here")
    p.add_argument("--save_subformulae", default=None, help="keep the subformula JSONs in this folder")
    p.add_argument("--adduct", default=None, help="adduct for every spectrum, if the file has none")
    p.add_argument("--id_col"); p.add_argument("--formula_col"); p.add_argument("--adduct_col")
    p.add_argument("--id_field", help="MGF field holding the spectrum id")
    p.add_argument("--mass_diff_thresh", type=float, default=20,
                   help="ppm tolerance for subformula assignment (20, as for MIST's training data)")
    p.add_argument("--instrument", default="Unknown", help="not used by this MIST model (embed_instrument=False)")
    p.add_argument("--batch_size", type=int, default=1, help="1 reproduces the reported fingerprints exactly")
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)

    root = Path(a.frigid_root).resolve()
    use_mist(root)
    ckpt = Path(a.checkpoint) if a.checkpoint else root / "checkpoints" / "mist_msg.pt"
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    tmp = None
    if a.subformula_dir:
        sdir = a.subformula_dir
        files = sorted(Path(sdir).glob("*.json"))
        ok = []
        for f in files:
            t = json.load(open(f))
            ok.append((f.stem, t.get("cand_form") or (t.get("output_tbl") or {}).get("cand_form")))
        skipped = []
    else:
        sdir = a.save_subformulae or (tmp := tempfile.mkdtemp(prefix="subform_"))
        os.makedirs(sdir, exist_ok=True)
        if a.peaks:
            spectra = (read_mgf(a.peaks, a.id_field, a.adduct) if a.peaks.lower().endswith(".mgf")
                       else read_peak_table(a.peaks, a))
            ok, skipped = write_from_peaks(spectra, sdir, a.mass_diff_thresh)
        else:
            ok, skipped = write_from_table(read_subformula_table(a.subformula_table, a), sdir)
    for i, why in skipped[:20]:
        print(f"[skip] {i}: {why}", file=sys.stderr)
    print(f"{len(ok)} spectra to MIST, {len(skipped)} skipped", file=sys.stderr)
    if not ok:
        raise SystemExit("nothing to run")
    sdir = guard_subformulae(sdir, [i for i, _ in ok], writable=not a.subformula_dir)
    report_rescaled()
    check_adducts(sdir, [i for i, _ in ok])

    preds = run_mist(sdir, ok, ckpt, device, a.instrument, a.batch_size)
    pickle.dump(preds, open(a.out_pkl, "wb"))
    print(f"wrote {a.out_pkl} ({len(preds)} fingerprints)", file=sys.stderr)
    if a.predict_out:
        import inference
        inference.main(["--fp", a.out_pkl, "--model", str(HERE.parent), "--out", a.predict_out])
    if tmp:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
