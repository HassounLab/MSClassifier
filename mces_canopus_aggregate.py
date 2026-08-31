"""
Aggregate batch results from mces_canopus_worker.py and compute
distribution statistics over per-test-compound minimum MCES distances.

Also loads mces_split_spec.pkl to compute the same statistics for
MSG train -> MSG test (which is guaranteed >= 10 by construction,
but we report for completeness).

Run after all job array tasks complete.
"""
import os
import pickle
import glob
import numpy as np
import pandas as pd

OUT_DIR = 'results/mces_canopus'
MCES_SPLIT_SPEC = 'data/msgym/mces_split_spec.pkl'
MSGYM_TSV = 'data/msgym/MassSpecGym.tsv'


def report_stats(label, values):
    values = np.array([v for v in values if v is not None], dtype=float)
    print(f"\n{label} (n={len(values)})")
    print(f"  min:    {np.min(values):.2f}")
    print(f"  Q25:    {np.percentile(values, 25):.2f}")
    print(f"  median: {np.median(values):.2f}")
    print(f"  Q75:    {np.percentile(values, 75):.2f}")
    print(f"  % at cap (==20): {100 * (values >= 20).mean():.1f}%")
    print(f"  % below 10:      {100 * (values < 10).mean():.1f}%")


def main():
    # --- Load all batch results ---
    batch_files = sorted(glob.glob(os.path.join(OUT_DIR, 'batch_*.pkl')))
    print(f"Found {len(batch_files)} batch files")

    all_results = {}
    for bf in batch_files:
        with open(bf, 'rb') as f:
            batch = pickle.load(f)
        all_results.update(batch)

    print(f"Total test compounds: {len(all_results)}")
    n_none = sum(1 for v in all_results.values() if v is None)
    print(f"  Skipped (no classyfire/class match): {n_none}")

    canopus_dists = [v for v in all_results.values() if v is not None]
    report_stats("MSG test -> CANOPUS train (min MCES, threshold=20)", canopus_dists)

    # --- Report how many test compounds have a CANOPUS neighbor < 10 ---
    violations = sum(1 for v in canopus_dists if v < 10)
    print(f"\n  Potential leakage (min MCES < 10): {violations}/{len(canopus_dists)} "
          f"({100*violations/len(canopus_dists):.1f}%)")

    # --- Save full results ---
    out_pkl = os.path.join(OUT_DIR, 'min_mces_results.pkl')
    with open(out_pkl, 'wb') as f:
        pickle.dump(all_results, f)
    print(f"\nFull results saved to {out_pkl}")


if __name__ == '__main__':
    main()
