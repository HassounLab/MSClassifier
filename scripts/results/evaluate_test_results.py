"""Point estimates and 95% bootstrap CIs for every classification row reported in the paper.

All rows share one evaluator, set up exactly as in the earlier per-row scripts: Evaluate on
MassSpecGym with ClassyFire tier 3, the MCES split, the CANOPUS predictions, and the
valid_canopus_idx mask. AP_spec / AP_class / Precision@k come from src.notebook.eval.get_metrics
(1,000 resamples; resample i uses np.random.default_rng(i)), so a row's numbers do not depend on
which other rows run in the same process. Rows marked binned also report AP_class for rare / mid /
common classes (tertiles of total positive count), bootstrapped the same way.

Run from the repo root:
    python scripts/results/evaluate_test_results.py --list               # row stems
    python scripts/results/evaluate_test_results.py                      # every row
    python scripts/results/evaluate_test_results.py --rows sf_mlp,mist_hmcnf_s2
    python scripts/results/evaluate_test_results.py --no_boot            # point estimates only
    python scripts/results/evaluate_test_results.py --summary            # table from results/metrics/
Per-row output: results/metrics/<stem>.tsv (<stem>_point.tsv with --no_boot).
"""
import argparse
import glob
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score as APS

warnings.filterwarnings('ignore')

# (stem, label, results folder, splits, binned)
ROWS = [
    ('sf_mlp',             'SubformulaTransformer, MLP head',                     '20261013_sf_mlp_eval',             ['everything'], False),
    ('sf_hmcnf',           'SubformulaTransformer, HMCN-F head',                  '20261013_sf_hmcnf_eval',           ['everything'], False),
    ('sfsd_mlp',           'SubformulaTransformer + synthetic data, MLP head',    '20261013_sfsd_mlp_eval',           ['everything'], False),
    ('sfsd_hmcnf',         'SubformulaTransformer + synthetic data, HMCN-F head', '20261013_sfsd_hmcnf_eval',         ['everything'], False),
    ('dreams_mlp',         'DreaMS, MLP head',                                    '20261012_dreams_mlp_eval',         ['everything'], False),
    ('dreams_hmcnf',       'DreaMS, HMCN-F head',                                 '20261013_dreams_hmcnf_eval',       ['everything'], False),
    ('mist_hmcnf_s1',      'MIST + HMCN-F, CANOPUS pretrained only',              '20261013_mist_hmcnf_s1_eval',      ['everything'], True),
    ('oracle_hmcnf_s1',    'Oracle (computed FPs) + HMCN-F, CANOPUS pretrained',  '20261013_oracle_hmcnf_s1_eval',    ['everything'], True),
    ('mist_mlp_s1',        'MIST + MLP, CANOPUS pretrained only',                 '20260819_mist_mlp_s1_eval',        ['everything'], False),
    ('mist_chmcnn_s1',     'MIST + C-HMCNN, CANOPUS pretrained only',             '20261014_mist_chmcnn_s1_eval',     ['everything'], False),
    # Stage 2 and MSGym-only retrained with best-validation selection (2026-10-23); GAT pretrained row from the continuation run
    ('mist_hmcnf_s2',      'MSClassifier: MIST + HMCN-F, CANOPUS -> MSGym',   '20261023_mist_hmcnf_s2_eval',      ['everything', 'canopus_mces_runnable'], True),
    ('mist_hmcnf_msgonly', 'MIST + HMCN-F, MSGym only',                        '20261023_mist_hmcnf_msgonly_eval', ['everything'], True),
    ('oracle_hmcnf_s2',    'Oracle (computed FPs) + HMCN-F, CANOPUS -> MSGym', '20261023_oracle_hmcnf_s2_eval',    ['everything'], True),
    ('mist_mlp_s2',        'MIST + MLP, CANOPUS -> MSGym',                     '20261023_mist_mlp_s2_eval',        ['everything'], False),
    ('mist_chmcnn_s2',     'MIST + C-HMCNN, CANOPUS -> MSGym',                 '20261023_mist_chmcnn_s2_eval',     ['everything'], False),
    ('mist_gat_s1',          'MIST + GAT, CANOPUS pretrained only',      '20261023_mist_gat_s1_eval', ['everything'], False),
    ('mist_gat_s2',        'MIST + GAT, CANOPUS -> MSGym',                     '20261023_mist_gat_s2_eval',        ['everything'], False),
]
SPLIT_ORDER = ['everything', 'canopus_mces_runnable']  # initialised in this order, as in the earlier scripts
N_BOOT = 1000                                          # same as get_metrics' n_bootstrap
OUT_DIR = 'results/metrics'
BINS = ('Rare', 'Mid', 'Common', 'Overall')
METRICS = ('AP_spec', 'AP_class', 'Precision@k')


def make_bins(G, macro_idx):
    counts = (G[:, macro_idx] >= 0.5).sum(0)
    order = np.argsort(counts, kind='stable')
    thr = counts.sum() / 3.0
    lab = np.empty(len(counts), dtype=object); ra = ma = 0
    for j in order:
        if ra < thr:   lab[j] = 'Rare';   ra += counts[j]
        elif ma < thr: lab[j] = 'Mid';    ma += counts[j]
        else:          lab[j] = 'Common'
    return lab, counts


def binned(P, G, macro_idx, lab):
    keep = G.sum(axis=1) > 0
    ap = APS(np.ascontiguousarray(G[keep][:, macro_idx]),
             np.ascontiguousarray(P[keep][:, macro_idx]), average=None)
    out = {k: ap[lab == k].mean() for k in ('Rare', 'Mid', 'Common')}
    out['Overall'] = ap.mean()
    return out


def one_boot(seed, P, G, macro_idx, lab):
    idx = np.random.default_rng(seed).integers(0, P.shape[0], size=P.shape[0])
    return binned(P[idx], G[idx], macro_idx, lab)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--rows', default='', help='comma-separated stems (default: all rows)')
    p.add_argument('--no_boot', action='store_true', help='point estimates only')
    p.add_argument('--list', action='store_true', help='print the row stems and exit')
    p.add_argument('--summary', action='store_true', help=f'print a table from {OUT_DIR}/*.tsv and exit')
    return p.parse_args()


def summarize():
    files = sorted(glob.glob(os.path.join(OUT_DIR, '*.tsv')))
    if not files:
        sys.exit(f'no TSVs in {OUT_DIR}/')
    df = pd.concat([pd.read_csv(f, sep='\t') for f in files], ignore_index=True)
    df = df.sort_values('source')  # 'boot' rows before 'point' rows, so CIs win when both exist
    df['cell'] = [f'{v:.3f}' if pd.isna(lo) else f'{v:.3f} [{lo:.3f}, {hi:.3f}]'
                  for v, lo, hi in zip(df['value'], df['ci_low'], df['ci_high'])]
    df['row'] = df['stem'].map({r[0]: i for i, r in enumerate(ROWS)})
    tab = df.groupby(['row', 'stem', 'split', 'metric'])['cell'].first().unstack('metric')
    cols = [c for c in list(METRICS) + [f'AP_class_{k.lower()}' for k in BINS] if c in tab.columns]
    print(tab[cols].droplevel('row').fillna('').to_string())


def main():
    args = parse_args()
    stems = [r[0] for r in ROWS]
    if args.list:
        print('\n'.join(stems)); return
    if args.summary:
        summarize(); return
    sel = args.rows.split(',') if args.rows else stems
    unknown = [s for s in sel if s not in stems]
    if unknown:
        sys.exit(f'unknown row(s): {unknown}; see --list')

    # Resolve every preds.pkl before the slow evaluator setup
    todo = []
    for stem, label, folder, splits, is_binned in ROWS:
        if stem not in sel:
            continue
        hits = sorted(glob.glob(os.path.join('results', folder, 'preds.pkl')))
        if len(hits) != 1:
            sys.exit(f'{stem}: expected exactly 1 match for results/{folder}/preds.pkl, found {len(hits)}')
        todo.append((stem, label, hits[0], splits, is_binned))

    from src.notebook.eval import Evaluate, get_metrics
    from src.utils.eval import get_ontology_dict

    gym_df = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t')
    with open('data/classyfire/classyfire.json') as f:
        classyfire_data = json.load(f)
    evaluator = Evaluate(gym_df, classyfire_data, 'ChemOnt_2_1.obo', class_tier=3)
    with open('data/msgym/mces_split_spec.pkl', 'rb') as f:
        evaluator.init_split_data(pickle.load(f))
    canopus_prob_df = pd.read_csv('results/msgym_canopus/canopus_probability_predictions.csv')
    canopus_pred_df = pd.read_csv('results/msgym_canopus/canopus_label_predictions.csv')
    evaluator.init_canopus_data(canopus_prob_df, canopus_pred_df)
    evaluator.setup()
    needed = {s for row in todo for s in row[3]}
    for s in SPLIT_ORDER:
        if s in needed:
            evaluator.calculate_test_idx(s)

    _, ontology_dict_by_id, _ = get_ontology_dict('ChemOnt_2_1.obo')
    cv = [f'CHEMONTID:{c.split(":")[1]}' for c in canopus_prob_df.columns if 'CHEMONT:' in c]
    cv = [ontology_dict_by_id[c]['name'] for c in cv]
    canopus_mask = np.zeros(len(evaluator.class_to_idx), dtype=bool)
    canopus_mask[[evaluator.class_to_idx[c] for c in cv if c in evaluator.class_to_idx]] = True

    os.makedirs(OUT_DIR, exist_ok=True)
    for stem, label, path, splits, is_binned in todo:
        recs = []
        for split in splits:
            P, G, _ = evaluator.get_preds_gts(path, split)
            n = P.shape[0]
            print(f'\n==== {stem} | {label} | [{split}] n={n} | {path}', flush=True)
            if is_binned and split == 'everything':
                valid_idx = np.all(P >= 0, axis=0)
                macro_idx = valid_idx & canopus_mask & np.any(G >= 0.5, axis=0)
                lab, counts = make_bins(G, macro_idx)
                point = binned(P, G, macro_idx, lab)
                print(f'  classes {macro_idx.sum()} | ' + ' | '.join(
                    f'{k} {(lab == k).sum()} [{counts[lab == k].min()}-{counts[lab == k].max()}]'
                    for k in ('Rare', 'Mid', 'Common')))
                if args.no_boot:
                    for k in BINS:
                        print(f'  {k:<8} {point[k]:.3f}')
                        recs.append((split, n, f'AP_class_{k.lower()}', point[k], np.nan, np.nan))
                else:
                    boots = Parallel(n_jobs=-1, prefer='threads')(
                        delayed(one_boot)(i, P, G, macro_idx, lab) for i in range(N_BOOT))
                    for k in BINS:
                        lo, hi = np.percentile([b[k] for b in boots], [2.5, 97.5])
                        print(f'  {k:<8} {point[k]:.3f} ± {(hi - lo) / 2:.3f}   [{lo:.3f}, {hi:.3f}]')
                        recs.append((split, n, f'AP_class_{k.lower()}', point[k], lo, hi))
                print('  -- overall bootstrap (AP_spec / AP_class / Precision):')
            out = get_metrics(evaluator, P, G, valid_canopus_idx=canopus_mask, bootstrap=not args.no_boot)
            cis = [(np.nan, np.nan)] * 3 if args.no_boot else out[4:7]
            for m, v, (lo, hi) in zip(METRICS, out[1:4], cis):
                recs.append((split, n, m, v, lo, hi))
            sys.stdout.flush()
        source = 'point' if args.no_boot else 'boot'
        out_path = os.path.join(OUT_DIR, f'{stem}_point.tsv' if args.no_boot else f'{stem}.tsv')
        pd.DataFrame([dict(stem=stem, label=label, split=s, n_spectra=k, metric=m, value=v,
                           ci_low=lo, ci_high=hi, source=source, preds=path)
                      for s, k, m, v, lo, hi in recs]).to_csv(out_path, sep='\t', index=False)
        print(f'  -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
