#!/usr/bin/env python3
import argparse, importlib.util, pickle, re
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

spec = importlib.util.spec_from_file_location('cs_stats', 'scripts/casestudy/stats.py')
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

p = argparse.ArgumentParser()
p.add_argument('--preds_pkl', required=True)
p.add_argument('--gnps_table', default='data/casestudy_bio/pos/GnpsTable_0_20215191223.txt')
p.add_argument('--threshold', type=float, default=0.5)
p.add_argument('--min_features', type=int, default=15)
args = p.parse_args()

with open(args.preds_pkl, 'rb') as f:
    preds = pickle.load(f)
class_cols = [c for c in preds.columns if c not in S.PREDS_META]
preds = preds.copy()
preds['align_id'] = preds['spec_id'].apply(lambda s: int(s) if str(s).isdigit() else None)
gnps = pd.read_csv(args.gnps_table, sep='\t', skiprows=3, low_memory=False)
gnps['Alignment ID'] = gnps['Alignment ID'].astype(int)
sample_cols = [c for c in gnps.columns if c not in S.GNPS_META and not re.match(r'B\d+QC', c)]
merged = preds.merge(gnps[['Alignment ID'] + sample_cols], left_on='align_id', right_on='Alignment ID', how='inner')
col_meta = {}
for col in sample_cols:
    m = re.match(r'T(\d)R(\d)(\d+)D(\d)a', col)
    if m:
        col_meta[col] = {'group': S.TREATMENT_MAP[int(m.group(1))], 'plant': int(m.group(2)),
                         'day': int(m.group(3)), 'injection': int(m.group(4))}
intensity_mat = merged[sample_cols].fillna(0).values
col_idx = {c: i for i, c in enumerate(sample_cols)}

def p1(a, b, alt):
    return mannwhitneyu(a, b, alternative=alt)[1]

rows = []
for cls in class_cols:
    mask = merged[cls].values > args.threshold
    n_feat = int(mask.sum())
    if n_feat < args.min_features:
        continue
    df = pd.DataFrame([{**meta, 'mean_intensity': float(intensity_mat[mask, col_idx[col]].mean())}
                       for col, meta in col_meta.items()])
    pm = (df.groupby(['group', 'plant', 'day'])['mean_intensity'].mean().reset_index()
            .groupby(['group', 'plant'])['mean_intensity'].mean().reset_index())
    g = {k: pm[pm['group'] == k]['mean_intensity'].values for k in ['C_N', 'C_D', 'S_N', 'S_D', 'F_N', 'F_D']}
    rows.append({'class': cls, 'n': n_feat, **{f'm_{k}': v.mean() for k, v in g.items()},
                 'CN>CD': p1(g['C_N'], g['C_D'], 'greater'),
                 'SD>CD': p1(g['S_D'], g['C_D'], 'greater'), 'SD<CD': p1(g['S_D'], g['C_D'], 'less'),
                 'FD>CD': p1(g['F_D'], g['C_D'], 'greater'), 'FD<CD': p1(g['F_D'], g['C_D'], 'less'),
                 'FD>SD': p1(g['F_D'], g['S_D'], 'greater'), 'SD>FD': p1(g['S_D'], g['F_D'], 'greater')})
out = pd.DataFrame(rows).sort_values('n', ascending=False)
out.to_csv('results/casestudy_class_stats_screen.tsv', sep='\t', index=False)
pd.set_option('display.width', 250)
pd.set_option('display.max_rows', 300)
print(out.round(4).to_string(index=False))
