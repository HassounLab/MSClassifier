#!/usr/bin/env python3
import argparse
import os
import re
import sys
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

PREDS = {
    1: 'results/20260923_20260922_casestudy_mist_hmcnf_canopusonly_combined/preds.pkl',
    2: 'results/20260923_20260922_casestudy_mist_hmcnf_finetuned_combined/preds.pkl',
}
GNPS_TABLE = 'data/casestudy_bio/pos/GnpsTable_0_20215191223.txt'
META_FILE  = 'data/casestudy_bio/pos/metadata.txt'
OUT_TSV    = 'results/casestudy_bio_class_abundance_by_group.tsv'
OUT_PLOT   = 'results/casestudy_bio_class_abundance_plot.png'
OUT_TSV2   = 'results/casestudy_bio_class_meanintensity_by_group.tsv'
OUT_PLOT2  = 'results/casestudy_bio_class_meanintensity_plot.png'

GROUP_ORDER = ['C_N', 'C_D', 'S_N', 'S_D', 'F_N', 'F_D']
GROUP_LABELS = {
    'C_N': 'Control\nNormal',
    'C_D': 'Control\nDrought',
    'S_N': 'Soil\nNormal',
    'S_D': 'Soil\nDrought',
    'F_N': 'Foliar\nNormal',
    'F_D': 'Foliar\nDrought',
}
GNPS_META_COLS = {
    'Alignment ID', 'Average Rt(min)', 'Average Mz', 'Metabolite name',
    'Adduct ion name', 'Post curation result', 'Fill %', 'MS/MS included',
    'Formula', 'Ontology', 'INCHIKEY', 'SMILES', 'Comment',
    'Isotope tracking parent ID', 'Isotope tracking weight number',
    'Dot product', 'Reverse dot product', 'Fragment presence %',
    'S/N average', 'Spectrum reference file name',
    'MS1 isotopic spectrum', 'MS/MS spectrum', 'Class',
    'Reference RT', 'Reference m/z',
}
PREDS_META_COLS = {'spec_id', 'labels', 'eval_level'}
TREATMENT_MAP = {1: 'C_N', 2: 'C_D', 3: 'S_N', 4: 'S_D', 5: 'F_N', 6: 'F_D'}

parser = argparse.ArgumentParser()
parser.add_argument('--stage', type=int, choices=[1, 2], default=1)
parser.add_argument('--threshold', type=float, default=0.5)
parser.add_argument('--top_n', type=int, default=25)
parser.add_argument('--min_features', type=int, default=5)
parser.add_argument('--s1_pkl', type=str,
    default='results/20260923_20260922_casestudy_mist_hmcnf_canopusonly_combined/preds.pkl')
parser.add_argument('--s2_pkl', type=str,
    default='results/20260923_20260922_casestudy_mist_hmcnf_finetuned_combined/preds.pkl')
parser.add_argument('--gnps_table', type=str,
    default='data/casestudy_bio/pos/GnpsTable_0_20215191223.txt')
parser.add_argument('--meta_file', type=str,
    default='data/casestudy_bio/pos/metadata.txt')
args = parser.parse_args()

pred_path = args.s1_pkl if args.stage == 1 else args.s2_pkl
print(f'Loading Stage {args.stage} predictions: {pred_path}')
with open(pred_path, 'rb') as f:
    preds = pickle.load(f)

if not isinstance(preds, pd.DataFrame):
    print(f'ERROR: expected DataFrame, got {type(preds)}'); sys.exit(1)

class_cols = [c for c in preds.columns if c not in PREDS_META_COLS]
print(f'  {len(preds)} spectra, {len(class_cols)} classes')
print(f'  spec_id examples: {preds["spec_id"].iloc[:5].tolist()}')

print(f'\nLoading GNPS table: {args.gnps_table}')
if not os.path.exists(args.gnps_table):
    print(f'ERROR: not found — {args.gnps_table}'); sys.exit(1)

gnps = pd.read_csv(args.gnps_table, sep='\t', skiprows=3, low_memory=False)
gnps['Alignment ID'] = gnps['Alignment ID'].astype(int)
sample_cols = [c for c in gnps.columns
               if c not in GNPS_META_COLS and not re.match(r'B\d+QC', c)]

print(f'  {len(gnps)} features, {len(sample_cols)} sample columns')
print('  Sample column names (first 20):')
for c in sample_cols[:20]:
    print(f'    {c}')

print('\nMatching spec_ids to GNPS Alignment IDs...')

def to_align_id(sid):
    try:
        return int(sid)
    except (ValueError, TypeError):
        m = re.search(r'(\d+)', str(sid))
        return int(m.group(1)) if m else None

preds = preds.copy()
preds['align_id'] = preds['spec_id'].apply(to_align_id)
valid_align = set(gnps['Alignment ID'])
matched = preds['align_id'].isin(valid_align).sum()
print(f'  {matched}/{len(preds)} predictions matched ({matched/len(preds)*100:.1f}%)')
if matched < len(preds) * 0.5:
    print('  WARNING: < 50% match rate — check spec_id format')
    print(f'  preds spec_id[:5]: {preds["spec_id"].iloc[:5].tolist()}')
    print(f'  GNPS Alignment ID[:5]: {gnps["Alignment ID"].iloc[:5].tolist()}')

merged = preds.merge(
    gnps[['Alignment ID'] + sample_cols],
    left_on='align_id', right_on='Alignment ID', how='inner'
)
print(f'  After merge: {len(merged)} features')

print('\nAssigning sample columns to treatment groups...')
col_to_group = {}

if os.path.exists(args.meta_file):
    print(f'  Parsing metadata file: {args.meta_file}')
    meta = pd.read_csv(args.meta_file, sep='\t')
    print(f'  Columns: {meta.columns.tolist()}')
    print(meta.head(3).to_string())
    fname_col = next((c for c in meta.columns if 'file' in c.lower()), meta.columns[0])
    trt_col   = next((c for c in meta.columns if any(k in c.lower() for k in ['treat', 'group', 'attribute'])), None)
    cond_col  = next((c for c in meta.columns if any(k in c.lower() for k in ['drought', 'stress', 'condition', 'water'])), None)
    if trt_col and cond_col:
        for _, row in meta.iterrows():
            fname = str(row[fname_col])
            base  = os.path.splitext(os.path.basename(fname))[0]
            match_cols = [c for c in sample_cols if base in c or c in base]
            trt  = str(row[trt_col]).strip().lower()
            cond = str(row[cond_col]).strip().lower()
            t_key = 'C' if 'control' in trt or trt == 'c' else \
                    'S' if 'soil' in trt or trt == 's' else \
                    'F' if 'foliar' in trt or trt == 'f' else trt[:1].upper()
            c_key = 'N' if any(k in cond for k in ['normal', 'well', 'ww']) else \
                    'D' if any(k in cond for k in ['drought', 'stress', 'ds']) else cond[:1].upper()
            grp = f'{t_key}_{c_key}'
            for col in match_cols:
                col_to_group[col] = grp

if not col_to_group:
    print('  No metadata file found — parsing T{n}R... column names directly...')
    unassigned = []
    for col in sample_cols:
        m = re.match(r'T(\d)R', col)
        if m:
            grp = TREATMENT_MAP.get(int(m.group(1)))
            if grp:
                col_to_group[col] = grp
                continue
        unassigned.append(col)
    if unassigned:
        print(f'  Unassigned ({len(unassigned)}): {unassigned[:10]}')

assigned_counts = {g: sum(1 for v in col_to_group.values() if v == g) for g in GROUP_ORDER}
print(f'  Group assignment: {assigned_counts}')

if not any(assigned_counts.values()):
    print('\nERROR: Could not assign any sample columns to treatment groups.')
    print('  Add a metadata.txt file at:', args.meta_file)
    print('  Format: tab-separated with columns [filename, treatment, condition]')
    sys.exit(1)

group_to_cols = {g: [c for c, grp in col_to_group.items() if grp == g]
                 for g in GROUP_ORDER}

print('\nComputing per-group class abundance...')

intensity_mat = merged[sample_cols].fillna(0).values
col_idx = {c: i for i, c in enumerate(sample_cols)}

grp_intensity = {}
for grp, cols in group_to_cols.items():
    if not cols:
        grp_intensity[grp] = np.zeros(len(merged))
    else:
        idxs = [col_idx[c] for c in cols if c in col_idx]
        grp_intensity[grp] = intensity_mat[:, idxs].mean(axis=1)

class_arr = merged[class_cols].values

rows = []
for ci, cls in enumerate(class_cols):
    mask = class_arr[:, ci] > args.threshold
    n_feat = int(mask.sum())
    if n_feat < args.min_features:
        continue
    row = {'class': cls, 'n_features': n_feat}
    for grp in GROUP_ORDER:
        grp_int = grp_intensity[grp]
        total   = grp_int.sum()
        cls_int = grp_int[mask].sum()
        row[f'frac_{grp}'] = float(cls_int / total) if total > 0 else 0.0
    rows.append(row)

df_out = pd.DataFrame(rows).sort_values('n_features', ascending=False)

for grp in [g for g in GROUP_ORDER if g != 'C_D']:
    df_out[f'log2fc_{grp}_vs_CD'] = np.log2(
        (df_out[f'frac_{grp}'] + 1e-9) / (df_out['frac_C_D'] + 1e-9)
    )

df_out.to_csv(OUT_TSV, sep='\t', index=False)
print(f'Saved {len(df_out)} classes to {OUT_TSV}')

frac_cols = [f'frac_{g}' for g in GROUP_ORDER]
print('\nTop 20 classes by feature count:')
print(df_out[['class', 'n_features'] + frac_cols].head(20).to_string(index=False))

rows2 = []
for ci, cls in enumerate(class_cols):
    mask = class_arr[:, ci] > args.threshold
    n_feat = int(mask.sum())
    if n_feat < args.min_features:
        continue
    row2 = {'class': cls, 'n_features': n_feat}
    for grp in GROUP_ORDER:
        idxs = [col_idx[c] for c in group_to_cols[grp] if c in col_idx]
        row2[f'mean_{grp}'] = float(intensity_mat[np.ix_(mask, idxs)].mean()) if idxs else 0.0
    rows2.append(row2)

df2 = pd.DataFrame(rows2).sort_values('n_features', ascending=False)

for grp in [g for g in GROUP_ORDER if g != 'C_D']:
    df2[f'log2fc_{grp}_vs_CD'] = np.log2(
        (df2[f'mean_{grp}'] + 1) / (df2['mean_C_D'] + 1)
    )

df2.to_csv(OUT_TSV2, sep='\t', index=False)
print(f'\nSaved mean-intensity table to {OUT_TSV2}')

lfc_cols2 = [f'log2fc_{g}_vs_CD' for g in GROUP_ORDER if g != 'C_D']
print('\nTop 25 classes — log2FC vs Control-Drought:')
print(df2[['class', 'n_features'] + lfc_cols2].head(25).to_string(index=False))
print('\n=== Most elevated in Soil-Drought vs Control-Drought ===')
print(df2[['class', 'n_features', 'log2fc_S_D_vs_CD']].sort_values('log2fc_S_D_vs_CD', ascending=False).head(15).to_string(index=False))
print('\n=== Most elevated in Foliar-Drought vs Control-Drought ===')
print(df2[['class', 'n_features', 'log2fc_F_D_vs_CD']].sort_values('log2fc_F_D_vs_CD', ascending=False).head(15).to_string(index=False))

print('\nGenerating plots...')
top = df_out.head(args.top_n).set_index('class')
heat = top[frac_cols].copy()
heat.columns = [GROUP_LABELS[g] for g in GROUP_ORDER]

fig, axes = plt.subplots(1, 2, figsize=(14, 9),
                          gridspec_kw={'width_ratios': [3, 3], 'wspace': 0.05})

sns.heatmap(
    heat, ax=axes[0], cmap='YlOrRd', annot=False,
    linewidths=0.4, linecolor='#cccccc',
    cbar_kws={'label': 'Fraction of total intensity', 'shrink': 0.6},
)
axes[0].set_title('Class abundance\n(fraction of metabolome)', fontsize=11)
axes[0].set_xlabel('')
axes[0].set_ylabel('Predicted chemical class', fontsize=10)
axes[0].tick_params(axis='y', labelsize=8)
axes[0].tick_params(axis='x', labelsize=8)

lfc_labels = [GROUP_LABELS[g] for g in GROUP_ORDER if g != 'C_D']
heat_lfc = top[[f'log2fc_{g}_vs_CD' for g in GROUP_ORDER if g != 'C_D']].copy()
heat_lfc.columns = lfc_labels

vmax = max(abs(heat_lfc.values.max()), abs(heat_lfc.values.min()), 1.0)
sns.heatmap(
    heat_lfc, ax=axes[1], cmap='RdBu_r', center=0,
    vmin=-vmax, vmax=vmax, annot=False,
    linewidths=0.4, linecolor='#cccccc',
    cbar_kws={'label': 'log₂ fold-change vs Control-Drought', 'shrink': 0.6},
)
axes[1].set_title('Differential abundance\n(log₂FC vs Control-Drought)', fontsize=11)
axes[1].set_xlabel('')
axes[1].set_ylabel('')
axes[1].tick_params(axis='y', left=False, labelleft=False)
axes[1].tick_params(axis='x', labelsize=8)

fig.suptitle(
    f'MSClassifier predicted class abundance — Tinte et al. maize metabolomics\n'
    f'(threshold={args.threshold}, n={len(merged)} spectra)',
    fontsize=12, y=1.01
)
plt.tight_layout()
plt.savefig(OUT_PLOT, dpi=150, bbox_inches='tight')
print(f'Saved plot to {OUT_PLOT}')

df2['max_lfc'] = df2[lfc_cols2].max(axis=1)
top2 = df2[df2['n_features'] >= 20].nlargest(args.top_n, 'max_lfc').set_index('class')

heat2_lfc = top2[lfc_cols2].copy()
heat2_lfc.columns = lfc_labels

vmax2 = max(abs(heat2_lfc.values.max()), abs(heat2_lfc.values.min()), 1.0)
fig2, ax2 = plt.subplots(figsize=(8, 9))
sns.heatmap(
    heat2_lfc, ax=ax2, cmap='RdBu_r', center=0,
    vmin=-vmax2, vmax=vmax2, annot=True, fmt='.2f', annot_kws={'size': 7},
    linewidths=0.4, linecolor='#cccccc',
    cbar_kws={'label': 'log₂ fold-change vs Control-Drought', 'shrink': 0.6},
)
ax2.set_title(f'Mean feature intensity - log₂FC vs Control-Drought\n'
    f'(threshold={args.threshold}, n={len(merged)} spectra)',
    fontsize=11
)
ax2.set_xlabel('')
ax2.set_ylabel('Predicted chemical class', fontsize=10)
ax2.tick_params(axis='y', labelsize=8)
ax2.tick_params(axis='x', labelsize=8)
plt.tight_layout()
plt.savefig(OUT_PLOT2, dpi=150, bbox_inches='tight')
print(f'Saved mean-intensity plot to {OUT_PLOT2}')
