#!/usr/bin/env python3
import argparse
import pickle
import re
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

TARGET_CLASSES = [
    'Fatty Acyls',
    'Carboxylic acids and derivatives',
    'Steroids and steroid derivatives',
    'Phenol ethers',
]

TREATMENT_MAP = {1: 'C_N', 2: 'C_D', 3: 'S_N', 4: 'S_D', 5: 'F_N', 6: 'F_D'}
PREDS_META = {'spec_id', 'labels', 'eval_level'}
GNPS_META = {
    'Alignment ID', 'Average Rt(min)', 'Average Mz', 'Metabolite name',
    'Adduct ion name', 'Post curation result', 'Fill %', 'MS/MS included',
    'Formula', 'Ontology', 'INCHIKEY', 'SMILES', 'Comment',
    'Isotope tracking parent ID', 'Isotope tracking weight number',
    'Dot product', 'Reverse dot product', 'Fragment presence %',
    'S/N average', 'Spectrum reference file name',
    'MS1 isotopic spectrum', 'MS/MS spectrum', 'Class',
    'Reference RT', 'Reference m/z',
}


def main(args):
    with open(args.preds_pkl, 'rb') as f:
        preds = pickle.load(f)

    class_cols = [c for c in preds.columns if c not in PREDS_META]
    preds = preds.copy()
    preds['align_id'] = preds['spec_id'].apply(lambda s: int(s) if str(s).isdigit() else None)

    gnps = pd.read_csv(args.gnps_table, sep='\t', skiprows=3, low_memory=False)
    gnps['Alignment ID'] = gnps['Alignment ID'].astype(int)
    sample_cols = [c for c in gnps.columns if c not in GNPS_META and not re.match(r'B\d+QC', c)]

    merged = preds.merge(gnps[['Alignment ID'] + sample_cols],
                         left_on='align_id', right_on='Alignment ID', how='inner')

    col_meta = {}
    for col in sample_cols:
        m = re.match(r'T(\d)R(\d)(\d+)D(\d)a', col)
        if m:
            col_meta[col] = {
                'group': TREATMENT_MAP[int(m.group(1))],
                'plant': int(m.group(2)),
                'day': int(m.group(3)),
                'injection': int(m.group(4)),
            }

    print(f'Parsed {len(col_meta)}/{len(sample_cols)} sample columns')

    intensity_mat = merged[sample_cols].fillna(0).values
    col_idx = {c: i for i, c in enumerate(sample_cols)}

    for cls in TARGET_CLASSES:
        if cls not in class_cols:
            print(f'WARNING: {cls} not found')
            continue
        mask = merged[cls].values > args.threshold
        n_feat = int(mask.sum())

        records = []
        for col, meta in col_meta.items():
            j = col_idx[col]
            mean_int = float(intensity_mat[mask, j].mean()) if n_feat > 0 else 0.0
            records.append({**meta, 'mean_intensity': mean_int})

        df = pd.DataFrame(records)
        plant_means = (df.groupby(['group', 'plant', 'day'])['mean_intensity'].mean()
                         .reset_index()
                         .groupby(['group', 'plant'])['mean_intensity'].mean()
                         .reset_index())

        print(f'\n{cls} (n_features={n_feat})')
        for grp in ['C_N', 'C_D', 'S_N', 'S_D', 'F_N', 'F_D']:
            vals = plant_means[plant_means['group'] == grp]['mean_intensity'].values
            print(f'  {grp}: n={len(vals)}, mean={vals.mean():.2f}, median={np.median(vals):.2f}')

        cd = plant_means[plant_means['group'] == 'C_D']['mean_intensity'].values
        sd = plant_means[plant_means['group'] == 'S_D']['mean_intensity'].values
        fd = plant_means[plant_means['group'] == 'F_D']['mean_intensity'].values

        _, p_sd = mannwhitneyu(sd, cd, alternative='greater')
        _, p_fd = mannwhitneyu(fd, cd, alternative='greater')
        _, p_fd_sd = mannwhitneyu(fd, sd, alternative='greater')

        print(f'  S_D vs C_D: p={p_sd:.4f}')
        print(f'  F_D vs C_D: p={p_fd:.4f}')
        print(f'  F_D vs S_D: p={p_fd_sd:.4f}')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--preds_pkl',
                   default='results/20260923_20260922_casestudy_mist_hmcnf_finetuned_combined/preds.pkl')
    p.add_argument('--gnps_table',
                   default='data/casestudy_bio/pos/GnpsTable_0_20215191223.txt')
    p.add_argument('--threshold', type=float, default=0.5)
    return p.parse_args()


if __name__ == '__main__':
    main(parse_args())
