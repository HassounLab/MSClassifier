#!/usr/bin/env python3
import argparse
import pickle
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PREDS_PATH = 'results/20261211_casestudy_mist_hmcnf_s1_eval/preds.pkl'
GNPS_TABLE = 'data/casestudy_bio/pos/GnpsTable_0_20215191223.txt'
OUT_PDF = 'figures/casestudy_bio_focal_class_boxplot.pdf'
OUT_PNG = 'figures/casestudy_bio_focal_class_boxplot.png'
THRESHOLD = 0.497

TARGET_CLASSES = [
    'Fatty Acyls',
    'Carboxylic acids and derivatives',
    'Prenol lipids',
    'Glycerophospholipids',
]

GROUP_ORDER = ['C_N', 'C_D', 'S_N', 'S_D', 'F_N', 'F_D']
GROUP_LABELS = {
    'C_N': 'Control\nNormal', 'C_D': 'Control\nDrought',
    'S_N': 'Soil\nNormal',    'S_D': 'Soil\nDrought',
    'F_N': 'Foliar\nNormal',  'F_D': 'Foliar\nDrought',
}
TREATMENT_MAP = {1: 'C_N', 2: 'C_D', 3: 'S_N', 4: 'S_D', 5: 'F_N', 6: 'F_D'}
GROUP_COLORS = {
    'C_N': '#bbbbbb', 'C_D': '#555555',
    'S_N': '#92c5de', 'S_D': '#0571b0',
    'F_N': '#f4a582', 'F_D': '#ca0020',
}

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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preds_pkl', default=PREDS_PATH)
    parser.add_argument('--gnps_table', default=GNPS_TABLE)
    parser.add_argument('--out_pdf', default=OUT_PDF)
    parser.add_argument('--out_png', default=OUT_PNG)
    parser.add_argument('--threshold', type=float, default=THRESHOLD)
    return parser.parse_args()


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
    print(f'Merged: {len(merged)} features')

    col_to_group = {}
    for col in sample_cols:
        m = re.match(r'T(\d)R', col)
        if m:
            grp = TREATMENT_MAP.get(int(m.group(1)))
            if grp:
                col_to_group[col] = grp

    print('Group to replicate counts:')
    for g in GROUP_ORDER:
        cols = [c for c, grp in col_to_group.items() if grp == g]
        print(f'  {g}: {len(cols)} replicates — {cols}')

    for cls in TARGET_CLASSES:
        if cls not in class_cols:
            print(f'WARNING: "{cls}" not found')
            cands = [c for c in class_cols if cls.split()[0].lower() in c.lower()]
            print(f'  Candidates: {cands[:6]}')

    intensity_mat = merged[sample_cols].fillna(0).values
    col_idx = {c: i for i, c in enumerate(sample_cols)}

    records = []
    for cls in TARGET_CLASSES:
        if cls not in class_cols:
            continue
        mask = merged[cls].values > args.threshold
        n_feat = int(mask.sum())
        print(f'{cls}: {n_feat} features')
        for col, grp in col_to_group.items():
            j = col_idx[col]
            mean_int = float(intensity_mat[mask, j].mean()) if n_feat > 0 else 0.0
            records.append({'class': cls, 'group': grp,
                            'mean_intensity': mean_int, 'n_features': n_feat})

    df_plot = pd.DataFrame(records)

    matplotlib.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 12,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })

    valid_classes = [c for c in TARGET_CLASSES if c in df_plot['class'].unique()]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for ax, cls in zip(axes, valid_classes):
        sub = df_plot[df_plot['class'] == cls]
        n_feat = sub['n_features'].iloc[0]
        data_by_group = [sub[sub['group'] == g]['mean_intensity'].values for g in GROUP_ORDER]

        bp = ax.boxplot(data_by_group, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops={'color': 'black', 'linewidth': 1.5},
                        whiskerprops={'linewidth': 0.8},
                        capprops={'linewidth': 0.8},
                        boxprops={'linewidth': 0.8})

        for patch, grp in zip(bp['boxes'], GROUP_ORDER):
            patch.set_facecolor(GROUP_COLORS[grp])
            patch.set_alpha(0.8)

        # ax.set_title(f'{cls}', fontsize=12, pad=4)
        ax.set_xticks(range(1, len(GROUP_ORDER) + 1))
        ax.set_xticklabels([f'{GROUP_LABELS[g]}' for g, d in zip(GROUP_ORDER, data_by_group)], fontsize=9.0)
        ax.set_ylabel('Mean feature intensity', fontsize=11.5)
        ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0), useMathText=True)
        ax.tick_params(axis='y', labelsize=11)
        ax.yaxis.grid(True, color='#eeeeee', linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

    for ax in axes[len(valid_classes):]:
        ax.set_visible(False)

    #plt.suptitle('MSClassifier predicted class abundance — Tinte et al. maize metabolomics',fontsize=11, y=1.01)
    plt.subplots_adjust(wspace=0.4, hspace=0.4)
    axes = [a for a in fig.axes if a.get_visible()]
    assert len(axes) == 4, f'expected 4 panels, found {len(axes)}'
    axes.sort(key=lambda a: (-round(a.get_position().y0, 2), a.get_position().x0))
    for a, lab in zip(axes, 'abcd'):
        a.text(-0.12, 1.04, f'{lab})', transform=a.transAxes, fontsize=12, fontweight='bold', va='bottom', ha='right')
    plt.savefig(args.out_pdf, dpi=300, bbox_inches='tight')
    plt.savefig(args.out_png, dpi=300, bbox_inches='tight')
    print(f'Saved {args.out_pdf} and {args.out_png}')


if __name__ == '__main__':
    main(parse_args())
