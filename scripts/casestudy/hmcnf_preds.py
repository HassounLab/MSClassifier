"""
hmcnf_preds.py

Evaluates HMCN-F classifier predictions on the Tinte et al. bio case study
using per-spectrum and per-class average precision against manually curated
ClassyFire ground-truth labels.

Usage:
    python scripts/hmcnf_preds.py \
        --s1_pkl    results/20260922_20260922_casestudy_mist_hmcnf_canopusonly_v2/preds.pkl \
        --s2_pkl    results/20260922_20260922_casestudy_mist_hmcnf_finetuned_v2/preds.pkl \
        --labels_tsv data/casestudy_bio/mist_pos_manual_annotations_v2/labels.tsv \
        --gt_tsv    data/casestudy_bio/pos/manual_annotations/ground_truth_labels.tsv \
        --out_dir   results
"""
import argparse
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate bio case study predictions with per-spectrum and per-class AP.')
    parser.add_argument('--s1_pkl',
        default='results/20260922_20260922_casestudy_mist_hmcnf_canopusonly_v2/preds.pkl',
        help='Stage-1 (CANOPUS-only) predictions pickle')
    parser.add_argument('--s2_pkl',
        default='results/20260922_20260922_casestudy_mist_hmcnf_finetuned_v2/preds.pkl',
        help='Stage-2 (fine-tuned) predictions pickle')
    parser.add_argument('--labels_tsv',
        default='data/casestudy_bio/mist_pos_manual_annotations_v2/labels.tsv',
        help='MIST labels.tsv (row order → index mapping)')
    parser.add_argument('--gt_tsv',
        default='data/casestudy_bio/pos/manual_annotations/ground_truth_labels.tsv',
        help='Ground-truth labels TSV (output of casestudy_bio_build_ground_truth.py)')
    parser.add_argument('--out_dir', default='results',
        help='Directory to write per-spectrum and per-class AP TSVs')
    return parser.parse_args()


def load_preds(s1_pkl, s2_pkl):
    s1 = pickle.load(open(s1_pkl, 'rb'))
    s2 = pickle.load(open(s2_pkl, 'rb'))
    if 'spec_id' in s1.columns:
        s1 = s1.set_index('spec_id')
        s2 = s2.set_index('spec_id')
        use_idx = False
    else:
        use_idx = True
    return s1.select_dtypes(include='number'), s2.select_dtypes(include='number'), use_idx


def load_gt(labels_tsv, gt_tsv):
    labels = pd.read_csv(labels_tsv, sep='\t')
    labels = labels.drop_duplicates(subset='spec', keep='first')
    labels['row_idx'] = range(len(labels))
    labels['spec'] = labels['spec'].astype(str)
    gt = pd.read_csv(gt_tsv, sep='\t')
    gt['spec_id'] = gt['spec_id'].astype(str)
    gt = gt[gt['cf_ancestors'].notna()]
    gt = gt[gt['source'] != 'unresolvable']
    gt = gt.merge(labels[['spec', 'row_idx']], left_on='spec_id', right_on='spec', how='inner')
    return gt


def get_probs(preds, row, use_idx):
    if use_idx:
        p = preds.iloc[int(row['row_idx'])]
        return p.values, p
    sid = row['spec_id']
    if sid not in preds.index:
        return None, None
    return preds.loc[sid].values, preds.loc[sid]


def compute_per_spectrum_ap(preds, gt, class_to_idx, n_classes, use_idx):
    records = []
    for _, row in gt.iterrows():
        probs_arr, _ = get_probs(preds, row, use_idx)
        if probs_arr is None:
            continue
        ancestors = set(row['cf_ancestors'].split('|'))
        gt_in_model = [c for c in ancestors if c in class_to_idx]
        y_true = np.zeros(n_classes)
        for c in gt_in_model:
            y_true[class_to_idx[c]] = 1
        ap = average_precision_score(y_true, probs_arr) if y_true.sum() > 0 else 0.0
        records.append({
            'spec_id':      row['spec_id'],
            'annotation':   row['annotation'],
            'tinte_class':  row['tinte_class'],
            'n_gt_classes': len(gt_in_model),
            'ap':           ap,
        })
    return pd.DataFrame(records)


def compute_per_class_ap(preds, gt, model_classes, class_to_idx, use_idx):
    class_data = {c: {'y_true': [], 'probs': []} for c in model_classes}
    for _, row in gt.iterrows():
        probs_arr, _ = get_probs(preds, row, use_idx)
        if probs_arr is None:
            continue
        ancestors = set(row['cf_ancestors'].split('|'))
        gt_in_model = set(c for c in ancestors if c in class_to_idx)
        for c in model_classes:
            class_data[c]['y_true'].append(1 if c in gt_in_model else 0)
            class_data[c]['probs'].append(probs_arr[class_to_idx[c]])
    records = []
    for c in model_classes:
        y_true = np.array(class_data[c]['y_true'])
        probs  = np.array(class_data[c]['probs'])
        if y_true.sum() == 0:
            continue
        ap = average_precision_score(y_true, probs)
        records.append({'class': c, 'n_positive': int(y_true.sum()), 'ap': ap})
    return pd.DataFrame(records).sort_values('ap', ascending=False).reset_index(drop=True)


def print_summary(label, df_spec, df_class):
    ap  = df_spec['ap'].values
    cap = df_class['ap'].values
    print(f'\n{"="*60}')
    print(f'{label}')
    print(f'{"="*60}')
    print(f'\n--- Per-Spectrum AP (n={len(df_spec)} spectra) ---')
    print(f'  Mean:   {ap.mean():.4f}')
    print(f'  Median: {np.median(ap):.4f}')
    print(f'  Min:    {ap.min():.4f}  ({df_spec.loc[df_spec["ap"].idxmin(), "annotation"]})')
    print(f'  Max:    {ap.max():.4f}  ({df_spec.loc[df_spec["ap"].idxmax(), "annotation"]})')
    print(f'\n--- Per-Class AP (n={len(df_class)} GT classes with >=1 positive) ---')
    print(f'  Mean:   {cap.mean():.4f}')
    print(f'  Median: {np.median(cap):.4f}')
    print(f'  Min:    {cap.min():.4f}  ({df_class.loc[df_class["ap"].idxmin(), "class"]})')
    print(f'  Max:    {cap.max():.4f}  ({df_class.loc[df_class["ap"].idxmax(), "class"]})')
    print(f'\n--- Per-Class AP (n>=10 positives) ---')
    df_10 = df_class[df_class['n_positive'] >= 10]
    print(f'  N classes: {len(df_10)}')
    print(f'  Mean:   {df_10["ap"].mean():.4f}')
    print(f'  Median: {np.median(df_10["ap"].values):.4f}')
    below = df_10[df_10['ap'] < 0.5]
    print(f'  Below 0.5: {len(below)}/{len(df_10)}')
    if len(below):
        print(below[['class', 'n_positive', 'ap']].to_string(index=False))
    print(f'\n  TOP 10 classes by AP:')
    print(df_class.head(10)[['class', 'n_positive', 'ap']].to_string(index=False))
    print(f'\n  BOTTOM 10 classes by AP:')
    print(df_class.tail(10).sort_values('ap')[['class', 'n_positive', 'ap']].to_string(index=False))
    print(f'\n--- Classes with >=10 positives (n={len(df_class[df_class["n_positive"]>=10])}) ---')
    df_10 = df_class[df_class['n_positive'] >= 10].sort_values('n_positive', ascending=False)
    print(f'  Mean AP: {df_10["ap"].mean():.4f}')
    print(f'  Median AP: {np.median(df_10["ap"].values):.4f}')
    print(df_10[['class', 'n_positive', 'ap']].to_string(index=False))
    below = df_10[df_10['ap'] < 0.5]
    print(f'  Below AP 0.5: {len(below)}/{len(df_10)}')
    print(below[['class', 'n_positive', 'ap']].to_string(index=False))


if __name__ == '__main__':
    args = parse_args()
    import os
    os.makedirs(args.out_dir, exist_ok=True)

    num_s1, num_s2, use_idx = load_preds(args.s1_pkl, args.s2_pkl)
    gt = load_gt(args.labels_tsv, args.gt_tsv)
    model_classes = list(num_s1.columns)
    class_to_idx = {c: i for i, c in enumerate(model_classes)}
    n_classes = len(model_classes)
    print(f'GT spectra with resolved ancestors: {len(gt)}')
    print(f'Model classes: {n_classes}')

    for label, preds in [('STAGE 1 (CANOPUS-only)', num_s1), ('STAGE 2 (fine-tuned)', num_s2)]:
        df_spec  = compute_per_spectrum_ap(preds, gt, class_to_idx, n_classes, use_idx)
        df_class = compute_per_class_ap(preds, gt, model_classes, class_to_idx, use_idx)
        print_summary(label, df_spec, df_class)
        tag = 'stage1' if 'STAGE 1' in label else 'stage2'
        spec_out  = f'{args.out_dir}/casestudy_bio_{tag}_per_spectrum_ap.tsv'
        class_out = f'{args.out_dir}/casestudy_bio_{tag}_per_class_ap.tsv'
        df_spec.to_csv(spec_out, sep='\t', index=False)
        df_class.to_csv(class_out, sep='\t', index=False)
        print(f'\n  Saved -> {spec_out}')
        print(f'  Saved -> {class_out}')
