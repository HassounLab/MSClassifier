"""
combined_coverage.py

Compares class prediction coverage between the pre-trained (CANOPUS-only) and
fine-tuned HMCN-F models on the full combined Tinte et al. dataset.
Prints the top-N predicted classes alongside their ground-truth frequencies.

Usage:
    python scripts/combined_coverage.py \
        --s1_pkl   results/20260923_20260922_casestudy_mist_hmcnf_canopusonly_combined/preds.pkl \
        --s2_pkl   results/20260923_20260922_casestudy_mist_hmcnf_finetuned_combined/preds.pkl \
        --gt_tsv   data/casestudy_bio/pos/manual_annotations/ground_truth_labels.tsv \
        --threshold 0.5 \
        --top_n     15
"""
import argparse
import pickle
import pandas as pd
import numpy as np


def load_preds(path):
    p = pickle.load(open(path, 'rb'))
    if 'spec_id' in p.columns:
        p = p.set_index('spec_id')
    return p.select_dtypes(include='number')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Coverage analysis of bio case study class predictions vs. ground truth.')
    parser.add_argument('--s1_pkl',
        default='results/20260923_20260922_casestudy_mist_hmcnf_canopusonly_combined/preds.pkl',
        help='Stage-1 (CANOPUS-only) predictions pickle')
    parser.add_argument('--s2_pkl',
        default='results/20260923_20260922_casestudy_mist_hmcnf_finetuned_combined/preds.pkl',
        help='Stage-2 (fine-tuned) predictions pickle')
    parser.add_argument('--gt_tsv',
        default='data/casestudy_bio/pos/manual_annotations/ground_truth_labels.tsv',
        help='Ground-truth labels TSV (output of casestudy_bio_build_ground_truth.py)')
    parser.add_argument('--threshold', type=float, default=0.5,
        help='Probability threshold for a class to count as predicted (default: 0.5)')
    parser.add_argument('--top_n', type=int, default=15,
        help='Number of top classes to show per model (default: 15)')
    return parser.parse_args()


def main(args):
    s1 = load_preds(args.s1_pkl)
    s2 = load_preds(args.s2_pkl)

    gt = pd.read_csv(args.gt_tsv, sep='\t')
    gt = gt.drop_duplicates(subset='spec_id', keep='first')
    gt = gt[gt['cf_ancestors'].notna() & (gt['source'] != 'unresolvable')]

    gt_class_counts = {}
    for ancestors in gt['cf_ancestors']:
        for c in ancestors.split('|'):
            gt_class_counts[c] = gt_class_counts.get(c, 0) + 1
    n_gt = len(gt)

    top_gt_in_model = [
        c for c, _ in sorted(gt_class_counts.items(), key=lambda x: x[1], reverse=True)
        if c in s1.columns
    ][:args.top_n]

    for label, preds in [('Pre-trained model', s1), ('Fine-tuned model', s2)]:
        n_total = len(preds)
        thr = args.threshold
        above = (preds > thr)
        n_spectra = above.any(axis=1).sum()
        class_counts = above.sum(axis=0)
        class_counts = class_counts[class_counts > 0].sort_values(ascending=False)
        top_pred = class_counts.head(args.top_n)
        top_pred_classes = set(top_pred.index)

        gt_extras = [c for c in top_gt_in_model if c not in top_pred_classes]

        print(f'\n{label}, n={n_total} spectra')
        print(f'  Threshold {thr}: {n_spectra}/{n_total} spectra with >=1 class predicted')
        print(f'  {"Class":<45} {"N_pred":>7} {"%-pred":>7} {"N_gt":>6} {"%-gt":>7}')
        print(f'  {"-"*75}')
        for cls, n_pred in top_pred.items():
            pct_pred = n_pred / n_total * 100
            n_gt_cls = gt_class_counts.get(cls, 0)
            pct_gt = n_gt_cls / n_gt * 100
            print(f'  {cls:<45} {n_pred:>7} {pct_pred:>6.1f}% {n_gt_cls:>6} {pct_gt:>6.1f}%')

        if gt_extras:
            print(f'  {"- GT top-N classes (in model) not in top-N predicted -":^75}')
            for cls in gt_extras:
                n_pred = int((preds[cls] > thr).sum())
                pct_pred = n_pred / n_total * 100
                n_gt_cls = gt_class_counts.get(cls, 0)
                pct_gt = n_gt_cls / n_gt * 100
                print(f'  {cls:<45} {n_pred:>7} {pct_pred:>6.1f}% {n_gt_cls:>6} {pct_gt:>6.1f}%')


if __name__ == '__main__':
    main(parse_args())
