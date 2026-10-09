#!/usr/bin/env python3
"""Merge two or more MIST-format datasets into a single output dataset.

Each source directory must contain: labels.tsv, split.tsv, spec_files/, subformulae/
Source datasets must have disjoint scan IDs.

Usage:
    python scripts/casestudy/combine_datasets.py \
        --src data/casestudy_bio/mist_pos_manual_annotations_v2 \
        --src data/casestudy_bio/mist_pos_buddy \
        --out data/casestudy_bio/mist_pos_combined
"""

import argparse
import os
import shutil

def merge_tsv(src_paths, out_path):
    header = None
    rows = []
    for src in src_paths:
        with open(src) as f:
            lines = f.readlines()
        if not lines:
            continue
        if header is None:
            header = lines[0]
        rows.extend(lines[1:])
    with open(out_path, 'w') as f:
        if header:
            f.write(header)
        f.writelines(rows)

def copy_files(src_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for fname in os.listdir(src_dir):
        src_file = os.path.join(src_dir, fname)
        if os.path.isfile(src_file):
            shutil.copy2(src_file, os.path.join(out_dir, fname))

def parse_args():
    parser = argparse.ArgumentParser(
        description='Merge multiple MIST-format datasets into one.')
    parser.add_argument('--src', action='append', required=True, metavar='DIR',
        help='Source MIST dataset directory (pass once per source).')
    parser.add_argument('--out', required=True,
        help='Output directory for the combined dataset.')
    return parser.parse_args()

def main(args):
    os.makedirs(args.out, exist_ok=True)
    for tsv in ('labels.tsv', 'split.tsv'):
        merge_tsv([os.path.join(s, tsv) for s in args.src],
                  os.path.join(args.out, tsv))
    for subdir in ('spec_files', 'subformulae'):
        for src in args.src:
            copy_files(os.path.join(src, subdir),
                       os.path.join(args.out, subdir))
    n = sum(1 for f in os.listdir(os.path.join(args.out, 'spec_files'))
            if os.path.isfile(os.path.join(args.out, 'spec_files', f)))
    print(f"Written to: {args.out}  ({n} spectra)")

if __name__ == '__main__':
    main(parse_args())
