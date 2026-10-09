"""
build_subformulas_buddy.py

Builds MIST input data from MSBuddy formula assignments for spectra
not covered by manual annotations (Table S1/S2 from Tinte et al.).
Assigns subformulas using mist_form.assign_subforms.

Usage:
    python scripts/build_subformulas_buddy.py \
        --buddy_tsv data/casestudy_bio/pos/buddy_output/buddy_results.tsv/msbuddy_result_summary.tsv \
        --mgf data/casestudy_bio/pos/GnpsMgf_0_20215191223.mgf \
        --gt_ids_tsv data/casestudy_bio/pos/manual_annotations/matched_annotations.tsv \
        --out_dir data/casestudy_bio/mist_pos_buddy \
        --adduct '[M+H]+'
"""
import argparse
import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.mist_form import assign_subforms


def parse_args():
    parser = argparse.ArgumentParser(
        description='Build MIST data from MSBuddy formula assignments.')
    parser.add_argument('--buddy_tsv',
        default='data/casestudy_bio/pos/buddy_output/buddy_results.tsv/msbuddy_result_summary.tsv',
        help='Path to MSBuddy result summary TSV')
    parser.add_argument('--mgf',
        default='data/casestudy_bio/pos/GnpsMgf_0_20215191223.mgf',
        help='Path to MGF file')
    parser.add_argument('--gt_ids_tsv',
        default='data/casestudy_bio/pos/manual_annotations/matched_annotations.tsv',
        help='Matched annotations TSV — scan IDs to exclude (already in manual set)')
    parser.add_argument('--out_dir',
        default='data/casestudy_bio/mist_pos_buddy',
        help='Output directory for MIST data')
    parser.add_argument('--adduct', default='[M+H]+',
        help='Adduct type (default: [M+H]+)')
    return parser.parse_args()


def main(args):
    adduct = args.adduct.replace(' ', '')

    os.makedirs(f'{args.out_dir}/spec_files', exist_ok=True)
    os.makedirs(f'{args.out_dir}/subformulae/default_subformulae', exist_ok=True)

    buddy = pd.read_csv(args.buddy_tsv, sep='\t')
    buddy = buddy[buddy['formula_rank_1'].notna() & (buddy['formula_rank_1'] != 'NA')]
    gt_ids = set(pd.read_csv(args.gt_ids_tsv, sep='\t')['Alignment ID'].astype(str))
    buddy['identifier'] = buddy['identifier'].astype(str)
    buddy = buddy[~buddy['identifier'].isin(gt_ids)].reset_index(drop=True)
    print(f'Novel BUDDY spectra: {len(buddy)}')

    print('Parsing MGF...')
    spectra = {}
    current = {}; peaks = []; in_ions = False
    with open(args.mgf) as f:
        for line in f:
            line = line.strip()
            if line == 'BEGIN IONS':
                current = {}; peaks = []; in_ions = True
            elif line == 'END IONS':
                if 'scan' in current and peaks:
                    current['peaks'] = np.array(peaks)
                    spectra[current['scan']] = current
                in_ions = False
            elif in_ions:
                if line.startswith('SCANS='):
                    current['scan'] = int(line.split('=')[1])
                elif line.startswith('PEPMASS='):
                    current['pepmass'] = float(line.split('=')[1])
                elif line and line[0].isdigit():
                    parts = line.split()
                    if len(parts) == 2:
                        peaks.append([float(parts[0]), float(parts[1])])
    print(f'  {len(spectra)} spectra loaded')

    labels_rows = []; split_rows = []
    n_no_match = n_empty = n_error = 0

    for _, row in tqdm(buddy.iterrows(), total=len(buddy)):
        scan_id = int(row['identifier'])
        spec_name = str(scan_id)
        formula = str(row['formula_rank_1']).strip()
        if scan_id not in spectra:
            n_no_match += 1; continue
        spec = spectra[scan_id]
        peaks_arr = spec['peaks'].copy()
        try:
            result = assign_subforms(formula, peaks_arr, adduct)
            if result['output_tbl'] is None:
                n_empty += 1; continue
            if len(peaks_arr) > 0:
                peaks_arr[:, 1] = peaks_arr[:, 1] / peaks_arr[:, 1].max()
            ion_mass = spec['pepmass']
            ms_lines = [
                f'>compound {spec_name}', f'>formula {formula}',
                f'>parentmass {ion_mass}', f'>ionization {adduct}',
                f'>InChi None', f'>InChiKey None',
                f'#smiles placeholder_{spec_name}', f'#instrumentation Unknown',
                f'#_FILE {spec_name}', f'', f'>ms2peaks',
            ]
            for mz, inten in peaks_arr:
                ms_lines.append(f'{mz} {inten}')
            with open(f'{args.out_dir}/spec_files/{spec_name}.ms', 'w') as f:
                f.write('\n'.join(ms_lines))
            subform_data = result['output_tbl']
            subform_data['cand_form'] = formula
            subform_data['cand_ion'] = adduct
            with open(f'{args.out_dir}/subformulae/default_subformulae/{spec_name}.json', 'w') as f:
                json.dump({'output_tbl': subform_data}, f)
            labels_rows.append({'dataset': 'CaseStudy', 'spec': spec_name,
                'ionization': adduct, 'formula': formula,
                'smiles': 'C', 'inchikey': 'UNKNOWN', 'instrument': 'Unknown'})
            split_rows.append({'name': spec_name, 'split': 'test'})
        except Exception as e:
            n_error += 1

    pd.DataFrame(labels_rows).to_csv(f'{args.out_dir}/labels.tsv', sep='\t', index=False)
    pd.DataFrame(split_rows).to_csv(f'{args.out_dir}/split.tsv', sep='\t', index=False)
    print(f'\nDone. Written: {len(labels_rows)}, No MGF: {n_no_match}, '
          f'Empty: {n_empty}, Errors: {n_error}')


if __name__ == '__main__':
    main(parse_args())
