"""
build_subformulas_manual.py

Builds MIST input data from matched_annotations.tsv (manual annotations,
no SIRIUS). Scan IDs and formulas come directly from the annotations file.

Usage:
    python scripts/build_subformulas_manual.py \
        --mgf data/casestudy_bio/pos/GnpsMgf_0_20215191223.mgf \
        --subformula_dir data/casestudy_bio/pos/manual_annotations/subformulas \
        --annotations_tsv data/casestudy_bio/pos/manual_annotations/matched_annotations.tsv \
        --out_dir data/casestudy_bio/mist_pos_manual_annotations_v2 \
        --split_name test
"""
import argparse
import os
import json
import numpy as np
import pandas as pd


def build_mist_data(mgf_path, subformula_dir, annotations_tsv, out_dir, split_name='test'):
    os.makedirs(f'{out_dir}/spec_files', exist_ok=True)
    os.makedirs(f'{out_dir}/subformulae/default_subformulae', exist_ok=True)

    ann_df = pd.read_csv(annotations_tsv, sep='\t')
    ann_df = ann_df.rename(columns={'Alignment ID': 'scan_id'})
    ann_df['scan_id'] = ann_df['scan_id'].astype(int)
    print(f'  {len(ann_df)} annotations loaded')

    # Parse MGF
    spectra = {}
    current = {}
    peaks = []
    in_ions = False
    with open(mgf_path) as f:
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
                elif line.startswith('RTINMINUTES='):
                    current['rt'] = float(line.split('=')[1])
                elif line and line[0].isdigit():
                    parts = line.split()
                    if len(parts) == 2:
                        peaks.append([float(parts[0]), float(parts[1])])

    json_files = set(f.replace('.json', '') for f in os.listdir(subformula_dir) if f.endswith('.json'))

    labels_rows = []
    split_rows = []
    n_no_match = 0
    n_no_json = 0

    for _, row in ann_df.iterrows():
        scan_id = int(row['scan_id'])
        spec_name = str(scan_id)
        formula = row['formula']
        adduct = '[M+H]+'

        if scan_id not in spectra:
            n_no_match += 1
            continue
        if spec_name not in json_files:
            n_no_json += 1
            continue

        spec = spectra[scan_id]
        peaks_arr = spec['peaks'].copy()
        if len(peaks_arr) > 0:
            peaks_arr[:, 1] = peaks_arr[:, 1] / peaks_arr[:, 1].max()

        ion_mass = spec['pepmass']

        ms_lines = [
            f'>compound {spec_name}',
            f'>formula {formula}',
            f'>parentmass {ion_mass}',
            f'>ionization {adduct}',
            f'>InChi None',
            f'>InChiKey None',
            f'#smiles placeholder_{spec_name}',
            f'#instrumentation Unknown',
            f'#_FILE {spec_name}',
            f'',
            f'>ms2peaks',
        ]
        for mz, inten in peaks_arr:
            ms_lines.append(f'{mz} {inten}')

        with open(f'{out_dir}/spec_files/{spec_name}.ms', 'w') as f:
            f.write('\n'.join(ms_lines))

        with open(f'{subformula_dir}/{spec_name}.json') as f:
            subform_data = json.load(f)
        subform_data['cand_form'] = formula
        subform_data['cand_ion'] = adduct
        with open(f'{out_dir}/subformulae/default_subformulae/{spec_name}.json', 'w') as f:
            json.dump(subform_data, f)

        labels_rows.append({
            'dataset': 'CaseStudy',
            'spec': spec_name,
            'ionization': adduct,
            'formula': formula,
            'smiles': 'C',
            'inchikey': 'UNKNOWN',
            'instrument': 'Unknown'
        })
        split_rows.append({'name': spec_name, 'split': split_name})

    pd.DataFrame(labels_rows).to_csv(f'{out_dir}/labels.tsv', sep='\t', index=False)
    pd.DataFrame(split_rows).to_csv(f'{out_dir}/split.tsv', sep='\t', index=False)
    print(f'  Written {len(labels_rows)} spectra to {out_dir}')
    print(f'  No MGF match: {n_no_match}, No JSON: {n_no_json}')
    return len(labels_rows)


def parse_args():
    parser = argparse.ArgumentParser(description='Build MIST input data from manual annotations.')
    parser.add_argument('--mgf',
        default='data/casestudy_bio/pos/GnpsMgf_0_20215191223.mgf',
        help='Path to MGF file')
    parser.add_argument('--subformula_dir',
        default='data/casestudy_bio/pos/manual_annotations/subformulas',
        help='Directory containing subformula JSON files')
    parser.add_argument('--annotations_tsv',
        default='data/casestudy_bio/pos/manual_annotations/matched_annotations.tsv',
        help='Path to matched_annotations.tsv')
    parser.add_argument('--out_dir',
        default='data/casestudy_bio/mist_pos_manual_annotations_v2',
        help='Output directory for MIST data')
    parser.add_argument('--split_name', default='test',
        help='Split name to assign all spectra (default: test)')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    print('Building manual annotations MIST data...')
    build_mist_data(
        mgf_path=args.mgf,
        subformula_dir=args.subformula_dir,
        annotations_tsv=args.annotations_tsv,
        out_dir=args.out_dir,
        split_name=args.split_name,
    )
