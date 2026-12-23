"""
match_annotations.py

Matches Tinte et al. (2022) positive-mode metabolite annotations to scan IDs:
- Table S1: uses authoritative scan IDs directly from Tinte's GNPS job
  (task=3acba582a78a40dd8618d9cfc1c0ea16), with compound metadata mapped manually
- Table S2: uses m/z + RT matching (+-10 ppm, +-0.3 min) against GNPS feature table

Then generates subformula JSONs using known molecular formulas, bypassing SIRIUS.

Usage:
    python scripts/match_annotations.py \
        --gnps_table data/casestudy_bio/pos/GnpsTable_0_20215191223.txt \
        --mgf data/casestudy_bio/pos/GnpsMgf_0_20215191223.mgf \
        --output_dir data/casestudy_bio/pos/manual_annotations \
        --ppm_tol 10.0 \
        --rt_tol 0.3 \
        --adduct '[M+H]+'
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.mist_subformulae import assign_subforms

S1_SCANS = [
    (76,   '4-aminobutanoate',                'C4H9NO2',    'Carboxylic acids and derivatives'),
    (162,  'Phenethylamine',                  'C8H11N',     'Benzene and substituted derivatives'),
    (204,  '4-hydroxyproline',                'C5H9NO3',    'Carboxylic acids and derivatives'),
    (240,  'Adenine',                         'C5H5N5',     'Carboxylic acids and derivatives'),
    (278,  '1-Naphthol',                      'C10H8O',     'Organic compounds'),
    (279,  '2-Naphthol',                      'C10H8O',     'Organic compounds'),
    (281,  '1-Naphthol',                      'C10H8O',     'Organic compounds'),
    (298,  '5,6-Dimethylbenzimidazole',       'C9H10N2',    'Carboxylic acids and derivatives'),
    (299,  '5,6-Dimethylbenzimidazole',       'C9H10N2',    'Carboxylic acids and derivatives'),
    (300,  '5,6-Dimethylbenzimidazole',       'C9H10N2',    'Carboxylic acids and derivatives'),
    (301,  '5,6-Dimethylbenzimidazole',       'C9H10N2',    'Carboxylic acids and derivatives'),
    (303,  'p-Coumaraldehyde',                'C9H8O2',     'Cinnamaldehydes'),
    (323,  'Compound_149',                    'C6H8O4',     'Phenols'),
    (415,  'Rosmarinic_acid_fragment',        'C9H8O2',     'Carboxylic acids and derivatives'),
    (418,  'Rosmarinic_acid_fragment',        'C9H8O2',     'Carboxylic acids and derivatives'),
    (419,  'Rosmarinic_acid_fragment',        'C9H8O2',     'Carboxylic acids and derivatives'),
    (420,  '5-Methyl-2-benzofuran-1,3-dione', 'C9H6O3',    'Carboxylic acids and derivatives'),
    (464,  '4-Coumaric_acid',                 'C9H8O3',     'Carboxylic acids and derivatives'),
    (537,  'Ferulic_acid',                    'C10H10O4',   'Carboxylic acids and derivatives'),
    (561,  'Caffeic_acid',                    'C9H8O4',     'Carboxylic acids and derivatives'),
    (562,  'Caffeic_acid',                    'C9H8O4',     'Carboxylic acids and derivatives'),
    (564,  'Caffeic_acid',                    'C9H8O4',     'Carboxylic acids and derivatives'),
    (580,  '3-Methyldiphenylamine',           'C13H13N',    'Carboxylic acids and derivatives'),
    (647,  'MDMA',                            'C11H15NO2',  'Carboxylic acids and derivatives'),
    (669,  'Isoferulic_acid',                 'C10H10O4',   'Carboxylic acids and derivatives'),
    (670,  'Isoferulic_acid',                 'C10H10O4',   'Carboxylic acids and derivatives'),
    (859,  '3-Nitro-L-tyrosine',              'C9H10N2O5',  'Carboxylic acids and derivatives'),
    (1100, 'Pinolenic_acid',                  'C18H30O2',   'Lipids'),
    (1103, 'Pinolenic_acid',                  'C18H30O2',   'Lipids'),
    (1239, 'Oleamide',                        'C18H35NO',   'Lipids'),
    (1240, 'Sphingosine',                     'C18H37NO2',  'Lipids'),
    (1279, 'Luteolin',                        'C15H10O6',   'Flavones'),
    (1281, 'Luteolin',                        'C15H10O6',   'Flavones'),
    (1327, '9-HOTrE',                         'C18H30O3',   'Fatty Acyls'),
    (1361, 'Mosloflavone',                    'C16H12O5',   'Carboxylic acids and derivatives'),
    (1385, 'Quercetin',                       'C15H10O7',   'Carboxylic acids and derivatives'),
    (1451, '4,4-Methylenebis',                'C21H28N2',   'Lipids'),
    (1453, '4,4-Methylenebis',                'C21H28N2',   'Lipids'),
    (1573, 'Skimmin',                         'C15H16O8',   'Carboxylic acids and derivatives'),
    (1614, 'Compound_330',                    'C15H22O8',   'Cinnamic acids and derivatives'),
    (1618, '3,6-Dimethoxyapigenin',           'C17H14O6',   'Phenols'),
    (1620, '3,6-Dimethoxyapigenin',           'C17H14O6',   'Phenols'),
    (1697, '5,12-DiHETE',                     'C20H32O4',   'Lipids'),
    (1720, 'Chlorogenic_acid',                'C16H18O9',   'Carboxylic acids and derivatives'),
    (1722, 'Chlorogenic_acid',                'C16H18O9',   'Carboxylic acids and derivatives'),
    (1751, '3-p-Coumaroylquinic_acid',        'C16H18O8',   'Carboxylic acids and derivatives'),
    (1753, '3-p-Coumaroylquinic_acid',        'C16H18O8',   'Carboxylic acids and derivatives'),
    (1898, 'Monolinolenin',                   'C21H36O4',   'Lipids'),
    (1900, 'Monolinolenin',                   'C21H36O4',   'Lipids'),
    (1901, 'Monolinolenin',                   'C21H36O4',   'Lipids'),
    (1902, 'Monolinolenin',                   'C21H36O4',   'Lipids'),
    (1911, 'Caffeoylquinic_acid',             'C16H18O9',   'Carboxylic acids and derivatives'),
    (1912, 'Caffeoylquinic_acid',             'C16H18O9',   'Carboxylic acids and derivatives'),
    (1913, 'Caffeoylquinic_acid',             'C16H18O9',   'Carboxylic acids and derivatives'),
    (1976, 'Rosmarinic_acid',                 'C18H16O8',   'Carboxylic acids and derivatives'),
    (2048, '4-O-Feruloylquinic_acid',         'C17H20O9',   'Carboxylic acids and derivatives'),
    (2085, 'Chlorogenic_acid_2',              'C16H18O9',   'Carboxylic acids and derivatives'),
    (2086, 'Chlorogenic_acid_2',              'C16H18O9',   'Carboxylic acids and derivatives'),
    (2171, 'Glucopyranoside',                 'C16H22O9',   'Benzene and substituted derivatives'),
    (2172, 'Glucopyranoside',                 'C16H22O9',   'Benzene and substituted derivatives'),
    (2594, 'Isovitexin',                      'C21H20O10',  'Flavonoids'),
    (2782, 'Isoorientin',                     'C21H20O11',  'Flavonoids'),
    (2784, 'Isoorientin',                     'C21H20O11',  'Flavonoids'),
    (2786, 'Luteolin-6-C-glucoside',          'C21H20O11',  'Flavonoids'),
    (3161, '3,5-Dicaffeoylquinic_acid',       'C25H24O12',  'Carboxylic acids and derivatives'),
    (3782, 'Flavone_C-Hex-dHex',             'C27H30O14',  'Flavonoid glycosides'),
    (3783, 'Flavone_C-Hex-dHex',             'C27H30O14',  'Flavonoid glycosides'),
]

S2_ANNOTATIONS = [
    (132.107, 'Isoleucine',             'C6H13NO2',   'Carboxylic acids and derivatives', 1.37),
    (166.089, 'Phenylalanine',          'C9H11NO2',   'Carboxylic acids and derivatives', 1.90),
    (205.100, 'Tryptophan',             'C11H12N2O2', 'Carboxylic acids and derivatives', 2.84),
    (163.045, 'Umbelliferone',          'C9H6O3',     'Coumarins and derivatives',        3.23),
    (147.044, 'Coumarin',               'C9H6O2',     'Coumarins and derivatives',        4.02),
    (177.057, 'Ascorbic_acid',          'C6H8O6',     'Carboxylic acids and derivatives', 4.32),
    (212.060, 'DIMBOA',                 'C9H11NO5',   'Benzene and substituted derivatives', 4.43),
    (209.158, 'Dimethoxycinnamic_acid', 'C11H12O4',   'Carboxylic acids and derivatives', 5.26),
    (594.188, 'Kaempferol-3-rutinoside','C27H30O15',  'Flavonoids',                       7.11),
]


def parse_mgf(mgf_path):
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
    return spectra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gnps_table', default='data/casestudy_bio/pos/GnpsTable_0_20215191223.txt')
    parser.add_argument('--mgf', default='data/casestudy_bio/pos/GnpsMgf_0_20215191223.mgf')
    parser.add_argument('--output_dir', default='data/casestudy_bio/pos/manual_annotations')
    parser.add_argument('--ppm_tol', type=float, default=10.0)
    parser.add_argument('--rt_tol', type=float, default=0.3)
    parser.add_argument('--adduct', default='[M+H]+')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    subformula_dir = os.path.join(args.output_dir, 'subformulas')
    os.makedirs(subformula_dir, exist_ok=True)

    print('Loading GNPS feature table...')
    gnps = pd.read_csv(args.gnps_table, sep='\t', header=3)
    gnps = gnps[['Alignment ID', 'Average Rt(min)', 'Average Mz']].dropna()
    gnps['Alignment ID'] = gnps['Alignment ID'].astype(int)
    print(f'  {len(gnps)} features loaded')

    print('Parsing MGF...')
    spectra = parse_mgf(args.mgf)
    print(f'  {len(spectra)} spectra loaded')

    matched = []
    seen_pairs = set()

    print(f'Processing {len(S1_SCANS)} S1 entries (direct scan IDs from GNPS job)...')
    for scan_id, name, formula, classyfire in S1_SCANS:
        if (scan_id, name) in seen_pairs:
            continue
        seen_pairs.add((scan_id, name))
        gnps_row = gnps[gnps['Alignment ID'] == scan_id]
        rt = gnps_row['Average Rt(min)'].values[0] if len(gnps_row) > 0 else np.nan
        mz = gnps_row['Average Mz'].values[0] if len(gnps_row) > 0 else np.nan
        matched.append({
            'Alignment ID': scan_id,
            'Average Mz': mz,
            'Average Rt(min)': rt,
            'annotation': name,
            'formula': formula,
            'classyfire': classyfire,
            'source': 'S1_gnps',
            'query_mz': np.nan,
            'query_rt': np.nan,
            'ppm_error': np.nan,
        })

    print(f'Processing {len(S2_ANNOTATIONS)} S2 entries (m/z + RT matching)...')
    for mz, name, formula, classyfire, rt in S2_ANNOTATIONS:
        diffs = np.abs(gnps['Average Mz'] - mz)
        ppm = diffs / mz * 1e6
        hits = gnps[ppm < args.ppm_tol].copy()
        hits = hits[np.abs(hits['Average Rt(min)'] - rt) <= args.rt_tol]
        hits = hits.assign(
            ppm_error=ppm[hits.index],
            annotation=name,
            formula=formula,
            classyfire=classyfire,
            source='S2_mz_rt',
            query_mz=mz,
            query_rt=rt,
        )
        for _, row in hits.iterrows():
            aid = int(row['Alignment ID'])
            if (aid, name) not in seen_pairs:
                seen_pairs.add((aid, name))
                matched.append(row.to_dict())

    matched_df = pd.DataFrame(matched)
    print(f'  Total unique features matched: {len(matched_df)}')
    print(f'  S1 (GNPS direct): {(matched_df["source"] == "S1_gnps").sum()}')
    print(f'  S2 (m/z+RT):      {(matched_df["source"] == "S2_mz_rt").sum()}')

    ann_path = os.path.join(args.output_dir, 'matched_annotations.tsv')
    matched_df.to_csv(ann_path, sep='\t', index=False)
    print(f'  Saved to {ann_path}')

    print('Generating subformula JSONs...')
    n_success = n_no_match = n_empty = n_error = 0
    adduct = args.adduct.replace(' ', '')

    for _, row in tqdm(matched_df.iterrows(), total=len(matched_df)):
        scan_id = int(row['Alignment ID'])
        formula = row['formula']

        if scan_id not in spectra:
            n_no_match += 1
            continue

        spec = spectra[scan_id]
        peaks = spec['peaks']

        try:
            result = assign_subforms(formula, peaks, adduct, precursor_mz=spec['pepmass'])
            if result['output_tbl'] is not None:
                out_path = os.path.join(subformula_dir, f'{scan_id}.json')
                with open(out_path, 'w') as f:
                    json.dump({'output_tbl': result['output_tbl']}, f)
                n_success += 1
            else:
                n_empty += 1
        except Exception as e:
            n_error += 1
            print(f'  Error scan {scan_id} ({formula} {adduct}): {e}')

    print(f'\nDone.')
    print(f'  Success:      {n_success}')
    print(f'  No MGF match: {n_no_match}')
    print(f'  Empty:        {n_empty}')
    print(f'  Errors:       {n_error}')
    print(f'  Subformula JSONs written to: {subformula_dir}/')


if __name__ == '__main__':
    main()
