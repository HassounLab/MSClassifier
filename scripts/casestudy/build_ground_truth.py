"""
build_ground_truth.py

Resolves ClassyFire ancestor labels for each manually-annotated spectrum in
the Tinte et al. (2022) bio case study. Looks up ancestors via:
  1. canopus labels.pkl (InChIKey-based)
  2. MassSpecGym SMILES → classyfire.json
  3. manual overrides (manual_cf dict)

Usage:
    python scripts/build_ground_truth.py \
        --canopus_labels  data/canopus_filtered/labels.pkl \
        --classyfire_json data/classyfire/classyfire.json \
        --msgym_tsv       data/msgym/MassSpecGym.tsv \
        --pubchem_tsv     data/casestudy_bio/pos/manual_annotations/compound_classyfire.tsv \
        --annotations_tsv data/casestudy_bio/pos/manual_annotations/matched_annotations.tsv \
        --out_tsv         data/casestudy_bio/pos/manual_annotations/ground_truth_labels.tsv
"""
import argparse
import pickle
import json
import pandas as pd


# --- Module-level constants (not paths; never need to be CLI args) -----------

UNRESOLVABLE = {
    'Compound_330',
    'Flavone_C-Hex-dHex',
    '4,4-Methylenebis',
    'Dimethoxycinnamic_acid',
}

MANUAL_CF = {
    '3-Methyldiphenylamine': {
        'cf_ancestors': 'Benzene and substituted derivatives|Toluenes|Aminotoluenes',
        'source': 'classyfire.json',
    }
}


# ----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='Build ground-truth ClassyFire labels for bio case study.')
    parser.add_argument('--canopus_labels',
        default='data/canopus_filtered/labels.pkl',
        help='Pickle dict: InChIKey → list[ancestor_class]')
    parser.add_argument('--classyfire_json',
        default='data/classyfire/classyfire.json',
        help='ClassyFire JSON (SMILES → annotation dict)')
    parser.add_argument('--msgym_tsv',
        default='data/msgym/MassSpecGym.tsv',
        help='MassSpecGym TSV with inchikey and smiles columns')
    parser.add_argument('--pubchem_tsv',
        default='data/casestudy_bio/pos/manual_annotations/compound_classyfire.tsv',
        help='PubChem lookup TSV: annotation → inchikey')
    parser.add_argument('--annotations_tsv',
        default='data/casestudy_bio/pos/manual_annotations/matched_annotations.tsv',
        help='Matched annotations TSV (output of casestudy_match_annotations.py)')
    parser.add_argument('--out_tsv',
        default='data/casestudy_bio/pos/manual_annotations/ground_truth_labels.tsv',
        help='Output ground-truth labels TSV')
    return parser.parse_args()


def main(args):
    print('Loading resources...')
    with open(args.canopus_labels, 'rb') as f:
        canopus = pickle.load(f)

    with open(args.classyfire_json) as f:
        cf_json = json.load(f)

    msg = pd.read_csv(args.msgym_tsv, sep='\t')
    pubchem = pd.read_csv(args.pubchem_tsv, sep='\t')
    inchikey_map = dict(zip(pubchem['annotation'], pubchem['inchikey']))
    inchikey_map['1-Naphthol'] = 'UFWIBTONFRDIAS-UHFFFAOYSA-N'

    ann = pd.read_csv(args.annotations_tsv, sep='\t')
    ann['spec_id'] = ann['Alignment ID'].astype(str)

    def get_classyfire(annotation, inchikey):
        if not inchikey or isinstance(inchikey, float):
            return None
        if inchikey in canopus:
            return {'source': 'canopus', 'cf_ancestors': '|'.join(canopus[inchikey])}
        base = inchikey.split('-')[0]
        matches = [k for k in canopus.keys() if k.startswith(base)]
        if matches:
            return {'source': 'canopus_partial', 'cf_ancestors': '|'.join(canopus[matches[0]])}
        msg_matches = msg[msg['inchikey'].str.startswith(base)]
        if len(msg_matches):
            smiles = msg_matches.iloc[0]['smiles']
            if smiles in cf_json:
                data = cf_json[smiles]
                ancestors = data.get('Ancestors', [])
                return {
                    'source': 'classyfire.json',
                    'cf_ancestors': '|'.join(ancestors) if ancestors else None,
                }
        return None

    rows = []
    for _, row in ann.iterrows():
        name = row['annotation']
        spec_id = row['spec_id']
        tinte_class = row['classyfire']
        formula = row['formula']
        resolvable = name not in UNRESOLVABLE
        inchikey = inchikey_map.get(name)

        if name in MANUAL_CF:
            cf = dict(MANUAL_CF[name])
            cf['inchikey'] = inchikey
        elif not resolvable:
            cf = {'source': 'unresolvable', 'cf_ancestors': None, 'inchikey': inchikey}
        else:
            result = get_classyfire(name, inchikey)
            cf = result if result else {'source': 'not_found', 'cf_ancestors': None}
            cf['inchikey'] = inchikey

        rows.append({
            'spec_id':     spec_id,
            'annotation':  name,
            'formula':     formula,
            'tinte_class': tinte_class,
            'inchikey':    cf.get('inchikey'),
            'source':      cf.get('source'),
            'cf_ancestors':cf.get('cf_ancestors'),
            'resolvable':  resolvable,
        })

    df = pd.DataFrame(rows)
    df.to_csv(args.out_tsv, sep='\t', index=False)

    print(f'Total spectra:  {len(df)}')
    print(f'Resolvable:     {df["resolvable"].sum()}')
    print(f'Unresolvable:   {(~df["resolvable"]).sum()}')
    print(f'Has ancestors:  {df["cf_ancestors"].notna().sum()}')
    print(f'No ancestors:   {df["cf_ancestors"].isna().sum()}')
    print(f'Source breakdown:')
    print(df['source'].value_counts())
    print(f'Saved to {args.out_tsv}')


if __name__ == '__main__':
    main(parse_args())
