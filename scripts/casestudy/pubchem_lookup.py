"""
pubchem_lookup.py

Looks up InChIKeys for all annotated compounds via PubChem PUG REST API,
then retrieves their ClassyFire classifications via the ClassyFire API.
Saves results to data/casestudy/pos/manual_annotations/compound_classyfire.tsv
"""

import pandas as pd
import requests
import time
import argparse
import json
import os

def pubchem_name_to_inchikey(name):
    """Look up InChIKey from compound name via PubChem."""
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{requests.utils.quote(name)}/property/InChIKey,InChI,MolecularFormula/JSON"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            props = data['PropertyTable']['Properties'][0]
            return props.get('InChIKey'), props.get('MolecularFormula')
        else:
            return None, None
    except Exception as e:
        return None, None

def classyfire_lookup(inchikey):
    """Get ClassyFire classification for an InChIKey."""
    url = f"https://classyfire.wishartlab.com/entities/{inchikey}.json"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            kingdom = data.get('kingdom', {})
            superclass = data.get('superclass', {})
            cls = data.get('class', {})
            subclass = data.get('subclass', {})
            direct_parent = data.get('direct_parent', {})
            ancestors = [a.get('name') for a in data.get('ancestors', [])]
            return {
                'kingdom': kingdom.get('name') if kingdom else None,
                'superclass': superclass.get('name') if superclass else None,
                'class': cls.get('name') if cls else None,
                'subclass': subclass.get('name') if subclass else None,
                'direct_parent': direct_parent.get('name') if direct_parent else None,
                'ancestors': '|'.join(ancestors) if ancestors else None,
            }
        else:
            return None
    except Exception as e:
        return None

def main(args):
    ann = pd.read_csv(args.annotations_tsv, sep='\t')
    ann = ann[ann['classyfire'] != 'Organic compounds']

    # Get unique annotation names
    unique = ann[['annotation', 'formula', 'classyfire']].drop_duplicates('annotation')
    print(f'Unique compounds to look up: {len(unique)}')

    out_path = args.out_tsv
    results = []

    for _, row in unique.iterrows():
        name = row['annotation']
        formula = row['formula']
        tinte_class = row['classyfire']

        # Clean name for lookup
        lookup_name = name.replace('_', ' ').replace('_acid', ' acid')

        print(f'Looking up: {lookup_name}', end=' ... ')

        inchikey, pubchem_formula = pubchem_name_to_inchikey(lookup_name)
        time.sleep(0.2)  # rate limit

        cf = None
        if inchikey:
            cf = classyfire_lookup(inchikey)
            time.sleep(0.3)

        results.append({
            'annotation': name,
            'formula': formula,
            'tinte_class': tinte_class,
            'inchikey': inchikey,
            'pubchem_formula': pubchem_formula,
            'cf_kingdom': cf['kingdom'] if cf else None,
            'cf_superclass': cf['superclass'] if cf else None,
            'cf_class': cf['class'] if cf else None,
            'cf_subclass': cf['subclass'] if cf else None,
            'cf_direct_parent': cf['direct_parent'] if cf else None,
            'cf_ancestors': cf['ancestors'] if cf else None,
        })

        status = f"InChIKey={inchikey}, class={cf['class'] if cf else 'N/A'}" if inchikey else 'NOT FOUND'
        print(status)

    df = pd.DataFrame(results)
    df.to_csv(out_path, sep='\t', index=False)
    print(f'\nSaved to {out_path}')
    print(f'Found InChIKey: {df["inchikey"].notna().sum()}/{len(df)}')
    print(f'Found ClassyFire: {df["cf_class"].notna().sum()}/{len(df)}')

def parse_args():
    parser = argparse.ArgumentParser(
        description='PubChem + ClassyFire lookup for annotated compounds.')
    parser.add_argument('--annotations_tsv', required=True,
        help='matched_annotations.tsv from casestudy_match_annotations.py')
    parser.add_argument('--out_tsv', required=True,
        help='Output path for compound_classyfire.tsv')
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
