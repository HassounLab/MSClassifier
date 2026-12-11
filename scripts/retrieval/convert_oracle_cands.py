"""Write oracle FP-to-class candidate predictions in the GCN candidate preds.tsv layout (same header and column order)."""
import pickle
import numpy as np
import pandas as pd

d = 'results/20261130_oracle_hmcnf_s1_cands_eval'
p = pickle.load(open(f'{d}/preds.pkl', 'rb'))
idcol = next((c for c in ('spec_id', 'identifier') if c in p.columns), None)
ids = (p[idcol] if idcol else pd.Series(p.index, index=p.index)).astype(str)

c = pd.read_csv('data/oracle_cands/cands.tsv', sep='\t')
id2smi = dict(zip(c['identifier'].astype(str), c['smiles']))
assert ids.isin(list(id2smi)).all() and len(ids) == len(id2smi), (len(ids), len(id2smi))

header = open('results/20260826_gcn_cands_eval/preds.tsv').readline().rstrip('\n').split('\t')
assert header.count('smiles') == 1
cls_cols = [h for h in header if h != 'smiles']
missing = [h for h in cls_cols if h not in p.columns]
print(f'oracle preds: {len(p)} candidates; GCN layout: {len(cls_cols)} class columns, {len(missing)} not in oracle preds')
if missing:
    print('  missing (filled with -1):', missing[:25])

cols = {}
for h in header:
    if h == 'smiles':
        cols[h] = ids.map(id2smi).values
    elif h in p.columns:
        cols[h] = p[h].astype(float).values
    else:
        cols[h] = np.full(len(p), -1.0)
pd.DataFrame(cols, columns=header).to_csv(f'{d}/preds.tsv', sep='\t', index=False)
print(f'wrote {d}/preds.tsv')
