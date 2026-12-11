"""Candidate inputs for the oracle FP-to-class model: identifier/smiles/fold TSV and 4096-bit radius-2 Morgan
fingerprints (same call as scripts/data_build/generate_fp_for_msg_test.py), keyed by identifier."""
import pickle
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

smiles = [l.strip() for l in open('data/oracle_cands/smiles.txt') if l.strip()]
fps, rows, bad = {}, [], []
for i, s in enumerate(smiles):
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        bad.append(s)
        continue
    ident = f'CAND{i:06d}'
    fps[ident] = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=4096), dtype=np.float32)
    rows.append((ident, s, 'test'))
pd.DataFrame(rows, columns=['identifier', 'smiles', 'fold']).to_csv('data/oracle_cands/cands.tsv', sep='\t', index=False)
with open('data/oracle_cands/cands_fp.pkl', 'wb') as f:
    pickle.dump(fps, f)
print(f'{len(smiles)} SMILES, {len(fps)} fingerprinted, {len(bad)} failed to parse')
