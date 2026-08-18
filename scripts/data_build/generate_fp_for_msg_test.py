import pickle
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

perfect_fps = {}
skipped = 0

with open('data/msgym/MassSpecGym.tsv', 'r') as f:
    header = f.readline().strip().split('\t')
    id_idx = header.index('identifier')
    smiles_idx = header.index('smiles')
    fold_idx = header.index('fold')
    for line in f:
        cols = line.strip().split('\t')
        if cols[fold_idx] != 'test':
            continue
        mol = Chem.MolFromSmiles(cols[smiles_idx])
        if mol is None:
            skipped += 1
            continue
        fp = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=4096), dtype=np.float32)
        perfect_fps[cols[id_idx]] = fp

print(f'Computed: {len(perfect_fps)}, skipped: {skipped}')

with open('data/msgym/msg_test_perfect_fp.pkl', 'wb') as f:
    pickle.dump(perfect_fps, f)
