import pickle
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

# Load the dedup pkl to get the exact identifier set
with open('data/msgym/mist_msg_fp_preds_dedup.pkl', 'rb') as f:
    mist_dedup = pickle.load(f)

dedup_identifiers = set(mist_dedup.keys())
del mist_dedup  # free memory

# Build identifier -> smiles for dedup identifiers only
identifier_to_smiles = {}
with open('data/msgym/MassSpecGym.tsv', 'r') as f:
    header = f.readline().strip().split('\t')
    id_idx = header.index('identifier')
    smiles_idx = header.index('smiles')
    fold_idx = header.index('fold')

    for line in f:
        cols = line.strip().split('\t')
        if cols[id_idx] in dedup_identifiers:
            identifier_to_smiles[cols[id_idx]] = cols[smiles_idx]

print(f'Identifiers to process: {len(identifier_to_smiles)}')

# Compute RDKit Morgan fingerprints
perfect_fps = {}
skipped = 0

for identifier, smiles in identifier_to_smiles.items():
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        skipped += 1
        continue
    fp = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=4096), dtype=np.float32)
    perfect_fps[identifier] = fp

print(f'Computed: {len(perfect_fps)}, skipped: {skipped}')

with open('data/msgym/dedup_train_set_perfect_fp.pkl', 'wb') as f:
    pickle.dump(perfect_fps, f)

