import pickle, os, zipfile
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
GNN_THR = 0.487
Q = 'MassSpecGymID0331356'
OUT = 'results/retrieval_structures_panel_c'
os.makedirs(OUT, exist_ok=True)
with open('results/jestr/formula_reg.pkl', 'rb') as f:
    reg = {r[1]: r for r in pickle.load(f)}
true_smi, ranked = reg[Q][0], list(reg[Q][4])
need = set(ranked) | {true_smi}
gcn = {}
with open('results/20260826_gcn_cands_eval/preds.tsv') as f:
    cn = f.readline().rstrip('\n').split('\t')[:-1]
    for line in f:
        parts = line.rstrip('\n').split('\t')
        if parts[-1] in need:
            v = np.array(parts[:-1], dtype=float)
            gcn[parts[-1]] = set(cn[j] for j in np.where(v > GNN_THR)[0])
            if len(gcn) == len(need):
                break
for tsv in ['results/retrieval_per_spectrum_and_mist_hmcnf_s1.tsv', 'results/retrieval_per_spectrum_and_mist_hmcnf_s2.tsv']:
    ret = pd.read_csv(tsv, sep='\t').set_index('spec_id')
    cq = set(str(ret.loc[Q, 'pred_classes']).split('|'))
    print(f'\n######## {tsv}\nCq ({len(cq)}): {" | ".join(sorted(cq))}')
    for i, s in enumerate(ranked, 1):
        tag = ' TRUE' if s == true_smi else ''
        print(f'  JESTR rank {i}{tag}: kept={cq <= gcn[s]} | missing predicted: {sorted(cq - gcn[s]) or "none"} | SMILES {s}')
paths = []
for i, s in enumerate(ranked, 1):
    mol = Chem.MolFromSmiles(s)
    if mol:
        p = os.path.join(OUT, f'rank{i:02d}{"_true" if s == true_smi else ""}.png')
        Draw.MolToFile(mol, p, size=(400, 300))
        paths.append(p)
with zipfile.ZipFile('results/retrieval_structures_panel_c.zip', 'w') as z:
    for p in paths:
        z.write(p, os.path.basename(p))
print(f'\nZip: results/retrieval_structures_panel_c.zip ({len(paths)} files)')
