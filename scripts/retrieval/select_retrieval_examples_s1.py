import pickle, numpy as np, pandas as pd, os, zipfile
from rdkit import Chem
from rdkit.Chem import Draw

GNN_THR   = 0.487
MODEL_THR = 0.456
OUT_DIR   = 'results/retrieval_structures_mist_hmcnf_s1'
os.makedirs(OUT_DIR, exist_ok=True)

ret = pd.read_csv('results/retrieval_per_spectrum_and_mist_hmcnf_s1.tsv', sep='\t').set_index('spec_id')
with open('results/jestr/formula_reg.pkl', 'rb') as f:
    formula_reg = pickle.load(f)
reg = {row[1]: row for row in formula_reg}
gym_df = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t')
smi_to_ik = dict(zip(gym_df['smiles'], gym_df['inchikey']))

ex1_rows = ret[(ret['jestr_rank']==1) & (ret['and_rank']==1) &
               (ret['n_cands_after'] > 1) & (ret['n_cands_after'] < ret['n_cands_before'])]
ex2_rows = ret[(ret['and_rank']==1) & (ret['jestr_rank'] > 1)].copy()
ex2_rows['improvement'] = ex2_rows['jestr_rank'] - ex2_rows['and_rank']
ex2_rows = ex2_rows.sort_values('improvement', ascending=False)
ex3_rows = ret[(ret['jestr_rank']==1) & (ret['and_rank']==0)]

print(f"Ex1 candidates: {len(ex1_rows)}")
print(f"Ex2 candidates: {len(ex2_rows)}")
print(f"Ex3 candidates: {len(ex3_rows)}")

examples_to_try = {
    'ex1': ex1_rows.head(200).index.tolist(),
    'ex2': ex2_rows.head(50).index.tolist(),
    'ex3': ex3_rows.head(50).index.tolist(),
}

all_smiles_needed = set()
for grp, ids in examples_to_try.items():
    for qid in ids:
        if qid not in reg: continue
        true_smi, _, _, _, ranked_smi, _ = reg[qid]
        all_smiles_needed.add(true_smi)
        for s in ranked_smi:
            if s != true_smi:
                all_smiles_needed.add(s)

print(f"\nFetching GCN labels for {len(all_smiles_needed)} SMILES...")
gcn_labels = {}
with open('results/20260826_gcn_cands_eval/preds.tsv') as f:
    header = f.readline().strip().split('\t')
    class_names = header[:-1]
    for line in f:
        if len(gcn_labels) == len(all_smiles_needed):
            break
        smi = line.strip().split('\t')[-1]
        if smi not in all_smiles_needed:
            continue
        vals = np.array([float(x) for x in line.strip().split('\t')[:-1]])
        gcn_labels[smi] = set(class_names[j] for j, v in enumerate(vals) if v > GNN_THR)
print(f"Found GCN labels for {len(gcn_labels)}/{len(all_smiles_needed)}\n")

def find_example(qid, require_true_pass, require_all_decoys_fail):
    if qid not in reg:
        return False, None
    true_smi, _, _, _, ranked_smi, _ = reg[qid]
    tsv_row = ret.loc[qid]
    cq = set(tsv_row['pred_classes'].split('|'))
    if true_smi not in gcn_labels:
        return False, None
    true_passes = gcn_labels[true_smi] <= cq
    if true_passes != require_true_pass:
        return False, None
    non_true = [s for s in ranked_smi if s != true_smi and s in gcn_labels]
    failing = [s for s in non_true if not (gcn_labels[s] <= cq)]
    if len(failing) < 3:
        return False, None
    decoys = failing[:3]
    return True, {
        'qid': qid,
        'true_smi': true_smi,
        'decoys': decoys,
        'cq': cq,
        'true_ik': tsv_row['true_inchikey'],
        'jestr_rank': int(tsv_row['jestr_rank']),
        'and_rank': int(tsv_row['and_rank']),
        'n_before': int(tsv_row['n_cands_before']),
        'n_after': int(tsv_row['n_cands_after']),
    }

selected = {}
for grp, qids in examples_to_try.items():
    want_true = (grp != 'ex3')
    for qid in qids:
        ok, info = find_example(qid, want_true, grp == 'ex2')
        if ok:
            selected[grp] = info
            break
    if grp not in selected:
        print(f"WARNING: could not verify {grp}")

for grp, info in selected.items():
    cq = info['cq']
    print(f"{'='*60}")
    print(f"{grp.upper()}: {info['qid']}  (true: {info['true_ik']})")
    print(f"  JESTR rank: {info['jestr_rank']}  AND rank: {info['and_rank']}")
    print(f"  Candidates: {info['n_before']} -> {info['n_after']}")
    print(f"  Cq ({len(cq)} classes): {' | '.join(sorted(cq))}")
    true_gcn = gcn_labels[info['true_smi']]
    extra = true_gcn - cq
    print(f"  True GCN ({len(true_gcn)} classes): {' | '.join(sorted(true_gcn))}")
    print(f"  True disqualifiers: {extra if extra else 'none — passes'}")
    for i, d in enumerate(info['decoys'], 1):
        extra_d = gcn_labels[d] - cq
        ik = smi_to_ik.get(d, 'NOT_IN_MSG')
        print(f"  Decoy {i} ({ik}): disqualifiers={extra_d}")
    print()

print("Generating structure PNGs...")
png_files = []
for grp, info in selected.items():
    all_cands = [(info['true_smi'], f'{grp}_true')] + \
                [(d, f'{grp}_decoy{i+1}') for i, d in enumerate(info['decoys'])]
    for smi, label in all_cands:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            path = os.path.join(OUT_DIR, f'{label}.png')
            Draw.MolToFile(mol, path, size=(400, 300))
            png_files.append(path)
            print(f"  OK  {label}")
        else:
            print(f"  FAIL {label}: could not parse SMILES")

zip_path = 'results/retrieval_structures_mist_hmcnf_s1.zip'
with zipfile.ZipFile(zip_path, 'w') as zf:
    for p in png_files:
        zf.write(p, os.path.basename(p))
print(f"\nZip written: {zip_path}  ({len(png_files)} files)")
