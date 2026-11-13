import pickle
import numpy as np
import pandas as pd
GNN_THR = 0.487
Q = 'MassSpecGymID0331356'
with open('results/jestr/formula_reg.pkl', 'rb') as f:
    reg = {r[1]: r for r in pickle.load(f)}
true_smi, ranked = reg[Q][0], list(reg[Q][4])
need = set(ranked)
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
ret = pd.read_csv('results/retrieval_per_spectrum_and_mist_hmcnf_s2.tsv', sep='\t').set_index('spec_id')
cq = sorted(str(ret.loc[Q, 'pred_classes']).split('|'))
ubq = set.intersection(*[gcn[s] for s in ranked])
print(f'{Q}: {len(ranked)} candidates, true molecule at JESTR rank {ranked.index(true_smi) + 1}')
print('Predicted: ' + ' | '.join(f'c{i + 1} = {c}' for i, c in enumerate(cq)))
print('Shared by all candidates (ignored by filter): ' + ' | '.join(sorted(ubq)))
for i, s in enumerate(ranked[:6], 1):
    labs = gcn[s]
    has = [f'c{j + 1}' for j, c in enumerate(cq) if c in labs]
    miss = [f'c{j + 1}' for j, c in enumerate(cq) if c not in labs]
    print(f'\nRank {i}{" (TRUE)" if s == true_smi else ""}: {"KEPT" if not miss else "REMOVED"}')
    print(f'  has: {", ".join(has) or "-"}   missing: {", ".join(miss) or "-"}')
    print(f'  other GCN classes: {", ".join(sorted(labs - set(cq) - ubq)) or "-"}')
