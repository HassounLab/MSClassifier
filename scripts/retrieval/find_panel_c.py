import pickle, json
import numpy as np
import pandas as pd
from src.notebook.eval import Evaluate
GNN_THR = 0.487
STAGES = {'s1': 'results/retrieval_per_spectrum_and_mist_hmcnf_s1.tsv', 's2': 'results/retrieval_per_spectrum_and_mist_hmcnf_s2.tsv'}
gym_df = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t')
with open('data/classyfire/classyfire.json') as f:
    ev = Evaluate(gym_df, json.load(f), 'ChemOnt_2_1.obo', class_tier=3)
with open('data/msgym/mces_split_spec.pkl', 'rb') as f:
    ev.init_split_data(pickle.load(f))
ev.init_canopus_data(pd.read_csv('results/msgym_canopus/canopus_probability_predictions.csv'),
                     pd.read_csv('results/msgym_canopus/canopus_label_predictions.csv'))
ev.setup()
ev.calculate_test_idx('everything')
_, gts, sids = ev.get_preds_gts('results/20261014_mist_hmcnf_s2_eval_superseded/preds.pkl', 'everything')
names = [ev.idx_to_class[i] for i in range(len(ev.idx_to_class))]
gt = {s: set(names[j] for j in np.where(gts[i] > 0.5)[0]) for i, s in enumerate(sids)}
with open('results/jestr/formula_reg.pkl', 'rb') as f:
    reg = {r[1]: r for r in pickle.load(f)}
tabs = {s: pd.read_csv(t, sep='\t').set_index('spec_id') for s, t in STAGES.items()}
pool = {}
for s, ret in tabs.items():
    c = ret[(ret.jestr_rank == 1) & (ret.and_rank == 0) & (ret.n_cands_after > 0) & (ret.n_cands_before >= 10)]
    pool[s] = c.sort_values('n_cands_before').head(200).index.tolist()
need = {reg['MassSpecGymID0207395'][0]} | set(reg['MassSpecGymID0207395'][4])
for s in pool:
    for q in pool[s]:
        need.add(reg[q][0]); need.update(list(reg[q][4]))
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
q = 'MassSpecGymID0207395'
print(f'#### {q} ground truth check')
for s in STAGES:
    cq = set(str(tabs[s].loc[q, 'pred_classes']).split('|'))
    miss = cq - gcn[reg[q][0]]
    print(f'  {s}: missing for true molecule {sorted(miss)} | of these in GROUND TRUTH (GCN error): {sorted(miss & gt[q])} | not in ground truth (MSClassifier error): {sorted(miss - gt[q])}')
for s in STAGES:
    print(f'\n#### {s}: clean failures (JESTR rank 1, true removed only by classes absent from its ground truth, other candidates survive)')
    shown = 0
    for q in pool[s]:
        true_smi, ranked = reg[q][0], list(reg[q][4])
        if true_smi not in gcn:
            continue
        cq = set(str(tabs[s].loc[q, 'pred_classes']).split('|'))
        miss = cq - gcn[true_smi]
        if not miss or (miss & gt.get(q, set())):
            continue
        kept = [x for x in ranked if x in gcn and cq <= gcn[x]]
        print(f'{q}: cands {len(ranked)} -> {len(kept)} | new rank-1 was JESTR rank {ranked.index(kept[0]) + 1} | wrong predicted classes: {sorted(miss)}')
        print(f'    Cq ({len(cq)}): {" | ".join(sorted(cq))}')
        shown += 1
        if shown == 10:
            break
