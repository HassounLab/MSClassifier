import pandas as pd
import numpy as np
import pickle
import json
import csv
import sys
import tqdm as tqdm_module

sys.path.insert(0, 'src')
from src.analysis.eval import Evaluate
from src.analysis.retrieval import Retrieval
from src.utils.eval import get_ontology_dict

GCN_VAL_PREDS_PATH   = 'results/20260826_gcn_val_eval/preds.pkl'
MODEL_VAL_PREDS_PATH = 'results/20261014_mist_hmcnf_s2_val_eval/preds.pkl'
TEST_PREDS_PATH = 'results/20261014_mist_hmcnf_s2_eval_superseded/preds.pkl'
OUTPUT_TSV = 'results/retrieval_per_spectrum_and_mist_hmcnf_s2.tsv'
SPLIT_TYPE           = 'everything'

print("Loading data...", flush=True)
gym_df = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t')
with open('data/classyfire/classyfire.json', 'r') as f:
    classyfire_data = json.load(f)

evaluator = Evaluate(gym_df, classyfire_data, 'ChemOnt_2_1.obo', class_tier=3)

with open('data/msgym/mces_split_spec.pkl', 'rb') as f:
    mces_split_spec = pickle.load(f)
evaluator.init_split_data(mces_split_spec)

canopus_prob_df = pd.read_csv('results/msgym_canopus/canopus_probability_predictions.csv')
canopus_pred_df = pd.read_csv('results/msgym_canopus/canopus_label_predictions.csv')
evaluator.init_canopus_data(canopus_prob_df, canopus_pred_df)

evaluator.setup()
evaluator.calculate_test_idx(SPLIT_TYPE)

ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict('ChemOnt_2_1.obo')
canopus_valid_classes = [f'CHEMONTID:{c.split(":")[1]}' for c in canopus_prob_df.columns if 'CHEMONT:' in c]
canopus_valid_classes = [ontology_dict_by_id[c]['name'] for c in canopus_valid_classes]
valid_canopus_idx = [evaluator.class_to_idx[c] for c in canopus_valid_classes if c in evaluator.class_to_idx]

valid_idx = np.zeros(len(evaluator.class_to_idx)).astype(bool)
valid_idx[valid_canopus_idx] = True

with open('data/msgym/cands_formula.json', 'r') as f:
    cand_dict = json.load(f)

with open('results/jestr/formula_reg.pkl', 'rb') as f:
    jestr_rank_raw = pickle.load(f)

# Exactly as evaluate_retrieval.py: {spec_id: [ranked candidate SMILES]}
jestr_dict = {row[1]: row[4] for row in jestr_rank_raw}
# Also build jestr rank lookup: {spec_id: precomputed rank of true candidate}
jestr_rank_lookup = {row[1]: int(row[3]) for row in jestr_rank_raw}

print("Loading GCN candidates...", flush=True)
retrieval = Retrieval(evaluator, valid_idx, gym_df, jestr_dict, cand_dict)
retrieval.obtain_gnn_prediction('results/20260826_gcn_cands_eval/preds.tsv')

print("Calibrating GCN threshold...", flush=True)
gcn_val_preds, gcn_val_gts, _ = evaluator.get_preds_gts(GCN_VAL_PREDS_PATH, 'everything')
retrieval.calc_gnn_thr(gcn_val_preds, gcn_val_gts)
print(f"GCN threshold: {retrieval.gnn_thr:.3f}", flush=True)

print("Loading model predictions...", flush=True)
model_preds, model_gts, ms_ids = evaluator.get_preds_gts(TEST_PREDS_PATH, SPLIT_TYPE)
model_preds = model_preds[:, retrieval.valid_idx]
msid_to_pred_rep = {ms_id: pred for ms_id, pred in zip(ms_ids, model_preds)}

val_preds, val_gts, _ = evaluator.get_preds_gts(MODEL_VAL_PREDS_PATH, 'everything')
val_preds = val_preds[:, retrieval.valid_idx]
val_gts   = val_gts[:,   retrieval.valid_idx]
model_thr = retrieval.get_model_thr(val_preds, val_gts)
print(f"Model threshold: {model_thr:.3f}", flush=True)

# Class names in valid_idx space (for logging predicted classes)
all_class_names = [name for name, idx in sorted(evaluator.class_to_idx.items(), key=lambda x: x[1])]
valid_class_names = [all_class_names[i] for i, keep in enumerate(retrieval.valid_idx) if keep]

smiles_to_ik = dict(zip(gym_df['smiles'].astype(str), gym_df['inchikey'].astype(str)))

print("Running per-spectrum AND filter...", flush=True)
test_idx_set = set(evaluator.test_idx[SPLIT_TYPE])

rows = []
for ms_id in tqdm_module.tqdm(retrieval.jestr_dict):
    if ms_id not in test_idx_set:
        continue

    tar_smile      = retrieval.msid_to_smile[ms_id]
    tar_ik         = smiles_to_ik.get(tar_smile, '')
    cand_list      = retrieval.jestr_dict[ms_id]
    jestr_rank     = jestr_rank_lookup.get(ms_id, 0)
    n_cands_before = len(cand_list)
    cand1_before_ik = smiles_to_ik.get(cand_list[0], '') if cand_list else ''

    # Exactly mirrors rank_model_filter
    cand_smiles_mat = np.vstack([retrieval.smile_to_rep[s].reshape((1, -1)) > retrieval.gnn_thr
                                  for s in cand_list if s in retrieval.smile_to_rep])
    if cand_smiles_mat.shape[0] == 0:
        rows.append({'spec_id': ms_id, 'true_inchikey': tar_ik,
                     'jestr_rank': jestr_rank, 'and_rank': 0,
                     'n_cands_before': n_cands_before, 'n_cands_after': 0,
                     'pred_classes': '', 'cand1_before_ik': cand1_before_ik,
                     'cand1_after_ik': ''})
        continue

    mask_ubq  = np.all(cand_smiles_mat,  axis=0)
    mask_none = ~np.any(cand_smiles_mat, axis=0)

    curr_pred = msid_to_pred_rep[ms_id].flatten() > model_thr
    curr_pred[mask_ubq]  = False
    curr_pred[mask_none] = False
    tar_cls = list(np.where(curr_pred)[0])
    pred_class_names = [valid_class_names[i] for i in tar_cls]

    keep_cands = []
    for cand_smile in cand_list:
        if cand_smile not in retrieval.smile_to_rep:
            continue
        curr_gt = retrieval.smile_to_rep[cand_smile].flatten() > retrieval.gnn_thr
        is_keep = np.all(curr_gt[tar_cls]) or len(tar_cls) == 0
        if is_keep:
            keep_cands.append(cand_smile)

    n_cands_after = len(keep_cands)
    is_hit_val    = tar_smile in keep_cands
    and_rank      = keep_cands.index(tar_smile) + 1 if is_hit_val else 0
    cand1_after_ik = smiles_to_ik.get(keep_cands[0], '') if keep_cands else ''

    rows.append({
        'spec_id':         ms_id,
        'true_inchikey':   tar_ik,
        'jestr_rank':      jestr_rank,
        'and_rank':        and_rank,
        'n_cands_before':  n_cands_before,
        'n_cands_after':   n_cands_after,
        'pred_classes':    '|'.join(pred_class_names),
        'cand1_before_ik': cand1_before_ik,
        'cand1_after_ik':  cand1_after_ik,
    })

print(f"Writing {OUTPUT_TSV}...", flush=True)
fieldnames = ['spec_id','true_inchikey','jestr_rank','and_rank',
              'n_cands_before','n_cands_after','pred_classes',
              'cand1_before_ik','cand1_after_ik']
with open(OUTPUT_TSV, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
    writer.writeheader()
    writer.writerows(rows)

total      = len(rows)
jestr1     = sum(1 for r in rows if r['jestr_rank'] == 1)
and1       = sum(1 for r in rows if r['and_rank']   == 1)
removed    = sum(1 for r in rows if r['jestr_rank'] > 0 and r['and_rank'] == 0)
improved   = sum(1 for r in rows if r['jestr_rank'] > 1 and r['and_rank'] == 1)
unchanged1 = sum(1 for r in rows if r['jestr_rank'] == 1 and r['and_rank'] == 1)

print(f"\n=== Summary ({SPLIT_TYPE}) ===")
print(f"Total spectra:                    {total}")
print(f"JESTR rank@1 (before):            {jestr1}  ({jestr1/total:.4f})")
print(f"AND  rank@1  (after):             {and1}   ({and1/total:.4f})")
print(f"Correct candidate removed by AND: {removed}")
print(f"Improved to rank@1 by AND filter: {improved}")
print(f"Already rank@1, still rank@1:     {unchanged1}")
print(f"\nOutput: {OUTPUT_TSV}")
