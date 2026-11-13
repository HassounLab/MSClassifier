import pandas as pd
import numpy as np
import pickle
import json
from src.notebook.eval import Evaluate
from src.notebook.retrieval import Retrieval
from src.utils.eval import get_ontology_dict

from rdkit import Chem
from rdkit.Chem import AllChem

import tqdm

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
evaluator.calculate_test_idx('everything')
evaluator.calculate_test_idx('canopus_runnable')
evaluator.calculate_test_idx('canopus_mces_runnable')

ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict('ChemOnt_2_1.obo')
canopus_valid_classes = [f'CHEMONTID:{c.split(":")[1]}' for c in canopus_prob_df.columns if 'CHEMONT:' in c]
canopus_valid_classes = [ontology_dict_by_id[c]['name'] for c in canopus_valid_classes]
valid_canopus_idx = [evaluator.class_to_idx[c] for c in canopus_valid_classes if c in evaluator.class_to_idx]

valid_idx = np.zeros(len(evaluator.class_to_idx)).astype(bool)
valid_idx[valid_canopus_idx] = True

with open('data/msgym/cands_formula.json', 'r') as f:
    cand_dict = json.load(f)

with open('results/jestr/formula_reg.pkl', 'rb') as f:
    jestr_rank = pickle.load(f)

jestr_dict = {row[1]: row[4] for row in jestr_rank}


with open('/cluster/tufts/hassounlab/acolli12/FRIGID/data/msg/mist_msg_fp_preds_all.pkl', 'rb') as f:
    mist_fp_preds = pickle.load(f)

all_cand_smiles = set(s for smiles_list in jestr_dict.values() for s in smiles_list)
cand_fp_cache = {}
for smile in tqdm.tqdm(all_cand_smiles, desc='Computing candidate FPs'):
    mol = Chem.MolFromSmiles(smile)
    if mol is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=4096)
        cand_fp_cache[smile] = np.array(fp, dtype=np.float32)

mist_dict = {}
for ms_id, cand_smiles in jestr_dict.items():
    if ms_id not in mist_fp_preds:
        continue
    query_fp = (mist_fp_preds[ms_id] > 0.5).astype(np.float32)
    scores = []
    for smile in cand_smiles:
        if smile not in cand_fp_cache:
            scores.append(0.0)
            continue
        cand_fp = cand_fp_cache[smile]
        intersection = np.dot(query_fp, cand_fp)
        union = query_fp.sum() + cand_fp.sum() - intersection
        scores.append(intersection / union if union > 0 else 0.0)
    order = np.argsort(scores)[::-1]
    mist_dict[ms_id] = [cand_smiles[i] for i in order]

retrieval = Retrieval(evaluator, valid_idx, gym_df, jestr_dict, cand_dict, mist_dict=mist_dict)

# Calibrate GCN threshold from gcn_val preds
gcn_val_preds_path = 'results/20260826_gcn_val_eval/preds.pkl'
gcn_cands_preds_path = 'results/20260826_gcn_cands_eval/preds.tsv'
val_preds, val_gts, _ = evaluator.get_preds_gts(gcn_val_preds_path, 'everything')
retrieval.calc_gnn_thr(val_preds, val_gts)
retrieval.obtain_gnn_prediction(gcn_cands_preds_path)

# Paths
stage1_test_preds_path = 'results/20261013_mist_hmcnf_s1_eval/preds.pkl'
stage1_val_preds_path  = 'results/20261014_mist_hmcnf_s1_val_eval/preds.pkl'
stage2_test_preds_path = 'results/20261014_mist_hmcnf_s2_eval_superseded/preds.pkl'
stage2_val_preds_path  = 'results/20261014_mist_hmcnf_s2_val_eval/preds.pkl'

def run_split(split_type, ranker='jestr'):
    print(f'\n=== {split_type}, {ranker} ===')
    retrieval.show_split_stats(split_type)

    print('\nBaseline (no filtering):')
    if ranker == 'jestr':
        rank_list = retrieval.rank_jestr(split_type)
    else:
        rank_list = retrieval.rank_mist(split_type)
    retrieval.show_rank(rank_list)

    _, oracle_gts, oracle_ms_ids = evaluator.get_preds_gts(stage1_test_preds_path, split_type)

    print('\nORACLE AND filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_oracle_filter(
        split_type=split_type, use_or=False,
        ms_ids=oracle_ms_ids, oracle_gt=oracle_gts, ranker=ranker)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

    print('\nORACLE OR filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_oracle_filter(
        split_type=split_type, use_or=True,
        ms_ids=oracle_ms_ids, oracle_gt=oracle_gts, ranker=ranker)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

    print('\nStage1 (CANOPUS-only) OR filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_model_filter(
        split_type=split_type, use_or=True,
        path_test_pred=stage1_test_preds_path,
        path_val_pred=stage1_val_preds_path,
        ranker=ranker)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

    print('\nStage1 (CANOPUS-only) AND filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_model_filter(
        split_type=split_type, use_or=False,
        path_test_pred=stage1_test_preds_path,
        path_val_pred=stage1_val_preds_path,
        ranker=ranker)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

    print('\nStage2 (fine-tuned) OR filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_model_filter(
        split_type=split_type, use_or=True,
        path_test_pred=stage2_test_preds_path,
        path_val_pred=stage2_val_preds_path,
        ranker=ranker)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

    print('\nStage2 (fine-tuned) AND filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_model_filter(
        split_type=split_type, use_or=False,
        path_test_pred=stage2_test_preds_path,
        path_val_pred=stage2_val_preds_path,
        ranker=ranker)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

def run_class_sets(split_type, test_pred=stage1_test_preds_path, val_pred=stage1_val_preds_path):
    """true / msc / mist class sets through the same AND/OR filter, for both rankers.
    msc defaults to Stage 1 (CANOPUS-only, the official MSClassifier)."""
    print(f'\n=== class-set filtering: {split_type} ===')
    class_sets = {
        'true': retrieval.get_true_class_sets(test_pred, split_type),
        'msc': retrieval.get_msc_class_sets(test_pred, val_pred, split_type),
        'mist': retrieval.get_mist_class_sets(split_type),
    }

    true_gcn = retrieval.get_true_gcn_class_sets(split_type)
    print('\nClass-set overlap with the true molecule GCN labels (raw sets, before pruning):')
    for name in ('msc', 'mist'):
        print(f'\n{name} vs true molecule (GCN):')
        retrieval.class_set_overlap(class_sets[name], true_gcn, split_type)

    for ranker in ('jestr', 'mist'):
        print(f'\n--- ranker: {ranker} ---')
        if ranker == 'mist':
            print('Note: with MIST as ranker, mist-set filtering cannot change rank@1 (MIST top-1 always passes its own filter).')
        for name, sets in ((k, class_sets[k]) for k in ('msc', 'mist')):
            for use_or in (False, True):
                print(f'\n[{ranker}] {name} {"OR" if use_or else "AND"} filtering:')
                rank_list, is_hit, num_cand_list = retrieval.rank_class_set_filter(
                    split_type, use_or, sets, ranker=ranker)
                retrieval.show_rank(rank_list, is_hit, num_cand_list)

def run_mist_vs_msc(split_type, test_pred=stage1_test_preds_path, val_pred=stage1_val_preds_path):
    """(1) Split by whether MIST's top-ranked candidate is the true molecule.
    (3) True molecule removed from the candidate list (overlap only).
    Same filter, GCN labels and thresholds as run_class_sets; MIST ranker only."""
    print(f'\n=== MSC vs MIST class sets: {split_type} ===')
    msc = retrieval.get_msc_class_sets(test_pred, val_pred, split_type)
    mist = retrieval.get_mist_class_sets(split_type)
    true_gcn = retrieval.get_true_gcn_class_sets(split_type)

    ids = retrieval.query_ids(split_type, ranker='mist')
    top1_correct = np.array([retrieval.mist_dict[m][0] == retrieval.msid_to_smile[m] for m in ids])
    groups = {'MIST top-1 correct': top1_correct, 'MIST top-1 wrong': ~top1_correct}
    for g, mask in groups.items():
        print(f'{g}: {mask.sum()} of {len(ids)} ({100*mask.mean():.1f}%)')

    # (1a) unfiltered MIST and filtering, split by group
    base = retrieval.rank_mist(split_type)
    assert len(base) == len(ids)
    for g, mask in groups.items():
        print(f'\n[mist] no filter, {g}:')
        retrieval.show_rank(base[mask])
    for name, sets in (('msc', msc), ('mist', mist)):
        for use_or in (False, True):
            rank_list, is_hit, num_cand_list = retrieval.rank_class_set_filter(
                split_type, use_or, sets, ranker='mist')
            assert len(rank_list) == len(ids)
            for g, mask in groups.items():
                print(f'\n[mist] {name} {"OR" if use_or else "AND"} filtering, {g}:')
                retrieval.show_rank(rank_list[mask], is_hit[mask], num_cand_list[mask])

    # (1b) overlap with the true molecule GCN labels, split by group
    for g, mask in groups.items():
        ref = {m: true_gcn[m] for m, keep in zip(ids, mask) if keep}
        for name, sets in (('msc', msc), ('mist', mist)):
            print(f'\n{name} vs true molecule (GCN), {g}:')
            retrieval.class_set_overlap(sets, ref, split_type)

    # (3) true molecule removed from the candidate list
    print('\nTrue molecule removed from the candidate list (overlap only):')
    mist_excl = retrieval.get_mist_class_sets_excl_true(split_type)
    ref = {m: true_gcn[m] for m in ids if m in mist_excl}
    for name, sets in (('msc', msc), ('mist (best non-true candidate)', mist_excl)):
        print(f'\n{name} vs true molecule (GCN):')
        retrieval.class_set_overlap(sets, ref, split_type)

for split in ['everything']: #, 'canopus_runnable', 'canopus_mces_runnable']:
    run_split(split, ranker='jestr')
    run_split(split, ranker='mist')
    run_class_sets(split)
    run_mist_vs_msc(split)

