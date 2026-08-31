import pandas as pd
import numpy as np
import pickle
import json
from src.notebook.eval import Evaluate
from src.notebook.retrieval import Retrieval
from src.utils.eval import get_ontology_dict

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

retrieval = Retrieval(evaluator, valid_idx, gym_df, jestr_dict, cand_dict)

# Calibrate GCN threshold from gcn_val preds
gcn_val_preds_path = 'results/20260826_gcn_val/preds.pkl'
gcn_cands_preds_path = 'results/20260826_gcn_cands/preds.tsv'
val_preds, val_gts, _ = evaluator.get_preds_gts(gcn_val_preds_path, 'everything')
retrieval.calc_gnn_thr(val_preds, val_gts)
retrieval.obtain_gnn_prediction(gcn_cands_preds_path)

# Paths
stage1_test_preds_path = 'results/20260819_fp_stage1_hmcnf_filtered_eval/preds.pkl'
stage1_val_preds_path  = 'results/20260826_fp_stage1_hmcnf_val_eval/preds.pkl'  # used for query classification threshold
stage2_test_preds_path = 'results/20260819_fp_stage2_hmcnf_filtered_eval/preds.pkl'
stage2_val_preds_path  = 'results/20260826_fp_stage2_hmcnf_val_eval/preds.pkl'  # used for query classification threshold

def run_split(split_type):
    print(f'\n=== {split_type} ===')
    retrieval.show_split_stats(split_type)

    print('\nJESTR baseline (no filtering):')
    rank_list = retrieval.rank_jestr(split_type)
    retrieval.show_rank(rank_list)

    print('\nStage1 (CANOPUS-only) OR filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_model_filter(
        split_type=split_type, use_or=True,
        path_test_pred=stage1_test_preds_path,
        path_val_pred=stage1_val_preds_path)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

    print('\nStage1 (CANOPUS-only) AND filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_model_filter(
        split_type=split_type, use_or=False,
        path_test_pred=stage1_test_preds_path,
        path_val_pred=stage1_val_preds_path)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

    print('\nStage2 (fine-tuned) OR filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_model_filter(
        split_type=split_type, use_or=True,
        path_test_pred=stage2_test_preds_path,
        path_val_pred=stage2_val_preds_path)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

    print('\nStage2 (fine-tuned) AND filtering:')
    rank_list, is_hit, num_cand_list = retrieval.rank_model_filter(
        split_type=split_type, use_or=False,
        path_test_pred=stage2_test_preds_path,
        path_val_pred=stage2_val_preds_path)
    retrieval.show_rank(rank_list, is_hit, num_cand_list)

for split in ['everything', 'canopus_runnable', 'canopus_mces_runnable']:
    run_split(split)
