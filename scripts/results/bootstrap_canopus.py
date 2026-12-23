"""Bootstrap CIs (get_metrics, 1000 resamples) for label=path pairs on one test subset.
Usage: python scripts/results/bootstrap_split.py <split> "label=path" ...
Evaluator setup and CANOPUS class mask identical to evaluate_test_results.py."""
import sys, json, pickle, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
from src.analysis.eval import Evaluate, get_metrics
from src.utils.eval import get_ontology_dict

split = sys.argv[1]
pairs = [a.split('=', 1) for a in sys.argv[2:]]
gym_df = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t')
with open('data/classyfire/classyfire.json') as f:
    classyfire_data = json.load(f)
evaluator = Evaluate(gym_df, classyfire_data, 'ChemOnt_2_1.obo', class_tier=3)
with open('data/msgym/mces_split_spec.pkl', 'rb') as f:
    evaluator.init_split_data(pickle.load(f))
canopus_prob_df = pd.read_csv('results/msgym_canopus/canopus_probability_predictions.csv')
canopus_pred_df = pd.read_csv('results/msgym_canopus/canopus_label_predictions.csv')
evaluator.init_canopus_data(canopus_prob_df, canopus_pred_df)
evaluator.setup()
evaluator.calculate_test_idx(split)
_, ontology_dict_by_id, _ = get_ontology_dict('ChemOnt_2_1.obo')
cv = [f'CHEMONTID:{c.split(":")[1]}' for c in canopus_prob_df.columns if 'CHEMONT:' in c]
cv = [ontology_dict_by_id[c]['name'] for c in cv]
canopus_mask = np.zeros(len(evaluator.class_to_idx), dtype=bool)
canopus_mask[[evaluator.class_to_idx[c] for c in cv if c in evaluator.class_to_idx]] = True
for name, path in pairs:
    out = evaluator.get_canopus_preds_gts(split) if path == "canopus" else evaluator.get_preds_gts(path, split)
    all_preds, all_gts, _ = out[0], out[1], out[-1]
    print(f'\n{name} [{split}] n={all_preds.shape[0]}  {path}', flush=True)
    get_metrics(evaluator, all_preds, all_gts, valid_canopus_idx=canopus_mask, bootstrap=True)
    sys.stdout.flush()
