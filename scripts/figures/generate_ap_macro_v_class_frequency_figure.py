import pickle, json, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as APS
from sklearn.linear_model import LinearRegression
from src.utils.eval import get_ontology_dict

# Setup
gym_df = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t')
with open('data/classyfire/classyfire.json') as f:
    classyfire_data = json.load(f)

ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict('ChemOnt_2_1.obo')
tier3_classes = set()
for ont_id in tier_to_id[3]:
    tier3_classes.add(ontology_dict_by_id[ont_id]['name'])

# Training set class frequencies
train_smiles = set(gym_df[gym_df.fold == 'train']['smiles'])
train_counts = {}
for smile in train_smiles:
    if smile in classyfire_data:
        for cls in classyfire_data[smile]['Ancestors']:
            if cls in tier3_classes:
                train_counts[cls] = train_counts.get(cls, 0) + 1

# CANOPUS valid class mask (same as evaluate_test_results.py)
canopus_prob_df = pd.read_csv('results/msgym_canopus/canopus_probability_predictions.csv')
canopus_valid_classes = [f'CHEMONTID:{c.split(":")[1]}' for c in canopus_prob_df.columns if 'CHEMONT:' in c]
canopus_valid_classes = [ontology_dict_by_id[c]['name'] for c in canopus_valid_classes if c in ontology_dict_by_id]

def get_per_class_ap(pkl_path, canopus_valid_classes, classyfire_data, gym_df):
    with open(pkl_path, 'rb') as f:
        pred_df = pickle.load(f)

    class_cols = [c for c in pred_df.columns if c not in ('labels', 'eval_level', 'spec_id')]
    # Restrict to canopus valid classes
    eval_classes = [c for c in canopus_valid_classes if c in set(class_cols)]

    # Build gt matrix
    smile_map = gym_df.set_index('identifier')['smiles'].to_dict()
    per_class_ap = {}
    for cls in eval_classes:
        y_pred = pred_df[cls].to_numpy()
        y_true = np.zeros(len(pred_df))
        for i, spec_id in enumerate(pred_df['spec_id']):
            smile = smile_map.get(spec_id, None)
            if smile and smile in classyfire_data:
                if cls in classyfire_data[smile]['Ancestors']:
                    y_true[i] = 1.0
        if y_true.sum() > 0:
            per_class_ap[cls] = APS(y_true, y_pred)
    return per_class_ap

print('Computing per-class AP for CANOPUS-only model...')
ap_canopus = get_per_class_ap(
    'results/20260630_mist_hmcnf_canopusonly/preds.pkl',
    canopus_valid_classes, classyfire_data, gym_df)

print('Computing per-class AP for finetuned model...')
ap_finetuned = get_per_class_ap(
    'results/20260630_mist_hmcnf_finetuned/preds.pkl',
    canopus_valid_classes, classyfire_data, gym_df)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

for ax, ap_dict, title in zip(
    axes,
    [ap_canopus, ap_finetuned],
    ['HMCN-F (CANOPUS only)', 'HMCN-F (CANOPUS \u2192 MSGym)']
):
    classes = list(ap_dict.keys())
    x = np.array([train_counts.get(c, 0) for c in classes])
    y = np.array([ap_dict[c] for c in classes])

    ax.scatter(x, y, s=6, alpha=0.5, color='#2a78d6', linewidths=0)
    ax.set_xscale('log')
    ax.set_xlim(left=1)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel('Training set class frequency')
    ax.set_title(title)
    # Mean AP per bin as horizontal line segments
    bins = [
        ('Rare',   1,      2618,   '#e34948'),
        ('Mid',    2622,   11037,  '#f5a623'),
        ('Common', 12246,  999999, '#2ca02c'),
    ]
    for label, lo, hi, color in bins:
        mask = (x >= lo) & (x <= hi)
        if mask.sum() == 0:
            continue
        mean_ap = y[mask].mean()
        ax.hlines(mean_ap, lo, hi, colors=color, linewidth=2,
                  label=f"{label} mean={mean_ap:.3f}")
    ax.legend(fontsize=7, loc='upper left')

axes[0].set_ylabel('AP$_\\mathrm{macro}$ per class')
plt.tight_layout()
plt.savefig('figures/apmacro_vs_frequency.pdf', bbox_inches='tight')
print('Saved to figures/apmacro_vs_frequency.pdf')
