import pickle, json, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as APS
from sklearn.preprocessing import MinMaxScaler
from umap.umap_ import UMAP
from src.utils.eval import get_ontology_dict

# Setup
gym_df = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t')
with open('data/classyfire/classyfire.json') as f:
    classyfire_data = json.load(f)

ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict('ChemOnt_2_1.obo')
tier3_classes = set()
for ont_id in tier_to_id[3]:
    tier3_classes.add(ontology_dict_by_id[ont_id]['name'])

# MSG train class frequencies
train_smiles = set(gym_df[gym_df.fold == 'train']['smiles'])
msg_counts = {}
for smile in train_smiles:
    if smile in classyfire_data:
        for cls in classyfire_data[smile]['Ancestors']:
            if cls in tier3_classes:
                msg_counts[cls] = msg_counts.get(cls, 0) + 1

# CANOPUS class frequencies
with open('data/canopus_full/labels.pkl', 'rb') as f:
    canopus_labels = pickle.load(f)
canopus_counts = {cls: 0 for cls in msg_counts}
for inchikey, label_list in canopus_labels.items():
    for cls in label_list:
        if cls in canopus_counts:
            canopus_counts[cls] += 1

# CANOPUS valid class mask
canopus_prob_df = pd.read_csv('results/msgym_canopus/canopus_probability_predictions.csv')
canopus_valid_classes = [f'CHEMONTID:{c.split(":")[1]}' for c in canopus_prob_df.columns if 'CHEMONT:' in c]
canopus_valid_classes = [ontology_dict_by_id[c]['name'] for c in canopus_valid_classes if c in ontology_dict_by_id]

def get_per_class_ap(pkl_path, canopus_valid_classes, classyfire_data, gym_df):
    with open(pkl_path, 'rb') as f:
        pred_df = pickle.load(f)
    class_cols = [c for c in pred_df.columns if c not in ('labels', 'eval_level', 'spec_id')]
    eval_classes = [c for c in canopus_valid_classes if c in set(class_cols)]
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

# Build per-class arrays
all_classes = [c for c in ap_canopus if c in ap_finetuned]
msg_x  = np.array([msg_counts.get(c, 0)     for c in all_classes], dtype=float)
can_x  = np.array([canopus_counts.get(c, 0) for c in all_classes], dtype=float)
ap_c   = np.array([ap_canopus[c]            for c in all_classes])
ap_f   = np.array([ap_finetuned[c]          for c in all_classes])

# Color encodings
msg_total  = sum(msg_counts.values())
can_total  = sum(canopus_counts.values())
delta      = ap_f - ap_c
log_ratio  = np.log10((msg_x / msg_total + 1e-9) / (can_x / can_total + 1e-9))
mean_ap    = (ap_c + ap_f) / 2
log_msg    = np.log10(msg_x + 1)
log_can    = np.log10(can_x + 1)

# UMAP
log_msg_feat = np.log1p(msg_x)
log_can_feat = np.log1p(can_x)
features = np.column_stack([ap_c, ap_f, log_msg_feat, log_can_feat])
features_scaled = MinMaxScaler().fit_transform(features)

print('Running UMAP...')
embedding = UMAP(n_components=2, random_state=0, n_neighbors=15, min_dist=0.1).fit_transform(features_scaled)

# Plot config
vabs_delta = np.percentile(np.abs(delta), 95)
vabs_freq  = np.percentile(np.abs(log_ratio), 95)

plot_configs = [
    (delta,     'coolwarm', -vabs_delta, vabs_delta,
     'AP$_\\mathrm{macro}$ change (finetuned $-$ CANOPUS only)',
     'AP$_\\mathrm{macro}$ change\n$\\leftarrow$ CANOPUS better $\\quad$ finetuned better $\\rightarrow$'),
    (log_ratio, 'coolwarm', -vabs_freq, vabs_freq,
     'Frequency change (log$_{10}$(MSG freq / CANOPUS freq))',
     'log$_{10}$(MSG / CANOPUS freq)\n$\\leftarrow$ more common in CANOPUS $\\quad$ more common in MSG $\\rightarrow$'),
    (ap_c,      'plasma',   0.0, 1.0,
     'AP$_\\mathrm{macro}$ HMCN-F (CANOPUS only)',
     'AP$_\\mathrm{macro}$ per class (CANOPUS only)'),
    (log_can,   'plasma',   log_can.min(), log_can.max(),
     'CANOPUS class frequency (log$_{10}$)',
     'log$_{10}$(CANOPUS frequency + 1)'),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 11))

for ax, (c, cmap, vmin, vmax, title, clabel) in zip(axes.flat, plot_configs):
    sc = ax.scatter(embedding[:, 0], embedding[:, 1],
                    c=c, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=18, alpha=0.85, linewidths=0)
    ax.set_xlabel('UMAP dimension 1', fontsize=10)
    ax.set_ylabel('UMAP dimension 2', fontsize=10)
    ax.set_title(title, fontsize=10)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label(clabel, fontsize=8)

plt.tight_layout()
plt.savefig('figures/class_umap.pdf', bbox_inches='tight')
print('Saved.')
