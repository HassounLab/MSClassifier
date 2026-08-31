import pickle, json, pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src.utils.eval import get_ontology_dict

# Load tier 3 class names
ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict('ChemOnt_2_1.obo')
tier3_classes = set()
for ont_id in tier_to_id[3]:
    tier3_classes.add(ontology_dict_by_id[ont_id]['name'])

# MSG train class counts
with open('data/classyfire/classyfire.json') as f:
    classyfire_data = json.load(f)
gym_df = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t')
train_smiles = set(gym_df[gym_df.fold == 'train']['smiles'])

msg_counts = {}
for smile in train_smiles:
    if smile in classyfire_data:
        for cls in classyfire_data[smile]['Ancestors']:
            if cls in tier3_classes:
                msg_counts[cls] = msg_counts.get(cls, 0) + 1

# CANOPUS class counts (only for classes in MSG train)
with open('data/canopus_filtered/labels.pkl', 'rb') as f:
    canopus_labels = pickle.load(f)

canopus_counts = {cls: 0 for cls in msg_counts}
for inchikey, label_list in canopus_labels.items():
    for cls in label_list:
        if cls in canopus_counts:
            canopus_counts[cls] += 1

# Sort by MSG train count descending
classes = sorted(msg_counts.keys(), key=lambda c: msg_counts[c], reverse=True)
msg_vals = np.array([msg_counts[c] for c in classes])
canopus_vals = np.array([canopus_counts[c] for c in classes])

# Plot
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(classes))
ax.bar(x, msg_vals, width=1.0, color='#2a78d6', linewidth=0)
ax.bar(x, -1 * canopus_vals, width=1.0, color='#e34948', linewidth=0)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_xlim(-1, len(classes))
ax.set_yscale('symlog', linthresh=100)
ax.set_xticks([])
ax.set_ylabel('Samples per class (log scale)')
ax.set_xlabel('ClassyFire classes (sorted by MassSpecGym frequency)')

# Y axis labels
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: r'$10^{%d}$' % round(np.log10(abs(y))) if abs(y) >= 10 else '0'))

legend_elements = [
    Patch(facecolor='#2a78d6', edgecolor='none', label='MassSpecGym train'),
    Patch(facecolor='#e34948', edgecolor='none', label='CANOPUS PubChem')
]

ax.legend(handles=legend_elements, loc='upper right', framealpha=0.9)
plt.tight_layout()
plt.savefig('figures/class_distribution_mirror.pdf', bbox_inches='tight')
print('Saved.')
