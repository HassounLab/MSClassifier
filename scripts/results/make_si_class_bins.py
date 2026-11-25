"""SI table: classes in each class-frequency bin (paper bin rule, copied verbatim from run_class_table).
Runs only the setup lines of evaluate_retrieval.py that come before the candidate-FP loop."""
import os, re, sys
sys.path.insert(0, os.getcwd())
path = 'scripts/retrieval/evaluate_retrieval.py'
src = open(path).read().split('\n')
stop = next(i for i, l in enumerate(src) if l.startswith('all_cand_smiles'))
pred_paths = [l for l in src if re.match(r'^stage1_(test|val)_preds_path\s*=', l)]
assert len(pred_paths) == 2, pred_paths
g = {'__name__': 'si_bins', '__file__': os.path.abspath(path)}
exec('\n'.join(src[:stop] + pred_paths), g)
np, evaluator, valid_idx = g['np'], g['evaluator'], g['valid_idx']

retrieval = g['Retrieval'](evaluator, valid_idx, g['gym_df'], g['jestr_dict'], g['cand_dict'], mist_dict={})
cf_all = retrieval.get_true_class_sets(g['stage1_test_preds_path'], 'everything')

# ---- verbatim from run_class_table ----
counts = np.vstack([np.asarray(v, dtype=bool).flatten() for v in cf_all.values()]).sum(0)
present = np.where(counts > 0)[0]
paper_bin = np.full(len(counts), 'outside', dtype=object)
target, b, cum = counts[present].sum() / 3, 0, 0
for j in present[np.argsort(counts[present], kind='stable')]:
    paper_bin[j] = ['rare', 'mid', 'common'][b]
    cum += counts[j]
    if b < 2 and cum >= target:
        b, cum = b + 1, 0
got = {k: (int((paper_bin == k).sum()), int(counts[paper_bin == k].min()), int(counts[paper_bin == k].max()))
       for k in ('rare', 'mid', 'common')}
assert got == {'rare': (257, 1, 2618), 'mid': (11, 2622, 11037), 'common': (4, 12267, 16960)}, got
# ---------------------------------------

idx_to_class = {v: k for k, v in evaluator.class_to_idx.items()}
if len(counts) == len(idx_to_class):
    names = [idx_to_class[i] for i in range(len(counts))]
elif len(counts) == int(valid_idx.sum()):
    names = [idx_to_class[i] for i in np.where(valid_idx)[0]]
else:
    raise SystemExit(f'cannot map {len(counts)} columns to class names')

def tex(s):
    for a, r in [('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('_', r'\_'), ('#', r'\#'), ('$', r'\$')]:
        s = s.replace(a, r)
    return s

num = lambda n: f'{int(n):,}'.replace(',', '{,}')
total = int(counts[present].sum())
lines = [r'\begin{longtable}{lr}',
         r'\caption{ClassyFire classes in each class-frequency bin, with the number of test spectra labeled with each class. '
         r'Classes were sorted from rarest to most common and assigned to bins until each bin reached one third of all test-set '
         r'label occurrences.}\label{tab:class_bins}\\',
         r'\toprule', r'Class & Test spectra \\', r'\midrule', r'\endfirsthead',
         r'\multicolumn{2}{l}{\textit{(continued)}} \\', r'\toprule', r'Class & Test spectra \\', r'\midrule', r'\endhead',
         r'\bottomrule', r'\endlastfoot']
for k, title in [('common', 'Common'), ('mid', 'Middle-frequency'), ('rare', 'Rare')]:
    sel = np.where(paper_bin == k)[0]
    sel = sel[np.argsort(-counts[sel], kind='stable')]
    occ = int(counts[sel].sum())
    print(f'{k:6s}: {len(sel):3d} classes, {occ:,} occurrences ({occ / total:.1%})')
    if k != 'common':
        lines.append(r'\midrule')
    lines.append(rf'\multicolumn{{2}}{{l}}{{\textit{{{title} ({len(sel)} classes, {num(occ)} label occurrences)}}}} \\')
    lines += [f'{tex(names[j])} & {num(counts[j])} \\\\' for j in sel]
lines.append(r'\end{longtable}')
open('logs/si_class_bins.tex', 'w').write('\n'.join(lines) + '\n')
print(f'bins reproduced: {got}\nwrote logs/si_class_bins.tex ({len(lines)} lines)')
