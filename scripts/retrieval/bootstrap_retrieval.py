#!/usr/bin/env python3
import builtins, runpy
import numpy as np
import pandas as pd

STATE = {'section': '', 'label': ''}
CAP = []
_print = builtins.print
def _p(*a, **k):
    s = ' '.join(str(x) for x in a).strip()
    if s.startswith('==='):
        STATE['section'] = s.strip('= ').strip()
    elif s.endswith(':') and len(s) < 80:
        STATE['label'] = s[:-1]
    _print(*a, **k)
builtins.print = _p

import src.notebook.retrieval as R
_orig = R.Retrieval.show_rank
def _show_rank(self, rank_list, is_hit=None, num_cand_list=None):
    CAP.append((STATE['section'], STATE['label'], np.asarray(rank_list).copy()))
    return _orig(self, rank_list, is_hit, num_cand_list)
R.Retrieval.show_rank = _show_rank

runpy.run_path('scripts/retrieval/evaluate_retrieval.py', run_name='__main__')
builtins.print = _print
if not CAP:
    raise SystemExit('No rank lists captured - evaluate_retrieval.py does not import src.notebook.retrieval')

B, KS = 1000, (1, 5, 20)
idx_cache, rows = {}, []
for sec in dict.fromkeys(c[0] for c in CAP):
    items = [c for c in CAP if c[0] == sec]
    base = next((r for s, l, r in items if l.lower().startswith('baseline')), None)
    for _, label, r in items:
        n = len(r)
        if n not in idx_cache:
            idx_cache[n] = [np.random.default_rng(i).integers(0, n, n) for i in range(B)]
        idxs = idx_cache[n]
        row = {'section': sec, 'method': label, 'n': n}
        for k in KS:
            boot = np.array([(r[i] <= k).mean() for i in idxs])
            row[f'r{k}'] = (r <= k).mean()
            row[f'r{k}_lo'], row[f'r{k}_hi'] = np.percentile(boot, [2.5, 97.5])
        if base is not None and r is not base and len(base) == n:
            row['aligned'] = bool(np.all((r <= base) | (r == 99999)))
            for k in KS:
                d = np.array([(r[i] <= k).mean() - (base[i] <= k).mean() for i in idxs])
                row[f'd{k}'] = (r <= k).mean() - (base <= k).mean()
                row[f'd{k}_lo'], row[f'd{k}_hi'] = np.percentile(d, [2.5, 97.5])
        rows.append(row)

out = pd.DataFrame(rows)
out.to_csv('results/retrieval_bootstrap.tsv', sep='\t', index=False)
print('\n\n######## BOOTSTRAP (1000 resamples, 95% percentile CI)')
for sec in dict.fromkeys(out['section']):
    print(f'\n=== {sec} ===')
    for _, w in out[out['section'] == sec].iterrows():
        print(f"{w['method']:<42} n={w['n']}  " + '  '.join(
            f"r@{k} {w[f'r{k}']:.3f} [{w[f'r{k}_lo']:.3f}, {w[f'r{k}_hi']:.3f}]" for k in KS))
        if 'd1' in w and pd.notna(w.get('d1')):
            print(f"{'':<42} aligned={w['aligned']}  " + '  '.join(
                f"d@{k} {w[f'd{k}']:+.3f} [{w[f'd{k}_lo']:+.3f}, {w[f'd{k}_hi']:+.3f}]" for k in KS))
