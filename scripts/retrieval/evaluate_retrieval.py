import pandas as pd
import numpy as np
import pickle
import json
from src.analysis.eval import Evaluate
from src.analysis.retrieval import Retrieval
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
import os
gcn_val_preds_path = os.environ.get('CAND_LABEL_VAL_PREDS', 'results/20260826_gcn_val_eval/preds.pkl')
gcn_cands_preds_path = os.environ.get('CAND_LABEL_CANDS_PREDS', 'results/20260826_gcn_cands_eval/preds.tsv')
print('candidate labels:', gcn_cands_preds_path, '| candidate threshold fitted on:', gcn_val_preds_path)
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

def run_class_assignment(split_type, test_pred=stage1_test_preds_path, val_pred=stage1_val_preds_path):
    """Class-assignment correctness of MSC's class set vs the classes of MIST's top hit.
    Reference: true molecule GCN labels. AND = non-empty set, every class correct (subset of the reference).
    OR = at least one class correct. Raw sets (no pruning), MIST-ranker queries only.
    Per-class precision/recall/F1 binned by class prevalence: common >= 5%, mid 1-5%, rare < 1% of queries."""
    import os
    print(f'\n=== Class assignment: MSC vs MIST top hit: {split_type} ===')
    msc = retrieval.get_msc_class_sets(test_pred, val_pred, split_type)
    mist = retrieval.get_mist_class_sets(split_type)
    mist_excl = retrieval.get_mist_class_sets_excl_true(split_type)
    true_gcn = retrieval.get_true_gcn_class_sets(split_type)

    ids = [m for m in retrieval.query_ids(split_type, ranker='mist') if m in msc and m in true_gcn]
    top1_correct = {m: retrieval.mist_dict[m][0] == retrieval.msid_to_smile[m] for m in ids}
    names = np.array([c for c, _ in sorted(evaluator.class_to_idx.items(), key=lambda kv: kv[1])])[valid_idx]
    stack = lambda sets, keep: np.vstack([np.asarray(sets[m], dtype=bool).flatten() for m in keep])

    groups = [
        ('All queries', ids, mist),
        ('MIST top hit wrong', [m for m in ids if not top1_correct[m]], mist),
        ('True molecule removed (MIST = best other candidate)', [m for m in ids if m in mist_excl], mist_excl),
    ]
    per_class_rows = []
    for g, keep, mist_sets in groups:
        R, M, T = stack(true_gcn, keep), stack(msc, keep), stack(mist_sets, keep)
        print(f'\n--- {g}: n = {len(keep)} (true molecule has no GCN classes: {int((~R.any(1)).sum())})')
        ok = {}
        for name, A in (('MSC', M), ('MIST', T)):
            nonempty = A.any(1)
            inter = (A & R).sum(1)
            ok[name] = {'AND': nonempty & (inter == A.sum(1)), 'OR': inter > 0}
            print(f'{name:5s} empty set {100*(~nonempty).mean():5.1f}% | AND correct {100*ok[name]["AND"].mean():5.1f}% '
                  f'| OR correct {100*ok[name]["OR"].mean():5.1f}% | mean set size {A.sum(1).mean():.2f}')
        for rule in ('AND', 'OR'):
            a, b = ok['MSC'][rule], ok['MIST'][rule]
            print(f'{rule:3s} head to head: both {100*(a & b).mean():5.1f}% | only MSC {100*(a & ~b).mean():5.1f}% '
                  f'| only MIST {100*(~a & b).mean():5.1f}% | neither {100*(~a & ~b).mean():5.1f}%')

        if g.startswith('True molecule removed'):
            continue
        prev = R.mean(0)
        bins = np.where(prev >= 0.05, 'common', np.where(prev >= 0.01, 'mid', 'rare'))
        f1 = {}
        for name, A in (('MSC', M), ('MIST', T)):
            tp, fp, fn = (A & R).sum(0), (A & ~R).sum(0), (~A & R).sum(0)
            with np.errstate(invalid='ignore', divide='ignore'):
                f1[name] = 2 * tp / (2 * tp + fp + fn)
                prec, rec = tp / (tp + fp), tp / (tp + fn)
            for j in np.where(R.any(0))[0]:
                per_class_rows.append({'group': g, 'class': names[j], 'n_true': int(R[:, j].sum()),
                                       'prevalence': round(float(prev[j]), 4), 'bin': bins[j], 'method': name,
                                       'n_assigned': int(A[:, j].sum()), 'precision': prec[j], 'recall': rec[j], 'f1': f1[name][j]})
        present = R.any(0)
        print(f'Per class F1 ({int(present.sum())} classes present; bins by prevalence in this group):')
        for b in ('common', 'mid', 'rare'):
            sel = present & (bins == b)
            d = f1['MSC'][sel] - f1['MIST'][sel]
            print(f'  {b:6s} {int(sel.sum()):4d} classes | median F1 MSC {np.nanmedian(f1["MSC"][sel]):.3f} '
                  f'MIST {np.nanmedian(f1["MIST"][sel]):.3f} | MSC higher {int((d > 0).sum())} | '
                  f'MIST higher {int((d < 0).sum())} | tied {int((d == 0).sum())}')
        strong = present & (R.sum(0) >= 20)
        d = f1['MSC'] - f1['MIST']
        order = [j for j in np.argsort(-d) if strong[j] and d[j] > 0][:15]
        print(f'  Classes with >= 20 true molecules where MSC F1 > MIST F1: {int((strong & (d > 0)).sum())} of {int(strong.sum())}; largest gaps:')
        for j in order:
            print(f'    {names[j][:45]:45s} n={int(R[:, j].sum()):5d} ({bins[j]}) | F1 MSC {f1["MSC"][j]:.3f} MIST {f1["MIST"][j]:.3f}')

    out = f'results/retrieval_class_assignment_per_class_{split_type}.tsv'
    if os.path.isdir('results'):
        pd.DataFrame(per_class_rows).to_csv(out, sep='\t', index=False)
        print(f'\nper-class table written to {out}')

def run_class_table(split_type, test_pred=stage1_test_preds_path, val_pred=stage1_val_preds_path):
    """Summary table: AND/OR correctness and per-class precision (paper bins), MSC vs MIST top rank,
    scored against the true molecule's GCN labels and against its ClassyFire labels. Candidate labels stay GCN."""
    msc = retrieval.get_msc_class_sets(test_pred, val_pred, split_type)
    mist = retrieval.get_mist_class_sets(split_type)
    mist_excl = retrieval.get_mist_class_sets_excl_true(split_type)
    print('thresholds:', {k: v for k, v in vars(retrieval).items() if 'thr' in k.lower() and np.isscalar(v)})
    refs = {'GCN labels': retrieval.get_true_gcn_class_sets(split_type),
            'ClassyFire labels': retrieval.get_true_class_sets(test_pred, split_type)}

    # paper bins: SI rule on test-set ClassyFire labels over all test spectra, crossing class stays in its bin
    cf_all = refs['ClassyFire labels']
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

    ids = [m for m in retrieval.query_ids(split_type, ranker='mist')
           if m in msc and all(m in r for r in refs.values())]
    wrong = [m for m in ids if retrieval.mist_dict[m][0] != retrieval.msid_to_smile[m]]
    removed = [m for m in ids if m in mist_excl]
    stack = lambda sets, keep: np.vstack([np.asarray(sets[m], dtype=bool).flatten() for m in keep])

    def and_or(A, R):
        inter = (A & R).sum(1)
        return 100 * np.mean(A.any(1) & (inter == A.sum(1))), 100 * np.mean(inter > 0)

    def spectrum_pr(A, R):
        inter = (A & R).sum(1)
        a, r = A.sum(1), R.sum(1)
        return (float(np.mean(inter[a > 0] / a[a > 0])), float(np.mean(inter[r > 0] / r[r > 0])),
                int((a == 0).sum()), int((r == 0).sum()))

    def precision_counts(M, T, R):
        out = {}
        for pb in ('common', 'mid', 'rare'):
            msc_p, top_p = [], []
            for j in np.where((paper_bin == pb) & R.any(0))[0]:
                if M[:, j].any() and T[:, j].any():
                    msc_p.append((M[:, j] & R[:, j]).sum() / M[:, j].sum())
                    top_p.append((T[:, j] & R[:, j]).sum() / T[:, j].sum())
            d = np.array(msc_p) - np.array(top_p)
            out[pb] = (int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum()),
                       float(np.median(msc_p)) if msc_p else np.nan, float(np.median(top_p)) if top_p else np.nan,
                       float(np.mean(msc_p)) if msc_p else np.nan, float(np.mean(top_p)) if top_p else np.nan)
            cls = np.where(paper_bin == pb)[0]
            in_ref = R[:, cls].any(0)
            m_any, t_any = M[:, cls].any(0), T[:, cls].any(0)
            out[pb + '_bd'] = (len(cls), int((in_ref & m_any & t_any).sum()), int((~in_ref).sum()),
                               int((in_ref & ~m_any & t_any).sum()), int((in_ref & m_any & ~t_any).sum()),
                               int((in_ref & ~m_any & ~t_any).sum()))
        msc_p, top_p = [], []
        for j in np.where(R.any(0))[0]:
            if M[:, j].any() and T[:, j].any():
                msc_p.append((M[:, j] & R[:, j]).sum() / M[:, j].sum())
                top_p.append((T[:, j] & R[:, j]).sum() / T[:, j].sum())
        d = np.array(msc_p) - np.array(top_p)
        out['all'] = (int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum()),
                      float(np.median(msc_p)), float(np.median(top_p)), len(msc_p),
                      float(np.mean(msc_p)), float(np.mean(top_p)))
        return out

    def recall_counts(M, T, R):
        out = {}
        for pb in ('common', 'mid', 'rare', 'all'):
            sel = R.any(0) if pb == 'all' else (paper_bin == pb) & R.any(0)
            js = np.where(sel)[0]
            n_true = R[:, js].sum(0)
            msc_r = (M[:, js] & R[:, js]).sum(0) / n_true
            top_r = (T[:, js] & R[:, js]).sum(0) / n_true
            d = msc_r - top_r
            out[pb] = (int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum()),
                       float(np.median(msc_r)) if len(js) else np.nan,
                       float(np.median(top_r)) if len(js) else np.nan, len(js),
                       float(np.mean(msc_r)) if len(js) else np.nan, float(np.mean(top_r)) if len(js) else np.nan)
        return out

    print(f'\npaper bins reproduced: {got}')
    for ref_name, ref in refs.items():
        print(f'\n=== Class table: reference = true molecule {ref_name} (top rank = GCN labels of its candidate) ===')
        print(f'{"":28s} {"AND correct":>15s}   {"OR correct":>15s}   per-class precision, MSC / top rank higher (tied)')
        print(f'{"":28s} {"MSC":>7s} {"Top":>7s}   {"MSC":>7s} {"Top":>7s}   {"Common":>16s} {"Mid":>16s} {"Rare":>18s}')
        rows = [('All queries', ids, mist, True), (f'Top rank is wrong ({100*len(wrong)/len(ids):.0f}%)', wrong, mist, True),
                ('True molecule not in list', removed, mist_excl, True)]
        for name, keep, top_sets, with_prec in rows:
            R, M, T = stack(ref, keep), stack(msc, keep), stack(top_sets, keep)
            ma, mo = and_or(M, R)
            ta, to = and_or(T, R)
            if ref_name == 'ClassyFire labels' and 'CAND_LABEL_CANDS_PREDS' not in os.environ:
                exp = {'All queries': (39.2, 35.9), 'True molecule not in list': (39.2, 28.7)}.get(name)
                if exp:
                    assert (round(ma, 1), round(ta, 1)) == exp, (name, ma, ta)
            line = f'{name:28s} {ma:6.1f}% {ta:6.1f}%   {mo:6.1f}% {to:6.1f}%   '
            if with_prec:
                pc = precision_counts(M, T, R)
                line += ' '.join(f'{f"{pc[pb][0]} / {pc[pb][1]} ({pc[pb][2]})":>16s}' for pb in ('common', 'mid', 'rare'))
                line += '   medians MSC/top: ' + ', '.join(f'{pb} {pc[pb][3]:.3f}/{pc[pb][4]:.3f}' for pb in ('common', 'mid', 'rare'))
            print(line)
            mp, mr, m_empty, r_empty = spectrum_pr(M, R)
            tp, tr, t_empty, _ = spectrum_pr(T, R)
            print(f'    per-spectrum mean precision MSC/top: {mp:.3f}/{tp:.3f} | mean recall MSC/top: {mr:.3f}/{tr:.3f} '
                  f'| empty sets MSC {m_empty}, top {t_empty}, reference {r_empty}')
            if with_prec:
                for pb in ('common', 'mid', 'rare'):
                    n, comp, no_ref, msc_never, top_never, neither = pc[pb + '_bd']
                    print(f'    {pb:6s} {n:3d} classes | compared {comp:3d} (MSC higher {pc[pb][0]}, top higher {pc[pb][1]}, tied {pc[pb][2]}) '
                          f'| not compared: absent from these true molecules {no_ref}, MSC never assigns {msc_never}, '
                          f'top rank never assigns {top_never}, neither assigns {neither}')
                a = pc['all']
                print(f'    all classes: compared {a[5]} (MSC higher {a[0]}, top higher {a[1]}, tied {a[2]}) '
                      f'| median precision MSC/top: {a[3]:.3f}/{a[4]:.3f}')
                rc = recall_counts(M, T, R)
                for pb in ('common', 'mid', 'rare', 'all'):
                    r = rc[pb]
                    print(f'    recall {pb:6s} {r[5]:3d} classes | MSC higher {r[0]}, top higher {r[1]}, tied {r[2]} '
                          f'| median recall MSC/top: {r[3]:.3f}/{r[4]:.3f}')
                print('    mean per-class precision MSC/top: '
                      + ', '.join(f'{pb} {pc[pb][5]:.3f}/{pc[pb][6]:.3f}' for pb in ('common', 'mid', 'rare'))
                      + f", all {pc['all'][6]:.3f}/{pc['all'][7]:.3f}")
                print('    mean per-class recall MSC/top: '
                      + ', '.join(f'{pb} {rc[pb][6]:.3f}/{rc[pb][7]:.3f}' for pb in ('common', 'mid', 'rare', 'all')))
        print(f'n = {len(ids)} | true molecule with no reference classes: {int((~stack(ref, ids).any(1)).sum())}')

import sys
if 'export_top_smiles' in sys.argv[1:]:
    out = set()
    for m in retrieval.query_ids('everything', ranker='mist'):
        out.update(retrieval.mist_dict[m][:2])
        out.add(retrieval.msid_to_smile[m])
    with open('data/oracle_cands/smiles.txt', 'w') as f:
        f.write('\n'.join(sorted(out)) + '\n')
    print(f'wrote {len(out)} SMILES to data/oracle_cands/smiles.txt')
    sys.exit(0)
if 'class_table' in sys.argv[1:]:
    run_class_table('everything')
    sys.exit(0)
import sys
if 'class_assignment' in sys.argv[1:]:
    run_class_assignment('everything')
    sys.exit(0)

for split in ['everything']: #, 'canopus_runnable', 'canopus_mces_runnable']:
    run_split(split, ranker='jestr')
    run_split(split, ranker='mist')
    run_class_sets(split)
    run_mist_vs_msc(split)

