
import pandas as pd
import numpy as np
import pickle
import json

import glob
import os

import tqdm
import seaborn as sns

import time

from sklearn.metrics import average_precision_score as APS
from matplotlib.colors import LogNorm

from rdkit import Chem
from rdkit.Chem.Draw import MolToImage
from rdkit.Chem.inchi import MolToInchiKey

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm

from src.notebook.progress import time_tqdm
from src.notebook.eval import Evaluate
from src.utils.eval import get_ontology_dict

from src.notebook.utils import save_figure

from sklearn.linear_model import LinearRegression



class Retrieval:

    def __init__(self, evaluator, valid_idx, gym_df, jestr_dict, cand_dict, mist_dict=None):
        self.evaluator = evaluator
        self.valid_idx = valid_idx
        self.jestr_dict = jestr_dict
        self.cand_dict = cand_dict
        self.mist_dict = mist_dict

        self.msid_to_smile = {}
        for smile, spec_id in gym_df[gym_df.fold == 'test'][['smiles', 'identifier']].to_numpy():
            self.msid_to_smile[spec_id] = smile

        self.gnn_thr = None
        self.smile_to_rep = None
        self.msid_to_pred_rep_canopus = None

        self.split_oracle_data = {}

    def calc_gnn_thr(self, gnn_val_pred, gnn_val_gt):

        gnn_val_pred = gnn_val_pred[:, self.valid_idx]
        gnn_val_gt = gnn_val_gt[:, self.valid_idx]

        best_thr = -1
        best_score = -1

        for i in tqdm.tqdm(range(1000)):
            thr = i*0.001
            pred_decision = gnn_val_pred > thr
            gt_decision = gnn_val_gt > 0.5

            full_acc = np.all(pred_decision == gt_decision, axis=1)
            score = np.mean(full_acc)

            if score > best_score:
                best_score = score
                best_thr = thr

        gnn_thr = best_thr
        self.gnn_thr = gnn_thr

    def obtain_gnn_prediction(self, gcn_pred_path):
        our_cols = None
        perm = None

        smile_to_rep = {}

        df_iter = pd.read_csv(gcn_pred_path, sep='\t', chunksize=10_000)

        for curr_df in tqdm.tqdm(df_iter, total=111):
            if our_cols is None:
                our_cols = list(curr_df.columns)
                perm = [self.evaluator.class_to_idx[curr_col] for curr_col in our_cols if curr_col in self.evaluator.class_to_idx]

            for i,row in curr_df.iterrows():
                curr_smile = row['smiles']

                mol_rep = row.to_numpy()[perm].reshape((1, -1))
                smile_to_rep[curr_smile] = mol_rep[:, self.valid_idx]

        self.smile_to_rep = smile_to_rep

    def prepare_canopus(self):
        canopus_preds, canopus_gts, ms_ids = self.evaluator.get_canopus_preds_gts('canopus_runnable', get_probs=False)

        canopus_preds = canopus_preds[:, self.valid_idx]
        canopus_gts = canopus_gts[:, self.valid_idx]

        msid_to_pred_rep_canopus = {curr_ms_id:curr_pred for curr_ms_id, curr_pred in zip(ms_ids, canopus_preds)}

        self.msid_to_pred_rep_canopus = msid_to_pred_rep_canopus

    def show_split_stats(self, split_type):
        print('num cases:', len(self.evaluator.test_idx[split_type]))
        print('total cases:', len(self.evaluator.test_idx['everything']))
        print(f"percent: {round(100*len(self.evaluator.test_idx[split_type])/len(self.evaluator.test_idx['everything']), 2)}%")

    def rank_canopus_filter(self, split_type, use_or):
        rank_list = []
        msid_list = []
        is_hit = [] # was target molecule kept by filter (excluding fall back when no candidates are matched)
        num_cand_list = [] # number of candidates (prior to fall back when no candidates are matched)

        for ms_id in (pbar := tqdm.tqdm(self.jestr_dict)):
            if ms_id not in self.evaluator.test_idx[split_type]:
                continue

            tar_smile = self.msid_to_smile[ms_id]

            if ms_id not in self.msid_to_pred_rep_canopus:
                rank = self.jestr_dict[ms_id].index(tar_smile) + 1
            else:
                cand_smiles = np.vstack([self.smile_to_rep[cand_smile].reshape((1, -1)) > self.gnn_thr for cand_smile in self.jestr_dict[ms_id]])
                mask_ubq = np.all(cand_smiles, axis=0)

                curr_pred = self.msid_to_pred_rep_canopus[ms_id].flatten() > 0.5
                curr_pred[mask_ubq] = False

                tar_cls = list(np.where(curr_pred)[0])

                keep_cands = []
                for j,cand_smile in enumerate(self.jestr_dict[ms_id]):
                    curr_gt = self.smile_to_rep[cand_smile].flatten()
                    curr_gt = curr_gt > self.gnn_thr
                    if use_or:
                        is_keep = np.any(curr_gt[tar_cls]) or len(tar_cls) == 0
                    else:
                        is_keep = np.all(curr_gt[tar_cls]) or len(tar_cls) == 0

                    if is_keep:
                        keep_cands.append(cand_smile)

                is_hit.append(tar_smile in keep_cands)
                num_cand_list.append(len(keep_cands))

                if len(keep_cands) == 0:
                    keep_cands = self.jestr_dict[ms_id]

                if tar_smile in keep_cands:
                    rank = 1 + keep_cands.index(tar_smile)
                elif tar_smile not in keep_cands:
                    rank = 99999

            rank_list.append(rank)
            msid_list.append(ms_id)
            pbar.set_postfix_str('rank@1: %.4f'%(np.sum(np.array(rank_list) <=1)/len(rank_list)))

        rank_list = np.array(rank_list)
        is_hit = np.array(is_hit)
        num_cand_list = np.array(num_cand_list)
        return rank_list, is_hit, num_cand_list

    def rank_oracle_filter(self, split_type, use_or, ms_ids, oracle_gt, ranker='jestr'):
        ranker_dict = self.jestr_dict if ranker == "jestr" else self.mist_dict

        oracle_gt = oracle_gt[:, self.valid_idx]
        msid_to_oracle = {curr_ms_id:curr_pred for curr_ms_id, curr_pred in zip(ms_ids, oracle_gt)}

        rank_list = []
        num_cand_list = [] # original number of candidates
        num_cand_filter = [] # number of candidates after filtering, not counting when no candidates are found
        is_hit = [] # was the target kept (not counting fallback when no candidates are matched)

        for ms_id in (pbar := tqdm.tqdm(ranker_dict)):
            if ms_id not in self.evaluator.test_idx[split_type]:
                continue

            tar_smile = self.msid_to_smile[ms_id]


            cand_smiles = np.vstack([self.smile_to_rep[cand_smile].reshape((1, -1)) > self.gnn_thr for cand_smile in ranker_dict[ms_id]])
            mask_ubq = np.all(cand_smiles, axis=0)

            curr_pred = msid_to_oracle[ms_id].flatten() > 0.5
            curr_pred[mask_ubq] = False

            tar_cls = list(np.where(curr_pred)[0])

            keep_cands = []
            for j,cand_smile in enumerate(ranker_dict[ms_id]):
                curr_gt = self.smile_to_rep[cand_smile].flatten()
                curr_gt = curr_gt > self.gnn_thr
                if use_or:
                    is_keep = np.any(curr_gt[tar_cls]) or len(tar_cls) == 0
                else:
                    is_keep = np.all(curr_gt[tar_cls]) or len(tar_cls) == 0

                if is_keep:
                    keep_cands.append(cand_smile)

            num_cand_list.append(len(self.cand_dict[tar_smile]))
            num_cand_filter.append(len(keep_cands))
            is_hit.append(tar_smile in keep_cands)

            if len(keep_cands) == 0:
                keep_cands = ranker_dict[ms_id]

            if tar_smile in keep_cands:
                rank = 1 + keep_cands.index(tar_smile)
            elif tar_smile not in keep_cands:
                rank = 99999

            rank_list.append(rank)
            pbar.set_postfix_str('rank@1: %.4f'%(np.sum(np.array(rank_list) <=1)/len(rank_list)))

        if use_or:
            split_oracle_header = (split_type, 'or')
        else:
            split_oracle_header = (split_type, 'and')

        self.split_oracle_data[split_oracle_header] = {
            'num_cand_list' : np.array(num_cand_list),
            'num_cand_filter' : np.array(num_cand_filter),
            'is_hit' : np.array(is_hit)
        }

        rank_list = np.array(rank_list)
        is_hit = np.array(is_hit)
        num_cand_list = np.array(num_cand_list)

        return rank_list, is_hit, num_cand_list

    def rank_jestr(self, split_type):
        rank_list = []

        for ms_id in (pbar := tqdm.tqdm(self.jestr_dict)):
            if ms_id not in self.evaluator.test_idx[split_type]:
                continue

            tar_smile = self.msid_to_smile[ms_id]
            rank = self.jestr_dict[ms_id].index(tar_smile) + 1
            rank_list.append(rank)
            pbar.set_postfix_str('rank@1: %.4f'%(np.sum(np.array(rank_list) <=1)/len(rank_list)))

        rank_list = np.array(rank_list)

        return rank_list

    def rank_mist(self, split_type):
            rank_list = []
    
            for ms_id in (pbar := tqdm.tqdm(self.mist_dict)):
                if ms_id not in self.evaluator.test_idx[split_type]:
                    continue
    
                tar_smile = self.msid_to_smile[ms_id]
                rank = self.mist_dict[ms_id].index(tar_smile) + 1
                rank_list.append(rank)
                pbar.set_postfix_str('rank@1: %.4f'%(np.sum(np.array(rank_list) <=1)/len(rank_list)))
    
            rank_list = np.array(rank_list)
    
            return rank_list

    def get_model_thr(self, val_pred, val_gt):

        best_thr = -1
        best_score = -1

        for i in tqdm.tqdm(range(1000)):
            thr = i*0.001
            pred_decision = val_pred > thr
            gt_decision = val_gt > 0.5

            full_acc = np.all(pred_decision == gt_decision, axis=1)
            score = np.mean(full_acc)

            if score > best_score:
                best_score = score
                best_thr = thr

        return best_thr



    def rank_model_filter(self, split_type, use_or, path_test_pred, path_val_pred, ranker='jestr'):
        assert ranker in ('jestr', 'mist')
        ranker_dict = self.jestr_dict if ranker == 'jestr' else self.mist_dict

        model_preds, model_gts, ms_ids = self.evaluator.get_preds_gts(path_test_pred, split_type)
        model_preds = model_preds[:, self.valid_idx]
        model_gts = model_gts[:, self.valid_idx]

        msid_to_pred_rep = {curr_ms_id:curr_pred for curr_ms_id, curr_pred in zip(ms_ids, model_preds)}

        val_preds, val_gts, val_ms_ids = self.evaluator.get_preds_gts(path_val_pred, 'everything')
        val_preds = val_preds[:, self.valid_idx]
        val_gts = val_gts[:, self.valid_idx]

        model_thr = self.get_model_thr(val_preds, val_gts)


        rank_list = []
        msid_list = []
        is_hit = [] # was target molecule kept by filter (excluding fall back when no candidates are matched)
        num_cand_list = [] # number of candidates (prior to fall back when no candidates are matched)

        for ms_id in (pbar := tqdm.tqdm(ranker_dict)):
            if ms_id not in self.evaluator.test_idx[split_type]:
                continue

            tar_smile = self.msid_to_smile[ms_id]

            cand_smiles = np.vstack([self.smile_to_rep[cand_smile].reshape((1, -1)) > self.gnn_thr for cand_smile in ranker_dict[ms_id]])
            mask_ubq = np.all(cand_smiles, axis=0)
            mask_none = ~np.any(cand_smiles, axis=0)

            curr_pred = msid_to_pred_rep[ms_id].flatten() > model_thr
            curr_pred[mask_ubq] = False
            curr_pred[mask_none] = False
            tar_cls = list(np.where(curr_pred)[0])

            keep_cands = []
            for j,cand_smile in enumerate(ranker_dict[ms_id]):
                curr_gt = self.smile_to_rep[cand_smile].flatten()
                curr_gt = curr_gt > self.gnn_thr

                if use_or:
                    is_keep = np.any(curr_gt[tar_cls]) or len(tar_cls) == 0
                else:
                    is_keep = np.all(curr_gt[tar_cls]) or len(tar_cls) == 0

                if is_keep:
                    keep_cands.append(cand_smile)

            is_hit.append(tar_smile in keep_cands)
            num_cand_list.append(len(keep_cands))

            if len(keep_cands) == 0:
                keep_cands = ranker_dict[ms_id]

            if tar_smile in keep_cands:
                rank = 1 + keep_cands.index(tar_smile)
            elif tar_smile not in keep_cands:
                rank = 99999

            rank_list.append(rank)
            msid_list.append(ms_id)
            pbar.set_postfix_str('rank@1: %.4f'%(np.sum(np.array(rank_list) <=1)/len(rank_list)))

        rank_list = np.array(rank_list)
        is_hit = np.array(is_hit)
        num_cand_list = np.array(num_cand_list)

        return rank_list, is_hit, num_cand_list



    # ------------------------------------------------------------------
    # Class-set filtering. Three sources for the query class set, all as boolean
    # arrays over the valid_idx classes:
    #   true : ClassyFire labels of the true molecule (oracle)
    #   msc  : MSClassifier predictions, binarized at the val-fitted model_thr
    #   mist : GCN-predicted classes of MIST's rank-1 candidate, binarized at gnn_thr
    # All three go through rank_class_set_filter, so only the source of the set differs.
    # ------------------------------------------------------------------

    def get_true_class_sets(self, path_test_pred, split_type):
        _, gts, ms_ids = self.evaluator.get_preds_gts(path_test_pred, split_type)
        gts = gts[:, self.valid_idx] > 0.5
        return {curr_ms_id: curr_gt for curr_ms_id, curr_gt in zip(ms_ids, gts)}

    def get_msc_class_sets(self, path_test_pred, path_val_pred, split_type):
        preds, _, ms_ids = self.evaluator.get_preds_gts(path_test_pred, split_type)
        preds = preds[:, self.valid_idx]

        val_preds, val_gts, _ = self.evaluator.get_preds_gts(path_val_pred, 'everything')
        model_thr = self.get_model_thr(val_preds[:, self.valid_idx], val_gts[:, self.valid_idx])
        print('model_thr:', model_thr)

        preds = preds > model_thr
        return {curr_ms_id: curr_pred for curr_ms_id, curr_pred in zip(ms_ids, preds)}

    def get_mist_class_sets(self, split_type):
        test_ids = set(self.evaluator.test_idx[split_type])
        msid_to_cls = {}
        for ms_id, ranked_smiles in self.mist_dict.items():
            if ms_id not in test_ids:
                continue
            top_smile = ranked_smiles[0]
            msid_to_cls[ms_id] = self.smile_to_rep[top_smile].flatten() > self.gnn_thr
        return msid_to_cls

    def get_true_gcn_class_sets(self, split_type):
        """GCN-predicted classes of the true molecule, labeled exactly like every candidate."""
        test_ids = set(self.evaluator.test_idx[split_type])
        msid_to_cls = {}
        for ms_id in self.mist_dict:
            if ms_id not in test_ids:
                continue
            tar_smile = self.msid_to_smile[ms_id]
            msid_to_cls[ms_id] = self.smile_to_rep[tar_smile].flatten() > self.gnn_thr
        return msid_to_cls

    def query_ids(self, split_type, ranker='mist'):
        """ms_ids in the exact order the rank_* loops visit them (aligns with their returned arrays)."""
        ranker_dict = self.jestr_dict if ranker == 'jestr' else self.mist_dict
        test_ids = set(self.evaluator.test_idx[split_type])
        return [ms_id for ms_id in ranker_dict if ms_id in test_ids]

    def get_mist_class_sets_excl_true(self, split_type):
        """GCN-predicted classes of MIST's best-ranked candidate that is not the true molecule
        (simulates the true molecule being absent from the candidate list).
        Queries whose only candidate is the true molecule are skipped."""
        test_ids = set(self.evaluator.test_idx[split_type])
        msid_to_cls = {}
        num_skipped = 0
        for ms_id, ranked_smiles in self.mist_dict.items():
            if ms_id not in test_ids:
                continue
            tar_smile = self.msid_to_smile[ms_id]
            best_other = next((s for s in ranked_smiles if s != tar_smile), None)
            if best_other is None:
                num_skipped += 1
                continue
            msid_to_cls[ms_id] = self.smile_to_rep[best_other].flatten() > self.gnn_thr
        print(f'{num_skipped} queries skipped (true molecule is the only candidate)')
        return msid_to_cls

    def rank_class_set_filter(self, split_type, use_or, msid_to_cls, ranker='jestr'):
        """Same filter as rank_model_filter (mask_ubq + mask_none pruning, AND/OR,
        fallback to the full list when nothing passes), but the query class set is
        passed in directly. Queries with no class set are left unfiltered."""
        assert ranker in ('jestr', 'mist')
        ranker_dict = self.jestr_dict if ranker == 'jestr' else self.mist_dict
        test_ids = set(self.evaluator.test_idx[split_type])

        rank_list = []
        is_hit = [] # was target molecule kept by filter (excluding fall back when no candidates are matched)
        num_cand_list = [] # number of candidates (prior to fall back when no candidates are matched)
        num_no_set = 0

        for ms_id in (pbar := tqdm.tqdm(ranker_dict)):
            if ms_id not in test_ids:
                continue

            tar_smile = self.msid_to_smile[ms_id]
            cands = ranker_dict[ms_id]

            cand_cls = np.vstack([self.smile_to_rep[cand_smile].reshape((1, -1)) > self.gnn_thr for cand_smile in cands])
            mask_ubq = np.all(cand_cls, axis=0)
            mask_none = ~np.any(cand_cls, axis=0)

            if ms_id in msid_to_cls:
                curr_set = np.array(msid_to_cls[ms_id], dtype=bool).flatten().copy()
            else:
                curr_set = np.zeros(cand_cls.shape[1], dtype=bool)
                num_no_set += 1
            curr_set[mask_ubq] = False
            curr_set[mask_none] = False
            tar_cls = np.where(curr_set)[0]

            if len(tar_cls) == 0:
                keep = np.ones(len(cands), dtype=bool)
            elif use_or:
                keep = np.any(cand_cls[:, tar_cls], axis=1)
            else:
                keep = np.all(cand_cls[:, tar_cls], axis=1)
            keep_cands = [cand_smile for cand_smile, k in zip(cands, keep) if k]

            is_hit.append(tar_smile in keep_cands)
            num_cand_list.append(len(keep_cands))

            if len(keep_cands) == 0:
                keep_cands = cands

            if tar_smile in keep_cands:
                rank = 1 + keep_cands.index(tar_smile)
            else:
                rank = 99999

            rank_list.append(rank)
            pbar.set_postfix_str('rank@1: %.4f'%(np.sum(np.array(rank_list) <=1)/len(rank_list)))

        if num_no_set > 0:
            print(f'{num_no_set} queries had no class set (left unfiltered)')

        return np.array(rank_list), np.array(is_hit), np.array(num_cand_list)

    def class_set_overlap(self, sets_a, sets_ref, split_type):
        """Agreement of sets_a with sets_ref (e.g. msc or mist vs true), raw sets before pruning."""
        test_ids = set(self.evaluator.test_idx[split_type])
        jac, prec, rec, exact = [], [], [], []
        for ms_id, ref in sets_ref.items():
            if ms_id not in test_ids or ms_id not in sets_a:
                continue
            a = np.asarray(sets_a[ms_id], dtype=bool).flatten()
            ref = np.asarray(ref, dtype=bool).flatten()
            inter = np.sum(a & ref)
            union = np.sum(a | ref)
            jac.append(inter / union if union > 0 else 1.0)
            prec.append(inter / a.sum() if a.sum() > 0 else np.nan)
            rec.append(inter / ref.sum() if ref.sum() > 0 else np.nan)
            exact.append(np.array_equal(a, ref))

        print('n:', len(jac))
        print('mean jaccard:', round(float(np.mean(jac)), 3))
        print('mean precision:', round(float(np.nanmean(prec)), 3))
        print('mean recall:', round(float(np.nanmean(rec)), 3))
        print('exact match:', round(float(np.mean(exact)), 3))
        print('mean set size:', round(float(np.mean([np.sum(sets_a[m]) for m in sets_ref if m in test_ids and m in sets_a])), 2))

    def show_rank(self, rank_list, is_hit=None, num_cand_list=None):
        rank_1 = np.sum(rank_list <= 1)/len(rank_list)
        rank_5 = np.sum(rank_list <= 5)/len(rank_list)
        rank_20 = np.sum(rank_list <= 20)/len(rank_list)
        rank_256 = np.sum(rank_list <= 256)/len(rank_list)

        print('rank@1:', round(rank_1, 3))
        print('rank@5:', round(rank_5, 3))
        print('rank@20:', round(rank_20, 3))
        print('rank@256:', round(rank_256, 3))

        if is_hit is not None:
            print('hit rate:', f'{round(100*np.mean(is_hit), 3)}%')
            print('num cands:', round(np.mean(num_cand_list[is_hit]), 3))

            return rank_1, rank_5, rank_20, rank_256, is_hit, num_cand_list
        else:
            return rank_1, rank_5, rank_20, rank_256

    def show_cand_stats(self, split_type):
        or_split_oracle_header = (split_type, 'or')
        and_split_oracle_header = (split_type, 'and')

        if or_split_oracle_header not in self.split_oracle_data:
            raise Exception(f'split_type = {split_type} and use_or = True, has not been run through rank_oracle filter, run this first')
        if and_split_oracle_header not in self.split_oracle_data:
            raise Exception(f'split_type = {split_type} and use_or = False, has not been run through rank_oracle filter, run this first')

        num_cand_list = self.split_oracle_data[or_split_oracle_header]['num_cand_list']
        num_cand_filter_or = self.split_oracle_data[or_split_oracle_header]['num_cand_filter']
        num_cand_filter_and = self.split_oracle_data[and_split_oracle_header]['num_cand_filter']

        mean_cand = np.mean(num_cand_list)
        std_cand = np.std(num_cand_list)

        mean_or_cand_filter = np.mean(num_cand_filter_or)
        std_or_cand_filter = np.std(num_cand_filter_or)

        mean_and_cand_filter = np.mean(num_cand_filter_and)
        std_and_cand_filter = np.std(num_cand_filter_and)

        print(f'Average candidate size (+- std dev.): {round(mean_cand, 2)}(+- {round(std_cand, 2)})')
        print()
        print(f'Average candidate size after OR filtering (+- std dev.): {round(mean_or_cand_filter, 2)} (+- {round(std_or_cand_filter, 2)})')
        print(f'Average candidate size after AND filtering (+- std dev.): {round(mean_and_cand_filter, 2)} (+- {round(std_and_cand_filter, 2)})')

    def plot_cand_summarized_violin(self, split_type, plot_file_name):
        """plot as set of barplots"""
        plt.rcParams['font.family'] = 'Times New Roman'

        BIG_FONT = 16
        AXES_FONT = 12
        FIG_NUM_FONT = 35
        R2_FONT = 10
        TEXT_FONT = 12

        seperation = 1
        width = 0.8

        OR_boxplots = []
        AND_boxplots = []

        bin_edges = [(1, 64), (65, 128), (129, 192), (193, 256)]

        is_hit_or = self.split_oracle_data[(split_type, 'or')]['is_hit']
        is_hit_and = self.split_oracle_data[(split_type, 'and')]['is_hit']
        num_cand_or = self.split_oracle_data[(split_type, 'or')]['num_cand_list']
        num_cand_and = self.split_oracle_data[(split_type, 'and')]['num_cand_list']
        num_cand_filter_or = self.split_oracle_data[(split_type, 'or')]['num_cand_filter']
        num_cand_filter_and = self.split_oracle_data[(split_type, 'and')]['num_cand_filter']

        for low_edge, high_edge in bin_edges:
            start_cand_bin = num_cand_or[(low_edge <= num_cand_or) & (num_cand_or <= high_edge)]
            or_filter_cand_bin = num_cand_filter_or[(low_edge <= num_cand_or) & (num_cand_or <= high_edge)]
            and_filter_cand_bin = num_cand_filter_and[(low_edge <= num_cand_or) & (num_cand_or <= high_edge)]

            #OR_boxplots.append(start_cand_bin-or_filter_cand_bin)
            #AND_boxplots.append(start_cand_bin-and_filter_cand_bin)
            OR_boxplots.append(or_filter_cand_bin)
            AND_boxplots.append(and_filter_cand_bin)
            #OR_boxplots.append(or_filter_cand_bin/start_cand_bin)
            #AND_boxplots.append(and_filter_cand_bin/start_cand_bin)

        OR_labels = [f"{low_edge}-{high_edge}" for low_edge, high_edge in bin_edges]
        AND_labels = [f"{low_edge}-{high_edge}" for low_edge, high_edge in bin_edges]
        labels = OR_labels + AND_labels

        positions = np.concatenate([
            np.arange(1, len(bin_edges)+1),
            seperation + np.arange(1, len(bin_edges)+1) + len(bin_edges)
        ])
        all_boxplots = OR_boxplots + AND_boxplots


        fig, ax = plt.subplots(figsize=(10*0.63, 6))

        vp = ax.violinplot(all_boxplots, positions=positions, widths=width, showmedians=False)
        for i,curr_body in enumerate(vp['bodies']):
            if i < len(OR_labels):
                curr_color = '#3268de'
            else:
                curr_color = '#ec8f8f'

            curr_body.set_facecolor(curr_color)
            curr_body.set_edgecolor(curr_color)
            curr_body.set_alpha(0.7)

        for part in ["cmins","cmaxes","cbars"]:
            vp[part].set_visible(False)

        for i,(curr_box_plot, curr_position) in enumerate(zip(all_boxplots, positions)):
            if i < len(OR_labels):
                curr_color = '#3268de'
            else:
                curr_color = '#ec8f8f'

            plt.plot([curr_position, curr_position], [min(curr_box_plot), max(curr_box_plot)], color=curr_color)
            plt.plot([curr_position-width/4, curr_position+width/4], [min(curr_box_plot), min(curr_box_plot)], color=curr_color)
            plt.plot([curr_position-width/4, curr_position+width/4], [max(curr_box_plot), max(curr_box_plot)], color=curr_color)




        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=45)

        # Make room for group labels
        plt.subplots_adjust(bottom=0.2)

        # Add group labels below the ticks
        ax.text(2.5, -0.15, "OR filtering", ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=TEXT_FONT)

        ax.text(7.5, -0.15, "AND filtering", ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=TEXT_FONT)

        ax.tick_params(axis='x', labelsize=AXES_FONT)
        ax.tick_params(axis='y', labelsize=AXES_FONT)

        plt.xlabel('Number of candidates, binned and before filtering', labelpad=25, fontsize=BIG_FONT)
        #plt.ylabel('Fraction of candidates retained (after/before)', fontsize=BIG_FONT)
        plt.ylabel('Number of candidates, after filtering', fontsize=BIG_FONT)
        #plt.ylabel('Number of candidates removed by filtering', fontsize=BIG_FONT)

        plt.tight_layout()
        save_figure(plot_file_name)

