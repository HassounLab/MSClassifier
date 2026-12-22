# 1) get what AP is for all corresponding data in canopus and each evaluation
# 2) get what AP is but for data unseen in canopus training
# 3) get what AP is but for classes unseen in just canopus, just msgym, both, or seen in ...
# 4) compare AP across tiers, is subclass able to identify superclass?
# 5) compare AP pairwise, for which cases are better providing pairwise diff for distribution analysis
# 6) Are co-occuring classes co-occuring in predictions

import numpy as np
import pandas as pd
import pickle
import glob
import os

import torch
import tqdm

import ast

from src.analysis.progress import time_tqdm
from src.utils.eval import get_ontology_dict

from sklearn.metrics import average_precision_score as APS
from rdkit import Chem

from joblib import Parallel, delayed

class Evaluate:

    def __init__(self, gym_df, classyfire_data, path_obo, class_tier):
        """
        :param gym_df: data frame containing mass spec gym data
        :param classyfire_data: json data of all classyfire classifications
        :param path_obo: path of ontology obo file for classyfire
        :param class_tier: ontology tier of classes (1: Kingdom, 2: Superclass, 3: Class, 4: Subclass, etc.)
        """
        self.gym_df = gym_df
        self.classyfire_data = classyfire_data
        self.path_obo = path_obo
        self.class_tier = class_tier

        self.class_to_idx = None
        self.idx_to_class = None

        self.smile_to_spec_ids = None
        self.spec_to_smile = None
        self.smile2gt = None

        if not os.path.isfile(path_obo):
            raise Exception('Path not found in path_obo=%s'%path_obo)
        self.path_obo = path_obo

        self.test_idx = {}

        self.mces_split_spec = None
        self.canopus_prob_df = None
        self.canopus_pred_df = None

    def init_split_data(self, mces_split_spec):
        """
        Reads optional spectra file used for MCES split

        :param mces_split_spec: list of spectra ids which are 10 MCES split from CSI:FingerID training
        :type mces_split_spec: list of str
        """
        self.mces_split_spec = mces_split_spec


    def init_canopus_data(self, canopus_prob_df=None, canopus_pred_df=None):
        """
        Read files containing the canopus predictions

        :param canopus_prob_df: pandas dataframe of the CANOPUS predicted probabilities of each class
        :param canopus_pred_df: pandas datafraem of the CANOPUS predicted class labels
        """

        if ( canopus_prob_df is None ) and ( canopus_pred_df is None ):
            raise Exception('Either `canopus_prob_df` or `canopus_pred_df` parameter must be assigned')

        self.canopus_prob_df = canopus_prob_df
        self.canopus_pred_df = canopus_pred_df

    def setup(self):
        """ Calculates and extracts all class label representations
        """

        ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict(self.path_obo)

        all_class_names = []
        class_tier = self.class_tier if type(self.class_tier) == list else [self.class_tier]
        for curr_tier in class_tier:
            for ont_id in tier_to_id[curr_tier]:
                curr_class = ontology_dict_by_id[ont_id]['name']
                all_class_names.append(curr_class)

        self.class_to_idx = {curr_class:i for i, curr_class in enumerate(all_class_names)}
        self.idx_to_class = {self.class_to_idx[curr_class]:curr_class for curr_class in self.class_to_idx}

        #self.smile_to_spec_ids = self.test_df.groupby('smiles')['identifier'].apply(lambda e: [int(entry.split('ID')[1]) for entry in list(e)]).to_dict()
        self.smile_to_spec_ids = self.gym_df.groupby('smiles')['identifier'].apply(list).to_dict()

        self.spec_to_smile = {}
        for smile in self.smile_to_spec_ids:
            for i,spec_id in enumerate(self.smile_to_spec_ids[smile]):
                self.spec_to_smile[spec_id] = smile

        smile2gt = {}
        for smile in self.classyfire_data:
            curr_classes_idx = [ self.class_to_idx[curr_class] for curr_class in self.classyfire_data[smile]['Ancestors'] if curr_class in self.class_to_idx]
            curr_vec = np.zeros((1, len(self.class_to_idx)))
            curr_vec[0, curr_classes_idx] = 1

            smile2gt[smile] = curr_vec

        self.smile2gt = smile2gt

        if self.canopus_prob_df is not None:
            new_name = lambda name: ontology_dict_by_id['CHEMONTID:'+name.split(':')[1]]['name'] if name[:len('CHEMONT:')] == 'CHEMONT:' else name
            self.canopus_prob_df = self.canopus_prob_df.rename(columns=new_name)

    def _get_canopus_runnable(self, spec_ids, keep_runnable=True): # obtains all spectra in spec_ids, which canopus can run without error
        """ Given a subset of msgym spectra ids to obtain spectra ids which canopus can run on

        :param spec_ids: list of spectra ids to filter out for spectra which canopus can run on
        :param keep_runnable: When True, keep only runnable spectra. When False keep only unrunnable spectra
        """
        all_spec_ids = []
        counter = 0
        for i,row in self.canopus_pred_df.iterrows():
            spec_id = row['spec_id']
            smile = self.spec_to_smile[spec_id]


            if smile not in self.smile2gt:
                continue

            all_spec_ids.append(spec_id)

        runnable_spec_ids = set(all_spec_ids)

        is_runnable = lambda spec_id: spec_id in runnable_spec_ids
        drop_spec_id = lambda spec_id: is_runnable(spec_id) ^ keep_runnable # remove spec_id if runnable state is oppposite of filter criteria for runnable

        return [spec_id for spec_id in spec_ids if not drop_spec_id(spec_id) ]

    def get_disjoint_test(self, idx_type): # calculate split indexes of named idx_type
        #TODO: use new varaible for MCES to figure it out
        """

        everything: doesn't get a subset of data at all, uses all data provided
        canopus_runnable: all test spectra which canopus can run regardless seen or not
        canopus_mces_runnable (disjoint mces): all test spectra from smiles with 10 MCES away from CANOPUS training, must be runnable
        """
        already_calculated = idx_type in self.test_idx
        if already_calculated:
            return {}

        return_idx_dict = {}
        if idx_type == 'everything':
            return_idx_dict['everything'] = self.gym_df[self.gym_df.fold == 'test'].identifier.to_numpy().flatten().tolist()

        elif idx_type == 'canopus_runnable':
            return_idx_dict['canopus_runnable'] = self._get_canopus_runnable(self.gym_df[self.gym_df.fold == 'test'].identifier.to_numpy().flatten().tolist())

        elif idx_type == 'canopus_mces_runnable':
            return_idx_dict['canopus_mces_runnable'] = self.mces_split_spec

        else:
            raise Exception('inavlid idx_type=%s'%idx_type)

        return return_idx_dict

    def calculate_test_idx(self, idx_type):
        """ stores identifier strings list


        :param idx_type: specifies to calculates all test datapoints which canopus provides predictions for
        :type idx_type: str {'everything', 'canopus_runnable', 'canopus_mces_runnable'}
        """
        return_idx_dict = self.get_disjoint_test(idx_type)
        for curr_idx_type in return_idx_dict:
            self.test_idx[curr_idx_type] = return_idx_dict[curr_idx_type]

    def get_preds_gts(self, path, idx_type):
        with open(path, 'rb') as f:
            pred_df = pickle.load(f)

        if idx_type in self.test_idx:
            canopus_spec_id = self.test_idx[idx_type]
        else:
            raise Exception('idx_type=%s, was not initalized'%idx_type)

        spec_id_to_i = {spec_id:i for i,spec_id in enumerate(canopus_spec_id)}

        if idx_type != 'everything':
            valid_idx = [curr_spec_id in spec_id_to_i for curr_spec_id in pred_df['spec_id']]
            pred_df = pred_df.iloc[valid_idx].copy()
            reorder_sample_idx = np.argsort([spec_id_to_i[curr_spec_id] for curr_spec_id in pred_df['spec_id']])
            pred_df = pred_df.iloc[reorder_sample_idx].reset_index(drop=True)

        ordered_classes = [self.idx_to_class[i] for i in range(len(self.idx_to_class))]
        all_preds = pred_df[ordered_classes].to_numpy()
        all_gts = np.vstack([ self.smile2gt[self.spec_to_smile[spec_id]] for spec_id in pred_df['spec_id']])

        all_spec_ids = pred_df['spec_id'].to_numpy().flatten().tolist()

        return all_preds, all_gts, all_spec_ids


    def get_canopus_preds_gts(self, idx_type, get_probs=True):
        if idx_type in self.test_idx:
            canopus_spec_id = self.test_idx[idx_type]
        else:
            raise Exception('idx_type=%s, was not initalized'%idx_type)

        spec_id_to_i = {spec_id:i for i,spec_id in enumerate(canopus_spec_id)}

        all_preds = [None for i in range(len(spec_id_to_i))]
        all_gts = [None for i in range(len(spec_id_to_i))]
        all_spec_ids = [None for i in range(len(spec_id_to_i))]


        if get_probs:
            if self.canopus_prob_df is None:
                raise Exception('canopus_prob_df must be initalized!')

            for i,row in tqdm.tqdm(self.canopus_prob_df.iterrows(), total=len(self.canopus_prob_df)):
                spec_id = row['spec_id']
                smile = self.spec_to_smile[spec_id]

                gt_vec = self.smile2gt[smile]
                pred_vec = np.array([row[curr_class] if curr_class in row else 0 for curr_class in self.class_to_idx]).reshape(1, -1)

                if spec_id not in spec_id_to_i:
                    continue
                index = spec_id_to_i[spec_id]

                all_preds[index] = pred_vec
                all_gts[index] = gt_vec
                all_spec_ids[index] = spec_id
        else:
            if self.canopus_pred_df is None:
                raise Exception('canopus_pred_df must be initalized!')

            for i,row in tqdm.tqdm(self.canopus_pred_df.iterrows(), total=len(self.canopus_pred_df)):
                spec_id = row['spec_id']
                smile = self.spec_to_smile[spec_id]

                gt_vec = self.smile2gt[smile]
                curr_onts = [ curr_ont.strip() for curr_ont in row['ClassyFire#all classifications'].split(';')]
                pred_vec = np.array([1.0 if curr_class in curr_onts else 0.0 for curr_class in self.class_to_idx]).reshape(1, -1)

                if spec_id not in spec_id_to_i:
                    continue
                index = spec_id_to_i[spec_id]

                all_preds[index] = pred_vec
                all_gts[index] = gt_vec
                all_spec_ids[index] = spec_id

        all_preds = np.vstack(all_preds)
        all_gts = np.vstack(all_gts)
        all_spec_ids = np.array(all_spec_ids)

        return all_preds, all_gts, all_spec_ids

    def getAP(self, preds, gts, reduction='mean'):
        """
        :param reduction: how to summarize average precision of all predictions
        :type reduction: str {'mean', 'none'}

        """

        if reduction == 'mean':
            return  APS(gts, preds, average='samples')
        elif reduction == 'none':
            return [APS(gts[i:i+1], preds[i:i+1], average='samples') for i in range(gts.shape[0])]
        else:
            raise Exception('Unknown reduction=%s'%reduction)

    def getBCE(self, preds, gts, reduction='mean'):
        bce_loss = torch.nn.BCELoss()
        return bce_loss(torch.tensor(preds), torch.tensor(gts)).numpy()

        bce_loss = torch.nn.BCELoss(reduction='none')
        loss_v = bce_loss(torch.tensor(preds), torch.tensor(gts))

        #loss_v = torch.sum(loss_v, dim=1)
        loss_v = torch.mean(loss_v, dim=1)

        if reduction == 'mean':
            return torch.mean(loss_v).numpy()
        elif reduction == 'none':
            return loss_v.numpy()
        else:
            raise Exception('Unknown reduction=%s'%reduction)

    def getRank(self, preds, gts, exclude_other_gt=True):
        """

        :rtype: list of dict
        """


        batch_idx, class_idx = np.where(gts > 0.5)
        rank_list = [{} for i in range(1+np.max(batch_idx))]
        idx_to_class = {self.class_to_idx[curr_class]: curr_class for curr_class in self.class_to_idx}

        sort_idx = np.argsort(-preds, axis=1)

        for curr_batch, curr_class_id in zip(batch_idx, class_idx):
            curr_rank = np.where(sort_idx[curr_batch, :] == curr_class_id)[0][0] + 1

            curr_class = idx_to_class[curr_class_id]
            rank_list[curr_batch][curr_class] = curr_rank


        if exclude_other_gt:
            for i in range(len(rank_list)):
                rank_dict = rank_list[i]

                ranks = np.sort([rank_dict[curr_class] for curr_class in rank_dict])
                keys = [curr_class for curr_class in rank_dict]
                for curr_class in keys:
                    curr_rank = rank_dict[curr_class]
                    num_other_gt_rank = np.sum(ranks < curr_rank)
                    rank_dict[curr_class] -= num_other_gt_rank

        return rank_list

    def getPrecision(self, preds, gts, reduction='mean'):
        rank_pred_idx = np.argsort(-preds, axis=1)
        batch_idx = np.repeat(np.arange(rank_pred_idx.shape[0]), rank_pred_idx.shape[1])
        rank_pred_idx = rank_pred_idx.flatten()

        gts_ranked_by_pred = gts[batch_idx, rank_pred_idx].reshape(gts.shape)
        num_gts = np.sum(gts_ranked_by_pred > 0.5, axis=1)

        class_idx = np.arange(gts.shape[1]).reshape((1, -1))
        class_idx = np.repeat(class_idx, gts.shape[0], axis=0)

        target_in_top_k = (gts_ranked_by_pred > 0.5) & (class_idx < num_gts.reshape(-1, 1))
        num_tar_top_k = np.sum(target_in_top_k, axis=1)

        prec = num_tar_top_k/num_gts

        if reduction == 'mean':
            prec = prec[num_gts > 0]
            return np.mean(prec)
        elif reduction == 'none':
            prec[num_gts <= 0] = -1
            return prec

def get_metrics(evaluator, all_preds, all_gts, valid_idx=None, valid_canopus_idx=None, bootstrap=False):
    """
    :param valid_idx: binary mask of which classes has been seen by our model
    :param valid_canopus_idx: binary mask of which classes does CANOPUS have predictions on
    """

    # Apply mask
    if valid_idx is None:
        valid_idx = np.all(all_preds >= 0, axis=0)

    if valid_canopus_idx is not None:
        macro_idx = valid_idx & valid_canopus_idx & (np.any(all_gts >= 0.5, axis=0))
        sample_idx = valid_idx & valid_canopus_idx
    else:
        macro_idx = valid_idx & (np.any(all_gts >= 0.5, axis=0))
        sample_idx = valid_idx

    if not bootstrap:
        ap_samples, ap_macro, prec = compute_metrics_for_samples(evaluator, all_preds, all_gts, macro_idx, sample_idx)

        print('ap samples:', round(ap_samples, 3))
        print('ap macro:', round(ap_macro, 3))
        print('Precision:', round(prec,3))

        return valid_idx, ap_samples, ap_macro, prec

    else:
        n_bootstrap = 1000

        def _one_boot(seed, all_preds, all_gts, macro_idx, sample_idx, evaluator):
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, all_preds.shape[0], size=all_preds.shape[0])
            return compute_metrics_for_samples(evaluator, all_preds[idx], all_gts[idx], macro_idx, sample_idx)

        boot_results = Parallel(n_jobs=-1, prefer="threads")(
            delayed(_one_boot)(i, all_preds, all_gts, macro_idx, sample_idx, evaluator)
            for i in range(n_bootstrap)
        )

        ap_samples_list = [r[0] for r in boot_results]
        ap_macro_list = [r[1] for r in boot_results]
        prec_list = [r[2] for r in boot_results]

        ap_samples, ap_macro, prec = compute_metrics_for_samples(
            evaluator, all_preds, all_gts, macro_idx, sample_idx
        )

        ap_samples_ci = (np.percentile(ap_samples_list, 2.5), np.percentile(ap_samples_list, 97.5))
        ap_macro_ci = (np.percentile(ap_macro_list, 2.5), np.percentile(ap_macro_list, 97.5))
        prec_ci = (np.percentile(prec_list, 2.5), np.percentile(prec_list, 97.5))

        print(f'ap samples: {round(ap_samples, 3)} [{round(ap_samples_ci[0], 3)}, {round(ap_samples_ci[1], 3)}]')
        print(f'ap macro:   {round(ap_macro, 3)} [{round(ap_macro_ci[0], 3)}, {round(ap_macro_ci[1], 3)}]')
        print(f'Precision:  {round(prec, 3)} [{round(prec_ci[0], 3)}, {round(prec_ci[1], 3)}]')

        return valid_idx, ap_samples, ap_macro, prec, ap_samples_ci, ap_macro_ci, prec_ci


def compute_metrics_for_samples(evaluator, all_preds, all_gts, macro_idx, sample_idx):
    num_gt = all_gts.sum(axis=1)
    
    macro_preds = np.ascontiguousarray(all_preds[num_gt > 0][:, macro_idx])
    macro_gts = np.ascontiguousarray(all_gts[num_gt > 0][:, macro_idx])

    sample_preds = np.ascontiguousarray(all_preds[num_gt > 0][:, sample_idx])
    sample_gts = np.ascontiguousarray(all_gts[num_gt > 0][:, sample_idx])

    ap_samples = APS(sample_gts, sample_preds, average='samples')
    ap_macro = APS(macro_gts, macro_preds, average='macro')

    # Ensure we compute sample_num_gt post filtering (APS handles skip samples internally)
    sample_num_gt = sample_gts.sum(axis=1)
    prec = evaluator.getPrecision(
        np.ascontiguousarray(sample_preds[sample_num_gt > 0]),
        np.ascontiguousarray(sample_gts[sample_num_gt > 0])
    )

    return ap_samples, ap_macro, prec


def percent_change(start, target):
    return 100*(target-start)/start

class PlotScores:

    BAR_COLOR = np.array([0.12156862745098039, 0.4666666666666667, 0.7058823529411765])*0.8 + np.array([1.0, 1.0, 1.0])*0.2

    @staticmethod
    def plot_score_hist(ax, score_dict):
        """
        :param score_dict: dictionary for each ontology a scalar score representing the evaluation of a model on that ontology
        """

        counts, bin_values, _ = ax.hist(list(score_dict.values()), 20, rwidth=0.9, color=tuple(PlotScores.BAR_COLOR))
        return counts, bin_values

    @staticmethod
    def plot_scatter_counts_log(ax, score_dict, count_dict):
        """
        :param score_dict: dictionary for each ontology a scalar score representing the evaluation of a model on that ontology
        :param count_dict: dictionary for each ontology, how often that ontology appears
        """

        class_list = np.array([curr_class for curr_class in score_dict])

        x_counts = np.array([count_dict[curr_class] if curr_class in count_dict else 0 for curr_class in class_list])
        y_score = np.array([score_dict[curr_class] for curr_class in class_list])

        not_seen_mask = x_counts == 0

        x_log_counts = np.log(x_counts)
        x_log_counts[not_seen_mask] = 0

        linear_log_model = LinearRegression().fit(x_log_counts.reshape((-1, 1)), y_score.reshape((-1, 1)))
        log_r2_score = linear_log_model.score(x_log_counts.reshape((-1, 1)), y_score.reshape((-1, 1)))

        max_count = np.max(x_counts)
        linear_model = LinearRegression().fit(x_counts.reshape((-1,1))/max_count, y_score.reshape((-1, 1)))
        r2_score = linear_model.score(x_counts.reshape((-1, 1))/max_count, y_score.reshape((-1, 1)))

        log_coef = linear_log_model.coef_[0][0]
        log_intercept = linear_log_model.intercept_[0]

        max_score = np.max(y_score)
        count_at_max_score = ( (max_score - log_intercept) / log_coef)
        fit_line = ax.plot([0, np.exp(count_at_max_score)], [log_intercept, max_score], color='k')

        ax.scatter(x_counts, y_score, s=3, color=tuple(PlotScores.BAR_COLOR))
        ax.set_xscale('symlog')
        ax.set_ylim([-0.01, 1.1])
        ax.set_xlim([0, np.max(x_counts)+10])

        return r2_score, log_r2_score, fit_line[0]

    @staticmethod
    def plot_top_k_class_scores(ax, class_to_idx, all_preds, all_gts, score_fn, count_dict, K):
        """
        :param score_fn: a function that given subset of preds and gts calculates the score
        :param K: specifies up to how many top most seen classes will be removed in the plot
        """

        idx_to_class = {class_to_idx[curr_class]:curr_class for curr_class in class_to_idx}

        x_top_k = []
        y_score_at_k = []

        class_counts = np.array([class_count[idx_to_class[class_i]] if idx_to_class[class_i] in count_dict else 0 for class_i in range(len(idx_to_class))])
        sort_idx = np.argsort(class_counts)[::-1]

        valid_idx = np.ones((all_preds.shape[1],)).astype(bool)

        for curr_k in range(K+1):
            curr_valid_idx = valid_idx | valid_idx # make a copy
            curr_valid_idx[sort_idx[:curr_k]] = False

            curr_preds = all_preds.T[curr_valid_idx].T
            curr_gts = all_gts.T[curr_valid_idx].T

            curr_preds = np.ascontiguousarray(curr_preds)
            curr_gts = np.ascontiguousarray(curr_gts)

            has_gt = np.any(curr_gts > 0.5, axis=1)

            curr_preds = curr_preds[has_gt]
            curr_gts = curr_gts[has_gt]

            curr_preds = np.ascontiguousarray(curr_preds)
            curr_gts = np.ascontiguousarray(curr_gts)

            x_top_k.append(curr_k)
            y_score_at_k.append(score_fn(curr_gts, curr_preds))

        ax.bar(x_top_k, y_score_at_k, color=tuple(PlotScores.BAR_COLOR))

class MetricTable:

    AP_SAMPLE_NAME = 'AP (sample)'
    AP_MACRO_NAME = 'AP (macro)'
    PRECISION_NAME = 'Precision'

    def __init__(self, evaluator):
        self.metric_table = {}
        self.evaluator = evaluator

    def eval_model(self, name, preds, gts, hparam=None, folder_name=None, hparam_config=None): # use hparam dict of config, otherwise use name of target folder and saved hparams.yaml data
        valid_idx = np.any(gts > 0.5, axis=0) & np.all(preds >= 0, axis=0)

        subset_preds = np.ascontiguousarray(preds[:, valid_idx])
        subset_gts = np.ascontiguousarray(gts[:, valid_idx])

        num_gt = gts.sum(axis=1)

        ap_samples = APS(subset_gts[num_gt > 0], subset_preds[num_gt > 0], average='samples')
        ap_macro = APS(subset_gts[num_gt > 0], subset_preds[num_gt > 0], average='macro')
        prec = self.evaluator.getPrecision(subset_preds[num_gt > 0], subset_gts[num_gt > 0])

        self.metric_table[name] = {}


        if hparam is None:
            hparam = {}

            start_idx = []
            end_idx = []
            for possible_key in hparam_config:
                possible_key = "_"+possible_key + "="
                if possible_key in folder_name:

                    start_idx.append(folder_name.index(possible_key))
                    end_idx.append(len(possible_key) + folder_name.index(possible_key))

            start_idx = np.array(start_idx)
            end_idx = np.array(end_idx)
            sort_i = np.argsort(start_idx)

            start_idx = start_idx[sort_i]
            end_idx = end_idx[sort_i]

            for i in range(len(start_idx)):
                key_start = start_idx[i]
                key_end = end_idx[i]
                if i == len(start_idx)-1:
                    value_end = len(folder_name)
                else:
                    value_end = start_idx[i+1]

                hparam[folder_name[key_start+1:key_end-1]] = float(folder_name[key_end:value_end])

        for key in hparam:
            self.metric_table[name][key] = hparam[key]




        self.metric_table[name][MetricTable.AP_SAMPLE_NAME] = round(ap_samples, 3)
        self.metric_table[name][MetricTable.AP_MACRO_NAME] = round(ap_macro, 3)
        self.metric_table[name][MetricTable.PRECISION_NAME] = round(prec, 3)

    def create_table(self):
        first_dict = self.metric_table[list(self.metric_table.keys())[0]]
        metric_names = [MetricTable.AP_SAMPLE_NAME, MetricTable.AP_MACRO_NAME, MetricTable.PRECISION_NAME]
        hparam = [key for key in first_dict if key not in metric_names]

        df = {'name':[]}
        for key in hparam:
            df[key] = []
        for name in metric_names:
            df[name] = []

        for name in self.metric_table:
            df['name'].append(name)
            for key in self.metric_table[name]:
                df[key].append(self.metric_table[name][key])

        return pd.DataFrame(df)



