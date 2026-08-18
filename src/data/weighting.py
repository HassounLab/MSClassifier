#TODO: remove all weighting except IgnoreConstantClass
#TODO: give better name to IgnoreConstantClass
import numpy as np
import tqdm
def _assert_valid_strata_to_idx(strata_to_idx):
    for i, curr_strata in enumerate(strata_to_idx):
        assert i == strata_to_idx[curr_strata]
class IgnoreConstantClass: # gives 0 weights to classes which are always true or always false
    def __init__(self, class_weight_dict, mol_class_data, min_samples=1):
        # min samples provides a tolerance of how close is a class to always same label before we say we ignore it
        _assert_valid_strata_to_idx(mol_class_data.strata_to_idx)
        self.mol_class_data = mol_class_data
        self.class_weight_dict = class_weight_dict
        self.positive_class_weight = None
        self.negative_class_weight = None
        self.min_samples = min_samples
    def __call__(self, force_recalculate=False):
        if (self.positive_class_weight is not None) and (self.negative_class_weight is not None) and (force_recalculate is False):
            return self.positive_class_weight, self.negative_class_weight
        self.positive_class_weight = []
        self.negative_class_weight = []
        for curr_strata in self.class_weight_dict:
            num_pos = self.class_weight_dict[curr_strata]
            num_neg = len(self.mol_class_data) - num_pos
            if num_pos < self.min_samples or num_neg < self.min_samples:
                if num_pos <= self.min_samples and num_neg <= self.min_samples:
                    pos_weight = -1
                    neg_weight = -1
                elif num_pos <= self.min_samples:
                    neg_weight = 1
                    pos_weight = -1
                elif num_neg <= self.min_samples:
                    pos_weight = 1
                    neg_weight = -1
            else:
                pos_weight = 1
                neg_weight = 1
            self.positive_class_weight.append(pos_weight)
            self.negative_class_weight.append(neg_weight)
        return self.positive_class_weight, self.negative_class_weight
class IgnoreConstantClassHierarchy:
    """
    Runs IgnoreConstantClass separately for each hierarchy level.
    Returns three pairs of pos/neg weights, one per level.
    """
    def __init__(self, mol_class_data, min_samples=1):
        assert mol_class_data.has_per_tier_wts, "Dataset must be in has_per_tier_wts"
        self.sc_ignorer  = IgnoreConstantClass(
            mol_class_data.sc_weight_dict,  mol_class_data, min_samples
        )
        self.cl_ignorer  = IgnoreConstantClass(
            mol_class_data.cl_weight_dict,  mol_class_data, min_samples
        )
        self.sub_ignorer = IgnoreConstantClass(
            mol_class_data.sub_weight_dict, mol_class_data, min_samples
        )
    def __call__(self):
        sc_pos,  sc_neg  = self.sc_ignorer()
        cl_pos,  cl_neg  = self.cl_ignorer()
        sub_pos, sub_neg = self.sub_ignorer()
        return (sc_pos, sc_neg), (cl_pos, cl_neg), (sub_pos, sub_neg)
