import torch
import torch.nn as nn
from massspecgym.models.base import Stage



class AsymmetricLoss:
    """
    Asymmetric Loss for multi-label classification.
    Down-weights easy negatives aggressively while preserving gradient signal for positives.
    Reference: Ben-Baruch et al. 2021 (https://arxiv.org/abs/2009.14119)
    """
    def __init__(self, gamma_neg=4, gamma_pos=0, margin=0.05, eps=1e-8):
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.margin = margin
        self.eps = eps

    def __call__(self, probs, targets):
        """
        :param probs: sigmoid probabilities [B, C]
        :param targets: binary ground truth [B, C]
        :returns: per-element loss [B, C]
        """
        # Shift negative probabilities down by margin, clip to [0,1]
        probs_neg = (probs - self.margin).clamp(min=0)

        # Log probabilities for pos and neg
        log_pos = torch.log(probs.clamp(min=self.eps))
        log_neg = torch.log((1.0 - probs_neg).clamp(min=self.eps))

        # Basic BCE terms
        loss = targets * log_pos + (1 - targets) * log_neg

        # Focal modulation — asymmetric gamma
        p_t = (probs * targets + probs_neg * (1 - targets)).clamp(0, 1)
        gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
        modulator = (1.0 - p_t) ** gamma

        loss = -modulator * loss
        return loss  # [B, C]

class MolClassLoss:
    """ Calculates the multi-label loss for predicting the molecular class
    """

    def __init__(self, loss_fn='bce', asl_gamma_neg=4, asl_gamma_pos=0, asl_margin=0.05):
        self.loss_fn = loss_fn
        self.bce_loss = torch.nn.BCELoss(reduction='none')
        self.asl = AsymmetricLoss(gamma_neg=asl_gamma_neg, gamma_pos=asl_gamma_pos, margin=asl_margin)

        self.pos_weights_dict = {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None}
        self.neg_weights_dict = {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None}

    def set_weight(self, fold, pos_weights=None, neg_weights=None):
            
        if pos_weights is not None and neg_weights is not None:

            if pos_weights is not None:
                pos_weights = pos_weights.unsqueeze(0)
                pos_weights = torch.clip(pos_weights, 0, 10)
            if neg_weights is not None:
                neg_weights = neg_weights.unsqueeze(0)
                neg_weights = torch.clip(neg_weights, 0, 10)

            mask_no_weight = (pos_weights <= 0) | (neg_weights <= 0) 

            pos_weights[mask_no_weight] = 0 
            neg_weights[mask_no_weight] = 0 

            self.pos_weights_dict[fold] = pos_weights
            self.neg_weights_dict[fold] = neg_weights

            self.mask_no_weight = mask_no_weight

    def get_bce_loss(self, predicted_classes, target_classes, fold):
        pred_probs = torch.nn.functional.sigmoid(predicted_classes)
        if self.loss_fn == 'asl':
            loss_v = self.asl(pred_probs, target_classes)
        else:
            loss_v = self.bce_loss(pred_probs, target_classes)

        if self.pos_weights_dict[fold] is not None:
            pos_gt = target_classes > 0.5
            loss_v[pos_gt] = (loss_v * self.pos_weights_dict[fold].type_as(loss_v))[pos_gt]
            loss_v[~pos_gt] = (loss_v * self.neg_weights_dict[fold].type_as(loss_v))[~pos_gt]

            num_classes = torch.sum(~self.mask_no_weight.to(loss_v.device))
            loss_v = torch.sum(loss_v, dim=1) / num_classes.clamp(min=1)

        else:
            loss_v = torch.mean(loss_v, dim=1)

        return torch.mean(loss_v)

    def __call__(self, predicted_classes, target_classes, fold):
        """ Obtains the loss between the predicted class probability and ground truth classes

        :param predicted_classes: predicted probability of each class
        :type predicted_classes: torch.tensor [B_batch_size x C_num_classes] float
        :param target_classes: provides a binary vector for which classes are in the ground truth
        :type target_classes: torch.tensor [B_batch_size x C_num_classes] float
        """

        return self.get_bce_loss(predicted_classes, target_classes, fold)


class HierarchyLoss:
    """
    Hierarchical multi-label loss for ClassyFire superclass → class → subclass.
    Computes weighted BCE at each level independently, then sums with level weights.
    Mirrors the custom_loss() structure from the EPP HMCNF framework.
    """

    def __init__(self, level_weights=(1.0, 1.0, 1.0), loss_fn='bce', asl_gamma_neg=4, asl_gamma_pos=0, asl_margin=0.05):
        """
        :param level_weights: scalar weight for (superclass_loss, class_loss, subclass_loss).
                              Upweight finer levels to emphasize subclass prediction,
                              e.g. (0.5, 0.75, 1.0) following EPP convention.
        :param loss_fn: 'bce' or 'asl' (asymmetric loss)
        """
        self.loss_fn = loss_fn
        self.bce_loss = torch.nn.BCELoss(reduction='none')
        self.asl = AsymmetricLoss(gamma_neg=asl_gamma_neg, gamma_pos=asl_gamma_pos, margin=asl_margin)
        self.level_weights = level_weights  # (w_superclass, w_class, w_subclass)

        # One pos/neg weight dict per level, per fold
        self.pos_weights_dict = {
            'superclass':   {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None},
            'class':        {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None},
            'subclass':     {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None},
            'intermediate': {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None},
        }
        self.neg_weights_dict = {
            'superclass':   {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None},
            'class':        {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None},
            'subclass':     {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None},
            'intermediate': {Stage.TRAIN: None, Stage.VAL: None, Stage.TEST: None},
        }
        self.mask_no_weight = {
            'superclass':   None,
            'class':        None,
            'subclass':     None,
            'intermediate': None,
        }

    def set_weight(self, level: str, fold, pos_weights=None, neg_weights=None):
        """
        Set per-sample class balancing weights for a given hierarchy level and fold.

        :param level: one of 'superclass', 'class', 'subclass'
        :param fold: Stage.TRAIN / Stage.VAL / Stage.TEST
        """
        assert level in self.pos_weights_dict, f"Unknown level: {level}"

        if pos_weights is not None and neg_weights is not None:
            pos_weights = pos_weights.unsqueeze(0)
            neg_weights = neg_weights.unsqueeze(0)

            pos_weights = torch.clip(pos_weights, 0, 10)
            neg_weights = torch.clip(neg_weights, 0, 10)

            mask_no_weight = (pos_weights <= 0) | (neg_weights <= 0)
            pos_weights[mask_no_weight] = 0
            neg_weights[mask_no_weight] = 0

            self.pos_weights_dict[level][fold] = pos_weights
            self.neg_weights_dict[level][fold] = neg_weights
            self.mask_no_weight[level] = mask_no_weight

    def _get_level_bce(self, logits, targets, fold, level: str):
        """
        BCE loss for a single hierarchy level, with optional pos/neg weighting.
        Mirrors MolClassLoss.get_bce_loss() but scoped to one level.

        :param logits: raw model output [B, n_classes_at_level]
        :param targets: binary ground truth [B, n_classes_at_level]
        :param fold: Stage enum
        :param level: 'superclass', 'class', or 'subclass'
        """
        probs = torch.sigmoid(logits)
        if self.loss_fn == 'asl':
            loss_v = self.asl(probs, targets.float())
        else:
            loss_v = self.bce_loss(probs, targets.float())  # [B, n_classes_at_level]

        pos_w = self.pos_weights_dict[level][fold]
        neg_w = self.neg_weights_dict[level][fold]

        if pos_w is not None:
            pos_gt = targets > 0.5
            loss_v[pos_gt]  = (loss_v * pos_w.type_as(loss_v))[pos_gt]
            loss_v[~pos_gt] = (loss_v * neg_w.type_as(loss_v))[~pos_gt]

            num_classes = torch.sum(~self.mask_no_weight[level].to(loss_v.device))
            loss_v = torch.sum(loss_v, dim=1) / num_classes.clamp(min=1)
        else:
            loss_v = torch.mean(loss_v, dim=1)  # [B]

        return torch.mean(loss_v)  # scalar

    def __call__(self, sc_logits, cl_logits, sub_logits,
                 sc_targets, cl_targets, sub_targets, fold,
                 int_logits=None, int_targets=None):
        """
        Compute weighted sum of BCE losses across all three ClassyFire levels.

        :param sc_logits:   [B, n_superclass] raw logits
        :param cl_logits:   [B, n_class]      raw logits
        :param sub_logits:  [B, n_subclass]   raw logits
        :param sc_targets:  [B, n_superclass] binary ground truth
        :param cl_targets:  [B, n_class]      binary ground truth
        :param sub_targets: [B, n_subclass]   binary ground truth
        :param fold:        Stage.TRAIN / VAL / TEST
        :returns: scalar total loss, dict of per-level scalar losses for logging
        """
        sc_loss  = self._get_level_bce(sc_logits,  sc_targets,  fold, 'superclass')
        cl_loss  = self._get_level_bce(cl_logits,  cl_targets,  fold, 'class')
        sub_loss = self._get_level_bce(sub_logits, sub_targets, fold, 'subclass')

        if int_logits is not None and int_targets is not None:
            int_loss = self._get_level_bce(int_logits, int_targets, fold, 'intermediate')
            w_sc, w_int, w_cl, w_sub = self.level_weights
            total_loss = w_sc * sc_loss + w_int * int_loss + w_cl * cl_loss + w_sub * sub_loss
            level_losses = {
                'sc_loss':  sc_loss.detach().item(),
                'int_loss': int_loss.detach().item(),
                'cl_loss':  cl_loss.detach().item(),
                'sub_loss': sub_loss.detach().item(),
            }
        else:
            w_sc, w_cl, w_sub = self.level_weights[:3]
            total_loss = w_sc * sc_loss + w_cl * cl_loss + w_sub * sub_loss
            level_losses = {
                'sc_loss':  sc_loss.detach().item(),
                'cl_loss':  cl_loss.detach().item(),
                'sub_loss': sub_loss.detach().item(),
            }

        return total_loss, level_losses
