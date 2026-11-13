import typing as T
import torch

from massspecgym.models.base import Stage
from massspecgym.models.retrieval.base import RetrievalMassSpecGymModel
from src.utils.loss import MolClassLoss, HierarchyLoss, CHMCNNLoss
from src.models.classifier_heads import HMCNFHead, CHMCNNHead, get_classifier_head
import src.utils.models as model_utils

import numpy as np

from sklearn.metrics import average_precision_score as APS

import dgl
import pickle

import os
import pandas as pd

class MolecularClassModel(RetrievalMassSpecGymModel):
    """ Runs spectra through a spectra encoder followed by a DNN to predict molecular class
    """

    def __init__(self, all_classes, class_counts=None, **kwargs):
        
        super().__init__(**kwargs)
        self.hparams.clear()
        self.save_hyperparameters(*[key for key in kwargs])

        self.strata_list = all_classes

        self.mol_enc_model = model_utils.get_mol_encoder(self.hparams.mol_enc, self.hparams)
        self.spec_enc_model = model_utils.get_spec_encoder(self.hparams.spec_enc, self.hparams)

        if self.hparams['concat_dreams']:
            self.dream_enc_model = model_utils.get_spec_encoder('Dreams_Saved', self.hparams)
            self.proj_dreams = torch.nn.Linear(1024, self.hparams['final_embedding_dim'])
            self.proj_concat = torch.nn.Linear(2*self.hparams['final_embedding_dim'], self.hparams['final_embedding_dim'])
        elif self.hparams['spec_enc'] == 'Dreams_Saved' or self.hparams['spec_enc'] == 'DreaMS_Formula':
            self.proj_dreams = torch.nn.Linear(1024, self.hparams['final_embedding_dim'])
        elif self.hparams['spec_enc'] == 'FP_Saved':
            self.proj_fp = torch.nn.Linear(self.hparams.get('fp_dim', 4096), self.hparams['final_embedding_dim'])



        self.mol_class_model = model_utils.get_mol_class_pred_model(self.hparams, len(self.strata_list))

        self.mse_loss = torch.nn.MSELoss()
        self.mol_class_loss = MolClassLoss(
            loss_fn=self.hparams.get('loss_fn', 'bce'),
            asl_gamma_neg=self.hparams.get('asl_gamma_neg', 4),
            asl_gamma_pos=self.hparams.get('asl_gamma_pos', 0),
            asl_margin=self.hparams.get('asl_margin', 0.05),
        )
        

        self.spec_view = self.hparams.spectra_view
        
        self.log_every_n_steps = kwargs['log_every_n_steps']

        self.result_dct = {'columns': [curr_strata for curr_strata in self.strata_list],
                           'data': [],
                            'f_write': None}

        if self.hparams['unsupervised_mol_path'] is not None:
            self.result_dct['columns'] += ['smiles']
        else:
            self.result_dct['columns'] += ['spec_id', 'labels']

        self.fold_weights = {}      
        self.weight_by_label = False
        self.class_count_arr = None

            

    def set_weights(self, fold, weight_by_label, pos_weights=None, neg_weights=None, label_weights=None):
        self.weight_by_label = weight_by_label

        if label_weights is not None:
            if weight_by_label:
                self.mol_class_loss.set_weight(fold, label_weights=torch.tensor(label_weights))
            

        if pos_weights is not None:
            pos_weights = torch.tensor(pos_weights)
        if neg_weights is not None:
            neg_weights = torch.tensor(neg_weights)

        self.fold_weights[fold] = {
            'pos': pos_weights,
            'neg': neg_weights
        }

        if not weight_by_label:
            self.mol_class_loss.set_weight(fold, pos_weights=pos_weights, neg_weights=neg_weights)

    def set_class_count_arr(self, class_count_arr, total_data_size=None):
        self.class_count_arr = class_count_arr
        if total_data_size is not None:
            invalid_cases = (class_count_arr == 0) & (class_count_arr == total_data_size)
            self.unbal_weights_pos = 2*class_count_arr/total_data_size
            self.unbal_weights_neg = 2*(total_data_size-class_count_arr)/total_data_size

            self.unbal_weights_pos[invalid_cases] = 1
            self.unbal_weights_neg[invalid_cases] = 1


    def forward_spec(self, batch, stage):

        if self.hparams.spec_enc == 'Dreams_Saved':
            spec_enc = self.spec_enc_model(batch['identifier'], self.device)
            spec_enc = self.proj_dreams(spec_enc)
        elif self.hparams.spec_enc == 'FP_Saved':
            spec_enc = self.spec_enc_model(batch['identifier'], self.device)
            spec_enc = self.proj_fp(spec_enc)
        elif self.hparams.spec_enc == 'DreaMS_Formula':
            spec = batch[self.spec_view]
            n_peaks = batch['n_peaks'] if 'n_peaks' in batch else None
            spec_enc = self.spec_enc_model(spec, n_peaks)
            spec_enc = self.proj_dreams(spec_enc)
        elif self.hparams.concat_dreams:
            spec = batch[self.spec_view]
            n_peaks = batch['n_peaks'] if 'n_peaks' in batch else None
            spec_enc = self.spec_enc_model(spec, n_peaks)

            dreams_enc = self.dream_enc_model(batch['identifier'], self.device)
            dreams_enc = self.proj_dreams(dreams_enc)

            spec_enc = torch.cat([spec_enc, dreams_enc], dim=-1)
            spec_enc = self.proj_concat(spec_enc)
            
        else:
            spec = batch[self.spec_view]
            if self.hparams.use_valence:
                val_rep = batch['spec_val']
                spec = torch.cat([spec, val_rep], dim=2)
            n_peaks = batch['n_peaks'] if 'n_peaks' in batch else None
            spec_enc = self.spec_enc_model(spec, n_peaks)

        return spec_enc

    def forward_mol(self, batch, stage):

        g = batch['mol']
        fp = batch['fp'] if self.hparams.use_fp else None
            
        self.mol_enc_model.eval()
        mol_enc = self.mol_enc_model(g, fp=fp)

        return mol_enc

    def forward(self, batch, stage):

        if self.hparams['mol_to_class']:
            mol_enc = self.forward_mol(batch, stage)
            rep = mol_enc

        else:
            spec_enc = self.forward_spec(batch, stage)
            rep = spec_enc

        pred_mol_class = self.mol_class_model(rep)

        if self.hparams['mol_to_class']:
            return mol_enc, pred_mol_class
        else:
            return spec_enc, pred_mol_class

    def calc_grad(self, loss):

        total_norm = 0

        all_grads = torch.autograd.grad(loss, self.mol_class_model.parameters(), retain_graph=True)
        for grad in all_grads:
            total_norm += torch.sum(grad**2).item()
        if self.hparams['mol_to_class']:
            all_grads = torch.autograd.grad(loss, self.mol_enc_model.parameters(), retain_graph=True)
            for grad in all_grads:
                total_norm += torch.sum(grad**2).item()
        else:
            all_grads = torch.autograd.grad(loss, self.spec_enc_model.parameters(), retain_graph=True)
            for grad in all_grads:
                total_norm += torch.sum(grad**2).item()
        total_norm = total_norm**0.5

        return total_norm
        
    def compute_loss(self, batch: dict, output, fold):
        loss = 0
        losses = {}

        mol_class_wt = self.hparams['mol_class_wt']

        pred_mol_class = output['pred_mol_class']
        true_mol_class = batch['mol_class']

        curr_loss = self.mol_class_loss(pred_mol_class, true_mol_class, fold)

        losses['mol_class_loss'] = curr_loss.detach().item()

        loss += mol_class_wt*curr_loss

        losses['loss'] = loss 

        return losses

    def _pad_avg(self, x, mask, dim):
        num_entries = torch.sum(mask, dim=dim)
        res = torch.sum(x, dim=dim)
        res[num_entries > 0] = res[num_entries > 0]/num_entries[num_entries > 0]
        return res

    def step(self, batch: dict, stage= Stage.NONE):

        rep, pred_mol_class = self.forward(batch, stage)
        output = {'pred_mol_class': pred_mol_class}

        true_mol_class = batch['mol_class']

        if stage == Stage.TEST:
            losses = self.compute_loss(batch, output, stage)
            return dict(preds=pred_mol_class.detach(), pred_mol_class=pred_mol_class, true_mol_class=true_mol_class, loss=losses['loss'])

        # Calculate loss
        losses = self.compute_loss(batch, output, stage)
        losses['preds'] = pred_mol_class.detach()

        return losses

    def test_step(self, batch, batch_idx):
        return self.step(batch, stage=Stage.TEST)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_idx=0, optimizer_closure=None, **kwargs):

        if epoch == 0 and 'hinge_alpha_schedule_epoch' in self.hparams and self.hparams['hinge_alpha_schedule_epoch'] is not None:
            optimizer_closure()
        else:
            super().optimizer_step(epoch, batch_idx, optimizer, optimizer_idx, optimizer_closure, **kwargs)

    def on_batch_end(self, outputs, batch: dict, batch_idx: int, stage: Stage = None, **kwargs) -> None:
        batch_size = outputs['preds'].shape[0]

        # total loss
        self.log(
            f'{stage.to_pref()}loss',
            outputs['loss'],
            batch_size=batch_size,
            sync_dist=True,
            prog_bar=True,
            on_epoch=True
        )


        if (batch_idx % self.log_every_n_steps == 0 and stage != Stage.TRAIN) or (stage == Stage.TRAIN and batch_idx %250 == 0):
            pred_mol_class = outputs['preds']
            true_mol_class = batch['mol_class']

            if self.hparams['use_class_bal'] and self.fold_weights[Stage.TRAIN]['pos'] is not None:
                pos_weights = self.fold_weights[Stage.TRAIN]['pos'].type_as(pred_mol_class)
                neg_weights = self.fold_weights[Stage.TRAIN]['neg'].type_as(pred_mol_class)

                valid_classes = torch.any(true_mol_class > 0.5, dim=0) & (~torch.all(true_mol_class > 0.5, dim=0) & (pos_weights >= 0) & (neg_weights >= 0) )
            else:
                valid_classes = torch.any(true_mol_class > 0.5, dim=0) & (~torch.all(true_mol_class > 0.5, dim=0))
            
            pred_subset = pred_mol_class[:, valid_classes]
            true_subset = true_mol_class[:, valid_classes]

            ap_sample = APS(true_mol_class.cpu().numpy(), pred_mol_class.cpu().numpy(), average='samples')
            self.log(
                f'{stage.to_pref()}{self.hparams["eval_level"]}_AP_sample',
                ap_sample,
                batch_size=batch_size,
                sync_dist=True,
                prog_bar=True,
                on_epoch=True,
            )
        
    def on_train_batch_end(self, outputs, batch, batch_idx, *args, **kwargs):
        return self.on_batch_end(outputs, batch, batch_idx, stage=Stage.TRAIN)

    def on_validation_batch_end(self, outputs, batch, batch_idx, *args, **kwargs):
        return self.on_batch_end(outputs, batch, batch_idx, stage=Stage.VAL)

    def on_test_batch_end(self, outputs, batch: dict, batch_idx: int, *args, **kwargs) -> None:
        stage = Stage.TEST

        batch_size = outputs['preds'].shape[0]

        # total loss — only log if ground truth is available
        if outputs.get('loss') is not None and batch.get('mol_class') is not None and batch['mol_class'].sum() > 0:
            self.log(
                f'{stage.to_pref()}loss',
                outputs['loss'],
                batch_size=batch_size,
                sync_dist=True,
                prog_bar=True,
                on_epoch=True,
            )

        if self.result_dct['f_write'] is None and self.hparams['unsupervised_mol_path'] is not None:
            if not self.df_test_path:
                self.df_test_path = os.path.join(self.hparams['experiment_dir'], 'result.tsv')
            f = open(self.df_test_path, 'w')
            self.result_dct['f_write'] = f
            f.write("\t".join(self.result_dct['columns']) + '\n')

        f = self.result_dct['f_write']

        if self.hparams['unsupervised_mol_path'] is not None:
            for smiles, curr_mol_class_pred, curr_mol_class_true in zip(batch['smiles'], outputs['pred_mol_class'], outputs['true_mol_class']):
                if self.hparams['test_sigmoid']:
                    curr_mol_class_pred = torch.nn.functional.sigmoid(curr_mol_class_pred)                

                
                if self.hparams['use_class_bal']:

                    pos_weights = self.fold_weights[Stage.TRAIN]['pos'].type_as(curr_mol_class_pred)
                    neg_weights = self.fold_weights[Stage.TRAIN]['neg'].type_as(curr_mol_class_pred)

                    curr_mol_class_pred[(pos_weights < 0) | (neg_weights < 0)] = -1

                row = curr_mol_class_pred.cpu().numpy().astype(str).tolist() + [smiles]
                f.write("\t".join(row) + '\n')
            
        else:
            for spec_id, curr_mol_class_pred, curr_mol_class_true in zip(batch['identifier'], outputs['pred_mol_class'], outputs['true_mol_class']):
                if self.hparams['test_sigmoid']:
                    curr_mol_class_pred = torch.nn.functional.sigmoid(curr_mol_class_pred)                

                
                if self.hparams['use_class_bal']:

                    pos_weights = self.fold_weights[Stage.TRAIN]['pos'].type_as(curr_mol_class_pred)
                    neg_weights = self.fold_weights[Stage.TRAIN]['neg'].type_as(curr_mol_class_pred)

                    curr_mol_class_pred[((pos_weights.flatten() < 0) | (neg_weights.flatten() < 0))] = -1


                true_mol_class_labels = str([self.strata_list[i] for i in curr_mol_class_true.nonzero().flatten()])
                row = curr_mol_class_pred.tolist() + [spec_id, true_mol_class_labels]
                self.result_dct['data'].append(row)
    
    def on_test_epoch_end(self) -> None:

        if self.hparams['unsupervised_mol_path'] is not None:
            f = self.result_dct['f_write']
            f.close()
        else:
            os.makedirs(self.hparams['experiment_dir'], exist_ok=True)
            print('created file at:', self.hparams['experiment_dir'])

            self.df_test = pd.DataFrame(self.result_dct['data'], columns=self.result_dct['columns'])

            if not self.df_test_path:
                self.df_test_path = os.path.join(self.hparams['experiment_dir'], 'result.pkl')
            self.df_test.to_pickle(self.df_test_path)

    def get_checkpoint_monitors(self) -> T.List[dict]:
        level = self.hparams['eval_level']
        monitors = [
            {"monitor": f"{Stage.VAL.to_pref()}loss", "mode": "min", "early_stopping": True}
        ]

        return monitors

    def freeze_weight(self):
        if self.hparams['freeze_enc']:
            if self.hparams['mol_to_class']:
                for param in self.mol_enc_model.parameters():
                    param.requires_grad = False
            else:
                for param in self.spec_enc_model.parameters():
                    param.requires_grad = False

        if self.hparams['freeze_dec']:
            for param in self.mol_class_model.parameters():
                param.requires_grad = False

    def on_train_epoch_end(self) -> None:
        print('===End of Epoch===')

    
class MolecularClassModelHierarchy(MolecularClassModel):

    def __init__(self, all_subclasses, all_superclasses, all_cl_classes,
                 valid_sc_names, valid_cl_names, valid_sub_names,
                 all_intermediate_names=None, class_rep_dict=None, **kwargs):
        super().__init__(all_subclasses, **kwargs)  # sets up encoder via parent

        self.all_superclasses = all_superclasses
        self.all_cl_classes = all_cl_classes
        self.all_subclasses = all_subclasses
        self.all_intermediate_names = all_intermediate_names or []
        self.use_intermediate = len(self.all_intermediate_names) > 0

        # Replace the flat MLP head with tiered head
        del self.mol_class_model
        intermediate_params = dict(self.hparams)
        intermediate_params['n_intermediate'] = len(self.all_intermediate_names)
        self.mol_class_model = get_classifier_head(
            head_type=self.hparams['head_type'],
            params=intermediate_params,
            n_superclass=len(self.all_superclasses),
            n_class=len(self.all_cl_classes),
            n_subclass=len(self.all_subclasses),
            valid_sc_names=valid_sc_names,
            valid_cl_names=valid_cl_names,
            valid_sub_names=valid_sub_names,
            class_rep_dict=class_rep_dict
        )

        # Select loss based on head type
        if self.hparams['head_type'] == 'chmcnn':
            import pickle
            with open(self.hparams['descendant_mask_pth'], 'rb') as _f:
                _mask_data = pickle.load(_f)
            self.mol_class_loss = CHMCNNLoss(
                descendant_mask=_mask_data['mask'],
                level_weights=self.hparams['hmcnf_level_weights'],
            )
        else:
            self.mol_class_loss = HierarchyLoss(
                level_weights=self.hparams['hmcnf_level_weights'],
                loss_fn=self.hparams.get('loss_fn', 'bce'),
                asl_gamma_neg=self.hparams.get('asl_gamma_neg', 4),
                asl_gamma_pos=self.hparams.get('asl_gamma_pos', 0),
                asl_margin=self.hparams.get('asl_margin', 0.05),
            )

        level = self.hparams['eval_level']
        level_strata = {
            'superclass': all_superclasses,
            'class': all_cl_classes,
            'subclass': all_subclasses,
        }[level]
        self.result_dct = {
            'columns': list(level_strata) + ['spec_id', 'labels', 'eval_level'],
            'data': [],
            'f_write': None,
        }
        self._val_preds = []
        self._val_trues = []

    def forward(self, batch, stage):
        # Encoder path identical to parent
        if self.hparams['mol_to_class']:
            rep = self.forward_mol(batch, stage)
        else:
            rep = self.forward_spec(batch, stage)

        # Head returns 3 or 4 outputs depending on head_type / use_intermediate
        head_out = self.mol_class_model(rep)
        if self.hparams['head_type'] == 'chmcnn':
            # CHMCNNHead: (sc_mcm, cl_mcm, sub_mcm, h_scores)
            sc_logits, cl_logits, sub_logits, int_logits = head_out
        elif self.use_intermediate:
            sc_logits, int_logits, cl_logits, sub_logits = head_out
        else:
            sc_logits, cl_logits, sub_logits = head_out
            int_logits = None

        return rep, sc_logits, cl_logits, sub_logits, int_logits

    def compute_loss(self, batch, output, fold):
        int_logits  = output.get('int_logits', None)
        int_targets = batch.get('int_class', None)
        total_loss, level_losses = self.mol_class_loss(
            output['sc_logits'], output['cl_logits'], output['sub_logits'],
            batch['sc_class'], batch['cl_class'], batch['sub_class'],
            fold,
            int_logits=int_logits, int_targets=int_targets
        )
        return {'loss': total_loss, **level_losses}

    def step(self, batch, stage=Stage.NONE):
        rep, sc_logits, cl_logits, sub_logits, int_logits = self.forward(batch, stage)
        output = {
            'sc_logits':  sc_logits,
            'cl_logits':  cl_logits,
            'sub_logits': sub_logits,
            'int_logits': int_logits,
        }
        losses = self.compute_loss(batch, output, stage)

        # Select eval-level preds for logging/results
        pred, true = self._get_eval_level_preds(
            sc_logits, cl_logits, sub_logits, batch
        )
        # CHMCNNHead outputs are already sigmoid-activated (MCM outputs)
        if self.hparams['head_type'] == 'chmcnn':
            losses['preds'] = pred.detach()
        else:
            losses['preds'] = torch.sigmoid(pred).detach()
        losses['true'] = true

        if stage == Stage.TEST:
            losses['sc_logits'] = sc_logits.detach()
            losses['cl_logits'] = cl_logits.detach()
            losses['sub_logits'] = sub_logits.detach()
            if int_logits is not None:
                losses['int_logits'] = int_logits.detach()

        return losses

    def _get_eval_level_preds(self, sc_logits, cl_logits, sub_logits, batch):
        level = self.hparams['eval_level']
        if level == 'superclass':
            return sc_logits, batch['sc_class']
        elif level == 'class':
            return cl_logits, batch['cl_class']
        else:
            return sub_logits, batch['sub_class']

    def get_checkpoint_monitors(self):
        level = self.hparams['eval_level']
        if self.hparams.get('loss_fn', 'bce') == 'asl':
            return [
                {"monitor": f"val_{level}_AP_macro", "mode": "max", "early_stopping": True},
                {"monitor": "val_loss", "mode": "min"},
            ]
        return [
            {"monitor": f"val_{level}_AP_sample", "mode": "max", "early_stopping": True},
            {"monitor": "val_loss", "mode": "min"},
        ]
    
    def set_weights(self, fold, weight_by_label, pos_weights=None, neg_weights=None, label_weights=None):
        # Store fold_weights for prediction masking in on_test_batch_end
        # This mirrors the parent behavior exactly
        pos_weights_tensor = torch.tensor(pos_weights) if pos_weights is not None else None
        neg_weights_tensor = torch.tensor(neg_weights) if neg_weights is not None else None

        self.fold_weights[fold] = {
            'pos': pos_weights_tensor,
            'neg': neg_weights_tensor
        }

        # Split flat weight vector into per-level slices for HierarchyLoss
        # The flat vector order is [superclass..., class..., subclass...]
        # matching the order all_class_names was built in ClassyFireTransform
        n_sc  = len(self.all_superclasses)
        n_cl  = len(self.all_cl_classes)

        if pos_weights is not None and neg_weights is not None:
            pos_w = pos_weights_tensor
            neg_w = neg_weights_tensor

            self.mol_class_loss.set_weight(
                'superclass', fold,
                pos_weights=pos_w[:n_sc],
                neg_weights=neg_w[:n_sc]
            )
            self.mol_class_loss.set_weight(
                'class', fold,
                pos_weights=pos_w[n_sc:n_sc+n_cl],
                neg_weights=neg_w[n_sc:n_sc+n_cl]
            )
            self.mol_class_loss.set_weight(
                'subclass', fold,
                pos_weights=pos_w[n_sc+n_cl:],
                neg_weights=neg_w[n_sc+n_cl:]
            )

    def on_batch_end(self, outputs, batch, batch_idx, stage=None, **kwargs):
        batch_size = outputs['preds'].shape[0]

        self.log(
            f'{stage.to_pref()}loss',
            outputs['loss'],
            batch_size=batch_size,
            sync_dist=True,
            prog_bar=True,
            on_epoch=True
        )

        for level_key in ['sc_loss', 'cl_loss', 'sub_loss']:
            if level_key in outputs:
                self.log(
                    f'{stage.to_pref()}{level_key}',
                    outputs[level_key],
                    batch_size=batch_size,
                    sync_dist=True,
                    prog_bar=False,
                    on_epoch=True
                )

        if stage == Stage.TRAIN and batch_idx % 250 == 0:
            pred = outputs['preds'].cpu().numpy()
            true = outputs['true'].cpu().numpy()

            valid_classes = (
                np.any(true > 0.5, axis=0) &
                (~np.all(true > 0.5, axis=0))
            )
            if valid_classes.any():
                ap_sample = APS(true, pred, average='samples')
                level = self.hparams['eval_level']
                self.log(
                    f'{stage.to_pref()}{level}_AP_sample',
                    ap_sample,
                    batch_size=batch_size,
                    sync_dist=True,
                    prog_bar=True,
                    on_epoch=True,
                )

    def on_train_batch_end(self, outputs, batch, batch_idx, *args, **kwargs):
        return self.on_batch_end(outputs, batch, batch_idx, stage=Stage.TRAIN)

    def on_validation_batch_end(self, outputs, batch, batch_idx, *args, **kwargs):
        self._val_preds.append(outputs['preds'].cpu().numpy())
        self._val_trues.append(outputs['true'].cpu().numpy())
        return self.on_batch_end(outputs, batch, batch_idx, stage=Stage.VAL)

    def on_validation_epoch_end(self):
        if not self._val_preds:
            return
        all_preds = np.concatenate(self._val_preds, axis=0)
        all_trues = np.concatenate(self._val_trues, axis=0)
        level = self.hparams['eval_level']
        self.log(f'val_{level}_AP_sample', APS(all_trues, all_preds, average='samples'), prog_bar=True, sync_dist=True)
        valid_classes = np.any(all_trues > 0.5, axis=0) & (~np.all(all_trues > 0.5, axis=0))
        if valid_classes.any():
            ap_macro = APS(all_trues[:, valid_classes], all_preds[:, valid_classes], average='macro')
            level = self.hparams['eval_level']
            self.log(f'val_{level}_AP_macro', ap_macro, prog_bar=True, sync_dist=True)
        self._val_preds = []
        self._val_trues = []

    def on_test_batch_end(self, outputs, batch, batch_idx, *args, **kwargs):
        stage = Stage.TEST
        batch_size = outputs['preds'].shape[0]

        self.log(
            f'{stage.to_pref()}loss',
            outputs['loss'],
            batch_size=batch_size,
            sync_dist=True,
            prog_bar=True,
            on_epoch=True,
        )

        level = self.hparams['eval_level']
        pred_key = {'superclass': 'sc_logits', 'class': 'cl_logits', 'subclass': 'sub_logits'}[level]
        true_key = {'superclass': 'sc_class',  'class': 'cl_class',  'subclass': 'sub_class'}[level]

        # Pre-compute level-specific weight mask once per batch
        if self.hparams['use_class_bal'] and Stage.TRAIN in self.fold_weights:
            n_sc = len(self.all_superclasses)
            n_cl = len(self.all_cl_classes)
            if level == 'superclass':
                pos_w = self.fold_weights[Stage.TRAIN]['pos'][:n_sc]
                neg_w = self.fold_weights[Stage.TRAIN]['neg'][:n_sc]
            elif level == 'class':
                pos_w = self.fold_weights[Stage.TRAIN]['pos'][n_sc:n_sc+n_cl]
                neg_w = self.fold_weights[Stage.TRAIN]['neg'][n_sc:n_sc+n_cl]
            else:  # subclass
                pos_w = self.fold_weights[Stage.TRAIN]['pos'][n_sc+n_cl:]
                neg_w = self.fold_weights[Stage.TRAIN]['neg'][n_sc+n_cl:]
            mask = (pos_w.flatten() < 0) | (neg_w.flatten() < 0)
        else:
            mask = None


        for spec_id, curr_pred, curr_true in zip(
            batch['identifier'],
            outputs[pred_key],
            batch[true_key]
        ):
            if self.hparams['test_sigmoid'] and self.hparams['head_type'] != 'chmcnn':
                curr_pred = torch.sigmoid(curr_pred)

            if mask is not None:
                curr_pred = curr_pred.clone()
                curr_pred[mask.to(curr_pred.device)] = -1

            true_labels = str([
                self.result_dct['columns'][i]
                for i in curr_true.nonzero().flatten()
            ])
            row = curr_pred.tolist() + [spec_id, true_labels, level]
            self.result_dct['data'].append(row)

    def on_test_epoch_end(self):
        os.makedirs(self.hparams['experiment_dir'], exist_ok=True)
        self.df_test = pd.DataFrame(
            self.result_dct['data'],
            columns=self.result_dct['columns']
        )
        if not self.df_test_path:
            self.df_test_path = os.path.join(
                self.hparams['experiment_dir'], 'result_hmcnf.pkl'
            )
        self.df_test.to_pickle(self.df_test_path)
        print('HMCNF results saved to:', self.df_test_path)
