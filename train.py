import warnings

def warn(*args, **kwargs):
    pass
warnings.warn = warn

import argparse
import datetime

import os
import pickle

from rdkit import RDLogger
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks.early_stopping import EarlyStopping

from massspecgym.models.base import Stage

from src.data.data_module import MolClassDataModule

from src.definitions import TEST_RESULTS_DIR
import yaml
from src.data.datasets import MolClassDataset
from functools import partial
from torch.utils.data import DataLoader
import pandas as pd
from src.data.datasets import FPLabelDataset

from torch.utils.data import Subset
import torch

from src.utils.data import get_ms_dataset, get_spec_featurizer, get_mol_featurizer
from src.utils.data import get_class_featurizer
from src.utils.data import get_formula_featurizer
from src.utils.data import get_valence_featurizer
from src.utils.models import get_model

from src.data.strata import MolClassStrataClassyFire

from src.data.weighting import IgnoreConstantClass, IgnoreConstantClassHierarchy

import numpy as np


def main(params):
    # Seed everything
    pl.seed_everything(params['seed'])
    print("EXPERIMENT directory: ", params['experiment_dir'])

    # Load dataset
    if params['unsupervised_mol_path'] is not None:
        if params['mol_to_class'] is False:
            raise Exception('mol_to_class cannot be False, when using unsupervised_mol_path')
        spec_featurizer = None
    else:
        spec_featurizer = get_spec_featurizer(params['spectra_view'], params)

    mol_featurizer = get_mol_featurizer(params['molecule_view'], params)
    class_featurizer = get_class_featurizer(params)

    if params.get('dataset_type') == 'FP_Saved' and params.get('mist_finetune'):
        from src.data.datasets import MistFPLabelDataset
        if params['path_classes'] is None:
            classes_used = class_featurizer.get_valid_classes()
        else:
            with open(params['path_classes'], 'rb') as f:
                classes_used = pickle.load(f)
        strata = MolClassStrataClassyFire(
            [params['classyfire_pth'], params['canopus_unsupervised_structures']],
            classes_used, bal_mol=params['mol_to_class']
        )
        common_mist_kwargs = dict(
            mist_preds_pth=params['fp_rep_pth'],
            msgym_tsv_pth=params['msgym_tsv_pth'],
            class_transform=class_featurizer,
            strata=strata,
        )
        train_dataset = MistFPLabelDataset(fold='train', **common_mist_kwargs)
        val_dataset = MistFPLabelDataset(fold='val', **common_mist_kwargs)
        assert len(val_dataset) > 0, 'Stage 2 validation set is empty: fp_rep_pth has no MassSpecGym validation spectra'
        num_classes = len(class_featurizer.get_all_classes())
        collate_kwargs = dict(
            num_classes=num_classes,
            head_type=params.get('head_type', 'mlp'),
            n_superclass=len(class_featurizer.get_superclass_names()),
            n_class=len(class_featurizer.get_class_names()),
            n_subclass=len(class_featurizer.get_subclass_names()),
            n_intermediate=len(class_featurizer.get_intermediate_names()),
        )
        collate_fn = partial(FPLabelDataset.collate_fn, **collate_kwargs)
        train_loader = DataLoader(
            train_dataset, batch_size=params['batch_size'], shuffle=True,
            num_workers=params['num_workers'], collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=params['batch_size'], shuffle=False,
            num_workers=params['num_workers'], collate_fn=collate_fn,
        )
        model = get_model(
            params['model'], params,
            all_subclasses=class_featurizer.get_subclass_names(),
            all_superclasses=class_featurizer.get_superclass_names(),
            all_cl_classes=class_featurizer.get_class_names(),
            all_intermediate_names=class_featurizer.get_intermediate_names(),
            valid_sc_names=class_featurizer.get_superclass_names(),
            valid_cl_names=class_featurizer.get_class_names(),
            valid_sub_names=class_featurizer.get_subclass_names()
        )
        if params.get('checkpoint_pth'):
            ckpt = torch.load(params['checkpoint_pth'], map_location='cpu')
            model.load_state_dict(ckpt['state_dict'])
            print(f"Loaded checkpoint for fine-tuning: {params['checkpoint_pth']}")
        if params['freeze_enc'] or params['freeze_dec']:
            model.freeze_weight()
        callbacks = [pl.callbacks.ModelCheckpoint(save_last=False)]
        for i, monitor in enumerate(model.get_checkpoint_monitors()):
            monitor_name = monitor['monitor']
            checkpoint = pl.callbacks.ModelCheckpoint(
                monitor=monitor_name,
                save_top_k=1,
                mode=monitor['mode'],
                dirpath=params['experiment_dir'],
                filename=f'{{epoch}}-{{{monitor_name}:.2f}}',
                auto_insert_metric_name=True,
                save_last=(i == 0)
            )
            callbacks.append(checkpoint)
            if monitor.get('early_stopping', False):
                early_stopping = EarlyStopping(
                    monitor=monitor_name,
                    mode=monitor['mode'],
                    verbose=True,
                    patience=params['early_stopping_patience'],
                    check_on_train_epoch_end=False
                )
                callbacks.append(early_stopping)
        trainer = Trainer(
            accelerator=params['accelerator'],
            devices=params['devices'],
            max_epochs=params['max_epochs'],
            logger=None,
            log_every_n_steps=params['log_every_n_steps'],
            val_check_interval=params['val_check_interval'],
            callbacks=callbacks,
            default_root_dir=params['experiment_dir'],
            gradient_clip_val=0.5,
            gradient_clip_algorithm="value"
        )
        trainer.validate(model, dataloaders=val_loader)
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        return

    if params.get('dataset_type') == 'FP_Saved':

        exclude_inchikeys = None
        if params.get('msgym_tsv_pth'):
            msgym_df = pd.read_csv(params['msgym_tsv_pth'], sep='\t', usecols=['inchikey', 'fold'])
            exclude_inchikeys = set(msgym_df[msgym_df['fold'] == 'test']['inchikey'])
            print(f"Excluding {len(exclude_inchikeys):,} MassSpecGym test InChIKeys from Stage-1 data")

        common_dataset_kwargs = dict(
            fp_emb_pth=params['fp_rep_pth'],
            labels_pth=params['labels_pth'],
            class_transform=class_featurizer,
            val_frac=params.get('val_frac', 0.05),
            seed=params.get('seed', 0),
            exclude_inchikeys=exclude_inchikeys,
        )
        train_dataset = FPLabelDataset(split='train', **common_dataset_kwargs)
        val_dataset = FPLabelDataset(split='val', **common_dataset_kwargs)

        num_classes = len(class_featurizer.get_all_classes())
        collate_kwargs = dict(
            num_classes=num_classes,
            head_type=params.get('head_type', 'mlp'),
            n_superclass=len(class_featurizer.get_superclass_names()),
            n_class=len(class_featurizer.get_class_names()),
            n_subclass=len(class_featurizer.get_subclass_names()),
            n_intermediate=len(class_featurizer.get_intermediate_names()),
        )
        collate_fn = partial(FPLabelDataset.collate_fn, **collate_kwargs)

        train_loader = DataLoader(
            train_dataset, batch_size=params['batch_size'], shuffle=True,
            num_workers=params['num_workers'], collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=params['batch_size'], shuffle=False,
            num_workers=params['num_workers'], collate_fn=collate_fn,
        )

        model = get_model(
            params['model'], params,
            all_subclasses=class_featurizer.get_subclass_names(),
            all_superclasses=class_featurizer.get_superclass_names(),
            all_cl_classes=class_featurizer.get_class_names(),
            all_intermediate_names=class_featurizer.get_intermediate_names(),
            valid_sc_names=class_featurizer.get_superclass_names(),
            valid_cl_names=class_featurizer.get_class_names(),
            valid_sub_names=class_featurizer.get_subclass_names()
        )

        if params['freeze_enc'] or params['freeze_dec']:
            model.freeze_weight()

        callbacks = [pl.callbacks.ModelCheckpoint(save_last=False)]
        for i, monitor in enumerate(model.get_checkpoint_monitors()):
            monitor_name = monitor['monitor']
            checkpoint = pl.callbacks.ModelCheckpoint(
                monitor=monitor_name,
                save_top_k=1,
                mode=monitor['mode'],
                dirpath=params['experiment_dir'],
                filename=f'{{epoch}}-{{{monitor_name}:.2f}}',
                auto_insert_metric_name=True,
                save_last=(i == 0)
            )
            callbacks.append(checkpoint)
            if monitor.get('early_stopping', False):
                early_stopping = EarlyStopping(
                    monitor=monitor_name,
                    mode=monitor['mode'],
                    verbose=True,
                    patience=params['early_stopping_patience'],
                    check_on_train_epoch_end=False
                )
                callbacks.append(early_stopping)

        trainer = Trainer(
            accelerator=params['accelerator'],
            devices=params['devices'],
            max_epochs=params['max_epochs'],
            logger=None,
            log_every_n_steps=params['log_every_n_steps'],
            val_check_interval=params['val_check_interval'],
            callbacks=callbacks,
            default_root_dir=params['experiment_dir'],
            gradient_clip_val=0.5,
            gradient_clip_algorithm="value"
        )

        trainer.validate(model, dataloaders=val_loader)
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        return

    formula_featurizer = get_formula_featurizer(params)

    if params['use_valence']:
        valence_featurizer = get_valence_featurizer(params)
    else:
        valence_featurizer = None

    if params['path_classes'] is None:
        classes_used = class_featurizer.get_valid_classes()
    else:
        with open(params['path_classes'], 'rb') as f:
            classes_used = pickle.load(f)

    strata = MolClassStrataClassyFire([params['classyfire_pth'], params['canopus_unsupervised_structures']], classes_used, bal_mol=params['mol_to_class'])

    if params['unsupervised_mol_path'] is not None:
        unsupervised_strata = MolClassStrataClassyFire(params['canopus_unsupervised_structures'], classes_used)
    else:
        unsupervised_strata = None

    dataset = get_ms_dataset(params['spectra_view'], params['molecule_view'], spec_featurizer, mol_featurizer, class_featurizer, formula_featurizer, valence_featurizer, params)

    print('JESTR SIZE:', len(dataset))
    
    # Init data module
    if params['use_class_bal'] and params['load_class_weight']:
        with open(params['class_weight_path'], 'rb') as f:
            saved = pickle.load(f)
        class_weight_dict = saved['class_weight']['train']
        sc_weight_dict = saved.get('sc_class_weight',  {}).get('train', None)
        cl_weight_dict = saved.get('cl_class_weight',  {}).get('train', None)
        sub_weight_dict = saved.get('sub_class_weight', {}).get('train', None)
    else:
        class_weight_dict = None
        sc_weight_dict = None
        cl_weight_dict = None   
        sub_weight_dict = None

    if params['unsupervised_mol_path'] is None:
        spec_view = params['spectra_view']
    else:
        spec_view = "None"

    print('spec_view:', spec_view)

    # Resolve num_classes
    if params['path_classes'] is not None:
        num_classes = len(classes_used)
    else:
        num_classes = len(class_featurizer.get_all_classes())

    # Per-level sizes — valid for both head types since ClassyFireTransform
    # always populates these lists; they're just empty when class_tier is a
    # single int (MLP path) rather than [2, 3, 4]
    collate_kwargs = dict(
        num_classes=num_classes,
        spec_enc=params['spec_enc'],
        spectra_view=spec_view,
        gym_batch_size=params['gym_batch_size'],
        head_type=params['head_type'],
        n_superclass=len(class_featurizer.get_superclass_names()),
        n_class=len(class_featurizer.get_class_names()),
        n_subclass=len(class_featurizer.get_subclass_names()),
        n_intermediate=len(class_featurizer.get_intermediate_names())
    )

    collate_fn = partial(MolClassDataset.collate_fn, **collate_kwargs)

    data_module = MolClassDataModule(
        dataset=dataset,
        strata=strata,
        collate_fn=collate_fn,
        unique_mol=params['unique_mol'],
        split_pth=params['split_pth'],
        batch_size=params['batch_size'],
        num_workers=params['num_workers'],
        unsupervised_strata=unsupervised_strata,
        class_weight_dict=class_weight_dict,
        equal_iceberg=params['equal_iceberg'],
        gym_batch_size=params['gym_batch_size'],
        use_class_balance=params['use_class_bal'],
        sc_weight_dict=sc_weight_dict,
        cl_weight_dict=cl_weight_dict,
        sub_weight_dict=sub_weight_dict,
        head_type=params.get('head_type', 'mlp')
    )

    if params.get('head_type', 'mlp') in ('hmcnf', 'gat_topdown', 'gat_bidir', 'chmcnn'):
        model = get_model(
            params['model'], params,
            all_subclasses=class_featurizer.get_subclass_names(),
            all_superclasses=class_featurizer.get_superclass_names(),
            all_cl_classes=class_featurizer.get_class_names(),
            all_intermediate_names=class_featurizer.get_intermediate_names(),
            valid_sc_names=class_featurizer.get_superclass_names(),
            valid_cl_names=class_featurizer.get_class_names(),
            valid_sub_names=class_featurizer.get_subclass_names()
        )
    else:
        if params['path_classes'] is None:
            eval_level = params.get('eval_level', 'class')
            if eval_level == 'class':
                classes_for_model = class_featurizer.get_class_names()
            elif eval_level == 'subclass':
                classes_for_model = class_featurizer.get_subclass_names()
            elif eval_level == 'superclass':
                classes_for_model = class_featurizer.get_superclass_names()
            else:
                classes_for_model = class_featurizer.get_all_classes()
            model = get_model(params['model'], params, all_subclasses=classes_for_model, all_cl_classes=classes_for_model)
        else:
            model = get_model(params['model'], params,
                            all_subclasses=classes_used, all_cl_classes=classes_used)

    if params['freeze_enc'] or params['freeze_dec']:
        model.freeze_weight()

    # Init logger
    logger = None

    # Init callbacks for checkpointing and early stopping
    callbacks = [pl.callbacks.ModelCheckpoint(save_last=False) ]
    for i, monitor in enumerate(model.get_checkpoint_monitors()):
        monitor_name = monitor['monitor']
        
        checkpoint = pl.callbacks.ModelCheckpoint(
            monitor=monitor_name,
            save_top_k=1,
            mode=monitor['mode'],
            dirpath=params['experiment_dir'],
            filename=f'{{epoch}}-{{{monitor_name}:.2f}}',
            auto_insert_metric_name=True,
            save_last=(i == 0)
        )
        callbacks.append(checkpoint)
        
        if monitor.get('early_stopping', False):
            early_stopping = EarlyStopping(
                monitor=monitor_name,
                mode=monitor['mode'],
                verbose=True,
                patience=params['early_stopping_patience'],
                check_on_train_epoch_end=False
            )

            callbacks.append(early_stopping)

    # Init trainer
    trainer = Trainer(
        accelerator=params['accelerator'],
        devices=params['devices'],
        max_epochs=params['max_epochs'],
        logger=logger,
        log_every_n_steps=params['log_every_n_steps'],
        val_check_interval=params['val_check_interval'],
        callbacks=callbacks,
        default_root_dir=params['experiment_dir'],
        gradient_clip_val=0.5, 
        gradient_clip_algorithm="value"
    )

    # Prepare data module to validate or test before training
    data_module.prepare_data()
    data_module.setup()

    if params['use_class_bal']:
        mol_dataset = data_module.train_mol_class_dataset
        if params.get('head_type', 'mlp') in ('hmcnf', 'chmcnn'):
            ignorer = IgnoreConstantClassHierarchy(mol_dataset)
            (sc_pos, sc_neg), (cl_pos, cl_neg), (sub_pos, sub_neg) = ignorer()
            
            ignore_pos_weights = sc_pos + cl_pos + sub_pos
            ignore_neg_weights = sc_neg + cl_neg + sub_neg
        else:
            ignorer = IgnoreConstantClass(mol_dataset.class_weight_dict, mol_dataset)
            ignore_pos_weights, ignore_neg_weights = ignorer()

        model.set_weights(
            Stage.TRAIN,
            weight_by_label=True,
            pos_weights=ignore_pos_weights,
            neg_weights=ignore_neg_weights
        )

    if params['save_class_weight']:
        mol_dataset = data_module.train_mol_class_dataset
        save_dict = {
            'class_weight': {
                'train': mol_dataset.class_weight_dict
            }
        }
        if mol_dataset.has_per_tier_wts:
            save_dict['sc_class_weight']  = {'train': mol_dataset.sc_weight_dict}
            save_dict['cl_class_weight']  = {'train': mol_dataset.cl_weight_dict}
            save_dict['sub_class_weight'] = {'train': mol_dataset.sub_weight_dict}

        with open(params['class_weight_path'], 'wb') as f:
            pickle.dump(save_dict, f)

    if params['load_class_weight'] or params['save_class_weight']:
        with open(params['class_weight_path'], 'rb') as f:
            class_weight_dict = pickle.load(f)['class_weight']['train']

        class_count_arr = torch.zeros(len(class_weight_dict))
        for curr_class in class_weight_dict:
            class_i = class_featurizer.get_class_i(curr_class)
            class_count_arr[class_i] = class_weight_dict[curr_class]
        model.set_class_count_arr(class_count_arr, len(data_module.train_dataset))

    # Validate before training
    trainer.validate(model, datamodule=data_module)

    # Train
    trainer.fit(model, datamodule=data_module)
        

def setup_parser(args, params):
    # Get current time
    now = datetime.datetime.now()
    now_formatted = now.strftime("%Y%m%d")
    
    res_folder_name = f"{now_formatted}_{params['run_name']}"
    experiment_dir = str(TEST_RESULTS_DIR / res_folder_name)
    params['experiment_dir'] = experiment_dir

    if not params['df_test_path']:
        params['df_test_path'] = os.path.join(experiment_dir, "result.pkl")

    return params


if __name__ == "__main__":
    # Suppress RDKit warnings and errors
    lg = RDLogger.logger()
    lg.setLevel(RDLogger.CRITICAL)

    parser = argparse.ArgumentParser()
    parser.add_argument("--param_pth", type=str, default="configs/params_train.yaml")

    args = parser.parse_args([] if "__file__" not in globals() else None)

    # Load base defaults, then overwrite with the experimental config
    with open('configs/params_train.yaml') as f:
        params = yaml.load(f, Loader=yaml.FullLoader)

    with open(args.param_pth) as f:
        experiment_params = yaml.load(f, Loader=yaml.FullLoader)
    params.update(experiment_params)

    params = setup_parser(args, params)

    main(params)
