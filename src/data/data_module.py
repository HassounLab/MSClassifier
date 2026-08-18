#TODO: remove contrastive component out of data modules

from torch.utils.data.dataloader import DataLoader
from torch.utils.data import Subset
from massspecgym.data.data_module import MassSpecDataModule
from src.data.datasets import IcebergEqualDataset
from src.data.datasets import MolClassDataset
from functools import partial
from massspecgym.models.base import Stage
import pandas as pd


from torch.utils.data import Subset

import numpy as np

import copy


class MolClassDataModule(MassSpecDataModule):
    def __init__(self, collate_fn, strata, unique_mol=False, unsupervised_strata=None, unsupervised_fold='train', use_class_balance=False, class_weight_dict=None, equal_iceberg=False, gym_batch_size=None, sc_weight_dict=None, cl_weight_dict=None, sub_weight_dict=None, head_type='mlp', **kwargs):
        super().__init__(**kwargs)
        self.collate_fn = collate_fn
        self.strata = strata
        self.unique_mol = unique_mol
        self.unsupervised_strata = unsupervised_strata
        self.unsupervised_fold = unsupervised_fold
        self.use_class_balance = use_class_balance
        self.class_weight_dict = class_weight_dict

        self.equal_iceberg = equal_iceberg

        self.persistent_workers = False
        self.gym_batch_size = gym_batch_size

        self.sc_weight_dict = sc_weight_dict
        self.cl_weight_dict = cl_weight_dict
        self.sub_weight_dict = sub_weight_dict

        self.head_type = head_type

    def setup(self, stage=None):
        """Pre-processing to be executed on every device when using distributed training."""

        # Prepare split
        if self.split_pth is None:
            self.split = self.dataset.metadata[["identifier", "fold"]]
        else:
            # NOTE: custom split is not tested
            self.split = pd.read_csv(self.split_pth, sep="\t")
            if set(self.split.columns) != {"identifier", "fold"}:
                raise ValueError('Split file must contain "id" and "fold" columns.')
            self.split["identifier"] = self.split["identifier"].astype(str)
            if set(self.dataset.metadata["identifier"]) != set(self.split["identifier"]):
                raise ValueError(
                    "Dataset item IDs must match the IDs in the split file."
                )

        self.split = self.split.set_index("identifier")["fold"]
        if not set(self.split) <= {"train", "val", "test", "other"}:
            raise ValueError(
                '"Folds" column must contain only "train", "val", "test", or "other" values.'
            )

            

        # Split dataset
        split_mask = self.split.loc[self.dataset.metadata["identifier"]].values
        if self.unsupervised_strata is not None and self.unsupervised_fold == 'train':
            num_spec = self.dataset.num_specs()
            total_size = len(self.dataset)
            train_idx = np.where(split_mask == "train")[0]
            train_idx = np.concatenate([train_idx, np.arange(num_spec, total_size)])
        else:
            train_idx = np.where(split_mask == "train")[0]
            
        if stage == "fit" or stage is None:
            self.train_dataset = Subset(
                self.dataset, train_idx
            )
            self.val_dataset = Subset(self.dataset, np.where(split_mask == "val")[0])

            
            if self.unique_mol:
                train_dataset = self.get_unique_mol_subset(self.train_dataset)
            else:
                train_dataset = self.train_dataset

            if self.equal_iceberg:
                train_dataset = IcebergEqualDataset(train_dataset, self.batch_size, self.gym_batch_size)


            if self.unsupervised_fold == 'train':
                self.train_mol_class_dataset = MolClassDataset(train_dataset, copy.deepcopy(self.strata), copy.deepcopy(self.unsupervised_strata), use_class_balance=self.use_class_balance, class_weight_dict=copy.deepcopy(self.class_weight_dict), head_type=self.head_type)
            else:
                self.train_mol_class_dataset = MolClassDataset(train_dataset, copy.deepcopy(self.strata), use_class_balance=self.use_class_balance, class_weight_dict=copy.deepcopy(self.class_weight_dict), head_type=self.head_type)

            if self.unique_mol:
                val_dataset = self.get_unique_mol_subset(self.val_dataset)
            else:
                val_dataset = self.val_dataset

            self.val_mol_class_dataset = MolClassDataset(val_dataset, copy.deepcopy(self.strata), use_class_balance=False, head_type=self.head_type)

        if stage == "test":
            if self.unsupervised_strata is not None and self.unsupervised_fold == 'test':
                num_spec = self.dataset.num_specs()
                total_size = len(self.dataset)
                test_idx = np.where(split_mask == "test")[0]
                test_idx = np.concatenate([test_idx, np.arange(num_spec, total_size)])
                self.test_dataset = Subset(
                    self.dataset, test_idx
                )

            else:
                self.test_dataset = Subset(self.dataset, np.where(split_mask == "test")[0])

    def get_unique_mol_subset(self, subset_dataset):
        dataset = subset_dataset.dataset
        ids = np.array(subset_dataset.indices)

        spec_ids = ids[ids < len(dataset.metadata)]
        smiles = dataset.metadata.iloc[spec_ids].smiles
        _, unique_smile_idx = np.unique(smiles, return_index=True)
        spec_ids = spec_ids[unique_smile_idx]
        other_ids = ids[ids >= len(dataset.metadata)]
        ids = np.concatenate([spec_ids, other_ids])
        ids = np.sort(ids)


        return Subset(dataset, ids)
        
    #TODO: reorganize code so we run class weight check at this stage, so that we can address unique_mol situation
    def train_dataloader(self):

        loader = DataLoader(
            self.train_mol_class_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            drop_last=False,
            collate_fn=partial(self.collate_fn, stage=Stage.TRAIN)
        )
        
        print('train loader size: ', len(loader), 'batch_size:', self.batch_size)

        return loader

    def val_dataloader(self):
        loader = DataLoader(
            self.val_mol_class_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            drop_last=False,
            collate_fn=partial(self.collate_fn, stage=Stage.VAL)
        )

        print('validation loader size: ', len(loader), 'batch_size:', self.batch_size)

        return loader
    
    def test_dataloader(self):
        if self.unique_mol:
            test_dataset = self.get_unique_mol_subset(self.test_dataset)
        else:
            test_dataset = self.test_dataset

        if self.unsupervised_fold == 'test':
            test_mol_class_dataset = MolClassDataset(test_dataset, copy.deepcopy(self.strata), copy.deepcopy(self.unsupervised_strata), use_class_balance=False, head_type=self.head_type)
        else:
            test_mol_class_dataset = MolClassDataset(test_dataset, copy.deepcopy(self.strata), use_class_balance=False, head_type=self.head_type)

        loader = DataLoader(
            test_mol_class_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            drop_last=False,
            collate_fn=self.collate_fn
        )

        print('test loader size: ', len(loader), 'batch_size:', self.batch_size)

        return loader
