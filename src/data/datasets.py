import pandas as pd
import json
import typing as T
import numpy as np
import torch
import massspecgym.utils as utils
from pathlib import Path
from torch.utils.data.dataset import Dataset
from torch.utils.data.dataloader import default_collate
import dgl
from collections import defaultdict
from massspecgym.data.transforms import SpecTransform, MolTransform, MolToInChIKey
from massspecgym.data.datasets import MassSpecDataset
import src.utils.data as data_utils
from torch.nn.utils.rnn import pad_sequence
from massspecgym.models.base import Stage
import pickle
import math
import itertools
from rdkit.Chem import AllChem
from rdkit import Chem

import time
import tqdm

from torch.utils.data.dataset import Subset

from src.data.strata import SmilesStrata
from src.data.strata import MolClassStrataNPClassifier
import multiprocessing as mp

#manager = mp.Manager()

class CacheJob:
    def __init__(self):
        self.key = []
        self.value = []
        self.group_name = []
        self.is_dgl = []

    def insert(self, key, value, group_name=None, is_dgl=False):
        self.key.append(key)
        self.group_name.append(group_name)

        if is_dgl:
            g = value
            deconstructed_graph = {}
                
            deconstructed_graph['edges'] = g.edges()
            deconstructed_graph['nfeat'] = {key:g.ndata[key] for key in g.ndata.keys()}
            deconstructed_graph['efeat'] = {key:g.edata[key] for key in g.edata.keys()}

            value = deconstructed_graph
            self.is_dgl.append(True)
        else:
            self.is_dgl.append(False)

        self.value.append(value)

    def __len__(self):
        return len(self.key)

    def get_KVG(self, i): # get key, value, group name triplet for ith entry in CacheJob
        key = self.key[i]
        group_name = self.group_name[i]
        if self.is_dgl[i]:
            edges = self.value[i]['edges']
            nfeat = self.value[i]['nfeat']
            efeat = self.value[i]['efeat']

            value = dgl.graph((edges[0], edges[1]))
            for key in nfeat:
                value.ndata[key] = nfeat[key]
            for key in efeat:
                value.edata[key] = efeat[key]
        else:
            value = self.value[i]

        return key, value, group_name

class Cache:
    def __init__(self):
        self.data = {}

    def has_key(self, key, group_name=None):
        if group_name is None:
            return key in self.data
        else:
            return group_name in self.data and key in self.data[group_name]

    def set(self, key, value, group_name=None):
        if group_name is None:
            self.data[key] = value
        else:
            if group_name not in self.data:
                self.data[group_name] = {}
            self.data[group_name][key] = value

    def run_queue_job(self, queue_job):
        for i in range(len(queue_job)):
            key, value, group_name = queue_job.get_KVG(i)
            self.set(key=key, value=value, group_name=group_name)

    def get(self, key, group_name=None):
        if group_name is None:
            return self.data[key]
        else:
            return self.data[group_name][key]

class CacheDoNothing:

    def __init__(self):
        pass

    def has_key(self, key, group_name=None):
        return False

    def set(self, key, value, group_name=None):
        pass

    def run_queue_job(self, queue_job):
        for i in range(len(queue_job)):
            key, value, group_name = queue_job.get_KVG(i)
            self.set(key=key, value=value, group_name=group_name)

    def get(self, key, group_name=None):
        pass


class JESTR1_MassSpecDataset(MassSpecDataset):
    """
    :param fold_splits: spectra identifiers in each fold. Key for each split name and list of identifier in dict. When None use default folds in the tsv file
    :type fold_splits: dict {str: list of str}
    """
    def __init__(
        self,
        spectra_view: str,
        fp_dir_pth: str = None,
        cons_spec_dir_pth: str = None,
        NL_spec_dir_pth: str = None,
        class_transform = None,
        formula_transform = None,
        unsupervised_mol_path=None,
        use_prec_mz=False,
        peak_count_pth=None,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.use_fp = False
        self.use_cons_spec = False
        self.use_NL_spec = False
        self.spectra_view = spectra_view

        self.class_transform = class_transform
        self.formula_transform = formula_transform

        # load fingerprints
        self._load_fp(fp_dir_pth)

        # load consensus
        self._load_cons_spec(cons_spec_dir_pth)

        # load NL specs
        self._load_NL_spec(NL_spec_dir_pth)

        self._load_unsupervised_mol(unsupervised_mol_path)

        self.cache_spectra_data = Cache()
        self.cache_mol_data = Cache()
        self.cache_formula_data = Cache()

        #print('pre-cache spectra')
        #self.init_spec_cache()
        #print('pre-cache molecule')
        #self.init_mol_cache()

        if peak_count_pth is not None:
            with open(peak_count_pth, 'rb') as f:
                peak_counts = pickle.load(f)
                self.peak_count_dict = {count:freq/len(peak_counts) for count,freq in zip(*np.unique(peak_counts, return_counts=True))}

    def update_cache(self, job_queue_dict):
        if "spec" in job_queue_dict:
            self.cache_spectra_data.run_queue_job(job_queue_dict['spec'])
        if "mol" in job_queue_dict:
            self.cache_mol_data.run_queue_job(job_queue_dict['mol'])
        if "formula" in job_queue_dict:
            self.cache_formula_data.run_queue_job(job_queue_dict['formula'])

    def init_mol_cache(self):

        if len(self) >= self.num_specs():
            all_smiles = np.unique(self.metadata['smiles']).tolist() + self.unsupervised_smiles
        else:
            all_smiles = np.unique(self.metadata['smiles']).tolist()

        for smile in tqdm.tqdm(all_smiles):
            job_queue_dict = self.get_cache_mol_data(smile, get_job=True)
            self.update_cache(job_queue_dict)
            
    def init_spec_cache(self):
        for spec_i in tqdm.tqdm(range(self.num_specs())):
            job_queue_dict = self.get_cache_spec_data(spec_i, get_job=True)
            self.update_cache(job_queue_dict)

    def _load_unsupervised_mol(self, mol_pth):
        self.unsupervised_smiles = []

        if mol_pth is None:
            return

        with open(mol_pth, 'rb') as f:
            mol_list = pickle.load(f)

        for smile in mol_list:
            self.unsupervised_smiles.append(smile)

        print('total unsupervised specs:', len(self.unsupervised_smiles))

    def _load_fp(self, fp_dir_pth):
        if fp_dir_pth is not None:
            self.use_fp = True
            if fp_dir_pth:
                with open(fp_dir_pth, 'rb') as f:
                    self.smiles_to_fp = pickle.load(f)
            else:
                self.smiles_to_fp = {}
    
    def _load_cons_spec(self, cons_spec_dir_pth):
        if cons_spec_dir_pth is not None:
            self.use_cons_spec = True
            with open(cons_spec_dir_pth, 'rb') as f:
                cons_specs = pickle.load(f)

            # Convert spectra to matchms spectra
            matchMS_preparer = data_utils.PrepMatchMS(self.spectra_view)
            spectra = cons_specs.apply(matchMS_preparer.prepare,axis=1)

            self.cons_specs = dict(zip(cons_specs['smiles'].tolist(), spectra))

    def _load_NL_spec(self, NL_spec_dir_pth):
        if NL_spec_dir_pth is not None:
            self.use_NL_spec = True
            with open(NL_spec_dir_pth, 'rb') as f:
                NL_specs = pickle.load(f)

            # Convert spectra to matchms spectra
            matchMS_preparer = data_utils.PrepMatchMS(self.spectra_view)
            self.NL_specs = NL_specs.apply(matchMS_preparer.prepare,axis=1)

    def num_specs(self):
        num_spec =  super().__len__()
        return num_spec
        

    def __len__(self):
        num_spec =  self.num_specs()
        return num_spec + len(self.unsupervised_smiles)

    def get_cache_mol_data(self, smile, transform_mol=True, transform_formula=True, get_job=False):
        mol = smile

        cache_job_dict = {}
        cache_job = CacheJob()
        item_values = {}

        if transform_mol and self.mol_transform:
            if isinstance(self.mol_transform, dict):
                for key, transform in self.mol_transform.items():
                    if get_job:
                        item_value = self.cache_mol_data.get(group_name=key, key=mol) 
                        cache_job.insert(group_name=key, key=mol, value=item_value, is_dgl=False)
                    elif self.cache_mol_data.has_key(group_name=key, key=mol):
                        item_value = self.cache_mol_data.get(group_name=key, key=mol) 
                    else:
                        item_value = transform(mol) if transform is not None else mol
                        self.cache_mol_data.set(group_name=key, key=mol, value=item_value)

                    item_values[key] = item_value

            else:
                if get_job:
                    item_value = self.mol_transform(mol)
                    cache_job.insert(key=mol, value=item_value, is_dgl=False)
                if self.cache_mol_data.has_key(key=mol):
                    item_value = self.cache_mol_data.get(key=mol)
                else:
                    item_value = self.mol_transform(mol)
                    self.cache_mol_data.set(key=mol, value=item_value)

                item_values['mol'] = item_value
        else:
            item_values['mol'] = mol

        cache_job_dict['mol'] = cache_job

        cache_job = CacheJob()
        if transform_formula and self.formula_transform:
            if isinstance(self.formula_transform, dict):
                for key, transform in self.formula_transform.items():
                    if get_job:
                        item_value = transform(mol)
                        cache_job.insert(group_name=key, key=mol, value=item_value)
                    elif self.cache_formula_data.has_key(group_name=key, key=mol):
                        item_value = self.cache_formula_data.get(group_name=key, key=mol)
                    else:
                        item_value = transform(mol)
                        self.cache_formula_data.set(group_name=key, key=mol, value=item_value)

                    item_values[key] = item_value

            else:
                if get_job:
                    item_value = self.formula_transform(mol)
                    cache_job.insert(key=mol, value=item_value)
                elif self.cache_formula_data.has_key(key=mol):
                    item_value = self.cache_formula_data.get(key=mol)
                else:
                    item_value = self.formula_transform(mol)
                    self.cache_formula_data.set(key=mol, value=item_value)
                
                item_values['formula'] = item_value


        cache_job_dict['formula'] = cache_job

        if get_job:
            return cache_job_dict
        else:
            return item_values

    def get_cache_spec_data(self, i, transform_spec=True, get_job=False):
        """
        :return: dict key'd by spec_transform dict (if it is a dict) and value of each, when spec_trasnform is jsut a transform object the return is just the value
        :return: when get_job is true, obtain a CacheJob storing all transform results       
        """

        if i < self.num_specs():
            spec = self.spectra[i]

        cache_job_dict = {}
        cache_job = CacheJob()
        item_values = {}
        
        if i >= self.num_specs():
            pass
        elif transform_spec and self.spec_transform:
            if isinstance(self.spec_transform, dict):
                for key, transform in self.spec_transform.items():
                    if get_job:
                        item_value = transform(spec, get_cache_data=True) if transform is not None else spec
                        cache_job.insert(group_name=key, key=i, value=item_value)
                    elif self.cache_spectra_data.has_key(group_name=key, key=i):
                        item_value = self.cache_spectra_data.get(group_name=key, key=i)
                    else:
                        item_value = transform(spec, get_cache_data=True) if transform is not None else spec
                        self.cache_spectra_data.set(group_name=key, key=i, value=item_value)

                    item_values[key] = item_value
            else:
                if get_job:
                    item_value = self.spec_transform(spec, get_cache_data=True)
                    cache_job.insert(key=i, value=item_value)
                elif self.cache_spectra_data.has_key(key=i):
                    item_value = self.cache_spectra_data.get(key=i)
                else:
                    item_value = self.spec_transform(spec, get_cache_data=True)
                    self.cache_spectra_data.set(key=i, value=item_value)

                item_values['spec'] = item_value

        cache_job_dict['spec'] = cache_job

        if get_job:
            return cache_job_dict
        else:
            return item_values

    def __getitem__(self, i, transform_spec: bool = True, transform_mol: bool = True, transform_formula: bool = True, calc_cache_only=False):

        if i < self.num_specs():
            spec = self.spectra[i]
            metadata = self.metadata.iloc[i]
            mol = metadata["smiles"]
        else:
            mol = self.unsupervised_smiles[i - self.num_specs()]

        # Apply all transformations to the spectrum
        item = {}
        item['smiles'] = mol

        if i < self.num_specs():
            if self.return_mol_freq:
                item["mol_freq"] = metadata["mol_freq"]

            if self.return_identifier:
                item["identifier"] = metadata["identifier"]

            
            if self.use_cons_spec:
                item['cons_spec'] = self.spec_transform[self.spectra_view](self.cons_specs[mol])

            if self.use_NL_spec:
                item['NL_spec'] = self.spec_transform[self.spectra_view](self.NL_specs[i])

        spec_items = self.get_cache_spec_data(i, transform_spec=transform_spec, get_job=False)
        for key in spec_items:
            item_value = spec_items[key]
            if isinstance(self.spec_transform, dict):
                item_value = self.spec_transform[key](item_value)
            else:
                item_value = self.spec_transform(item_value)

            if 'identifier' in item and 'ICEBERG' in item['identifier']:

                probs = torch.tensor(list(self.peak_count_dict.values()))
                probs = probs/torch.sum(probs)
                num_peak_i = torch.distributions.Categorical(probs).sample()
                num_peaks = list(self.peak_count_dict.keys())[num_peak_i]

                num_peaks = min(num_peaks, item_value.shape[0])

                probs = item_value[:, -1] * 1
                probs = torch.abs(probs)
                probs = probs/torch.sum(probs)
                mask_idx = torch.multinomial(probs, num_peaks, replacement=False)
                mask = torch.zeros(probs.shape, dtype=torch.bool)

                mask[mask_idx] = True

                item_value = item_value[mask]

            item[key] = item_value

        if self.use_fp and self.smiles_to_fp:
            item['fp'] = torch.FloatTensor(self.smiles_to_fp[mol].tolist())

        mol_items = self.get_cache_mol_data(mol, transform_mol=transform_mol, transform_formula=transform_formula, get_job=False)

        for key in mol_items:
            item_value = mol_items[key]
            item[key] = item_value

        item['i'] = i

        return item

    def get_mol_feat_names(self):
        # get list of keys in dictionary obtained by getitem which correspond to molecule
        mol_feat_names = []

        if self.mol_transform:
            if isinstance(self.mol_transform, dict):
                mol_feat_names += [key for key, _ in self.mol_transform.items()]
            else:
                mol_feat_names.append('mol')
        else:
            mol_feat_names.append('mol')

        if self.return_mol_freq:
            mol_feat_names.append('mol_freq')
        if self.use_fp and self.smiles_to_fp:
            mol_feat_names.append('fp')

        return mol_feat_names

    def get_spec_feat_names(self):
        # get list of keys in dictionary obtained by getitem which correspond to spectra
        spec_feat_names = []
        if self.spec_transform:
            if isinstance(self.spec_transform, dict):
                spec_feat_names += [key for key,_ in self.spec_transform.items()]
            else:
                spec_feat_names.append('spec')
        else:
            spec_feat_names.append('spec')

        if self.return_identifier:
            spec_feat_names.append('identifier')
        if self.use_cons_spec:
            spec_feat_names.append('cons_spec')
        if self.use_NL_spec:
            spec_feat_names.append('NL_spec')

        return spec_feat_names

    def get_class_feat_names(self):
        return ['mol_classes']

class MassSpecDataset_PeakFormulas(JESTR1_MassSpecDataset):
    def __init__(
        self,
        spectra_view: str,
        spec_transform: T.Optional[T.Union[SpecTransform, T.Dict[str, SpecTransform]]],
        mol_transform: T.Optional[T.Union[MolTransform, T.Dict[str, MolTransform]]],
        pth: T.Optional[T.Union[Path, list]],
        subformula_dir_pth: T.Union[str, list],
        class_transform = None,
        formula_transform = None,
        valence_transform = None,
        fp_dir_pth: str = None,
        NL_spec_dir_pth: str = None,
        cons_spec_dir_pth: str = None,
        return_mol_freq: bool = False,
        return_identifier: bool = True,
        dtype: T.Type = torch.float32,
        unsupervised_mol_path=None,
        use_prec_mz=False,
        peak_count_pth=None
    ):
        """
        Args:
        """
        self.pth = pth
        self.spec_transform = spec_transform
        self.mol_transform = mol_transform
        self.class_transform = class_transform
        self.formula_transform = formula_transform
        self.valence_transform = valence_transform
        self.return_mol_freq = return_mol_freq
        self.pred_fp = False
        self.use_fp = False
        self.use_cons_spec = False
        self.use_NL_spec = False
        self.spectra_view = spectra_view

        if type(self.pth) is not list:
            self.pth = [self.pth]
        else:
            self.pth = [curr_pth for curr_pth in self.pth]

        for i,curr_pth in enumerate(self.pth):
            if isinstance(curr_pth, str):
                self.pth[i] = Path(curr_pth)

        self.spectra_view = spectra_view
        print("Data path: ", self.pth)
        self.metadata = []
        for curr_pth in self.pth:
            self.metadata.append(pd.read_csv(curr_pth, sep="\t"))
        self.metadata = pd.concat(self.metadata)
        print('metadata built:', len(self.metadata))

        # load subformulas
        all_spec_ids = self.metadata['identifier'].tolist()
        subformulaLoader = data_utils.Subformula_Loader(spectra_view=spectra_view, dir_path=subformula_dir_pth, use_prec_mz=use_prec_mz)
        id_to_spec = subformulaLoader(all_spec_ids, self.metadata['formula'].tolist(), self.metadata['precursor_mz'].tolist())

        # create subformula spectra if no subformula is available
        tmp_ids = [spec_id for spec_id in all_spec_ids if spec_id not in id_to_spec]
        tmp_df = self.metadata.loc[self.metadata['identifier'].isin(tmp_ids)] # originally not loc, just index directly creating a view
        tmp_df = tmp_df.copy()
        tmp_df['spec'] = tmp_df.apply(lambda row: data_utils.make_tmp_subformula_spectra(row), axis=1)
        id_to_spec.update(dict(zip(tmp_df['identifier'].tolist(), tmp_df['spec'].tolist())))
        
        
        # load fingerprints
        self._load_fp(fp_dir_pth)

        # load consensus spectra
        self._load_cons_spec(cons_spec_dir_pth)

        # load NL specs
        self._load_NL_spec(NL_spec_dir_pth)


        self.metadata = self.metadata[self.metadata['identifier'].isin(id_to_spec)]
        formula_df = pd.DataFrame.from_dict(id_to_spec, orient='index').reset_index().rename(columns={'index': 'identifier'})
        self.metadata = self.metadata.merge(formula_df, on='identifier')

        # create matchms spectra
        matchMS_preparer = data_utils.PrepMatchMS(spectra_view=spectra_view)
        self.spectra = self.metadata.apply(matchMS_preparer.prepare,axis=1)
                
        if self.return_mol_freq:
            if "inchikey" not in self.metadata.columns:
                self.metadata["inchikey"] = self.metadata["smiles"].apply(utils.smiles_to_inchi_key)
            self.metadata["mol_freq"] = self.metadata.groupby("inchikey")["inchikey"].transform("count")

        self.return_identifier = return_identifier
        self.dtype = dtype

        self._load_unsupervised_mol(unsupervised_mol_path)

        self.cache_spectra_data = Cache()
        self.cache_mol_data = Cache()
        self.cache_formula_data = Cache()
        self.cache_valence_data = Cache()

        #print('pre-cache spectra')
        #self.init_spec_cache()
        #print('pre-cache molecule')
        #self.init_mol_cache()

        if peak_count_pth is not None:
            with open(peak_count_pth, 'rb') as f:
                peak_counts = pickle.load(f)
                self.peak_count_dict = {count:freq/len(peak_counts) for count,freq in zip(*np.unique(peak_counts, return_counts=True))}
    
    def update_cache(self, job_queue_dict):
        if "spec" in job_queue_dict:
            self.cache_spectra_data.run_queue_job(job_queue_dict['spec'])
        if "mol" in job_queue_dict:
            self.cache_mol_data.run_queue_job(job_queue_dict['mol'])
        if "formula" in job_queue_dict:
            self.cache_formula_data.run_queue_job(job_queue_dict['formula'])
        if "spec_val" in job_queue_dict:
            self.cache_valence_data.run_queue_job(job_queue_dict['spec_val'])

    def get_cache_spec_data(self, i, transform_spec=True, transform_valence=True, get_job=False):
        """
        :return: dict key'd by spec_transform dict (if it is a dict) and value of each, when spec_trasnform is jsut a transform object the return is just the value
        :return: when get_job is true, obtain a CacheJob storing all transform results       
        """

        if i < self.num_specs():
            spec = self.spectra[i]

        if get_job:
            item_values = {}
            cache_job_dict = super().get_cache_spec_data(i, transform_spec=transform_spec, get_job=get_job)
        else:
            item_values = super().get_cache_spec_data(i, transform_spec=transform_spec, get_job=get_job)
            cache_job_dict = {}

        cache_job = CacheJob()

        if i >= self.num_specs():
            pass
        elif transform_valence and self.valence_transform:
            if isinstance(self.valence_transform, dict):
                for key, transform in self.valence_transform.items():
                    if get_job:
                        item_value = transform(spec) if transform is not None else spec
                        cache_job.insert(group_name=key, key=i, value=item_value)                       
                    elif self.cache_valence_data.has_key(group_name=key, key=i):
                        item_value = self.cache_valence_data.get(group_name=key, key=i)
                    else:
                        item_value = transform(spec) if transform is not None else spec
                        self.cache_valence_data.set(group_name=key, key=i, value=item_value)

                    item_values[key] = item_value

            else:
                if get_job:
                    item_value = self.valence_transform(spec)
                    cache_job.insert(key=i, value=item_value)                       
                elif self.cache_valence_data.has_key(key=i):
                    item_value = self.cache_valence_data.get(key=i)
                else:
                    item_value = self.valence_transform(spec)
                    self.cache_valence_data.set(key=i, value=item_value)
            
                item_values["spec_val"] = item_value

        cache_job_dict['spec_val'] = cache_job

        if get_job:
            return cache_job_dict
        else:
            return item_values

    def __getitem__(self, i, transform_spec: bool = True, transform_mol: bool = True, transform_formula: bool = True, transform_valence: bool = True):
        item = super().__getitem__(i, transform_spec, transform_mol, transform_formula)
        return item

class IcebergEqualDataset(Dataset):
    
    def __init__(self, spec_mol_data, batch_size, gym_batch_size):
        super().__init__()

        self.spec_mol_data = spec_mol_data
        self.indices = spec_mol_data.indices
        self.dataset = spec_mol_data.dataset

        self.iceberg_idx = np.array([i for i,curr_name in zip(self.indices, self.dataset.metadata.loc[self.indices].identifier) if 'ICEBERG' in curr_name])
        self.msgym_idx = np.array([i for i,curr_name in zip(self.indices, self.dataset.metadata.loc[self.indices].identifier) if 'MassSpecGymID' in curr_name])

        print(gym_batch_size, '/', batch_size)
        self.upper_bound_num_gym_per_iceberg = int(np.ceil(gym_batch_size / batch_size))

    def __len__(self):
        return len(self.iceberg_idx)

    def __getitem__(self, i, transform_spec: bool = True, transform_mol: bool = True, transform_formula: bool = True, transform_valence: bool = True):
        iceberg_i = self.iceberg_idx[i]
        gym_j_list = [self.msgym_idx[np.random.randint(0, len(self.msgym_idx))] for j in range(self.upper_bound_num_gym_per_iceberg)]

        item_iceberg = self.spec_mol_data.dataset[iceberg_i] 

        res = [item_iceberg]
        for gym_j in gym_j_list:
            item_gym_j = self.spec_mol_data.dataset[gym_j]
            res.append(item_gym_j)

        return res 

    def get_subset(self, idx):
        self.spec_mol_data = Subset(self.spec_mol_data.dataset, idx)
        self.indices = self.spec_mol_data.indices
        self.dataset = self.spec_mol_data.dataset

        self.iceberg_idx = np.array([i for i,curr_name in zip(self.indices, self.dataset.metadata.loc[self.indices].identifier) if 'ICEBERG' in curr_name])
        self.msgym_idx = np.array([i for i,curr_name in zip(self.indices, self.dataset.metadata.loc[self.indices].identifier) if 'MassSpecGymID' in curr_name])
        return self

class MolClassDataset(Dataset):
    """

    :param unsupervised_strata: strata stratified by class to provide class label for unsupervsied structures. None wehn spec_mol_data has no unsupervised data
    :type unsupervised_strata: None or str
    :param mix_unsupervised: when True specifies to put half of batch filled with unsupervised mol and other half with supervised mol for all batches
    :type mix_unsupervised: bool
    """
    
    def __init__(self, spec_mol_data, strata, unsupervised_strata=None, use_class_balance=False, 
                 class_weight_dict=None, sc_weight_dict=None, cl_weight_dict=None, sub_weight_dict=None,
                 head_type='mlp'):
        super().__init__()

        self.spec_mol_data = spec_mol_data
        self.strata = strata

        indices = spec_mol_data.indices
        indices = torch.tensor(indices)
        num_spec = len(spec_mol_data.dataset.metadata)
        indices = indices[indices < num_spec].numpy()


        smile_to_spec_ids = spec_mol_data.dataset.metadata.loc[indices].groupby('smiles').indices
        self.strata.setUp(smile_to_spec_ids)

        self.unsupervised_strata = unsupervised_strata
        if unsupervised_strata is not None and np.any(np.array(spec_mol_data.indices) >= num_spec):
            self.unsupervised_strata.setUp({spec_mol_data.dataset.unsupervised_smiles[i]:[spec_i] for i,spec_i in enumerate(range(
                                                                                                                            len(indices), len(spec_mol_data)
                                                                                                                          ))})
            valid_smile = [self.strata.has_smile(smile) for smile in spec_mol_data.dataset.metadata.loc[indices].smiles] + [self.unsupervised_strata.has_smile(smile) for smile in spec_mol_data.dataset.unsupervised_smiles]
        else:
            valid_smile = [self.strata.has_smile(smile) for smile in spec_mol_data.dataset.metadata.loc[indices].smiles]

        valid_idx = spec_mol_data.indices[valid_smile]

        if type(self.spec_mol_data) == Subset:
            self.spec_mol_data = Subset(spec_mol_data.dataset, valid_idx)
        else:
            self.spec_mol_data = self.spec_mol_data.get_subset(valid_idx)

        self.num_annotated = len(valid_idx[valid_idx < len(spec_mol_data.dataset.metadata)])

        self.strata_to_idx = {curr_strata:i for i,curr_strata in enumerate(
            self.spec_mol_data.dataset.class_transform.get_all_classes()
        )}

        class_transform = self.spec_mol_data.dataset.class_transform
        if hasattr(class_transform, 'sc_class_to_i') and head_type != 'mlp':
            self.sc_strata_to_idx  = class_transform.get_sc_class_to_i()
            self.cl_strata_to_idx  = class_transform.get_cl_class_to_i()
            self.sub_strata_to_idx = class_transform.get_sub_class_to_i()
            self.has_per_tier_wts  = True
            self.int_strata_to_idx    = class_transform.get_int_class_to_i()
            self.class_to_intermediate = class_transform.get_class_to_intermediate()
            self.has_intermediate_tier = len(self.int_strata_to_idx) > 0
        else:
            self.sc_strata_to_idx  = {}
            self.cl_strata_to_idx  = {}
            self.sub_strata_to_idx = {}
            self.int_strata_to_idx = {}
            self.class_to_intermediate = {}
            self.has_per_tier_wts  = False
            self.has_intermediate_tier = False
            
        if use_class_balance:

            def _build_weight_dicts(target_dicts):
                for idx in tqdm.tqdm(range(len(self))):
                    subset_idx = self.spec_mol_data.indices[idx]
                    if subset_idx >= len(self.spec_mol_data.dataset.metadata):
                        curr_idx = subset_idx - len(self.spec_mol_data.dataset.metadata)
                        mol = self.spec_mol_data.dataset.unsupervised_smiles[curr_idx]
                        strata_list = self.unsupervised_strata.get_strata_by(smile=mol)
                    else:
                        metadata = self.spec_mol_data.dataset.metadata.iloc[subset_idx]
                        mol = metadata["smiles"]
                        strata_list = self.strata.get_strata_by(smile=mol)
                    for curr_strata in strata_list:
                        for d in target_dicts:
                            if curr_strata in d:
                                d[curr_strata] += 1

            if class_weight_dict is None:
                class_weight_dict = {c: 0 for c in self.strata_to_idx}
                needs_flat_build = True
            else:
                needs_flat_build = False

            if self.has_per_tier_wts:
                if sc_weight_dict is None:
                    sc_weight_dict  = {c: 0 for c in self.sc_strata_to_idx}
                    cl_weight_dict  = {c: 0 for c in self.cl_strata_to_idx}
                    sub_weight_dict = {c: 0 for c in self.sub_strata_to_idx}
                    needs_tier_build = True
                else:
                    needs_tier_build = False
            else:
                needs_tier_build = False

            targets = []
            if needs_flat_build:
                targets.append(class_weight_dict)
            if needs_tier_build:
                targets += [sc_weight_dict, cl_weight_dict, sub_weight_dict]
            if targets:
                _build_weight_dicts(targets)

            self.class_weight_dict = class_weight_dict
            if self.has_per_tier_wts:
                self.sc_weight_dict  = sc_weight_dict
                self.cl_weight_dict  = cl_weight_dict
                self.sub_weight_dict = sub_weight_dict

    def __len__(self):
        return len(self.spec_mol_data)

    def __getitem__(self, idx):
        items = self.spec_mol_data[idx]

        if type(items) is not list:
            items = [items]
        
        for item in items:
            subset_idx = item['i']
            if subset_idx >= len(self.spec_mol_data.dataset.metadata): # indexing from the raw dataset not subset so we can get the smiles, not the data from item
                curr_idx = subset_idx - len(self.spec_mol_data.dataset.metadata)
                mol = self.spec_mol_data.dataset.unsupervised_smiles[curr_idx]
                strata_list = self.unsupervised_strata.get_strata_by(smile=mol)
            else:
                metadata = self.spec_mol_data.dataset.metadata.iloc[subset_idx]
                mol = metadata["smiles"]
                strata_list = self.strata.get_strata_by(smile=mol)

            item['mol_class_idx'] = [self.strata_to_idx[curr_strata] 
                                     for curr_strata in strata_list if curr_strata in self.strata_to_idx] 

            if self.has_per_tier_wts:
                item['sc_class_idx']  = [self.sc_strata_to_idx[s]
                                        for s in strata_list if s in self.sc_strata_to_idx]
                item['cl_class_idx']  = [self.cl_strata_to_idx[s]
                                        for s in strata_list if s in self.cl_strata_to_idx]
                item['sub_class_idx'] = [self.sub_strata_to_idx[s]
                                        for s in strata_list if s in self.sub_strata_to_idx]
                # Intermediate: look up which intermediate node each class maps to,
                # then look up that node's index - two dict lookups per class label
                if self.has_intermediate_tier:
                    item['int_class_idx'] = [
                        self.int_strata_to_idx[self.class_to_intermediate[s]]
                        for s in strata_list
                        if s in self.cl_strata_to_idx and s in self.class_to_intermediate
                        and self.class_to_intermediate[s] in self.int_strata_to_idx
                    ]
                else:
                    item['int_class_idx'] = []
        if len(items) == 1:
            return items[0]
        return items

    def _merge_iceberg_collate(batch: T.Iterable[dict], gym_batch_size=None):
        if len(batch) == 0:
            pass
        elif type(batch[0]) == list:
            new_batch = []

            if gym_batch_size is None:
                for curr_chunk in batch:
                    for curr_entry in curr_chunk:
                        new_batch.append(curr_entry)

            else:
                iceberg_batch = []
                gym_batch = []

                
                for curr_chunk in batch:
                    for curr_entry in curr_chunk:
                        if 'ICEBERG' in curr_entry['identifier']:
                            iceberg_batch.append(curr_entry)
                        else:
                            gym_batch.append(curr_entry)

                np.random.shuffle(gym_batch)
                new_batch = iceberg_batch + gym_batch[:gym_batch_size]

            batch = new_batch

        return batch

    @staticmethod
    def collate_fn(batch: T.Iterable[dict], num_classes, spec_enc: str, spectra_view: str, 
                   stage=None, gym_batch_size=None, head_type='mlp', 
                   n_superclass=0, n_class=0, n_subclass=0, n_intermediate=0) -> dict:
        batch = MolClassDataset._merge_iceberg_collate(batch, gym_batch_size)

        # main collate
        collated_batch = {}

        # calculate binary vector of classes
        B_batch_size = len(batch)

        mol_class_idx = [curr_entry['mol_class_idx'] for curr_entry in batch]
        num_strata_per_entry = torch.tensor([len(curr_entry['mol_class_idx']) for curr_entry in batch])

        batch_idx = torch.arange(B_batch_size).repeat_interleave(num_strata_per_entry)
        mol_class_idx = torch.tensor([curr_class for curr_classes in mol_class_idx for curr_class in curr_classes]).type(torch.long)

        class_vec = torch.zeros(B_batch_size, num_classes)
        class_vec[batch_idx, mol_class_idx] = 1
        collated_batch['mol_class'] = class_vec

        for entry in batch:
            del entry['mol_class_idx']

        if head_type in ('hmcnf', 'gat_topdown', 'gat_bidir', 'chmcnn'):
            def _build_level_vec(key, n_classes):
                idxs = [entry.pop(key) for entry in batch]
                counts = torch.tensor([len(x) for x in idxs])
                b_idx = torch.arange(B_batch_size).repeat_interleave(counts)
                flat = torch.tensor([c for cs in idxs for c in cs]).long()
                vec = torch.zeros(B_batch_size, n_classes)
                if len(flat) > 0:
                    vec[b_idx, flat] = 1
                return vec

            collated_batch['sc_class']  = _build_level_vec('sc_class_idx',  n_superclass)
            collated_batch['cl_class']  = _build_level_vec('cl_class_idx',  n_class)
            collated_batch['sub_class'] = _build_level_vec('sub_class_idx', n_subclass)
            if n_intermediate > 0:
                collated_batch['int_class'] = _build_level_vec('int_class_idx', n_intermediate)
            else:
                for entry in batch:
                    entry.pop('int_class_idx', None)
        else:
            for entry in batch:
                entry.pop('sc_class_idx',  None)
                entry.pop('cl_class_idx',  None)
                entry.pop('sub_class_idx', None)
                entry.pop('int_class_idx', None)

        # batch graphs
        batch_mol = []
        batch_mol_nodes= []

        for item in batch:
            batch_mol.append(item['mol'])
            batch_mol_nodes.append(item['mol'].num_nodes())

        collated_batch['mol'] = dgl.batch(batch_mol)
        collated_batch['mol_n_nodes'] = batch_mol_nodes

        # pad peaks/formulas
        if 'Formula' in spectra_view or 'Tokens' in spectra_view:
            padding_value=-5 if spec_enc in ('Transformer_Formula', 'Formula_BinnedSpec', 'Transformer_MzInt') else 0

            peaks = []
            n_peaks = []
            val_peaks = []
            for item in batch:
                peaks.append(item[spectra_view])
                n_peaks.append(len(item[spectra_view]))
                if 'spec_val' in item:
                    val_peaks.append(item['spec_val'])

            collated_batch[spectra_view] = pad_sequence(peaks, batch_first=True, padding_value=padding_value)

            if len(val_peaks) > 0:
                collated_batch['spec_val'] = pad_sequence(val_peaks, batch_first=True, padding_value=padding_value)
            collated_batch['n_peaks'] = n_peaks

        # Apply standard collate on everything else
        for k in batch[0].keys():
            if k not in collated_batch:
                collated_batch[k] = default_collate([item[k] for item in batch])

        return collated_batch


class FPLabelDataset(Dataset):
    def __init__(self, fp_emb_pth, labels_pth, class_transform, split='train', val_frac=0.05, seed=0, exclude_inchikeys=None):
        super().__init__()

        with open(fp_emb_pth, 'rb') as f:
            fp_emb_keys = set(pickle.load(f).keys())
        with open(labels_pth, 'rb') as f:
            raw_labels = pickle.load(f)

        self.class_transform = class_transform

        self.strata_to_idx     = {c: i for i, c in enumerate(class_transform.get_all_classes())}
        self.sc_strata_to_idx  = class_transform.get_sc_class_to_i()
        self.cl_strata_to_idx  = class_transform.get_cl_class_to_i()
        self.sub_strata_to_idx = class_transform.get_sub_class_to_i()
        self.int_strata_to_idx     = class_transform.get_int_class_to_i()
        self.class_to_intermediate = class_transform.get_class_to_intermediate()
        self.has_intermediate_tier = len(self.int_strata_to_idx) > 0

        all_ids = [k for k in raw_labels if k in fp_emb_keys]

        if exclude_inchikeys:
            excl = set(exclude_inchikeys)
            n_before = len(all_ids)
            all_ids = [k for k in all_ids if k not in excl]
            print(f"FPLabelDataset: excluded {n_before - len(all_ids):,} InChIKeys "
                  f"(leakage filter), {len(all_ids):,} remain")

        all_ids_sorted = sorted(all_ids)
        rng = np.random.RandomState(seed)
        shuffled = rng.permutation(len(all_ids_sorted))
        n_val = int(round(len(all_ids_sorted) * val_frac))
        val_idx_set = set(shuffled[:n_val].tolist())

        if split == 'train':
            self.identifiers = [all_ids_sorted[i] for i in range(len(all_ids_sorted)) if i not in val_idx_set]
        elif split == 'val':
            self.identifiers = [all_ids_sorted[i] for i in range(len(all_ids_sorted)) if i in val_idx_set]
        else:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")

        self.ancestor_lists = {k: raw_labels[k] for k in self.identifiers}

        print(f"FPLabelDataset[{split}]: {len(self.identifiers):,} molecules "
              f"(val_frac={val_frac}, seed={seed})")

    def __len__(self):
        return len(self.identifiers)

    def __getitem__(self, idx):
        identifier = self.identifiers[idx]
        strata_list = self.ancestor_lists[identifier]

        item = {'identifier': identifier}

        item['mol_class_idx'] = [
            self.strata_to_idx[s] for s in strata_list if s in self.strata_to_idx
        ]
        item['sc_class_idx'] = [
            self.sc_strata_to_idx[s] for s in strata_list if s in self.sc_strata_to_idx
        ]
        item['cl_class_idx'] = [
            self.cl_strata_to_idx[s] for s in strata_list if s in self.cl_strata_to_idx
        ]
        item['sub_class_idx'] = [
            self.sub_strata_to_idx[s] for s in strata_list if s in self.sub_strata_to_idx
        ]
        if self.has_intermediate_tier:
            item['int_class_idx'] = [
                self.int_strata_to_idx[self.class_to_intermediate[s]]
                for s in strata_list
                if s in self.cl_strata_to_idx and s in self.class_to_intermediate
                and self.class_to_intermediate[s] in self.int_strata_to_idx
            ]
        else:
            item['int_class_idx'] = []

        return item

    @staticmethod
    def collate_fn(batch, num_classes, head_type='mlp',
                    n_superclass=0, n_class=0, n_subclass=0, n_intermediate=0):
        collated_batch = {}
        B_batch_size = len(batch)

        mol_class_idx = [curr_entry['mol_class_idx'] for curr_entry in batch]
        num_strata_per_entry = torch.tensor([len(curr_entry['mol_class_idx']) for curr_entry in batch])
        batch_idx = torch.arange(B_batch_size).repeat_interleave(num_strata_per_entry)
        mol_class_idx = torch.tensor([c for cs in mol_class_idx for c in cs]).type(torch.long)
        class_vec = torch.zeros(B_batch_size, num_classes)
        if len(mol_class_idx) > 0:
            class_vec[batch_idx, mol_class_idx] = 1
        collated_batch['mol_class'] = class_vec

        identifiers = [entry['identifier'] for entry in batch]
        collated_batch['identifier'] = identifiers

        if head_type in ('hmcnf', 'gat_topdown', 'gat_bidir', 'chmcnn'):
            def _build_level_vec(key, n_classes):
                idxs = [entry[key] for entry in batch]
                counts = torch.tensor([len(x) for x in idxs])
                b_idx = torch.arange(B_batch_size).repeat_interleave(counts)
                flat = torch.tensor([c for cs in idxs for c in cs]).long()
                vec = torch.zeros(B_batch_size, n_classes)
                if len(flat) > 0:
                    vec[b_idx, flat] = 1
                return vec
            collated_batch['sc_class']  = _build_level_vec('sc_class_idx',  n_superclass)
            collated_batch['cl_class']  = _build_level_vec('cl_class_idx',  n_class)
            collated_batch['sub_class'] = _build_level_vec('sub_class_idx', n_subclass)
            if n_intermediate > 0:
                collated_batch['int_class'] = _build_level_vec('int_class_idx', n_intermediate)

        return collated_batch

class MistFPLabelDataset(Dataset):
    """Dataset wrapping MIST-predicted fingerprints from MassSpecGym for fine-tuning evaluation."""

    def __init__(self, mist_preds_pth, msgym_tsv_pth, class_transform, strata, fold='test'):
        super().__init__()

        with open(mist_preds_pth, 'rb') as f:
            mist_keys = set(pickle.load(f).keys())

        import pandas as pd
        msgym = pd.read_csv(msgym_tsv_pth, sep='\t', usecols=['identifier', 'smiles', 'fold'])
        fold_df = msgym[msgym['fold'] == fold]

        fold_df["identifier"] = fold_df["identifier"].astype(str)
        fold_df = fold_df[fold_df["identifier"].isin(mist_keys)]

        smile_to_spec_ids = fold_df.groupby('smiles')['identifier'].apply(list).to_dict()
        try:
            strata.setUp(smile_to_spec_ids)
            self.strata = strata
            self.has_strata = True
        except Exception:
            self.strata = None
            self.has_strata = False

        self.identifier_to_smiles = dict(zip(fold_df['identifier'], fold_df['smiles']))
        self.identifiers = list(self.identifier_to_smiles.keys())

        self.class_transform = class_transform
        self.strata_to_idx     = {c: i for i, c in enumerate(class_transform.get_all_classes())}
        self.sc_strata_to_idx  = class_transform.get_sc_class_to_i()
        self.cl_strata_to_idx  = class_transform.get_cl_class_to_i()
        self.sub_strata_to_idx = class_transform.get_sub_class_to_i()
        self.int_strata_to_idx     = class_transform.get_int_class_to_i()
        self.class_to_intermediate = class_transform.get_class_to_intermediate()
        self.has_intermediate_tier = len(self.int_strata_to_idx) > 0

        print(f"MistFPLabelDataset[{fold}]: {len(self.identifiers):,} spectra "
              f"(MIST predictions available, ClassyFire-resolvable)")

    def __len__(self):
        return len(self.identifiers)

    def __getitem__(self, idx):
        identifier = self.identifiers[idx]
        item = {'identifier': identifier}
        if self.has_strata:
            smile = self.identifier_to_smiles[identifier]
            strata_list = self.strata.get_strata_by(smile=smile)
            item['mol_class_idx'] = [self.strata_to_idx[s] for s in strata_list if s in self.strata_to_idx]
            item['sc_class_idx']  = [self.sc_strata_to_idx[s] for s in strata_list if s in self.sc_strata_to_idx]
            item['cl_class_idx']  = [self.cl_strata_to_idx[s] for s in strata_list if s in self.cl_strata_to_idx]
            item['sub_class_idx'] = [self.sub_strata_to_idx[s] for s in strata_list if s in self.sub_strata_to_idx]
            if self.has_intermediate_tier:
                item['int_class_idx'] = [
                    self.int_strata_to_idx[self.class_to_intermediate[s]]
                    for s in strata_list
                    if s in self.cl_strata_to_idx and s in self.class_to_intermediate
                    and self.class_to_intermediate[s] in self.int_strata_to_idx
                ]
            else:
                item['int_class_idx'] = []
        else:
            item['mol_class_idx'] = []
            item['sc_class_idx']  = []
            item['cl_class_idx']  = []
            item['sub_class_idx'] = []
            item['int_class_idx'] = []
        return item

    # collate_fn identical to FPLabelDataset.collate_fn -- can just reuse it
    collate_fn = FPLabelDataset.collate_fn
