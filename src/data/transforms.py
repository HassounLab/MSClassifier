
from src.utils.eval import get_ontology_dict
import numpy as np
import torch
import matchms
from typing import Optional
from rdkit.Chem import AllChem as Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from src.definitions import CHEM_ELEMS_SMALL, RDBE_NORM
from massspecgym.data.transforms import MolTransform, SpecTransform, default_matchms_transforms
from massspecgym.data.transforms import SpecBinner
from scipy.sparse import csr_matrix

import matchms.filtering as ms_filters

from abc import ABC, abstractmethod

import dgllife.utils as chemutils
import re
import pickle

import time

class SpecBinnerPrec(SpecBinner):
    def __init__(self, max_mz=1005, bin_width=1, to_rel_intensities=True, use_prec_mz=False):
        super().__init__(max_mz, bin_width, to_rel_intensities)
        self.use_prec_mz = use_prec_mz

    def matchms_to_torch(self, spec):
        if self.use_prec_mz == False:
            return super().matchms_to_torch(spec)
        

        binned_spec = self._bin_mass_spectrum(
            mzs=np.concatenate([[float(spec.metadata['precursor_mz'])], spec.peaks.mz]),
            intensities=np.concatenate([[1.1], spec.peaks.intensities]),
            max_mz=self.max_mz,
            bin_width=self.bin_width,
            to_rel_intensities=self.to_rel_intensities,
        )
        return torch.from_numpy(binned_spec).to(torch.float)

    def __call__(self, spec, get_cache_data=False) -> torch.Tensor:
        if get_cache_data:
            return super().__call__(spec)
        else:
            return spec

class SpecBinnerLog(SpecTransform):
    def __init__(
        self,
        max_mz: float = 1005,
        bin_width: float = 1,
    ) -> None:
        self.max_mz = max_mz
        self.bin_width = bin_width
        if not (max_mz / bin_width).is_integer():
            raise ValueError("`max_mz` must be divisible by `bin_width`.")
        
    def matchms_transforms(self, spec: matchms.Spectrum) -> matchms.Spectrum:
        return default_matchms_transforms(spec, mz_to=self.max_mz, n_max_peaks=None)
    
    def matchms_to_torch(self, spec: matchms.Spectrum) -> torch.Tensor:
        """
        Bin the spectrum into a fixed number of bins.
        """
        binned_spec = self._bin_mass_spectrum(
            mzs=spec.peaks.mz,
            intensities=spec.peaks.intensities,
            max_mz=self.max_mz,
            bin_width=self.bin_width,
        )
        return torch.from_numpy(binned_spec).to(dtype=torch.float32)

    def _bin_mass_spectrum(
        self, mzs, intensities, max_mz, bin_width
    ):

        # Calculate the number of bins
        num_bins = int(np.ceil(max_mz / bin_width))

        # Calculate the bin indices for each mass
        bin_indices = np.floor(mzs -1 / bin_width).astype(int)

        # Filter out mzs that exceed max_mz
        valid_indices = bin_indices[mzs <= max_mz]
        valid_intensities = intensities[mzs <= max_mz]

        # Clip bin indices to ensure they are within the valid range
        valid_indices = np.clip(valid_indices, 0, num_bins - 1)

        # Initialize an array to store the binned intensities
        binned_intensities = np.zeros(num_bins)

        # Use np.add.at to sum intensities in the appropriate bins
        np.add.at(binned_intensities, valid_indices, valid_intensities)

        binned_intensities = binned_intensities/np.max(binned_intensities) * 999

        binned_intensities = np.log10(binned_intensities + 1) / 3

        return binned_intensities 

    def __call__(self, spec, get_cache_data=False) -> torch.Tensor:
        if get_cache_data:
            return super().__call__(spec)
        else:
            return spec

class SpecMzIntTokenizer(SpecTransform):
    def __init__(self, max_mz, mz_mean_std=None, mask_precursor=None, norm_mz=True, add_prec=False):
        self.max_mz = max_mz
        self.mz_mean_std = mz_mean_std
        self.norm_mz = norm_mz
        self.add_prec = add_prec
    def matchms_transforms(self, spec: matchms.Spectrum):
        spec = default_matchms_transforms(spec, mz_to=self.max_mz, n_max_peaks=None)
        return spec
    
    def matchms_to_torch(self, spec: matchms.Spectrum):
        matchms_spec = spec

        mzs = spec.peaks.mz
        intensities = spec.peaks.intensities
        spec = np.zeros((len(mzs), 2))


        if self.mz_mean_std:
            mz = (mzs-self.mz_mean_std['mz_mean'])/self.mz_mean_std['mz_std']
        elif self.norm_mz:
            mz = mzs/self.max_mz
        
        spec[:, 0] = mz
        spec[:, 1] = intensities

        if self.add_prec:
            prec_intens = 1.1
            prec_mz = matchms_spec.metadata['precursor_mz']

            if self.mz_mean_std:
                prec_mz = (prec_mz-self.mz_mean_std['mz_mean'])/self.mz_mean_std['mz_std']
            elif self.norm_mz:
                prec_mz = prec_mz/self.max_mz
            
            spec = np.vstack([spec, np.array([[prec_mz, prec_intens]])])

        return torch.from_numpy(spec).to(torch.float)

    def __call__(self, spec, get_cache_data=False) -> torch.Tensor:
        if get_cache_data:
            return super().__call__(spec)
        else:
            return spec

class SpecFormulaMzFeaturizer(SpecTransform):
    ''' Uses raw mz and intensities '''

    def __init__(
            self,
            add_intensities: bool,
            max_mz: float = 1005,
            element_list: list = CHEM_ELEMS_SMALL,
            formula_normalize_vector: Optional[np.array] = None,
            mz_mean_std: dict[str, float] = None,
            mask_precursor: bool = False,
    ) -> None:
        self.max_mz = max_mz
        self.elem_to_pos = {e: i for i, e in enumerate(element_list)}
        if formula_normalize_vector is None:
            formula_normalize_vector = np.ones(len(element_list))
        self.formula_normalize_vector = formula_normalize_vector
        self.CHEM_FORMULA_SIZE = "([A-Z][a-z]*)([0-9]*)"
        self.mz_mean_std = mz_mean_std
        self.add_intensities = add_intensities
        self.mask_precursor = mask_precursor
        
    def matchms_transforms(self, spec: matchms.Spectrum):
        return spec
    
    def matchms_to_torch(self, spec: matchms.Spectrum) -> torch.Tensor:
        mzs = spec.peaks.mz
        intensities = spec.peaks.intensities
        formulas = spec.metadata['formulas'] # mz to formula dict
        formulas = np.array(formulas)

        peak_idx = np.where(mzs <= self.max_mz)[0]
        mzs = mzs[peak_idx]
        intensities = intensities[peak_idx]
        formulas = [formulas.get(mz, "NA") for mz in mzs[peak_idx]]

        if self.mask_precursor:
            try:
                precursor_i = formulas.index(spec.metadata['precursor_formula'])
                formulas[precursor_i] = 'NA'
            except:
                pass

        formulas = self._featurize_formula(formulas)
        formulas = formulas/self.formula_normalize_vector
        
        if self.mz_mean_std:
            mz = (mzs-self.mz_mean_std['mz_mean'])/self.mz_mean_std['mz_std']
        else:
            mz = mzs/self.max_mz
        
        if self.add_intensities:
            spec = np.concatenate((mz.reshape(-1,1), intensities.reshape(-1,1), formulas), axis=1)
        else:
            spec = np.concatenate((mz.reshape(-1,1), formulas), axis=1)

        return torch.from_numpy(spec)
    
    def _featurize_formula(self, formulas):
        formula_vector = np.zeros((len(formulas), len(self.elem_to_pos)))
        for i, f in enumerate(formulas):
            if f == "NA":
                # formula_vector[i] = np.zeros((1, len(self.elem_to_pos)))
                formula_vector[i] = np.ones((1, len(self.elem_to_pos))) * -1

            else:
                for (e, ct) in re.findall(self.CHEM_FORMULA_SIZE, f):
                    ct = 1 if ct == "" else int(ct)
                    try:
                        formula_vector[i][self.elem_to_pos[e]]+=ct
                    except:
                        # print(f"Couldn't vectorize {f}, element {e} not supported")
                        continue
        return formula_vector

    def __call__(self, spec, get_cache_data=False) -> torch.Tensor:
        if get_cache_data:
            return super().__call__(spec)
        else:
            return spec

class SpecValenceFeaturizer(SpecTransform):

    def __init__(self, element_list, max_mz: float= 1005):
        self.elem_to_pos = {e: i for i, e in enumerate(element_list)}
        self.CHEM_FORMULA_SIZE = "([A-Z][a-z]*)([0-9]*)"

        self.max_mz = max_mz

        self.rdbe_dict = {
            "C":2, "N":1, "P": 1, "H": -1, "Cl": -1, "Br": -1, "I": -1, "F": -1
        }

    def matchms_transforms(self, spec: matchms.Spectrum):
        res_spec = default_matchms_transforms(spec, mz_to=self.max_mz, n_max_peaks=None)
        return res_spec
    
    def matchms_to_torch(self, spec: matchms.Spectrum) -> torch.Tensor:

        mzs = spec.peaks.mz
        intensities = spec.peaks.intensities
        formulas = spec.metadata['formulas'] # list of formulas
        formulas = np.array(formulas)

        rdbe_vec = self._get_rdbe(formulas)
        rdbe_vec = rdbe_vec/RDBE_NORM

        rdbe_vec = rdbe_vec.astype(np.float32)

        return torch.from_numpy(rdbe_vec)

    def _get_rdbe(self, formulas):
        rdbe_vector = np.zeros(( len(formulas), 1)).astype(float)
        for i, f in enumerate(formulas):
            curr_rdbe = 0
            for (e, ct) in re.findall(self.CHEM_FORMULA_SIZE, f):
                ct = 1 if ct == "" else int(ct)
                if e not in self.rdbe_dict:
                    continue
                curr_rdbe += ct * self.rdbe_dict[e]

            rdbe_vector[i, 0] = curr_rdbe

        # normalize by rdbe of formulas from defintions.py

        return rdbe_vector

    def __call__(self, spec, get_cache_data=False) -> torch.Tensor:
        if get_cache_data:
            return super().__call__(spec)
        else:
            return spec
    
class SpecFormulaFeaturizer(SpecTransform):
    ''' Uses processed mz and intensities, excludes mz values, keep peaks with formulas only'''
    def __init__(
            self,
            add_intensities: bool,
            max_mz: float = 1005,
            element_list: list = CHEM_ELEMS_SMALL,
            formula_normalize_vector: Optional[np.array] = None,
            add_prec=False
    ) -> None:
        self.max_mz = max_mz
        self.elem_to_pos = {e: i for i, e in enumerate(element_list)}
        self.add_intensities = add_intensities
        if formula_normalize_vector is None:
            formula_normalize_vector = np.ones(len(element_list))
        self.formula_normalize_vector = np.array(formula_normalize_vector)
        self.CHEM_FORMULA_SIZE = "([A-Z][a-z]*)([0-9]*)"

        self.add_prec = add_prec

    def matchms_transforms(self, spec: matchms.Spectrum):
        res_spec = default_matchms_transforms(spec, mz_to=self.max_mz, n_max_peaks=None)
        return res_spec

    def get_cache_data(self, spec):
        """ precursor m/z , added with -1.1 intensity if prec_mz is option is true
        """
        mzs = spec.peaks.mz
        intensities = spec.peaks.intensities
        formulas = spec.metadata['formulas'] # list of formulas
        formulas = np.array(formulas)

        if self.add_prec:
            mzs = np.concatenate([ [spec.metadata['precursor_mz']], mzs])
            intensities = np.concatenate([ [1.1], intensities ])
            formulas = np.concatenate([ [spec.metadata['precursor_formula']], formulas ])

        peak_idx = np.where( (mzs <= self.max_mz) & (mzs >= 10) )[0]
        intensities = intensities[peak_idx]
        formulas = formulas[peak_idx]

        spec = self._featurize_formula(formulas)
        spec = spec/self.formula_normalize_vector

        if self.add_intensities:
            spec = np.concatenate((spec, intensities.reshape(-1,1)), axis=1)
        spec = spec.astype(np.float32)

        return csr_matrix(spec)
        
    
    def matchms_to_torch(self, spec) -> torch.Tensor:
        """ Given the data stored on cache convert into the tensor object
        """
        return torch.from_numpy(spec.toarray().astype(np.float32))

    def __call__(self, spec, get_cache_data=False) -> torch.Tensor:
        """ Given the data stored on cache convert into the tensor object

        :param get_cache_data: when True, will return cache data, otherwise exepct input is cache data and returns final tensor
        """
        if get_cache_data:
            return self.get_cache_data(self.matchms_transforms(spec))

        else:
            return self.matchms_to_torch(spec)
    
    def _featurize_formula(self, formulas):
        formula_vector = np.zeros((len(formulas), len(self.elem_to_pos)))
        
        """
        for i, f in enumerate(formulas):
            ele_list, count_list = list(zip(*re.findall(self.CHEM_FORMULA_SIZE, f)))
            count_list = [1 if e == "" else int(e) for e in count_list]
            try:
                ele_list = [self.elem_to_pos[e] for e in count_list]
            except:
                continue

            #assert len(set(ele)) == len(ele)

            formula_vector[i, ele_list] = count_list

        """
        for i, f in enumerate(formulas):
            for (e, ct) in re.findall(self.CHEM_FORMULA_SIZE, f):
                ct = 1 if ct == "" else int(ct)
                try:
                    formula_vector[i][self.elem_to_pos[e]]+=ct
                except:
                    # print(f"Couldn't vectorize {f}, element {e} not supported")
                    continue
        return formula_vector


class FormulaFeaturizer:
    def __init__(self, element_list: list = CHEM_ELEMS_SMALL, formula_normalize_vector: Optional[np.array] = None):
        self.elem_to_pos = {e: i for i, e in enumerate(element_list)}
        if formula_normalize_vector is None:
            formula_normalize_vector = np.ones(len(element_list))
        self.formula_normalize_vector = formula_normalize_vector
        self.CHEM_FORMULA_SIZE = "([A-Z][a-z]*)([0-9]*)"

    def _featurize_formula(self, formula):
        formula_vector = np.zeros(len(self.elem_to_pos),)
        for (e, ct) in re.findall(self.CHEM_FORMULA_SIZE, formula):
            ct = 1 if ct == "" else int(ct)
            try:
                formula_vector[self.elem_to_pos[e]]+=ct
            except:
                # print(f"Couldn't vectorize {f}, element {e} not supported")
                continue
        return formula_vector

    def __call__(self, smile):
        mol = Chem.MolFromSmiles(smile)
        formula = CalcMolFormula(mol)
        form_vec = self._featurize_formula(formula)
        form_vec = form_vec/self.formula_normalize_vector
        form_vec = form_vec.astype(np.float32)

        return torch.from_numpy(form_vec)
        
class MolToGraph(MolTransform):
    def __init__ (self, atom_feature: str = "full", bond_feature: str = "full", element_list: list = CHEM_ELEMS_SMALL):
        self.atom_feature = atom_feature
        self.bond_feature = bond_feature
        self.node_featurizer = self._get_atom_featurizer(element_list=[ele for ele in element_list]) 
        self.edge_featurizer = self._get_bond_featurizer()
    
    def from_smiles(self, mol:str):
        mol = Chem.MolFromSmiles(mol)
        g = chemutils.mol_to_bigraph(mol, node_featurizer=self.node_featurizer, edge_featurizer=self.edge_featurizer, add_self_loop = True,
                             num_virtual_nodes = 0)
        return g

    def _get_atom_featurizer(self, element_list) -> dict:
        feature_mode = self.atom_feature
        atom_mass_fun = chemutils.ConcatFeaturizer(
            [chemutils.atom_mass]
        )
        def atom_bond_type_one_hot(atom): # a one-hot specifying for each bond type if there is any bonds connecting to atom that belong to that type (can be multilabel)
            bs = atom.GetBonds()
            if len(bs) == 0:
                return [False for i in range(4)]
            else:
                bt = np.array([chemutils.bond_type_one_hot(b) for b in bs])
                return [any(bt[:, i]) for i in range(bt.shape[1])]

        def atom_type_one_hot(atom):
            return chemutils.atom_type_one_hot(
                atom, allowable_set = element_list, encode_unknown = True
            )
        
        if feature_mode == 'light':
            atom_featurizer_funs = chemutils.ConcatFeaturizer([
                chemutils.atom_mass,
                atom_type_one_hot
            ])
        elif feature_mode == 'full':
            atom_featurizer_funs = chemutils.ConcatFeaturizer([
                chemutils.atom_mass,
                atom_type_one_hot, 
                atom_bond_type_one_hot,
                chemutils.atom_degree_one_hot, 
                chemutils.atom_total_degree_one_hot,
                chemutils.atom_explicit_valence_one_hot,
                chemutils.atom_implicit_valence_one_hot,
                chemutils.atom_hybridization_one_hot,
                chemutils.atom_total_num_H_one_hot,
                chemutils.atom_formal_charge_one_hot,
                chemutils.atom_num_radical_electrons_one_hot,
                chemutils.atom_is_aromatic_one_hot,
                chemutils.atom_is_in_ring_one_hot,
                chemutils.atom_chiral_tag_one_hot
            ])
        elif feature_mode == 'medium':
            atom_featurizer_funs = chemutils.ConcatFeaturizer([
                chemutils.atom_mass,
                atom_type_one_hot, 
                atom_bond_type_one_hot,
                chemutils.atom_total_degree_one_hot,
                chemutils.atom_total_num_H_one_hot,
                chemutils.atom_is_aromatic_one_hot,
                chemutils.atom_is_in_ring_one_hot,
            ])
        return chemutils.BaseAtomFeaturizer(
        {"h": atom_featurizer_funs, 
        "m": atom_mass_fun}
    )

    def _get_bond_featurizer(self, self_loop=True) -> dict:
        feature_mode = self.bond_feature
        if feature_mode == 'light':
            return chemutils.BaseBondFeaturizer(
                featurizer_funcs = {'e': chemutils.ConcatFeaturizer([
                    chemutils.bond_type_one_hot
                ])}, self_loop = self_loop
            )
        elif feature_mode == 'full':
            return chemutils.CanonicalBondFeaturizer(
                bond_data_field='e', self_loop = self_loop
            )

class MolClassTransform(ABC):
    
    def __init__(self):
        self.class_dict = {}
        self.all_class_names = []

        self.class_to_i = {}

    @abstractmethod
    def _init_classes(self):
        """
        :return: **class_dict**
        :return: **all_class_list**
        """
        return dict(), list()

    def get_class(self, class_name):
        return self.class_dict[class_name]

    def get_class_i(self, class_name):
        return self.class_to_i[class_name]

    @abstractmethod
    def get_valid_classes(self):
        pass

    def get_all_classes(self):
        return self.all_class_names

class NPClassifierTransform(MolClassTransform):
    
    def __init__(self, path_class_rep_dict, path_class_to_idx):
        super().__init__()

        self.path_class_rep_dict = path_class_rep_dict
        self.path_class_to_idx = path_class_to_idx

        self.class_dict, self.all_class_names = self._init_classes()

        self.class_to_i = {curr_class:i for i,curr_class in enumerate(self.class_dict)}

    def _init_classes(self):
        
        with open(self.path_class_to_idx, 'rb') as f:
            all_class_to_idx = pickle.load(f)
            all_idx_to_class = {all_class_to_idx[curr_class]:curr_class for curr_class in all_class_to_idx}

        all_class_names = [all_idx_to_class[i] for i in range(len(all_idx_to_class))]

        if self.path_class_rep_dict is not None:
            with open(self.path_class_rep_dict, 'rb') as f:
                class_dict = pickle.load(f)
        else:
            class_dict = {}

        return class_dict, all_class_names

class ClassyFireTransform(MolClassTransform):

    TIER_INT_TO_NAME = {2: 'superclass', 3: 'class', 4: 'subclass'}

    def __init__(self, path_class_rep_dict, path_ontology, class_tier, 
                 all_class_names=None, intermediate_nodes_path=None):
        super().__init__()

        self.path_class_rep_dict = path_class_rep_dict
        self.path_ontology = path_ontology
        self.class_tier = class_tier

        self.class_dict, self.all_class_names = self._init_classes()

        if all_class_names is not None:
            all_class_names_set = set(all_class_names)
            if self.class_dict is not None:
                self.class_dict = {c: self.class_dict[c] for c in all_class_names}

            # Keep per-level lists consistent with provided all_class_names
            self.superclass_names = [c for c in self.superclass_names if c in all_class_names_set]
            self.class_names      = [c for c in self.class_names      if c in all_class_names_set]
            self.subclass_names   = [c for c in self.subclass_names   if c in all_class_names_set]

        # Flat index — unchanged, used by MLP path
        # Must be built after all_class_names filtering
        self.class_to_i     = {c: i for i, c in enumerate(self.all_class_names)}

        # Per-level indices — used by HMCNF path, each starts from 0
        # Must be built after all_class_names filtering
        self.sc_class_to_i  = {c: i for i, c in enumerate(self.superclass_names)}
        self.cl_class_to_i  = {c: i for i, c in enumerate(self.class_names)}
        self.sub_class_to_i = {c: i for i, c in enumerate(self.subclass_names)}

        # Optionally use intermediate tier
        self.class_to_intermediate = {}
        self.intermediate_names    = []
        self.int_class_to_i        = {}
        if intermediate_nodes_path is not None:
            with open(intermediate_nodes_path, 'rb') as f:
                int_data = pickle.load(f)
            self.class_to_intermediate = int_data['class_to_intermediate']
            self.intermediate_names    = int_data['intermediate_names']
            self.int_class_to_i        = {n: i for i, n in enumerate(self.intermediate_names)}

    def _init_classes(self):
        """
        :return: **class_dict** - a dictionary to map a class to the average fingerprint 
                 for that class, None when not provided
        :return: **all_class_names** - all classyfire ontologies present or not in dataset 
                 for given hierarchy tiers
        """
        ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict(self.path_ontology)

        all_class_names = []

        self.superclass_names = []
        self.class_names      = []
        self.subclass_names   = []

        tier_map = {
            'superclass': self.superclass_names,
            'class':      self.class_names,
            'subclass':   self.subclass_names,
        }

        if type(self.class_tier) == list:
            class_tier_list = self.class_tier
        else:
            class_tier_list = [self.class_tier]

        for curr_tier in class_tier_list:
            tier_name = self.TIER_INT_TO_NAME.get(curr_tier, None)
            for ont_id in tier_to_id[curr_tier]:
                curr_class = ontology_dict_by_id[ont_id]['name']
                all_class_names.append(curr_class)
                if tier_name in tier_map:
                    tier_map[tier_name].append(curr_class)

        if self.path_class_rep_dict is not None:
            with open(self.path_class_rep_dict, 'rb') as f:
                class_dict = pickle.load(f)
        else:
            class_dict = None

        return class_dict, all_class_names

    def get_valid_classes(self):
        if self.class_dict is None:
            return self.all_class_names
        return [c for c in self.class_dict]

    def get_valid_superclass_names(self):
        if self.class_dict is None:
            return self.superclass_names
        return [c for c in self.superclass_names if c in self.class_dict]

    def get_valid_class_names(self):
        if self.class_dict is None:
            return self.class_names
        return [c for c in self.class_names if c in self.class_dict]

    def get_valid_subclass_names(self):
        if self.class_dict is None:
            return self.subclass_names
        return [c for c in self.subclass_names if c in self.class_dict]

    def get_superclass_names(self): return self.superclass_names
    def get_class_names(self):      return self.class_names
    def get_subclass_names(self):   return self.subclass_names

    def get_sc_class_to_i(self):    return self.sc_class_to_i
    def get_cl_class_to_i(self):    return self.cl_class_to_i
    def get_sub_class_to_i(self):   return self.sub_class_to_i   

    def get_int_class_to_i(self):        return self.int_class_to_i
    def get_intermediate_names(self):    return self.intermediate_names
    def get_class_to_intermediate(self): return self.class_to_intermediate    
    
        
        
        
        
