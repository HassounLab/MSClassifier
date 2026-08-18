import pandas as pd
import os
import json
import numpy as np
import pickle

import numba as nb

from src.data.transforms import SpecBinner, SpecBinnerPrec, SpecBinnerLog, SpecFormulaFeaturizer, SpecFormulaMzFeaturizer, SpecMzIntTokenizer
from src.data.transformers import ClassyFireTransform
from src.data.transforms import FormulaFeaturizer
from src.data.transforms import SpecValenceFeaturizer

from massspecgym.data.transforms import SpecTransform, MolTransform
from src.data.transforms import MolToGraph
import src.data.datasets as jestr_datasets
import typing as T
from src.definitions import MSGYM_FORMULA_VECTOR_NORM, MSGYM_STANDARD_MH
import matchms
import glob

import zipfile
import tqdm

def vec_to_formula(form_vec, ele_vec):
    """vec_to_formula."""
    return "".join(f"{curr_ele}{curr_count}" if curr_count > 1 else f'{curr_ele}' for curr_ele, curr_count in zip(ele_vec, form_vec))

class Subformula_Loader:
    def __init__(self, spectra_view, dir_path, use_prec_mz=False) -> None:
        if type(dir_path) is not list:
            self.dir_path = [dir_path]
        else:
            self.dir_path = dir_path

        new_path = []
        for curr_path in self.dir_path:
            if curr_path[-len('.zip'):] == '.zip':
                new_path.append(curr_path)
            else:
                zip_files = glob.glob(os.path.join(curr_path, "*.zip"))
                if len(zip_files) == 0:
                    new_path.append(curr_path)
                else:
                    new_path += [zip_path for zip_path in zip_files]

        self.dir_path = new_path
        print('updated dir_path:', self.dir_path)
                
        self.use_prec_mz = use_prec_mz
        if spectra_view == 'SpecFormula':
            self.load = self.load_subformula_data
        elif spectra_view == "SpecFormulaMz":
            self.load = self.load_subformula_dict
        else:
            raise Exception("Spectra view is not supported.")

    def get_zip_spec(self, ids):
        id_to_spec_zip = {}
        for curr_path in self.dir_path:
            if curr_path[-len('.zip'):] != '.zip':
                continue

            num_fail = 0
            total = 0

            with zipfile.ZipFile(curr_path, 'r') as z:
                for curr_file in tqdm.tqdm(z.namelist()):
                    if '.json' not in curr_file:
                        continue
                    spec_name = curr_file.split('/')[-1].split('.')[0]
                    if spec_name not in ids:
                        continue

                    try:
                        with z.open(curr_file, 'r') as f:
                            json_data = json.load(f)
        
                        mzs = np.array(json_data['output_tbl']['mz'])
                        formulas = np.array(json_data['output_tbl']['formula'])
                        intensities = np.array(json_data['output_tbl']['ms2_inten'])
                        
                        curr_data = {
                            "formula_mzs": mzs,
                            "formula_intensities": intensities,
                            "formulas": formulas
                        }
                    
                    except:
                        curr_data = None
                        num_fail += 1
                
                    id_to_spec_zip[spec_name] = curr_data
                    total += 1

            print('zipping with; num fail:', num_fail, '; total:', total)

        return id_to_spec_zip

            
    #TODO: on call run function to get temp dict, and on each loop check those entries first via dict, otherwise resort to load function
    def __call__(self, ids, form_list, prec_mz_list):
        id_set = set(ids)
        id_to_spec_zip = self.get_zip_spec(id_set)

        print('num zip:', len(id_to_spec_zip))
        print('num ids:', len(id_set))

        id_to_form_spec = {}
        for id, curr_form, curr_prec_mz in tqdm.tqdm(zip(ids, form_list, prec_mz_list), total=len(ids)):

            if id in id_to_spec_zip:
                data = id_to_spec_zip[id]
                data = self.load(id, curr_form, curr_prec_mz, data=data)
            else:
                data = self.load(id, curr_form, curr_prec_mz)

            if data is not None:
                id_to_form_spec[id] = data
        
        return id_to_form_spec

    # handle creation of zip dict: ...
    def get_file_path(self, dir_path, spec_id, extension):
        file_name = spec_id + extension
        for curr_dir in dir_path:
            if curr_dir[-len('.zip'):] == '.zip':
                continue
            else:
                curr_path = os.path.join(curr_dir, file_name)
                if os.path.isfile(curr_path):
                    return curr_path
        return None

    def load_mist_data(self, spec_id, curr_form, curr_prec_mz, data=None):
        '''MIST subformula format:https://github.com/samgoldman97/mist/blob/main_v2/src/mist/utils/spectra_utils.py,

        precursor m/z intensity re-assigned to negative intensity to denote it if precurosr peak not present, it is assigned with -1.1 intensity
        '''
        try:
            if data is None:
                #file = os.path.join(self.dir_path, spec_id+".json")
                file = self.get_file_path(self.dir_path, spec_id, '.json')
                if file is None:
                    return None
                with open(file) as f:
                    data = json.load(f)
                mzs = np.array(data['output_tbl']['mz'])
                formulas = np.array(data['output_tbl']['formula'])
                intensities = np.array(data['output_tbl']['ms2_inten'])

            else:
                mzs = data['formula_mzs']
                intensities = data['formula_intensities'] 
                formulas = data['formulas']

            if curr_form not in formulas and self.use_prec_mz:
                mzs = np.concatenate([mzs, [curr_prec_mz]])
                formulas = np.concatenate([formulas, [curr_form]])
                intensities = np.concatenate([intensities, [1.1]])
            elif curr_form in formulas and self.use_prec_mz:
                idx = np.where(formulas == curr_form)[0][0]
                intensities[idx] = 1.1

            # sort by mzs
            ind = mzs.argsort()
            mzs = mzs[ind]
            formulas = formulas[ind]
            intensities = intensities[ind]
            return {'formulas': formulas, 'formula_mzs': mzs, 'formula_intensities': intensities}
        except:
            return None

    def load_sirius_data(self, spec_id, data):
        try:
            
            mzs = np.array([entry['mz'] for entry in data['fragments']])
            formulas = np.array([entry['molecularFormula'] for entry in data['fragments']])
            intensities = np.array([entry['relativeIntensity'] for entry in data['fragments'] ])

            intensities[formulas == data['molecularFormula']] = 1.1

            if not self.use_prec_mz:
                not_append_prec_mz = np.array([len(entry['peaks']) != 0 for entry in data['fragments']])

                mzs = mzs[not_append_prec_mz]
                formulas = formulas[not_append_prec_mz]
                intensities = intensities[not_append_prec_mz]

            # sort by mzs
            ind = mzs.argsort()
            mzs = mzs[ind]
            formulas = formulas[ind]
            intensities = intensities[ind]
            return {'formulas': formulas, 'formula_mzs': mzs, 'formula_intensities': intensities}
        except:
            return None
        
    
    def load_subformula_data(self, spec_id: str, curr_form: str, curr_prec_mz: float, data=None):
        try:
            if data is not None:
                return self.load_mist_data(spec_id, curr_form, curr_prec_mz, data=data)

            file = self.get_file_path(self.dir_path, spec_id, '.json')
            if file is None:
                return None
            with open(file) as f:
                data = json.load(f)

            if 'output_tbl' in data:
                #print('using mist formulas')
                return self.load_mist_data(spec_id, curr_form, curr_prec_mz)
            else:
                #print('using sirius formulas')
                return self.load_sirius_data(spec_id)
        except:
            return None

    def load_subformula_dict(self, spec_id: str):
        '''MIST subformula format:https://github.com/samgoldman97/mist/blob/main_v2/src/mist/utils/spectra_utils.py 
        '''
        try:
            file = self.get_file_path(self.dir_path, spec_id, '.json')
            if file is None:
                return None
            with open(file) as f:
                data = json.load(f)
            mzs = np.array(data['output_tbl']['mz'])
            formulas = np.array(data['output_tbl']['formula'])
            intensities = np.array(data['output_tbl']['ms2_inten'])

            mz_to_formulas = {mz:f for mz, f in zip(mzs, formulas)}
            for mz, f in zip(mzs, formulas):
                mz_to_formulas[mz] = f
            
            ind = mzs.argsort()
            mzs = mzs[ind]
            formulas = formulas[ind]
            intensities = intensities[ind]
            return {'formulas': mz_to_formulas, 'formula_mzs': mzs, 'formula_intensities': intensities}
        except:
            return None

def make_tmp_subformula_spectra(row):
        return {'formulas':[row['formula']], 'formula_mzs':[float(row['precursor_mz'])], 'formula_intensities':[1.0]}

def get_spec_featurizer(spectra_view: T.Union[str, list[str]],
                         params) -> T.Union[SpecTransform, T.Dict[str, SpecTransform]]:
    
    featurizers = {
        "BinnedSpectra": SpecBinnerPrec,
        "SpecBinnerLog": SpecBinnerLog,
        "SpecFormula": SpecFormulaFeaturizer,
        "SpecFormulaMz": SpecFormulaMzFeaturizer,
        'SpecMzIntTokens': SpecMzIntTokenizer}

    spectra_featurizer = {}

    if isinstance(spectra_view, str):
        spectra_view = [spectra_view]

    for view in spectra_view:
        featurizer_params = {'max_mz': params['max_mz']}
        if view in ["BinnedSpectra", "SpecBinnerLog"]:
            featurizer_params.update({'bin_width': params['bin_width']})
            featurizer_params.update({'use_prec_mz': params['use_prec_mz']})
        elif view in ["SpecFormula", "SpecFormulaMz"]:
            featurizer_params.update({'element_list': params['element_list'], 'add_intensities': params['add_intensities'], 'formula_normalize_vector': MSGYM_FORMULA_VECTOR_NORM})

        if view in ("SpecFormulaMz", 'SpecMzIntTokens'):
            featurizer_params.update({'mz_mean_std': MSGYM_STANDARD_MH, 'mask_precursor': False}) # params['mask_precursor']})
        if view == 'SpecMzIntTokens' and params['spec_enc'] == "DreaMS":
            featurizer_params.update({'norm_mz': False, 'mz_mean_std': None, 'add_prec': True})

        if view == 'SpecMzIntTokens' and params['use_prec_mz']:
            featurizer_params.update({'norm_mz': True, 'mz_mean_std': None, 'add_prec': True})

        
        spectra_featurizer[view] = featurizers[view](**featurizer_params)

    return spectra_featurizer

def get_mol_featurizer(molecule_view: T.Union[str, T.List[str]], params) -> MolTransform:
    featurizes = {'MolGraph':MolToGraph}
    mol_featurizer = {}

    if isinstance(molecule_view, str):
        molecule_view = [molecule_view]
    for view in molecule_view:
        featurizer_params = {}
        if view in ('MolGraph'):
            featurizer_params.update({'atom_feature': params['atom_feature'], 'bond_feature': params['bond_feature'], 'element_list': params['element_list']})
        
        if len(molecule_view) == 1:
            return featurizes[view](**featurizer_params)

        mol_featurizer[view] = featurizes[view](**featurizer_params)
    
    return mol_featurizer

def get_class_featurizer(params): 
    intermediate_nodes_path = params.get('intermediate_nodes_path', None)
    if params['path_classes'] is None:
        return ClassyFireTransform(None, params['chem_ont_pth'], params['class_tier'], 
                                   intermediate_nodes_path=intermediate_nodes_path)
    else:
        with open(params['path_classes'], 'rb') as f:
            classes_used = pickle.load(f)
        return ClassyFireTransform(None, params['chem_ont_pth'], params['class_tier'],
                                   all_class_names=classes_used, 
                                   intermediate_nodes_path=intermediate_nodes_path)
    
def get_formula_featurizer(params):
    featurizer_params = {'element_list': params['element_list'], 'formula_normalize_vector': MSGYM_FORMULA_VECTOR_NORM}
    return FormulaFeaturizer(**featurizer_params)

def get_valence_featurizer(params):
    featurizer_params = {'element_list': params['element_list']}
    return SpecValenceFeaturizer(**featurizer_params)
    
def get_ms_dataset(spectra_view: str,
                 mol_view: str,
                 spectra_featurizer: SpecTransform,
                 mol_featurizer: MolTransform,
                 class_featurizer,
                 formula_featurizer,
                 valence_featurizer,
                 params):
    

    # set up dataset_parameters
    dataset_pth = params['dataset_pth']
    if isinstance(dataset_pth, list) and len(dataset_pth) > 1:
        import tempfile
        merged_df = pd.concat([pd.read_csv(p, sep='\t') for p in dataset_pth])
        tmp_file = tempfile.NamedTemporaryFile(suffix='.tsv', delete=False, mode='w')
        merged_df.to_csv(tmp_file.name, sep='\t', index=False)
        tmp_file.close()
        dataset_pth = tmp_file.name
    dataset_params = {'pth': dataset_pth, 'spec_transform': spectra_featurizer, 'mol_transform': mol_featurizer, 'spectra_view': spectra_view}
    dataset_params['class_transform'] = class_featurizer
    dataset_params['formula_transform'] = formula_featurizer
    if "SpecFormula" in spectra_view:
        dataset_params['valence_transform'] = valence_featurizer
    dataset_params['unsupervised_mol_path'] = params['unsupervised_mol_path']

    dataset_params['use_prec_mz'] = params['use_prec_mz']

    use_formulas = False
    if "SpecFormula" in spectra_view:
        dataset_params.update({'subformula_dir_pth': params['subformula_dir_pth']})
        use_formulas = True

    if params['use_fp']:
        dataset_params.update({'fp_dir_pth': params['fp_dir_pth']})

    if (params['model'] == "MolClass") and (params['unsupervised_mol_path'] is not None):
        dataset_params.update({'return_identifier': False})
    else:
        dataset_params.update({'return_identifier': True})

    if params['peak_count_pth'] is not None:
        dataset_params['peak_count_pth'] = params['peak_count_pth']

    # select dataset
    if use_formulas:
        dataset = jestr_datasets.MassSpecDataset_PeakFormulas(**dataset_params)
    else:
        dataset = jestr_datasets.JESTR1_MassSpecDataset(**dataset_params)

    return dataset

class PrepMatchMS:
    def __init__(self, spectra_view) -> None:

        if spectra_view == 'SpecFormula':
            self.prepare = self.specFormula
        elif spectra_view == "SpecFormulaMz":
            self.prepare = self.specFormulaMz
        elif spectra_view in ('SpecBinnerLog', 'BinnedSpectra'):
            self.prepare = self.specMzInt
        else:
            raise Exception("Spectra view is not supported.")
        
    def specFormulaMz(self, row):
        
        return matchms.Spectrum(
            mz = np.array([float(m) for m in row["mzs"].split(",")]),
            intensities = np.array(
                        [float(i) for i in row["intensities"].split(",")]
                    ),
            metadata = {'precursor_mz': row['precursor_mz'], 'formulas': row['formulas']}
        )
    
    def specFormula(self, row):


        formulas = row['formulas']
        if type(formulas) == np.ndarray:
            formulas = formulas.tolist()

        return matchms.Spectrum(
            mz = np.array(row['formula_mzs']),
            intensities = np.array(row['formula_intensities']),
            metadata = {'precursor_mz': row['precursor_mz'], 'formulas': formulas, 'precursor_formula': row['precursor_formula']}
            # formulas was an np.array
        )
    
    def specMzInt(self, row):
        return matchms.Spectrum(
            mz = row['mzs'],
            intensities = row['intensities'],
            metadata = {'precursor_mz': row['precursor_mz']}
        )
