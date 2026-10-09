import pickle
import numpy as np

from abc import ABC, abstractmethod
from itertools import combinations

from src.utils.eval import get_ontology_dict
import json
import time

from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
import pickle

import tqdm


class SmilesStrata:
    """ Stratifies by smile of molecule so spectra are grouped by molecule
    """

    def __init__(self, mol_class_strata=None):
        self.mol_class_strata = mol_class_strata

    def setUp(self, smile_to_spec_ids):
        """ Provides strata to specify what molecules and spectra to apply strata upon

        :param smile_to_spec_ids: maps smiles to array of spectra ids
        :type smile_to_spec_ids: dict {str: list}
        """

        if self.mol_class_strata is not None:
            self.mol_class_strata.setUp(smile_to_spec_ids)
            print('custom spec ids:', len(smile_to_spec_ids))

            smile_to_spec_ids = {smile: smile_to_spec_ids[smile] for smile in smile_to_spec_ids if self.mol_class_strata.has_smile(smile)}
            print('size of smiles:', len(smile_to_spec_ids))

        self.smile_to_spec_ids = smile_to_spec_ids
        self.smile_list = [smile for smile in smile_to_spec_ids]
        self.spec_counter = {smile:0 for smile in self.smile_list}

    def has_strata(self, smile):
        return smile in self.smile_to_spec_ids


    def get_all_strata_list(self):
        """ Intended to give all strata regardless if there is data for it, we cannot possibly list every possible smile that does and could exist so behavior is identical to `get_strata_list`
        """

        return self.smile_list

    def get_strata_list(self):
        """ Obtains a list of each smile which the data is stratified over

        :return: list of the each smile which the data is stratified over 
        :rtype: list of str
        """
    
        return self.smile_list
    

    def __call__(self, strata):
        """ Obtains the next molecule and spectra of the provided smile strata. Handles multiple spectra in same strata by using round robin of next spectra for that molecule

        :param strata: smile to obtain a single value of that strata for
        :type strata: str

        :returns: tuple containing `smile` and `spec_id`
        :return: **smile** - smile of molecule of given smile strata
        :rtype: str
        :return: **spec_id** - spectra id of the next spectra belonging to the provided smile strata
        :rtype: int 
        """

        smile = strata
        counter = self.spec_counter[smile]
        spec_id = self.smile_to_spec_ids[smile][counter]

        self.spec_counter[smile] = (self.spec_counter[smile] + 1)%len(self.smile_to_spec_ids[smile])

        if self.mol_class_strata is not None:
            mol_classes = self.mol_class_strata.get_strata_by(smile=smile)
            mol_class = np.random.choice(mol_classes)
        else:
            mol_class = None

        return smile, spec_id, mol_class

class MolClassVecStrata(ABC):

    def __init__(self, mol_class_strata):
        self.mol_class_strata = mol_class_strata

        self.class_vec_list = None
        self.class_vec_to_smile = {}

    
    def setUp(self, smile_to_spec_ids):
        """ Provides strata to specify what molecules and spectra to apply strata upon

        :param smile_to_spec_ids: maps smiles to array of spectra ids
        :type smile_to_spec_ids: dict {str: list}
        """

        self.mol_class_strata.setUp(smile_to_spec_ids)

        for smile in self.mol_class_strata.smile_to_class:
            mol_class_list = self.mol_class_strata.smile_to_class[smile]
            mol_class_list = np.sort(mol_class_list).tolist()
            mol_class_list = tuple(mol_class_list)

            if mol_class_list not in self.class_vec_to_smile:
                self.class_vec_to_smile[mol_class_list] = []
            self.class_vec_to_smile[mol_class_list].append(smile)

        self.class_vec_list = []
        for curr_class_vec in self.class_vec_to_smile:
            self.class_vec_list.append(curr_class_vec)

    def has_strata(self, mol_class_vec):
        return mol_class_vec in self.class_vec_to_smile

    def get_all_strata_list(self):
        return self.class_vec_list

    def get_strata_list(self):
        return self.class_vec_list
    
    def get_strata_by(self, spec_id=None, smile=None):
        mol_class_vec = self.mol_class_strata.get_strata_by(spec_id, smile)
        mol_class_vec = np.sort(mol_class_vec).tolist()
        mol_class_vec = tuple(mol_class_vec)

        return mol_class_vec

    def __call__(self, strata):
        """ Obtains the next molecule and spectra of the provided molecular class strata. Picks next molecule by round robin selection of molecules in strata. Spectra provided by random molecule in strata, and selecting next spectra of molecule by round robin. Molecule and spectra may not correspond to one another as an annotated pair

        :param strata: molecular class to obtain the molecule and spectra entry for that strata
        :type strata: str

        :returns: tuple containing `smile` and `spec_id`
        :return: **smile** - smile of the next molecule of given molecular class strata
        :rtype: str
        :return: **spec_id** - spectra id of the next spectra belonging to a random molecule in the molecular class strata
        :rtype: int 
        """

        smiles_list = self.class_vec_to_smile[strata]
        #counter = self.mol_class_strata.mol_counters[strata]

        smile_i = np.random.randint(0, len(smiles_list))
        mol1 = smiles_list[smile_i]

        smile_i = np.random.randint(0, len(smiles_list))
        mol2 = smiles_list[smile_i]

        spec_i = np.random.randint(0, len(self.mol_class_strata.smile_to_spec_ids[mol2]))
        spec2_id = self.mol_class_strata.smile_to_spec_ids[mol2][spec_i]

        spec_i = np.random.randint(0, len(self.mol_class_strata.smile_to_spec_ids[mol1]))
        spec1_id = self.mol_class_strata.smile_to_spec_ids[mol1][spec_i]

        return mol1, spec2_id, strata, mol2, spec1_id
        #return mol1, spec2_id, strata, mol2, spec1_id
    

#TODO: allow missing smiles to recieve default classification

class MolClassStrata(ABC):
    
    def __init__(self, class_tier, bal_mol=False):

        self.class_tier = class_tier
        self.bal_mol = bal_mol
        
        self.class_to_smile = {}
        self.class_to_spec_ids = {}
        self.class_list = []
        self.spec_counters = {}
        self.mol_counters = {}

        self.spec_id_to_smile = {}
        self.smile_to_class = {}


        self.all_class_list = None

    def has_strata(self, mol_class):
        return mol_class in self.class_to_smile

    @abstractmethod
    def _get_ont(self, smile):
        # return list possibly empty of ontologies
        # return None, if smile not in file

        raise Exception('Not implemented')

    def setUp(self, smile_to_spec_ids):
        """ Provides strata to specify what molecules and spectra to apply strata upon

        :param smile_to_spec_ids: maps smiles to array of spectra ids
        :type smile_to_spec_ids: dict {str: list}
        """

        self.smile_to_spec_ids = smile_to_spec_ids
        for smile in smile_to_spec_ids:
            for spec_id in smile_to_spec_ids[smile]:
                self.spec_id_to_smile[spec_id] = smile

        self.spec_counters = {smile:0 for smile in smile_to_spec_ids}

        smile_list = [smile for smile in smile_to_spec_ids]

        for smile in tqdm.tqdm(smile_list):
            ontology_list = self._get_ont(smile)
            if ontology_list is None:
                continue

            curr_classes = []
            for curr_class in ontology_list:
                if curr_class not in self.class_to_smile:
                    self.class_to_smile[curr_class] = []
                    self.class_to_spec_ids[curr_class] = []

                self.class_to_smile[curr_class].append(smile)
                self.class_to_spec_ids[curr_class] += list(self.smile_to_spec_ids[smile]) #.tolist()
                curr_classes.append(curr_class)

            self.smile_to_class[smile] = curr_classes

        self.class_list = [curr_class for curr_class in self.class_to_smile]

        self.mol_counters = {curr_class:0 for curr_class in self.class_list}

    def has_smile(self, smile): # is there a known strata for the given molecule smile
        return smile in self.smile_to_class

 
    # never used       
    def get_all_strata_list(self):
        """ Obtains a list of each molecular class beloning to the criteria which the data is stratified for. Will include classes which there is no data for but would belong to the strata if there were data for it. i.e. say there are no inorganic compounds in the dataset but there is a kingdom tier for inorganic compounds, this function will still return inroganic compounds
        """
        
        return self.all_class_list

    def get_strata_list(self):
        """ Obtains a list of each molecular class which the data is stratified over. Contains only strata which are relveent to the data we are given

        :return: list of the each molecular class which the data is stratified over 
        :rtype: list of str
        """

        return self.class_list

    def get_strata_by(self, spec_id=None, smile=None):
        """
        :return: list of all molecular class cooresponding to given smile/spec
        :rtype: list of str
        """
        if not ( (spec_id is not None) ^ (smile is not None) ):
            is_spec_none = "is_none" if spec_id is None else "is_not_none"
            is_smile_none = "is_none" if smile is None else "is_not_none"
            raise Exception('Can provide 1 and only 1 field to get strat by found, spec_id=%s and smile=%s'%(is_spec_none, is_smile_none))

        if spec_id is not None:
            curr_smile = self.spec_id_to_smile[spec_id]
        elif smile is not None:
            curr_smile = smile

        class_list = self.smile_to_class.get(curr_smile, [])

        return class_list

    def __call__(self, strata):
        """ Obtains the next molecule and spectra of the provided molecular class strata. Picks next molecule by round robin selection of molecules in strata. Spectra provided by random molecule in strata, and selecting next spectra of molecule by round robin. Molecule and spectra may not correspond to one another as an annotated pair

        :param strata: molecular class to obtain the molecule and spectra entry for that strata
        :type strata: str

        :returns: tuple containing `smile` and `spec_id`
        :return: **smile** - smile of the next molecule of given molecular class strata
        :rtype: str
        :return: **spec_id** - spectra id of the next spectra belonging to a random molecule in the molecular class strata
        :rtype: int 
        """

        if self.bal_mol:
            smiles_list = self.class_to_smile[strata]

            smile_i = np.random.randint(0, len(smiles_list))
            mol1 = smiles_list[smile_i]

            smile_i = np.random.randint(0, len(smiles_list))
            mol2 = smiles_list[smile_i]
            spec_i = np.random.randint(0, len(self.smile_to_spec_ids[mol2]))
            spec2_id = self.smile_to_spec_ids[mol2][spec_i]

            spec_i = np.random.randint(0, len(self.smile_to_spec_ids[mol1]))
            spec1_id = self.smile_to_spec_ids[mol1][spec_i]

            return mol1, spec2_id, strata, mol2, spec1_id

        else:

            spec_list = self.class_to_spec_ids[strata]
            spec_i = np.random.randint(0, len(spec_list))
            spec1 = spec_list[spec_i]
            mol1 = self.spec_id_to_smile[spec1]

            spec_list = self.class_to_spec_ids[strata]
            spec_i = np.random.randint(0, len(spec_list))
            spec2 = spec_list[spec_i]
            mol2 = self.spec_id_to_smile[spec2]

            return mol1, spec2, strata, mol2, spec1

class MolClassStrataNPClassifier(MolClassStrata):
    """ Stratifies by molecular class so molecule belonging to molecular class and spectra of a molecule from that molecular class are provided. Spectra does not need to correspond to molecule
    """

    def __init__(self, path_mol_class_file, path_class_to_idx, class_tier):
        """
        :param path_mol_class_file: path to pickle file containing the molecular class identifiers for each molecule
        :type path_mol_class_file: Path or str
        :param path_class_to_idx: path to pickle file containing a dictionary that maps each molecular class name to index (counting from 0)
        :type path_class_to_idx: Path or str
        :param class_tier: class tier of what type of class that is in mol class file to run stratification over, i.e. "superclass", "class"
        :type class_tier: str {"pathway", "superclass", "class"}
        """

        super().__init__(class_tier)

        self.path_mol_class_file = path_mol_class_file
        self.mol_class_file_data = None
        
        with open(path_class_to_idx, 'rb') as f:
            all_class_to_idx = pickle.load(f)
            all_idx_to_class = {all_class_to_idx[curr_class]:curr_class for curr_class in all_class_to_idx}

        self.all_class_list = [all_idx_to_class[i] for i in range(len(all_idx_to_class))]
        

        if class_tier == "pathway":
            self.class_tier = "pathway_results"
        elif class_tier == "superclass":
            self.class_tier = "superclass_results"
        elif class_tier == "class":
            self.class_tier = "class_results"
        else:
            raise Exception('Not recognized tier: %s'%class_tier)

    def _get_ont(self, smile):
        # return list possibly empty of ontologies
        # return None, if smile not in file
        if self.mol_class_file_data is None:
            with open(self.path_mol_class_file, 'rb') as f:
                self.mol_class_file_data = pickle.load(f)

        if smile not in self.mol_class_file_data:
            return None
        return self.mol_class_file_data[smile][self.class_tier]

    def setUp(self, smile_to_spec_ids):
        super().setUp(smile_to_spec_ids)
        self.mol_class_file_data = None

class MolClassStrataClassyFire(MolClassStrata):
    """ Stratifies by molecular class so molecule belonging to molecular class and spectra of a molecule from that molecular class are provided. Spectra does not need to correspond to molecule
    """

    def __init__(self, path_mol_class_file, valid_classes, bal_mol=False):
        """
        :param path_mol_class_file: path to json file containing the molecular class identifiers for each molecule
        :type path_mol_class_file: Path or str
        :param path_class_to_idx: path to obo file containing definitions of each onotology
        :type path_class_to_idx: Path or str
        :param class_tier: class tier by index with 1 for kingdom, 2, for superclass, etc.
        :type class_tier: int
        """

        super().__init__(None, bal_mol)

        self.path_mol_class_file = path_mol_class_file
        if type(self.path_mol_class_file) is not list:
            self.path_mol_class_file = [self.path_mol_class_file]

        self.mol_class_file_data = None

        self.valid_classes = set(valid_classes)

    def _get_ont(self, smile):
        # return list possibly empty of ontologies
        # return None, if smile not in file

        extensions = [curr_file_path.split('.')[-1] for curr_file_path in self.path_mol_class_file]

        if self.mol_class_file_data is None:
            self.mol_class_file_data = []

            for curr_file_path, curr_ext in zip(self.path_mol_class_file, extensions):
                if curr_ext == 'json':
                    with open(curr_file_path, 'r') as f:
                        self.mol_class_file_data.append(json.load(f))
                elif curr_ext == 'tsv':
                    with open(curr_file_path, 'r') as f:
                        self.mol_class_file_data.append({line.split('\t')[0]: [e.strip() for e in line.split('\t')[1:]] for line in f.readlines()})

        all_terms = None
        for curr_data, curr_ext in zip(self.mol_class_file_data, extensions):
            
            if curr_ext == 'json':
                if smile not in curr_data:
                    continue
                all_terms = curr_data[smile]['Ancestors']
            elif curr_ext == 'tsv':
                mol = Chem.MolFromSmiles(smile)
                inchi = MolToInchiKey(mol)
                if inchi not in curr_data:
                    continue
                all_terms = curr_data[inchi]

        if all_terms is None:
            return None
        onts = [term for term in all_terms if term in self.valid_classes]
        return onts

    def setUp(self, smile_to_spec_ids):
        super().setUp(smile_to_spec_ids)
        self.mol_class_file_data = None
        self.ontology_dict = None
        self.ontology_dict_by_id = None
        self.tier_to_id = None

