"""
SDF FORMAT
##########
<idetnfier : smile> # identifier is a smile string whoch matches entry in msgym file
[molecule information]
M  END
> <InChIKey>
InChIKey=...
> <SMILES>
...
> <Kingdom>
...
> <Superclass>
...
> <Class>
...
> <Subclass>
...
> <Intermediate Nodes>
...
> <direct Parent>
...
> <Alternative Parents>
tab seperated fields
> <Molecular Framework>
...
> <Substituents>
tabe seperated fields
> <Structure-based description>
...
> <Ancestors>
tab seperated fields
> <External Descriptors>
...
$$$$

JSON FORMAT
###########
id (int): id of batch run, text is smile which matches the smile in msgym
label (str): name of batch
classification_status (str): {Done or ???}
number_of_elements (int): num runs in batch
number_of_pages (int): group elements into pages, how many pages are there for this many data points
invalid_entities (list): which ones failed
entities (list of dict): list of data entry
    * identifier (str): string identifier should be smile
    * smiles (str): smiles built for molecule, not necessarily same as identifier
    * inchikey (str): "InChIKey=<inchikey str>"
    * kingdom (dict): organic or inorganic
        - name : name of kingdom
        - description: desc...
    - chemont_id: 'CHEMONTID:<ID>'
        - url: url for ontology
    * superclass: next tier
    * class (str or None)
    * subclass
    * intermediate_nodes (list): ???
    * direct_parent (dict): specifies parent ontology data
    * alternative_parents (list of dict): ...
    * molecular_framework (str): name of framework?
    * substituents (list of str): list of many ontology terms
    * description (str): specific description of this entire hiearchy
    * external_descriptors (list): ???
    * ancestors (list of str): list of ancestor ontology
    * predicted_chebi_terms (list): chebi terms
    * predicted_lipidmaps_terms (list): ???
    * classification_version (str): version
"""

def read_sdf(lines):
    """
    dict by identifier (smile) -> dict
        * inner dict has following keys: ['InChIKey', 'SMILES', 'Kingdom', 'Superclass', 'Class', 'Subclass', 'Intermediate Nodes', 'Direct Parent', 'Alternative Parents', 'Molecular Framework', 'Substituents', 'Structure-based description', 'Ancestors', 'External Descriptors']
    """
    res = {}

    curr_id = None
    curr_entry = {}
    read_region = False
    last_header = None
    for line in lines:
        line = line.strip()
        if curr_id is None:
            curr_id = line
        elif "M  END" == line:
            read_region = True

        elif "$$$$" == line:
            res[curr_id] = curr_entry
            curr_id = None
            curr_entry = {}
            read_region = False
            last_header = None

        elif read_region:
            if len(line) > 3 and line[:3] == "> <":
                last_header = line[3:-1]
            elif last_header is not None:
                curr_entry[last_header] = line
                last_header = None

    if curr_id is not None:
        res[curr_id] = curr_entry
    return res

import json
import glob
import pandas as pd
import numpy as np

import tqdm

# just get kingdom, superclass, class, subclass
# check smile matches

df = pd.read_csv('../data/msgym/MassSpecGym.tsv', sep='\t')
smiles_list = np.unique(df.smiles)
smiles_list = set([e for e in smiles_list])

classes_dict = {}

files_list = list(glob.glob('process_smile/*.json'))
for file_path in tqdm.tqdm(files_list):
    with open(file_path, 'r') as f:
        data = json.load(f)

    for entity in data['entities']:
        curr_id = entity['identifier']
        entry_data = {}
        entry_data['kingdom'] = entity['kingdom']
        entry_data['superclass'] = entity['superclass']
        entry_data['class'] = entity['class']
        entry_data['subclass'] = entity['subclass']

        classes_dict[curr_id] = entry_data


files_list = list(glob.glob('process_smile/*.sdf'))
for file_path in tqdm.tqdm(files_list):
    with open(file_path, 'r') as f:
        data = f.readlines()

    res = read_sdf(data)

    for curr_id in res:
        entity = res[curr_id]
        entry_data = {}
        if len(entity) == 0:
            continue
        entry_data['kingdom'] = entity['Kingdom'] if entity['Kingdom'] != "" else None
        entry_data['superclass'] = entity['Superclass'] if entity['Superclass'] != "" else None
        entry_data['class'] = entity['Class'] if entity['Class'] != "" else None
        entry_data['subclass'] = entity['Subclass'] if entity['Subclass'] != "" else None

        classes_dict[curr_id] = entry_data

print(len(classes_dict), len(smiles_list))
        
