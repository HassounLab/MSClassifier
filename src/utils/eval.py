from massspecgym.utils import MyopicMCES
import numpy as np
import tqdm
from multiprocessing import Pool

import os
import pandas as pd

def get_ontology_dict(ontology_path):

    ontology_dict = {}
    ontology_dict_by_id = {}

    with open(ontology_path, 'r') as f:
        curr_data = {}
        for line in f.readlines():
            if line[:4] == "id: ":
                curr_data['id'] = line[4:].strip()
            elif line[:6] == "is_a: ":
                curr_data['is_a'] = line[6:].split('!')[0].strip()
            elif line[:6] == "name: ":
                curr_data['name'] = line[6:].strip()
            elif line[:len('def: ')] == 'def: ':
                curr_data['def'] = line[len('def: '):].strip()
            elif line[:len("synonym: ")] == "synonym: ":
                _, related_term, meta_data = line.split('"')
                related_data = {}
                related_data['term'] = related_term
                meta_data = meta_data.strip()
                split_meta = meta_data.split(' ')
                scope = split_meta[0]
                source = split_meta[1]
                curr_id = " ".join(split_meta[2:])
                
                related_data['scope'] = scope
                related_data['source'] = source
                related_data['id'] = curr_id
                 
     
                if 'synonym' not in curr_data:
                    curr_data['synonym'] = []
                curr_data['synonym'].append(related_data)

            if line.strip() == '[Term]' and len(curr_data) > 0:
                ontology_dict[curr_data['name']] = curr_data
                ontology_dict_by_id[curr_data['id']] = curr_data
                curr_data = {}

            #if len(curr_data) == 5:
            #    ontology_dict[curr_data['name']] = curr_data
            #    ontology_dict_by_id[curr_data['id']] = curr_data
            #    curr_data = {}

        if curr_data['name'] == 'Chemical entities':
            ontology_dict[curr_data['name']] = curr_data
            ontology_dict_by_id[curr_data['id']] = curr_data
        

    tier_to_id = {}
    for curr_id in ontology_dict_by_id:
        curr_tier = 0
        trace_id = curr_id
        while trace_id != "CHEMONTID:9999999":
            curr_tier += 1
            trace_id = ontology_dict_by_id[trace_id]['is_a']

        ontology_dict_by_id[curr_id]['tier'] = curr_tier
        if curr_tier not in tier_to_id:
            tier_to_id[curr_tier] = []
        tier_to_id[curr_tier].append(curr_id)

    return ontology_dict, ontology_dict_by_id, tier_to_id

def get_epoch_loss(log_df):
    mask_train = ~np.isnan(log_df.train_loss_epoch)
    mask_valid = ~np.isnan(log_df.val_loss)

    tr_columns = ['epoch'] + [col for col in log_df.columns if (col[:len("train_")] == "train_") and (col[-len("_epoch"):] == "_epoch")]
    va_columns = ['epoch'] + [col for col in log_df.columns if (col[:len("val_")] == "val_") ]

    train_df = log_df[mask_train][tr_columns].reset_index(drop=True)
    valid_df = log_df[mask_valid][va_columns].reset_index(drop=True)

    if (valid_df.iloc[0]['epoch'] == 0) and (valid_df.iloc[1]['epoch'] == 0):
        valid_df = valid_df.loc[1:].copy()
        init_df = valid_df.loc[0:1].copy()
    else:
        init_df = pd.DataFrame({col:[] for col in valid_df})

    df = pd.merge(train_df, valid_df, on='epoch', how='inner')

    return df, init_df

