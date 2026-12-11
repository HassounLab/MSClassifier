import numpy as np
import os

import pandas as pd

SMILE_COUNT = 1000

df = pd.read_csv('data/msgym/MassSpecGym.tsv', sep='\t')

smiles_list = df.smiles.to_numpy().flatten()
smiles_list = np.unique(smiles_list)

num_smiles = len(smiles_list)

num_full_partition = num_smiles//SMILE_COUNT

if num_full_partition == 0:
    raise Exception('SMILE_COUNT too big or dataset too small')

smiles_split_full_partition = smiles_list[:SMILE_COUNT*num_full_partition]
smiles_split_full_partition = np.split(smiles_split_full_partition, num_full_partition)

assert len(smiles_split_full_partition) == num_full_partition

remainder_smiles = smiles_list[SMILE_COUNT*num_full_partition:]

smile_partition = smiles_split_full_partition

if len(remainder_smiles) > 0:
    smile_partition += [remainder_smiles]

assert np.all(smiles_list == np.concatenate(smile_partition))

os.system('mkdir raw_smile')

for i,curr_part in enumerate(smile_partition):
    df = {'id': [], 'smile': []}

    for smile in curr_part:
        df['id'].append(smile)
        df['smile'].append(smile)

    df = pd.DataFrame(df)

    df.to_csv('raw_smile/smile_%d.tsv'%i, sep='\t', header=None, index=None)

os.system('zip -r raw_smile.zip raw_smile')



    

    
