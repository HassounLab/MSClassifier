import glob
import os
import sys
import numpy as np

from train import setup_parser as setup_parser_train
from train import main as main_train
from test import setup_parser as setup_parser_test
from test import main as main_test
import argparse

import yaml
import copy
from rdkit import RDLogger
from pathlib import Path
import re

def create_test_config(config, path_checkpoint, use_valid=False):
    config['use_class_bal'] = True  # always mask unseen classes at test time
    if use_valid:
        config['split_pth'] = 'data/msgym/va_split.tsv'
    else:
        config['split_pth'] = None
        
    config['stratified_rank'] = False
    if use_valid:
        config['run_name'] += "_val"
    else:
        config['run_name'] += "_test"
    config['df_test_path'] = None
    config['checkpoint_pth'] = path_checkpoint

    return config


if __name__ == "__main__":
    lg = RDLogger.logger()
    lg.setLevel(RDLogger.CRITICAL)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True, help='(Required): path to folder of config files to run on')
    parser.add_argument('--test', action='store_true', help='Specifies to run config through testing')
    parser.add_argument('--post_test', action='store_true', help='Specifies to run model through test upon completion of training')
    parser.add_argument('--post_val', action='store_true', help='Specifies to run model through valid upon completion of training')
    parser.add_argument("--dst_dir", type=str, default='',  help='directory in results folder to store results into, will create folder if not already present, defaults to results folder when not provided')
    parser.add_argument("--dst_path_test", type=str, default='', help='directory in results folder to store test run after training into, will create folder if not already present, defaults to results folder when not provided')
    parser.add_argument("--dst_path_val", type=str, default='', help='directory in results folder to store validation run after training into, will create folder if not already present, defaults to results folder when not provided')

    args = parser.parse_args([] if "__file__" not in globals() else None)

    
    config_paths = np.array(list(glob.glob(os.path.join(args.config_path, "*.yaml"))))
    if np.all(np.array([re.match('^[0-9]+_', curr_path) is not None for curr_path in config_paths])):
        step_i = [ int(curr_path.split('/')[-1].split('_')[0]) for curr_path in config_paths]
    else:
        step_i = np.arange(len(config_paths))
    sort_idx = np.argsort(step_i)
    config_paths = config_paths[sort_idx]

    for curr_path in config_paths:
        with open(curr_path) as f:
            params = yaml.load(f, Loader=yaml.FullLoader)
        
        if args.test:
            params = setup_parser_test(None, params)
            if args.dst_dir != '':
                os.makedirs(os.path.join('results', args.dst_dir), exist_ok=True)
                params['experiment_dir'] = str(os.path.join(Path(params['experiment_dir']).parent, args.dst_dir, Path(params['experiment_dir']).name))
                params['df_test_path'] = str(os.path.join(params['experiment_dir'], Path(params['df_test_path']).name))
            main_test(params)
            continue

        params = setup_parser_train(None, params)
        if args.dst_dir != '':
            os.makedirs(os.path.join('results', args.dst_dir), exist_ok=True)
            params['experiment_dir'] = str(os.path.join(Path(params['experiment_dir']).parent, args.dst_dir, Path(params['experiment_dir']).name))
        main_train(params)

        train_path = params['experiment_dir']
        print('CHECKPOINT:', train_path)
        if args.post_val:
            with open(os.path.join(train_path, 'lightning_logs', 'version_0', 'hparams.yaml')) as f:
                params = yaml.load(f, Loader=yaml.FullLoader)
            
            params = create_test_config(params, train_path, use_valid=True)
            params = setup_parser_test(None, params)
            if args.dst_path_val != '':
                os.makedirs(os.path.join('results', args.dst_path_val), exist_ok=True)
                params['experiment_dir'] = str(os.path.join(Path(params['experiment_dir']).parent, args.dst_path_val, Path(params['experiment_dir']).name))
                params['df_test_path'] = str(os.path.join(params['experiment_dir'], Path(params['df_test_path']).name))

            main_test(params)
        
        print('CHECKPOINT:', train_path)
        if args.post_test:
            with open(os.path.join(train_path, 'lightning_logs', 'version_0', 'hparams.yaml')) as f:
                params = yaml.load(f, Loader=yaml.FullLoader)
            
            params = create_test_config(params, train_path, use_valid=False)
            params = setup_parser_test(None, params)
            if args.dst_path_test != '':
                os.makedirs(os.path.join('results', args.dst_path_test), exist_ok=True)
                params['experiment_dir'] = str(os.path.join(Path(params['experiment_dir']).parent, args.dst_path_test, Path(params['experiment_dir']).name))
                params['df_test_path'] = str(os.path.join(params['experiment_dir'], Path(params['df_test_path']).name))

            main_test(params)


