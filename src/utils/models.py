from src.models.spec_encoder import SpecEncMLP_BIN, SpecFormulaTransformer, SpecMzIntTokenTransformer
from src.models.spec_encoder import SavedSpecEnc
from src.models.mol_encoder import MolEnc
from src.models.mol_encoder import FPEncoder
from src.models.encoders import MLP

from src.models.class_encoder import ClassEmbRanker
from src.models.class_encoder import ClassFPRanker
from src.models.encoders import ModelPointer

from src.models.dreams_enc import DreaMS, DreaMSFormula

import torch
import glob
import os
import pickle


def get_spec_encoder(spec_enc:str, args):

    if spec_enc == "Dreams_Saved":
        return SavedSpecEnc(args['dreams_rep_pth'])
    elif spec_enc == "FP_Saved":
        return SavedSpecEnc(args['fp_rep_pth'])

    elif spec_enc == "DreaMS":
        spec_model = DreaMS()
        spec_model.load_pretrained('cpu', args['dreams_ckpt_pth'])
        return spec_model

    elif spec_enc == "DreaMS_Formula":
        spec_model = DreaMSFormula(form_in_dim=len(args.element_list), form_dims=args.formula_dims)
        spec_model.load_pretrained('cpu', args['dreams_ckpt_pth'])
        return spec_model

    elif spec_enc == 'MLP_BIN':
        return SpecEncMLP_BIN(args)

    elif spec_enc == 'Transformer_Formula':
        return SpecFormulaTransformer(args)

    elif spec_enc == 'Transformer_MzInt':
        return SpecMzIntTokenTransformer(args)

    raise Exception('unknown spec_enc=%s'%spec_enc)

def get_mol_encoder(mol_enc: str, args):
    if mol_enc == 'GNN':
        return MolEnc(args, in_dim=78)
    elif mol_enc == 'FP':
        return FPEncoder(args)

    raise Exception('unknown mol_enc=%s'%mol_enc)


def get_fp_enc_model(args):
    return MLP(in_dim=args.fp_size, hidden_dims=[args.final_embedding_dim,args.final_embedding_dim*2,args.final_embedding_dim,], final_activation=None, dropout=0.0)

def get_mol_class_pred_model(args, num_classes):
    in_size = args.final_embedding_dim
    return MLP(in_dim=in_size, hidden_dims=args.class_decoder_dims+[num_classes], final_activation=None, dropout=args.class_decoder_dropout)

def get_class_emb_model(args, num_classes):
    if args['use_class_embedding_layer']:
        return torch.nn.Embedding(num_classes, args.final_embedding_dim)
    else:
        return MLP(in_dim=881, hidden_dims=[args.final_embedding_dim]*3, final_activation='relu', dropout=args.fc_dropout)

def _get_checkpoint_path(curr_path):
    if curr_path[-len('.ckpt'):] == ".ckpt":
        checkpoint_path = curr_path #params['checkpoint_pth']
    else:
        checkpoint_folder = curr_path
        final_folder = checkpoint_folder.split('/')[-1]
        if final_folder[:2] == "*_":
            possible_folders = [e for e in glob.glob(checkpoint_folder)]
            if len(possible_folders) == 0:
                raise Exception('no match with checkpoint_pth: %s'%checkpoint_folder)
            if len(possible_folders) > 1:
                raise Exception('multiple possible matches with checkpoint_pth, including: %s'%(str(possible_folders)))

            checkpoint_folder = possible_folders[0]

        get_hit = False
        for checkpt_path in glob.glob(os.path.join(checkpoint_folder, '*.ckpt')):
            file_name = checkpt_path.split('/')[-1].split('.')[0]
            if file_name == 'last':
                continue
            checkpoint_path = checkpt_path
            get_hit = True
            break

        if not get_hit:
            raise Exception('not checkpoint found at: %s'%checkpoint_folder)

    return checkpoint_path


def get_model(model:str, params, all_subclasses=None, all_superclasses=None, all_cl_classes=None,
              valid_sc_names=None, valid_cl_names=None, valid_sub_names=None, all_intermediate_names=None):
    # Import here to avoid circular import
    from src.models.downstream_task_module import MolecularClassModel, MolecularClassModelHierarchy

    if model == "MolClass":
        if params.get('head_type', 'mlp') in ('hmcnf', 'gat_topdown', 'gat_bidir', 'chmcnn'):
            # Load fingerprint representations
            class_rep_dict = None
            if params.get('path_class_rep_dict') is not None:
                with open(params['path_class_rep_dict'], 'rb') as f:
                    class_rep_dict = pickle.load(f)
                print(f"Loaded class fingerprint representations: {len(class_rep_dict)} classes")
            else:
                print("No path_class_rep_dict provided — using random node initialization")

            model = MolecularClassModelHierarchy(
                all_subclasses=all_subclasses,
                all_superclasses=all_superclasses,
                all_cl_classes=all_cl_classes,
                valid_sc_names=valid_sc_names,
                valid_cl_names=valid_cl_names,
                valid_sub_names=valid_sub_names,
                class_rep_dict=class_rep_dict,
                all_intermediate_names=all_intermediate_names,
                **params
            )
        else:
            model = MolecularClassModel(all_cl_classes, **params)
    else:
        raise Exception(f"Model {model} not implemented.")


    # If checkpoint path, load the model from the checkpoint instead
    if params['checkpoint_pth'] is not None:

        state_dict = {}


        checkpoint_path = _get_checkpoint_path(params['checkpoint_pth'])

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict_all = checkpoint['state_dict']

        print("Loaded Model from checkpoint: ", checkpoint_path)

        for key in state_dict_all:

            if 'spec_enc_model.' == key[:len('spec_enc_model.')]:
                continue
            if 'mol_enc_model.' == key[:len('mol_enc_model.')]:
                continue
            if 'mol_class_model.' == key[:len('mol_class_model.')]:
                continue

            state_dict[key] = state_dict_all[key]


        if params['load_spec']:
            if params['checkpoint_spec_pth'] is not None:
                checkpoint_path = _get_checkpoint_path(params['checkpoint_spec_pth'])

                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                curr_state_dict = checkpoint['state_dict']
            else:
                curr_state_dict = state_dict_all

            print("Loaded Spectra Model from checkpoint: ", checkpoint_path)

            for key in curr_state_dict:
                if 'spec_enc_model.' == key[:len('spec_enc_model.')]:
                    state_dict[key] = curr_state_dict[key]

        if params['load_mol']:
            if params['checkpoint_mol_pth'] is not None:
                checkpoint_path = _get_checkpoint_path(params['checkpoint_mol_pth'])

                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                curr_state_dict = checkpoint['state_dict']
            else:
                curr_state_dict = state_dict_all

            print("Loaded Molecule Model from checkpoint: ", checkpoint_path)

            for key in curr_state_dict:
                if 'mol_enc_model.' == key[:len('mol_enc_model.')]:
                    state_dict[key] = curr_state_dict[key]

        if params['load_class']:
            if params['checkpoint_class_pth'] is not None:
                checkpoint_path = _get_checkpoint_path(params['checkpoint_class_pth'])

                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                curr_state_dict = checkpoint['state_dict']
            else:
                curr_state_dict = state_dict_all

            print("Loaded Class decoder Model from checkpoint: ", checkpoint_path)

            for key in curr_state_dict:
                if 'mol_class_model.' == key[:len('mol_class_model.')]:
                    state_dict[key] = curr_state_dict[key]

        model.load_state_dict(state_dict, strict=False)

    return model
