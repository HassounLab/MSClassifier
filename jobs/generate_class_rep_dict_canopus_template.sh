#!/bin/bash
#SBATCH --job-name=gen_class_rep_dict
#SBATCH --output=logs/gen_class_rep_dict_%j.log
#SBATCH --time=4:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

source setup.sh

python scripts/data_build/generate_class_rep_dict_canopus.py \
  --smiles_pth <CANOPUS_SMILES_PKL> \
  --labels_pth <CANOPUS_LABELS_PKL> \
  --chem_ont_pth ChemOnt_2_1.obo \
  --output_pth <CLASS_REP_DICT_CANOPUS_PKL> \
  --n_bits 512 \
  --radius 2 \
  --train_frac 0.95 \
  --seed 0
