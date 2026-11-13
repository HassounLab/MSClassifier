#!/bin/bash
#SBATCH --job-name=gen_class_fingerprints
#SBATCH --output=logs/gen_class_fingerprints_%j.log
#SBATCH --time=2:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

source setup.sh

python scripts/data_build/generate_class_fingerprints.py \
  --dataset_pth <MSGYM_TSV> \
  --classyfire_pth <CLASSYFIRE_JSON> \
  --chem_ont_pth ChemOnt_2_1.obo \
  --output_pth <CLASS_REP_DICT_PKL> \
  --split_pth <CANOPUS_SPLIT_TSV> \
  --fp_radius 2 \
  --fp_bits 2048
