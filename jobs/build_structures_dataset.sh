#!/bin/bash
#SBATCH --job-name=build_structures_dataset
#SBATCH --output=logs/build_structures_dataset_%j.out
#SBATCH --error=logs/build_structures_dataset_%j.err
#SBATCH --time=08:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --partition=batch

source activate ms2class_env

python scripts/data_build/build_structures_dataset.py \
    --structures_tsv data/canopus_spec/structures.tsv \
    --cid_inchikey_gz data/canopus_spec/CID-InChI-Key.gz \
    --cid_smiles_gz data/canopus_spec/CID-SMILES.gz \
    --out_dir data/canopus_full
