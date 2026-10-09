#!/bin/bash
#SBATCH --job-name=bio_sample_abundance
#SBATCH --output=logs/bio_sample_abundance_%j.log
#SBATCH --time=0:15:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2

source setup.sh

python scripts/casestudy/sample_abundance.py \
  --stage 2 \
  --s1_pkl <PREDS_PKL_CANOPUSONLY_COMBINED> \
  --s2_pkl <PREDS_PKL_FINETUNED_COMBINED> \
  --gnps_table data/casestudy_bio/pos/GnpsTable_0_20215191223.txt \
  --threshold 0.5 \
  --top_n 25 \
  --min_features 5
