#!/bin/bash
#SBATCH --job-name=casestudy_bio_stats
#SBATCH --output=logs/casestudy_bio_stats_%j.log
#SBATCH --time=0:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2

source setup.sh

python scripts/casestudy/stats.py \
  --preds_pkl <PREDS_PKL_FINETUNED> \
  --gnps_table <GNPS_TABLE_POS> \
  --threshold 0.5
