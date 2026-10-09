#!/bin/bash
#SBATCH --job-name=evaluate_casestudy
#SBATCH --output=logs/evaluate_casestudy_%j.log
#SBATCH --time=0:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

source setup.sh

# Update --s1_pkl and --s2_pkl to point to the actual prediction directories.
python scripts/casestudy/hmcnf_preds.py \
  --s1_pkl <PREDS_PKL_CANOPUSONLY> \
  --s2_pkl <PREDS_PKL_FINETUNED> \
  --labels_tsv <MIST_POS_LABELS_TSV> \
  --gt_tsv <GROUND_TRUTH_TSV> \
  --out_dir results
