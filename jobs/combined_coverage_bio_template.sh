#!/bin/bash
#SBATCH --job-name=combined_coverage_bio
#SBATCH --output=logs/combined_coverage_bio_%j.log
#SBATCH --time=0:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

source setup.sh

# Update --s1_pkl and --s2_pkl to point to the actual prediction directories.
python scripts/casestudy/combined_coverage.py \
  --s1_pkl <PREDS_PKL_CANOPUSONLY> \
  --s2_pkl <PREDS_PKL_FINETUNED> \
  --gt_tsv <GROUND_TRUTH_TSV> \
  --threshold 0.5 \
  --top_n 15
