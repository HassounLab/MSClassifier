#!/bin/bash
#SBATCH --job-name=bio_focal_class_boxplot
#SBATCH --output=logs/bio_focal_class_boxplot_%j.log
#SBATCH --time=0:15:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2

source setup.sh

python scripts/casestudy/focal_class_boxplot.py \
  --preds_pkl <PREDS_PKL_FINETUNED_COMBINED> \
  --gnps_table data/casestudy_bio/pos/GnpsTable_0_20215191223.txt \
  --out_pdf figures/casestudy_bio_focal_class_boxplot.pdf \
  --out_png figures/casestudy_bio_focal_class_boxplot.png \
  --threshold 0.5
