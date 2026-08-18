#!/bin/bash
#SBATCH --job-name=<JOB_NAME>
#SBATCH --output=logs/<JOB_NAME>_%j.out
#SBATCH --error=logs/<JOB_NAME>_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
module load cuda/11.7
source activate ms2class_env
python train.py --param_pth configs/config_train/<CONFIG>.yaml
