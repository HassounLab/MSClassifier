#!/bin/bash
#SBATCH --job-name=mist_inference
#SBATCH --output=logs/mist_inference_%j.out
#SBATCH --error=logs/mist_inference_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
module load cuda/11.7
source ~/envs/frigid_env/bin/activate
cd <PATH_TO_FRIGID>
python scripts/data_build/run_mist_inference.py \
    --frigid-root <PATH_TO_FRIGID> \
    --data-dir <PATH_TO_FRIGID>/data/msg \
    --checkpoint <PATH_TO_FRIGID>/checkpoints/mist_msg.pt \
    --out-pkl <PATH_TO_FRIGID>/data/msg/mist_msg_fp_preds_all.pkl
