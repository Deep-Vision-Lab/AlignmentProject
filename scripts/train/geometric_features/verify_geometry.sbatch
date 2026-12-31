#!/usr/bin/env bash
#SBATCH --job-name=geo_verify
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%J.out

source "$SLURM_SUBMIT_DIR/scripts/train/geometric_features/common.sh"
python -m scripts.geometric_features.verify --workers "$SLURM_CPUS_PER_TASK"
python -m scripts.geometric_features.visualize
