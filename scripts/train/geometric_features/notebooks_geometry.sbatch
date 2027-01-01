#!/usr/bin/env bash
# Builds and runs the window-mapping notebooks of all six weights, then the comparison.
#SBATCH --job-name=geo_notebooks
#SBATCH --partition=rtx4090
#SBATCH --gpus=rtx_4090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-04:00:00
#SBATCH --output=out/%x_%J.out

source "$SLURM_SUBMIT_DIR/scripts/train/geometric_features/common.sh"
# common.sh selects Agg for scripts; notebooks need the inline backend to keep their figures.
export MPLBACKEND=module://matplotlib_inline.backend_inline
python notebooks/build_geometric_notebooks.py --execute
