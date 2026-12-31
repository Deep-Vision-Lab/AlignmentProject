#!/usr/bin/env bash
# Real-pair evaluation of the four models, then the combined report.
#SBATCH --job-name=geo_eval
#SBATCH --partition=rtx4090
#SBATCH --gpus=rtx_4090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01-00:00:00
#SBATCH --output=out/%x_%J.out

source "$SLURM_SUBMIT_DIR/scripts/train/geometric_features/common.sh"
# The earlier model trained on real lines is shown for scale only; it is not zero-shot.
REFERENCE="${REFERENCE:-Weights/spatial_bpe_E0_combined_20261222/checkpoint_best.pt}"
python -m scripts.geometric_features.evaluate_real run --reference "$REFERENCE" || status=$?
python -m scripts.geometric_features.report
exit "${status:-0}"
