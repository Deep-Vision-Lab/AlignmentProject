#!/usr/bin/env bash
# Usage: sbatch scripts/train/geometric_features/train_geometry.sbatch EXPERIMENT [FIELD=VALUE ...]
#    or: sbatch --array=0-3 ... train_geometry.sbatch          (the four experiments)
# Resume an interrupted run by submitting the same command again: an existing checkpoint is continued.
# OUTPUT=dir overrides the run directory, e.g. for a held-out font: EXTRA="--holdout-font 4".
#SBATCH --job-name=geo_train
#SBATCH --partition=rtx4090
#SBATCH --gpus=rtx_4090:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01-00:00:00
#SBATCH --output=out/%x_%A_%a.out
#SBATCH --requeue

source "$SLURM_SUBMIT_DIR/scripts/train/geometric_features/common.sh"
ALL=(G0_gray_ce G1_gray_dtw G2_geometry8_ce G3_geometry8_dtw)
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    EXPERIMENT="${ALL[$SLURM_ARRAY_TASK_ID]}"
else
    EXPERIMENT="${1:?experiment name}"
    shift
fi
OUTPUT="${OUTPUT:-Weights/geometric_features/$EXPERIMENT}"
RESUME=()
[[ -s "$OUTPUT/checkpoint_latest.pt" ]] && RESUME=(--resume)
mkdir -p "$OUTPUT"
git rev-parse HEAD > "$OUTPUT/git_commit.txt"
torchrun --standalone --nproc_per_node=2 -m scripts.geometric_features.train --experiment "$EXPERIMENT" \
    --output "$OUTPUT" ${RESUME[@]+"${RESUME[@]}"} ${EXTRA:-} --set num_workers=6 "$@"
python -m scripts.geometric_features.diagnose --experiment "$EXPERIMENT" \
    --checkpoint "$OUTPUT/checkpoint_best.pt" --output "Results/geometric_features/diagnostics/$(basename "$OUTPUT")"
