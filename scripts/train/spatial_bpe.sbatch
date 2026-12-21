#!/usr/bin/env bash
# Usage: EXPERIMENT=E0 sbatch --job-name=spatial_bpe_E0 scripts/train/spatial_bpe.sbatch [FIELD=VALUE ...]

#SBATCH --job-name=spatial_bpe_E0
#SBATCH --partition=rtx4090
#SBATCH --gpus=rtx_4090:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01-00:00:00
#SBATCH --output=out/%x_%J.out
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
EXPERIMENT="${EXPERIMENT:-E0}"
GPUS="${GPUS:-2}"
DATA_ROOT="${DATA_ROOT:-$PWD/DataSet}"
OUTPUT="${OUTPUT:-Weights/$SLURM_JOB_NAME}"

if [[ -z "${SKIP_CONDA:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-manucripts_align}"
fi
python -c 'import tokenizers, torch; assert torch.cuda.is_available(), "CUDA is unavailable"'

# Extra arguments are configuration overrides, e.g. segment_max=32 epochs=40
OVERRIDES=(num_workers=6 "$@")
RESUME=()
# A preempted job restarts this script; continue from the last complete epoch.
if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 && -s "$OUTPUT/checkpoint_latest.pt" ]]; then
    RESUME=(--resume)
fi
# The ${array[@]+...} form keeps empty arrays valid under `set -u` in old bash.
torchrun --standalone --nproc_per_node="$GPUS" -m spatial_bpe.train \
    --experiment "$EXPERIMENT" --output "$OUTPUT" \
    --roots "$DATA_ROOT/ArabicData" "$DATA_ROOT/ArabicData2" \
    ${RESUME[@]+"${RESUME[@]}"} --set "${OVERRIDES[@]}"
