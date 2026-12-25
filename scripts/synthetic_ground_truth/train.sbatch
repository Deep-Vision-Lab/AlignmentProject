#!/usr/bin/env bash
# Usage: sbatch scripts/synthetic_ground_truth/train.sbatch [FIELD=VALUE ...]
# Same resources and environment as scripts/train/spatial_bpe.sbatch (the DTW baseline).

#SBATCH --job-name=synthetic_ce_E0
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
GPUS="${GPUS:-2}"
DATA="${DATA:-$PWD/DataSet/synthetic_ground_truth}"
OUTPUT="${OUTPUT:-Weights/$SLURM_JOB_NAME}"

if [[ -z "${SKIP_CONDA:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-manucripts_align}"
fi
python -c 'import tokenizers, torch; assert torch.cuda.is_available(), "CUDA is unavailable"'

RESUME=()
if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 && -s "$OUTPUT/checkpoint_latest.pt" ]]; then
    RESUME=(--resume)
fi
torchrun --standalone --nproc_per_node="$GPUS" -m scripts.synthetic_ground_truth.train \
    --data "$DATA" --output "$OUTPUT" ${RESUME[@]+"${RESUME[@]}"} --set num_workers=6 "$@"
