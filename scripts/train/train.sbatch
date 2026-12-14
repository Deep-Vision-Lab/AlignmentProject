#!/usr/bin/env bash

#SBATCH --job-name=alignment_train
#SBATCH --partition=rtx4090
#SBATCH --gpus=rtx_4090:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03-00:00:00
#SBATCH --output=out/%x_%J.out
#SBATCH --requeue

#SBATCH --mail-type=ALL
#SBATCH --mail-user=ahmedmas@post.bgu.ac.il

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required for local-source training}"
if [[ -n "${TRAIN_SOURCE_DIR:-}" ]]; then
    [[ -f "$TRAIN_SOURCE_DIR/train.py" && -f "$TRAIN_SOURCE_DIR/source_manifest.sha256" ]] || {
        echo "Incomplete immutable training snapshot: $TRAIN_SOURCE_DIR" >&2; exit 2; }
    cd "$TRAIN_SOURCE_DIR"
    sha256sum -c <(grep -v '  ./source_manifest.sha256$' source_manifest.sha256) >/dev/null || {
        echo 'Training source snapshot changed after submission' >&2; exit 2; }
fi
echo "Training source: $PWD"
echo "Git branch: $(git branch --show-current)"
echo "Local changes: $(git status --short | wc -l) files"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline

RUN_NAME="${SLURM_JOB_NAME}"
FUSION_MODE="${FUSION_MODE:-concat}"
USE_GATED_FUSION="${USE_GATED_FUSION:-0}"
GPUS="${GPUS:-2}"

echo "Job name: $SLURM_JOB_NAME"
echo "Run name: $RUN_NAME"
echo "Fusion mode: $FUSION_MODE"
echo "Gated fusion: $USE_GATED_FUSION"

# A preempted SLURM job restarts this script with the same arguments. Resume
# the last complete (atomically written) epoch instead of attempting a fresh
# run in the existing output directory.
TRAIN_ARGS=("$@")
RESTART_COUNT="${SLURM_RESTART_COUNT:-0}"
if [[ ! "$RESTART_COUNT" =~ ^[0-9]+$ ]]; then
    echo "Invalid SLURM_RESTART_COUNT: $RESTART_COUNT" >&2
    exit 2
fi
echo "SLURM restart count: $RESTART_COUNT"
if (( RESTART_COUNT > 0 )); then
    HAS_RESUME=0
    HAS_FINETUNE=0
    for ARG in "${TRAIN_ARGS[@]}"; do
        case "${ARG%%=*}" in
            --resume) HAS_RESUME=1 ;;
            --finetune) HAS_FINETUNE=1 ;;
        esac
    done
    if (( ! HAS_RESUME )); then
        LATEST="${TRAIN_OUTPUT_ROOT:-Weights}/$RUN_NAME/checkpoint_latest.pt"
        if [[ -s "$LATEST" ]]; then
            if (( HAS_FINETUNE )); then
                RESTART_ARGS=()
                SKIP_NEXT=0
                for ARG in "${TRAIN_ARGS[@]}"; do
                    if (( SKIP_NEXT )); then SKIP_NEXT=0; continue; fi
                    case "$ARG" in
                        --finetune|--finetune-new-split) if [[ "$ARG" == --finetune ]]; then SKIP_NEXT=1; fi ;;
                        --finetune=*) ;;
                        *) RESTART_ARGS+=("$ARG") ;;
                    esac
                done
                TRAIN_ARGS=("${RESTART_ARGS[@]}")
            fi
            TRAIN_ARGS+=(--resume "$LATEST")
            echo "SLURM restart: resuming $LATEST"
        else
            TRAIN_ARGS+=(--restart-after-preemption)
            echo "SLURM restart: no complete checkpoint; retrying the first epoch"
        fi
    fi
fi

# --------------------------------------------------
# Preserve the GPU assignment made by SLURM
# --------------------------------------------------

# SLURM_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

# echo "CUDA_VISIBLE_DEVICES before conda: ${CUDA_VISIBLE_DEVICES:-NOT_SET}"
echo "SLURM_JOB_GPUS: ${SLURM_JOB_GPUS:-NOT_SET}"
echo "SLURM_STEP_GPUS: ${SLURM_STEP_GPUS:-NOT_SET}"

# --------------------------------------------------
# Conda
# --------------------------------------------------

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"

conda activate manucripts_align

# # Conda must NOT override SLURM's GPU assignment.
# if [[ -n "$SLURM_CUDA_VISIBLE_DEVICES" ]]; then
#     export CUDA_VISIBLE_DEVICES="$SLURM_CUDA_VISIBLE_DEVICES"
# fi

echo "Conda environment: $CONDA_DEFAULT_ENV"
echo "Python: $(which python)"
# echo "CUDA_VISIBLE_DEVICES after conda: ${CUDA_VISIBLE_DEVICES:-NOT_SET}"

# --------------------------------------------------
# GPU diagnostic
# --------------------------------------------------

echo "========================================"
echo "GPU PRE-FLIGHT"
echo "========================================"

nvidia-smi -L

# CUDA may fail to initialize briefly on an allocated node even when nvidia-smi
# can list its devices. Each attempt uses a fresh Python process and leaves
# SLURM's CUDA_VISIBLE_DEVICES mapping untouched.
GPU_PREFLIGHT_PASSED=0
for ATTEMPT in 1 2 3; do
    echo "CUDA pre-flight attempt $ATTEMPT/3 on ${SLURMD_NODENAME:-unknown-node}"
    if python - <<'PY'
import os
import torch

print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("PyTorch:", torch.__version__)
available = torch.cuda.is_available()
print("CUDA available:", available)
if not available:
    raise RuntimeError("PyTorch cannot initialize CUDA on this allocated node")
count = torch.cuda.device_count()
print("CUDA device count:", count)
expected = int(os.environ.get('GPUS', '2'))
if count != expected:
    raise RuntimeError(
        f"Expected exactly {expected} visible GPUs, got {count}"
    )
for i in range(count):
    print(f"Logical GPU {i}: {torch.cuda.get_device_name(i)}")
    # Force CUDA context creation; a device count alone is insufficient.
    torch.empty(1, device=f'cuda:{i}').fill_(1.)
PY
    then
        GPU_PREFLIGHT_PASSED=1
        break
    fi
    if (( ATTEMPT < 3 )); then sleep 10; fi
done

if (( ! GPU_PREFLIGHT_PASSED )); then
    echo "CUDA pre-flight failed on ${SLURMD_NODENAME:-unknown-node} after 3 attempts; training was not started." >&2
    exit 1
fi

echo "GPU pre-flight: PASSED"

# A single-process CUDA check cannot detect failure when both training ranks
# communicate. Exercise the same NCCL process group before loading the model.
if (( GPUS > 1 )); then
    echo "NCCL PRE-FLIGHT"
    if ! python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" \
        scripts/train/gpu_ddp_preflight.py; then
        echo "NCCL pre-flight failed on ${SLURMD_NODENAME:-unknown-node}; training was not started. Retry with SLURM_EXCLUDE set to this node." >&2
        exit 1
    fi
fi

# --------------------------------------------------
# Training
# --------------------------------------------------

exec python -m torch.distributed.run \
    --standalone \
    --nproc_per_node="$GPUS" \
    train.py \
    --run-name "$RUN_NAME" \
    --fusion-mode "$FUSION_MODE" \
    --use-gated-fusion "$USE_GATED_FUSION" \
    "${TRAIN_ARGS[@]}"
