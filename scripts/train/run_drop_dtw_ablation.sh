#!/usr/bin/env bash
# Offline BGU SLURM presets. Default c normalizes height and preserves line width ratios.
# All four runs keep the same group split, seed, architecture and typed negatives.
set -euo pipefail
MODE="${1:-c}"
case "$MODE" in
    fixed|baseline|a|b|c) ;;
    *) echo "Usage: RUN_NAME=unique [DATASET_PATH=...] [GPUS=2] bash $0 [fixed|baseline|a|b|c]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
original_size="${ORIGINAL_IMAGE_SIZE:-0}"
if [[ "$original_size" != 0 && "$original_size" != 1 ]]; then
    echo 'ORIGINAL_IMAGE_SIZE must be 0 or 1' >&2; exit 2
fi
if [[ "$original_size" == 1 && "$MODE" != a && "$MODE" != c ]]; then
    echo 'ORIGINAL_IMAGE_SIZE=1 requires variable-width mode a or c' >&2; exit 2
fi
export DATASET_PATH="${DATASET_PATH:-$PWD/DataSet/ArabicData}"
export FUSION_MODE="${FUSION_MODE:-sum}"
export USE_GATED_FUSION="${USE_GATED_FUSION:-0}"
export GPUS="${GPUS:-2}"
export RUN_NAME="${RUN_NAME:-drop_dtw_${MODE}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-Weights}"
if [[ -n "${BOOKS:-}" ]]; then
    selected_books="$BOOKS"
elif [[ -d "$DATASET_PATH/P3475/images" && -d "$DATASET_PATH/P400/images" ]]; then
    selected_books=P3475,P400
else
    selected_books=A,B,C
fi
book_args=(--books "$selected_books")
if [[ -n "${ADDITIONAL_DATASETS:-}" ]]; then
    book_args=(--additional-datasets "$ADDITIONAL_DATASETS")
fi
geometry=()
objective=(--alignment-loss soft_dtw)
default_batch_size=8
if [[ "$MODE" == a || "$MODE" == c ]]; then
    geometry=(--preserve-aspect-ratio --variable-width-images --variable-length-windows)
    if [[ "$original_size" == 1 ]]; then
        geometry+=(--original-image-size)
    fi
    # Variable-width lines can exceed 200 windows. Larger batches retain CNN
    # activations for every window and can exhaust a 24 GB RTX 4090.
    default_batch_size=2
fi
if [[ "$MODE" == fixed || "$MODE" == b || "$MODE" == c ]]; then
    objective=(--alignment-loss soft_drop_dtw --enable-padding-drop --enable-space-drop
               --enable-positive-coverage-constraint --min-positive-text-coverage 0.9
               --space-detection-mode foreground_ratio --space-foreground-threshold 0.05
               --space-drop-cost 0.1 --text-drop-cost 4.0)
fi
bash scripts/train/train.sh real \
    --output-root "$OUTPUT_ROOT" --checkpoint-every 1 \
    "${book_args[@]}" \
    --split-mode group --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 \
    --split-seed 42 --seed 42 --negative-seed 42 \
    --image-height 128 --image-width 1024 --window-width 32 --window-stride 16 \
    --cnn-type resnet18 --transformer-type tiny --batch-size "${BATCH_SIZE:-$default_batch_size}" \
    --dtw-cost-mode full_alphabet_nll --dtw-normalization aligned_mean \
    --space-mode optional --space-skip-penalty-ratio 1.0 \
    --negative-loss-type hybrid_typed --negative-count 4 --negative-dtw-weight 0 \
    --strong-negative-count 2 --local-substitution-count 1 --order-negative-count 1 \
    --strong-negative-weight 0.5 --wrong-letter-weight 0.5 --order-negative-weight 0.25 \
    --strong-negative-severity 0.75 --local-substitution-severity 0.30 \
    --negative-target-mode uniform_ratio \
    --negative-target-min-ratio 1.0 --negative-target-max-ratio 1.3 \
    --negative-curriculum-epochs 0 \
    --negative-warmup-epochs 0 --epochs "${EPOCHS:-20}" \
    "${geometry[@]}" "${objective[@]}" "$@"
