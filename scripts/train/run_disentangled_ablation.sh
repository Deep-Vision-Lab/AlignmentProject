#!/usr/bin/env bash
# E7-E10: matched ArabicData2 Drop-DTW experiments. Submit, never train interactively.
set -euo pipefail
experiment="${1:?Usage: RUN_NAME=unique bash scripts/train/run_disentangled_ablation.sh E7|E8|E9|E10}"
case "$experiment" in E7|E8|E9|E10) ;; *) echo 'Expected E7, E8, E9 or E10' >&2; exit 2;; esac
if [[ -z "${RUN_NAME:-}" ]]; then echo 'Set a unique RUN_NAME' >&2; exit 2; fi
shift
export DATASET_PATH="${DATASET_PATH:-$PWD/DataSet/ArabicData2}"
export BOOKS="${BOOKS:-P3475,P400}"
export GPUS="${GPUS:-2}" BATCH_SIZE="${BATCH_SIZE:-2}" EPOCHS="${EPOCHS:-20}"
export FUSION_MODE=none USE_GATED_FUSION=0
normal_weight=0 adversarial_weight=0 mode=disabled
case "$experiment" in
  E7) mode=both; normal_weight="${NORMAL_FONT_WEIGHT:-0.1}"; adversarial_weight="${ADVERSARIAL_FONT_WEIGHT:-0.1}" ;;
  E8) mode=normal; normal_weight="${NORMAL_FONT_WEIGHT:-0.1}" ;;
  E9) mode=adversarial; adversarial_weight="${ADVERSARIAL_FONT_WEIGHT:-0.1}" ;;
esac
bash scripts/train/run_drop_dtw_ablation.sh "${PREPROCESSING_ABLATION_MODE:-c}" \
  --alignment-embedding character \
  --character-projection-dim "${CHARACTER_PROJECTION_DIM:-96}" \
  --font-projection-dim "${FONT_PROJECTION_DIM:-32}" \
  --disentangled-font-mode "$mode" \
  --normal-font-weight "$normal_weight" \
  --adversarial-font-weight "$adversarial_weight" \
  --normal-font-level line --adversarial-font-level "${ADVERSARIAL_FONT_LEVEL:-window}" --font-pooling mean \
  --font-grl-lambda 1.0 --font-grl-schedule dann \
  --font-blank-confidence 0.8 --font-min-ink-pixels 8 \
  --no-font-adversarial --balance-font-domains --local-positive-dtw-weight 0 \
  --transformer-layers "${TRANSFORMER_LAYERS:-3}" --transformer-heads 1 \
  --attention-mode local --attention-radius "${ATTENTION_RADIUS:-4}" \
  --positional-encoding relative_bias \
  "$@"
