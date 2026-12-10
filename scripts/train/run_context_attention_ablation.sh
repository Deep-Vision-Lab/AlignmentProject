#!/usr/bin/env bash
# E0–E6 share the same data, Drop-DTW, typed negatives and training schedule.
# This submits through train.sh -> train.sbatch; it never downloads weights.
set -euo pipefail
EXPERIMENT="${1:?Usage: RUN_NAME=unique bash scripts/train/run_context_attention_ablation.sh E0..E6}"
case "$EXPERIMENT" in E0|E1|E2|E3|E4|E5|E6) ;; *) echo 'Experiment must be E0..E6' >&2; exit 2;; esac
if [[ -z "${RUN_NAME:-}" ]]; then echo 'Set a unique RUN_NAME before submission' >&2; exit 2; fi
export DATASET_PATH="${DATASET_PATH:-$PWD/DataSet/ArabicData2}"
export BOOKS="${BOOKS:-P3475,P400}"
export GPUS="${GPUS:-2}"
export BATCH_SIZE="${BATCH_SIZE:-2}"
export EPOCHS="${EPOCHS:-20}"
export FUSION_MODE=sum USE_GATED_FUSION=0
attention_mode=global positional_encoding=none alignment_embedding=fused font_source=local
font_enabled=1
font=(--font-loss-weight 0.1
      --font-grl-lambda 1.0 --font-grl-schedule dann
      --font-blank-confidence 0.8 --font-min-ink-pixels 8
      --font-local-head-weight 1.0 --font-context-head-weight 1.0
      --balance-font-domains --local-positive-dtw-weight 0.0)
if [[ "$EXPERIMENT" != E0 ]]; then
    export FUSION_MODE=none
    alignment_embedding=context
fi
if [[ "$EXPERIMENT" == E2 ]]; then positional_encoding=relative_bias; fi
if [[ "$EXPERIMENT" == E3 || "$EXPERIMENT" == E4 || "$EXPERIMENT" == E5 || "$EXPERIMENT" == E6 ]]; then
    attention_mode=local positional_encoding=relative_bias
fi
if [[ "$EXPERIMENT" == E4 ]]; then font_source=context; fi
if [[ "$EXPERIMENT" == E5 ]]; then font_source=both; fi
if [[ "$EXPERIMENT" == E6 ]]; then
    font_enabled=0 font_source=disabled
    font=(--font-loss-weight 0.0
          --balance-font-domains --local-positive-dtw-weight 0.0)
fi
attention=(--transformer-layers "${TRANSFORMER_LAYERS:-3}" --transformer-heads 1
           --attention-mode "$attention_mode" --attention-radius 4
           --positional-encoding "$positional_encoding"
           --alignment-embedding "$alignment_embedding")
font+=(--font-feature-source "$font_source")
if (( font_enabled )); then font+=(--font-adversarial); else font+=(--no-font-adversarial); fi
shift
bash scripts/train/run_drop_dtw_ablation.sh c "${attention[@]}" "${font[@]}" "$@"
