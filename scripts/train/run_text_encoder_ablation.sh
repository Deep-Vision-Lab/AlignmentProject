#!/usr/bin/env bash
# T1/T2 only. Reuse the immutable-source G1 launcher and frozen ArabicData2 split.
set -euo pipefail
experiment="${1:?Usage: RUN_NAME=unique bash $0 T1|T2}"
[[ "$experiment" == T1 || "$experiment" == T2 ]] || {
    echo 'Only T1 and T2 are new training experiments; reuse completed T0 results.' >&2; exit 2;
}
shift
[[ -n "${RUN_NAME:-}" ]] || { echo 'Set a unique RUN_NAME' >&2; exit 2; }
export DATASET_PATH="${DATASET_PATH:-$PWD/DataSet/ArabicData2}"
export PREPROCESSING_SPLIT_MANIFEST="${PREPROCESSING_SPLIT_MANIFEST:-$PWD/configs/splits/arabicdata2_p3475_p400_preprocessing.json}"
export PREPROCESSING_MODE=p2 PREPROCESSING_ABLATION_MODE=c ORIGINAL_IMAGE_SIZE=0
export GPUS="${GPUS:-2}" BATCH_SIZE=2 EPOCHS=20
subspace=none
[[ "$experiment" == T2 ]] && subspace=dct
bash scripts/train/run_gated_gru_ablation.sh G1 1 \
    --text-embedding-mode dct --character-subspace-mode "$subspace" "$@"
