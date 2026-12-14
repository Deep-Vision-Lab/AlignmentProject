#!/usr/bin/env bash
# Six matched offline preprocessing experiments; submission only.
set -euo pipefail
mode="${1:?Usage: RUN_NAME=unique bash $0 P0|P1|P2 E7|G1}"
architecture="${2:?Specify E7 or G1}"
[[ "$mode" =~ ^P[012]$ && "$architecture" =~ ^(E7|G1)$ ]] || {
    echo 'Expected P0/P1/P2 and E7/G1' >&2; exit 2; }
export DATASET_PATH="${DATASET_PATH:-$PWD/DataSet/ArabicData2}"
export PREPROCESSING_SPLIT_MANIFEST="${PREPROCESSING_SPLIT_MANIFEST:-$PWD/configs/splits/arabicdata2_p3475_p400_preprocessing.json}"
export PREPROCESSING_MODE="${mode,,}"
export PREPROCESSING_ABLATION_MODE=b ORIGINAL_IMAGE_SIZE=0
if [[ "$mode" != P0 ]]; then PREPROCESSING_ABLATION_MODE=c; fi
if [[ "$mode" == P1 ]]; then ORIGINAL_IMAGE_SIZE=1; fi
variant=G0
if [[ "$architecture" == G1 ]]; then variant=G1; fi
exec bash scripts/train/run_gated_gru_ablation.sh "$variant" 1
