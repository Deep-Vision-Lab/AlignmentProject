#!/usr/bin/env bash
# Snapshot the local source and submit one of twelve matched, offline experiments.
set -euo pipefail
variant="${1:?Usage: RUN_NAME=unique bash $0 G0|G1|G2|G3 1|3|5}"
depth="${2:?Specify Transformer depth 1, 3 or 5}"
[[ "$variant" =~ ^G[0-3]$ && "$depth" =~ ^(1|3|5)$ ]] || { echo 'Expected G0-G3 and depth 1, 3 or 5' >&2; exit 2; }
shift 2
[[ -n "${RUN_NAME:-}" ]] || { echo 'Set a unique RUN_NAME' >&2; exit 2; }
case "$(git branch --show-current)" in
    gated-residual-gru-adversarial|aspect-ratio-preserving-preprocessing) ;;
    *) echo 'Run from the gated-GRU or preprocessing experiment branch' >&2; exit 2 ;;
esac
dataset="$(realpath "${DATASET_PATH:-$PWD/DataSet/ArabicData2}")"
if [[ -n "${ADDITIONAL_DATASETS:-}" ]]; then
    ADDITIONAL_DATASETS="$(realpath "$ADDITIONAL_DATASETS")"
    export ADDITIONAL_DATASETS
    [[ -f "$dataset/BookA/lines.jsonl" && -f "$dataset/BookB/lines.jsonl" ]] || {
        echo "Combined run requires ArabicData BookA and BookB line manifests: $dataset" >&2; exit 2; }
    [[ -d "$ADDITIONAL_DATASETS/Book A/images" && -d "$ADDITIONAL_DATASETS/Book B/images" ]] || {
        echo "Combined run requires ArabicData2 Book A and Book B: $ADDITIONAL_DATASETS" >&2; exit 2; }
else
    [[ ( -d "$dataset/P3475" && -d "$dataset/P400" ) ||
       ( -d "$dataset/Book A/images" && -d "$dataset/Book B/images" ) ]] || {
        echo "Missing P3475/P400 or Book A/Book B under $dataset" >&2; exit 2; }
fi
output_root="$(realpath -m "${OUTPUT_ROOT:-$PWD/Weights}")"
resume_mode="${RESUME:-0}"
[[ "$resume_mode" == 0 || "$resume_mode" == 1 ]] || {
    echo 'RESUME must be 0 or 1' >&2; exit 2; }
if [[ "$resume_mode" == 1 ]]; then
    [[ -s "$output_root/$RUN_NAME/checkpoint_latest.pt" ]] || {
        echo "Missing checkpoint for resume: $output_root/$RUN_NAME/checkpoint_latest.pt" >&2; exit 2; }
else
    [[ ! -e "$output_root/$RUN_NAME" ]] || {
        echo "Run already exists: $output_root/$RUN_NAME" >&2; exit 2; }
fi
snapshot="$(realpath -m "${SNAPSHOT_ROOT:-$PWD/Results/SourceSnapshots}/$RUN_NAME")"
if [[ "$resume_mode" == 1 && ! -d "$snapshot" ]]; then
    echo "Missing immutable source snapshot for resume: $snapshot" >&2; exit 2
fi
frozen_split=''
if [[ -n "${PREPROCESSING_SPLIT_MANIFEST:-}" ]]; then
    PREPROCESSING_SPLIT_MANIFEST="$(realpath "$PREPROCESSING_SPLIT_MANIFEST")"
    [[ -f "$PREPROCESSING_SPLIT_MANIFEST" ]] || {
        echo "Missing frozen split manifest: $PREPROCESSING_SPLIT_MANIFEST" >&2; exit 2; }
    frozen_split="$snapshot/configs/splits/preprocessing_split.json"
fi
if [[ -e "$snapshot" ]]; then
    [[ -f "$snapshot/source_manifest.sha256" ]] || { echo "Incomplete snapshot: $snapshot" >&2; exit 2; }
    ( cd "$snapshot" && sha256sum -c <(grep -v '  ./source_manifest.sha256$' source_manifest.sha256) >/dev/null ) || {
        echo "Snapshot changed: $snapshot" >&2; exit 2; }
    echo "Reusing verified source snapshot: $snapshot"
    if [[ -n "$frozen_split" ]]; then
        [[ -f "$frozen_split" ]] && cmp -s "$PREPROCESSING_SPLIT_MANIFEST" "$frozen_split" || {
            echo 'Source split manifest differs from immutable snapshot' >&2; exit 2; }
    fi
else
    mkdir -p "$snapshot" "$output_root"
    cp -a ./*.py "$snapshot/"
    cp -a scripts "$snapshot/"
    if [[ -n "$frozen_split" ]]; then
        mkdir -p "$(dirname "$frozen_split")"
        cp "$PREPROCESSING_SPLIT_MANIFEST" "$frozen_split"
    fi
    ( cd "$snapshot" && find . -type f ! -name source_manifest.sha256 -print0 | sort -z |
        xargs -0 sha256sum > source_manifest.sha256 )
fi
export TRAIN_SOURCE_SHA256="$(sha256sum "$snapshot/source_manifest.sha256" | cut -d' ' -f1)"
chmod -R a-w "$snapshot"
if [[ -n "$frozen_split" ]]; then PREPROCESSING_SPLIT_MANIFEST="$frozen_split"; fi
export TRAIN_SOURCE_DIR="$snapshot" TRAIN_OUTPUT_ROOT="$output_root"
export DATASET_PATH="$dataset" OUTPUT_ROOT="$output_root"
if [[ -z "${ADDITIONAL_DATASETS:-}" ]]; then export BOOKS=P3475,P400; fi
export GPUS="${GPUS:-2}" BATCH_SIZE="${BATCH_SIZE:-2}" EPOCHS=20
export TRANSFORMER_LAYERS="$depth" ADVERSARIAL_FONT_LEVEL=window
export FUSION_MODE=none USE_GATED_FUSION=0
gates=(--no-learnable-residual-gates)
pool=(--adversarial-font-pooling window)
dataset_flags=()
if [[ -n "${ADDITIONAL_DATASETS:-}" ]]; then
    # Keep every line in each page-safe split. The training sampler balances
    # font domains by oversampling, without deleting source records.
    dataset_flags=(--no-balance-books)
fi
if [[ -n "${PREPROCESSING_SPLIT_MANIFEST:-}" ]]; then
    [[ -f "$PREPROCESSING_SPLIT_MANIFEST" ]] || {
        echo "Missing frozen split manifest: $PREPROCESSING_SPLIT_MANIFEST" >&2; exit 2; }
    if [[ "$resume_mode" == 0 ]]; then
        dataset_flags+=(--split-manifest "$(realpath "$PREPROCESSING_SPLIT_MANIFEST")")
    fi
    dataset_flags+=(--no-balance-books --preprocessing-mode "${PREPROCESSING_MODE:?}")
fi
if [[ "$resume_mode" == 1 ]]; then
    dataset_flags+=(--resume "$output_root/$RUN_NAME/checkpoint_latest.pt")
fi
if [[ "$variant" == G1 || "$variant" == G3 ]]; then
    gates=(--learnable-residual-gates --residual-gate-init 0.1)
fi
if [[ "$variant" == G2 || "$variant" == G3 ]]; then
    export ADVERSARIAL_FONT_LEVEL=line
    pool=(--adversarial-font-pooling gru
          --adversarial-gru-hidden-dim 128 --adversarial-gru-layers 2)
fi
echo "Snapshot: $snapshot"
echo "Checkpoint directory: $output_root/$RUN_NAME"
bash scripts/train/run_disentangled_ablation.sh E7 \
    "${gates[@]}" "${pool[@]}" "${dataset_flags[@]}" "$@"
