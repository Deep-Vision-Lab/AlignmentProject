#!/usr/bin/env bash
# From the repository root:  bash scripts/train/geometric_features/submit_all.sh
#   MAIL_USER=you@host        email on start, end, failure of the training and evaluation jobs
#   EXPERIMENTS="0 2"         subset of 0=G0_gray_ce 1=G1_gray_dtw 2=G2_geometry8_ce 3=G3_geometry8_dtw
set -euo pipefail
HERE=scripts/train/geometric_features
[[ -f $HERE/common.sh ]] || { echo "run from the repository root" >&2; exit 1; }
mkdir -p out Results/geometric_features
ARRAY=$(echo ${EXPERIMENTS:-0 1 2 3} | tr ' ' ',')
MAIL=()
[[ -n "${MAIL_USER:-}" ]] && MAIL=(--mail-user="$MAIL_USER" --mail-type=BEGIN,END,FAIL,REQUEUE,TIME_LIMIT_80)
submit() { sbatch --parsable --kill-on-invalid-dep=yes "$@" | tail -1 | cut -d';' -f1; }
after() { echo "--dependency=afterok:$1"; }

prepare=$(submit "$HERE/prepare_geometry.sbatch")
verify=$(submit $(after "$prepare") "$HERE/verify_geometry.sbatch")
smoke=$(submit $(after "$verify") ${MAIL_USER:+--mail-user="$MAIL_USER" --mail-type=FAIL} "$HERE/smoke_test.sbatch")
train=$(submit $(after "$smoke") --array="$ARRAY" ${MAIL[@]+"${MAIL[@]}"} "$HERE/train_geometry.sbatch")
evaluate=$(submit $(after "$train") ${MAIL[@]+"${MAIL[@]}"} "$HERE/evaluate_geometry.sbatch")

printf 'prepare=%s\nverify=%s\nsmoke=%s\ntrain=%s\nevaluate=%s\n' \
    "$prepare" "$verify" "$smoke" "$train" "$evaluate" | tee Results/geometric_features/jobs.txt
