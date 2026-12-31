#!/usr/bin/env bash
# Offline features: synthetic lines and real evaluation lines. CPU only.
#SBATCH --job-name=geo_prepare
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=out/%x_%J.out

source "$SLURM_SUBMIT_DIR/scripts/train/geometric_features/common.sh"
python -m scripts.geometric_features.generate --workers "$SLURM_CPUS_PER_TASK"

# The aligned pairs ship as a zip; extract them beside links to the books, outside DataSet/.
REAL=Results/geometric_features/real_root/ArabicData
if [[ ! -d $REAL/alignedPairs && -f DataSet/ArabicData/alignedPairs.zip ]]; then
    mkdir -p "$REAL"
    python -m zipfile -e DataSet/ArabicData/alignedPairs.zip "$REAL/"
fi
for book in BookA BookB BookC; do
    [[ -e $REAL/$book ]] || ln -s "$PWD/DataSet/ArabicData/$book" "$REAL/$book"
done
python -m scripts.geometric_features.evaluate_real prepare --workers "$SLURM_CPUS_PER_TASK"
