#!/usr/bin/env bash
# Tests, a two-GPU pass of all four experiments, and a 24-line overfit of each. Failure stops the pipeline.
#SBATCH --job-name=geo_smoke
#SBATCH --partition=rtx4090
#SBATCH --gpus=rtx_4090:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=out/%x_%J.out

source "$SLURM_SUBMIT_DIR/scripts/train/geometric_features/common.sh"
python -c 'import torch; assert torch.cuda.device_count() >= 2 and torch.cuda.is_bf16_supported()'
python -m pytest -q -p no:cacheprovider scripts/geometric_features/test_geometric.py

SMOKE=Weights/geometric_features/smoke/$SLURM_JOB_ID
for experiment in G0_gray_ce G1_gray_dtw G2_geometry8_ce G3_geometry8_dtw; do
    torchrun --standalone --nproc_per_node=2 -m scripts.geometric_features.train --experiment "$experiment" \
        --output "$SMOKE/ddp_$experiment" --max-batches 3 --set epochs=1 num_workers=4
    python -m scripts.geometric_features.train --experiment "$experiment" --output "$SMOKE/overfit_$experiment" \
        --overfit 24 --set epochs=60 batch_size=4 num_workers=4 learning_rate=0.001
done
python - "$SMOKE" <<'EOF'
import json, sys
from pathlib import Path
failed = []
for run in sorted(Path(sys.argv[1]).glob("overfit_*")):
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    a, b = rows[1]["train"], rows[-1]["train"]
    before, after = rows[0]["val"], rows[-1]["val"]
    summary = {k: (round(before[k], 3), round(after[k], 3)) for k in ("loss", "accuracy", "localization_accuracy")}
    print(run.name, json.dumps(summary))
    # The objective must fall. Token prediction must improve for CE; for DTW it is reported, and a
    # failure to improve is a research result, not a broken pipeline.
    if not (b["loss"] < a["loss"]) or ("_ce" in run.name and not after["accuracy"] > before["accuracy"] + 0.2):
        failed.append(run.name)
sys.exit(f"overfit failed: {failed}" if failed else 0)
EOF
python -m scripts.geometric_features.diagnose --experiment G2_geometry8_ce --lines 5 --figures 1 \
    --checkpoint "$SMOKE/overfit_G2_geometry8_ce/checkpoint_best.pt" --output "$SMOKE/diagnostics"
python -m scripts.geometric_features.evaluate_real run --limit 2 --tune-pairs 2 \
    --weights "$SMOKE/none" --reference "$SMOKE/overfit_G2_geometry8_ce/checkpoint_best.pt" --output "$SMOKE/real"
