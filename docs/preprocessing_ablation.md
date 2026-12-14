# P0/P1/P2 preprocessing comparison

Branch: `aspect-ratio-preserving-preprocessing`.

## Existing behavior and modes

`prepare_image()` is shared by dataset loading and evaluation. For these line
datasets `crop=auto` keeps the complete exported line; native XML pages may
have a crop. The geometry always records the original source size, crop,
processed size, scale, real width, window starts, and artificial pixel columns.

| Mode | Image geometry | Final window |
| --- | --- | --- |
| P0 | Crop resized to fixed 128×1024, so aspect ratio can change | Existing stride grid |
| P1 | Cropped original pixels, no global resize | Shift inside real width |
| P2 | Height 128; width `max(1, round(crop_width*128/crop_height))` | Shift inside real width |

P1 uses the original height as the CNN window height. ResNet18's adaptive
pooling accepts different window heights. Windows of the same height can be
encoded together; different-height lines are encoded separately. No line is
stretched to a common height or width in P1. For a real image narrower than
one window, the existing implementation adds only enough paper-tone pixels to
form one CNN window and records the artificial columns. That single window is
still a real, partially filled window; sequence padding remains separate.

The CNN receives only real windows. Local embeddings are padded per batch;
`token_valid` and physical index `-1` mark artificial sequence positions.
Transformer keys outside `token_valid` are masked. GRU input is packed from
eligible real windows in RTL reading order. Font heads exclude invalid,
high-background-confidence, and low-ink windows. The alignment objective slices
valid windows and uses mandatory zero-cost PAD drops; real spaces have
confidence-dependent optional drop costs. Text windows keep the positive
coverage constraint and expensive text-drop cost. Training and evaluation now
both calculate space confidence in P0 Drop-DTW mode as well as P1/P2.

The same physical window starts and crop/scale metadata map predictions back to
source pixels. P2's only aspect-ratio error is integer-width rounding.

## Controlled split

All six runs use `configs/splits/arabicdata2_p3475_p400_preprocessing.json`,
created from the current ArabicData2 export with page-group splitting and seed
42. It contains 1,025 train, 143 validation, and 134 test lines. Both books
are retained; the existing domain sampler balances training exposure. Current
ArabicData2 has `Book A`/`Book B` directories with P3475/P400 line filenames.
Each submitted job copies the manifest into its immutable source snapshot and
uses that copy, so queue time cannot change split membership.

This is a new *common* split, not an exact replay of earlier E7/G1 checkpoints.
The export changed: 162 IDs in the earlier G3 saved split are absent now. No
training or evaluation code silently substitutes another image for an old ID.

## Offline commands (prepared, not submitted)

Run from the repository root. Each command creates a unique immutable source
snapshot, SLURM log, and checkpoint directory. P0 uses existing fixed geometry;
all six use the same Soft-Drop-DTW, typed negatives, optimizer, seed, BF16,
two-GPU DDP, and 20 epochs.

```bash
RUN_NAME=preproc_p0_e7_depth1_v2 bash scripts/train/run_preprocessing_ablation.sh P0 E7
RUN_NAME=preproc_p1_e7_depth1_v2 bash scripts/train/run_preprocessing_ablation.sh P1 E7
RUN_NAME=preproc_p2_e7_depth1_v2 bash scripts/train/run_preprocessing_ablation.sh P2 E7
RUN_NAME=preproc_p0_g1_depth1_v2 bash scripts/train/run_preprocessing_ablation.sh P0 G1
RUN_NAME=preproc_p1_g1_depth1_v2 bash scripts/train/run_preprocessing_ablation.sh P1 G1
RUN_NAME=preproc_p2_g1_depth1_v2 bash scripts/train/run_preprocessing_ablation.sh P2 G1
```

The original six submissions stopped in a buggy NCCL preflight before training;
the corrected `_v2` jobs were submitted on 2026-12-13. `--split-manifest` accepts only a
fresh run; resuming uses the IDs saved in its checkpoint. The explicit
`preprocessing_mode` is also saved; old checkpoints default to `legacy` and
retain their existing geometry flags.

## Evaluation

Open the corresponding `notebooks/evaluation/evaluation_preproc_*.ipynb` after
its checkpoint exists. Each notebook shows original/processed geometry and
then the established single-checkpoint training, feature, pair-alignment,
and mask diagnostics. Set a reviewed annotation manifest to measure IoU/Dice;
unreviewed or unavailable labels remain unavailable. The comparison notebook
`notebooks/evaluation/comparison_preprocessing_P0_P2.ipynb` checks shared split
identity before comparing available run results. No matcher parameters are
tuned on the test set.
