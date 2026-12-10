# Disentangled character/font experiment

This branch keeps the ResNet18, local relative-bias Transformer, text embedding and
Soft-Drop-DTW. A learned `128 → character_projection_dim` head supplies the only
alignment representation. A separate `128 → font_projection_dim` head supplies an
ordinary font classifier. The character head is L2-normalized; the font head is
never concatenated into it. Fusion is disabled for E7–E10. E4/E6 checkpoints
retain their original 128-dimensional context representation and strict loading.

For E7, the character dimension is 96 and the font dimension is 32. With the
existing typed negatives, the training objective is

`L = E_positive(Z_char, text) + 0.5 L_strong(Z_char) + 0.5 L_wrong(Z_char)
     + 0.25 L_order(Z_char) + 0.1 CE_normal(Z_font) + 0.1 CE_adversarial(GRL(Z_char))`.

`E_positive` is the existing aligned-mean Soft-Drop-DTW energy. Strong negatives
use absolute rejection, local substitutions use positive soft occupancy and
wrong-letter unlikelihood, and reordered negatives use the detached positive
cost as their margin anchor. The ordinary and adversarial classifiers use
independent parameters. Each original image is encoded once; neither classifier
ever sees text or a generated negative. Both heads ignore PAD and near-blank
windows, retaining small ink marks when at least eight ink pixels are present.
Their loss averages windows within each line, then lines within each font, then
fonts. GRL is applied once, at the adversarial input, with a DANN warmup.
Validation `total` is the alignment objective alone; font CE and accuracy are
reported separately. A weak adversarial classifier is not proof of font
invariance. Checkpoint selection by reviewed cross-font Dice is available only
when annotated validation pairs exist; otherwise the existing validation-loss
selection is used.

All commands below submit through `run_drop_dtw_ablation.sh` → `train.sh` →
`train.sbatch` and use two RTX 4090 GPUs, DDP, BF16, the offline
`manucripts_align` environment, group splits, P3475/P400, and the same typed
negative setup (2 strong, 1 local substitution, 1 reorder). Set a fresh
`RUN_NAME` for every submission. Outputs are `out/<RUN_NAME>_<jobid>.out` and
`Weights/<RUN_NAME>/checkpoint_latest.pt`, `checkpoint_best.pt`, and
`history.json`. No full job is submitted by these examples until run by the user.

```bash
RUN_NAME=e7_disentangled_depth1 TRANSFORMER_LAYERS=1 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_disentangled_ablation.sh E7
RUN_NAME=e7_disentangled_depth3 TRANSFORMER_LAYERS=3 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_disentangled_ablation.sh E7
RUN_NAME=e7_disentangled_depth5 TRANSFORMER_LAYERS=5 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_disentangled_ablation.sh E7
RUN_NAME=e7_disentangled_char128 CHARACTER_PROJECTION_DIM=128 TRANSFORMER_LAYERS=3 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_disentangled_ablation.sh E7
RUN_NAME=e8_normal_only TRANSFORMER_LAYERS=3 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_disentangled_ablation.sh E8
RUN_NAME=e9_adversarial_only TRANSFORMER_LAYERS=3 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_disentangled_ablation.sh E9
RUN_NAME=e10_projection_control TRANSFORMER_LAYERS=3 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_disentangled_ablation.sh E10
```

E4/E6 controls use the existing launcher and should use fresh names if rerun:

```bash
RUN_NAME=e4_context_control_v2 TRANSFORMER_LAYERS=3 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E4
RUN_NAME=e6_context_control_v2 TRANSFORMER_LAYERS=3 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E6
```

The prepared E7 data split was checked against the saved E4 depth-3 manifest:
all 868 training, 108 validation and 108 test sample IDs match exactly.

Use `notebooks/disentangled_character_font_evaluation.ipynb` on a Mac with MPS
or CPU. Add checkpoint paths in its first cell; it reconstructs each architecture
from its saved config. Freeze the same validation sample IDs across comparisons.
Use reviewed cross-font validation masks for model/depth selection, then freeze
settings before opening test. The current ArabicData2 line catalog does not by
itself establish reviewed character windows or verified non-aligned pairs.

The synthetic recurrence test confirms that correct letter order costs less than
a block reorder and that PAD contributes no energy or gradient. The trained E4
depth-3 validation history still has near-zero order gaps (last five validation
means: 0.0037, 0.0070, 0.0076, 0.0049, 0.0022). On one held-out P3475 line,
the correctly spaced positive cost was 2.2081 and an identity-preserving order
negative cost was 2.2514, a gap of 0.0433 below the 0.2 margin. This indicates
weak *learned* order separation under the current flexible route; it does not
establish a recurrence bug or justify changing the loss untested.
