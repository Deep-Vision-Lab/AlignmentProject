# Context-only local-attention experiment

Branch: `context-only-local-attention`, based on local `font-invariant-adversarial-training` commit `d191d493f3c5affec765f2638e211293be3dbdea`. The branch retains pre-existing uncommitted font-domain fixes. No baseline weights are changed.

## Architecture and loss

`ResNet18 → LOCAL [B,T,128] → pre-norm Transformer → final Transformer LayerNorm → L2 → CONTEXT [B,T,128]`. In context mode (`--fusion-mode none --alignment-embedding context`) no external fusion or gate exists. The old fused architecture remains the default for checkpoint compatibility. All positive/typed-negative DTW terms and optional SIGReg select `alignment_embedding` with the same valid-window mask. The local positive auxiliary defaults to zero.

Each Transformer layer retains the old residual and feed-forward structure. Relative position adds a learned per-head bias to QK scores at `(key_position - query_position)`, in logical Arabic reading order. It does not change V. Local mode masks positions beyond `attention_radius`; real valid windows alone enter the CNN. Padded queries receive a safe key and are discarded afterward. `--positional-encoding none` disables absolute vectors. `absolute` enables the historical sinusoidal method; `legacy` maps the old `--use-positional-encoding` flag for strict old-checkpoint loading.

The typed negative objective remains `L_alignment = w_pos E_positive + 0.5 L_strong + 0.5 L_wrong + 0.25 L_order + w_sigreg L_sigreg`. Here strong is absolute whole-sequence rejection, wrong is positive-occupancy-weighted substituted-letter unlikelihood, and order is the existing detached-positive margin term. The launcher keeps four candidates: two strong, one local substitution, one reordered. With DANN, add `w_font Σ_h w_h L_font,h`; each head's CE is averaged over eligible windows per line, then lines per font, then fonts. The GRL multiplies the feature gradient once by `-λ(progress)` and leaves classifier gradients unreversed. `both` creates independent local/context heads with `--font-local-head-weight` and `--font-context-head-weight` (both default 1). PAD is excluded. The existing blank policy excludes high-confidence blanks unless the ink count reaches eight pixels, preserving small dot-like marks.

## Offline BGU submission

All commands use the same saved group split convention, ArabicData2 P3475/P400, mode C variable-width Soft-Drop-DTW, 32/16 windows, BF16, 2 RTX 4090 GPUs, 20 epochs, batch size 2 per rank, typed negatives, DANN schedule, and checkpoint each epoch. They call `train.sh` → `train.sbatch` → `torchrun train.py`. Set unique names; no command below has been submitted here.

```bash
RUN_NAME=context_e0_global_sum_local_dann DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E0
RUN_NAME=context_e1_global_context_local_dann DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E1
RUN_NAME=context_e2_relative_context_local_dann DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E2
RUN_NAME=context_e3_local_relative_local_dann DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E3
RUN_NAME=context_e4_local_relative_context_dann DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E4
RUN_NAME=context_e5_local_relative_both_dann DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E5
RUN_NAME=context_e6_local_relative_no_dann DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E6
```

For a separately matched five-layer comparison, set `TRANSFORMER_LAYERS=5` and use fresh `RUN_NAME`s for **all** seven runs. Change local radius with `--attention-radius 2` or `8` after the experiment code, keeping controls otherwise identical. `font-invariant-adversarial-training`'s existing five-layer checkpoint is useful as a backward-compatibility check, but is not a controlled three-layer E0 result.

The scripts load pretrained ResNet18 from local `Pretrained/torch` or the local torch hub cache and set offline environment variables. Checkpoints and history go to `Weights/$RUN_NAME/`; logs go to `out/$RUN_NAME_<jobid>.out`. Preemption resumes `checkpoint_latest.pt`. Exact resume keeps the checkpoint configuration; architecture-changing fine-tuning from an old checkpoint is deliberately rejected. New architecture experiments train from the locally cached ImageNet ResNet18 initialization with fresh optimizer and unique output.

## Evaluation

Open `notebooks/context_only_local_attention_evaluation.ipynb`. In the first code cell set `CHECKPOINTS` (run directories or checkpoint files), `DATASET`, `SPLIT`, `DEVICE`, `NUM_SAMPLES`, `EXPERIMENT`, `REPRESENTATION='auto'`, `MATCHER_SETTINGS`, and optional reviewed `ANNOTATION_MANIFEST`. `auto` follows the checkpoint's trained final representation. MPS is attempted on Mac; unsupported inference falls back to CPU. The notebook uses the actual cached-feature matcher for masks, shows per-layer attention and character diagnostics, and compares shared saved-split sample IDs. Ground truth is read after predictions. Calibration runs only for `SPLIT='val'`; switch to `test` with frozen settings for final reporting.

`ArabicData2` P3475/P400 is a line-only training export. It has no certified aligned-pair masks in the checked-in layout. The notebook can inspect independent lines and presumed mismatches, but must receive a reviewed pair-mask manifest before positive IoU/Dice or verified-negative FPR can be reported. The notebook prints exact sample counts and does not call these missing metrics measured results. Same-font self-controls are diagnostics without GT.

Adversarial-head accuracy near 50% for two fonts is not sufficient evidence of font invariance. Compare independent frozen-feature probes, same-letter/cross-font similarity, and reviewed cross-font alignment performance. Character assignments inferred from DTW occupancy are pseudo-labels; only separately reviewed labels can support character-confusion claims.

## Matched 1/3/5-layer depth experiment

The following E4 runs differ only in Transformer depth. E4 keeps local attention, radius 4, relative position bias, context as the final alignment vector, and context DANN. All three use the same data, split seed, preprocessing, batch size, optimizer, 20-epoch schedule, typed negatives, and other E4 defaults. Submit them independently; the launcher does not start them automatically.

```bash
RUN_NAME=context_e4_depth1 TRANSFORMER_LAYERS=1 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E4
RUN_NAME=context_e4_depth3 TRANSFORMER_LAYERS=3 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E4
RUN_NAME=context_e4_depth5 TRANSFORMER_LAYERS=5 DATASET_PATH=$PWD/DataSet/ArabicData2 BOOKS=P3475,P400 GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_context_attention_ablation.sh E4
```

The notebook's first cell has `LAYER_EVAL_MAX_LINES`, `LAYER_EVAL_MAX_PAIRS`, and `DEPTH_EXPERIMENTS`. Add the three `Weights/context_e4_depth{1,3,5}/checkpoint_best.pt` paths to `CHECKPOINTS` under the matching experiment labels. Section 9 exposes CNN and every post-block output through the model's optional `return_layer_features` interface. It L2-normalizes each valid vector, plots actual attention, window-to-window and window-to-letter cosine matrices, and reports same/different-letter and same/cross-font cosine, variance, effective rank, an independent line-level font probe, and production-matcher mask scores. CNN has no attention heatmap. The outputs are detached diagnostics; no intermediate alignment loss is introduced.

Depth selection uses only **reviewed cross-font positive validation masks** on the same saved-split pair IDs. It maximizes mean Dice, breaking ties by mean IoU. Set `SPLIT='val'` and supply `ANNOTATION_MANIFEST` before running the selection cell. An absent or incomplete reviewed comparison leaves `best_depth=None`; it must not be replaced with training loss or test metrics. The checked-in ArabicData2 export has no certified pair masks, so this selection currently requires a separate reviewed manifest. After freezing the depth, switch to `SPLIT='test'` for final evaluation.
