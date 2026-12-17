# AlignmentProject — simple alignment core

**A–B false-positive reduction:** [new results and trade-offs](docs/evaluation/ab_false_positive_reduction.md).
On the same 300 presumed negatives, false detections fell from 71 to 31 (23.67% → 10.33%);
mask IoU changed from 73.21% to 71.93% and recall from 89.68% to 85.84%.
An additional 300 negatives produced 20 false detections (6.67%); the combined estimate is 51/600 (8.50%).
Only A–B uses the new confidence rule; A–C/B–C retain their base settings. Weights are unchanged.

**Baseline A–B evaluation on 600 pairs (before the confidence update):** [updated model evaluation notebook](Archive/evaluation_pre_reorganization_20261208/model_evaluation.ipynb)
and [new results](docs/evaluation/ab_300_evaluation.md). The 300 aligned pairs include training/validation
images; the 300 presumed negatives use saved-test A–B lines. IoU is 73.21%, foreground
precision 75.73%, recall 89.68%, and presumed-negative FPR 71/300 (23.67%). A separate
held-out positive subset is reported. Weights and matching settings are unchanged.

**9 November image-only word evaluation:** [A–B, A–C, B–C metrics and supplied cases](docs/evaluation/word_alignment_evaluation.md).
The optional-space checkpoint was trained on all three books. Both real–real notebooks
use whole-word verification for short masks and retain reliable long visual
passages. That report's original three-book cohort has 15% test FPR. Reopen the
notebooks from disk before restarting their kernels to load the edited cells.

**Synthetic–real evaluation without training:** [new notebook](Archive/evaluation_pre_reorganization_20261208/synthetic_real_evaluation.ipynb)
renders Arabic with `arabic_reshaper` and tests the frozen checkpoint on A, B and C.
See [the experiment and results](docs/evaluation/synthetic_real_evaluation.md).

A standalone PyTorch pipeline for weakly supervised Arabic manuscript alignment.
This refactor lives on `refactor/simple-alignment-core`; historical implementations
remain available in Git. It starts **new experiments**, not silent migrations of
old checkpoints, optimizer states, or held-out populations.

## Project folders

| Location | Purpose |
| --- | --- |
| Root Python modules | Training, model, dataset, losses, and alignment runtime |
| [scripts/](scripts/README.md) | Data, training, and evaluation commands |
| [notebooks/](notebooks/README.md) | Per-run evaluation and comparison notebooks |
| [docs/](docs/README.md) | Architecture, data, training, experiments, and evaluation documentation |
| `configs/` | Reproducible experiment and split configuration |
| `tests/` | Regression and unit tests |
| `DataSet/`, `Fonts/`, `Weights/` | Local data, rendering fonts, and trained checkpoints |
| [Archive/](Archive/evaluation_pre_reorganization_20261208/README.md) | Historical evaluation snapshots |
| `out/` | Generated previews and execution logs |

## Read the pipeline

| File | Responsibility |
| --- | --- |
| `dataset.py` | One synthetic/real/bridge dataset, XML crops, tensorization, scan augmentation |
| `dataloader.py` | Seeded group-safe train/validation/test views and batching |
| `cnn_encoder.py` | Simple CNN or trainable ImageNet ResNet18 window encoder |
| `transformer_encoder.py` | Independently initialized bidirectional window-token layers |
| `model.py` | Explicit windows → local → context → single-linear fusion → unit vectors |
| `text_embedding.py` | Frozen deterministic character directions and Arabic letter cleaning |
| `dtw.py` | Alphabet competition, Soft-DTW and hard monotonic path |
| `losses.py` | Positive DTW, optional explicit-negative margin and pre-L2 SIGReg |
| `parameters.py` | One configuration dataclass; no architecture environment variables |
| `train.py` | Training, validation every epoch, strict checkpoint loading/saving |
| `evaluate.py` | Selected-split loss or image-only shared regions |

Runtime dependencies: Python ≥3.10, PyTorch, matching torchvision, NumPy, Pillow,
and Matplotlib; pytest for tests. JAX, W&B and Hugging Face are not needed by the
new runtime. Historical environment/requirements files also contain dependencies
for preserved data-building tools; they are not a minimal runtime installation.

## Model and objective

Default input is grayscale `[B,1,128,1024]`, normalized by mean **0.449**, std
**0.226**. Native `linesImages/line_N` images receive the strict XML four-sided
crop, including 5%/minimum-2-pixel safety margins and the builder's vertical
padding correction. Direct bilinear resize follows; no artificial canvas,
heuristic second crop, inversion, or binarization. Non-native sources use their
explicit bbox, if supplied, otherwise the complete source. `--crop xml` requires
native geometry; `--crop none` explicitly bypasses it. `--no-grayscale` selects RGB
ImageNet normalization. Binarization is opt-in only.

Full-height 128×32 windows at stride 16 produce **63** tokens. The ResNet18
backbone produces 512 dimensions, followed by `Linear(512,128) → Dropout(.10)`.
Physical windows are encoded left-to-right, then reversed into Arabic RTL order.
The same local tensor feeds both context and fusion. Context has five pre-norm
GELU Transformer layers, one head, FFN 512, final LayerNorm, and no positions.
Fusion is `Linear(256,128) → LayerNorm → L2`. `fused_pre_l2` is exposed separately
for SIGReg. Other CNN/preset choices are explicit CLI options, not backend patches.
No-position attention has no explicit distance/order signal; DTW still uses
ordered indices and its separate position prior.

The current default objective is positive DTW only: SIGReg and negative margin
weights are zero. Set `--negative-dtw-weight` above zero to generate corrupted
complete transcripts for the SAME image and add a differentiable sequence-ranking
margin. Zero disables both generation and alignment. No image–image loss is added.
See [training/evaluation controls and measured diagnostics](docs/training/ALIGNMENT_IMPROVEMENTS.md)
for reproducible negatives, the separate CTC experiment, checkpoint semantics,
padding, exact SLURM commands, and notebook comparisons.

DTW retains full-alphabet NLL before gathering transcript columns, temperature
0.10, gamma 0.05, vertical penalty 0.05, horizontal penalty 0.30, position prior
0.15, horizontal suppression when windows ≥ letters, and `T+L` normalization.
Legacy NFKC Arabic-letter cleaning drops whitespace, marks, digits, punctuation and
tatweel from **DTW supervision**, not from stored transcripts. With `space_mode=optional`,
internal word boundaries become space tokens that can occupy zero, one, or several
windows. Both real–real evaluation notebooks now use
`Weights/real_abc_balanced_optional_space_20261108/checkpoint_best.pt`.
See [optional-space evaluation](docs/evaluation/optional_space_evaluation.md) for the recurrence,
checkpoint provenance, and training/evaluation parity checks. The codebook retains
the seed-1234 Unicode mapping and normalized fixed-LayerNorm directions. Space has
a valid vector; PAD is zero. Vectors are approximately, not exactly, orthogonal.

SIGReg uses valid **pre-L2** fused vectors and the preserved Gaussian-weighted
characteristic-function statistic. Training DDP uses global moments/shared random
directions. Validation runs on rank zero with collectives disabled and seeded
sketches. Reported SIGReg is a token-weighted batch-population statistic, so its
value depends on batch policy; it is not an additive per-line metric. DTW averages
use actual valid-line counts, including both sides of paired samples. Empty
transcripts are counted as skipped, not zero-DTW observations.

## Data and splits

`--dataset-type auto|synthetic|real|real_synthetic` selects parsing, not another
Dataset class. Synthetic uses `images/img{1,2}_N.png` and `texts/text{1,2}_N.txt`.
Real uses `dataset_manifest.jsonl` with A/B sides. Independent mode flattens unique
image/text **associations**; paired mode keeps both sides. Native own-side
transcripts are authoritative; generic explicit filenames need not share stems.
Copied-page annotations are retained and grouped together using source-page hashes.
For paired real data, connected page components keep every related page in one split.
`DataSet/ArabicData` is also `real`: it reads `BookA/lines.jsonl` and
`BookB/lines.jsonl` as independent lines. Their source-pair/page links stay in
one split; by default, each split selects equal numbers of A and B lines without
replacement (`balance_books=False` disables this in `create_dataloaders`).
The exported line images are used whole; subword bounding-box annotations are
not applied as crops. A missing text file may use its manifest `raw_text`.
The evaluation notebook uses the available `ArabicData/alignedPairs/A_B`, `A_C`,
and `B_C` catalogs for recorded partners in the evaluation membership,
and `ArabicData/Unalignedlines` for independent lines without recorded partners.
The self-contained `A_B`, `A_C`, and `B_C` catalogs each contain 1,000 pairs, with
images, supplied masks, texts, and full bounding boxes inside each catalog.
`BookC` contains the 2,205 Kufic Quran lines; unaligned A/B/C inventories exclude
all lines with saved partners in any catalog. Book C is not added to existing
A/B training or checkpoint splits.
For Book C fine-tuned checkpoints, evaluation loads the saved C membership and
the source checkpoint's A/B split manifest, verified against the source hash
stored in the fine-tuned checkpoint. It prints and saves both split sources;
no new splits are drawn. The dataset loader includes Book C when saved IDs
request it, while the default A/B training population stays unchanged.
Folder copies are verified against indexed book lines in the saved checkpoint
split. Supplied pair masks are used when present; verified pair-local boxes supply
derived LCS diagnostics otherwise. Seeded unmatched cross-book combinations are presumed
negatives, bounded by the notebook's `NEGATIVE_POOL_SIZE`, not verified negative pairs.
Bridge V3 uses `dataset_manifest.jsonl` or `anchor_index.jsonl`; each item preserves
its real/positive-synthetic images, transcripts, optional positive mask, and
`anchor_id`. Negative bridge rows are outside this positive relationship view.

Defaults are 80/10/10, seed 42. For 60/20/20 use
`--train-ratio .6 --val-ratio .2 --test-ratio .2`. Ratios apply to **groups**, so
line percentages can differ. `random` still keeps repeated group IDs atomic;
`predefined` requires manifest `split` fields and rejects crossing groups. Group
leakage is an error. Splits are saved and replayed from checkpoint IDs; evaluation
does not regenerate them. This manifest population differs from the historical
all-page census and must not be presented as the same held-out population.

Only training uses geometry-preserving brightness, contrast, blur, Gaussian noise
and sparse speckle augmentation. Validation/test are deterministic. Pre-rendered
augmented source images remain augmented; disabling transforms does not undo them.

## Training

Run from the repository root in the activated PyTorch environment:

```bash
python train.py --dataset DataSet/ArabicDataset --run-name experiment1

python train.py --dataset DataSet/ArabicData --dataset-type real \
  --run-name arabic_data_balanced

torchrun --standalone --nproc_per_node=2 train.py \
  --dataset DataSet/ArabicDataset --run-name experiment2

python train.py --dataset DataSet/Synthetic63 --dataset-type synthetic \
  --run-name synthetic_test
```

For the offline SLURM wrapper, keep the existing `real` default or select the
new layout with:

```bash
DATASET_PATH="$PWD/DataSet/ArabicData" RUN_NAME=arabic_data_balanced \
  bash scripts/train/train.sh real
```

Pretrained ResNet18 loads **cached weights only**, from `Pretrained/torch/checkpoints`
or the local Torch cache. Nothing is downloaded. Use `--no-cnn-pretrained` only for
an explicitly random-backbone experiment. Transformer/projection/fusion are fresh.

Short CPU smoke run (explicit subset, not scientific validation):

```bash
OMP_NUM_THREADS=2 python train.py --dataset DataSet/ArabicDataset \
  --run-name smoke_NEW --epochs 1 --batch-size 1 --num-workers 0 \
  --max-batches 1 --device cpu
```

Every completed epoch prints **Train loss** and **Validation loss**. No test images
are iterated in training. CUDA uses BF16 autocast for the visual forward; DTW and
SIGReg remain float32. CPU uses float32. Rank-zero validation is full-split without
DistributedSampler duplication. Online DDP training uses standard sampler padding
when needed; online totals are not clean end-of-epoch train-evaluation metrics.

Outputs are `Weights/<run_name>/checkpoint_latest.pt`, `checkpoint_best.pt`,
`history.json`, and `split_manifest.json`. Best means **validation total objective**,
recorded explicitly in metadata, not the old best-validation-DTW criterion. A smoke
cap labels both passes and checkpoint selection as subset measurements. Existing run
directories are rejected unless an explicit compatible `--resume` checkpoint is used.
New-format checkpoints save model, frozen text state, optimizer, full config, epoch,
best validation score, split IDs/hash, metrics and initialization provenance. Old
`.pth` checkpoints fail clearly rather than loading partially.

## Evaluation

For automatic evaluation-parameter tuning, run
`python scripts/eval/tune_matching.py --n-trials 200`. It searches a frozen
checkpoint's matcher on its saved validation split, maximizes mean mask IoU across
A/B on mask-positive pairs, and saves resumable trials and ready-to-use best
settings. See [the search ranges, objective, and commands](docs/evaluation/matching_parameter_search.md).

`notebooks/model_evaluation.ipynb` ends with Phase 1 representation diagnostics.
Run the notebook's checkpoint setup, session, and matching-settings cells, then
execute the Phase 1 cells in order; results appear inline, with no runner script.
The notebook sets `EVALUATION_CROP="content"`, using `dataset.prepare_image()`
to trim blank scan margins and outer page-frame strips before resizing and model
inference. `dataloader.py` uses this same dataset preprocessing when its crop mode
is `content`. Cropping uses image pixels; line panels and a before/after preview
show the actual input region. All representations share it, while masks retain
source coordinates. Use `EVALUATION_CROP="none"` for full images, then rebuild
the session and sample caches after changing modes.
The notebook uses only the matching folder `masksA`/`masksB`/`masksC` images as ground truth.
A missing mask becomes a black mask under the requested no-alignment policy;
there is no box/LCS or transcript-mask fallback. It reports per-line pixel accuracy,
pixel-weighted aggregate accuracy, and per-pair alignment/no-alignment accuracy.
It compares the same fixed mask-positive/mask-negative pairs across LOCAL, CONTEXT and
FUSED, using the active matcher without tuning. Each Sample N group has a selection
cell followed by three separate output cells: LOCAL, FUSED, then CONTEXT.
Select the pair once; each output cell reuses that saved pair and shows only its
representation. Rerunning an output cell keeps the pair unchanged.
Fixed Phase 1 examples also have separate LOCAL, FUSED, and CONTEXT cells.
The population is the existing saved-test alignedPairs/Unalignedlines comparison
catalog, with a seeded cap of 300 pairs; set `PHASE1_MAX_POPULATION_PAIRS=0` for
the full catalog. Ground-truth loading and accuracy calculations live in the notebook.
Collapse and route warnings are screening diagnostics.

The standalone quantitative mask evaluator also defaults to **ArabicData**, using
**alignedPairs** and **Unalignedlines** without requiring a reviewed pair manifest:

```bash
python scripts/eval/tune_masks.py prepare --dataset DataSet/ArabicData \
  --data-policy folder_masks --class-balance balanced --pairs-per-split 500 --device cpu \
  --output Results/Evaluation/arabic_data_balanced
```

This scores the baseline on the saved validation split. Aligned-pair GT comes
from `masksA`/`masksB`; missing masks are black under the notebook policy.
The default `--class-balance balanced` uses exactly equal positive and negative
counts without repeating pairs or moving lines across saved splits. With this
checkpoint, each validation trial uses **53 positives + 53 negatives = 106 pairs**.
The requested `--pairs-per-split 500` is an upper target: 250 + 250 requires at
least 250 distinct aligned validation pairs, and only 53 currently exist.
The final-test catalog can separately supply 88 + 88 balanced pairs (176 total).

Use `--class-balance natural --pairs-per-split 500` to reproduce the older unequal
53-positive/447-negative selection. In that mode, extra recorded negatives use
pair-specific black GT under their coarse `no_shared_content` labels. All
negative assumptions and label sources are explicit in the reports.
Use `tune` with the same options for the validation-only search, or
`bash scripts/eval/tune_masks.sh --data-policy folder_masks --job-name mask_optuna_balanced --resume` on BGU.
The strict reviewed-manifest workflow remains available with
`--data-policy reviewed --split-manifest FILE`. See
[quantitative mask evaluation](docs/evaluation/quantitative_mask_evaluation.md) for outputs
and the separate frozen final-test step.

```bash
python evaluate.py --checkpoint Weights/experiment1/checkpoint_best.pt \
  --dataset DataSet/ArabicDataset --split test

python evaluate.py --checkpoint Weights/experiment1/checkpoint_best.pt \
  --dataset DataSet/ArabicDataset --split val --mode shared_regions \
  --record-indices 0 1 --output Results/val_pair_NEW

python evaluate.py --checkpoint Weights/experiment1/checkpoint_best.pt \
  --mode shared_regions --image-a /path/to/line_a.png --image-b /path/to/line_b.png \
  --output Results/explicit_pair_NEW
```

Use `--split train` for in-sample loss/pair diagnostics and `--split val` for
calibration. Explicit images use the checkpoint's grayscale/resize/crop policy;
`--crop-override none` records a deliberate full-source ablation. The evaluator
loads the same standalone model strictly and runs eval/no-grad.

Shared regions use local DP with bounded repeats and affine gaps: both images may have unmatched
beginnings/ends. Default rewards are cosine minus the maximum of 0.6, row median
+0.05, and column median +0.05. `--score-mode raw` uses cosine−threshold instead.
Gap opening/extension defaults are 0.2/0.05. Three distinct positively matched
windows on each side are required; `--min-windows` makes this configurable.
At most one weak matched window between supported anchors is filled; true skips
are not filled. `--max-gap 0`
requires strict consecutive support. Separate regions remain separate. Greedy
selection prevents crossing/reuse but is not globally optimal. `--decoder affine`
retains the former one-to-one cosine baseline. `--similarity-mode letter_evidence`
selects the experimental alphabet-distribution score using the checkpoint codebook
and training-only prior (explicit uniform fallback for old checkpoints). Background
correction can suppress broad/repeated true matches; all settings are uncalibrated.

`--similarity-mode bidirectional_window --candidate-similarity-mode bidirectional_window`
selects an optional image-window-only reward with directional log-softmax
normalization and an absolute cosine eligibility gate. It requires
`local_repeat_dtw`; letter verification is disabled. Initial settings are
`--window-match-temperature 0.10 --window-match-min-cosine 0.50
--window-match-reward-offset 0.0`. See [usage, decoder flow, diagnostics and
metric definitions](docs/architecture/bidirectional_window.md). Each mode requires separate
validation tuning; rewards are not calibrated probabilities.

Inspect `cosine_heatmap.png` (fixed −1…1 scale), `alignment_scores_heatmap.png`
(separate transformed rewards), both full-width originals/model inputs,
`line_a_mask.png`, `line_b_mask.png`, and overlays. Masks are source-sized,
full-height, with white predicted shared regions.
Overlays give each masked window its own tint and reuse that tint for every
window matched to it in the other line. Windows connected by repeat matches
share one color; unrelated windows and gap-filled windows have separate colors.
Overlapping sliding-window footprints are divided at the nearest window centers
so colors remain distinct. Coloring uses accepted window pairs and source
geometry only; binary masks and scores are unchanged. Physical window
coordinates are inverted through the crop/resize geometry; 32 model pixels are not assumed to be
32 source pixels. `cosine.npy`, `alignment_scores.npy`, `correspondences.csv`, and
`metadata.json` retain numerical evidence and rejection reasons. Empty predictions
are valid. `--gt-a`/`--gt-b` source-size masks are scored only after predictions;
geometry mismatches fail, and missing annotations are unavailable, not zero accuracy.
Region overlap does not establish character-level alignment correctness.

## Slurm and verification

```bash
sbatch scripts/train.sbatch --dataset DataSet/ArabicDataset --run-name cluster_NEW
sbatch scripts/evaluate.sbatch --checkpoint Weights/cluster_NEW/checkpoint_best.pt \
  --dataset DataSet/ArabicDataset --split val

OMP_NUM_THREADS=2 python -m pytest -q
python -m compileall -q .
```

The thin wrappers use the existing `rtx4090`/`rtx_4090` resource names, two GPUs
for torchrun training and one for evaluation. They contain no architecture logic.
`scripts/data/` is preserved unchanged; some historical builders already refer to
unavailable legacy utilities and are not part of the new runtime/test contract.
Other historical documents and environment files are archival, not current commands.
Pytest discovery is confined to `tests/`, not ignored datasets or vendored libraries.
On this checkout, recursive compile-all also traverses large ignored dataset/cache
trees, including a Python 3.13 environment that Python 3.10 cannot compile.
`python -m compileall -q *.py tests scripts` is a focused source-only check; a failure
in that external environment is not a successful full-tree compilation.
