# Explicit geometrical input channels for Spatial BPE E0

Question: do explicit stroke-geometry channels improve cross-font and zero-shot alignment on real
manuscripts, without losing local spatial discrimination?

| Experiment | Input | Objective |
|---|---|---|
| `G0_gray_ce` | grayscale [1,128,1024] | soft-target cross entropy |
| `G1_gray_dtw` | grayscale | Soft-DTW |
| `G2_geometry8_ce` | eight maps [8,128,1024] | soft-target cross entropy |
| `G3_geometry8_dtw` | eight maps | Soft-DTW |

Run everything, from the repository root, offline:

    MAIL_USER=you@host bash scripts/train/geometric_features/submit_all.sh

prepare -> verify (+ visualizations) -> smoke (tests, DDP, 24-line overfit) -> 4 trainings (each with
diagnostics) -> real evaluation and report, chained with `afterok`.

## Channels

Computed from the grayscale line alone, on the complete resized line (before window slicing).
Binarization: darkness = |pixel - paper|, paper = median of the border; threshold =
max(Otsu, 0.18); components under 4 pixels removed. Stored as int8 (value x 127). The maps are fed
to the CNN in their natural range; the grayscale mean/std normalization is NOT applied.

| # | Channel | Range | Definition |
|---|---|---|---|
| 1 | skeleton | {0,1} | Zhang-Suen thinning; side branches <= 4 px removed; every component keeps a pixel |
| 2 | distance | [0,1] | exp(-d^2 / 2 sigma^2), d = distance to the skeleton, sigma = 3 px |
| 3 | orientation cos 2t | [-1,1] | structure tensor of the ink (scales 1 and 3 px), weighted by coherence; 0 off ink and where coherence < 0.2 |
| 4 | orientation sin 2t | [-1,1] | t in image axes (y down): +1 is the diagonal towards bottom-right |
| 5 | curvature | [0,1] | turning angle between tangents 6 px before and after, along skeleton paths, divided by 90 degrees; 0 at junctions and near path ends; dilated to 3 px |
| 6 | endpoints | [0,1] | Gaussian (sigma 2) at skeleton ends; none on small components |
| 7 | junctions | [0,1] | Gaussian (sigma 2) at each cluster of branching pixels |
| 8 | small components | {0,1} | ink components with both sides <= 24 px and area <= 320 px |

All thresholds are in `GeometrySettings` (`features.py`).

**Limitations.** Channel 8 is a candidate map, not a dot detector: hamza, madda, short fragments of
broken strokes and specks of real paper qualify; dots touching a letter do not, and two or three
merged dots qualify only while under the size limits. Thresholds are in pixels of the 1024x128 frame,
where letters are stretched by a line-dependent horizontal factor. Frames, rulings and neighbouring
lines on real pages are processed as ink.

## Objectives

`z_i = normalize(projection(h_i))`, `logits(i,k) = z_i . e_k / 0.1`, `log p = log_softmax(logits)`,
positions i = the ink-supervised positions of the dataset (`column_valid`), right to left.

* CE: `L = -(1/N) sum_i sum_k Y(i,k) log p(i,k)`; Y are the stored fractional ink targets.
* Soft-DTW: `C(i,j) = -log p(i, row of token j) + 0.15 |i/(T-1) - j/(L-1)|`,
  `D(i,j) = C(i,j) + softmin(D(i-1,j), D(i-1,j-1))`,
  `softmin(a,b) = -g log(e^(-a/g) + e^(-b/g))`, g = 0.05, and `L = (1/N) sum_lines D(T-1,L-1)`.

Each position takes exactly one token, each token at least one position, order preserved. Gamma and
the diagonal prior are the defaults of `dtw.py`; its horizontal move is disabled there too when
T >= L, and its constant vertical penalty is omitted (no gradient). N is the number of positions of
the global batch in both objectives. Soft-DTW reads the ordered tokens and the ink-supervised mask,
never the position targets. Its value can differ in scale from CE; do not compare them.
`column_valid` also excludes the 0.9% of positions whose ink has no certain owner, for both
objectives.

## Soft-DTW collapses with the default prior

On a 24-line overfit, CE reaches 94-96% token accuracy; Soft-DTW with the defaults (gamma 0.05,
prior 0.15) reaches 4-6%: three tokens absorb 86-96% of each line's positions and the other tokens
get about one each. With about 400 positions for 30 tokens nothing limits a token's duration.
gamma 1 and priors 3-10 gave 4-8%; prior 30 gave 24% (26% localization). `G1_*`/`G3_*` keep the
defaults; `*_prior30` runs are extra. The 30 was chosen with ground truth on 24 training lines and
pushes tokens towards equal durations.

    OUTPUT=Weights/geometric_features/G1_gray_dtw_prior30 EXTRA="--position-prior 30" \
        sbatch scripts/train/geometric_features/train_geometry.sbatch G1_gray_dtw

## Controls

Same split (by text, all fonts together), seed, batch order, optimizer (AdamW, 3e-4, 0.01), constant
learning rate, 16 lines per GPU on 2 GPUs, 20 epochs. All shape-compatible weights are copied from
one seeded grayscale encoder; only the first convolution differs (+504 parameters). The best
checkpoint is the lowest validation value of the model's own objective.

Optional held-out font (0-4), in its own output folder:

    OUTPUT=Weights/geometric_features/G2_holdout4 EXTRA="--holdout-font 4" \
        sbatch scripts/train/geometric_features/train_geometry.sbatch G2_geometry8_ce

## Environment notes

* PyTorch 2.0.0 oneDNN returns wrong, varying CPU gradients for the first convolution on the
  cluster's AMD EPYC nodes; CPU runs disable it. GPU training is unaffected.
* Multithreaded CPU torch can stall on busy nodes; jobs and tests use one thread per process.
* `cv2` needs `LD_LIBRARY_PATH=$CONDA_PREFIX/lib` (set by `common.sh`).

## Commands

    squeue -u $USER;  cat Results/geometric_features/jobs.txt
    tail -f out/geo_train_<jobid>_<0-3>.out
    # resume: the same command; an existing checkpoint_latest.pt is continued
    sbatch --array=2 scripts/train/geometric_features/train_geometry.sbatch
    sbatch scripts/train/geometric_features/evaluate_geometry.sbatch
    python -m scripts.geometric_features.report

Outputs: `Weights/geometric_features/<experiment>/` (checkpoints, `metrics.jsonl`, `config.json`),
`Results/geometric_features/` (`visualizations/`, `diagnostics/`, `real/`, `comparison.md`).

## Real evaluation

Pairs of `DataSet/ArabicData/alignedPairs.zip` whose two lines are in the same split of
`configs/splits/spatial_bpe_combined.json` (A_B, A_C, B_C; val and test). All are cross-book. There
are no same-font pairs, so same-font results come only from the synthetic cross-font diagnostics.
The unchanged matcher runs on images only. Masks are full-height, so scores are over pixel columns;
many are automatic (`manual_masks_only` is reported separately).
