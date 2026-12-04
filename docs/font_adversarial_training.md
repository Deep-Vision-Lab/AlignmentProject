# Optional font-adversarial training

`--font-adversarial` adds a two-layer MLP after a gradient reversal layer (GRL).
The source is `local`, `context`, `fused`, or `local_fused` (two heads). The
default is off, so old model states and the existing DTW objective are unchanged.
The classifier is saved with the checkpoint but is not executed in ordinary
image-to-image inference.

Domain labels come from explicit `font_id`/`manuscript_id`/`writer_id` fields
when present. Book-line exports use writer identity; flat-book exports use
manuscript identity; named P-number folders have no finer metadata, so the
book identifier is the domain proxy. The exact training-domain vocabulary is
saved in the checkpoint. A balanced sampler includes each example from the
largest domain once per epoch and oversamples smaller domains. Validation and
test populations remain unmodified. At least two training domains are required.

The adversarial mask is `token_valid & (space_confidence < 0.95)`. The latter
is derived from the existing foreground-occupancy estimate, so nearly blank
real windows and artificial sequence padding do not contribute to classifier
cross entropy. Mixed handwriting/whitespace windows remain eligible. This is
a visual heuristic, not a character-box label. Blank-threshold sensitivity
should be checked before claiming font invariance.

Let `L_align` be the existing positive DTW, optional typed negatives and
regularizers, `f_i` a selected visual window, `d_i` its domain, and `h` the
classifier. The implemented training loss is

`L = L_align + font_loss_weight * mean_source(mean_valid_window CE(h(GRL(f_i)), d_i))`.

The GRL forwards features unchanged. Backward multiplies only the feature
gradient by `-lambda(p)`, where `p` is training progress. The classifier
receives the usual positive cross-entropy gradient. Thus the feature gradient
is `-font_loss_weight * lambda(p) * dCE/df`; neither the loss weight nor GRL
coefficient is applied twice. Schedules are `constant`, `linear`, and
`dann` (`2/(1+exp(-10p))-1`), scaled by `font_grl_lambda`. The initial
experimental values are weight 0.1 and maximum lambda 1.0; these are starting
points to tune on validation, not established optima. A high weight can harm
letter discrimination when manuscripts differ in content or image quality.

Training logs positive DTW separately from font CE, balanced domain accuracy,
and GRL coefficient. The best checkpoint is still selected by validation
alignment loss; validation font CE is a diagnostic. Image-image validation
IoU/Dice/precision/recall are computed with the existing matcher only when
both lines have source-coordinate GT masks. Named ArabicData2 lines have no
paired GT masks, so these fields remain `n/a` there. The notebook
`notebooks/font_adversarial_diagnostics.ipynb` compares frozen checkpoints on
identical split IDs; its transcript-colored windows use Soft-DTW occupancy
and must not be interpreted as manual character labels.

For a baseline and adversarial run with the existing variable-width Drop-DTW
and typed-negative preset, use distinct names:

```bash
DATASET_PATH="$PWD/DataSet/ArabicData2" BOOKS=P3475,P400 RUN_NAME=font_baseline_c \
  GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_drop_dtw_ablation.sh c --no-font-adversarial
DATASET_PATH="$PWD/DataSet/ArabicData2" BOOKS=P3475,P400 RUN_NAME=font_dann_local_c \
  GPUS=2 BATCH_SIZE=2 EPOCHS=20 bash scripts/train/run_drop_dtw_ablation.sh c \
  --font-adversarial --font-feature-source local --font-loss-weight 0.1 \
  --font-grl-lambda 1.0 --font-grl-schedule dann --font-classifier-hidden-dim 128
```

The launcher calls `sbatch` on Linux. Do not reuse a run name with an existing
`Weights/<RUN_NAME>` directory. Checkpoints are in that directory; logs are
`out/<RUN_NAME>_<jobid>.out`.
