# Spatial Feature BPE Alignment: implementation plan

Branch `spatial-feature-bpe-alignment`, created from `1648234`. Baseline there: 477 tests pass, 20 fail
(15 launcher scripts exit 1, 2 need a missing `settings.json`, 1 stale mock, 2 notebook-inventory/asset checks).

## 1. Files

New package, `spatial_bpe/`. It never imports `model.py`, `cnn_encoder.py`, `losses.py`, `font_adversarial.py`
or `train.py`, so no prohibited component can be inherited. A test enforces this.

| File | Contents |
|---|---|
| `config.py` | Configuration, validation, E0-E4 presets |
| `text.py` | BPE training, DCT/QR codebook, frozen lookup, artifact I/O |
| `geometry.py` | Convolution arithmetic, window/feature coordinates, overlap weights |
| `images.py` | Grayscale resize, invertible coordinates, blank eligibility |
| `encoder.py` | Shallow CNN, reconciliation, Transformer, final projection |
| `segments.py` | Candidate segment pooling |
| `alignment.py` | Soft segmental alignment, path counts, Viterbi path |
| `matching.py` | Exact image-to-image matcher |
| `data.py`, `train.py`, `evaluate.py`, `corpus.py` | Data, training, evaluation, corpus statistics |

Modified: `transformer_encoder.py` (one optional feed-forward width argument), `requirements.txt` (`tokenizers`).
Added: `tests/test_spatial_bpe_*.py`, `configs/splits/`, `configs/spatial_bpe/`, a SLURM script and
`notebooks/evaluation/spatial_bpe_encoder_diagnostics.ipynb`.

## 2. Shapes (E0)

| Stage | Shape |
|---|---|
| Line | `[B,1,128,1024]` |
| Windows, stride 16 | `[B,63,1,128,32]` |
| CNN, 3x3, stride 2 | `[B,63,8,64,16]` |
| Reconciled map | `[B,8,64,512]` |
| Transformer input and output, reading order | `[B,512,512]` |
| Candidate segments (T=512, 1..64) | `M = 30,752` per line, pooled at 512 dimensions |
| Final embeddings, unit norm | `[B,M,128]` |
| Text targets | `[L,128]` from a frozen `[126,128]` codebook |

**Coordinates.** Output `p` of window `w` is global position `(16w + 2p)/2 = 8w + p`, so T = 8*62 + 16 = 512.
Position `g` owns resized pixels `[2g, 2g+2)`.

**Window edges.** With kernel 3, stride 2, padding 1, only `p = 0` sees internal zero padding. The previous window
observes the same position without padding. The default average therefore uses only uncontaminated observations
when one exists. Consequence: with stride 16 the reconciled map *equals* one convolution over the whole line, so
overlapping windows cost twice the convolution work and add no information. With stride 32 there is no clean
observation at internal edges, so one position in 16 keeps a padding artifact. A plain average is also available.

## 3. Segmental alignment

Positions `1..T`, tokens `1..L`, durations `d in [dmin,dmax]`, temperature `g`, `C(i,j,k) = 1 - cos(g(i,j), e_k)`.
`b_t` is the blank cost (default 0) if position `t` is eligible background, otherwise infinity.

    A(0,0) = 0,   A(0,k>0) = -inf
    A(t,k) = logaddexp( A(t-1,k) - b_t/g ,
                        logsumexp_d [ A(t-d,k-1) - C(t-d+1,t,k)/g ] )
    log Z  = A(T,L)

A token consumes one whole segment, so a blank step can only occur before, between or after tokens. Blanks advance
one position at a time, so each segmentation is counted exactly once. The path consumes every position and every
token; there is no deletion move.

**Normalization.** `N` is the number of feasible paths (the same recurrence with all costs zero, blank cost included
only as feasibility).

    loss(line) = g * (log N - log Z) / L,     batch loss = mean over feasible lines

This is a log-mean-exp: it lies between the minimum and mean path cost. `N` depends only on T, L, the bounds and
the blank mask, **so it removes the path-count bias from reported values but cannot change any gradient**. A perfect,
sharply peaked alignment still reports about `g*log N/L`, not 0.

**Gradient.** `dlogZ/d(-C/g)` is the posterior probability of each segment, computed by forward-backward. The
dynamic program runs in float64, outside autocast. On MPS it is moved to the CPU, because MPS produced wrong path counts.

**Projection order.** The specification pools 512-D features and then applies `Linear(512,128)`. A linear map
commutes with a mean, `W mean(h) + b = mean(W h + b)`, so the implementation projects positions first and pools
with cumulative sums. Values and gradients are identical (tested against the literal order) at a quarter of the memory.
No nonlinearity or normalization sits between the two steps; adding one would break this identity.

**Invalid lines.** `no_content`, `contains_unk` and `infeasible_path` are counted and reported by line ID.

## 4. Blank eligibility

Computed on the original grayscale crop, not the resized image. Paper tone is the border median; ink is any pixel
deviating by more than a threshold in *either* direction, which covers both polarities. A position is eligible only
if its source columns, plus a margin, contain at most a tiny configurable ink fraction. No learned component.

## 5. Image-to-image matcher

Inputs are two images' segment embeddings and blank masks only. For segments of lengths `d` and `e`:

    match = (cos - tau) * (d + e)/2 - rho
    I(i,j) = max( I(i-1,j) - gapA_i,  I(i,j-1) - gapB_j,
                  max_{d,e} [ max(I(i-d,j-e), O(i-d,j-e) - kappa) + match ] )
    O(i,j) = max( O(i-1,j), O(i,j-1), I(i,j) ),   O = 0 on the borders

`O` is "outside any region", so prefixes, suffixes and unrelated stretches are free; each region pays `kappa`.
Length weighting is required: with a flat reward per pair, 64 one-position matches would always beat one
64-position match. `tau`, `rho`, `kappa` and the gap costs must be tuned on validation pairs.

The result is the exact optimum of this objective. Nothing is pruned. Regions are monotonic, so reordered text is
not recovered.

## 6. Complexity (T=512, D=64, L about 25, B=32)

| Step | Time | Memory |
|---|---|---|
| Segment embeddings | `O(B T D 128)` | 0.54 GB per copy |
| Cost tensor | `O(B T D L 128)` | about 0.1 GB per copy |
| Training recurrence | `O(B T D L)`, 512 sequential steps, two passes | `O(B T L)` |
| Matcher | `O(T^2 D^2 128)`, about 1.4e11 multiply-adds per pair | `O(T D^2)` per row, about 8 MB |

Materializing every segment pair would need about 3.8 GB per line pair. The matcher works one row at a time instead.

## 7. Conflicts and risks found in the data

1. **Whitespace is not reliable word spacing in the Quran books.** BookC has no spaces; in BookA and BookB "words"
   average 11-13 letters. Kalila averages 4.1. BPE respects the spaces that exist, so equal text can tokenize
   differently across books. `corpus.py` measures this.
2. **Kalila has no held-out pairs.** Of its 212 pairs, none has both lines in validation or test, and all are unreviewed.
3. **Direct resize distorts shape.** The horizontal and vertical scale factors differ by line; measured in `corpus.py`.
4. **Changing convolution stride changes physical extent.** E3 has 1024 positions, so its segment and attention
   limits are doubled to keep the same width in pixels. Otherwise three variables would change together.
5. **The loss has no negative pairs.** Orthogonal targets separate tokens only through the positive term.

---

# Results as implemented (2026-12-22)

    image [B,1,128,1024]
      -> windows [B,63,1,128,32] -> CNN [B,63,8,64,16] -> reconcile [B,8,64,512]
      -> reading order [B,512,512] -> local Transformer [B,512,512]
      -> segment mean pooling -> Linear(512,128) -> unit norm [B,30752,128]
           |-- training:  segmental soft alignment <- frozen codebook [L,128] <- BPE <- transcript
           `-- inference: exact segment matcher <- the same path for the second image (no text)

| | E0 | E1 | E2 | E3 | E4 (strides 2,1) |
|---|---:|---:|---:|---:|---:|
| CNN parameters | 80 | 40 | 160 | 80 | 664 |
| Transformer | 1,579,041 | 527,649 | 5,254,689 | 5,254,721 | 1,579,041 |
| Projection | 65,664 | 32,896 | 131,200 | 131,200 | 65,664 |
| Total | 1,644,785 | 560,585 | 5,386,049 | 5,386,001 | 1,645,369 |
| Trainable text parameters | 0 | 0 | 0 | 0 | 0 |

E1-E3 change the Transformer far more than the CNN, because its width equals channels x feature height.
A difference between them is not evidence about the CNN alone.

## Corpus (saved split, lines that still exist: 4,096 / 657 / 508)

- No unknown tokens in any split. Median tokens per line: 16-31 by book, about 1.5 letters per token.
- Maximum segment 64 or 128: every sampled line is feasible (60 locally stored lines per book).
  Maximum 32: up to 25% infeasible (BookC). Maximum 16: 40-100% infeasible.
- Removing spaces leaves 94-96% of tokens unchanged, so unreliable word spacing matters little.
- **Hamza spelling matters more.** Only BookC writes alef with hamza or madda. Folding those letters would change
  11.7% of BookC tokens and 72% of its lines, so equal words often have orthogonal targets across books.
- Median horizontal stretch from the direct resize runs from 0.69 (BookC) to 1.29 (BookB). P3475 lines are about
  40 pixels tall and are enlarged about 3x, so resizing adds no detail there.

## Short local check, not a training result

E0, 200 steps of 16 lines on CPU, locally stored lines only. The encoder **collapsed**: validation loss 0.8666
against 0.8664 for one constant embedding (`diagnostics.collapse_loss`, exact). Different subwords have cosine 0.98,
token localization is below an even split of the line (0.17 against 0.47), and the matcher marks whole lines.
On 4 locally stored held-out pairs its IoU equals marking everything (0.671).

Overfitting 8 lines for 58 steps leaves the plateau (loss 0.45 at step 40, floor 0.85; effective rank 6 to 47), so gradients
and capacity are sound, but localization reaches only 0.41 against 0.30 for an even split. Temperature 0.02 did not
localize better than 0.1. Whether full training escapes the plateau is unknown. `train.py` prints the floor at startup.

## Limitations

- Not tested on CUDA: none is available here. BF16 was tested on CPU, DDP with two CPU processes.
- Matcher settings are uncalibrated. Region edges can overrun by a few positions, and reordered text is not recovered.
- The matcher takes about 2 s per pair on a laptop CPU for E0. E3 has 4x the position pairs and 4x the length pairs.
- Kalila has no pair with both lines held out, so it cannot give an unbiased pair score.
