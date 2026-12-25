# E5 | A 512-dimensional vector per window and shifted token negatives

Run from the repository root with the same data and tokenizer as E0. Give each experiment a fresh output directory. The job script uses two RTX 4090s by default.

```bash
mkdir -p out
EXPERIMENT=E5 sbatch --job-name=spatial_bpe_E5_shift scripts/train/spatial_bpe.sbatch
```

The following controls isolate the effect of each change. Use identical splits, seeds and training budgets.

```bash
# Two convolutions and the original column Transformer
EXPERIMENT=E4 sbatch --job-name=spatial_bpe_E4_columns scripts/train/spatial_bpe.sbatch
# Same E5 window Transformer without shifted negatives
EXPERIMENT=E5 sbatch --job-name=spatial_bpe_E5_control scripts/train/spatial_bpe.sbatch shift_weight=0
```

## Image encoder

Both E4 and E5 use two 3×3 convolutions, with 8 channels and strides 2 then 1, each followed by GELU. E5 reconciles overlapping CNN outputs before pooling so a neighboring view can supply clean features at the artificial crop edges. A mean over 16 horizontal columns preserves the 8 channels and 64 vertical coordinates. Their concatenation gives one 512-D vector per window.

| E5 stage | Default shape |
|---|---|
| Grayscale windows in physical order | B × 63 × 1 × 128 × 32 |
| Second convolution and GELU | B × 63 × 8 × 64 × 16 |
| Reconciled map | B × 8 × 64 × 512 |
| CNN vectors and Transformer sequence, in reading order | B × 63 × 512 |
| Restored local positions for the segment loss and matcher | B × 512 × 512 |
| Each projected segment | 128 |

Attention covers two window hops on either side. To preserve narrow strokes and short tokens, each column retains its local feature plus the overlap-weighted difference between the contextual and initial window vectors. This preserves the existing two-pixel position grid, blank mask and segment duration units. The segment matcher uses images alone.

Inspect an E5 checkpoint with the model's own forward pass. Older notebook cells that manually replay one convolution or one Transformer token per column do not implement E5.

```python
import torch
from spatial_bpe.train import load_checkpoint

encoder, _, _ = load_checkpoint("Weights/spatial_bpe_E5_shift/checkpoint_best.pt")
with torch.no_grad():
    output, stages = encoder(images, return_stages=True)  # preprocessed [B,1,128,1024]
print(stages["cnn_window_vectors"].shape, stages["window_context"].shape, output.shape)
```

## Shifted comparisons

For each target occurrence i, the original forward-backward alignment gives a posterior distribution over possible visual segments. Let C(j,i) be the expected cosine cost of matching token i to segments assigned to occurrence j. Average the hinge below over all eligible (i,d) pairs within each line.

    d in {-2, -1, +1, +2}
    hinge = max(0, shift_margin + C(i,i) - C(i+d,i))
    total = positive segmental loss + shift_weight * mean hinge

For five distinct tokens, the middle token sees four negatives. An end token sees only two. Positive offsets move left in Arabic reading order. Padding, out-of-range indices and equal token IDs never count. Lines without eligible comparisons contribute zero auxiliary loss. The posterior is detached for ranking, while both costs remain differentiable. This uses the current soft alignment as a training estimate. It does not assume the estimated boundaries are correct. The base spatial BPE trainer has no explicit negative sampler.

The initial E5 values are shift_margin=0.10 and shift_weight=0.25. The training and validation logs separate positive_loss, shift_loss (before weighting) and shift_counts. Compare positive loss across presets, since total losses differ. Check validation localization against the equal-width baseline, cross-book AUC and image-only mask IoU before adopting E5.
