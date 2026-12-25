# E6 | Contrast the correct BPE token against shifted text

E6 keeps the E5 visual architecture and positive segmental alignment. It replaces E5's visual hinge with a local softmax contrastive loss. The E5 preset stays available as a control. No changes to image-only evaluation are required.

## Training

```bash
mkdir -p out
EXPERIMENT=E6 sbatch --job-name=spatial_bpe_E6_text_shift scripts/train/spatial_bpe.sbatch
```

Use a new output directory per run. Check positive_loss, shift_loss (the unweighted contrastive term), and shift_counts. Compare models on localization versus equal splitting, cross-book same-text AUC and image-only mask IoU. The training loss scales differ between E5 and E6.

## What shifts

For a transcript with L tokens, the positive alignment sums over monotone paths assigning one contiguous visual segment to each token. It allows eligible blanks. Its path cost is the sum of 1 minus cosine over assignments plus blank costs. The default loss per token is minus the alignment temperature times the log of the average exp(-cost / temperature) across valid paths, divided by L.

Compute the posterior distribution P(s | i) of candidate visual segments for occurrence i once, from the correct transcript. Freeze these probabilities for the auxiliary loss. Compare the same visual evidence with the correct token and up to four alternative texts drawn from positions i-2, i-1, i+1 and i+2 in reading order. No independent realignment of the negatives occurs.

For example, with [من, كتاب, الله, على, علم], hold the visual evidence of الله fixed. Its positive token is الله. The competitors in order of offset are من, كتاب, على, علم.

    D(i,j) = sum_s P(s | i) * (1 - cosine(visual_s, token_j))
    contrast(i) = log(1 + sum_j exp((D(i,i) - D(i,j)) / contrastive_temperature))
    total(line) = segmental(line) + shift_weight * mean_eligible_i contrast(i)

The sum runs over valid shifted indices. There is no wraparound. Padded tokens and matches with the correct ID are excluded. Two different offsets yielding the same incorrect ID count twice. Lines with no competitors contribute zero contrastive loss. Positive and negative scores receive gradients. The soft assignment itself is learned from the positive term and can initially be inaccurate.

Default alignment temperature and contrastive temperature are separate settings, both 0.10. The initial shift weight is 0.25. Set shift_weight=0 for the positive-only control. E6 does not invoke the older letter trainer or add its strong, substitution and order losses. The contrastive term encourages relative separation and imposes no fixed ceiling on unrelated cosine scores.
