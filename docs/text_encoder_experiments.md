# T1/T2 text encoder experiments

T0 is the completed random text encoder run `preproc_p2_g1_depth1_v2`. No new
T0 training is scheduled. T1 and T2 use its saved ArabicData2 P3475/P400
page-safe split, P2 preprocessing, one-layer gated local Transformer, E7 font
heads, 96-dimensional character output, Soft-Drop-DTW and typed negatives.
Both run for 20 epochs with two RTX 4090 GPUs, DDP, BF16 and batch size two
per GPU. The only config difference between T1 and T2 is
`character_subspace_mode`.

The DCT-II text codebook has one fixed unit vector per Arabic inventory letter
and optional transcript space. Its columns are orthogonal in 96 dimensions.
Padding is a zero vector and unsupported letters fail explicitly. T1 leaves
the learned 96D visual character projection unrestricted. T2 applies the
orthogonal projector `B Bᵀ` to it before L2 normalization, where `B` contains
the DCT text directions. The image-to-image evaluator uses character vectors
and the production cosine matcher without loading text embeddings.

Submit only these two new runs from the repository root:

```bash
RUN_NAME=text_t1_dct_unrestricted_arabicdata2 bash scripts/train/run_text_encoder_ablation.sh T1
RUN_NAME=text_t2_dct_subspace_arabicdata2 bash scripts/train/run_text_encoder_ablation.sh T2
```

The launcher snapshots source into `Results/SourceSnapshots/<run_name>` and
saves checkpoints/history in `Weights/<run_name>`. The saved checkpoint config
records both new modes. Resume with the same command and `RESUME=1` after a
checkpoint exists.

Open the four `notebooks/evaluation/evaluation_t{1,2}_arabicdata{,2}.ipynb`
notebooks after the checkpoints appear. The ArabicData notebooks use a fixed
subset of manually annotated aligned pairs extracted from
`DataSet/ArabicData/alignedPairs.zip`; this is external transfer evaluation,
not a matcher tuning set. ArabicData2 currently supplies constructed pair
comparisons without reviewed masks, so overlap scores are reported only when
explicit mask annotations exist. The comparison notebook reuses T0's existing
checkpoint and evaluates it through the same direct-cosine protocol if no
compatible result exists. It checks sample IDs, split, matcher settings,
preprocessing and representation before interpreting cross-run metrics.
