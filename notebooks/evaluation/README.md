# Single-run evaluation notebooks

Open `evaluation_<run>.ipynb` and run it from the first cell. Each notebook loads one checkpoint directory only. Change `CHECKPOINT_KIND` from `best` to `latest` to inspect the latest saved epoch. The saved checkpoint configuration reconstructs the model and its training split; the notebook's device setting selects MPS on a supported Mac, CUDA where available, or CPU.

`evaluation_G3_depth5_ArabicData_combined.ipynb` is reserved for the proposed
ArabicData + ArabicData2 run. It replays both roots from the checkpoint, shows
per-source split counts, and requires reviewed pair annotations before reporting
mask IoU or Dice. Its checkpoint will exist only after that run is approved and
completed.

`TRANSFORMER_LAYER_SELECTION` accepts `'all'`, one layer number such as `'3'`, or comma-separated layer numbers such as `'1,3,5'`. CNN diagnostics remain included. Missing layers raise an error instead of silently using another depth.

ArabicData2 (`P3475`, `P400`) and the saved validation split are the default. The notebook switches to a checkpoint's recorded source dataset when it differs, so old runs keep their own split membership. On another machine, set `DATASET` to the local copy; an unavailable HPC path is accepted only when the local directory has the same dataset name or a matching copy exists under `DataSet/`. Checkpoint and source dataset are printed before inference. Missing checkpoints stop with a clear message; a checkpoint from an unfinished run is labelled interim.

`validation_pair_manifest.json` fixes a common 10-pair sample for checkpoints sharing its saved split hash. It contains only constructed, **presumed** non-aligned pairs. ArabicData2 currently has no reviewed positive-pair masks or verified negative-pair masks in this saved split. Therefore IoU, Dice, precision, recall, and verified negative FPR must remain unavailable unless a reviewed `ANNOTATION_MANIFEST` is provided. The model never receives ground-truth masks during matching.

Some older ArabicData records have automatically derived subword-box/LCS masks. These are marked as derived diagnostics and are not counted as reviewed positive-mask accuracy. Metrics for presumed negative pairs are never folded into positive IoU or Dice.

Final image-to-image matching uses the checkpoint's trained alignment representation. For disentangled models this is `character`; the font projection and font classifiers are diagnostic only. Intermediate 128D Transformer layers are passed through the checkpoint's trained character head when a 96D letter-evidence matcher is requested. Their raw states remain available for attention and cosine analysis.

Notebook outputs stay embedded in each notebook. Tables and provenance are also written to `Results/Evaluation/<run_name>/`. Matcher calibration is restricted to validation and cannot select settings without reviewed masks. Older evaluation assets are recoverable from `Archive/evaluation_pre_reorganization_20261208/`.

The current local execution inventory and per-run diagnostic values are in `Results/Evaluation/INDEX.md` and `notebook_inventory.csv`. These files identify missing and interim checkpoints; rerun a dedicated notebook after its training job finishes.

## Spatial BPE notebooks

| Notebook | Contents |
| --- | --- |
| `spatial_bpe_encoder_diagnostics.ipynb` | Tokenizer, CNN and encoder of the run trained on real lines |
| `spatial_bpe_line_alignment.ipynb` | Line-to-line alignment of that run on ArabicData |
| `synthetic_ce_line_alignment.ipynb` | The same evaluation for `Weights/synthetic_ce_E0`, on ArabicData and ArabicData2, beside the earlier run |
| `synthetic_ce_synthetic_lines.ipynb` | The same weights on unseen synthetic lines that share a passage, with exact masks, unrelated lines and a perfect reader as reference. Also the token read in chosen windows, their features after every layer, and the share of all windows read correctly |

Run the `synthetic_ce_*` notebooks with the `AlignProj` environment. The first uses `../synthetic_evaluation.py`, the second also
`../synthetic_pairs.py` and `../synthetic_windows.py`; both save their matcher scores, so only the first run is slow. ArabicData2 pairs that are cloud placeholders are unpacked from
`DataSet/ArabicData2.zip` to `Results/SpatialBPE/cache`. Its 212 masks are unreviewed candidates. `SPATIAL_BPE_MATCH_PAIRS=0` runs
the matcher on every pair instead of 20 per dataset.
