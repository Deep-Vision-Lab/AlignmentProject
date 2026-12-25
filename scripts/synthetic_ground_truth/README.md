# Offline Arabic ground truth for Spatial BPE E0

Synthetic lines whose token positions are known, so the encoder can be trained with cross entropy
instead of searching for an alignment. The Spatial BPE architecture, tokenizer, codebook, DTW-style
baseline (`spatial_bpe.train`) and image-to-image evaluation are not modified.

| File | Purpose | Needs fonts and HarfBuzz |
|---|---|---|
| `fetch_fonts.sh` | Download the OFL fonts at a pinned commit | network |
| `spacing.py` | Restore missing spaces of the Quran transcripts | no |
| `render.py` | Shape and rasterize a whole line with pixel ownership | yes |
| `labels.py` | Coordinate contract and soft targets | no |
| `generate.py` | Build the dataset once | yes |
| `verify.py` | Check every stored sample; optionally re-render it | only with `--font-dir` |
| `visualize.py` | Inspection sheets | yes (Arabic captions) |
| `train.py`, `train.sbatch` | Supervised training from files | no |
| `test_offline.py` | Tests | font tests are skipped without them |

## Commands (from the repository root)

```bash
# 1. Generation dependencies and fonts
pip install -r scripts/synthetic_ground_truth/requirements-render.txt
bash scripts/synthetic_ground_truth/fetch_fonts.sh            # DataSet/synthetic_fonts
# 2. Generate (never overwrites; use --output DIR for another build)
python -m scripts.synthetic_ground_truth.generate --workers 8
# 3. Verify every sample, including identical re-rendering
python -m scripts.synthetic_ground_truth.verify --font-dir DataSet/synthetic_fonts --workers 8
# 4. Inspect DataSet/synthetic_ground_truth/visualizations/index.html
python -m scripts.synthetic_ground_truth.visualize --per-font 10 --workers 8
# 5. Tests
python -m pytest -q scripts/synthetic_ground_truth/test_offline.py tests/test_spatial_bpe_*.py
# 6. Overfit 24 images
python -m scripts.synthetic_ground_truth.train --output Weights/synthetic_overfit --overfit 24 \
    --set epochs=60 batch_size=4 num_workers=0 learning_rate=0.001
# 7. Smoke test
python -m scripts.synthetic_ground_truth.train --output Weights/synthetic_smoke --max-batches 2 --set epochs=1
# 8. Full training: one GPU, or two through SLURM
python -m scripts.synthetic_ground_truth.train --output Weights/synthetic_ce_E0
sbatch scripts/synthetic_ground_truth/train.sbatch
```

A dataset copied from another machine only needs step 3 without `--font-dir`. Training refuses a
dataset whose `qa_report.json` is missing, failed or belongs to another manifest. Font files and
library versions must match the original build for identical re-rendering.

Evaluate checkpoints with the existing command. `--tune` selects matcher settings on validation pairs:

```bash
python -m spatial_bpe.evaluate --checkpoint Weights/synthetic_ce_E0/checkpoint_best.pt \
    --root DataSet/ArabicData --catalog A_B --split val --tune --output Results/synthetic_A_B_val.json
```

## Tensor dimensions

Measured on the real E0 encoder with a batch of B lines. `test_offline.py` checks them.

| Stage | Shape |
|---|---|
| Line image, grayscale | [B, 1, 128, 1024] |
| Sliding windows, 32 wide, stride 16 | [B, 63, 1, 128, 32] |
| CNN output for each window | [B, 63, 8, 64, 16] |
| Reconciled feature map, 2 pixels per position | [B, 8, 64, 512] |
| Transformer input, reading order (right to left) | [B, 512, 512] |
| Contextual features h | [B, 512, 512] |
| Unit embeddings z after the existing projection | [B, 512, 128] |
| Frozen codebook e | [126, 128] |
| Cosines, divided by T = 0.1 to give logits | [B, 512, 126] |

Four different numbers: 63 sliding windows, 512 feature positions, 512 features per position (8 channels x 64 rows; equal
to the position count only by coincidence), and 128 embedding dimensions. Targets exist for the 512 positions, which
the loss uses, and for the 63 windows, which are for inspection only.

## Source lines

Only IDs in `configs/splits/spatial_bpe_combined.json` are used. Saved train lines give synthetic
training images, saved val lines give synthetic validation images, test lines are never rendered. A
text that also occurs in a later split, compared without spaces, is removed from the earlier one.
Repeated texts are rendered once. All fonts of a line share its split.

**Spaces.** Most lines of BookA and BookB and all of BookC lack word spaces or have them in wrong places
(`اولئكعلىهدىمنربهم`). Shaped as written, letters join across words and take forms that do not exist, such as ى in the
middle of a word. `spacing.py` finds the line in the local Quran reference and copies ONLY the space positions.
Letters, including misspelled ones, are never changed: `source_text` keeps the original and `verify`
compares the letters. A line is excluded if it differs from the reference in more than 15% of its letters, if an
edit touches a word boundary so that its place is unknown, or if ى or ة still has a letter after it.
`--spacing source` switches this off; the boundary check then removes most Quran lines.

## Stored data

- `images/`: 1024 x 128 grayscale PNG, black ink on white. x grows to the right.
- `masks/`: 0 paper, 1..L token occurrence in reading order, 255 ambiguous (ignored).
- `targets/`: NPZ with `column_*` for the 512 feature positions and `window_*` for the 63 windows.
  Row 0 is the RIGHT end of the line, as in the encoder's output. `_occ` is the share per occurrence, `_vocab` the share per
  codebook row (126), `_mass` the reliable ink and `_valid` the supervision mask.
- `manifest.jsonl`: per image `uid, split, source, book, font, font_name, source_text, text, spacing, spacing_edits,
  tokens, ids, rows, offsets, occurrences, glyphs, boxes`. A glyph is `[glyph id, char start, char stop, owner, left, top,
  right, bottom, x, y, advance]`; the last three are HarfBuzz values in 1/64 pixel at 256 pixels per em.
- `excluded.jsonl` (every omitted line or image with its reason), `dataset.json`, `qa_report.json`.

## Rendering and ownership

HarfBuzz shapes the complete line. Glyphs are placed on one binary canvas at 256 pixels per em, where each pixel
has a certain owner, and the canvas is reduced once by exact area averaging. (Resizing glyphs one at a time leaves white seams.)
A final pixel belongs to a token only if that token supplies at least 90% of its ink.
Overlaps of different tokens, and single glyphs shared by several tokens, are 255.
Joined letters must lie in one connected component, otherwise the image is rejected.

## Objective

`z_i = normalize(projection(h_i))`, `logits(i,k) = z_i . e_k / T`, and `L = -1/N sum_i sum_k Y(i,k) log softmax(logits_i)_k`
over the N supervised positions of the batch (over all ranks with DDP). There is no other loss. Only optimization settings
can be overridden with `--set`; geometry and architecture settings are refused.

## Limitations

- Clean black ink on white paper: no vocalization marks, noise, frames or neighbouring lines, all of which the real pages have.
- BookC is an undotted Kufic. No suitable openly licensed undotted Kufic font was found, so Noto Kufi Bold only approximates it.
- Hamza spelling differs between the books, so equal words can have different target tokens (as in the DTW baseline).
- Passing verification shows that files, geometry and labels agree. It cannot show that a source transcript is spelled correctly.
- **Transfer to real pages is not shown.** After a 1,500-step local pilot, unseen synthetic lines reached 41.5% position accuracy
  (most frequent token: 3.2%), but labelled subwords of 45 real BookA and BookB lines stayed near 0-1%. Real paper is grey and the synthetic
  paper is pure white. Mapping real paper to white at test time lowered the similarity of different BookB subwords from 0.94 to 0.27
  but raised top-1 accuracy only to 1-2%, so appearance differs in more ways than tone.
