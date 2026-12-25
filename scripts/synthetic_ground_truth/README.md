# Offline Arabic ground truth for Spatial BPE E0

Run from the repository root with Python 3.10+ and the existing Spatial BPE environment. The original training and inference commands are unchanged. The synthetic trainer uses a single CPU or GPU.

## Use an existing archive

Extract the archive in the project root. Its top-level directory is DataSet. Verification reads the stored PNG and NPZ files and checks the tokenizer, splits, coordinates and targets. No fonts or rendering packages are needed for these commands.

```bash
unzip -n synthetic_ground_truth.zip
python -m scripts.synthetic_ground_truth.verify
python -m scripts.synthetic_ground_truth.train --output Weights/synthetic_e0 --epochs 20 --batch-size 16
```

Use a fresh output directory. Add `--epochs 1 --max-batches 2 --batch-size 2` in place of the corresponding options for a short check. Train reads the verified manifest, grayscale images and saved column distributions only. The data loader has no rendering fallback. If files are changed, rerun verification. It replaces qa_report.json and preview.png. The rerendered field records whether the latest validation included fonts.

The synthetic split uses about 5% of normalized training texts for internal validation, grouping all fonts and spacing variants by text hash. The split and standard Spatial BPE checkpoints are written to the output directory. Evaluate real-world generalization separately on the original held-out manuscripts.

## Build once from local inputs

Generation needs the project environment plus the packages in requirements-render.txt and local Arabic TTF fonts. Install the extra packages beforehand. The scripts make no network calls. Set FONT_DIR to the local directory containing the fonts. Use a new destination for each build.

```bash
FONT_DIR=/usr/share/fonts/truetype/noto
fonts=("$FONT_DIR/NotoNaskhArabic-Regular.ttf" "$FONT_DIR/NotoKufiArabic-Regular.ttf" "$FONT_DIR/NotoSansArabic-Regular.ttf")
python -m scripts.synthetic_ground_truth.generate --roots DataSet/ArabicData DataSet/ArabicData2 --fonts "${fonts[@]}" --workers 4
python -m scripts.synthetic_ground_truth.verify --fonts "${fonts[@]}" --workers 4
```

Use only the available dataset roots. Alternatively replace --roots and its values with `--transcripts lines.jsonl`, using one UTF-8 object with id and text per line. Supply every available split to check duplicate text against validation and test. Only training IDs from configs/splits/spatial_bpe_combined.json are eligible. Missing sources are counted in dataset.json. Cross-split text checks cover supplied transcripts only. For another destination use --output on generate and --data on verify and train.

HarfBuzz shapes the full normalized line right to left. FreeType rasterizes the shaped glyphs. Each cluster is matched to BPE offsets before any resizing. A missing character mapping, glyph zero, a bitmap identical to the font's missing glyph, an empty rendering or an unknown BPE token disqualifies the example. Review excluded.jsonl. Verification with the exact fonts in the original order additionally compares every image, mask and glyph record to a fresh rendering. Rendering versions can affect pixel equality. Inspect preview.png for every build. These checks cannot repair spelling or spacing mistakes in source transcripts. The project normalization strips marks, punctuation and digits.

## Stored data and supervision

- DataSet/synthetic_ground_truth/images contains 1024 × 128 grayscale lines. Image coordinates increase to the right.
- masks uses 0 for background, 1 through L for token occurrences in reading order, and 255 for ambiguous overlap or a glyph shared across tokens. Display the images folder when reading the text. Masks contain integer IDs.
- manifest.jsonl maps each uid to the source ID, normalized text, token IDs, codebook rows, character offsets and glyphs. Each glyph records [glyph ID, character start, character stop, owner, left, top, right, bottom]. Ends are exclusive.
- targets contains one NPZ per uid. The column and window arrays have 512 and 63 rows respectively, starting at the right. The suffixes _occ, _vocab and _mass give token occurrence fractions, the combined distribution over 126 content tokens and total reliable ink intensity. Multiple occurrences of the same token retain separate IDs in the mask.
- qa_report.json records file checks, a content digest and counts. The trainer checks the manifest digest and frozen text configuration before reading examples.

The existing encoder, projection and codebook stay intact. Synthetic CE uses the original segment embedding function at duration one. Each valid two-pixel column receives a soft target proportional to labeled ink. The logits are the cosine scores against the frozen codebook divided by the E0 temperature. Blank and entirely ambiguous columns receive no loss. The loss averages columns within each line, then lines within the batch. Window distributions are available for inspection. This trainer does not infer a DTW path or add a classification head.

Run `python -m pytest -q scripts/synthetic_ground_truth/test_offline.py` for targeted tests. Set TEST_ARABIC_FONT to a local Arabic TTF to run the font tests outside the default installation.
