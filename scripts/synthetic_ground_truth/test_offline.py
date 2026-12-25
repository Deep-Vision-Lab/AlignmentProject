"""python -m pytest -q scripts/synthetic_ground_truth/test_offline.py

Font tests use DataSet/synthetic_fonts (or ARABIC_FONT_DIR) and are skipped without it.
"""

import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageFont, features
from torch.nn import functional as F

from spatial_bpe.data import DEFAULT_SPLITS
from spatial_bpe.encoder import SpatialEncoder
from spatial_bpe.segments import segment_embeddings
from spatial_bpe.text import FrozenBPETargets
from spatial_bpe.train import load_checkpoint

from .generate import FONT_NAMES, select
from .labels import AMBIGUOUS, CONFIG, GRID, ROOT, TEXT, H, W, ground_truth
from .spacing import QuranSpacing, boundary_problem
from .train import PositionModel, SavedLines, parse_arguments, soft_cross_entropy, verified_rows
from .verify import encoder_coordinates

FONT_DIR = Path(os.getenv("ARABIC_FONT_DIR", ROOT / "DataSet/synthetic_fonts"))
LINES = ["ذهب الولد الى السوق في الصباح", "سلام سلام على من قال سلام", "كتب الطالب الدرس في دفتر كبير",
         "جلس الرجل تحت الشجره ومعه كتاب", "لا يصل الى البيت الا بعد المغرب", "شرب القط الماء من الاناء الصغير"]


@pytest.fixture(scope="module")
def targets():
    return FrozenBPETargets.load(TEXT)


@pytest.fixture(scope="module", params=FONT_NAMES)
def font(request):
    pytest.importorskip("uharfbuzz")
    pytest.importorskip("freetype")
    if not (FONT_DIR / request.param).is_file():
        pytest.skip("run fetch_fonts.sh first")
    from .render import Renderer

    return Renderer(FONT_DIR / request.param)


# ---------------------------------------------------------------- rendering


def test_shaping_uses_contextual_forms_and_connects_letters(font):
    alone = {font.shape(c)[-1][0] for c in "بيت"}
    word = {g[0] for g in font.shape("بيت")}
    assert word - alone, "joined letters must not use isolated forms"
    for line in LINES:
        ink, items = font.compose(line)
        font.check_joining(line, ink, items)


def test_disconnected_letters_are_rejected(font):
    """Drawing the letters one at a time, as a naive renderer would, must fail the joining check."""
    items, x = [], 0
    for i, letter in enumerate("بيت"):
        _, parts = font.compose(letter)
        for px, py, pix, glyph in parts:
            items.append((x - px, py, pix, [glyph[0], i, i + 1, 0, 0, 0]))
        x -= 600
    low = min(i[0] for i in items)
    items = [(x - low, y, p, g) for x, y, p, g in items]
    ink = np.zeros((max(y + p.shape[0] for _, y, p, _ in items), max(x + p.shape[1] for x, _, p, _ in items)), bool)
    for x, y, p, _ in items:
        ink[y : y + p.shape[0], x : x + p.shape[1]] |= p
    with pytest.raises(ValueError, match="disconnected"):
        font.check_joining("بيت", ink, items)


@pytest.mark.skipif(not features.check("raqm"), reason="Pillow lacks libraqm")
def test_agrees_with_an_independent_layout_engine(font):
    """Pillow + raqm + fribidi decides direction by itself; both pictures must be the same line."""
    other = ImageFont.truetype(str(font.path), 256, layout_engine=ImageFont.Layout.RAQM)
    for line in LINES[:3]:
        ink, _ = font.compose(line)
        page = Image.new("L", (ink.shape[1] + 800, 1200))
        ImageDraw.Draw(page).text((400, 300), line, fill=255, font=other)
        drawn = np.asarray(page) >= 128
        rows, cols = np.nonzero(drawn.any(1))[0], np.nonzero(drawn.any(0))[0]
        drawn = drawn[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        assert abs(drawn.shape[0] - ink.shape[0]) <= 4 and abs(drawn.shape[1] - ink.shape[1]) <= 16
        small = [np.asarray(Image.fromarray(a).resize((600, 80), Image.BOX), float) for a in (drawn, ink)]
        assert np.corrcoef(small[0].ravel(), small[1].ravel())[0, 1] > 0.95


@pytest.mark.parametrize("bad", ["□", "\N{REPLACEMENT CHARACTER}", "X", "٣", "َ"])
def test_unknown_characters_are_rejected(font, bad):
    with pytest.raises(ValueError, match="unsupported"):
        font.render("ب" + bad, [(0, 1), (1, 2)])


def test_missing_glyphs_are_rejected(font, tmp_path):
    subset = pytest.importorskip("fontTools.subset")
    from .render import Renderer

    options = subset.Options(layout_features=["*"], notdef_outline=True)
    worker, data = subset.Subsetter(options), subset.load_font(str(font.path), options)
    worker.populate(text="بيت ")
    worker.subset(data)
    subset.save_font(data, str(tmp_path / "small.ttf"), options)
    small = Renderer(tmp_path / "small.ttf")
    small.compose("بيت")
    with pytest.raises(ValueError, match="missing from font"):
        small.compose("بيتظ")


def test_notdef_bitmap_is_rejected(font):
    gid = next(g[0] for g in font.shape("بيت") if font.raster(g[0])[2].any())
    original = font.missing
    font.missing = font.raster(gid)[2]
    try:
        with pytest.raises(ValueError, match="notdef"):
            font.compose("بيت")
    finally:
        font.missing = original


def test_reading_order_offsets_and_repeated_tokens(font, targets):
    e = targets.encode("سلام سلام على من قال سلام")
    assert all(e["text"][a:b] == t for t, (a, b) in zip(e["tokens"], e["offsets"]))
    line = font.render(e["text"], e["offsets"])
    mask = line["owner"]
    assert np.array_equal(line["gray"] < 255, mask != 0)
    repeated = [k for k, i in enumerate(e["ids"], 1) if i == e["ids"][0]]
    assert len(repeated) == 3
    centers = [np.nonzero(mask == k)[1].mean() for k in repeated]
    assert centers[0] > centers[1] > centers[2]  # same id, separate places, right to left


def test_ligature_shared_by_two_tokens_is_ambiguous(font):
    line = font.render("بلا", [(0, 1), (1, 2), (2, 3)])
    shared = [g for g in line["glyphs"] if g[2] - g[1] > 1]
    if shared:  # one lam-alef glyph
        assert all(g[3] == AMBIGUOUS for g in shared)
        assert not np.isin(line["owner"], (2, 3)).any()
    assert (line["owner"] == 1).any()
    whole = font.render("بلا", [(0, 1), (1, 3)])  # the same ligature inside ONE token is certain
    assert (whole["owner"] == 2).sum() > 100


# ---------------------------------------------------------------- targets


def picture(spans):
    """One-row ink: {(x0, x1): owner}."""
    mask = np.zeros((H, W), np.uint8)
    for (a, b), k in spans.items():
        mask[5, a:b] = k
    return np.where(mask, 0, 255).astype(np.uint8), mask


def test_rtl_mixed_and_repeated():
    gray, mask = picture({(1020, 1021): 2, (1021, 1022): AMBIGUOUS, (1022, 1023): 1, (1023, 1024): 3})
    gt = ground_truth(gray, mask, [5, 7, 5])
    assert gt["column_vocab"][0, 5] == 1 and gt["column_vocab"][1, 7] == 1
    assert gt["column_mass"][1] == 255  # the ambiguous pixel is not in the denominator
    assert gt["window_mass"][1:].sum() == 0
    assert gt["window_vocab"][0, 5] == pytest.approx(2 / 3)
    np.testing.assert_allclose(gt["window_occ"][0], [1 / 3] * 3)


def test_one_token_covers_many_windows_and_one_window_holds_many_tokens():
    gt = ground_truth(*picture({(900, 1000): 1, (800, 900): 2}), [3, 4])
    assert (gt["window_occ"][:, 0] == 1).sum() >= 4
    assert (gt["column_occ"][:, 0] == 1).sum() == 50
    assert ((gt["window_occ"] > 0).sum(1) == 2).any()
    window = GRID.starts[::-1].index(880)  # pixels 880..912: 20 of token 2 and 12 of token 1
    np.testing.assert_allclose(gt["window_occ"][window], [12 / 32, 20 / 32])


def test_blank_and_ambiguous_positions_are_excluded_and_targets_are_normalized():
    gt = ground_truth(*picture({(100, 120): 1, (120, 140): AMBIGUOUS}), [9])
    assert gt["column_valid"].sum() == 10
    np.testing.assert_allclose(gt["column_vocab"].sum(1), gt["column_valid"])
    assert gt["column_vocab"].shape == (512, 126) and gt["window_vocab"].shape == (63, 126)


def test_dimensions_and_coordinates_of_the_real_encoder():
    encoder = SpatialEncoder(CONFIG)
    contextual, s = encoder(torch.randn(2, 1, H, W), return_stages=True)
    assert [tuple(s[k].shape) for k in ("windows", "cnn", "spatial", "transformer_input")] == [
        (2, 63, 1, 128, 32), (2, 63, 8, 64, 16), (2, 8, 64, 512), (2, 512, 512)]
    assert contextual.shape == (2, 512, 512) and encoder.projection.weight.shape == (128, 512)
    assert encoder_coordinates()


# ---------------------------------------------------------------- objective


def test_cross_entropy_matches_the_definition():
    cosine = torch.randn(2, 5, 126, dtype=torch.float64) / 5
    y = torch.zeros_like(cosine)
    y[0, 0, 3], y[0, 1, 4], y[0, 1, 9], y[1, 2, 7] = 1, 0.75, 0.25, 1
    valid = y.sum(-1) > 0
    total, n = soft_cross_entropy(cosine, y, valid, 0.1)
    expected = 0.0
    for b, i in torch.nonzero(valid).tolist():
        scores = [math.exp(float(v) / 0.1) for v in cosine[b, i]]
        expected -= sum(float(y[b, i, k]) * math.log(scores[k] / sum(scores)) for k in range(126))
    assert n == 3 and float(total) == pytest.approx(expected)


def test_gradients_reach_every_encoder_parameter_but_not_the_codebook(targets):
    model = PositionModel(SpatialEncoder(CONFIG), targets)
    before = targets.codebook.clone()
    y = torch.zeros(2, 512, 126)
    y[:, 100:300, 5] = 1
    valid = y.sum(-1) > 0
    cosine, z = model(torch.randn(2, 1, H, W))
    cosine.retain_grad()
    total, n = soft_cross_entropy(cosine, y, valid, CONFIG.temperature)
    (total / n).backward()
    assert not cosine.grad[~valid].any() and cosine.grad[valid].any()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    assert sum(p.numel() for p in targets.parameters()) == 0 and not targets.codebook.requires_grad
    torch.optim.AdamW(model.parameters()).step()
    assert torch.equal(targets.codebook, before)
    assert sum(p.numel() for p in model.parameters()) == 1_644_785  # E0, unchanged


def test_position_embeddings_equal_length_one_segments(targets):
    encoder = SpatialEncoder(CONFIG).eval()
    image = torch.randn(1, 1, H, W)
    with torch.no_grad():
        z = PositionModel(encoder, targets)(image)[1]
        segments, _ = segment_embeddings(encoder(image), encoder.projection, 1, 1)
    assert torch.allclose(z, segments[:, :, 0], atol=2e-3)


def test_only_optimization_settings_can_change():
    assert parse_arguments(["--output", "x", "--set", "learning_rate=0.001"])[1].learning_rate == 0.001
    with pytest.raises(SystemExit):
        parse_arguments(["--output", "x", "--set", "cnn_channels=16"])


# ---------------------------------------------------------------- texts and splits


def test_split_isolation_includes_spacing_variants(targets):
    row = lambda i, split, text: dict(id=f"ArabicData2:P400:{i}", split=split, raw=text, text=text)
    jobs, excluded = select([
        row(1, "train", "بيت جميل"), row(2, "val", "بيتجميل"), row(3, "train", "كتاب"), row(4, "test", "كت اب"),
        row(5, "train", "قال له"), row(6, "train", "قالله"), row(7, "train", ""), row(8, "val", "من علم")], targets, None)
    assert {j["source"][-1] for j in jobs} == {"2", "5", "8"}
    assert {e["source"][-1]: e["rejected"] for e in excluded} == {
        "1": "text also in val", "3": "text also in test", "6": "duplicate text", "7": "empty transcript"}


def test_spacing_is_copied_without_touching_letters(tmp_path):
    path = tmp_path / "reference.json"
    path.write_text(json.dumps({"verses": [{"text_imlaei_simple": "أولئك على هدى من ربهم وأولئك هم المفلحون"}]}))
    spacing = QuranSpacing(path)
    assert spacing.restore("اولئكعلىهدىمنربهم") == ("اولئك على هدى من ربهم", 0)
    # A misspelled letter stays misspelled.
    assert spacing.restore("اولئكعلىهدىمنربهمواولئكهمالمفلحرن")[0] == "اولئك على هدى من ربهم واولئك هم المفلحرن"
    with pytest.raises(ValueError, match="uncertain"):  # an extra letter exactly at a boundary
        spacing.restore("اولئكعلىهدىمننربهمواولئكهم".replace("منن", "منس"))
    with pytest.raises(ValueError):
        spacing.restore("كلامليسمنالمصحفابدا")
    assert boundary_problem("علىهدى") and boundary_problem("اولئكعلىهدى") and not boundary_problem("على هدى")


# ---------------------------------------------------------------- files, training, evaluation


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A small dataset made by the real generate and verify commands."""
    pytest.importorskip("uharfbuzz")
    if not all((FONT_DIR / f).is_file() for f in FONT_NAMES[:2]):
        pytest.skip("run fetch_fonts.sh first")
    from . import generate, verify

    folder = tmp_path_factory.mktemp("synthetic")
    ids = json.loads(DEFAULT_SPLITS.read_text())["split_ids"]
    pick = lambda split, n: [i for i in ids[split] if i.startswith("ArabicData2")][:n]
    rows = [dict(id=i, text=t) for i, t in zip(pick("train", 4) + pick("val", 2), LINES)]
    (folder / "lines.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    data = folder / "data"
    command = ["--transcripts", str(folder / "lines.jsonl"), "--font-dir", str(FONT_DIR), "--spacing", "source",
               "--fonts", *FONT_NAMES[:2], "--output", str(data), "--workers", "2"]
    generate.main(command)
    with pytest.raises(SystemExit):
        generate.main(command)  # an existing dataset is never overwritten
    verify.main(["--data", str(data), "--font-dir", str(FONT_DIR), "--workers", "2"])
    return data


def test_generated_files_and_loader(built):
    rows = verified_rows(built)
    assert len(rows) == 12 and {r["split"] for r in rows} == {"train", "val"}
    assert len({r["split"] for r in rows if r["source"] == rows[0]["source"]}) == 1
    image, y, valid = SavedLines(built, rows)[0]
    assert image.shape == (1, 128, 1024) and y.shape == (512, 126) and valid.shape == (512,)
    assert torch.allclose(y.sum(1), valid.float(), atol=1e-5)


def test_verification_finds_and_removes_corruption(built, tmp_path):
    import shutil

    from . import verify

    broken = tmp_path / "data"
    shutil.copytree(built, broken)
    uids = [r["uid"] for r in verified_rows(broken)]
    path = broken / "masks" / f"{uids[0]}.png"
    mask = np.array(Image.open(path))
    mask[mask == 1] = 2
    Image.fromarray(mask).save(path)
    (broken / "targets" / f"{uids[1]}.npz").write_bytes(b"damaged")
    with pytest.raises(SystemExit):
        verify.main(["--data", str(broken), "--workers", "2"])
    with pytest.raises(ValueError, match="verif"):
        verified_rows(broken)
    verify.main(["--data", str(broken), "--workers", "2", "--reject"])
    assert [r["uid"] for r in verified_rows(broken)] == uids[2:]
    assert not path.exists() and uids[0] in (broken / "excluded.jsonl").read_text()


def test_loading_needs_no_rendering_packages(built):
    code = f"""
import sys
for name in ('uharfbuzz', 'freetype', 'fontTools', 'scripts.synthetic_ground_truth.render'):
    sys.modules[name] = None
from pathlib import Path
from scripts.synthetic_ground_truth.train import SavedLines, verified_rows
root = Path({str(built)!r})
assert len(SavedLines(root, verified_rows(root))[0]) == 3
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_training_checkpoint_resume_and_image_evaluation(built, tmp_path):
    from spatial_bpe.evaluate import encode_line, predicted_masks
    from spatial_bpe.matching import MatchSettings, match_lines

    from . import train

    out = tmp_path / "run"
    common = ["--data", str(built), "--output", str(out), "--device", "cpu", "--overfit", "2"]
    settings = ["num_workers=0", "batch_size=2"]
    first = train.main([*common, "--set", *settings, "epochs=2"])
    with pytest.raises(FileExistsError):
        train.main([*common, "--set", *settings, "epochs=2"])
    second = train.main([*common, "--resume", "--set", *settings, "epochs=3"])
    assert [r["epoch"] for r in second] == [0, 1, 2, 3] and second[:3] == first
    encoder, targets, saved = load_checkpoint(out / "checkpoint_latest.pt", text=True)
    assert saved["epoch"] == 3 and torch.equal(targets.codebook, FrozenBPETargets.load(TEXT).codebook)
    # The unchanged image-to-image path accepts the checkpoint. Images only, no text.
    settings = MatchSettings(segment_min=1, segment_max=4)
    lines = [encode_line(encoder, built / "images" / f"{r['uid']}.png", settings) for r in verified_rows(built)[:2]]
    match = match_lines(lines[0]["embeddings"], lines[1]["embeddings"], lines[0]["blank"], lines[1]["blank"], settings)
    assert [m.shape for m in predicted_masks(encoder, match, lines)] == [(1024,), (1024,)]


def test_two_processes_agree_with_one(built, tmp_path):
    """DDP with position weighting reproduces the single-process update."""
    arguments = ["--data", str(built), "--device", "cpu", "--overfit", "2"]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    base = dict(os.environ, OMP_NUM_THREADS="1")
    ranks = [dict(base, WORLD_SIZE="2", RANK=str(r), LOCAL_RANK=str(r), MASTER_ADDR="127.0.0.1", MASTER_PORT=port,
                  GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo") for r in range(2)]
    jobs = [subprocess.Popen([sys.executable, "-m", "scripts.synthetic_ground_truth.train", *arguments, "--output",
                              str(tmp_path / name), "--set", "epochs=1", "num_workers=0", f"batch_size={size}"],
                             cwd=ROOT, env=env) for name, env, size in (("one", base, 2), *(("two", e, 1) for e in ranks))]
    try:
        assert [j.wait(timeout=60) for j in jobs] == [0, 0, 0]
    finally:
        for j in jobs:
            j.kill()
    a, b = (load_checkpoint(tmp_path / name / "checkpoint_latest.pt")[2] for name in ("one", "two"))
    assert a["history"][1]["train"]["loss"] == pytest.approx(b["history"][1]["train"]["loss"], rel=1e-4)
    assert all(torch.allclose(a["model"][k], b["model"][k], atol=1e-4) for k in a["model"])
    assert F.mse_loss(a["model"]["projection.weight"], b["model"]["projection.weight"]) < 1e-9
