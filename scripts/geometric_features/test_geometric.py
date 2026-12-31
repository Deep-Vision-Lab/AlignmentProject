"""python -m pytest -q scripts/geometric_features/test_geometric.py"""

import hashlib
import json
import os
import socket
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from scripts.synthetic_ground_truth.labels import CONFIG, DATA, GRID, ROOT, TEXT, ground_truth
from spatial_bpe.config import SpatialBPEConfig
from spatial_bpe.encoder import SpatialEncoder
from spatial_bpe.images import MEAN, STD
from spatial_bpe.text import FrozenBPETargets
from spatial_bpe.train import load_checkpoint, save_checkpoint

from dtw import soft_dtw

from . import data as data_module
from . import dtw_align, train, verify
from .features import CHANNELS, dequantize, extract, quantize
from .generate import build
from .features import GeometrySettings

GEOMETRY = SpatialBPEConfig(input_mode="geometry8")
torch.backends.mkldnn.enabled = False  # wrong CPU gradients in PyTorch 2.0, see train.py


def blank():
    return np.full((128, 1024), 255, np.uint8)


def maps_of(picture):
    maps = extract(picture)
    assert maps.shape == (8, 128, 1024) and np.isfinite(maps).all()
    assert maps[[0, 1, 4, 5, 6, 7]].min() >= 0 and np.abs(maps).max() <= 1
    return dict(zip(CHANNELS, maps))


def line(*segments, thickness=7):
    picture = blank()
    for a, b in segments:
        cv2.line(picture, a, b, 0, thickness)
    return picture


def peaks(heatmap):
    from scipy import ndimage

    labels, n = ndimage.label(heatmap > 0.9)
    return [(int(x), int(y)) for y, x in ndimage.center_of_mass(heatmap, labels, range(1, n + 1))]


@pytest.mark.parametrize("end,cos2,sin2", [((300, 64), 1, 0), ((100, 114), -1, 0), ((150, 114), 0, 1),
                                           ((50, 114), 0, -1)])
def test_orientation_of_straight_strokes(end, cos2, sin2):
    """Image axes, y down: the diagonal towards bottom-right is +45 degrees."""
    start = (100, 64)
    m = maps_of(line((start, end)))
    core = m["skeleton"] > 0
    assert np.median(m["orientation_cos2"][core]) == pytest.approx(cos2, abs=0.15)
    assert np.median(m["orientation_sin2"][core]) == pytest.approx(sin2, abs=0.15)
    assert np.median(m["curvature"][core]) < 0.15
    found = sorted(peaks(m["endpoints"]))
    assert len(found) == 2 and not peaks(m["junctions"])
    for (x, y), (ex, ey) in zip(found, sorted([start, end])):
        assert abs(x - ex) <= 6 and abs(y - ey) <= 6


def test_orientation_does_not_depend_on_stroke_direction():
    a = line(((100, 30), (260, 100)))
    b = line(((260, 100), (100, 30)))
    for name in ("orientation_cos2", "orientation_sin2"):
        np.testing.assert_allclose(maps_of(a)[name], maps_of(b)[name], atol=1e-5)


def test_curves_dots_and_junctions():
    picture = blank()
    cv2.ellipse(picture, (200, 64), (40, 40), 0, 0, 180, 0, 6)
    curved = maps_of(picture)
    straight = maps_of(line(((100, 64), (300, 64))))
    assert curved["curvature"].max() > 0.15 > straight["curvature"].max()

    picture = line(((100, 80), (300, 80)))
    cv2.circle(picture, (200, 30), 5, 0, -1)     # above
    cv2.circle(picture, (240, 110), 5, 0, -1)    # below
    picture[20:22, 500:502] = 0                  # 2x2 mark: plain thinning would erase it
    m = maps_of(picture)
    for x, y in ((200, 30), (240, 110), (501, 21)):
        assert m["components"][y - 1 : y + 1, x - 1 : x + 1].any(), "small component missing"
        assert m["skeleton"][y - 6 : y + 7, x - 6 : x + 7].any(), "small component lost by thinning"
    assert not m["components"][80, 100:301].any()
    assert len(peaks(m["endpoints"])) == 2  # dots have no stroke ends

    cross = maps_of(line(((100, 64), (300, 64)), ((200, 14), (200, 114))))
    assert len(peaks(cross["junctions"])) == 1
    x, y = peaks(cross["junctions"])[0]
    assert abs(x - 200) <= 3 and abs(y - 64) <= 3 and len(peaks(cross["endpoints"])) == 4


def test_blank_noise_polarity_and_bad_inputs():
    assert not extract(blank()).any()
    assert not extract(np.full((128, 1024), 140, np.uint8)).any()
    picture = line(((100, 64), (300, 64)))
    np.testing.assert_array_equal(extract(picture), extract(255 - picture))
    grey = (picture * 0.5 + 90).astype(np.uint8)  # dark ink on grey paper
    assert np.abs(extract(grey)[0] - extract(picture)[0]).mean() < 0.001
    for bad in (picture.astype(np.float32), np.stack([picture] * 3, -1)):
        with pytest.raises(ValueError):
            extract(bad)
    np.testing.assert_allclose(dequantize(quantize(extract(picture))), extract(picture), atol=0.5 / 127 + 1e-6)


def test_maps_keep_the_grid_and_the_right_to_left_token_targets():
    picture = blank()
    owner = np.zeros_like(picture)
    for k, x in ((1, 900), (2, 100)):  # token 1 is the RIGHT stroke
        cv2.line(picture, (x, 30), (x, 100), 0, 7)
        cv2.line(owner, (x, 30), (x, 100), k, 7)
    gt = ground_truth(picture, owner, [3, 4])
    skeleton = extract(picture)[0]
    positions = skeleton.reshape(128, 512, 2).any((0, 2))[::-1]  # reading order
    for row, x in ((3, 900), (4, 100)):
        where = np.nonzero(gt["column_vocab"][:, row] > 0)[0]
        assert positions[where].any() and abs((511 - where.mean()) * 2 - x) < 4
    assert np.nonzero(gt["column_vocab"][:, 3])[0].max() < np.nonzero(gt["column_vocab"][:, 4])[0].min()
    for k in range(63):  # reading-order window k covers reading positions 8k..8k+15
        assert gt["window_mass"][k] == gt["column_mass"][8 * k : 8 * k + 16].sum()


def test_eight_channel_encoder_dimensions_and_shared_initialization():
    gray, geometry = train.build_encoder(CONFIG), train.build_encoder(GEOMETRY)
    reference = gray.state_dict()
    torch.manual_seed(CONFIG.seed)
    original = SpatialEncoder(CONFIG).state_dict()
    assert all(torch.equal(reference[k], original[k]) for k in original)  # G0 is the unchanged E0
    for key, value in geometry.state_dict().items():
        if key == "cnn.layers.0.weight":
            assert value.shape == (8, 8, 3, 3)
        else:
            assert torch.equal(value, reference[key]), key
    contextual, s = geometry(torch.rand(2, 8, 128, 1024), return_stages=True)
    assert [tuple(s[k].shape) for k in ("windows", "cnn", "spatial", "transformer_input")] == [
        (2, 63, 8, 128, 32), (2, 63, 8, 64, 16), (2, 8, 64, 512), (2, 512, 512)]
    assert contextual.shape == (2, 512, 512) and geometry.projection(contextual).shape == (2, 512, 128)
    assert sum(p.numel() for p in geometry.parameters()) == sum(p.numel() for p in gray.parameters()) + 7 * 72
    with pytest.raises(ValueError):
        geometry(torch.rand(1, 1, 128, 1024))
    assert gray(torch.rand(1, 1, 128, 1024)).shape == (1, 512, 512)


def test_overlapping_windows_merge_back_the_line():
    geometry = train.build_encoder(GEOMETRY)
    features = torch.arange(512.0).view(1, 1, 1, 512)  # value = global position
    per_window = torch.stack([features[..., i] for i in GRID.index], 1)
    assert torch.allclose(geometry.reconcile(per_window.expand(1, 63, 8, 64, 16))[0, 0, 0], torch.arange(512.0))


def test_soft_dtw_matches_dtw_py_and_has_the_right_gradient():
    torch.manual_seed(0)
    costs = torch.rand(1, 12, 4, dtype=torch.float64) * 3
    for gamma, prior in ((0.05, 0.15), (1.0, 0.0)):
        total = dtw_align.soft_dtw_totals(costs, [12], [4], gamma, prior)
        theirs = soft_dtw(costs[0].float(), gamma, 0.0, 0.30, prior) * 16
        assert float(total) == pytest.approx(float(theirs), rel=1e-4)
    padded = torch.zeros(2, 12, 4, dtype=torch.float64)
    padded[0], padded[1, :7, :3] = costs[0], costs[0, :7, :3]
    padded.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda c: dtw_align.soft_dtw_totals(c, [12, 7], [4, 3], 0.5, 0.15), padded)
    dtw_align.soft_dtw_totals(padded, [12, 7], [4, 3], 0.5, 0.15).sum().backward()
    occupancy = padded.grad[0]
    torch.testing.assert_close(occupancy.sum(1), torch.ones(12, dtype=torch.float64))  # one token per position
    assert not padded.grad[1, 7:].any() and not padded.grad[1, :, 3:].any()
    with pytest.raises(ValueError):
        dtw_align.soft_dtw_totals(costs, [3], [4], 0.05, 0.0)


def test_viterbi_is_monotonic_and_allows_long_tokens():
    costs = np.ones((10, 3))
    costs[:6, 0] = costs[6:7, 1] = costs[7:, 2] = 0
    assert dtw_align.viterbi(costs).tolist() == [0] * 6 + [1] + [2] * 3


def test_dtw_objective_ignores_blank_positions_and_position_targets():
    torch.manual_seed(1)
    cosine = (torch.rand(2, 512, 126) - 0.5).requires_grad_()
    valid = torch.zeros(2, 512, dtype=torch.bool)
    valid[:, 100:200] = True
    rows = torch.tensor([[3, 9, 4], [5, 5, 0]])
    batch = dict(column_valid=valid, rows=rows, tokens=torch.tensor([3, 2]))  # no target tensor at all
    total, used, skipped = train.objective_sum("dtw", cosine, batch, CONFIG, train.DTW)
    total.backward()
    assert used == 200 and skipped == 0 and torch.isfinite(total)
    assert not cosine.grad[~valid].any() and cosine.grad[valid].abs().sum() > 0


@pytest.mark.parametrize("name", list(train.EXPERIMENTS))
def test_finite_gradients_reach_cnn_transformer_and_projection(name):
    mode, objective = train.EXPERIMENTS[name]
    config = CONFIG if mode == "grayscale" else GEOMETRY
    model = train.PositionModel(train.build_encoder(config), FrozenBPETargets.load(TEXT))
    valid = torch.zeros(1, 512, dtype=torch.bool)
    valid[:, 50:150] = True
    y = torch.zeros(1, 512, 126)
    y[0, 50:150, 5] = 0.25
    y[0, 50:150, 9] = 0.75  # fractional targets
    batch = dict(column_vocab=y, column_valid=valid, rows=torch.tensor([[5, 9]]), tokens=torch.tensor([2]))
    cosine, _ = model(torch.rand(1, config.input_channels, 128, 1024))
    total, used, _ = train.objective_sum(objective, cosine, batch, config, train.DTW)
    (total / used).backward()
    assert torch.isfinite(total)
    for part in (model.encoder.cnn, model.encoder.transformer, model.encoder.projection):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                   for p in part.parameters())


def test_checkpoint_round_trip_keeps_the_input_mode(tmp_path):
    encoder, targets = train.build_encoder(GEOMETRY), FrozenBPETargets.load(TEXT)
    save_checkpoint(tmp_path / "c.pt", encoder, targets, None, 1, 0.0, [], "s.json")
    loaded, _, _ = load_checkpoint(tmp_path / "c.pt")
    assert loaded.config.input_mode == "geometry8" and torch.equal(loaded.cnn.layers[0].weight,
                                                                  encoder.cnn.layers[0].weight)


# ---------------------------------------------------------------- real files and processes


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Four real synthetic lines with freshly built features."""
    if not (DATA / "qa_report.json").is_file():
        pytest.skip("synthetic dataset not available")
    folder = tmp_path_factory.mktemp("small")
    all_rows = [json.loads(x) for x in (DATA / "manifest.jsonl").read_text().splitlines()]
    rows = [r for s in ("train", "val") for r in [r for r in all_rows if r["split"] == s][:4]]
    (folder / "data").mkdir()
    for sub in ("images", "masks", "targets"):
        os.symlink(DATA / sub, folder / "data" / sub)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (folder / "data" / "manifest.jsonl").write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    meta = json.loads((DATA / "dataset.json").read_text())
    (folder / "data" / "dataset.json").write_text(json.dumps(meta))
    (folder / "data" / "qa_report.json").write_text(json.dumps(dict(status="passed", manifest_sha256=digest)))
    (folder / "features" / "features").mkdir(parents=True)
    for r in rows:
        build((DATA / "images" / f"{r['uid']}.png", folder / "features" / "features" / f"{r['uid']}.npz",
               GeometrySettings()))
    (folder / "features" / "qa_report.json").write_text(
        json.dumps(dict(status="passed", source_manifest_sha256=digest)))
    return folder, rows


def test_loader_returns_both_input_modes(small):
    folder, rows = small
    for mode, channels in (("grayscale", 1), ("geometry8", 8)):
        item = data_module.Lines(folder / "data", folder / "features", rows, mode)[0]
        assert item["image"].shape == (channels, 128, 1024) and item["column_vocab"].shape == (512, 126)
    gray = np.array(Image.open(DATA / "images" / f"{rows[0]['uid']}.png"), np.float32)
    first = data_module.Lines(folder / "data", folder / "features", rows, "grayscale")[0]["image"][0]
    np.testing.assert_allclose(first.numpy(), (gray / 255 - MEAN) / STD, atol=1e-6)


def test_verification_rejects_mirrored_and_shifted_maps(small, tmp_path):
    folder, rows = small
    (tmp_path / "features").mkdir()
    for row in rows[:2]:
        uid = row["uid"]
        with np.load(folder / "features" / "features" / f"{uid}.npz") as file:
            stored, digest, info = file["geometry"], str(file["source_sha256"]), json.loads(str(file["info"]))
        record = dict(info, source_sha256=digest)
        job = (folder / "data", tmp_path, row, record, False)
        for moved, expected in ((stored, True), (stored[..., ::-1], False), (np.roll(stored, 40, -1), False)):
            np.savez(tmp_path / "features" / f"{uid}.npz", geometry=np.ascontiguousarray(moved), source_sha256=digest)
            _, checks, _ = verify.check(job)
            assert all(checks.values()) == expected, checks


def arguments(folder, name, output):
    return ["--experiment", name, "--data", str(folder / "data"), "--features", str(folder / "features"),
            "--output", str(output), "--device", "cpu", "--overfit", "2"]


@pytest.mark.parametrize("name", ["G2_geometry8_ce", "G1_gray_dtw"])
def test_training_and_resume(small, tmp_path, name):
    folder, _ = small
    common = arguments(folder, name, tmp_path)
    settings = ["num_workers=0", "batch_size=2"]
    first = train.main([*common, "--set", *settings, "epochs=1"])
    with pytest.raises(FileExistsError):
        train.main([*common, "--set", *settings, "epochs=1"])
    second = train.main([*common, "--resume", "--set", *settings, "epochs=2"])
    assert [r["epoch"] for r in second] == [0, 1, 2] and second[:2] == first
    assert second[-1]["val"]["localization_accuracy"] is not None and second[-1]["channels"]["input"]


def test_cpu_gradients_are_repeatable():
    encoder, image = train.build_encoder(CONFIG), torch.randn(1, 1, 128, 1024)
    seen = []
    for _ in range(3):
        encoder.zero_grad()
        encoder(image).square().mean().backward()
        seen.append(encoder.cnn.layers[0].weight.grad.clone())
    assert torch.allclose(seen[0], seen[1]) and torch.allclose(seen[0], seen[2])


@pytest.mark.parametrize("name", ["G3_geometry8_dtw", "G0_gray_ce"])
def test_two_processes_agree_with_one(small, tmp_path, name):
    folder, _ = small
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    base = dict(os.environ, OMP_NUM_THREADS="1")
    ranks = [dict(base, WORLD_SIZE="2", RANK=str(r), LOCAL_RANK=str(r), MASTER_ADDR="127.0.0.1", MASTER_PORT=port,
                  GLOO_SOCKET_IFNAME="lo") for r in range(2)]
    jobs = [subprocess.Popen([sys.executable, "-m", "scripts.geometric_features.train",
                              *arguments(folder, name, tmp_path / out), "--set", "epochs=1", "num_workers=0",
                              f"batch_size={size}"], cwd=ROOT, env=env)
            for out, env, size in (("one", base, 2), *(("two", e, 1) for e in ranks))]
    try:
        assert [j.wait(timeout=600) for j in jobs] == [0, 0, 0]
    finally:
        for j in jobs:
            j.kill()
    a, b = (load_checkpoint(tmp_path / out / "checkpoint_latest.pt")[2] for out in ("one", "two"))
    assert a["history"][1]["train"]["loss"] == pytest.approx(b["history"][1]["train"]["loss"], rel=1e-3)
    assert all(torch.allclose(a["model"][k], b["model"][k], atol=1e-3) for k in a["model"])
