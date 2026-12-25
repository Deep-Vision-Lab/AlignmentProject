"""Verify EVERY stored example. With the original fonts, also re-render and compare exactly.

    python -m scripts.synthetic_ground_truth.verify --font-dir DataSet/synthetic_fonts --workers 6

Each check has a name; qa_report.json lists how many samples each one covered and failed.
`--reject` removes failing samples and records them in excluded.jsonl.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from spatial_bpe.data import DEFAULT_SPLITS
from spatial_bpe.encoder import SpatialEncoder, columns, extract_windows
from spatial_bpe.text import FrozenBPETargets

from .labels import AMBIGUOUS, CONFIG, DATA, FORMAT, GRID, SPLITS, TEXT, H, W, dump, fingerprint, ground_truth

FILES = (("images", ".png"), ("masks", ".png"), ("targets", ".npz"))


def init(font_paths):
    global book, fonts
    torch.set_num_threads(1)
    book = FrozenBPETargets.load(TEXT)
    fonts = []
    if font_paths:
        from .render import Renderer

        fonts = [Renderer(p) for p in font_paths]


def word_order(text, offsets, mask):
    """Words must run right to left: mean ink x decreases from each word to the next."""
    word = np.cumsum([c == " " for c in text])
    means = defaultdict(list)
    for k, (start, _) in enumerate(offsets, 1):
        x = np.nonzero(mask == k)[1]
        means[word[start]].append((x.sum(), len(x)))
    centers = [sum(a for a, _ in v) / n for _, v in sorted(means.items()) if (n := sum(b for _, b in v))]
    return all(a > b for a, b in zip(centers, centers[1:]))


def check(job):
    """(uid, digest, {check: passed}, counts). Any exception fails the check that was running."""
    root, r = job
    uid, checks, counts, digest = r["uid"], {}, Counter(images=1), hashlib.sha256()
    stage = "files_load"
    try:
        pictures = []
        for sub, extension in FILES:
            digest.update((root / sub / (uid + extension)).read_bytes())
        for sub in ("images", "masks"):
            with Image.open(root / sub / (uid + ".png")) as im:
                im.load()
                assert im.mode == "L" and im.size == (W, H)
                pictures.append(np.array(im))
        gray, mask = pictures
        with np.load(root / "targets" / (uid + ".npz"), allow_pickle=False) as file:
            labels = {k: file[k] for k in file.files}
        checks[stage] = True

        stage = "tokens_match_tokenizer"
        e = json.loads(json.dumps(book.encode(r["text"])))
        n, end = len(e["ids"]), len(r["text"])
        checks[stage] = (all(r[k] == e[k] for k in ("text", "offsets", "ids", "tokens"))
                         and r["rows"] == [book.token_to_row[k] for k in e["ids"]]
                         and r["occurrences"] == list(range(1, n + 1))
                         and "".join(e["tokens"]) == r["text"].replace(" ", ""))
        counts["unknown_tokens"] = len(e["unknown"])
        checks["no_unknown_tokens"] = n > 0 and not e["unknown"]
        checks["no_replacement_characters"] = "\N{REPLACEMENT CHARACTER}" not in r["text"] + r["source_text"]
        checks["letters_unchanged"] = r["text"].replace(" ", "") == r["source_text"].replace(" ", "")

        stage = "image_has_ink"
        ink = gray < 255
        checks[stage] = bool(gray.min() < 100 and 0.005 < ink.mean() < 0.6)
        checks["not_clipped"] = not (ink[0].any() or ink[-1].any() or ink[:, 0].any() or ink[:, -1].any())
        checks["mask_matches_ink"] = bool(np.array_equal(ink, mask != 0) and ((mask <= n) | (mask == AMBIGUOUS)).all())

        stage = "no_missing_glyphs"
        counts["missing_glyphs"] = sum(g[0] <= 0 for g in r["glyphs"])
        checks[stage] = counts["missing_glyphs"] == 0
        checks["coordinates_inside"] = all(0 <= g[4] < g[6] <= W and 0 <= g[5] < g[7] <= H for g in r["glyphs"]) and (
            len(r["boxes"]) == n and all(0 <= b[0] < b[2] <= W and 0 <= b[1] < b[3] <= H for b in r["boxes"]))
        covered = {i for g in r["glyphs"] for i in range(g[1], g[2])}
        checks["clusters_cover_text"] = all(0 <= g[1] < g[2] <= end for g in r["glyphs"]) and all(
            c == " " or i in covered for i, c in enumerate(r["text"]))
        order = [g[1] for g in r["glyphs"]]
        checks["right_to_left"] = order == sorted(order, reverse=True) and word_order(r["text"], e["offsets"], mask)
        owners = [[j for j, (s, v) in enumerate(e["offsets"], 1) if s < g[2] and g[1] < v] for g in r["glyphs"]]
        checks["glyph_ownership"] = all(o and g[3] == (o[0] if len(o) == 1 else AMBIGUOUS)
                                        for g, o in zip(r["glyphs"], owners))
        # A token's pixels lie only where one of its own glyphs was drawn.
        inside = True
        for k in range(1, n + 1):
            allowed = np.zeros((H, W), bool)
            for g in r["glyphs"]:
                if g[3] == k:
                    allowed[g[5] : g[7], g[4] : g[6]] = True
            inside &= not (allowed[mask == k] == 0).any()
        checks["mask_inside_own_glyphs"] = bool(inside)

        stage = "targets_match_pixels"
        expected = ground_truth(gray, mask, r["rows"])
        checks[stage] = set(labels) == set(expected) and all(np.array_equal(labels[k], v) for k, v in expected.items())
        ok = True
        for prefix, length in (("column", GRID.length), ("window", len(GRID.starts))):
            valid = labels[prefix + "_valid"]
            for kind in ("occ", "vocab"):
                total = labels[f"{prefix}_{kind}"].sum(1)
                ok &= valid.shape == (length,) and bool(valid.any())
                ok &= bool(np.allclose(total[valid], 1, atol=1e-5)) and not total[~valid].any()
        checks["targets_sum_to_one"] = bool(ok)
        # Independent recomputation through the encoder's own window extraction and reading order.
        reliable = np.where((mask > 0) & (mask < AMBIGUOUS), 255 - gray.astype(np.int64), 0)
        windows = extract_windows(torch.from_numpy(reliable)[None, None], CONFIG.window_width, CONFIG.window_stride)
        checks["window_coordinates"] = np.array_equal(windows[0].sum((1, 2, 3)).numpy()[::-1], labels["window_mass"])
        by_column = reliable.sum(0)
        checks["position_coordinates"] = all(
            by_column[2 * g : 2 * g + 2].sum() == labels["column_mass"][GRID.length - 1 - g] for g in range(GRID.length))
        blank = ~ink.reshape(H, GRID.length, GRID.stride).any((0, 2))[::-1]
        checks["blank_excluded"] = not (labels["column_valid"] & blank).any()

        if fonts:
            stage = "rerender_identical"
            again = fonts[r["font"]].render(r["text"], e["offsets"])  # also repeats .notdef and joining checks
            checks[stage] = (np.array_equal(gray, again["gray"]) and np.array_equal(mask, again["owner"])
                             and again["glyphs"] == r["glyphs"] and again["boxes"] == r["boxes"])
        counts.update(glyphs=len(r["glyphs"]), tokens=n, ink_pixels=int(ink.sum()),
                      ambiguous_pixels=int((mask == AMBIGUOUS).sum()), positions=GRID.length,
                      supervised_positions=int(labels["column_valid"].sum()), blank_positions=int(blank.sum()),
                      ambiguous_only_positions=int((~blank & ~labels["column_valid"]).sum()),
                      multi_token_positions=int(((labels["column_occ"] > 0).sum(1) > 1).sum()),
                      windows=len(GRID.starts), supervised_windows=int(labels["window_valid"].sum()),
                      multi_token_windows=int(((labels["window_occ"] > 0).sum(1) > 1).sum()),
                      tokens_without_position=int((labels["column_occ"].max(0) == 0).sum()))
    except Exception as error:  # a broken sample must be reported, not stop the audit
        checks[stage] = False
        checks[f"error: {type(error).__name__}: {error}"] = False
    return uid, digest.hexdigest(), checks, counts


def encoder_coordinates():
    """Move one dark bar over the page and see which feature position of the REAL encoder reacts."""
    encoder = SpatialEncoder(CONFIG).eval()
    with torch.no_grad():
        def features(image):
            windows = extract_windows(image, CONFIG.window_width, CONFIG.window_stride)
            maps = encoder.cnn(windows.flatten(0, 1)).unflatten(0, windows.shape[:2])
            return encoder.to_reading_order(columns(encoder.reconcile(maps)))

        empty = features(torch.zeros(1, 1, H, W))
        assert empty.shape == (1, GRID.length, GRID.feature_dim)
        for g in (0, 1, 7, 8, 200, 255, 256, 400, 510, 511):
            bar = torch.zeros(1, 1, H, W)
            bar[..., 2 * g : 2 * g + 2] = 5.0
            change = (features(bar) - empty).abs().sum(-1)[0]
            reacting = set(torch.nonzero(change).flatten().tolist())
            # Kernel 3: the owning position and at most its two neighbours.
            if not GRID.length - 1 - g in reacting <= {GRID.length - 2 - g, GRID.length - 1 - g, GRID.length - g}:
                return False
    return True


def split_problems(rows):
    ids = json.loads(DEFAULT_SPLITS.read_text(encoding="utf8"))["split_ids"]
    membership = {i: split for split, group in ids.items() for i in group}
    where = defaultdict(set)
    for r in rows:
        where[r["text"].replace(" ", "")].add(r["split"])
    return dict(split_matches_source=sum(membership.get(r["source"]) != r["split"] or r["split"] not in SPLITS for r in rows),
                no_text_in_two_splits=sum(len(s) > 1 for s in where.values()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--font-dir", type=Path, help="re-render every sample with the fonts in this directory")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reject", action="store_true", help="remove failing samples from the dataset")
    args = p.parse_args(argv)
    root = args.data
    (root / "qa_report.json").unlink(missing_ok=True)
    meta = json.loads((root / "dataset.json").read_text(encoding="utf8"))
    if meta["format"] != FORMAT or meta["text_sha256"] != fingerprint():
        raise SystemExit("Dataset format or tokenizer does not match this code")
    paths = [args.font_dir / f["name"] for f in meta["fonts"]] if args.font_dir else None
    if paths and [hashlib.sha256(f.read_bytes()).hexdigest() for f in paths] != [f["sha256"] for f in meta["fonts"]]:
        raise SystemExit("Fonts differ from the ones that built this dataset")
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf8").splitlines()]
    digest, totals, failed = hashlib.sha256(), Counter(), {}
    covered, failures = Counter(), Counter()
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(paths,)) as pool:
        for number, (uid, sha, checks, counts) in enumerate(pool.map(check, ((root, r) for r in rows), chunksize=16), 1):
            bad = [name for name, ok in checks.items() if not ok]
            covered.update(checks.keys())
            failures.update(bad)
            if bad:
                failed[uid] = bad
            else:
                digest.update(sha.encode())
            totals.update(counts)  # keeps explicit zeros, unlike +=
            if number % 2000 == 0:
                print(f"{number}/{len(rows)}", flush=True)
    if failed and args.reject:
        with (root / "excluded.jsonl").open("a", encoding="utf8") as handle:
            for r in rows:
                if r["uid"] in failed:
                    handle.write(dump({**{k: r[k] for k in ("uid", "source", "split", "font_name")},
                                       "rejected": failed[r["uid"]]}) + "\n")
                    for sub, extension in FILES:
                        (root / sub / (r["uid"] + extension)).unlink(missing_ok=True)
        rows = [r for r in rows if r["uid"] not in failed]
        (root / "manifest.jsonl").write_text("".join(dump(r) + "\n" for r in rows), encoding="utf8")
        meta["count"] = len(rows)
        (root / "dataset.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    uids = {r["uid"] for r in rows}
    globals_ = dict(encoder_coordinates=encoder_coordinates(), **{k: v == 0 for k, v in split_problems(rows).items()},
                    unique_uids=len(uids) == len(rows) == meta["count"] > 0,
                    unique_source_and_font=len({(r["source"], r["font"]) for r in rows}) == len(rows),
                    files_match_manifest=all({f.name for f in (root / sub).iterdir()} == {u + x for u in uids}
                                             for sub, x in FILES))
    passed = all(globals_.values()) and (not failed or args.reject)
    share = lambda a, b: round(100 * totals[a] / max(1, totals[b]), 3)
    report = dict(
        status="passed" if passed else "failed", rerendered=bool(paths), examples=len(rows),
        source_lines=len({r["source"] for r in rows}), dataset_checks=globals_,
        sample_checks={name: dict(samples=covered[name], failed=failures[name]) for name in covered},
        rejected_now=len(failed) if args.reject else 0, failed_samples=dict(list(failed.items())[:50]),
        per_split=Counter(r["split"] for r in rows), per_book=Counter(f"{r['split']}/{r['book']}" for r in rows),
        per_font=Counter(r["font_name"] for r in rows), totals=totals,
        percent=dict(ambiguous_pixels=share("ambiguous_pixels", "ink_pixels"),
                     supervised_positions=share("supervised_positions", "positions"),
                     blank_positions=share("blank_positions", "positions"),
                     ambiguous_only_positions=share("ambiguous_only_positions", "positions"),
                     multi_token_positions=share("multi_token_positions", "supervised_positions"),
                     supervised_windows=share("supervised_windows", "windows"),
                     multi_token_windows=share("multi_token_windows", "supervised_windows")),
        manifest_sha256=hashlib.sha256((root / "manifest.jsonl").read_bytes()).hexdigest(),
        files_sha256=digest.hexdigest())
    (root / "qa_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not passed:
        raise SystemExit("VERIFICATION FAILED")


if __name__ == "__main__":
    main()
