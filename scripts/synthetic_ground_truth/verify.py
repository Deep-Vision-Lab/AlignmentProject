"""Verify every stored example. Optionally repeat shaping with the original local fonts."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spatial_bpe.data import DEFAULT_SPLITS
from spatial_bpe.text import FrozenBPETargets

from .labels import DATA, TEXT, H, W, fingerprint, ground_truth


def require(ok, name):
    if not ok:
        raise ValueError(name)


def init(font_paths):
    global book, fonts
    book = FrozenBPETargets.load(TEXT)
    fonts = []
    if font_paths:
        from .render import Renderer

        fonts = [Renderer(p) for p in font_paths]


def check(job):
    root, r = job
    uid = r["uid"]
    e = book.encode(r["text"])
    require(
        e["ids"]
        and not e["unknown"]
        and all(r[k] == json.loads(json.dumps(e[k])) for k in ("text", "offsets", "ids", "tokens"))
        and r["rows"] == [book.token_to_row[k] for k in e["ids"]],
        uid + " token mismatch",
    )
    require("".join(e["tokens"]) == r["text"].replace(" ", ""), uid + " failed text round trip")
    pictures = []
    digest = hashlib.sha256()
    for sub in ("images", "masks"):
        path = root / sub / (uid + ".png")
        digest.update(path.read_bytes())
        with Image.open(path) as im:
            require(im.mode == "L" and im.size == (W, H), uid + " bad image")
            pictures.append(np.array(im))
    gray, mask = pictures
    n = len(e["ids"])
    require(
        gray.min() < 100
        and np.array_equal(gray < 255, mask != 0)
        and ((mask <= n) | (mask == 255)).all(),
        uid + " ink or mask",
    )
    end = len(r["text"])
    for gid, a, b, k, l, t, x, y in r["glyphs"]:
        require(gid > 0 and 0 <= a < b <= end and 0 <= l < x <= W and 0 <= t < y <= H, uid + " glyph")
        end = b
        owners = [j + 1 for j, (s, v) in enumerate(e["offsets"]) if s < b and a < v]
        require(owners and k == (owners[0] if len(owners) == 1 else 255), uid + " owner")
    covered = {i for _, a, b, *_ in r["glyphs"] for i in range(a, b)}
    require(all(c == " " or i in covered for i, c in enumerate(r["text"])), uid + " missing character")
    if fonts:
        g, m, details = fonts[r["font"]].render(r["text"], e["offsets"])
        require(
            np.array_equal(gray, g) and np.array_equal(mask, m) and details == r["glyphs"],
            uid + " differs from fresh rendering",
        )
    expected = ground_truth(gray, mask, r["rows"])
    target_path = root / "targets" / (uid + ".npz")
    digest.update(target_path.read_bytes())
    with np.load(target_path, allow_pickle=False) as labels:
        require(set(labels.files) == set(expected), uid + " label keys")
        for key, value in expected.items():
            require(np.array_equal(labels[key], value), uid + " " + key)
    for prefix in ("window", "column"):
        valid = expected[prefix + "_mass"] > 0
        require(valid.any() and np.allclose(expected[prefix + "_vocab"].sum(1), valid), uid + " row sums")
    ink = np.where(mask == 255, 0, 255 - gray).sum(0).astype(np.int64)
    require(
        np.array_equal(ink.reshape(512, 2).sum(1)[::-1], expected["column_mass"])
        and np.array_equal(np.convolve(ink, np.ones(32), "valid")[::16][::-1], expected["window_mass"]),
        uid + " RTL coordinates",
    )
    return (
        digest.hexdigest(),
        len(r["glyphs"]),
        int((mask == 255).sum()),
        int((mask != 0).sum()),
        int(valid.sum()),
    )


def proof(root, records, meta):
    chosen = {}
    for r in records:
        if r["font"] == 0:
            chosen.setdefault(r["source"].split(":")[1], []).append(r)
    rendered = {(r["source"], r["font"]): r["uid"] for r in records}
    entries = []
    for name, group in sorted(chosen.items()):
        src = group[len(group) // 2]["source"]
        for j, style in enumerate(meta["fonts"]):
            if (src, j) in rendered:
                entries.append((name, style["name"], rendered[src, j]))
    sheet = Image.new("L", (W + 32, len(entries) * 168), 255)
    draw = ImageDraw.Draw(sheet)
    for i, (name, font, uid) in enumerate(entries):
        draw.text(
            (24, i * 168 + 6), f"{name}   /   {font}   /   {uid}", fill=75, font=ImageFont.load_default()
        )
        with Image.open(root / "images" / (uid + ".png")) as im:
            sheet.paste(im, (16, i * 168 + 26))
        draw.line((16, i * 168 + 163, W + 16, i * 168 + 163), fill=215)
    sheet.save(root / "preview.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--fonts", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    root = args.data
    report = root / "qa_report.json"
    report.unlink(missing_ok=True)
    meta = json.loads((root / "dataset.json").read_text())
    require(
        meta["format"] == "spatial_e0_v1" and meta["text_sha256"] == fingerprint(),
        "wrong tokenizer or dataset",
    )
    if args.fonts:
        require(
            [hashlib.sha256(f.read_bytes()).hexdigest() for f in args.fonts]
            == [f["sha256"] for f in meta["fonts"]],
            "wrong fonts or font order",
        )
    train = set(json.loads(DEFAULT_SPLITS.read_text())["split_ids"]["train"])
    manifest = (root / "manifest.jsonl").read_bytes()
    rows = [json.loads(line) for line in manifest.splitlines()]
    uids = {r["uid"] for r in rows}
    require(len(rows) == len(uids) == meta["count"] > 0, "count or duplicate")
    require(
        all(r["source"] in train and 0 <= r["font"] < len(meta["fonts"]) for r in rows), "source or font"
    )
    require(len({(r["source"], r["font"]) for r in rows}) == len(rows), "duplicate source and font")
    for folder, ext in [("images", ".png"), ("masks", ".png"), ("targets", ".npz")]:
        require(
            {f.name for f in (root / folder).iterdir()} == {i + ext for i in uids}, folder + " file list"
        )
    digest = hashlib.sha256(manifest)
    totals = np.zeros(4, dtype=np.int64)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.fonts,)) as pool:
        for i, (sha, *counts) in enumerate(pool.map(check, ((root, r) for r in rows), chunksize=16), 1):
            digest.update(sha.encode())
            totals += counts
            if i % 1000 == 0:
                print(i, flush=True)
    proof(root, rows, meta)
    qa = {
        "status": "passed",
        "examples": len(rows),
        "sources": len({r["source"] for r in rows}),
        "per_book": Counter(r["source"].split(":")[1] for r in rows),
        "per_font": Counter(meta["fonts"][r["font"]]["name"] for r in rows),
        "nonempty_glyphs": int(totals[0]),
        "ambiguous_pixels": int(totals[1]),
        "ink_pixels": int(totals[2]),
        "labeled_columns": int(totals[3]),
        "rerendered": bool(args.fonts),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "dataset_sha256": digest.hexdigest(),
    }
    report.write_text(json.dumps(qa, indent=2))
    print(qa)


if __name__ == "__main__":
    main()
