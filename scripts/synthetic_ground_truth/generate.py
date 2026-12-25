"""Build an immutable disk dataset, in a separate process before training.

    python -m scripts.synthetic_ground_truth.generate --workers 6
"""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from spatial_bpe.data import DEFAULT_SPLITS, load_split_records, transcript
from spatial_bpe.text import FrozenBPETargets, normalize_text

from .labels import DATA, FORMAT, ROOT, SPLITS, TEXT, dump, fingerprint, ground_truth
from .render import Renderer
from .spacing import QURAN_BOOKS, REFERENCE, QuranSpacing, boundary_problem

FONT_NAMES = ("Amiri-Regular.ttf", "ScheherazadeNew-Regular.ttf", "Lateef-Regular.ttf",
              "NotoNaskhArabic-Regular.ttf", "NotoKufiArabic-Bold.ttf")
FONT_FAILURE_LIMIT = 0.05


def letters(text):
    """Identity of a text for duplicate and leakage checks: spacing variants are the same text."""
    return text.replace(" ", "")


def book_of(identity):
    return identity.rsplit(":", 1)[0]


def load_sources(args):
    """([dict(id, split, raw, text)], saved IDs that were not supplied, counted by split and book)."""
    ids = json.loads(DEFAULT_SPLITS.read_text(encoding="utf8"))["split_ids"]
    membership = {i: split for split, group in ids.items() for i in group}
    if args.transcripts:
        raw = [json.loads(line) for line in args.transcripts.read_text(encoding="utf8").splitlines() if line]
    else:
        splits, _ = load_split_records(args.roots, allow_partial=True)
        raw = [dict(id=r["id"], text=transcript(r["side"])) for group in splits.values() for r in group]
    rows, seen = [], set()
    for r in raw:
        if r["id"] not in membership or r["id"] in seen:
            raise ValueError(f"Unlisted or duplicate ID {r['id']}")
        seen.add(r["id"])
        rows.append(dict(id=r["id"], split=membership[r["id"]], raw=r["text"], text=normalize_text(r["text"])))
    missing = Counter(f"{membership[i]}/{book_of(i)}" for i in membership.keys() - seen)
    return sorted(rows, key=lambda r: r["id"]), missing


def select(sources, targets, spacing):
    """Jobs for the saved train and val lines, and one reason for every line that is left out.

    `spacing` is a QuranSpacing, or None to keep the transcripts' own spaces. The boundary
    check applies either way, because missing spaces join letters that are never joined.
    """
    test = {letters(s["text"]) for s in sources if s["split"] == "test"} - {""}
    val = {letters(s["text"]) for s in sources if s["split"] == "val"} - {""}
    jobs, excluded, seen = [], [], {}
    for s in sources:
        if s["split"] not in SPLITS:
            continue
        text, used, edits, reason = s["text"], "source", 0, None
        key = letters(text)
        if not text:
            reason = "empty transcript"
        elif "\N{REPLACEMENT CHARACTER}" in s["raw"]:
            reason = "replacement character in transcript"
        elif key in test:
            reason = "text also in test"
        elif s["split"] == "train" and key in val:
            reason = "text also in val"
        elif key in seen:
            reason = "duplicate text"
        elif spacing and book_of(s["id"]) in QURAN_BOOKS:
            try:
                text, edits = spacing.restore(text)
                used = "quran_reference"
            except ValueError as error:
                reason = str(error)
        reason = reason or boundary_problem(text)
        encoded = targets.encode(text) if not reason else None
        if encoded and (encoded["unknown"] or not encoded["ids"]):
            reason = "unknown token"
        if reason:
            excluded.append(dict(source=s["id"], split=s["split"], text=s["text"], rejected=reason))
            continue
        seen[key] = s["id"]
        jobs.append(dict(source=s["id"], split=s["split"], book=book_of(s["id"]), source_text=s["text"],
                         spacing=used, spacing_edits=edits,
                         rows=[targets.token_to_row[k] for k in encoded["ids"]],
                         occurrences=list(range(1, len(encoded["ids"]) + 1)),
                         **{k: encoded[k] for k in ("text", "tokens", "offsets", "ids")}))
    return jobs, excluded


def init(paths, destination):
    global fonts, out
    fonts = [Renderer(f) for f in paths]
    out = destination


def process(item):
    number, job = item
    result = []
    for f, font in enumerate(fonts):
        uid = f"{number:06d}_{f:02d}"
        try:
            line = font.render(job["text"], job["offsets"])
            labels = ground_truth(line["gray"], line["owner"], job["rows"])
        except ValueError as error:
            result.append(dict(source=job["source"], split=job["split"], text=job["text"], font=f,
                               font_name=font.path.name, rejected=str(error)))
            continue
        Image.fromarray(line["gray"]).save(out / "images" / f"{uid}.png", compress_level=3)
        Image.fromarray(line["owner"]).save(out / "masks" / f"{uid}.png", compress_level=3)
        np.savez_compressed(out / "targets" / f"{uid}.npz", **labels)
        result.append(dict(uid=uid, font=f, font_name=font.path.name, **job,
                           glyphs=line["glyphs"], boxes=line["boxes"]))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roots", nargs="+", default=[ROOT / "DataSet/ArabicData", ROOT / "DataSet/ArabicData2"])
    p.add_argument("--transcripts", type=Path, help="JSONL of {id,text} keyed to the saved split, instead of --roots")
    p.add_argument("--font-dir", type=Path, default=ROOT / "DataSet/synthetic_fonts")
    p.add_argument("--fonts", nargs="+", default=FONT_NAMES, help="file names inside --font-dir, or paths")
    p.add_argument("--spacing", choices=["reference", "source"], default="reference",
                   help="source keeps the transcripts' own spaces; most Quran lines then fail the boundary check")
    p.add_argument("--quran-reference", type=Path, default=ROOT / REFERENCE)
    p.add_argument("--output", type=Path, default=DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="spread this many source lines over all books (pilot builds)")
    args = p.parse_args(argv)
    dest = args.output
    if dest.exists():
        p.error(f"{dest} exists and is never overwritten; choose another --output")
    paths = [args.font_dir / f for f in args.fonts]  # an absolute path replaces the directory
    loaded = [Renderer(f) for f in paths]
    targets = FrozenBPETargets.load(TEXT)
    sources, missing = load_sources(args)
    jobs, rejected = select(sources, targets, QuranSpacing(args.quran_reference) if args.spacing == "reference" else None)
    if args.limit:
        jobs = jobs[:: max(1, len(jobs) // args.limit)][: args.limit]
    if not jobs:
        raise ValueError("No eligible lines")
    for sub in ("images", "masks", "targets", "visualizations"):
        (dest / sub).mkdir(parents=True)
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(paths, dest)) as pool:
        for number, batch in enumerate(pool.map(process, enumerate(jobs), chunksize=8), 1):
            rejected += [r for r in batch if "rejected" in r]
            rows += [r for r in batch if "rejected" not in r]
            if number % 500 == 0:
                print(f"{number}/{len(jobs)} lines", flush=True)
    failures = Counter(r["font_name"] for r in rejected if "font_name" in r)
    failed = {name for name, n in failures.items() if n > FONT_FAILURE_LIMIT * len(jobs)}
    for r in [r for r in rows if r["font_name"] in failed]:
        for sub, extension in (("images", "png"), ("masks", "png"), ("targets", "npz")):
            (dest / sub / f"{r['uid']}.{extension}").unlink()
        rejected.append(dict(source=r["source"], split=r["split"], font=r["font"], font_name=r["font_name"],
                             rejected="font excluded: too many failures"))
    rows = [r for r in rows if r["font_name"] not in failed]
    if not rows:
        raise RuntimeError("All examples rejected")
    (dest / "manifest.jsonl").write_text("".join(dump(r) + "\n" for r in rows), encoding="utf8")
    (dest / "excluded.jsonl").write_text("".join(dump(r) + "\n" for r in rejected), encoding="utf8")
    lines = defaultdict(Counter)
    for s in sources:
        lines["available"][f"{s['split']}/{book_of(s['id'])}"] += 1
    for j in jobs:
        lines["rendered"][f"{j['split']}/{j['book']}"] += 1
    summary = dict(
        format=FORMAT, text_sha256=fingerprint(), count=len(rows), lines=lines, missing_transcripts=missing,
        spacing=args.spacing, respaced_lines=sum(j["spacing"] != "source" for j in jobs), limit=args.limit,
        excluded_lines=Counter(r["rejected"] for r in rejected if "font_name" not in r),
        excluded_images=Counter(f"{r['font_name']}: {r['rejected']}" for r in rejected if "font_name" in r),
        excluded_fonts=sorted(failed), fonts=[dict(name=f.path.name, sha256=f.sha) for f in loaded])
    (dest / "dataset.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
