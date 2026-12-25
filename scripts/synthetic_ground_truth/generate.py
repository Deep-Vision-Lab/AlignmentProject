"""Build an immutable disk dataset, in a separate process before training."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from spatial_bpe.data import DEFAULT_SPLITS, load_split_records, transcript
from spatial_bpe.text import FrozenBPETargets, normalize_text

from .labels import DATA, ROOT, TEXT, dump, fingerprint, ground_truth
from .render import Renderer


def records(args):
    ids = json.loads(DEFAULT_SPLITS.read_text())["split_ids"]
    allowed = {i: s for s, group in ids.items() for i in group}
    if args.transcripts:
        raw = [json.loads(line) for line in args.transcripts.read_text(encoding="utf8").splitlines()]
    else:
        splits, _ = load_split_records(args.roots)
        raw = [{"id": r["id"], "text": transcript(r["side"])} for group in splits.values() for r in group]
    seen = set()
    held = set()
    train = []
    for r in raw:
        key = r["id"]
        if key not in allowed or key in seen:
            raise ValueError(f"Unlisted or duplicate ID {key}")
        seen.add(key)
        line = normalize_text(r["text"])
        if allowed[key] == "train":
            train.append((key, line))
        else:
            held.add(line.replace(" ", ""))
    return sorted(train), held, Counter(k.split(":")[1] for k in allowed.keys() - seen)


def init(paths, destination):
    global fonts, out
    fonts = [Renderer(f) for f in paths]
    out = destination


def process(job):
    i, src, enc, rows = job
    result = []
    for f, font in enumerate(fonts):
        uid = f"{i:06d}_{f:02d}"
        try:
            gray, occ, glyphs = font.render(enc["text"], enc["offsets"])
            labels = ground_truth(gray, occ, rows)
        except ValueError as exc:
            result.append({"source": src, "font": f, "rejected": str(exc)})
            continue
        Image.fromarray(gray).save(out / "images" / f"{uid}.png", compress_level=3)
        Image.fromarray(occ).save(out / "masks" / f"{uid}.png", compress_level=3)
        np.savez_compressed(out / "targets" / f"{uid}.npz", **labels)
        result.append(
            dict(
                uid=uid,
                source=src,
                font=f,
                rows=rows,
                glyphs=glyphs,
                **{k: enc[k] for k in ("text", "tokens", "offsets", "ids")},
            )
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--roots", nargs="+", default=[ROOT / "DataSet/ArabicData", ROOT / "DataSet/ArabicData2"]
    )
    p.add_argument(
        "--transcripts", type=Path, help="Offline JSONL of {id,text} records keyed to the project split"
    )
    p.add_argument("--fonts", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, default=DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    fonts = [Renderer(f) for f in args.fonts]
    book = FrozenBPETargets.load(TEXT)
    train, held, missing = records(args)
    jobs, rejected = [], []
    for src, text in train:
        e = book.encode(text)
        reason = (
            "empty or unknown text"
            if not e["ids"] or e["unknown"]
            else "also in held-out text"
            if text.replace(" ", "") in held
            else None
        )
        if reason:
            rejected.append({"source": src, "rejected": reason})
            continue
        jobs.append((len(jobs), src, e, [book.token_to_row[k] for k in e["ids"]]))
        if args.limit and len(jobs) >= args.limit:
            break
    if not jobs:
        raise ValueError("No training lines")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    for sub in ("images", "masks", "targets"):
        (dest / sub).mkdir()
    count = 0
    with (
        (dest / "manifest.jsonl").open("w", encoding="utf8") as fp,
        ProcessPoolExecutor(
            max_workers=args.workers, initializer=init, initargs=(args.fonts, dest)
        ) as executor,
    ):
        for batch in executor.map(process, jobs, chunksize=12):
            for r in batch:
                if "rejected" in r:
                    rejected.append(r)
                else:
                    fp.write(dump(r) + "\n")
                    count += 1
                    if count % 1000 == 0:
                        print(count, flush=True)
    if not count:
        raise RuntimeError("All examples rejected")
    (dest / "excluded.jsonl").write_text("".join(dump(r) + "\n" for r in rejected), encoding="utf8")
    summary = {
        "format": "spatial_e0_v1",
        "text_sha256": fingerprint(),
        "count": count,
        "source_train": len(train),
        "missing_by_book": missing,
        "held_out_keys_checked": len(held),
        "eligible": len(jobs),
        "exclusions": Counter(r["rejected"] for r in rejected),
        "fonts": [{"name": f.path.name, "sha256": f.sha} for f in fonts],
    }
    (dest / "dataset.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
