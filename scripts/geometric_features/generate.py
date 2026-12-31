"""Precompute the eight maps of every synthetic line (offline, resumable, atomic writes).

    python -m scripts.geometric_features.generate --workers 16

Writes <output>/features/<uid>.npz (int8 [8,128,1024] under "geometry") and manifest.jsonl.
The source dataset is only read. A file is skipped when it already exists with the same settings.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.synthetic_ground_truth.labels import DATA, ROOT
from scripts.synthetic_ground_truth.train import verified_rows

from .features import CHANNELS, SCALE, VERSION, GeometrySettings, extract, quantize

OUTPUT = ROOT / "DataSet" / "synthetic_geometric_features"


def atomic_write(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def build(job):
    source, target, settings = job
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if target.is_file():
        try:
            with np.load(target) as old:
                if str(old["source_sha256"]) == digest and old["geometry"].shape[0] == len(CHANNELS):
                    return dict(json.loads(str(old["info"])), uid=target.stem, source_sha256=digest)
        except Exception:
            pass  # damaged: rewrite
    with Image.open(io.BytesIO(raw)) as image:
        gray = np.array(image.convert("L"))
    maps, _, info = extract(gray, settings, return_info=True)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, geometry=quantize(maps), source_sha256=digest, info=json.dumps(info))
    atomic_write(target, buffer.getvalue())
    return dict(info, uid=target.stem, source_sha256=digest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    if args.output.resolve() == args.data.resolve():
        raise SystemExit("The output must not be the source dataset")
    settings = GeometrySettings()
    rows = verified_rows(args.data)
    meta = dict(version=VERSION, channels=list(CHANNELS), scale=SCALE, settings=settings.to_dict(), count=len(rows),
                source_manifest_sha256=hashlib.sha256((args.data / "manifest.jsonl").read_bytes()).hexdigest())
    folder = args.output / "features"
    folder.mkdir(parents=True, exist_ok=True)
    old = args.output / "dataset.json"
    if old.is_file():
        previous = json.loads(old.read_text())
        if any(previous.get(k) != meta[k] for k in ("version", "settings", "source_manifest_sha256")):
            raise SystemExit(f"{args.output} holds another build; choose a new --output")
    atomic_write(old, json.dumps(meta, indent=2).encode())
    (args.output / "qa_report.json").unlink(missing_ok=True)

    sample = [build((args.data / "images" / f"{r['uid']}.png", folder / f"{r['uid']}.npz", settings))
              for r in rows[:: max(1, len(rows) // 40)]]
    size = np.mean([(folder / f"{s['uid']}.npz").stat().st_size for s in sample])
    print(f"estimated disk use: {size * len(rows) / 1e9:.2f} GB for {len(rows)} lines", flush=True)

    jobs = [(args.data / "images" / f"{r['uid']}.png", folder / f"{r['uid']}.npz", settings) for r in rows]
    manifest = []
    with ProcessPoolExecutor(args.workers) as pool:
        for number, info in enumerate(pool.map(build, jobs, chunksize=16), 1):
            manifest.append(info)
            if number % 2000 == 0:
                print(f"{number}/{len(rows)}", flush=True)
    atomic_write(args.output / "manifest.jsonl", "".join(json.dumps(m) + "\n" for m in manifest).encode())
    total = sum((folder / f"{r['uid']}.npz").stat().st_size for r in rows)
    print(json.dumps(dict(files=len(manifest), gigabytes=round(total / 1e9, 3), output=str(args.output))))


if __name__ == "__main__":
    main()
