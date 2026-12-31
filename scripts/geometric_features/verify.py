"""Check every stored feature file against its source line and the token targets.

    python -m scripts.geometric_features.verify --workers 16

qa_report.json lists how many samples each check covered and failed. Exit code 1 on failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from scripts.synthetic_ground_truth.labels import AMBIGUOUS, DATA, GRID, H, W
from scripts.synthetic_ground_truth.train import verified_rows

from .features import CHANNELS, EIGHT, SIGNED, VERSION, GeometrySettings, binarize, dequantize, extract, quantize
from .generate import OUTPUT


def columns_near_skeleton(skeleton, ink):
    """Reading-order positions close enough to a skeleton column to be the same stroke.

    A centreline lies half a stroke width inside the ink. Short lines are stretched to 1024 pixels
    and get strokes over 30 pixels wide, so the tolerance follows the line's thickest stroke.
    """
    columns = skeleton.reshape(H, GRID.length, GRID.stride).any((0, 2))[::-1]
    radius = max(8.0, float(ndimage.distance_transform_edt(ink).max()) + 4)
    return ndimage.binary_dilation(columns, iterations=int(np.ceil(radius / GRID.stride)))


def check(job):
    data, output, row, record, recompute = job
    uid, checks, counts, stage = row["uid"], {}, Counter(images=1), "files_load"
    try:
        raw = (data / "images" / f"{uid}.png").read_bytes()
        with Image.open(data / "images" / f"{uid}.png") as image:
            gray = np.array(image.convert("L"))
        with Image.open(data / "masks" / f"{uid}.png") as image:
            owner = np.array(image)
        with np.load(output / "features" / f"{uid}.npz") as file:
            stored, digest = file["geometry"], str(file["source_sha256"])
        with np.load(data / "targets" / f"{uid}.npz") as file:
            mass, valid = file["column_mass"], file["column_valid"]
        checks[stage] = True
        stage = "shape_and_type"
        checks[stage] = stored.shape == (len(CHANNELS), H, W) and stored.dtype == np.int8
        checks["source_matches"] = digest == hashlib.sha256(raw).hexdigest() == record["source_sha256"]
        maps = dequantize(stored)
        checks["finite"] = bool(np.isfinite(maps).all())
        unsigned = [c for c in range(len(CHANNELS)) if c not in SIGNED]
        checks["ranges"] = bool(maps[unsigned].min() >= 0 and np.abs(maps).max() <= 1)
        stage = "polarity_and_ink"
        ink = binarize(gray, GeometrySettings())
        clean = (owner > 0).sum()
        both = (ink & (owner > 0)).sum()
        # Binary ink must be dark foreground: inside the renderer's ink and covering most of it.
        checks[stage] = bool(both >= 0.99 * ink.sum() and both >= 0.6 * clean)
        counts.update(ink=int(ink.sum()), renderer_ink=int(clean))
        skeleton = maps[0] > 0.5
        checks["skeleton_not_empty"] = bool(skeleton.any())
        checks["skeleton_inside_ink"] = not (skeleton & ~ink).any()  # also catches any displacement
        labels, count = ndimage.label(ink, EIGHT)
        kept = np.unique(labels[skeleton])
        checks["no_lost_components"] = count == len(kept[kept > 0])
        components = maps[7] > 0.5
        checks["components_inside_ink"] = not (components & ~ink).any()
        checks["orientation_on_ink_only"] = not maps[2:4][:, ~ink].any()
        # The ink of every supervised feature position must be visible in the maps at the same place.
        near = columns_near_skeleton(skeleton, ink)
        heavy = mass >= 255 * 8  # at least 8 fully dark pixels assigned to tokens
        checks["rtl_positions_aligned"] = bool(near[heavy].mean() > 0.995) if heavy.any() else False
        # And the reverse: a position holding a skeleton holds token ink (or ink without a certain
        # owner). Mirrored or shifted maps break this even where dense text satisfies the check above.
        columns = skeleton.reshape(H, GRID.length, GRID.stride).any((0, 2))[::-1]
        inked = (mass > 0) | (owner == AMBIGUOUS).reshape(H, GRID.length, GRID.stride).any((0, 2))[::-1]
        checks["skeleton_on_token_positions"] = bool(inked[columns].mean() > 0.99) if columns.any() else False
        counts.update(valid_positions=int(valid.sum()), valid_with_geometry=int((valid & near).sum()),
                      **{k: record[k] for k in ("endpoints", "junctions", "dots")},
                      components_total=record["components"], skeleton_pixels=record["skeleton_pixels"])
        for c, name in enumerate(CHANNELS):
            counts["nonzero_" + name] = float((maps[c] != 0).mean())
        if recompute:
            stage = "recompute_identical"
            checks[stage] = bool(np.array_equal(stored, quantize(extract(gray))))
    except Exception as error:  # report a broken sample, do not stop the audit
        checks[stage] = False
        checks[f"error: {type(error).__name__}: {error}"] = False
    return uid, checks, counts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--features", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    root = args.features
    (root / "qa_report.json").unlink(missing_ok=True)
    meta = json.loads((root / "dataset.json").read_text())
    rows = verified_rows(args.data)
    records = {m["uid"]: m for m in map(json.loads, (root / "manifest.jsonl").read_text().splitlines())}
    source = hashlib.sha256((args.data / "manifest.jsonl").read_bytes()).hexdigest()
    dataset_checks = dict(
        version=meta["version"] == VERSION and meta["channels"] == list(CHANNELS),
        settings=meta["settings"] == GeometrySettings().to_dict(),
        source_manifest=meta["source_manifest_sha256"] == source,
        same_identifiers=set(records) == {r["uid"] for r in rows},
        no_missing_or_extra_files={f.name for f in (root / "features").iterdir()} == {r["uid"] + ".npz" for r in rows})
    covered, failures, totals, failed = Counter(), Counter(), Counter(), {}
    jobs = [(args.data, root, r, records.get(r["uid"], {}), i % 50 == 0) for i, r in enumerate(rows)]
    with ProcessPoolExecutor(args.workers) as pool:
        for number, (uid, checks, counts) in enumerate(pool.map(check, jobs, chunksize=16), 1):
            covered.update(checks.keys())
            bad = [k for k, ok in checks.items() if not ok]
            failures.update(bad)
            if bad:
                failed[uid] = bad
            totals.update(counts)
            if number % 2000 == 0:
                print(f"{number}/{len(rows)}", flush=True)
    n = max(1, totals["images"])
    passed = all(dataset_checks.values()) and not failed
    report = dict(
        status="passed" if passed else "failed", examples=len(rows), dataset_checks=dataset_checks,
        sample_checks={k: dict(samples=covered[k], failed=failures[k]) for k in covered},
        failed_count=len(failed), failed_samples=dict(list(failed.items())[:50]),
        per_image={k: round(totals[k] / n, 2) for k in
                   ("skeleton_pixels", "endpoints", "junctions", "dots", "components_total")},
        nonzero_fraction={c: round(totals["nonzero_" + c] / n, 5) for c in CHANNELS},
        ink_recall_against_renderer=round(totals["ink"] / max(1, totals["renderer_ink"]), 4),
        valid_positions_with_geometry=round(totals["valid_with_geometry"] / max(1, totals["valid_positions"]), 5),
        source_manifest_sha256=source,
        manifest_sha256=hashlib.sha256((root / "manifest.jsonl").read_bytes()).hexdigest())
    (root / "qa_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit("VERIFICATION FAILED")


if __name__ == "__main__":
    main()
