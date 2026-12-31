"""Collect the four trainings, diagnostics and real evaluation into one Markdown table set.

    python -m scripts.geometric_features.report
"""

from __future__ import annotations

import json

from scripts.synthetic_ground_truth.labels import ROOT

from .train import EXPERIMENTS, WEIGHTS

RESULTS = ROOT / "Results" / "geometric_features"


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def number(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    runs = [*EXPERIMENTS, *sorted(p.name for p in WEIGHTS.glob("*_prior*") if p.is_dir())]
    out = ["# Geometrical features: comparison", "",
           "## Synthetic validation (unseen text, seen fonts). NOT evidence about manuscripts.",
           "Losses of CE and DTW models are different quantities; compare the other columns.", ""]
    rows = []
    for name in runs:
        path = WEIGHTS / name / "metrics.jsonl"
        if not path.is_file():
            rows.append([name] + ["missing"] * 9)
            continue
        history = [json.loads(x) for x in path.read_text().splitlines()]
        last = history[-1]
        v = last["val"]
        rows.append([name, last["epoch"], number(v["loss"]), number(v["accuracy"]), number(v["top5"]),
                     number(v["window_accuracy"]), number(v["localization_accuracy"]), number(v["occurrence_iou"]),
                     number(v["margin"]), number(v["different_token_similarity"])])
    out.append(table(["model", "epoch", "val loss", "top1", "top5", "window", "localization*", "occurrence IoU*",
                      "margin", "different-token similarity"], rows))
    out += ["", "\\* forced alignment with the transcript, against the true positions.", "",
            "## Accuracy by group (top1 / localization)", ""]
    groups = {}
    for name in runs:
        path = WEIGHTS / name / "metrics.jsonl"
        if path.is_file():
            groups[name] = json.loads(path.read_text().splitlines()[-1])["val"]["groups"]
    names = sorted({g for v in groups.values() for g in v})
    out.append(table(["group", *groups], [[g, *(f"{number(v.get(g, {}).get('accuracy'))} / "
                                                 f"{number(v.get(g, {}).get('localization'))}" for v in groups.values())]
                                          for g in names]))
    out += ["", "## Local distinctness (cosine of positions: same occurrence / different token)", ""]
    rows = []
    for name in runs:
        d = read(RESULTS / "diagnostics" / name / "diagnostics.json")
        if d:
            cells = [f"{number(s['same_token'])} / {number(s['different_token'])}"
                     for s in d["local_distinctness"].values()]
            c = d["cross_font_consistency"]
            rows.append([name, *cells, f"{number(c.get('same_occurrence'))} / {number(c.get('different_token'))}"])
    out.append(table(["model", "CNN", "Transformer", "embedding", "cross-font (same occurrence / different)"], rows))
    real = read(RESULTS / "real" / "real.json")
    out += ["", "## Real manuscript pairs (zero-shot unless marked)", ""]
    if not real:
        out.append("Not evaluated.")
    else:
        out.append(f"Shared setting chosen on {real['tuning_pairs']} validation pairs: "
                   f"`{json.dumps(real['settings']['shared'])}`")
        for split, data in real["splits"].items():
            for setting in ("default", "shared"):
                rows = []
                everything = data["mark_everything"]
                rows.append(["mark everything", "-", *(number(everything["overall"].get(m)) for m in
                                                        ("precision", "recall", "f1", "iou", "false_positive_rate"))])
                for name, entry in data["models"].items():
                    o = entry[setting]["overall"]
                    rows.append([name if entry["zero_shot"] else name + " (NOT zero-shot)", o.get("pairs_without_region"),
                                 *(number(o.get(m)) for m in
                                   ("precision", "recall", "f1", "iou", "false_positive_rate"))])
                out += ["", f"### {split}, {setting} setting, {data['pairs']} pairs", "",
                        table(["model", "pairs without region", "precision", "recall", "F1", "IoU", "FPR"], rows), "",
                        "F1 per catalog: " + "; ".join(
                            f"{n}: " + ", ".join(f"{c} {number(v.get('f1'))} (n={v['pairs']})"
                                                 for c, v in e[setting]["per_catalog"].items())
                            for n, e in data["models"].items())]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "comparison.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
