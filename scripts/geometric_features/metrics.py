"""Supervised measurements, identical for every input mode and objective.

All values are sums, so ranks can add them; `finish` divides. Ground truth is used here only to
measure: the Soft-DTW objective never sees it.

  accuracy / top5        unconstrained: nearest codebook rows of each position, no transcript
  window_accuracy        ink-weighted mean of the position probabilities of each 32-pixel window
  localization_*         forced alignment: the transcript's tokens are placed by Viterbi on the
                         model's probabilities, then compared with the true occurrence positions
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .dtw_align import viterbi

FONTS = 5
GROUPS = ("one_token_window", "multi_token_window", "one_letter", "multi_letter", "repeated", "single",
          *(f"font{i}" for i in range(FONTS)))
KEYS = ("positions", "hit", "hit5", "correct_cosine", "wrong_cosine", "hardest_wrong_cosine", "margin",
        "assignment_error", "windows", "window_hit", "forced_positions", "forced_hit", "occurrences",
        "occurrence_iou", "occurrence_hit", "boundary_error_px", "variance", "variance_batches",
        *(f"{g}/{v}" for g in GROUPS for v in ("n", "hit", "forced_n", "forced_hit")))


@torch.no_grad()
def measure(cosine, z, batch, temperature):
    """One batch -> {key: sum}. cosine [B,512,126], z [B,512,128]; batch tensors on the same device."""
    cosine, z = cosine.float(), z.float()
    y, valid = batch["column_vocab"], batch["column_valid"]
    probability = (cosine / temperature).softmax(-1)
    out = defaultdict(float)
    c, t = cosine[valid], y[valid]
    present = t > 0
    truth = t.argmax(1)
    hit = c.argmax(1) == truth
    correct = (c * t).sum(1)
    hardest = c.masked_fill(present, -2).max(1).values
    out.update(positions=float(len(c)), hit=float(hit.sum()),
               hit5=float((c.topk(5, 1).indices == truth[:, None]).any(1).sum()),
               correct_cosine=float(correct.sum()),
               wrong_cosine=float((c.masked_fill(present, 0).sum(1) / (~present).sum(1)).sum()),
               hardest_wrong_cosine=float(hardest.sum()), margin=float((correct - hardest).sum()),
               assignment_error=float((t - probability[valid]).abs().sum() / 2),
               variance=float(z[valid].var(0).mean()), variance_batches=1.0)

    b = len(cosine)
    mass = batch["column_mass"] * valid
    weighted = (probability * mass[..., None]).unfold(1, 16, 8).sum(-1)  # [B,63,126]
    window_valid = batch["window_valid"]
    window_hit = (weighted.argmax(-1) == batch["window_vocab"].argmax(-1))[window_valid]
    out.update(windows=float(window_valid.sum()), window_hit=float(window_hit.sum()))
    for name, mask in (("one_token_window", batch["window_tokens"] == 1),
                       ("multi_token_window", batch["window_tokens"] > 1)):
        keep = mask[window_valid]
        out[f"{name}/n"] += float(keep.sum())
        out[f"{name}/hit"] += float(window_hit[keep].sum())

    occ, hits = batch["column_occ"], cosine.argmax(-1) == y.argmax(-1)
    log_p = (cosine / temperature).log_softmax(-1).double().cpu().numpy()
    occ, valid, hits = occ.cpu().numpy(), valid.cpu().numpy(), hits.cpu().numpy()
    rows, letters, repeated, tokens, fonts = (batch[k].cpu().numpy() for k in
                                              ("rows", "letters", "repeated", "tokens", "font"))
    for i in range(b):
        where, n = np.nonzero(valid[i])[0], int(tokens[i])
        dominant = occ[i][where].argmax(1)
        path = None
        if len(where) >= n:
            path = viterbi(-log_p[i][where][:, rows[i, :n]])
            right = path == dominant
            out["forced_positions"] += len(where)
            out["forced_hit"] += right.sum()
            for k in range(n):
                true, found = dominant == k, path == k
                if not true.any():
                    continue
                out["occurrences"] += 1
                out["occurrence_iou"] += (true & found).sum() / (true | found).sum()
                out["occurrence_hit"] += float(true[found].mean() > 0.5) if found.any() else 0.0
                starts = where[true][0], where[found][0]
                stops = where[true][-1], where[found][-1]
                out["boundary_error_px"] += abs(int(starts[0]) - int(starts[1])) + abs(int(stops[0]) - int(stops[1]))
        groups = [("one_letter", letters[i][dominant] == 1), ("multi_letter", letters[i][dominant] > 1),
                  ("repeated", repeated[i][dominant] == 1), ("single", repeated[i][dominant] == 0),
                  (f"font{int(fonts[i])}", np.ones(len(where), bool))]
        for name, keep in groups:
            out[f"{name}/n"] += keep.sum()
            out[f"{name}/hit"] += hits[i][where][keep].sum()
            if path is not None:
                out[f"{name}/forced_n"] += keep.sum()
                out[f"{name}/forced_hit"] += right[keep].sum()
    return {k: float(v) for k, v in out.items()}


def finish(total):
    """Sums -> averages."""
    d = lambda a, b: float(total[a] / total[b]) if total[b] else None
    row = dict(positions=int(total["positions"]), accuracy=d("hit", "positions"), top5=d("hit5", "positions"))
    for k in ("correct_cosine", "wrong_cosine", "hardest_wrong_cosine", "margin", "assignment_error"):
        row[k] = d(k, "positions")
    row.update(window_accuracy=d("window_hit", "windows"), localization_accuracy=d("forced_hit", "forced_positions"),
               occurrence_iou=d("occurrence_iou", "occurrences"),
               occurrence_localization_accuracy=d("occurrence_hit", "occurrences"),
               coordinate_variance=d("variance", "variance_batches"))
    # start plus stop error of one occurrence, in positions of 2 pixels -> mean pixels per boundary
    row["boundary_error_px"] = d("boundary_error_px", "occurrences")
    row["groups"] = {g: dict(n=int(total[f"{g}/n"]), accuracy=d(f"{g}/hit", f"{g}/n"),
                             localization=d(f"{g}/forced_hit", f"{g}/forced_n"))
                     for g in GROUPS if total[f"{g}/n"]}
    return row
