"""Generate independent T1/T2 visual-cosine notebooks from one checked template."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / 'notebooks/evaluation'


def cell(source, kind='code'):
    value = dict(cell_type=kind, metadata={}, source=source.splitlines(True))
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def notebook(cells):
    return dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3',
                                                      'language': 'python', 'name': 'python3'}},
                nbformat=4, nbformat_minor=5)


for experiment in ('t1', 't2'):
    for dataset in ('arabicdata', 'arabicdata2'):
        run = f'text_{experiment}_dct_{"unrestricted" if experiment == "t1" else "subspace"}_arabicdata2'
        title = f'{experiment.upper()} — direct visual cosine on {dataset}'
        config = f'''from pathlib import Path
import sys
ROOT = Path.cwd().resolve()
while not (ROOT / "train.py").is_file() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if not (ROOT / "train.py").is_file():
    raise FileNotFoundError("Open this notebook inside AlignmentProject")
sys.path.insert(0, str(ROOT))
RUN_NAME = {run!r}
CHECKPOINT = ROOT / "Weights" / RUN_NAME / "checkpoint_best.pt"
DATASET = ROOT / "DataSet" / {"ArabicData" if dataset == "arabicdata" else "ArabicData2"!r}
SPLIT = {"all" if dataset == "arabicdata" else "val"!r}  # ArabicData is external transfer data; no tuning
DEVICE = "mps" if __import__("torch").backends.mps.is_available() else "cpu"
SEED = 42
MAX_PAIRS = 16  # set to 0 for all eligible pairs
NEGATIVE_COUNT = {0 if dataset == 'arabicdata' else 16}  # constructed negatives are unverified; no FPR claim
MATCHER_SETTINGS = dict(similarity_mode="cosine", candidate_similarity_mode="cosine",
                        verify_with_letter_evidence=False)
RESULT_DIR = ROOT / "Results" / "Evaluation" / f"{{RUN_NAME}}_{dataset}_direct_cosine"
'''
        load = '''from text_encoder_evaluation import (open_direct_cosine_session, evaluate_direct_cosine,
                                     save_direct_cosine_results)
import pandas as pd
from IPython.display import display
if not CHECKPOINT.is_file():
    raise FileNotFoundError(f"Training checkpoint is not ready: {CHECKPOINT}")
try:
    session = open_direct_cosine_session(CHECKPOINT, DATASET, SPLIT, DEVICE, SEED,
                                         NEGATIVE_COUNT, MATCHER_SETTINGS)
except RuntimeError:
    if DEVICE != "mps": raise
    DEVICE = "cpu"
    session = open_direct_cosine_session(CHECKPOINT, DATASET, SPLIT, DEVICE, SEED,
                                         NEGATIVE_COUNT, MATCHER_SETTINGS)
assert session.config.text_embedding_mode == "dct"
assert session.config.character_subspace_mode == ("none" if "_t1_" in RUN_NAME else "dct")
assert session.config.transformer_layers == 1
print("Checkpoint:", CHECKPOINT)
print("Architecture:", session.config.alignment_embedding, session.config.character_projection_dim,
      session.config.character_subspace_mode)
print("Dataset/split:", DATASET, SPLIT, "eligible pairs:", len(session.pairs))
print("Prediction uses character embeddings and direct window cosine. Text encoder is not loaded:",
      session._text_encoder is None)
'''
        evaluate = '''try:
    rows, examples = evaluate_direct_cosine(session, MAX_PAIRS, SEED)
except RuntimeError:
    if DEVICE != "mps": raise
    DEVICE = "cpu"
    session = open_direct_cosine_session(CHECKPOINT, DATASET, SPLIT, DEVICE, SEED,
                                         NEGATIVE_COUNT, MATCHER_SETTINGS)
    rows, examples = evaluate_direct_cosine(session, MAX_PAIRS, SEED)
assert session._text_encoder is None, "Image-only evaluation unexpectedly loaded text assets"
summary = save_direct_cosine_results(rows, RESULT_DIR, CHECKPOINT, session)
table = pd.DataFrame(rows)
display(table)
display(table.select_dtypes(include="number").mean().to_frame("mean").T if len(table) else table)
print("Reviewed mask pairs:", summary["reviewed_mask_pairs"], "/", summary["evaluated_pairs"])
if not summary["reviewed_mask_pairs"]:
    print("No explicit reviewed pair masks in this selection; overlap metrics are unavailable.")
'''
        training = '''import json
import matplotlib.pyplot as plt
history_path = CHECKPOINT.parent / "history.json"
if history_path.is_file():
    history = json.loads(history_path.read_text())
    for phase in ("train", "validation"):
        for metric in ("total", "positive_dtw", "strong_neg_loss",
                       "local_wrong_letter_loss", "order_loss"):
            values = [(entry["epoch"], entry.get(phase, {}).get(metric)) for entry in history]
            values = [(x, y) for x, y in values if isinstance(y, (int, float))]
            if values:
                plt.plot([x for x, y in values], [y for x, y in values], label=f"{phase} {metric}")
    plt.xlabel("Epoch")
    plt.ylabel("Saved objective / component")
    plt.legend()
    display(plt.gcf())
    plt.close()
else:
    print("History not available yet:", history_path)
'''
        plots = '''import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
for result in examples[:min(10, len(examples))]:
    fig, axes = plt.subplots(2, 2, figsize=(13, 5), constrained_layout=True)
    for index in (0, 1):
        side = result["pair"]["sides"][index]
        axes[index, 0].imshow(Image.open(side["image"]).convert("L"), cmap="gray")
        axes[index, 0].set_title(f"Line {index + 1}: source image")
        axes[index, 1].imshow(result["masks"][index], cmap="gray", vmin=0, vmax=1)
        axes[index, 1].set_title("Predicted mask")
        for ax in axes[index]: ax.axis("off")
    fig.suptitle(result["pair"]["sample_id"])
    display(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(result["cosine"], aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_title("Direct window-to-window character cosine")
    ax.set_xlabel("Line B valid windows")
    ax.set_ylabel("Line A valid windows")
    display(fig)
    plt.close(fig)
'''
        cells = [cell(f'# {title}\n\nFrozen checkpoint evaluation. No text, OCR, or font labels enter matching.\n', 'markdown'),
                 cell('## Configuration\n', 'markdown'), cell(config),
                 cell('## Checkpoint and data\n', 'markdown'), cell(load),
                 cell('## Training history\n', 'markdown'), cell(training),
                 cell('## Quantitative results\n\nOnly explicitly saved pair masks receive overlap metrics.\n', 'markdown'), cell(evaluate),
                 cell('## Qualitative direct-cosine alignment\n', 'markdown'), cell(plots)]
        (DEST / f'evaluation_{experiment}_{dataset}.ipynb').write_text(
            json.dumps(notebook(cells), ensure_ascii=False, indent=1))

comparison = [cell('# Text encoder experiments — matched comparison\n\nT0 is reused only if its saved evaluation uses the same pairs, split, representation, preprocessing and direct-cosine matcher.\n', 'markdown'),
              cell('''from pathlib import Path
import json
import pandas as pd
from IPython.display import display
ROOT = Path.cwd().resolve()
while not (ROOT / "train.py").is_file() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
RESULTS = ROOT / "Results/Evaluation"
RUNS = {
    "T0": "preproc_p2_g1_depth1_v2",  # existing random-text checkpoint; never retrained here
    "T1": "text_t1_dct_unrestricted_arabicdata2",
    "T2": "text_t2_dct_subspace_arabicdata2",
}
'''),
              cell('''rows = []
from text_encoder_evaluation import (open_direct_cosine_session, evaluate_direct_cosine,
                                     save_direct_cosine_results)
for dataset in ("arabicdata", "arabicdata2"):
    reference = None
    for label, run in RUNS.items():
        folder = RESULTS / f"{run}_{dataset}_direct_cosine"
        checkpoint = ROOT / "Weights" / run / "checkpoint_best.pt"
        if label == "T0" and checkpoint.is_file() and not (folder / "summary.json").is_file():
            session = open_direct_cosine_session(checkpoint, ROOT / "DataSet" /
                ("ArabicData" if dataset == "arabicdata" else "ArabicData2"),
                split="all" if dataset == "arabicdata" else "val", device="cpu", seed=42,
                negative_count=0 if dataset == "arabicdata" else 16)
            baseline_rows, _ = evaluate_direct_cosine(session, max_pairs=16, seed=42)
            save_direct_cosine_results(baseline_rows, folder, checkpoint, session)
        if not (folder / "summary.json").is_file():
            print(f"Pending evaluation: {folder}")
            continue
        summary = json.loads((folder / "summary.json").read_text())
        table = pd.read_csv(folder / "pairs.csv")
        matched_fields = ("transformer_layers", "attention_mode", "attention_radius",
                          "positional_encoding", "learnable_residual_gates", "alignment_loss",
                          "character_projection_dim", "normal_font_weight", "adversarial_font_weight",
                          "strong_negative_weight", "wrong_letter_weight", "order_negative_weight")
        signature = (summary["dataset"], summary["split"], summary["pair_ids"],
                     summary["matcher_settings"], summary["model_config"]["preprocessing_mode"],
                     summary["model_config"]["alignment_embedding"],
                     tuple((key, summary["model_config"].get(key)) for key in matched_fields))
        if reference is None: reference = signature
        elif signature != reference:
            print(f"INCOMPARABLE protocol or architecture: {label} {dataset}; excluded")
            continue
        row = dict(experiment=label, dataset=dataset, pairs=len(table),
                   reviewed_mask_pairs=summary["reviewed_mask_pairs"],
                   mean_cosine=summary["mean_cosine"])
        for metric in ("pair_mean_iou", "pair_mean_dice"):
            row[metric] = table[metric].mean() if metric in table else float("nan")
        rows.append(row)
frame = pd.DataFrame(rows)
display(frame)
if len(frame):
    display(frame.pivot(index="experiment", columns="dataset", values="pair_mean_iou"))
''')]
(DEST / 'text_encoder_experiments_comparison.ipynb').write_text(
    json.dumps(notebook(comparison), ensure_ascii=False, indent=1))
