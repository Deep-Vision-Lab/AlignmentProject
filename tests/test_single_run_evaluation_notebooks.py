"""The active evaluation notebooks must not mix checkpoint architectures."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks" / "evaluation"


def test_one_checkpoint_per_notebook_and_required_sections():
    paths = sorted(NOTEBOOKS.glob("evaluation_*.ipynb"))
    assert len(paths) >= 19
    required = [f"## {letter} —" for letter in "ABCDEFGHIJ"]
    for path in paths:
        notebook = json.loads(path.read_text())
        cells = notebook["cells"]
        configuration = "".join(cells[1]["source"])
        assert "CHECKPOINT_KIND = 'best'" in configuration
        assert "CHECKPOINTS = {RUN_NAME: CHECKPOINT}" in configuration
        assert "DataSet/ArabicData2" in configuration
        loading = "".join(cells[3]["source"])
        assert "DATASET.name==saved_source.name" in loading
        assert "Checkpoint source dataset" in loading
        assert "PAIR_MANIFEST" in configuration
        assert "TRANSFORMER_LAYER_SELECTION = 'all'" in configuration
        assert "RESULT_DIR" in configuration
        source = "\n".join("".join(cell["source"]) for cell in cells)
        assert "if p['sample_id'] in fixed][:NUM_SAMPLES]" in source
        assert "for name in selected_layer_representations(session):" in source
        assert "IoU=m.get('pair_mean_iou') if scored_positive else None" in source
        for heading in required:
            assert heading in source, (path.name, heading)
        for index, cell in enumerate(cells):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"{path.name}:{index}", "exec")


def test_archived_evaluations_are_recoverable():
    archive = ROOT / "Archive" / "evaluation_pre_reorganization_20261208"
    assert (archive / "notebooks_and_scripts.tar").is_file()
    assert (archive / "Results_Evaluation").is_dir()
    assert not list((ROOT / "notebooks").glob("*.ipynb"))


def test_newer_run_notebooks_use_actual_checkpoint_directory_names():
    runs = {
        "E8": "e8_normal_only",
        "E9": "e9_adversarial_only",
        "E10": "e10_projection_control",
        "E4_control_v2": "e4_context_control_v2",
        "E6_control_v2": "e6_context_control_v2",
    }
    for label, run in runs.items():
        path = NOTEBOOKS / f"evaluation_{label}.ipynb"
        source = "".join(json.loads(path.read_text())["cells"][1]["source"])
        assert f"RUN_NAME = '{run}'" in source


def test_diagnostic_projection_never_uses_ground_truth_for_prediction(monkeypatch):
    """The helper projects 128D layer vectors before the production matcher."""
    import torch
    from torch import nn
    from notebooks import evaluation_support as support

    class Session:
        config = type("Config", (), {"alignment_embedding": "character"})()
        device = torch.device("cpu")
        model = type("Model", (), {"character_projection": nn.Linear(128, 96)})()

        def get_line_features(self, side, diagnostics=False):
            assert diagnostics
            return {"raw_layer_features": {"layer_1": torch.ones(2, 128)},
                    "features": {"layer_1": torch.ones(2, 128)}}

    session = Session()
    pair = {"sides": [{"image": "a"}, {"image": "b"}]}
    observed = []

    monkeypatch.setattr(support, "layer_representations", lambda _: ("cnn", "layer_1"))

    def predict(_, received_pair, lines, representation):
        assert received_pair is pair
        assert representation == "layer_1"
        assert all(line["features"]["layer_1"].shape == (2, 96) for line in lines)
        observed.append("prediction")
        return {"lines": lines}

    monkeypatch.setattr(support, "predict_cached_pair", predict)
    monkeypatch.setattr(support, "load_pair_ground_truth",
                        lambda *_: (observed.append("ground_truth") or [None, None], "none"))
    monkeypatch.setattr(support, "compute_pair_metrics",
                        lambda *_, **__: ({}, [None, None]))
    result = support.evaluate_diagnostic_representation(session, pair, "layer_1")
    assert observed == ["prediction", "ground_truth"]
    assert "character projection" in result["diagnostic_projection"]


def test_retired_context_checkpoint_maps_strictly_without_rewriting(tmp_path):
    from dataclasses import asdict
    import hashlib
    import torch
    from evaluation_utils import load_evaluation_checkpoint
    from parameters import Config
    from text_embedding import OrthogonalCharEmbedding
    from train import build_model

    config = Config(cnn_type="simple", cnn_pretrained=False,
                    transformer_layers=1, fusion_mode="none",
                    alignment_embedding="context")
    model = build_model(config, initialize=False)
    text = OrthogonalCharEmbedding(config.embedding_dim, config.text_vocab_size,
                                   config.text_embedding_seed)
    old_config = asdict(config)
    old_config.pop("alignment_embedding")
    old_config["fusion_mode"] = "context"
    split_ids = {"train": [], "val": [], "test": []}
    saved = {"format_version": 1, "architecture_family": "simple-alignment-core",
             "model": model.state_dict(), "text_embedding": text.state_dict(),
             "config": old_config, "split_ids": split_ids,
             "split_manifest_sha256": hashlib.sha256(
                 json.dumps(split_ids, sort_keys=True).encode()).hexdigest(),
             "initialization": "test"}
    checkpoint = tmp_path / "legacy.pt"
    torch.save(saved, checkpoint)
    loaded, _, resolved, provenance = load_evaluation_checkpoint(checkpoint, "cpu")
    assert (resolved.fusion_mode, resolved.alignment_embedding) == ("none", "context")
    assert provenance["config"]["fusion_mode"] == "context"
    assert provenance["evaluation_compatibility"]["source_fusion_mode"] == "context"
    assert torch.load(checkpoint, map_location="cpu", weights_only=False)["config"] == old_config
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)
