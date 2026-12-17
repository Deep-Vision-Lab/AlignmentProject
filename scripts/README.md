# Project scripts

Run commands from the repository root so imports and relative dataset paths resolve correctly.

| Folder | Purpose | Starting points |
| --- | --- | --- |
| [train/](train/) | Training launchers, ablations, and parameter search | [train.sh](train/train.sh), [train_local.sh](train/train_local.sh), [run_optuna.py](train/run_optuna.py), [gpu_ddp_preflight.py](train/gpu_ddp_preflight.py) |
| [eval/](eval/) | Evaluation, mask scoring, confidence calibration, and notebook generation | [mask_quantitative.py](eval/mask_quantitative.py), [review_book_pairs.py](eval/review_book_pairs.py), [trial_report.py](eval/trial_report.py) |
| [data/](data/) | Dataset builders, augmentation, previews, validation, and repair | [organize_real_synthetic_bridge_v3.py](data/organize_real_synthetic_bridge_v3.py), [validate_book_pair_folders.py](data/validate_book_pair_folders.py) |

The root [train.py](../train.py) and [evaluate.py](../evaluate.py) are the main Python entry points. Dataset builders and repair tools can modify datasets; inspect their arguments before running them. Older builder versions are retained for experiment reproducibility.

See [training documentation](../docs/training/README.md), [evaluation documentation](../docs/evaluation/README.md), and [dataset documentation](../docs/data/README.md).
