# Notebooks

Active notebooks live in [evaluation/](evaluation/). Start with its [usage instructions](evaluation/README.md). Each `evaluation_<run>.ipynb` targets one training checkpoint; `comparison_*.ipynb` compares experiment families.

| Notebook family | Purpose |
| --- | --- |
| `evaluation_E*.ipynb` | Context and character/font experiments |
| `evaluation_G*.ipynb` | Gated residual and GRU experiments |
| `evaluation_preproc_*.ipynb` | Preprocessing ablations |
| Other `evaluation_*.ipynb` | Named dataset, font, DTW, and fine-tuning runs |
| `comparison_*.ipynb` | Comparisons across a family of runs |

[evaluation_support.py](evaluation_support.py) supplies shared diagnostics. Notebook locations are retained because builders and regression tests depend on them. Checkpoints are under `Weights/`; notebooks print their configured result directory.

Historical combined notebooks live in the [evaluation archive](../Archive/evaluation_pre_reorganization_20261208/README.md). Experiment descriptions are indexed under [docs/experiments/](../docs/experiments/README.md).
