# Evaluation archive (8 December 2026)

This directory preserves the evaluation state before the single-run notebook reorganization.

- `notebooks_and_scripts.tar` contains the original `notebooks/` and `scripts/eval/` trees. SHA-256: `a30ffa15b6877f3d1733e41d2f7dfb582bc8232dfd46660a944de1e849f375fa`.
- `Results_Evaluation/` is the original `Results/Evaluation/` tree, moved intact locally. Its Optuna studies, caches, and results are versioned as `Results_Evaluation.tar.xz` through Git LFS. SHA-256: `5d5ade8be06cb64fe014267ade4f437f9787578d6d23a151250c08149779c589`.
- The old top-level notebooks and retired one-off scripts were also moved here individually for convenient access.

Restore a file with `tar -xf Archive/evaluation_pre_reorganization_20261208/notebooks_and_scripts.tar <path>` from the repository root, or copy it from this directory. Keep the archived evaluation results separate from new single-run outputs.
