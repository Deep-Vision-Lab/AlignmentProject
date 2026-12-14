# G0–G3 gated residual and GRU adversarial ablation

Branch: `gated-residual-gru-adversarial`. The character alignment path remains
ResNet18 → local relative-bias Transformer → 96D character projection →
L2-normalized character vectors. The independent 32D font projection and its
masked-mean ordinary classifier are unchanged. Font heads are absent from
image-to-image matching.

Each Transformer block computes `y = x + alpha * attention(norm1(x))` and
`out = y + beta * ffn(norm2(y))`. When disabled, alpha and beta are exact
constants of 1.0 and old checkpoint keys remain unchanged. When enabled,
each layer owns two scalar parameters initialized to 0.1. The epoch history
records their values, gradient norms, and valid-token activation norms.

G0 and G1 use the original window adversarial head. G2 and G3 select eligible
character windows in RTL reading order, apply GRL once to the resulting 96D
sequence, pack it by exact length, and classify the final unidirectional GRU
hidden state. The GRU and classifier minimize CE normally; only the gradient
entering the character encoder is reversed. Empty eligible lines are excluded
from CE. The ordinary font head still uses masked mean pooling of 32D font
features. Losses, negative sampling, dataset split seed, domain balancing,
optimizer, and 20-epoch duration match the existing E7 setup.

| Variant | Learnable gates | Adversarial font pooling |
|---|---|---|
| G0 | off | window |
| G1 | on | window |
| G2 | off | GRU line |
| G3 | on | GRU line |

Run one command per depth (1, 3, 5). The launcher snapshots all local Python
source and training scripts into `Results/SourceSnapshots/<run_name>` before
submission, checks its SHA256 manifest on the compute node, and saves weights
under `Weights/<run_name>`. The snapshot is local and ignored by Git. The
dataset is read from the original absolute `DataSet/ArabicData2` path. Each
SLURM job uses two RTX 4090 GPUs, DDP, BF16, batch size 2 per GPU, P3475 and
P400, and the `manucripts_align` Conda environment. No job is submitted by
creating notebooks or running tests.

```bash
RUN_NAME=g0_depth1 bash scripts/train/run_gated_gru_ablation.sh G0 1
RUN_NAME=g0_depth3 bash scripts/train/run_gated_gru_ablation.sh G0 3
RUN_NAME=g0_depth5 bash scripts/train/run_gated_gru_ablation.sh G0 5
RUN_NAME=g1_depth1 bash scripts/train/run_gated_gru_ablation.sh G1 1
RUN_NAME=g1_depth3 bash scripts/train/run_gated_gru_ablation.sh G1 3
RUN_NAME=g1_depth5 bash scripts/train/run_gated_gru_ablation.sh G1 5
RUN_NAME=g2_depth1 bash scripts/train/run_gated_gru_ablation.sh G2 1
RUN_NAME=g2_depth3 bash scripts/train/run_gated_gru_ablation.sh G2 3
RUN_NAME=g2_depth5 bash scripts/train/run_gated_gru_ablation.sh G2 5
RUN_NAME=g3_depth1 bash scripts/train/run_gated_gru_ablation.sh G3 1
RUN_NAME=g3_depth3 bash scripts/train/run_gated_gru_ablation.sh G3 3
RUN_NAME=g3_depth5 bash scripts/train/run_gated_gru_ablation.sh G3 5
```

Open `notebooks/evaluation/evaluation_G0_depth1.ipynb` (and the corresponding
file for each run) after its checkpoint exists. Set `CHECKPOINT_KIND` to `best`
or `latest`, choose MPS/CPU/CUDA, and provide reviewed masks if available.
The notebook reads only its one checkpoint. It reports unavailable mask metrics
when reviewed annotations do not exist. After all individual evaluations, run
`notebooks/evaluation/comparison_G0_G3.ipynb` for a common-split summary.
The comparison rejects differing saved split identities and never promotes
pseudo-label metrics to reviewed alignment accuracy.
