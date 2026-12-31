# CANO: Cross-Layer Adaptive Neural Operator

Official implementation and all twelve pretrained controller checkpoints for **Cross-Layer Adaptive Neural Operator (CANO)** — a frozen 53K-parameter recurrent neural controller that dynamically reallocates layer-wise learning rates and optimizer-native coefficients for both **AdamW** and **Muon**.

> **TL;DR:** CANO zero-shot accelerates AdamW (0.21B–2.97B, 18/18 seeds) and Muon (0.21B–1.92B, 15/18 seeds) on FineWeb-Edu LLM pretraining via a frozen 53K-parameter recurrent controller (`0.16%–1.02%` step overhead on an isolated H200, zero FlashAttention second-order backward incompatibility). Symmetric ablations reveal an **optimizer-dependent mechanistic split**: lightweight $O(M)$ global coupling (`GRU + pooling`) suffices under elementwise AdamW, whereas our ES-trained spectral Muon controller requires cross-layer self-attention to remain stable on non-QK-norm decoders.

<p align="center">
  <img src="docs/architecture.png" alt="CANO architecture" width="92%">
</p>

## Key Highlights

- **Optimizer-native control (AdamW & Muon):** Preserves the exact update rules of AdamW and Newton–Schulz Muon while dynamically emitting per-matrix learning-rate multipliers (with exact geometric-mean conservation $\bigl(\prod_{i=1}^M m_i\bigr)^{1/M} = 1$), momentum/decay coefficients, and pooled auxiliary multipliers for embeddings and normalization layers.
- **Low meta-compute & sub-1% runtime overhead:** Meta-trained on five short proxy tasks (412 tiny LM + 403 CNN rollouts; `0.33–0.38 EFLOPs` LM compute) and deployed completely frozen with a 50-step refresh interval — adding `0.16%–1.02%` step overhead (mean `0.42%`) on an isolated NVIDIA H200 while lowering final validation perplexity across all `12/12` EMA, `12/12` Raw and `12/12` Rate+ comparisons on Qwen3-0.6B and vocabulary-adapted Llama 3.2 1B.
- **Complete symmetric ablation suite (10 dedicated + 2 exploratory vision checkpoints):** Includes full, attention-free (`GRU + pooling`), `Matrix only`, and `Auxiliary only` controllers for both AdamW and Muon, plus exploratory zero-sync convolutional vision controllers (`CANO-Conv`).

## Repository Structure

```text
CANO/
├── cano/
│   ├── api.py             # High-level loader (`load_operator`) and drop-in `make_optimizer`
│   ├── dedicated.py       # CANO AdamW / Muon operators, optimizers, and ES meta-training
│   ├── conv.py            # Exploratory CANO-Conv zero-sync vision controllers and ES meta-training
│   ├── spectral.py        # Batched 5-step Newton-Schulz orthogonalization & parameter partitioning
│   ├── utils.py           # Shared utilities, baseline FastBatchedMuon, TailWeightEMA
│   └── modern_models.py   # Llama-3 / Qwen-3 model builders for proxy meta-training
├── checkpoints/           # All 12 pretrained CANO checkpoints (~2.6 MB total) + SHA256SUMS.txt
├── docs/                  # Architecture diagram
├── examples/              # Runnable PyTorch quickstart
├── scripts/               # Reference benchmark, exclusive H200 timing, dedup audit & data prep drivers
└── tests/                 # Unit tests for strict loading, SHA-256, conservation, masks, NaN guard & all 12 steps
```

## Pretrained Checkpoints

All twelve pretrained CANO checkpoints are bundled under [`checkpoints/`](checkpoints/) with verified SHA-256 digests in [`checkpoints/SHA256SUMS.txt`](checkpoints/SHA256SUMS.txt):

| Alias | Checkpoint File | Optimizer | Architecture / Role | Params |
| --- | --- | --- | --- | ---: |
| `adamw` | `cano_adamw_full.pt` | AdamW | Full CANO (GRU + cross-layer attention + centring + aux) | 53,371 |
| `muon` | `cano_muon_full.pt` | Muon | Full CANO (GRU + cross-layer attention + centring + aux) | 53,371 |
| `gru` | `cano_adamw_gru.pt` | AdamW | **GRU + pooling** (no attention; lightweight global coupling) | 52,987 |
| `adamw_mat_only` | `cano_adamw_mat_only.pt` | AdamW | Ablation: full attention + matrix centring ($\text{aux}\equiv 1$) | 53,371 |
| `aux_only` | `cano_adamw_aux_only.pt` | AdamW | Ablation: recurrent + pooled auxiliary head only | 52,987 |
| `center_only` | `cano_adamw_center_only.pt` | AdamW | Ablation: centred MLP (no recurrence, no attention) | 52,987 |
| `indep_gru` | `cano_adamw_indep_gru.pt` | AdamW | Ablation: independent per-matrix GRU (no global coupling) | 52,987 |
| `muon_gru` | `cano_muon_gru.pt` | Muon | Ablation: Muon GRU + pooling (no cross-layer attention) | 52,987 |
| `muon_mat_only` | `cano_muon_mat_only.pt` | Muon | Ablation: Muon full attention + matrix centring ($\text{aux}\equiv 1$) | 53,371 |
| `muon_aux_only` | `cano_muon_aux_only.pt` | Muon | Ablation: Muon recurrent + pooled auxiliary head only | 52,987 |
| `conv_adamw` | `cano_conv_adamw.pt` | AdamW | Exploratory zero-sync convolutional vision controller | 53,420 |
| `conv_muon` | `cano_conv_muon.pt` | Muon | Exploratory zero-sync convolutional vision controller | 53,420 |

## Installation

Requires Python 3.9/3.10+ and PyTorch 2.2+ (paper benchmarks ran on NVIDIA H200 141 GB with PyTorch 2.6+/2.8+cu128, CUDA 12.x, FlashAttention/SDPA, `transformers` 4.x):

```bash
git clone https://github.com/flyben97/CANO.git
cd CANO
pip install -e .
```

Optional extras for LLM proxy meta-training, vision models, or tests:

```bash
pip install -e ".[llm,vision,test]"
```

## Quick Start

### Drop-in PyTorch training

```python
import torch
from torch import nn
from cano import make_optimizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 8)).to(device)

# Choose any bundled CANO checkpoint alias (e.g. "adamw", "muon", "gru", "conv_muon")
optimizer = make_optimizer(
    model,
    checkpoint="muon",     # or "adamw" / "gru"
    lr=1e-3,
    weight_decay=0.01,
    refresh_every=50,
    device=device,
)

for step in range(100):
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.mse_loss(model(torch.randn(16, 32, device=device)), torch.randn(16, 8, device=device))
    loss.backward()
    optimizer.step()
```

Run the included quickstart script directly:

```bash
python examples/train_quickstart.py --checkpoint adamw
python examples/train_quickstart.py --checkpoint muon
python examples/train_quickstart.py --checkpoint gru
python examples/train_quickstart.py --checkpoint conv_muon
```

### Cosine learning-rate schedule

Update the scheduled learning rate each step via `optimizer.set_schedule_lr(cur_lr)` — CANO automatically preserves its learned per-matrix multipliers and auxiliary scaling around `cur_lr`.

### Running tests

```bash
pytest
```

## Meta-Training CANO Controllers

To reproduce leak-free ES meta-training on short proxy rollouts (`.npy` token arrays + torchvision root):

```bash
# Dedicated AdamW or Muon controller (--ablation-mode: full / gru / mat_only / aux_only / center_only / indep_gru)
python -m cano.dedicated --opt-mode adamw --ablation-mode full --out-dir ./checkpoints_out \
  --lm1b-train /path/to/lm1b_train.npy --lm1b-val /path/to/lm1b_val.npy \
  --wiki-train /path/to/wiki_train.npy --wiki-val /path/to/wiki_val.npy \
  --vision-root ./data

python -m cano.dedicated --opt-mode muon --ablation-mode full --out-dir ./checkpoints_out \
  --lm1b-train /path/to/lm1b_train.npy --lm1b-val /path/to/lm1b_val.npy \
  --wiki-train /path/to/wiki_train.npy --wiki-val /path/to/wiki_val.npy \
  --vision-root ./data

# Exploratory vision-specialized CANO-Conv controller
python -m cano.conv --opt-mode muon --out-dir ./checkpoints_out --vision-root ./data
```

## Citation

If you find CANO useful in your research, please cite our paper (preprint / arXiv / DOI: *Coming soon*):

```bibtex
@article{gao2026cano,
  title   = {Cross-Layer Adaptive Neural Operator},
  author  = {Gao, Ben and Liang, Feng and Li, Yanchao and Zhang, Situo and Cheng, Yifei and Su, Zhixuan and Li, Penghui and Xie, Jiaqing and Wan, Haiyuan and Li, Yuqiang and Qi, Biqing and Wang, Shijie},
  year    = {2026},
  journal = {Preprint (Coming soon)},
  doi     = {Coming soon},
  url     = {https://github.com/flyben97/CANO}
}
```

## License

This project is released under the [MIT License](LICENSE).
