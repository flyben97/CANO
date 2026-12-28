# CANO: Cross-Layer Adaptive Neural Operator

Official implementation and pretrained controller checkpoints for **Cross-Layer Adaptive Neural Operator (CANO)** — a frozen 53K-parameter recurrent neural controller that dynamically reallocates layer-wise learning rates and optimizer-native coefficients for both **AdamW** and **Muon**.

> **TL;DR:** CANO zero-shot accelerates AdamW and Muon on 0.6B–1B LLMs via a frozen 53K-parameter recurrent controller (`<0.7%` step overhead), while controlled ablations prove that lightweight $O(M)$ global coupling (per-matrix recurrence + zero-mean log-rate centring + pooled auxiliary scaling) suffices without pairwise cross-layer self-attention.

<p align="center">
  <img src="docs/architecture.png" alt="CANO architecture" width="92%">
</p>

## Key Highlights

- **Optimizer-native control (AdamW & Muon):** Preserves the exact update geometry of AdamW and Newton–Schulz Muon while dynamically emitting per-matrix learning-rate multipliers (with exact geometric-mean conservation $\bigl(\prod_{i=1}^M m_i\bigr)^{1/M} = 1$), momentum/decay coefficients, and pooled auxiliary multipliers for embeddings and normalization layers.
- **Zero-shot transfer at minimal overhead:** Meta-trained solely on short proxy tasks (600–800 steps via evolution strategies) and deployed completely frozen with a 50-step refresh interval — adding only `0.62%` mean wall-clock overhead on 0.6B–1B LLM pretraining while lowering final validation perplexity in all `36/36` paired comparisons on Qwen3-0.6B and vocabulary-adapted Llama 3.2 1B.
- **Lightweight global coupling (`GRU + pooling`):** Includes the attention-free `cano_adamw_gru.pt` controller (52,987 parameters), which matches full CANO on Qwen3-0.6B and outperforms it on all three Llama 3.2 1B seeds.
- **Dedicated vision controllers (`CANO-Conv`):** Zero-sync convolutional controllers with depthwise-safe parameter routing for CNN architectures.

## Repository Structure

```text
CANO/
├── cano/
│   ├── api.py             # High-level loader (`load_operator`) and drop-in `make_optimizer`
│   ├── dedicated.py       # CANO AdamW / Muon operators, optimizers, and ES meta-training
│   ├── conv.py            # CANO-Conv zero-sync vision controllers and ES meta-training
│   ├── spectral.py        # Batched 5-step Newton-Schulz orthogonalization & parameter partitioning
│   ├── utils.py           # Shared utilities, baseline FastBatchedMuon, TailWeightEMA
│   └── modern_models.py   # Llama-3 / Qwen-3 model builders for proxy meta-training
├── checkpoints/           # All 8 pretrained CANO checkpoints (~1.8 MB total) + SHA256SUMS.txt
├── docs/                  # Architecture diagram
├── examples/              # Runnable PyTorch quickstart
└── tests/                 # Unit tests for strict checkpoint loading, conservation, and optimizer steps
```

## Pretrained Checkpoints

All eight pretrained CANO checkpoints are bundled under [`checkpoints/`](checkpoints/) with verified digests in [`checkpoints/SHA256SUMS.txt`](checkpoints/SHA256SUMS.txt):

| Alias | Checkpoint File | Optimizer | Architecture / Role | Params |
| --- | --- | --- | --- | ---: |
| `adamw` | `cano_adamw_full.pt` | AdamW | Full CANO (GRU + cross-layer attention + centring + aux) | 53,371 |
| `muon` | `cano_muon_full.pt` | Muon | Full CANO (GRU + cross-layer attention + centring + aux) | 53,371 |
| `gru` | `cano_adamw_gru.pt` | AdamW | **GRU + pooling** (no attention; lightweight global coupling) | 52,987 |
| `aux_only` | `cano_adamw_aux_only.pt` | AdamW | Ablation: recurrent + pooled auxiliary head only | 52,987 |
| `center_only` | `cano_adamw_center_only.pt` | AdamW | Ablation: centred MLP (no recurrence, no attention) | 52,987 |
| `indep_gru` | `cano_adamw_indep_gru.pt` | AdamW | Ablation: independent per-matrix GRU (no global coupling) | 52,987 |
| `conv_adamw` | `cano_conv_adamw.pt` | AdamW | Dedicated zero-sync convolutional controller | 53,420 |
| `conv_muon` | `cano_conv_muon.pt` | Muon | Dedicated zero-sync convolutional controller | 53,420 |

## Installation

Requires Python 3.10+ and PyTorch 2.2+:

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

# Choose any bundled CANO checkpoint alias:
# "adamw", "muon", "gru" (lightweight attention-free), "conv_adamw", "conv_muon"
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

To reproduce leak-free ES meta-training on short proxy rollouts:

```bash
# Dedicated AdamW or Muon controller (--ablation-mode: full / gru / indep_gru / center_only / aux_only)
python -m cano.dedicated --opt-mode adamw --ablation-mode full --out-dir ./checkpoints_out \
  --lm1b-train /path/to/lm1b_train.bin --lm1b-val /path/to/lm1b_val.bin \
  --wiki-train /path/to/wiki_train.bin --wiki-val /path/to/wiki_val.bin

python -m cano.dedicated --opt-mode muon --ablation-mode full --out-dir ./checkpoints_out \
  --lm1b-train /path/to/lm1b_train.bin --lm1b-val /path/to/lm1b_val.bin \
  --wiki-train /path/to/wiki_train.bin --wiki-val /path/to/wiki_val.bin

# Vision-specialized CANO-Conv controller
python -m cano.conv --opt-mode muon --out-dir ./checkpoints_out --vision-root ./data
```

## Citation

If you find CANO useful in your research, please cite our paper (preprint / arXiv / DOI: *Coming soon*):

```bibtex
@article{gao2026cano,
  title   = {Cross-Layer Adaptive Neural Operator},
  author  = {Gao, Ben and Liang, Feng and Li, Yanchao and Zhang, Situo and Cheng, Yifei and Su, Zhixuan and Xie, Jiaqing and Wan, Haiyuan and Li, Yuqiang and Qi, Biqing and Wang, Shijie},
  year    = {2026},
  journal = {Preprint (Coming soon)},
  doi     = {Coming soon},
  url     = {https://github.com/flyben97/CANO}
}
```

## License

This project is released under the [MIT License](LICENSE).
