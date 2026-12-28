"""Modern model backbones for CANO proxy meta-training and architecture-OOD evaluation.

Backbones included:
  1. Llama-3 (Meta 2024): LlamaForCausalLM with RoPE + GQA + SwiGLU + RMSNorm.
  2. Qwen3 (Alibaba 2025): Qwen3ForCausalLM with QK-Norm + RoPE + GQA + SwiGLU + RMSNorm.
  3. ViT-Modern (2024 SigLIP / RoPE-ViT style): Linear PatchEmbed + 2D Pos + Pre-RMSNorm +
     Multi-Head Attention + SwiGLU MLP (zero spatial kernels > 3x3, exact NeuralGraphLlama topology).
  4. ResNet-18 (BatchNorm2d + Residual Skip CNN, 3x3 stem for 64x64 Tiny-ImageNet-200, ~11.2M params).
  5. DiT-Flow (Diffusion Transformer + Rectified Flow Matching, Peebles & Xie 2023 / SD3 & Flux 2024).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Modern LLM Backbones (Llama-3 2024 & Qwen3 2025 via transformers>=4.51)
# ---------------------------------------------------------------------------

def build_llama3(
    vocab_size: int = 50257,
    hidden_size: int = 128,
    intermediate_size: int = 384,
    num_hidden_layers: int = 4,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    max_position_embeddings: int = 512,
):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=max_position_embeddings,
        tie_word_embeddings=True,
    )
    return LlamaForCausalLM(cfg)


def build_qwen3(
    vocab_size: int = 50257,
    hidden_size: int = 128,
    intermediate_size: int = 384,
    num_hidden_layers: int = 4,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 32,
    max_position_embeddings: int = 512,
):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=max_position_embeddings,
        tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(cfg)


# ---------------------------------------------------------------------------
# 2. Modern Vision Transformer (ViT-Modern: PatchLinear + RMSNorm + QK-Norm + SwiGLU)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class ModernAttnBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm Self-Attention + SwiGLU MLP (Llama-3 / Qwen3 / EVA-02 style)."""

    def __init__(self, dim: int, num_heads: int, mlp_dim: int, use_qk_norm: bool = True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_qk_norm = use_qk_norm
        self.input_layernorm = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        self.post_attention_layernorm = RMSNorm(dim)
        self.gate_proj = nn.Linear(dim, mlp_dim, bias=False)
        self.up_proj = nn.Linear(dim, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.o_proj(attn)
        m = self.post_attention_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))
        return x


class ModernViT(nn.Module):
    """2024-style Vision Transformer (Linear Patchify + 2D SinCos Pos + QK-Norm MHSA + SwiGLU)."""

    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 8,
        in_ch: int = 3,
        dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_dim: int = 384,
        num_classes: int = 10,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        n_patches = self.grid_size * self.grid_size
        patch_dim = in_ch * patch_size * patch_size

        self.patch_embed = nn.Linear(patch_dim, dim)
        self.register_buffer("pos_embed", self._sincos_2d(self.grid_size, dim), persistent=False)
        self.blocks = nn.ModuleList([ModernAttnBlock(dim, num_heads, mlp_dim, use_qk_norm=True) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    @staticmethod
    def _sincos_2d(grid: int, dim: int) -> torch.Tensor:
        assert dim % 4 == 0
        d = dim // 4
        omega = torch.exp(-math.log(10000.0) * torch.arange(d, dtype=torch.float32) / d)
        pos = torch.arange(grid, dtype=torch.float32)
        gy, gx = torch.meshgrid(pos, pos, indexing="ij")
        out_y = gy.reshape(-1, 1) * omega.unsqueeze(0)
        out_x = gx.reshape(-1, 1) * omega.unsqueeze(0)
        emb = torch.cat([out_y.sin(), out_y.cos(), out_x.sin(), out_x.cos()], dim=1)
        return emb.unsqueeze(0)  # (1, N, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.patch_size
        # (B, C, H/p, p, W/p, p) -> (B, N, C*p*p)
        patches = x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(B, -1, C * p * p)
        h = self.patch_embed(patches) + self.pos_embed.to(dtype=x.dtype)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h).mean(dim=1)  # Global average pooling (SigLIP / modern ViT standard)
        return self.head(h)


def build_vit_modern(img_size: int = 128, patch_size: int = 8, dim: int = 128, depth: int = 4,
                     num_heads: int = 4, mlp_dim: int = 384, num_classes: int = 10):
    return ModernViT(
        img_size=img_size, patch_size=patch_size, dim=dim, depth=depth,
        num_heads=num_heads, mlp_dim=mlp_dim, num_classes=num_classes,
    )


# ---------------------------------------------------------------------------
# 3. ResNet-18 (Standard 3x3-stem Residual + BatchNorm2d CNN for 64x64 Tiny-ImageNet)
# ---------------------------------------------------------------------------

def build_resnet18(num_classes: int = 200):
    from torchvision.models import resnet18

    net = resnet18(weights=None, num_classes=num_classes)
    # Standard 64x64 / CIFAR / Tiny-ImageNet 3x3 stem (zero 7x7 spatial truncation, better accuracy)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net


# ---------------------------------------------------------------------------
# 4. DiT-Flow (Diffusion Transformer + Rectified Flow Matching, SD3 / Flux paradigm)
# ---------------------------------------------------------------------------

class DiTFlow(nn.Module):
    """Conditional Diffusion Transformer predicting Rectified Flow velocity v(x_t, t, y) = x_1 - x_0."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_ch: int = 3,
        dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_dim: int = 384,
        num_classes: int = 10,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_ch = in_ch
        self.grid_size = img_size // patch_size
        patch_dim = in_ch * patch_size * patch_size

        self.patch_embed = nn.Linear(patch_dim, dim)
        self.register_buffer("pos_embed", ModernViT._sincos_2d(self.grid_size, dim), persistent=False)
        self.time_mlp = nn.Sequential(
            nn.Linear(64, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.class_emb = nn.Embedding(num_classes, dim)
        self.blocks = nn.ModuleList([ModernAttnBlock(dim, num_heads, mlp_dim, use_qk_norm=True) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.unpatch = nn.Linear(dim, patch_dim)
        # Zero-init final projection (standard DiT / AdaLN-Zero practice)
        nn.init.zeros_(self.unpatch.weight)
        nn.init.zeros_(self.unpatch.bias)

    @staticmethod
    def _time_embed(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0) * 1000.0
        return torch.cat([args.sin(), args.cos()], dim=-1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x_t.shape
        p = self.patch_size
        g = self.grid_size
        patches = x_t.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(B, g * g, C * p * p)
        cond = self.time_mlp(self._time_embed(t, 64).to(x_t.dtype)) + self.class_emb(y)
        h = self.patch_embed(patches) + self.pos_embed.to(x_t.dtype) + cond.unsqueeze(1)
        for blk in self.blocks:
            h = blk(h)
        out = self.unpatch(self.norm(h))  # (B, g*g, C*p*p)
        out = out.view(B, g, g, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)
        return out


def build_dit_flow(img_size: int = 32, patch_size: int = 4, dim: int = 128, depth: int = 4,
                   num_heads: int = 4, mlp_dim: int = 384, num_classes: int = 10):
    return DiTFlow(
        img_size=img_size, patch_size=patch_size, dim=dim, depth=depth,
        num_heads=num_heads, mlp_dim=mlp_dim, num_classes=num_classes,
    )


# ---------------------------------------------------------------------------
# 5. DeepSeek-MoE (2024-2025: RoPE + GQA + Shared Expert + Top-2 Routed Experts)
# ---------------------------------------------------------------------------

def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: (B, H, T, D); cos, sin: (1, 1, T, D/2)
    def _rot(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return _rot(q), _rot(k)


class _RotaryCache(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 1024, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def get(self, seq_len: int, dtype: torch.dtype):
        return self.cos[:, :, :seq_len, :].to(dtype), self.sin[:, :, :seq_len, :].to(dtype)


class _SwiGLUExpert(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DeepSeekMoEBlock(nn.Module):
    """RoPE + GQA Attention + DeepSeek-V2/V3 Sparse Top-2 MoE with Always-On Shared Expert."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, expert_dim: int, n_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.n_experts = n_experts
        self.top_k = top_k

        self.input_layernorm = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dim, bias=False)

        self.post_attention_layernorm = RMSNorm(dim)
        self.shared_expert = _SwiGLUExpert(dim, expert_dim)
        self.router = nn.Linear(dim, n_experts, bias=False)
        self.experts = nn.ModuleList([_SwiGLUExpert(dim, expert_dim) for _ in range(n_experts)])

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, T, D = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))

        m = self.post_attention_layernorm(x)
        # Shared expert + Top-K sparse routed experts
        shared_out = self.shared_expert(m)
        logits = self.router(m)  # (B, T, E)
        probs = F.softmax(logits.float(), dim=-1)
        top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(m.dtype)

        # Load-balancing auxiliary loss (Switch / DeepSeek standard)
        one_hot = F.one_hot(top_idx, self.n_experts).float().sum(dim=-2) / self.top_k
        aux_loss = self.n_experts * (probs.mean(dim=(0, 1)) * one_hot.mean(dim=(0, 1))).sum()

        flat_m = m.reshape(-1, D)
        flat_idx = top_idx.reshape(-1, self.top_k)
        flat_w = top_w.reshape(-1, self.top_k)
        routed_out = torch.zeros_like(flat_m)
        for ei, exp in enumerate(self.experts):
            mask = (flat_idx == ei)
            if not mask.any():
                continue
            tok_ids, slot_ids = mask.nonzero(as_tuple=True)
            w_e = flat_w[tok_ids, slot_ids].unsqueeze(-1)
            routed_out.index_add_(0, tok_ids, exp(flat_m[tok_ids]) * w_e)

        x = x + shared_out + routed_out.view(B, T, D)
        return x, aux_loss


class DeepSeekMoELM(nn.Module):
    """DeepSeek-MoE Causal LM (RoPE + GQA + Shared Expert + 4 Top-2 Routed Experts)."""

    def __init__(
        self,
        vocab_size: int = 50257,
        dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        expert_dim: int = 128,
        n_experts: int = 4,
        top_k: int = 2,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.rope = _RotaryCache(dim // num_heads, max_seq_len)
        self.layers = nn.ModuleList([
            DeepSeekMoEBlock(dim, num_heads, num_kv_heads, expert_dim, n_experts=n_experts, top_k=top_k)
            for _ in range(depth)
        ])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.embed_tokens.weight  # weight tying

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self.rope.get(T, x.dtype)
        aux_total = x.new_zeros(())
        for layer in self.layers:
            x, aux = layer(x, cos, sin)
            aux_total = aux_total + aux
        logits = self.lm_head(self.norm(x))
        if labels is None:
            return logits
        ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        total = ce + 0.01 * (aux_total / len(self.layers))
        return type("Out", (), {"loss": total, "ce_loss": ce, "logits": logits})()


def build_deepseek_moe(vocab_size: int = 50257, max_seq_len: int = 512):
    return DeepSeekMoELM(
        vocab_size=vocab_size, dim=128, depth=4, num_heads=4, num_kv_heads=2,
        expert_dim=128, n_experts=4, top_k=2, max_seq_len=max_seq_len,
    )


# ---------------------------------------------------------------------------
# 6. ModernBERT (Answer.AI Dec 2024: Bidirectional RoPE + GeGLU + Pre-RMSNorm MLM)
# ---------------------------------------------------------------------------

class ModernBERTBlock(nn.Module):
    """Bidirectional RoPE Attention + GeGLU FFN (ModernBERT 2024 architecture)."""

    def __init__(self, dim: int, num_heads: int, mlp_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_norm = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.mlp_norm = RMSNorm(dim)
        self.wi_gate = nn.Linear(dim, mlp_dim, bias=False)
        self.wi_up = nn.Linear(dim, mlp_dim, bias=False)
        self.wo = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        m = self.mlp_norm(x)
        x = x + self.wo(F.gelu(self.wi_gate(m)) * self.wi_up(m))
        return x


class ModernBERTMLM(nn.Module):
    """ModernBERT Masked Language Model (vocab_size = 50257 + 1 [MASK] token = 50258)."""

    def __init__(
        self,
        vocab_size: int = 50258,
        dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_dim: int = 384,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.rope = _RotaryCache(dim // num_heads, max_seq_len)
        self.layers = nn.ModuleList([ModernBERTBlock(dim, num_heads, mlp_dim) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.head_proj = nn.Linear(dim, dim, bias=False)
        self.head_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.apply(DeepSeekMoELM._init_weights)
        self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self.rope.get(T, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        h = self.head_norm(F.gelu(self.head_proj(self.norm(x))))
        logits = self.lm_head(h)
        if labels is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
        return type("Out", (), {"loss": loss, "ce_loss": loss, "logits": logits})()


def build_modernbert(vocab_size: int = 50258, max_seq_len: int = 512):
    return ModernBERTMLM(
        vocab_size=vocab_size, dim=128, depth=4, num_heads=4, mlp_dim=384, max_seq_len=max_seq_len,
    )


# ---------------------------------------------------------------------------
# 7. ConvNeXt-V2 (Meta 2023-2024: Depthwise Conv + LayerNorm + GRN + Inverted Bottleneck)
# ---------------------------------------------------------------------------

class _GRN(nn.Module):
    """Global Response Normalization (ConvNeXt-V2, CVPR 2023) with 1D channel parameters."""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, W, C)
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """ConvNeXt-V2 Block: 3x3 Depthwise Conv + LayerNorm + 4x Inverted Bottleneck + GELU + GRN."""

    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.grn = _GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # NCHW -> NHWC
        x = self.norm(x)
        x = F.gelu(self.pwconv1(x))
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)  # NHWC -> NCHW
        return residual + x


class _LayerNorm2d(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ConvNeXtV2(nn.Module):
    """ConvNeXt-V2-Atto/Nano (LayerNorm + 3x3 Depthwise + GRN + Residual, zero BatchNorm)."""

    def __init__(self, in_ch: int = 3, num_classes: int = 10, dims=(64, 128, 256, 384), depths=(2, 2, 3, 2)):
        super().__init__()
        # Two 3x3 stride-2 stem layers (128x128 -> 32x32, every kernel <= 3x3)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, dims[0] // 2, kernel_size=3, stride=2, padding=1),
            _LayerNorm2d(dims[0] // 2),
            nn.GELU(),
            nn.Conv2d(dims[0] // 2, dims[0], kernel_size=3, stride=2, padding=1),
            _LayerNorm2d(dims[0]),
        )
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(len(dims)):
            self.stages.append(nn.Sequential(*[ConvNeXtV2Block(dims[i]) for _ in range(depths[i])]))
            if i < len(dims) - 1:
                self.downsamples.append(nn.Sequential(
                    _LayerNorm2d(dims[i]),
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                ))
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)
        x = self.norm(x.mean(dim=(-2, -1)))
        return self.head(x)


def build_convnextv2(num_classes: int = 10):
    return ConvNeXtV2(in_ch=3, num_classes=num_classes, dims=(64, 128, 256, 384), depths=(2, 2, 3, 2))
