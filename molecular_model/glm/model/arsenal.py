"""Reimplementation of the ARSENAL architecture (Patel & Kundaje 2026, v3; kundajelab/regulatory_lm @ 2c4594f).

Matches the original item by item (parity test: src/tests/test_arsenal_parity.py):
- Input embedding: vocab 6 (A C G T N MASK), padding_idx=4, so the N embedding is always zero.
- 8-layer post-LN encoder: x = LN(x + Attn(x)); x = LN(x + FFN(x)).
  Q/K/V each a Linear with bias; RoPE on all 96 dims of each head, lucidrains interleaved pairing, theta=1e4.
  FFN = Linear(768->3072) -> ReLU -> dropout -> Linear(3072->768) -> dropout; attention and residual dropout 0.1.
- No final LN.
- LM head: Linear(768->768) -> GELU -> LN(eps=1e-12) -> Linear(768->4), not tied to the embedding.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from glm.data.genome import N_OUT, N_TOKEN, VOCAB_SIZE


@dataclass
class ArsenalConfig:
    d_model: int = 768
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 3072
    dropout: float = 0.1
    rope_theta: float = 10000.0


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float):
    """positions: (L,) or (B, L). Returns cos/sin of shape (L, head_dim) or (B, 1, L, head_dim) to broadcast with (B, H, L, hd)."""
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    ang = (positions.float()[..., None] * inv_freq).repeat_interleave(2, dim=-1)
    cos, sin = ang.cos(), ang.sin()
    if positions.ndim == 2:
        cos, sin = cos[:, None], sin[:, None]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved pairing: (x0, x1) -> (x0 cos - x1 sin, x1 cos + x0 sin), as in rotary_embedding_torch."""
    rot = torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)
    return x * cos.to(x.dtype) + rot * sin.to(x.dtype)


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ArsenalConfig):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.dropout = cfg.dropout
        self.q_proj, self.k_proj, self.v_proj = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.attn_proj = nn.Linear(d, d)
        self.linear1, self.linear2 = nn.Linear(d, cfg.d_ff), nn.Linear(cfg.d_ff, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def _heads(self, x):
        b, l, d = x.shape
        return x.view(b, l, self.n_heads, d // self.n_heads).transpose(1, 2)

    def forward(self, x, cos, sin):
        b, l, d = x.shape
        q = apply_rope(self._heads(self.q_proj(x)), cos, sin)
        k = apply_rope(self._heads(self.k_proj(x)), cos, sin)
        v = self._heads(self.v_proj(x))
        p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=p).transpose(1, 2).reshape(b, l, d)
        x = self.norm1(x + F.dropout(self.attn_proj(attn), p, self.training))
        ff = self.linear2(F.dropout(F.relu(self.linear1(x)), p, self.training))
        return self.norm2(x + F.dropout(ff, p, self.training))


class LMHead(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.layernorm = nn.LayerNorm(d, eps=1e-12)
        self.fc2 = nn.Linear(d, N_OUT)

    def forward(self, x):
        return self.fc2(self.layernorm(F.gelu(self.fc1(x))))


class ArsenalLM(nn.Module):
    def __init__(self, cfg: ArsenalConfig = ArsenalConfig()):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(VOCAB_SIZE, cfg.d_model, padding_idx=N_TOKEN)
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.head = LMHead(cfg.d_model)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        """tokens: (B, L) long. positions default 0..L-1. Returns (B, L, 4) logits."""
        if positions is None:
            positions = torch.arange(tokens.shape[1], device=tokens.device)
        cos, sin = rope_cos_sin(positions, self.cfg.d_model // self.cfg.n_heads, self.cfg.rope_theta)
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.head(x)


def load_released_arsenal(state_dict_path: str) -> ArsenalLM:
    """Load the state_dict from helper/convert/arsenal_to_state_dict.py (original ARSENAL keys) into ArsenalLM."""
    src = torch.load(state_dict_path, map_location="cpu", weights_only=True)
    model = ArsenalLM()
    head_dim = model.cfg.d_model // model.cfg.n_heads
    expected_freqs = 1.0 / model.cfg.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    mapped = {}
    for k, v in src.items():
        if k.endswith("rotary_emb.freqs"):
            assert torch.allclose(v, expected_freqs), f"{k} does not match RoPE frequencies for theta={model.cfg.rope_theta}"
            continue
        k = k.replace("input_embedder.vocab_emb.", "embed.").replace("encoder.transformer.", "layers.").replace("decoder.", "head.")
        mapped[k] = v
    model.load_state_dict(mapped, strict=True)
    return model
