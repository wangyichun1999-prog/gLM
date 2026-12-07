"""Port of GPN-Star (Ye et al., Nature 2026) into glm (from E102, G1): modules map one-to-one onto the released weights; no transformers / gpn dependency.

Reference source: src/third_party/gpn (songlab-cal/gpn, commit dc5fd287599f2955a79d010bca0e0f7f8178c67e, src/gpn/star/model.py).
Inputs (glm.data.msa): input_ids (B, L, T) target-row tokens (T = 1, human only, at inference); source_ids (B, L, N) MSA columns; target_species (B, T).
Per layer (post-LN): row attention (q / k from the human row, RoPE), column cross-attention to C clade tokens (FIRE bias, own clade masked), FFN.
Optional conditioning (G1): d_cond > 0 adds a zero-initialized adaLN modulation per layer; column attention and CladePool are algebraically equivalent rewrites for speed.
"""
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

VOCAB = "-ACGT?"
GAP, MASK = 0, 5
COMPLEMENT = [0, 4, 3, 2, 1, 5]


@dataclass
class GPNStarConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    embedding_size: int
    layer_norm_eps: float
    hidden_dropout_prob: float
    attention_probs_dropout_prob: float
    clade_thres: float
    max_evol_dist: float
    max_position_embeddings: int
    time_scale: int = 1  # time_enc = "fire_<scale>"
    vocab_size: int = 6
    d_cond: int = 0  # > 0: zero-initialized adaLN modulation per layer (G1)

    @classmethod
    def from_json(cls, path: Path, **over) -> "GPNStarConfig":
        c = json.loads(Path(path).read_text())
        enc, scale = c["time_enc"].split("_")
        assert enc == "fire" and not c["rotary_value"] and c["hidden_act"] == "gelu" and c["vocab_size"] == 6, c
        keys = ["hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "embedding_size", "layer_norm_eps",
                "hidden_dropout_prob", "attention_probs_dropout_prob", "clade_thres", "max_evol_dist", "max_position_embeddings"]
        return cls(**{k: c[k] for k in keys}, time_scale=int(scale), **over)


class PhyloInfo:
    """pairwise (N, N) inter-species evolutionary distances; in_clade (N,) distance of each species to its clade MRCA; clade = connected component with distance <= thres,
    numbered by the smallest species index in the component (= networkx.connected_components order, GPNStarPhyloInfo.cluster_clades)."""

    def __init__(self, phylo_dir: Path, thres: float):
        self.pairwise = np.load(Path(phylo_dir) / "pairwise.npy")
        self.in_clade = np.load(Path(phylo_dir) / "in_clade.npy")
        n = len(self.pairwise)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        ii, jj = np.nonzero(np.triu(self.pairwise <= thres, k=1))
        for i, j in zip(ii, jj):
            parent[find(i)] = find(j)
        roots: dict[int, int] = {}
        self.labels = np.array([roots.setdefault(find(i), len(roots)) for i in range(n)])
        self.n_clades = len(roots)
        self.max_dist = float(self.pairwise.max())


class FIRE(nn.Module):
    """FIRE-style evolutionary-time bias: d -> log(c*d + 1) / log(c*d_max + 1) -> MLP(1 -> 32 -> 1), shared by all heads."""

    def __init__(self, max_dist: float):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(100.0))
        self.mlp = nn.Sequential(nn.Linear(1, 32, bias=False), nn.SiLU(), nn.Linear(32, 1, bias=False))
        self.max_dist = max_dist

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        c = self.c.clamp(min=0)
        x = torch.log(c * d.float() + 1) / torch.log(c * self.max_dist + 1)
        return self.mlp(x[..., None]).squeeze(-1)


class CladePool(nn.Module):
    """Per column: N species -> C clade tokens (B, L, C, H)."""

    def __init__(self, cfg: GPNStarConfig, info: PhyloInfo):
        super().__init__()
        h, self.a = cfg.hidden_size, cfg.num_attention_heads // 2
        self.d = h // cfg.num_attention_heads
        self.attn_w = nn.Embedding(cfg.vocab_size, self.a)
        self.value = nn.Embedding(cfg.vocab_size, self.a * self.d)
        self.ffn = nn.Linear(self.a * self.d, h)
        self.single = nn.Embedding(cfg.vocab_size, h)
        self.fire = FIRE(info.max_dist)
        self.p_drop = cfg.attention_probs_dropout_prob
        sizes = np.bincount(info.labels, minlength=info.n_clades)
        self.register_buffer("onehot", torch.tensor(np.eye(info.n_clades, dtype=np.float32)[info.labels]), persistent=False)  # (N, C)
        self.register_buffer("in_clade", torch.tensor(info.in_clade * cfg.time_scale, dtype=torch.float32), persistent=False)
        self.register_buffer("single_species", torch.tensor([int(np.flatnonzero(info.labels == k)[0]) for k in range(info.n_clades)]),
                             persistent=False)  # first species of each clade (single-species clades look up with it)
        self.register_buffer("is_single", torch.tensor(sizes == 1), persistent=False)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        b, l, n = src.shape
        bias = self.fire(self.in_clade)  # (N,)
        ew = torch.exp(bias - bias.max())  # exp(FIRE) per species (common factor within a clade cancels in the softmax)
        oh = F.one_hot(src.long(), 6).to(ew.dtype)  # (B, L, N, V)
        if self.training and self.p_drop > 0:
            # the original applies dropout to (B, L, head, species) attention probs: Z is unaffected, each species in the numerator gets mask / (1 - p)
            keep = (torch.rand(b, l, n, self.a, device=src.device) >= self.p_drop).to(ew.dtype) / (1 - self.p_drop)
            mass_drop = torch.einsum("blnv,blna,n,nc->blcva", oh, keep, ew, self.onehot)  # (B, L, C, V, A)
        mass = torch.einsum("blnv,n,nc->blcv", oh, ew, self.onehot)  # (B, L, C, V): sum of exp(FIRE) over species in the clade with token v
        sw = torch.exp(self.attn_w.weight - self.attn_w.weight.max(0).values)  # (V, A)
        z = torch.einsum("blcv,va->blca", mass, sw)  # softmax denominator
        num = mass_drop * sw if self.training and self.p_drop > 0 else mass[..., None] * sw  # (B, L, C, V, A)
        p = num / z[:, :, :, None, :]
        val = self.value.weight.view(6, self.a, self.d)  # (V, A, D)
        pooled = self.ffn(torch.einsum("blcva,vad->blcad", p, val).reshape(b, l, -1, self.a * self.d))  # (B, L, C, H)
        single = self.single(src[..., self.single_species].long())  # (B, L, C, H)
        return torch.where(self.is_single[:, None], single.to(pooled.dtype), pooled)  # pooled is half precision under autocast; keep where from upcasting to fp32


def rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """RoFormer interleaved rotation: sin / cos (L, D/2), applied to x of shape (..., L, D)."""
    sin2, cos2 = sin.repeat_interleave(2, -1), cos.repeat_interleave(2, -1)
    rot = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).reshape_as(x)
    return x * cos2 + rot * sin2


class Block(nn.Module):
    def __init__(self, cfg: GPNStarConfig, info: PhyloInfo):
        super().__init__()
        h, half = cfg.hidden_size, cfg.hidden_size // 2
        self.a, self.d = cfg.num_attention_heads // 2, cfg.hidden_size // cfg.num_attention_heads
        self.row_q, self.row_k, self.row_v = nn.Linear(h, half), nn.Linear(h, half), nn.Linear(h, half)
        self.row_o, self.row_ln = nn.Linear(half, h), nn.LayerNorm(h, eps=cfg.layer_norm_eps)
        self.col_q, self.col_k, self.col_v = nn.Linear(h, half), nn.Linear(h, half), nn.Linear(h, half)
        self.col_o, self.col_ln = nn.Linear(half, h), nn.LayerNorm(h, eps=cfg.layer_norm_eps)
        self.col_fire = FIRE(info.max_dist)
        self.ff1, self.ff2 = nn.Linear(h, cfg.intermediate_size), nn.Linear(cfg.intermediate_size, h)
        self.ff_ln = nn.LayerNorm(h, eps=cfg.layer_norm_eps)
        self.p_hidden, self.p_attn = cfg.hidden_dropout_prob, cfg.attention_probs_dropout_prob
        self.mod = nn.Linear(cfg.d_cond, 6 * h) if cfg.d_cond > 0 else None
        if self.mod is not None:
            nn.init.zeros_(self.mod.weight)
            nn.init.zeros_(self.mod.bias)

    def _heads(self, x):  # (…, X, H/2) → (…, A, X, D)
        return x.unflatten(-1, (self.a, self.d)).transpose(-2, -3)

    def _col(self, x, src, col_bias):
        """Column cross-attention output (B, L, T, H/2). src = (B, L, C, H) per-position clade tokens, or (C, H): same at all positions (no MSA)."""
        b, l, t, h = x.shape
        q = self.col_q(x).unflatten(-1, (self.a, self.d))  # (B, L, T, A, D)
        qh = torch.einsum("bltad,adh->bltah", q, self.col_k.weight.view(self.a, self.d, h)) / math.sqrt(self.d)
        qb = (q * self.col_k.bias.view(self.a, self.d)).sum(-1, keepdim=True) / math.sqrt(self.d)  # q.b_k: same for all clades, cancels in softmax;
        # added so scores match the original exactly and col_k.bias stays in the graph (grad always 0; DDP needs every parameter used)
        eq = "bltah,ch->bltac" if src.dim() == 2 else "bltah,blch->bltac"
        s = torch.einsum(eq, qh, src) + qb + col_bias[:, :, :, None, :]  # (B, L, T, A, C)
        p = F.dropout(torch.softmax(s.float(), dim=-1).to(src.dtype), self.p_attn, self.training)
        eq = "bltac,ch->bltah" if src.dim() == 2 else "bltac,blch->bltah"
        o = torch.einsum("bltah,adh->bltad", torch.einsum(eq, p, src), self.col_v.weight.view(self.a, self.d, h))
        return (o + self.col_v.bias.view(self.a, self.d)).reshape(b, l, t, h // 2)

    def forward(self, x, src, sin, cos, col_bias, c=None):
        """x (B, L, T, H); src (B, L, C, H); col_bias (B, 1, T, C) additive column-attention bias (-inf on own clade); c (B, d_cond) or None.
        Dropout only in training, at the same places as the original (attention probs, three residual branches)."""
        b, l, t, h = x.shape
        drop = self.p_hidden if self.training else 0.0
        mods = [None] * 6 if c is None else self.mod(c)[:, None, None, :].chunk(6, dim=-1)

        def ln(norm, y, shift, scale):
            y = norm(y)
            return y if shift is None else y * (1 + scale) + shift

        # 1. row attention: q / k only from the human row (target row 0), weights shared by all rows
        xr = x.transpose(1, 2)  # (B, T, L, H)
        q = rope(self._heads(self.row_q(xr[:, :1])), sin, cos)  # (B, 1, A, L, D)
        k = rope(self._heads(self.row_k(xr[:, :1])), sin, cos)
        v = self._heads(self.row_v(xr))  # (B, T, A, L, D)
        vv = v.permute(0, 2, 3, 1, 4).reshape(b, self.a, l, t * self.d)  # per-row v concatenated on the last dim, sharing one set of attention weights
        o = F.scaled_dot_product_attention(q[:, 0], k[:, 0], vv, dropout_p=self.p_attn if self.training else 0.0)  # (B, A, L, T·D)
        o = o.view(b, self.a, l, t, self.d).permute(0, 2, 3, 1, 4).reshape(b, l, t, h // 2)
        x = ln(self.row_ln, x + F.dropout(self.row_o(o), drop, self.training), mods[0], mods[1])
        # 2. column cross-attention of each target row to clade tokens, computed in hidden space (algebraically equivalent): q.(Wk s + bk) = (Wk^T q).s + const,
        #    sum p (Wv s + bv) = Wv (sum p s) + bv. The original projects K / V for all B*L*C clade tokens per layer (C = 145); here only the T target rows.
        if isinstance(src, tuple):  # (middle clade tokens (B, Lc, C, H), flank constants (C, H), middle start): no MSA on the flanks (E126 long context), not expanded to (B, L, C, H)
            src_c, src_g, off = src
            lc = src_c.shape[1]
            parts = [(x[:, :off], src_g), (x[:, off:off + lc], src_c), (x[:, off + lc:], src_g)]
            o = torch.cat([self._col(xp, sp, col_bias) for xp, sp in parts if xp.shape[1] > 0], dim=1)
        else:
            o = self._col(x, src, col_bias)
        x = ln(self.col_ln, x + F.dropout(self.col_o(o), drop, self.training), mods[2], mods[3])
        # 3. FFN
        y = self.ff2(F.gelu(self.ff1(x)))
        return ln(self.ff_ln, x + F.dropout(y, drop, self.training), mods[4], mods[5])


class GPNStar(nn.Module):
    def __init__(self, cfg: GPNStarConfig, phylo_dir: Path):
        super().__init__()
        self.cfg = cfg
        self.info = PhyloInfo(phylo_dir, cfg.clade_thres)
        assert abs(self.info.max_dist - cfg.max_evol_dist) < 1e-6, (self.info.max_dist, cfg.max_evol_dist)
        self.target_embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.pool = CladePool(cfg, self.info)
        self.register_buffer("rope_table", torch.zeros(cfg.max_position_embeddings, cfg.hidden_size // cfg.num_attention_heads))  # read from weights
        self.layers = nn.ModuleList([Block(cfg, self.info) for _ in range(cfg.num_hidden_layers)])
        self.head_dense = nn.Linear(cfg.hidden_size, cfg.embedding_size)
        self.head_ln = nn.LayerNorm(cfg.embedding_size, eps=cfg.layer_norm_eps)
        self.head_out = nn.Linear(cfg.embedding_size, cfg.vocab_size)
        self.register_buffer("pairwise", torch.tensor(self.info.pairwise, dtype=torch.float32), persistent=False)
        self.register_buffer("clade_onehot", torch.tensor(np.eye(self.info.n_clades, dtype=np.float32)[self.info.labels]), persistent=False)
        self.register_buffer("clade_labels", torch.tensor(self.info.labels), persistent=False)

    def col_bias(self, target_species: torch.Tensor) -> torch.Tensor:
        """(B, T) -> (B, 1, T, C): FIRE(mean distance from target species to each clade's species); -inf on the target's own clade."""
        d = self.pairwise[target_species]  # (B, T, N) (in the original, column-attention distances are not scaled by time_scale; only clade pooling is)
        mean = d @ self.clade_onehot / self.clade_onehot.sum(0)  # (B, T, C)
        own = F.one_hot(self.clade_labels[target_species], self.info.n_clades).bool()
        return torch.stack([layer.col_fire(mean) for layer in self.layers]).masked_fill(own, float("-inf"))[:, :, None]  # (layers, B, 1, T, C)

    def forward(self, input_ids, source_ids, target_species, cond=None, return_hidden: bool = False, grad_ckpt: bool = False):
        """input_ids (B, L, T), source_ids (B, L, N), target_species (B, T); returns logits (B, L, T, 6).
        grad_ckpt=True (training only): per-layer gradient checkpointing; with 20 target rows memory is dominated by the (B, L, T, A, H) column-attention intermediates."""
        b, l, t = input_ids.shape
        assert source_ids.shape[:2] == (b, l) and source_ids.shape[2] == len(self.info.labels)
        assert (cond is None) or (self.cfg.d_cond > 0 and cond.shape == (b, self.cfg.d_cond))
        x = self.target_embed(input_ids.long())
        src = self.pool(source_ids)  # (B, L, C, H): the largest tensor, read twice per layer by column attention
        if torch.is_autocast_enabled():  # cast to half precision once instead of in every layer's einsum
            src = src.to(torch.get_autocast_gpu_dtype())
        half = self.rope_table.shape[1] // 2
        sin, cos = self.rope_table[:l, :half], self.rope_table[:l, half:]
        biases = self.col_bias(target_species)
        for layer, bias in zip(self.layers, biases):
            x = checkpoint(layer, x, src, sin, cos, bias, cond, use_reentrant=False) if grad_ckpt and self.training else layer(x, src, sin, cos, bias, cond)
        if return_hidden:
            return x
        return self.head_out(self.head_ln(F.gelu(self.head_dense(x))))


# ---------------- released weights ----------------
KEY_MAP = [  # (released key prefix / suffix, key in this module); N = layer index
    ("model.target_embedding.input_embed.weight", "target_embed.weight"),
    ("model.source_embedding.embed.weight", "pool.single.weight"),
    ("model.source_embedding.attn_pool.attention_weights.weight", "pool.attn_w.weight"),
    ("model.source_embedding.attn_pool.value.weight", "pool.value.weight"),
    ("model.source_embedding.attn_pool.ffn.", "pool.ffn."),
    ("model.source_embedding.embed_positions.", "pool.fire."),
    ("model.encoder.embed_positions.weight", "rope_table"),
    ("attention.row_attention.self.query.", "row_q."), ("attention.row_attention.self.key.", "row_k."),
    ("attention.row_attention.self.value.", "row_v."), ("attention.row_attention.out.dense.", "row_o."),
    ("attention.row_attention.out.LayerNorm.", "row_ln."),
    ("attention.col_attention.self.query.", "col_q."), ("attention.col_attention.self.key.", "col_k."),
    ("attention.col_attention.self.value.", "col_v."), ("attention.col_attention.out.dense.", "col_o."),
    ("attention.col_attention.out.LayerNorm.", "col_ln."), ("attention.col_attention.embed_positions.", "col_fire."),
    ("intermediate.dense.", "ff1."), ("output.dense.", "ff2."), ("output.LayerNorm.", "ff_ln."),
    ("cls.predictions.transform.dense.", "head_dense."), ("cls.predictions.transform.LayerNorm.", "head_ln."),
    ("cls.predictions.decoder.weight", "head_out.weight"), ("cls.predictions.bias", "head_out.bias"),
]


def read_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """F32 only (all released weights are fp32)."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        buf = fh.read()
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "F32", (k, v["dtype"])
        a, b = v["data_offsets"]
        out[k] = torch.from_numpy(np.frombuffer(buf, dtype="<f4", count=(b - a) // 4, offset=a).copy()).reshape(v["shape"])
    return out


def rename(key: str) -> str:
    if key.startswith("model.encoder.layer."):
        _, _, _, n, rest = key.split(".", 4)
        for a, b in KEY_MAP:
            if rest.startswith(a):
                return f"layers.{n}.{b}{rest[len(a):]}"
        raise KeyError(key)
    for a, b in KEY_MAP:
        if key.startswith(a):
            return b + key[len(a):]
    raise KeyError(key)


def load_pretrained(model_dir: Path, **over) -> GPNStar:
    """data/pretrained/gpn_star/<name> (config.json, model.safetensors, phylo_dist/ or phylo_info/) -> GPNStar with loaded weights (eval mode)."""
    model_dir = Path(model_dir)
    phylo = model_dir / "phylo_dist" if (model_dir / "phylo_dist").is_dir() else model_dir / "phylo_info"
    model = GPNStar(GPNStarConfig.from_json(model_dir / "config.json", **over), phylo)
    sd = {rename(k): v for k, v in read_safetensors(model_dir / "model.safetensors").items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_missing = {k for k in missing if ".mod." in k}  # conditioning interface (d_cond > 0) is new
    assert not unexpected and set(missing) == allowed_missing, (missing, unexpected)
    return model.eval()


# ---------------- variant scoring (gpn.star.inference.VEPInference / MLMforVEPModel) ----------------
def variant_inputs(msa_fwd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """msa_fwd (B, W, N) uint8 forward-strand window (variant at W/2) -> (input_fwd, source_fwd, input_rev, source_rev, pos_fwd, pos_rev):
    the human row (target row and source column 0) is set to MASK at the variant site."""
    w = msa_fwd.shape[1]
    comp = torch.tensor(COMPLEMENT, dtype=torch.uint8, device=msa_fwd.device)
    out = []
    for m, pos in ((msa_fwd.clone(), w // 2), (comp[msa_fwd.flip(1).long()], w // 2 - 1)):
        m[:, pos, 0] = MASK
        out += [m[:, :, :1].clone(), m]
    return (*out, w // 2, w // 2 - 1)


@torch.no_grad()
def variant_llr(model: GPNStar, msa_fwd: torch.Tensor, ref: torch.Tensor, alt: torch.Tensor, cond=None) -> torch.Tensor:
    """LLR = logit(alt) - logit(ref), averaged over strands (reverse uses complement bases); ref / alt are tokens (1-4). Same sign as published GPN-Star scores (more negative = more deleterious)."""
    inp_f, src_f, inp_r, src_r, pf, pr = variant_inputs(msa_fwd)
    tgt = torch.zeros(len(ref), 1, dtype=torch.long, device=ref.device)
    comp = torch.tensor(COMPLEMENT, device=ref.device)
    row = torch.arange(len(ref), device=ref.device)
    lf = model(inp_f, src_f, tgt, cond)[:, pf, 0].float()
    lr = model(inp_r, src_r, tgt, cond)[:, pr, 0].float()
    return ((lf[row, alt] - lf[row, ref]) + (lr[row, comp[alt]] - lr[row, comp[ref]])) / 2


# ---------------- G1a: GPN-Star + molecular conditioning (adaLN-Zero, zero-init) + null mode ----------------
class GPNStarCond(nn.Module):
    """GPN-Star backbone (d_cond > 0 modulation) + node-feature encoder (glm.model.conditioned.CondEncoder, 6 z_local groups with condition dropout and learnable null).
    One condition vector c per sample, shared by all target rows and positions; null mode = present all False (constant c).
    Backbone modulation is zero-initialized, so the output at the branch point equals the original GPN-Star."""

    def __init__(self, star: "GPNStar", d_group: int = 64, p_cond_drop: float = 0.1):
        super().__init__()
        from glm.model.conditioned import CondConfig, CondEncoder  # only used by G1; keeps basic gpnstar.py use free of the conditioned model
        assert star.cfg.d_cond > 0, "backbone must be built with d_cond > 0 (load_pretrained(..., d_cond=...))"
        self.star = star
        self.cond = CondEncoder(CondConfig(d_group=d_group, d_cond=star.cfg.d_cond, p_cond_drop=p_cond_drop))

    def condition(self, feats: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """feats (B, F), present (B, G) -> c (B, d_cond)."""
        return self.cond(feats[:, None], present[:, None])[:, 0]

    def forward(self, input_ids, source_ids, target_species, feats, present, grad_ckpt: bool = False):
        return self.star(input_ids, source_ids, target_species, cond=self.condition(feats, present), grad_ckpt=grad_ckpt)

    @torch.no_grad()
    def variant_llr(self, msa_fwd, ref, alt, feats, present) -> torch.Tensor:
        """Same as variant_llr, conditioned on the features of the variant's cCRE (present all False = null mode)."""
        return variant_llr(self.star, msa_fwd, ref, alt, cond=self.condition(feats, present))
