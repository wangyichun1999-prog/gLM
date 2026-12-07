"""Conditioned MLM (arm A): ARSENAL backbone + local conditioning (z_local) + functional-graph packing (focal + partners).

Input is organized in blocks of BLOCK = 350 tokens (block 0 = focal, others = partners / flanks / orthologs); RoPE restarts per block
(seg_offset gives per-block offsets for long context). Each block gets an edge-type embedding; z_local groups are encoded with
condition dropout and learnable nulls, and injected per layer as post-LN adaLN-Zero scale/shift (zero-init, identical to ARSENAL at start).
Optional extensions: species / ortholog-species embeddings, MSA column features, phylo and conservation heads, biosample-resolved
conditioning, molecular head (MolHead), per-site molecular head, AG Atlas per-site head, transcription-initiation profile/count heads.
S = 1 with all groups missing reduces to a single-window seq-only model.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from glm.data.biosample import BIOS_STATE_DIM
from glm.data.genome import MASK_TOKEN, N_TOKEN, VOCAB_SIZE
from glm.data.node_features import feature_groups
from glm.data.tx_track import TX_MASK
from glm.model.arsenal import ArsenalConfig, EncoderLayer, LMHead, apply_rope, rope_cos_sin
from glm.model.molhead import MolHead

BLOCK = 350
N_EDGE_TYPES = 4  # focal + 3 edge types (MSA models add ortholog = 4; long-context models add flank = 5, n_edge_types = 6)
N_COL_CLASSES = 5  # column features: A/C/G/T/other


@dataclass
class CondConfig(ArsenalConfig):
    d_group: int = 64
    d_cond: int = 256
    p_cond_drop: float = 0.1
    n_species: int = 1  # >1 adds species embedding (D3: 0 = human, 1 = mouse)
    vocab_size: int = VOCAB_SIZE  # 7 for evolutionary-MSA models (extra gap token)
    n_edge_types: int = N_EDGE_TYPES  # 5 for evolutionary-MSA models (extra ortholog type)
    n_orth_species: int = 0  # >0 adds species embedding to ortholog blocks
    col_species: int = 0  # >0 adds MSA column features to focal
    profile_dim: int = 0  # >0 adds an activity-profile embedding group to node features (E022+, glm.data.node_features.feature_matrix)
    phylo_heads: int = 0  # >0 adds phylogenetic likelihood heads (E034+), 5 outputs per head
    cons_scales: int = 0  # >0 adds conservation regression head (2026-11-21+), 2 outputs per scale (mean, log variance)
    tx_categories: int = 0  # >0 adds per-base gene-structure track embedding (E080+, glm.data.tx_track; zero-init)
    n_biosamples: int = 0  # >0 adds biosample-resolved conditioning group (C1, E101+, glm.data.biosample)
    mol_out: int = 0  # >0 adds explicit molecular head (E109+, glm.model.molhead), = 4 x number of biosamples
    mol_factors: int = 8  # number of shared factors in the molecular head factor likelihood
    site_out: int = 0  # >0 adds per-site molecular head (E128+): site_out per focal position = [panel DNase bin signal x n, footprint occupancy]
    atlas_out: int = 0  # >0 adds AG Atlas per-site head (2026-11-27+): atlas_out per focal position = 3 alt slots x modalities
    txi_prof: int = 0  # >0 adds transcription-initiation per-position profile head (E176+): txi_prof logits per focal position (stranded PRO-cap / CAGE, glm.data.tx_targets)
    txi_count: int = 0  # >0 adds transcription-initiation window count head (E176+): focal mean pool -> txi_count (standardized stranded log1p counts)


class PhyloHead(nn.Module):
    """Same structure as LMHead with per x n outputs (phylo per = 5; conservation per = 2); last layer zero-init (outputs 0 at start)."""

    def __init__(self, d: int, n: int, per: int = 5):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.layernorm = nn.LayerNorm(d, eps=1e-12)
        self.fc2 = nn.Linear(d, per * n)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return self.fc2(self.layernorm(F.gelu(self.fc1(x))))


class TxiCountHead(nn.Module):
    """Transcription-initiation window count (E176+): focal mean pool -> LayerNorm -> Linear -> GELU -> Linear(n); last layer zero-init."""

    def __init__(self, d: int, n: int):
        super().__init__()
        self.layernorm = nn.LayerNorm(d, eps=1e-12)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, n)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(self.layernorm(x.mean(1)))))


class CondEncoder(nn.Module):
    def __init__(self, cfg: CondConfig):
        super().__init__()
        self.sizes = list(feature_groups(cfg.profile_dim).values())
        self.proj = nn.ModuleList([nn.Linear(n, cfg.d_group) for n in self.sizes])
        self.null = nn.Parameter(torch.zeros(len(self.sizes), cfg.d_group))
        nn.init.normal_(self.null, std=0.02)
        n_groups = len(self.sizes) + (cfg.n_biosamples > 0)
        if cfg.n_biosamples > 0:  # C1: biosample-state group (appended last; new MLP input columns zeroed when branching)
            self.bios_proj = nn.Linear(BIOS_STATE_DIM, cfg.d_group)
            self.bios_embed = nn.Embedding(cfg.n_biosamples + 1, cfg.d_group)  # row 0 unused (bios = 0 uses bios_null)
            nn.init.normal_(self.bios_embed.weight, std=0.02)
            self.bios_null = nn.Parameter(torch.zeros(cfg.d_group))
            nn.init.normal_(self.bios_null, std=0.02)
        self.mlp = nn.Sequential(nn.Linear(n_groups * cfg.d_group, cfg.d_cond), nn.GELU(), nn.Linear(cfg.d_cond, cfg.d_cond))
        self.p_drop = cfg.p_cond_drop

    def forward(self, feats: torch.Tensor, present: torch.Tensor, bios: torch.Tensor | None = None,
                bios_state: torch.Tensor | None = None) -> torch.Tensor:
        """feats (B, S, F), present (B, S, G) bool -> c (B, S, d_cond). bios (B, S) int64 / bios_state (B, S, BIOS_STATE_DIM):
        required iff n_biosamples > 0; bios presence comes from the data, no condition dropout for this group."""
        if self.training and self.p_drop > 0:
            present = present & (torch.rand(present.shape, device=present.device) >= self.p_drop)
        outs, start = [], 0
        for g, (n, proj) in enumerate(zip(self.sizes, self.proj)):
            e = proj(feats[..., start:start + n])
            outs.append(torch.where(present[..., g:g + 1], e, self.null[g]))
            start += n
        assert (bios is None) == (not hasattr(self, "bios_proj")), "bios / bios_state must be given iff n_biosamples > 0"
        if bios is not None:
            e = self.bios_proj(bios_state.to(self.bios_proj.weight.dtype)) + self.bios_embed(bios)
            outs.append(torch.where((bios > 0)[..., None], e, self.bios_null))
        return self.mlp(torch.cat(outs, dim=-1))


class CondLayer(EncoderLayer):
    def __init__(self, cfg: CondConfig):
        super().__init__(cfg)
        self.mod = nn.Linear(cfg.d_cond, 4 * cfg.d_model)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x, cos, sin, c, key_mask):
        b, l, d = x.shape
        s = l // BLOCK
        shift1, scale1, shift2, scale2 = self.mod(c).unsqueeze(2).chunk(4, dim=-1)  # (B, S, 1, d)

        def modulate(h, shift, scale):
            return (h.view(b, s, BLOCK, d) * (1 + scale) + shift).view(b, l, d)

        q = apply_rope(self._heads(self.q_proj(x)), cos, sin)
        k = apply_rope(self._heads(self.k_proj(x)), cos, sin)
        v = self._heads(self.v_proj(x))
        p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask, dropout_p=p).transpose(1, 2).reshape(b, l, d)
        x = modulate(self.norm1(x + F.dropout(self.attn_proj(attn), p, self.training)), shift1, scale1)
        ff = self.linear2(F.dropout(F.relu(self.linear1(x)), p, self.training))
        return modulate(self.norm2(x + F.dropout(ff, p, self.training)), shift2, scale2)


class CondLM(nn.Module):
    def __init__(self, cfg: CondConfig = CondConfig()):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=N_TOKEN)
        self.edge_embed = nn.Embedding(cfg.n_edge_types, cfg.d_model)
        nn.init.normal_(self.edge_embed.weight, std=0.02)
        self.orth_embed = nn.Embedding(cfg.n_orth_species + 1, cfg.d_model) if cfg.n_orth_species > 0 else None
        if self.orth_embed is not None:
            nn.init.normal_(self.orth_embed.weight, std=0.02)
        self.col_proj = nn.Linear(cfg.col_species * N_COL_CLASSES, cfg.d_model) if cfg.col_species > 0 else None
        if self.col_proj is not None:
            nn.init.normal_(self.col_proj.weight, std=0.02 / cfg.col_species ** 0.5)
            nn.init.zeros_(self.col_proj.bias)
            self.col_null = nn.Parameter(torch.zeros(cfg.d_model))
        self.species_embed = nn.Embedding(cfg.n_species, cfg.d_model) if cfg.n_species > 1 else None
        if self.species_embed is not None:
            nn.init.normal_(self.species_embed.weight, std=0.02)
        self.cond = CondEncoder(cfg)
        self.layers = nn.ModuleList([CondLayer(cfg) for _ in range(cfg.n_layers)])
        self.head = LMHead(cfg.d_model)
        self.phylo_head = PhyloHead(cfg.d_model, cfg.phylo_heads) if cfg.phylo_heads > 0 else None
        self.cons_head = PhyloHead(cfg.d_model, cfg.cons_scales, per=2) if cfg.cons_scales > 0 else None
        self.tx_embed = nn.Embedding(cfg.tx_categories, cfg.d_model) if cfg.tx_categories > 0 else None
        if self.tx_embed is not None:
            nn.init.zeros_(self.tx_embed.weight)  # starting output identical to a model without the track
        self.mol_head = MolHead(cfg.d_model, cfg.mol_out, cfg.mol_factors) if cfg.mol_out > 0 else None
        # per-site molecular head (E128+): LMHead structure, last layer zero-init (bias set to target mean by branch_ckpt)
        self.site_head = PhyloHead(cfg.d_model, cfg.site_out, per=1) if cfg.site_out > 0 else None
        self.atlas_head = PhyloHead(cfg.d_model, cfg.atlas_out, per=1) if cfg.atlas_out > 0 else None  # Atlas per-site head: last layer zero-init
        # transcription initiation (E176+): per-position profile logits (zero-init -> uniform) + pooled window count (zero-init -> mean)
        self.txi_prof_head = PhyloHead(cfg.d_model, cfg.txi_prof, per=1) if cfg.txi_prof > 0 else None
        self.txi_count_head = TxiCountHead(cfg.d_model, cfg.txi_count) if cfg.txi_count > 0 else None
        assert (cfg.txi_prof > 0) == (cfg.txi_count > 0), "transcription-initiation profile and count heads must be used together"

    def forward(self, tokens, edge_type, feats, present, seg_valid=None, species=None, orth_species=None, col=None, col_present=None,
                seg_offset=None, tx=None, bios=None, bios_state=None, return_phylo: bool = False, return_cons: bool = False,
                return_mol: bool = False, return_site: bool = False, return_atlas: bool = False, return_txi: bool = False):
        """tokens (B, S*BLOCK); edge_type (B, S); feats (B, S, F); present (B, S, G); returns (B, S*BLOCK, 4).
        seg_valid (B, S) bool only when there are padding blocks (variant scoring). species (B,) iff n_species > 1;
        orth_species (B, S) iff n_orth_species > 0; col (B, BLOCK, col_species) uint8 and col_present (B,) iff col_species > 0;
        seg_offset (B, S) int64 optional per-block RoPE offset; bios / bios_state iff n_biosamples > 0 (see CondEncoder)."""
        b, l = tokens.shape
        s = l // BLOCK
        assert l == s * BLOCK
        pos = torch.arange(BLOCK, device=tokens.device).repeat(s)
        if seg_offset is not None:  # per-sample positions (B, L); no data-dependent asserts inside the compiled graph
            assert seg_offset.shape == (b, s)
            pos = pos[None] + seg_offset.repeat_interleave(BLOCK, dim=1)
        cos, sin = rope_cos_sin(pos, self.cfg.d_model // self.cfg.n_heads, self.cfg.rope_theta)
        key_mask = None if seg_valid is None else seg_valid.repeat_interleave(BLOCK, dim=1)[:, None, None, :]
        assert (species is None) == (self.species_embed is None), "species must be given iff n_species > 1"
        x = self.embed(tokens).view(b, s, BLOCK, -1) + self.edge_embed(edge_type)[:, :, None, :]
        if species is not None:
            x = x + self.species_embed(species)[:, None, None, :]
        assert (orth_species is None) == (self.orth_embed is None), "orth_species must be given iff n_orth_species > 0"
        if orth_species is not None:
            x = x + self.orth_embed(orth_species)[:, :, None, :]
        assert (col is None) == (self.col_proj is None), "col must be given iff col_species > 0"
        if col is not None:
            cls = torch.where(col < 4, col, 4).long()  # A/C/G/T; everything else (gap, N) is class 5
            e = self.col_proj(F.one_hot(cls, N_COL_CLASSES).flatten(2).to(self.col_proj.weight.dtype))
            e = torch.where(col_present[:, None, None], e, self.col_null)
            x = torch.cat([x[:, :1] + e[:, None], x[:, 1:]], dim=1)
        x = x.view(b, l, -1)
        assert (tx is None) == (self.tx_embed is None), "tx (gene-structure track) must be given iff tx_categories > 0"
        if tx is not None:  # mask the track at masked positions too (AGENT.md 3.3)
            x = x + self.tx_embed(torch.where(tokens == MASK_TOKEN, TX_MASK, tx.long()))
        c = self.cond(feats, present, bios, bios_state)
        for layer in self.layers:
            x = layer(x, cos, sin, c, key_mask)
        outs = [self.head(x)]
        if return_phylo:
            outs.append(self.phylo_head(x))
        if return_cons:
            outs.append(self.cons_head(x))  # (B, L, 2 x cons_scales): [mean, log variance] x scale
        if return_mol:
            outs.append(self.mol_head(x[:, :BLOCK]))  # (B, mol_out): predicted element-state logits on the focal block
        if return_site:
            outs.append(self.site_head(x[:, :BLOCK]))  # (B, BLOCK, site_out): per-site molecular signal at each focal position
        if return_atlas:
            outs.append(self.atlas_head(x[:, :BLOCK]))  # (B, BLOCK, atlas_out): predicted Atlas effect per focal position, alt slot x modality
        if return_txi:  # last two: (B, BLOCK, txi_prof) per-position profile logits, (B, txi_count) standardized window counts
            outs.append(self.txi_prof_head(x[:, :BLOCK]))
            outs.append(self.txi_count_head(x[:, :BLOCK]))
        return outs[0] if len(outs) == 1 else tuple(outs)
