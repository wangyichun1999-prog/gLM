"""G2 (from E124): deep-fusion unified model = GPN-Star backbone + a molecular head on the human row.
The base head is the original GPN-Star MLM head (evolutionary term); the molecular head reads the human row's last hidden state,
so molecular predictions use the MSA and the molecular loss shapes the shared backbone.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from glm import paths
from torch.utils.checkpoint import checkpoint

from glm.data.msa import GAP, WINDOW
from glm.model.gpnstar import GPNStar, load_pretrained
from glm.model.molhead import MolHead

SITE_BIN = 16


class StarMol(nn.Module):
    def __init__(self, star: GPNStar, n_out: int, n_factors: int, n_site: int = 0):
        """n_site > 0 (from E126): per-site heads = 16 bp-binned DNase signal over the central 256 bp (n_site biosamples) + per-base footprint occupancy (1 output)."""
        super().__init__()
        self.star = star
        self.mol_head = MolHead(star.cfg.hidden_size, n_out, n_factors)
        self.site_head = self.fp_head = None
        if n_site:
            self.site_head = nn.Linear(star.cfg.hidden_size, n_site)
            self.fp_head = nn.Linear(star.cfg.hidden_size, 1)
            for m in (self.site_head, self.fp_head):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def star_logits(self, input_ids, source_ids, target_species, grad_ckpt: bool = False) -> torch.Tensor:
        """Base head: as GPNStar.forward, (B, L, T, 6)."""
        return self.star(input_ids, source_ids, target_species, grad_ckpt=grad_ckpt)

    def mol_hidden(self, human: torch.Tensor, source_ids: torch.Tensor, grad_ckpt: bool = False) -> torch.Tensor:
        """human (B, Lc) human-row tokens (unmasked), source_ids (B, 256, N) = MSA of the central 256 bp -> human-row last hidden (B, Lc, H).
        If Lc > 256 the central segment starts at (Lc - 256) / 2; flanks have human sequence only, with clade tokens from a pooled all-gap column."""
        star = self.star
        b, lc = human.shape
        off = (lc - WINDOW) // 2
        assert source_ids.shape[1] == WINDOW and off >= 0
        x = star.target_embed(human[:, :, None].long())
        src = star.pool(source_ids)
        if lc > WINDOW:
            gap = torch.full((1, 1, source_ids.shape[2]), GAP, dtype=source_ids.dtype, device=source_ids.device)
            src = (src, star.pool(gap)[0, 0], off)
        if torch.is_autocast_enabled():
            dt = torch.get_autocast_gpu_dtype()
            src = (src[0].to(dt), src[1].to(dt), off) if isinstance(src, tuple) else src.to(dt)
        half = star.rope_table.shape[1] // 2
        sin, cos = star.rope_table[:lc, :half], star.rope_table[:lc, half:]
        tgt = torch.zeros(b, 1, dtype=torch.long, device=human.device)
        for layer, bias in zip(star.layers, star.col_bias(tgt)):
            x = checkpoint(layer, x, src, sin, cos, bias, None, use_reentrant=False) if grad_ckpt and self.training else layer(x, src, sin, cos, bias, None)
        return x[:, :, 0]

    def mol_outputs(self, human: torch.Tensor, source_ids: torch.Tensor, grad_ckpt: bool = False):
        """-> (element logits (B, J), binned DNase (B, 16, n_site) or None, per-base footprint (B, 256) or None). Per-site heads see only the central 256 bp."""
        h = self.mol_hidden(human, source_ids, grad_ckpt)
        elem = self.mol_head(h)
        if self.site_head is None:
            return elem, None, None
        off = (h.shape[1] - WINDOW) // 2
        hc = h[:, off:off + WINDOW]
        bins = hc.unflatten(1, (WINDOW // SITE_BIN, SITE_BIN)).mean(2)  # (B, 16, H)
        return elem, self.site_head(bins), self.fp_head(hc).squeeze(-1)

    def mol_logits(self, human: torch.Tensor, source_ids: torch.Tensor, grad_ckpt: bool = False) -> torch.Tensor:
        """Element-level molecular head logits (B, J) (same as E124 when human length is 256)."""
        return self.mol_outputs(human, source_ids, grad_ckpt)[0]

    def forward(self, input_ids, source_ids, target_species, human, mol_source, grad_ckpt: bool = False):
        """Training forward (glm.train.starmol_ft): base-head logits for the star sub-batch and molecular outputs for the mol sub-batch in one call,
        so DDP wraps a single forward and all parameters participate every step."""
        return self.star_logits(input_ids, source_ids, target_species, grad_ckpt), self.mol_outputs(human, mol_source, grad_ckpt)


def build(cfg: dict) -> StarMol:
    """cfg = training config: star_base, mol {n_out, factors}. Molecular-head biases are set to target baselines in the training script."""
    star = load_pretrained(paths.DATA / "pretrained/gpn_star" / cfg["star_base"])
    site = cfg["mol"].get("site")
    return StarMol(star, cfg["mol"]["n_out"], cfg["mol"]["factors"], n_site=site["n_dnase"] if site else 0)


def load_run(run_dir: Path, ckpt: str) -> tuple[StarMol, dict, int]:
    import yaml
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = build(cfg)
    ck = torch.load(run_dir / "ckpt" / ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, int(ck["step"])


def init_mol_bias(model: StarMol, z: np.ndarray, m: np.ndarray, n_bin: int) -> None:
    """Molecular-head bias = per-output baseline: logit of positive rate for binary outputs, mean for regression (z, m from random cCRE windows)."""
    zz, mm = z.astype(np.float64), m.astype(bool)
    mu = np.where(mm.sum(0) > 0, (zz * mm).sum(0) / np.maximum(mm.sum(0), 1), 0.0)
    b = mu.copy()
    p = np.clip(mu[:n_bin], 1e-4, 1 - 1e-4)
    b[:n_bin] = np.log(p / (1 - p))
    with torch.no_grad():
        model.mol_head.fc2.bias.copy_(torch.tensor(b, dtype=torch.float32))
