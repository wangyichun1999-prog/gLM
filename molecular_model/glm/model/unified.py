"""Unified model (E111+): GPN-Star-M447 (evolution, with MSA) + our single-sequence backbone (CondLM) + explicit molecular head.
Score S = delta log p(base | context, MSA) + delta log p(z_obs | sequence), both with weight 1; a zero-initialized bridge adds
seq hidden states to the GPN-Star human row. Usage (v0): python -m glm.model.unified assemble SEQ_CKPT RUN_DIR [--star ...] [--table ...] [--new-mol]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from glm import paths
from glm.data.genome import MASK_TOKEN
from glm.model.conditioned import CondLM
from glm.model.gpnstar import GPNStar, load_pretrained

SEQ_WINDOW, STAR_WINDOW = 350, 256
OFFSET = (SEQ_WINDOW - STAR_WINDOW) // 2  # GPN-Star window pos i = seq window pos i + 47 (same on both strands)


class UnifiedModel(nn.Module):
    def __init__(self, star: GPNStar, seq: CondLM):
        super().__init__()
        assert seq.mol_head is not None, "seq backbone must have a molecular head (cfg.mol_out > 0)"
        self.star, self.seq = star, seq
        self.bridge = nn.Linear(seq.cfg.d_model, star.cfg.hidden_size)
        nn.init.zeros_(self.bridge.weight)
        nn.init.zeros_(self.bridge.bias)

    # ---- seq backbone (sequence only) ----
    def seq_forward(self, tokens: torch.Tensor, return_mol: bool = True, return_site: bool = False, return_atlas: bool = False,
                    return_txi: bool = False):
        """tokens (B, 350), or (B, 1050) = [core 350, left flank 350, right flank 350] for long-context models -> (last hidden (B, L, d),
        molecular logits (B, J) or None[, per-site output][, Atlas output][, txi outputs]). Node features all null, species = 0;
        flank blocks use edge type 5 and RoPE offsets -350 / +350. return_site / return_atlas need the corresponding heads."""
        from glm.data.packing import FLANK_EDGE
        cfg, b = self.seq.cfg, tokens.shape[0]
        dev = tokens.device
        s = tokens.shape[1] // SEQ_WINDOW
        assert tokens.shape[1] == s * SEQ_WINDOW and s in (1, 3), tokens.shape
        n_feat, n_grp = sum(self.seq.cond.sizes), len(self.seq.cond.sizes)
        kw = {"edge_type": torch.tensor([0, FLANK_EDGE, FLANK_EDGE][:s], device=dev).repeat(b, 1),
              "feats": torch.zeros(b, s, n_feat, device=dev), "present": torch.zeros(b, s, n_grp, dtype=torch.bool, device=dev)}
        if s == 3:
            kw["seg_offset"] = torch.tensor([0, -SEQ_WINDOW, SEQ_WINDOW], device=dev).repeat(b, 1)
        if cfg.n_species > 1:
            kw["species"] = torch.zeros(b, dtype=torch.long, device=dev)
        if cfg.n_biosamples > 0:
            kw["bios"] = torch.zeros(b, s, dtype=torch.long, device=dev)
            kw["bios_state"] = torch.zeros(b, s, 7, device=dev)
        hid = {}
        h = self.seq.layers[-1].register_forward_hook(lambda m, i, o: hid.__setitem__("x", o))
        try:
            res = self.seq(tokens.long(), **kw, return_mol=return_mol, return_site=return_site, return_atlas=return_atlas, return_txi=return_txi)
        finally:
            h.remove()
        if return_site or return_atlas or return_txi:  # order: mol, site, atlas, txi (profile, count)
            assert return_mol
            n_extra = int(return_site) + int(return_atlas) + 2 * int(return_txi)
            return (hid["x"], *res[-1 - n_extra:])
        return hid["x"], (res[-1] if return_mol else None)

    def mol_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.seq_forward(tokens, return_mol=True)[1]

    def forward(self, b: dict, grad_ckpt: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Training forward: base-head logits (B, 256, T, 6) (seq_masked via bridge) and molecular logits (B, J) (seq_clean)."""
        star_logits = self.star_logits(b["input_ids"], b["source_ids"], b["target_species"], b["seq_masked"], grad_ckpt=grad_ckpt)
        return star_logits, self.mol_logits(b["seq_clean"])

    # ---- base head (GPN-Star + bridge) ----
    def star_logits(self, input_ids, source_ids, target_species, seq_tokens: torch.Tensor | None = None, grad_ckpt: bool = False):
        """As GPNStar.forward; if seq_tokens (B, 350) (same strand/center as the GPN-Star window) is given, the seq hidden is added
        to the human-row input via the bridge. With seq_tokens None this equals star(input_ids, source_ids, target_species)."""
        star = self.star
        b, l, t = input_ids.shape
        assert l == STAR_WINDOW and source_ids.shape[:2] == (b, l)
        x = star.target_embed(input_ids.long())
        if seq_tokens is not None:
            hidden, _ = self.seq_forward(seq_tokens, return_mol=False)
            extra = self.bridge(hidden[:, OFFSET:OFFSET + STAR_WINDOW])  # (B, 256, H)
            x = torch.cat([x[:, :, :1] + extra[:, :, None].to(x.dtype), x[:, :, 1:]], dim=2)
        src = star.pool(source_ids)
        if torch.is_autocast_enabled():
            src = src.to(torch.get_autocast_gpu_dtype())
        half = star.rope_table.shape[1] // 2
        sin, cos = star.rope_table[:l, :half], star.rope_table[:l, half:]
        for layer, bias in zip(star.layers, star.col_bias(target_species)):
            x = checkpoint(layer, x, src, sin, cos, bias, None, use_reentrant=False) if grad_ckpt and self.training else layer(x, src, sin, cos, bias, None)
        return star.head_out(star.head_ln(F.gelu(star.head_dense(x))))


def build_seq(seq_config: dict) -> CondLM:
    from glm.train.mlm import build_model  # avoid import cycle
    return build_model(seq_config)


def build(config: dict) -> UnifiedModel:
    """Build from checkpoint config (no weights loaded; star release weights are loaded then overwritten by the checkpoint)."""
    star = load_pretrained(paths.DATA / "pretrained/gpn_star" / config["star_base"])
    return UnifiedModel(star, build_seq(config["seq_config"]))


def load_run(run_dir: Path, ckpt: str):
    ck = torch.load(Path(run_dir) / "ckpt" / ckpt, map_location="cpu", weights_only=False)
    model = build(ck["config"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck["config"], ck["step"]


def assemble(seq_ckpt: str, run_dir: Path, star_base: str, table: str, new_mol: bool, mol_points: int = 512) -> None:
    """Zero-training unified model (v0): original GPN-Star + seq checkpoint (with molecular head) + zero bridge -> RUN_DIR/ckpt/v0.pt."""
    from glm.data.biosample import BiosampleTable
    from glm.utils.runinfo import write_run_info
    ck = torch.load(seq_ckpt, map_location="cpu", weights_only=False)
    seq_cfg = {**ck["config"]}
    n_out = 4 * BiosampleTable(table).n
    from glm.data.cage import CageTable
    for key in ("cage", "tf", "tss"):  # outputs after the binary ones: CAGE (E115), TF binding (E119), TSS activity (E130)
        if (seq_cfg.get("mol") or {}).get(key):
            n_out += CageTable(seq_cfg["mol"][key]["table"]).n
    if new_mol:
        assert seq_cfg["model"].get("mol_out", 0) == 0, "seq checkpoint already has a molecular head; do not use --new-mol"
        seq_cfg["model"] = {**seq_cfg["model"], "mol_out": n_out, "mol_factors": 8}
    assert seq_cfg["model"].get("mol_out", 0) == n_out, f"seq molecular head outputs {seq_cfg['model'].get('mol_out')} != 4 x n_biosamples [+ n_cage][+ n_tf] {n_out}"
    seq = build_seq(seq_cfg)
    missing, unexpected = seq.load_state_dict(ck["model"], strict=not new_mol)
    assert not unexpected and all(k.startswith("mol_head.") for k in missing), (missing, unexpected)
    star = load_pretrained(paths.DATA / "pretrained/gpn_star" / star_base)
    model = UnifiedModel(star, seq)
    config = {"experiment": run_dir.name, "kind": "unified_v0", "star_base": star_base, "seq_ckpt": str(seq_ckpt), "seq_config": seq_cfg,
              "table": table, "mol_points": mol_points, "new_mol": new_mol}
    write_run_info(run_dir, config)
    (run_dir / "ckpt").mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config, "step": 0}, run_dir / "ckpt/v0.pt")
    print(f"-> {run_dir}/ckpt/v0.pt (seq {seq_ckpt}, star {star_base}, J = {n_out})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["assemble"])
    ap.add_argument("seq_ckpt")
    ap.add_argument("run_dir")
    ap.add_argument("--star", default="gpn-star-hg38-m447-25m")
    ap.add_argument("--table", default="ccre_biosample_state_v1")
    ap.add_argument("--new-mol", action="store_true")
    a = ap.parse_args()
    assemble(a.seq_ckpt, Path(a.run_dir), a.star, a.table, a.new_mol)
