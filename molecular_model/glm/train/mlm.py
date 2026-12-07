"""MLM training (single-node DDP, bf16 autocast) for seq-only (ARSENAL) and conditioned (CondLM) models,
with optional auxiliary heads (molecular, Atlas, transcription initiation, phylo, conservation) set by the training config.
Logs (rank 0) go to res/<experiment>/logs/ (TensorBoard tb/, train_log.tsv). Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node 4 -m glm.train.mlm configs/train/E002.yaml
"""
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torch.utils.tensorboard import SummaryWriter

from glm import paths
from glm.data.biosample import BiosampleTable
from glm.data.dataset import DistributedWeightedSampler, WindowDataset, cluster_weights
from glm.data.orthologs import OrthologStore
from glm.data.packing import BucketBatchSampler, NullWindows, OrthologWindows, PackedDataset, PartnerGraph, SpeciesConcat
from glm.data.genome import MASK_TOKEN
from glm.eval.quick import QuickEval
from glm.eval.score import PackedScorer
from glm.model.arsenal import ArsenalConfig, ArsenalLM
from glm.model.conditioned import BLOCK, CondConfig, CondLM
from glm.data.ag_neutral import NEUTRAL_MAX_CODE
from glm.data.ag_atlas_targets import AtlasTable
from glm.data.cage import CageTable
from glm.data.site_targets import SiteTable
from glm.data.tx_targets import TxTable
from glm.model.molhead import cage_mse, factor_loglik, normal_points, tf_bce
from glm.model.phylo import build_tree, phylo_nll
from glm.utils.runinfo import write_run_info

RES = paths.RES
DATA = paths.DATA


def corrupt(tokens: torch.Tensor, loss_mask: torch.Tensor, mask_prob: float, gen: torch.Generator | None = None):
    """Return (input tokens, positions that count in the loss). Runs on the tokens' device."""
    def rand():
        return torch.rand(tokens.shape, device=tokens.device, generator=gen)
    selected = rand() < mask_prob
    to_mask = selected & (rand() < 0.8)
    to_random = selected & ~to_mask & (rand() < 2 / 3)
    x = torch.where(to_mask, torch.full_like(tokens, MASK_TOKEN), tokens)
    x = torch.where(to_random, torch.randint(0, 4, tokens.shape, device=tokens.device, generator=gen), x)
    return x, selected & loss_mask


COND_INPUTS = ("edge_type", "feats", "present", "seg_valid", "species", "orth_species", "col", "col_present", "seg_offset", "tx",
               "bios", "bios_state")
# seg_valid only with padding; species only multi-species (D3); orth_species / col / col_present only for evolutionary-MSA models;
# seg_offset only for long context (flanked corpus)


def as_batch(item, device) -> dict:
    """WindowDataset yields (tokens, loss_mask), PackedDataset yields a dict; normalize to a dict on the GPU."""
    if isinstance(item, (list, tuple)):
        item = {"tokens": item[0], "loss_mask": item[1]}
    return {k: v.to(device, non_blocking=True) for k, v in item.items()}


def phylo_setup(cfg: dict) -> dict | None:
    """Phylo-likelihood head config: {trees, names, weight, min_obs}; trees are NJ from pairwise distances of stored species (glm.model.phylo.build_tree)."""
    ph = cfg.get("phylo")
    if not ph:
        assert cfg["model"].get("phylo_heads", 0) == 0
        return None
    assert cfg["model"]["phylo_heads"] == len(ph["heads"]), "model.phylo_heads must equal the number of phylo.heads"
    import polars as pl
    assert ph["positions"] in ("selected", "all"), f"phylo.positions must be selected or all, not {ph['positions']}"
    sp = pl.read_parquet(DATA / "annot" / ph["store"] / "species.parquet")
    return {"trees": [build_tree(sp, h) for h in ph["heads"]], "names": list(ph["heads"]), "weight": ph["weight"], "min_obs": ph["min_obs"],
            "positions": ph["positions"]}


def mol_setup(cfg: dict) -> dict | None:
    """Explicit molecular head (E109+, glm.model.molhead): mol = {table, weight, frac, points[, cage/tf/tss: {table, weight}][, site: {...}]};
    model.mol_out must = 4 x n_biosamples [+ CAGE samples][+ TFs][+ TSS samples], output order [binary | CAGE | TF | TSS].
    site (E128+): per-site head (model.site_out = n DNase biosamples + 1); loss in mlm_mol_loss_sum."""
    m = cfg.get("mol")
    if not m:
        assert cfg["model"].get("mol_out", 0) == 0, "model.mol_out > 0 requires mol"
        return None
    assert not (cfg.get("phylo") or cfg.get("cons") or cfg.get("distill")), "molecular head not yet supported with phylo / cons / distill"
    n_cage = CageTable(m["cage"]["table"]).n if m.get("cage") else 0
    n_tf = CageTable(m["tf"]["table"]).n if m.get("tf") else 0
    n_tss = CageTable(m["tss"]["table"]).n if m.get("tss") else 0
    n_bin = cfg["model"]["mol_out"] - n_cage - n_tf - n_tss  # binary outputs = 4 x n_biosamples
    st = m.get("site")
    assert cfg["model"].get("site_out", 0) == (SiteTable(st["table"]).n_dnase + 1 if st else 0), "model.site_out must = n DNase biosamples in the site table + 1"
    at = m.get("atlas")
    mods = AtlasTable(at["table"]).meta["mods"] if at else []
    assert cfg["model"].get("atlas_out", 0) == 3 * len(mods), "model.atlas_out must = 3 x n Atlas modalities"
    tx = m.get("txi")  # E176+: transcription initiation {table, w_prof, w_count, delta}
    assert cfg["model"].get("txi_prof", 0) == (4 if tx else 0) and cfg["model"].get("txi_count", 0) == (TxTable(tx["table"]).n if tx else 0), \
        "model.txi_prof must = 4 (stranded PRO-cap / CAGE), model.txi_count must = n count columns of the tx table"
    return {"weight": m["weight"], "frac": m["frac"], "n_bin": n_bin, "n_cage": n_cage, "n_tf": n_tf, "n_tss": n_tss,
            "cage_weight": m["cage"]["weight"] if m.get("cage") else 0.0, "tf_weight": m["tf"]["weight"] if m.get("tf") else 0.0,
            "tss_weight": m["tss"]["weight"] if m.get("tss") else 0.0,
            "site": None if not st else {"w_dnase": st["w_dnase"], "w_fp": st["w_fp"]},
            "atlas": None if not at else {"weight": at["weight"], "delta": at["delta"], "names": [atlas_name(x) for x in mods]},
            "txi": None if not tx else {"w_prof": tx["w_prof"], "w_count": tx["w_count"], "delta": tx["delta"]},
            "points": normal_points(m["points"], cfg["model"].get("mol_factors", 8), seed=cfg["seed"])}


def atlas_name(mod: str) -> str:
    """Atlas modality name -> short name for logs / score columns (MAX_ABS_RNA_SEQ -> rna_seq, MERGED_SPLICING -> splicing)."""
    return mod.removeprefix("MAX_ABS_").removeprefix("MERGED_").lower()


def mlm_mol_loss_sum(model, batch, x, target, mol: dict, labels: torch.Tensor):
    """MLM + explicit molecular head (E109+): append n_mol rows "clean focal window + all-null node features" to the noised MLM input
    (sequence only, so z cannot be copied from aggregate features); one forward: LM head on the first B rows, molecular head on the last n_mol rows.
    n_mol = ceil(frac*B) (fixed static shape), sampled without replacement from rows with molecular targets; padded with row 0 at weight 0.
    Returns (MLM loss sum, molecular loss sum (per-row factor NLL over defined binary outputs plus weighted CAGE/TF/TSS/site/Atlas/txi terms, x weight),
    molecular row weight sum, {part name: per-row sum} (logging only)).
    Atlas part: Huber(delta) over non-NaN items of each focal position x 3 alt slots x modalities, x atlas.weight; 0 for rows without Atlas values."""
    tokens = batch["tokens"]
    b = x.shape[0]
    n_mol = max(1, math.ceil(mol["frac"] * b))  # labels: MLM targets (usually = tokens; with ag_neutral some neutral sites become random bases, see neutral_labels)
    valid = torch.nonzero(batch["mol_m"].any(1)).flatten()
    perm = valid[torch.randperm(len(valid), device=x.device)][:n_mol]
    w = torch.ones(n_mol, device=x.device)
    if len(perm) < n_mol:
        w[len(perm):] = 0
        perm = torch.cat([perm, perm.new_zeros(n_mol - len(perm))])
    inp = {}
    for k in COND_INPUTS:
        if k in batch:
            extra = batch[k][perm]
            if k in ("present", "bios", "bios_state"):  # molecular rows: node features and biosample conditions all null
                extra = torch.zeros_like(extra)
            inp[k] = torch.cat([batch[k], extra])
    site, atlas, txi = mol.get("site"), mol.get("atlas"), mol.get("txi")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        res = model(torch.cat([x, tokens[perm]]), **inp, return_mol=True, return_site=bool(site), return_atlas=bool(atlas), return_txi=bool(txi))
    logits, mol_logits = res[0], res[1]
    loss_sum = F.cross_entropy(logits[:b][target].float(), labels[target], reduction="sum")
    z, m = batch["mol_z"][perm], batch["mol_m"][perm]
    head = model.module.mol_head if hasattr(model, "module") else model._orig_mod.module.mol_head if hasattr(model, "_orig_mod") else model.mol_head
    nb = mol["n_bin"]
    ll = factor_loglik(mol_logits[b:, :nb], z[:, :nb], m[:, :nb], head.load[:nb], mol["points"])
    nll = -ll / m[:, :nb].sum(1).clamp(min=1)
    nc, nt, ns = mol["n_cage"], mol["n_tf"], mol["n_tss"]
    assert mol_logits.shape[1] == nb + nc + nt + ns
    parts = {}
    if nc:
        parts["cage_half_mse"] = cage_mse(mol_logits[b:, nb:nb + nc], z[:, nb:nb + nc], m[:, nb:nb + nc])
        nll = nll + mol["cage_weight"] * parts["cage_half_mse"]
    if nt:
        o = nb + nc
        parts["tf_bce"] = tf_bce(mol_logits[b:, o:o + nt], z[:, o:o + nt], m[:, o:o + nt])
        nll = nll + mol["tf_weight"] * parts["tf_bce"]
    if ns:
        o = nb + nc + nt
        parts["tss_bce"] = tf_bce(mol_logits[b:, o:o + ns], z[:, o:o + ns], m[:, o:o + ns])
        nll = nll + mol["tss_weight"] * parts["tss_bce"]
    if site:
        sp = res[2][b:].float()  # (n_mol, 350, n + 1)
        nd = sp.shape[-1] - 1
        dm, fm = batch["site_dm"][perm], batch["site_fm"][perm]
        e = (0.5 * (sp[..., :nd] - batch["site_dn"][perm].float()) ** 2).mean(-1)
        parts["site_dnase_half_mse"] = (e * dm).sum(1) / dm.sum(1).clamp(min=1)
        e = 0.5 * (sp[..., nd] - batch["site_fp"][perm].float()) ** 2
        parts["site_fp_half_mse"] = (e * fm).sum(1) / fm.sum(1).clamp(min=1)
        nll = nll + site["w_dnase"] * parts["site_dnase_half_mse"] + site["w_fp"] * parts["site_fp_half_mse"]
    if atlas:
        y = batch["atlas_y"][perm].float()  # (n_mol, 350, 3, n_mod), NaN = ignored
        pa = res[2 + bool(site)][b:].float().view(y.shape)
        ok = torch.isfinite(y)
        e = torch.where(ok, F.huber_loss(pa, torch.where(ok, y, 0.0), reduction="none", delta=atlas["delta"]), 0.0)
        okf = ok.float()
        parts["atlas_huber"] = e.sum((1, 2, 3)) / okf.sum((1, 2, 3)).clamp(min=1)
        per_mod = e.sum((1, 2)) / okf.sum((1, 2)).clamp(min=1)  # (n_mol, n_mod)
        for j, name in enumerate(atlas["names"]):
            parts[f"atlas_{name}"] = per_mod[:, j]
        nll = nll + atlas["weight"] * parts["atlas_huber"]
    if txi:  # transcription initiation (E176): see txi_loss; rows without targets (txi_ok False: mouse / ortholog) count 0
        parts["txi_prof_ce"], parts["txi_count_huber"] = txi_loss(res[-2][b:], res[-1][b:], batch["txi_prof"][perm], batch["txi_pm"][perm],
                                                                  batch["txi_cnt"][perm], batch["txi_ok"][perm], txi["delta"])
        nll = nll + txi["w_prof"] * parts["txi_prof_ce"] + txi["w_count"] * parts["txi_count_huber"]
    return loss_sum, mol["weight"] * (nll * w).sum(), w.sum(), {k: (v * w).sum() for k, v in parts.items()}


def txi_loss(prof_logits, count_pred, y, pm, z, ok, delta: float):
    """Two transcription-initiation losses (E176), one value per row (n,):
    profile = per-channel multinomial CE over positions (masked benchmark sites +-8 bp excluded), averaged over channels with total > 0;
    count = Huber(delta) of standardized stranded log1p counts, averaged over columns. Both are 0 for rows with ok = False."""
    lp, cp = prof_logits.float(), count_pred.float()
    pm = pm.bool()
    y = y.float() * pm[..., None]
    tot = y.sum(1)  # (n, channels)
    logp = torch.log_softmax(lp.masked_fill(~pm[..., None], -1e4), dim=1)  # finite large negative: no NaN even if a whole row is masked
    ce = -(torch.where(pm[..., None], logp, 0.0) * y).sum(1) / tot.clamp(min=1e-6)
    has = (tot > 0).float()
    okf = ok.float()
    prof = okf * (ce * has).sum(1) / has.sum(1).clamp(min=1)
    cnt = okf * F.huber_loss(cp, z.float(), reduction="none", delta=delta).mean(1)
    return prof, cnt


def neutral_labels(tokens: torch.Tensor, target: torch.Tensor, agn: torch.Tensor, p: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Soften MLM targets at AG molecular-neutral sites (E120+, glm.data.ag_neutral; molecular analogue of GPN-Star neutral randomization):
    selected focal positions (first 350 tokens) with code <= NEUTRAL_MAX_CODE get a uniform random base target with probability p.
    Inputs unchanged, only targets. Returns (labels, replaced positions)."""
    neutral = torch.zeros_like(target)
    neutral[:, :agn.shape[1]] = agn <= NEUTRAL_MAX_CODE
    r = target & neutral & (torch.rand(target.shape, device=target.device) < p)
    return torch.where(r, torch.randint(0, 4, tokens.shape, device=tokens.device), tokens), r


def tx_setup(cfg: dict) -> dict | None:
    """Gene-structure track (E080+): config tx_track = {name, p_drop} -> {track: TxTrack, p_drop}; model.tx_categories must equal N_TX."""
    t = cfg.get("tx_track")
    if not t:
        assert cfg["model"].get("tx_categories", 0) == 0
        return None
    from glm.data.tx_track import N_TX, TxTrack
    assert cfg["model"]["tx_categories"] == N_TX, f"model.tx_categories must equal {N_TX}"
    return {"track": TxTrack(t["name"]), "p_drop": t["p_drop"]}


def cons_setup(cfg: dict) -> dict | None:
    """Conservation regression head config: {scales, weight, names}; label arrays are read in build_datasets."""
    c = cfg.get("cons")
    if not c:
        assert cfg["model"].get("cons_scales", 0) == 0
        return None
    assert cfg["model"]["cons_scales"] == len(c["scales"]), "model.cons_scales must equal the number of cons.scales"
    assert all(k >= 0 for k in c["scales"])
    assert c["loss"] in ("gnll", "mse_trunc"), f"cons.loss must be gnll or mse_trunc, not {c['loss']}"
    return {"scales": list(c["scales"]), "weight": c["weight"], "loss": c["loss"], "names": [f"k{k}" for k in c["scales"]]}


def cons_targets(lab: torch.Tensor, scales: list[int]) -> torch.Tensor:
    """lab (B, L) per-site phyloP (NaN = missing) -> (B, L, n_scales): mean of non-missing values within +-k bp (window edges use in-window values);
    k = 0 is the site value; NaN if the window has no non-missing value."""
    ok = torch.isfinite(lab)
    v = torch.where(ok, lab, 0.0)
    cs = F.pad(v.cumsum(1), (1, 0))
    cn = F.pad(ok.float().cumsum(1), (1, 0))
    L = lab.shape[1]
    idx = torch.arange(L, device=lab.device)
    out = []
    for k in scales:
        if k == 0:
            out.append(torch.where(ok, lab, torch.nan))
            continue
        lo, hi = (idx - k).clamp(min=0), (idx + k + 1).clamp(max=L)
        n = cn[:, hi] - cn[:, lo]
        out.append(torch.where(n > 0, (cs[:, hi] - cs[:, lo]) / n.clamp(min=1), torch.nan))
    return torch.stack(out, -1)


def mlm_loss(model, batch, mask_prob, gen=None, focal_only=False, soft=True):
    """If the batch has distill_q (conservation distillation) and soft=True, the focal block uses soft-target CE -sum q*log p; other blocks use one-hot."""
    x, target = corrupt(batch["tokens"], batch["loss_mask"], mask_prob, gen)
    if focal_only:
        target[:, BLOCK:] = False
    return masked_loss_sum(model, batch, x, target, soft)


def masked_loss_sum(model, batch, x, target, soft=True, phylo: dict | None = None, stats: dict | None = None, cons: dict | None = None,
                    mlm_weight: float = 1.0):
    """Noised input x and loss positions target -> (loss sum, n positions).
    With phylo (training) and phylo_col in batch, add weight x per-head phylo NLL sums; with cons and cons_lab, add weight x sum over scales of Gaussian NLL
    or truncated squared error. stats accumulates per-head sums and counts for logging. The returned count is MLM positions only.
    mlm_weight: weight of the MLM cross-entropy (default 1; 0 = auxiliary targets only, E065)."""
    tokens = batch["tokens"]
    use_phylo = phylo is not None and "phylo_col" in batch
    use_cons = cons is not None and "cons_lab" in batch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        res = model(x, **{k: batch[k] for k in COND_INPUTS if k in batch}, **({"return_phylo": True} if use_phylo else {}),
                    **({"return_cons": True} if use_cons else {}))
    if use_phylo or use_cons:
        logits, *aux = res
        ph_out = aux.pop(0) if use_phylo else None
        cons_out = aux.pop(0) if use_cons else None
    else:
        logits = res
    if soft and "distill_q" in batch:
        q = F.one_hot(torch.where(tokens < 4, tokens, 0), 4).float()
        q[:, :BLOCK] = batch["distill_q"]
        loss_sum = -(q[target] * F.log_softmax(logits[target].float(), dim=-1)).sum()
    else:
        loss_sum = F.cross_entropy(logits[target].float(), tokens[target], reduction="sum")
    loss_sum = loss_sum * mlm_weight
    if use_phylo:
        where = target if phylo["positions"] == "selected" else batch["loss_mask"]
        sel = where[:, :BLOCK] & (tokens[:, :BLOCK] < 4)
        out = ph_out[:, :BLOCK][sel].float()  # (P, 5 x n_heads)
        cols = batch["phylo_col"].permute(0, 2, 1)[sel]  # (P, n_store)
        human = tokens[:, :BLOCK][sel]
        for j, tree in enumerate(phylo["trees"]):
            nll, n_obs = phylo_nll(out[:, 5 * j:5 * j + 5], human, cols, tree)
            ok = (n_obs >= phylo["min_obs"]).float()
            loss_sum = loss_sum + phylo["weight"] * (nll * ok).sum()
            if stats is not None:
                name = phylo["names"][j]
                stats[name] = stats.get(name, 0.0) + (nll * ok).sum().detach()
                stats[name + "_n"] = stats.get(name + "_n", 0.0) + ok.sum().detach()
    if use_cons:
        lab = batch["cons_lab"].float()
        if cons["loss"] == "mse_trunc":  # positive constraint only: truncate phyloP at >= 0 before scale averaging (E064)
            lab = torch.where(torch.isfinite(lab), lab.clamp(min=0.0), lab)
        y = cons_targets(lab, cons["scales"])  # (B, BLOCK, scales)
        pos = batch["loss_mask"][:, :BLOCK] & (tokens[:, :BLOCK] < 4)
        out = cons_out[:, :BLOCK].float().view(*y.shape[:2], -1, 2)  # (B, BLOCK, scales, [mean, log var])
        mu, logvar = out[..., 0], out[..., 1].clamp(-6.0, 6.0)
        for j, name in enumerate(cons["names"]):
            ok = pos & torch.isfinite(y[..., j])
            err2 = (torch.nan_to_num(y[..., j]) - mu[..., j]) ** 2
            g = 0.5 * (logvar[..., j] + err2 * torch.exp(-logvar[..., j])) if cons["loss"] == "gnll" else err2  # mse_trunc ignores the log-variance output
            loss_sum = loss_sum + cons["weight"] * (g * ok).sum()
            if stats is not None:
                stats["cons_" + name] = stats.get("cons_" + name, 0.0) + (g * ok).sum().detach()
                stats["cons_" + name + "_n"] = stats.get("cons_" + name + "_n", 0.0) + ok.sum().detach()
    return loss_sum, target.sum()


@torch.no_grad()
def validate(model, loader, mask_prob, device, prefix: str = "val", max_gpu_tokens: int | None = None) -> dict[str, float]:
    """<prefix>/loss: all blocks; <prefix>/loss_focal: focal block only (comparable to single-window models).
    max_gpu_tokens (optional): forward in sample chunks when exceeded (noise applied to the whole batch first, so masks match)."""
    model.eval()
    out = {}
    for name, focal_only in ((f"{prefix}/loss", False), (f"{prefix}/loss_focal", True)):
        gen = torch.Generator(device=device).manual_seed(1234)  # same masks every validation, so losses are comparable
        tot, n = torch.zeros((), device=device), torch.zeros((), device=device)
        for item in loader:
            batch = as_batch(item, device)
            x, target = corrupt(batch["tokens"], batch["loss_mask"], mask_prob, gen)
            if focal_only:
                target[:, BLOCK:] = False
            n_chunks = -(-batch["tokens"].numel() // max_gpu_tokens) if max_gpu_tokens else 1
            for sl in (slice(int(a[0]), int(a[-1]) + 1) for a in np.array_split(np.arange(x.shape[0]), n_chunks) if len(a)):
                s, _ = masked_loss_sum(model, {k: v[sl] for k, v in batch.items()}, x[sl], target[sl], soft=False)
                tot += s
            n += target.sum()
        dist.all_reduce(tot)
        dist.all_reduce(n)
        out[name] = (tot / n).item()
    model.train()
    return out


def evo_setup(cfg: dict) -> tuple[dict | None, OrthologStore | None]:
    """Training-config evo block -> (evo dict with n_species, OrthologStore), or (None, None). Model col_species /
    n_orth_species must match the number of stored species."""
    if not cfg.get("evo"):
        return None, None
    store = OrthologStore(cfg["evo"]["store"])
    evo = {**cfg["evo"], "n_species": store.n_species}
    m = cfg["model"]
    assert m["col_species"] == (store.n_species if evo["column"] else 0), "model.col_species inconsistent with stored species / column"
    assert m["n_orth_species"] == (store.n_species if evo["n_orth"] > 0 else 0), "model.n_orth_species inconsistent with stored species / n_orth"
    return evo, store


def build_datasets(cfg: dict):
    """Return (train_ds, val_ds, packer). packer is only used by QuickEval for conditioned models."""
    corpus = str(DATA / "train" / cfg["corpus"])
    aug_dir = str(DATA / "train" / cfg["aug"]) if cfg["aug"] else None
    # train_split: "train" = training chromosomes only; "all" = all chromosomes (production). val stays the val chromosomes (loss curve only under "all")
    split = cfg.get("train_split", "train")
    if split == "all" and cfg["arch"] == "cond":
        assert cfg["k_partners"] == 0, "all-chromosome training does not support packing yet: graph partners come only from the train split"
    train_w = WindowDataset(corpus, split, train=True, min_stretch=cfg["min_stretch"], aug_dir=aug_dir, p_aug=cfg["p_aug"])
    val_w = WindowDataset(corpus, "val", train=False, min_stretch=cfg["min_stretch"])  # no augmentation for validation
    if cfg["arch"] == "arsenal":
        return train_w, val_w, None
    assert cfg["arch"] == "cond"
    evo, store = evo_setup(cfg)
    distill = None
    if cfg.get("distill"):
        d = cfg["distill"]
        if store is None or store.name != d["store"]:
            assert store is None, "evo and distill must use the same ortholog store"
            store = OrthologStore(d["store"])
        mask = {"nonprimate": store.species["m447"].to_numpy() >= 243, "all": np.ones(store.n_species, bool)}[d["species"]]
        distill = {"lam": d["lam"], "min_aligned": d["min_aligned"], "pseudo": d["pseudo"], "species_mask": mask}
    ph = cfg.get("phylo")
    if ph:
        if store is None:
            store = OrthologStore(ph["store"])
        assert store.name == ph["store"], "evo / distill / phylo must use the same ortholog store"
    graph = PartnerGraph(cfg["graph"], cfg["corpus"], cfg["clusters"], tuple(cfg["edge_files"]), cfg["partner_sampling"])
    profile = cfg.get("profile")  # optional activity-profile embedding group (E022+); null for mouse (different profile space)
    assert cfg["model"].get("profile_dim", 0) == (profile["dim"] if profile else 0), "model.profile_dim must equal profile.dim"
    cn = cfg.get("cons")
    cons_lab = np.load(DATA / "annot" / cn["labels"] / f"{cn['track']}.f16.npy", mmap_mode="r") if cn else None
    ag = cfg.get("ag_neutral")  # E120+: {table, p}, target softening at AG molecular-neutral sites (glm.data.ag_neutral)
    agn_tab = np.load(DATA / "annot" / ag["table"] / "code.u8.npy", mmap_mode="r") if ag else None
    assert not ag or (cfg.get("mol") and cfg["k_partners"] == 0), "ag_neutral is only implemented on the molecular-head path without packing"
    tx = tx_setup(cfg)
    bc = cfg.get("biosample")  # C1 (E101+): {table, p, p_active}, cell-type-resolved conditioning (glm.data.biosample)
    bios_table = BiosampleTable(bc["table"]) if bc else None
    assert cfg["model"].get("n_biosamples", 0) == (bios_table.n if bc else 0), "model.n_biosamples must equal the number of biosample table columns"
    mc = cfg.get("mol")  # target table of the explicit molecular head (E109+); shared with biosample conditioning if the same table
    mol_table = None if not mc else (bios_table if bc and bc["table"] == mc["table"] else BiosampleTable(mc["table"]))
    cage_table = CageTable(mc["cage"]["table"]) if mc and mc.get("cage") else None  # E115+: CAGE targets follow the binary outputs
    tf_table = CageTable(mc["tf"]["table"]) if mc and mc.get("tf") else None  # E119+: TF-binding targets follow CAGE
    tss_table = CageTable(mc["tss"]["table"]) if mc and mc.get("tss") else None  # E130+: binary TSS-activity targets follow TF
    site_table = SiteTable(mc["site"]["table"]) if mc and mc.get("site") else None  # E128+: per-site targets (single-seq; row = corpus element index)
    atlas_table = AtlasTable(mc["atlas"]["table"]) if mc and mc.get("atlas") else None  # AG Atlas per-site targets (row = D4 corpus element index)
    txi_table = TxTable(mc["txi"]["table"]) if mc and mc.get("txi") else None  # E176+: transcription-initiation targets (row = D4 corpus element index)
    assert txi_table is None or txi_table.meta["corpus"] == cfg["corpus"], "transcription-initiation table must be built on the training corpus"
    if atlas_table is not None:
        assert_same_elements(cfg["corpus"], atlas_table.meta["corpus"])
    assert cage_table is None or cage_table.kind == "regression"
    assert tf_table is None or tf_table.kind == "binary"
    assert tss_table is None or tss_table.kind == "binary"
    assert site_table is None or site_table.meta["corpus"] == cfg["corpus"], "per-site table must be built on the training corpus"
    assert cfg["model"].get("mol_out", 0) == ((4 * mol_table.n + sum(t.n for t in (cage_table, tf_table, tss_table) if t is not None)) if mc else 0), \
        "model.mol_out must equal 4 x n biosamples of the molecular target table [+ CAGE samples][+ TFs][+ TSS samples]"
    train_ds = PackedDataset(train_w, graph, cfg["features"], cfg["k_partners"], evo, store if (evo or distill or ph) else None, distill, profile,
                             phylo=bool(ph), cons=cons_lab, tx=tx, bios=None if bc is None else {**bc, "table": bios_table}, mol=mol_table,
                             cage=cage_table, tf=tf_table, agn=agn_tab, tss=tss_table, site=site_table, atlas=atlas_table, txi=txi_table)
    val_ds = PackedDataset(val_w, graph, cfg["features"], cfg["k_partners"], evo, store if evo else None, profile=profile,
                           tx=None if tx is None else tx | {"p_drop": 0.0},  # val uses one-hot targets
                           bios=None if bc is None else {**bc, "table": bios_table})  # eval mode has no biosample (aggregate features only)
    species = None
    parts = [train_ds]
    sp_ids = [0]
    if cfg["mouse"] or cfg.get("orthologs") or cfg.get("null_windows"):
        assert evo is None, "multi-species concat does not support evolutionary MSA (alignment at inference) yet"
    if cfg["mouse"]:  # D3: human + mouse (no augmentation), each with own corpus, graph, node features; samples carry species id (0 = human, 1 = mouse)
        m = cfg["mouse"]
        mouse_w = WindowDataset(str(DATA / "train" / m["corpus"]), split, train=True, min_stretch=cfg["min_stretch"])
        mouse_graph = PartnerGraph(m["graph"], m["corpus"], m["clusters"], tuple(m["edge_files"]), cfg["partner_sampling"])
        parts.append(PackedDataset(mouse_w, mouse_graph, m["features"], cfg["k_partners"],
                                   profile={"graph": None, "dim": profile["dim"]} if profile else None))
        sp_ids.append(max(sp_ids) + 1)
    if cfg.get("orthologs"):  # multi-species ortholog single sequences (species ids last)
        o = cfg["orthologs"]
        ostore = store if store is not None and store.name == o["store"] else OrthologStore(o["store"])
        parts.append(OrthologWindows(train_w, ostore, o["min_cov"], train_ds.x.shape[1], train_ds.present.shape[1]))
        sp_ids.append(max(sp_ids) + 1)
    if cfg.get("null_windows"):  # null-mode samples (E021): human windows, single window, all-null features, species 0 (= uncond scoring input)
        parts.append(NullWindows(train_ds))
        sp_ids.append(0)
    if len(parts) > 1:
        train_ds = SpeciesConcat(parts, distill=distill is not None, species=sp_ids, phylo_species=store.n_species if ph else 0, cons=bool(cn),
                                 tx=tx is not None, bios=bc is not None, mol_out=cfg["model"].get("mol_out", 0), agn=bool(ag),
                                 site_dn=site_table.n_dnase if site_table is not None else 0,
                                 atlas_mods=atlas_table.n_mod if atlas_table is not None else 0,
                                 txi=(4, txi_table.n) if txi_table is not None else (0, 0))
        val_ds = SpeciesConcat([val_ds], tx=tx is not None, bios=bc is not None)  # validate on human only, comparable to single-species runs
        species = 0
        assert cfg["model"]["n_species"] == max(sp_ids) + 1, "model.n_species must equal the number of species ids (human, mouse, orthologs)"
    packer = PackedScorer(WindowDataset(corpus, "train", train=False, min_stretch=cfg["min_stretch"]), graph,
                          cfg["features"], cfg["k_partners"], cfg["corpus"], species=species, evo=evo, store=store, profile=profile,
                          tx=None if tx is None else tx["track"], bios=None if bc is None else {"table": bios_table, "col": None})
    return train_ds, val_ds, packer


def assert_same_elements(corpus: str, ref: str) -> None:
    """Element-indexed target tables built on corpus ref and used with another corpus require identical elements row by row (e.g. D4ctx_v1 = D4_v1 + flanks)."""
    if corpus == ref:
        return
    import polars as pl
    cols = ["idx", "chrom", "win_start"]
    a = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=cols)
    b = pl.read_parquet(DATA / "train" / ref / "elements.parquet", columns=cols)
    assert a.equals(b), f"corpus {corpus} elements differ from target-table corpus {ref}"


def build_loaders(cfg: dict, train_ds, val_ds, rank: int, world: int):
    """Return (train_dl, val_dls, train_sampler), val_dls = {log prefix: loader} (evo models add val_evo). arsenal: global_batch windows per batch; cond: bucketed by block count, ~tokens_per_step tokens per step."""
    val_idx = np.random.default_rng(0).choice(len(val_ds), cfg["val_size"], replace=False)
    if cfg["arch"] == "cond" and isinstance(train_ds, SpeciesConcat):
        # human and mouse use their own dedup weights (mouse x mouse.weight); ortholog samples = orthologs.weight x source human window dedup weight
        human, *rest = train_ds.parts
        ws = [cluster_weights(str(DATA / "train" / cfg["dedup"]), human.rows)]
        for part in rest:
            if isinstance(part, OrthologWindows):
                ws.append(cfg["orthologs"]["weight"] * cluster_weights(str(DATA / "train" / cfg["dedup"]), part.rows))
            elif isinstance(part, NullWindows):
                ws.append(cfg["null_windows"]["weight"] * cluster_weights(str(DATA / "train" / cfg["dedup"]), part.rows))
            else:
                ws.append(cfg["mouse"]["weight"] * cluster_weights(str(DATA / "train" / cfg["mouse"]["dedup"]), part.rows))
        w = np.concatenate(ws)
    elif cfg["dedup"]:
        w = cluster_weights(str(DATA / "train" / cfg["dedup"]), train_ds.rows)
    else:
        w = np.ones(len(train_ds))
    init = lambda k: np.random.seed((torch.initial_seed() + k) % 2**32)  # noqa: E731
    if cfg["arch"] == "arsenal":
        bs = cfg["global_batch"] // world
        n_epoch = cfg["samples_per_epoch"] or len(train_ds)
        if cfg["dedup"] or cfg["samples_per_epoch"]:
            train_sampler = DistributedWeightedSampler(w, n_epoch, rank, world, cfg["seed"])
        else:  # ARSENAL style: one pass over train per epoch
            train_sampler = DistributedSampler(train_ds, shuffle=True, seed=cfg["seed"], drop_last=True)
        train_dl = DataLoader(train_ds, bs, sampler=train_sampler, num_workers=cfg["num_workers"], pin_memory=True,
                              drop_last=True, persistent_workers=True, worker_init_fn=init)
        val = Subset(val_ds, val_idx)
        val_dl = DataLoader(val, bs, sampler=DistributedSampler(val, shuffle=False), num_workers=4)
        return train_dl, {"val": val_dl}, train_sampler
    # cond: samples per epoch from the token budget: tokens_per_epoch / (350 x expected blocks)
    max_part = train_ds.max_partners()
    evo = cfg.get("evo")
    evo_kw = {"n_orth": evo["n_orth"], "has_evo": True} if evo else {}
    p_evo = 1 - evo["p_no_evo"] if evo else 0.0
    exp_seg = 1 + (1 - cfg["p_single"]) * float((w * max_part).sum() / w.sum()) + p_evo * (evo["n_orth"] if evo else 0)
    n_epoch = int(cfg["tokens_per_epoch"] / (BLOCK * exp_seg))
    tpr = cfg["tokens_per_step"] // world
    train_sampler = BucketBatchSampler(max_part, tpr, rank, world, cfg["seed"], train=True, weights=w, num_samples=n_epoch,
                                       p_single=cfg["p_single"], p_no_evo=evo["p_no_evo"] if evo else 0.0, n_flank=train_ds.n_flank(), **evo_kw)
    train_dl = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=cfg["num_workers"], pin_memory=True,
                          persistent_workers=True, worker_init_fn=init)
    val_dl = {}
    for prefix, evo_eval in (("val", False), ("val_evo", True)) if evo else (("val", False),):  # val without evolutionary info, comparable to other arms
        vs = BucketBatchSampler(val_ds.max_partners(), tpr, rank, world, cfg["seed"], train=False, indices=val_idx,
                                evo_eval=evo_eval, n_flank=val_ds.n_flank(), **evo_kw)
        val_dl[prefix] = DataLoader(val_ds, batch_sampler=vs, num_workers=4)
    if rank == 0:
        print(f"cond: expected blocks {exp_seg:.2f}, {n_epoch:,} samples/epoch, ~{len(train_sampler)} steps/epoch")
        if isinstance(train_ds, SpeciesConcat):
            off = train_ds.off
            seg = 1 + (1 - cfg["p_single"]) * max_part  # expected blocks per sample
            for j, part in enumerate(train_ds.parts):
                sl = slice(off[j], off[j + 1])
                print(f"species part {j} ({type(part).__name__}): {len(part):,} samples, sampling weight share {w[sl].sum() / w.sum():.3f}, "
                      f"token share ~{(w[sl] * seg[sl]).sum() / (w * seg).sum():.3f}")
    return train_dl, val_dl, train_sampler


def build_model(cfg: dict):
    if cfg["arch"] == "arsenal":
        return ArsenalLM(ArsenalConfig(**cfg["model"]))
    return CondLM(CondConfig(**cfg["model"]))


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # rank 0 runs QuickEval alone at epoch end (~10 min for packed models on L40S); other ranks wait at the next allreduce;
    # the default 600 s NCCL timeout would kill training (as in E004), so raise it to 1 hour
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=1))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(cfg["seed"] + rank)
    np.random.seed(cfg["seed"] + rank)

    out = Path(cfg["out_dir"]) if "out_dir" in cfg else RES / cfg["experiment"]  # out_dir only for smoke tests (writes to scratch)
    if rank == 0:
        write_run_info(out, cfg)
        (out / "ckpt").mkdir(exist_ok=True)
        (out / "logs").mkdir(exist_ok=True)
    dist.barrier()

    train_ds, val_ds, packer = build_datasets(cfg)
    train_dl, val_dl, train_sampler = build_loaders(cfg, train_ds, val_ds, rank, world)
    phylo = phylo_setup(cfg)
    cons = cons_setup(cfg)
    mol = mol_setup(cfg)

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warmup = cfg["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) if warmup else 1.0)
    start_epoch, step = 0, 0
    last = out / "ckpt/last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        if rank == 0:
            print(f"resumed from epoch {ck['epoch']} step {step}")
    ddp = DDP(model, device_ids=[local_rank])
    # cond bucketing gives at most K+1 static shapes; compile statically (dynamic shapes break SDPA/view) and raise the recompile limit
    torch._dynamo.config.cache_size_limit = 16
    train_fn = torch.compile(ddp, dynamic=False) if cfg["compile"] else ddp

    writer = SummaryWriter(out / "logs/tb") if rank == 0 else None
    quick = QuickEval(cfg["quick_eval"], packer) if rank == 0 and cfg["quick_eval"] else None
    log = open(out / "logs/train_log.tsv", "a") if rank == 0 else None
    if rank == 0 and start_epoch == 0:
        log.write("epoch\tstep\ttrain_loss\tval_loss\tseconds\n")
        print(f"params {sum(p.numel() for p in model.parameters()):,}; steps/epoch {len(train_dl)}")

    for epoch in range(start_epoch, cfg["epochs"]):
        train_sampler.set_epoch(epoch)
        t0, run_sum, run_n = time.time(), torch.zeros((), device=device), torch.zeros((), device=device)
        t_log, n_log, tok_log = time.time(), 0, 0
        for item in train_dl:
            batch = as_batch(item, device)
            tokens = batch["tokens"]
            # gradient accumulation: if the batch exceeds max_gpu_tokens, split by samples into n chunks (sync grads on the last only); same as one full backward
            n_chunks = -(-tokens.numel() // cfg["max_gpu_tokens"]) if cfg.get("max_gpu_tokens") else 1
            x, target = corrupt(tokens, batch["loss_mask"], cfg["mask_prob"])
            labels, soft = (neutral_labels(tokens, target, batch["agn"], cfg["ag_neutral"]["p"]) if cfg.get("ag_neutral")
                            else (tokens, None))
            c = target.sum()
            s = torch.zeros((), device=device)
            pstats = {} if (phylo or cons) else None
            mol_log = torch.zeros((), device=device)
            part_log = {}  # molecular loss parts (per molecular row mean, logging only)
            opt.zero_grad(set_to_none=True)
            bounds = np.cumsum([0] + [len(a) for a in np.array_split(np.arange(tokens.shape[0]), n_chunks)])
            for j in range(n_chunks):
                sl = slice(int(bounds[j]), int(bounds[j + 1]))  # slices are views; identical to no accumulation when n_chunks = 1
                ddp.require_backward_grad_sync = j == n_chunks - 1
                if mol:  # molecular loss averaged over each chunk's molecular rows, then over chunks (logged train loss is MLM only)
                    s_j, m_j, w_j, p_j = mlm_mol_loss_sum(train_fn, {k: v[sl] for k, v in batch.items()}, x[sl], target[sl], mol, labels[sl])
                    m_j = m_j / w_j.clamp(min=1) / n_chunks
                    (cfg.get("mlm_weight", 1.0) * s_j / c.clamp(min=1) + m_j).backward()  # mlm_weight = 0: MLM rows computed, zero gradient (arm B)
                    mol_log += m_j.detach()
                    for k, v in p_j.items():
                        part_log[k] = part_log.get(k, 0.0) + (v / w_j.clamp(min=1) / n_chunks).detach()
                else:
                    s_j, _ = masked_loss_sum(train_fn, {k: v[sl] for k, v in batch.items()}, x[sl], target[sl], phylo=phylo, stats=pstats,
                                             cons=cons, mlm_weight=cfg.get("mlm_weight", 1.0))
                    (s_j / c.clamp(min=1)).backward()
                s += s_j.detach()
            if phylo:  # logged train loss is MLM only (comparable across runs); phylo loss logged separately
                s = s - sum(phylo["weight"] * pstats[n] for n in phylo["names"])
            if cons:  # likewise: conservation regression loss logged separately
                s = s - sum(cons["weight"] * pstats["cons_" + n] for n in cons["names"] if "cons_" + n in pstats)
            loss = s / c.clamp(min=1)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"] or float("inf"))
            opt.step()
            sched.step()
            step += 1
            run_sum += s.detach()
            run_n += c
            n_log += tokens.shape[0] * world
            tok_log += tokens.numel() * world
            if rank == 0 and step % cfg["log_every"] == 0:
                dt_log = time.time() - t_log
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
                writer.add_scalar("train/grad_norm", grad_norm.item(), step)
                writer.add_scalar("train/frac_tokens_with_loss", c.item() / tokens.numel(), step)
                if soft is not None:  # fraction of loss positions with softened targets (neutral x p)
                    writer.add_scalar("train/frac_targets_softened", (soft.sum() / c.clamp(min=1)).item(), step)
                if mol:
                    if mol["weight"] > 0:
                        writer.add_scalar("train/mol_nll_per_output", (mol_log / mol["weight"]).item(), step)  # includes the extra parts (x their weights)
                    for k, v in part_log.items():  # cage_half_mse / tf_bce / tss_bce / site_dnase_half_mse / site_fp_half_mse / atlas_*
                        writer.add_scalar(f"train/{k}", v.item(), step)
                for n in (phylo["names"] if phylo else []):
                    writer.add_scalar(f"train/phylo_nll_{n}", (pstats[n] / max(float(pstats[n + '_n']), 1.0)).item(), step)
                for n in (cons["names"] if cons else []):
                    if "cons_" + n in pstats:
                        writer.add_scalar(f"train/cons_gnll_{n}", (pstats["cons_" + n] / max(float(pstats["cons_" + n + "_n"]), 1.0)).item(), step)
                writer.add_scalar("perf/samples_per_s", n_log / dt_log, step)
                writer.add_scalar("perf/tokens_per_s", tok_log / dt_log, step)
                writer.add_scalar("perf/max_mem_GB", torch.cuda.max_memory_allocated() / 1e9, step)
                t_log, n_log, tok_log = time.time(), 0, 0
            if cfg.get("max_steps") and step >= cfg["max_steps"]:
                break
        dist.all_reduce(run_sum)
        dist.all_reduce(run_n)
        train_loss = (run_sum / run_n).item()
        val = {k: x for prefix, dl in val_dl.items() for k, x in validate(ddp.module, dl, cfg["mask_prob"], device, prefix, cfg.get("max_gpu_tokens")).items()}
        val_loss = val["val/loss_focal"]
        if rank == 0:
            dt = time.time() - t0
            print(f"epoch {epoch} step {step} train {train_loss:.4f} val {val_loss:.4f} ({dt:.0f}s)", flush=True)
            log.write(f"{epoch}\t{step}\t{train_loss:.5f}\t{val_loss:.5f}\t{dt:.0f}\n")
            log.flush()
            for k, x in val.items():
                writer.add_scalar(k, x, step)
            writer.add_scalar("train/epoch_loss", train_loss, step)
            writer.add_scalar("perf/epoch_seconds", dt, step)
            writer.add_scalar("progress/epoch", epoch, step)
            if quick is not None and ((epoch + 1) % cfg["quick_eval_every"] == 0 or epoch + 1 == cfg["epochs"]):
                t_q = time.time()
                res = quick(model, device)
                for k, x in res.items():
                    writer.add_scalars(f"bench/{k}", {"ours": x, "ARSENAL_E001": quick.ref[k]}, step)
                print("quick eval " + " ".join(f"{k}={x:.4f}" for k, x in res.items()) + f" ({time.time() - t_q:.0f}s)", flush=True)
            writer.flush()
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "epoch": epoch, "step": step, "val_loss": val_loss, "config": cfg}
            torch.save(ck, out / "ckpt/last.tmp")
            os.replace(out / "ckpt/last.tmp", last)
            if (epoch + 1) % cfg["keep_every"] == 0 or epoch + 1 == cfg["epochs"]:
                torch.save({"model": model.state_dict(), "epoch": epoch, "step": step, "val_loss": val_loss, "config": cfg},
                           out / f"ckpt/epoch{epoch:03d}.pt")
        if cfg.get("max_steps") and step >= cfg["max_steps"]:
            break
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
