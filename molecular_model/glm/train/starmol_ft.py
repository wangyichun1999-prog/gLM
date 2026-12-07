"""G2 (from E124): joint training of the GPN-Star backbone + a human-row molecular head (glm.model.starmol).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 helper/env/in_env.sh torchrun --standalone --nproc_per_node 4 -m glm.train.starmol_ft CONFIG.yaml

Each step has two sub-batches: star (conserved windows, original GPN-Star target, anchors against forgetting) and
mol (cCRE windows, molecular loss only, no MLM loss; human row unmasked).
Loss = star weighted CE + mol.weight * molecular loss. AdamW (lr_star, lr_new), warmup + cosine, bf16, grad_clip.
Both window kinds are reverse-complemented (p = 0.5); cCRE windows are jittered within +/-JITTER (center for val/scoring).
Outputs res/<experiment>/: config.yaml, ckpt/{last.pt, stepNNNNNN.pt}, logs/{tb, train_log.tsv}.
"""
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.tensorboard import SummaryWriter

from glm import paths
from glm.data.biosample import BiosampleTable
from glm.data.cage import CageTable
from glm.data.gpnstar_train import CCRE, JITTER, STAR, WINDOW, Corpus, max_smooth
from glm.data.genome import Genome
from glm.data.msa import _LUT, COMPLEMENT, GAP, MASK, open_stores, read_msa
from glm.data.site_targets import SiteTable
from glm.model.molhead import cage_mse, factor_loglik, mol_targets, normal_points
from glm.model.starmol import StarMol, build, init_mol_bias
from glm.train.gpnstar_ft import combine, loss_terms, lr_factor, to_dev
from glm.utils.runinfo import write_run_info

DATA, RES = paths.DATA, paths.RES


class KindSampler(Sampler):
    """Infinite sampler over one window kind -> (kind, row, seed); fixed > 0 yields the first `fixed` rows (validation)."""

    def __init__(self, kind: int, n: int, seed: int, rank: int, fixed: int = 0):
        self.kind, self.n, self.fixed = kind, n, fixed
        self.rng = np.random.default_rng([seed, rank, kind])

    def __len__(self):
        return self.fixed if self.fixed else 2 ** 62

    def __iter__(self):
        if self.fixed:
            r = np.random.default_rng([12345, self.kind])
            for i, s in zip(r.choice(self.n, self.fixed, replace=False), r.integers(0, 2 ** 62, self.fixed)):
                yield self.kind, int(i), int(s)
            return
        while True:
            yield self.kind, int(self.rng.integers(self.n)), int(self.rng.integers(2 ** 62))


class StarMolDataset(Dataset):
    def __init__(self, cfg: dict, clade_labels: np.ndarray, table: BiosampleTable, reg: CageTable | None, split: str, train: bool,
                 site: SiteTable | None = None):
        """site (from E126): per-site targets; cCRE windows shift by multiples of 16 bp (train 0-96, val/scoring 48);
        with cfg["ctx"] > 256 the human row is extended to ctx from hg38 (MSA only in the central 256 bp)."""
        self.cfg, self.train, self.table, self.reg, self.site = cfg, train, table, reg, site
        self.ctx = cfg.get("ctx", WINDOW)
        assert self.ctx == WINDOW or site is not None, "long context only with per-site targets (E126)"
        self._genome = None
        self.star = Corpus(cfg["star_corpus"], STAR, split)
        self.ccre = Corpus(cfg["ccre_corpus"], CCRE, split)
        assert self.ccre.idx.max() < table.n_ccre
        self.labels = np.asarray(clade_labels)
        self.n_clades = int(self.labels.max()) + 1
        self.members_nonhuman = [m[m != 0] for m in (np.flatnonzero(self.labels == k) for k in range(self.n_clades))]
        self.msa_root = Path(cfg["msa_root"])
        self._stores = None

    def __len__(self):
        return len(self.star) + len(self.ccre)

    def __getitem__(self, key):
        kind, i, seed = key
        if self._stores is None:  # opened per DataLoader worker
            self._stores = open_stores(self.msa_root)
            if self.ctx > WINDOW:
                self._genome = Genome(str(DATA / "ref/hg38.fa"))
        rng = np.random.default_rng(seed)
        return self._star(i, rng) if kind == STAR else self._mol(i, rng)

    def _star(self, i: int, rng) -> dict:
        """Original GPN-Star training sample (base target as in glm.train.unified_ft.UnifiedDataset, without the seq part)."""
        c, corp = self.cfg, self.star
        row = int(corp.rows[i])
        start, chrom = int(corp.start[row]), str(corp.chrom[row])
        msa = read_msa(self._stores, chrom, start, start + WINDOW)
        phylop = np.asarray(corp.phylop[row], np.float32)[:WINDOW]
        phast_s = max_smooth(np.asarray(corp.phastcons[row], np.float32) / 255)[:WINDOW]
        lower = np.asarray(corp.lower[row])[:WINDOW]
        if rng.random() < 0.5:
            msa = COMPLEMENT[msa[::-1]]
            phylop, lower, phast_s = phylop[::-1], lower[::-1], phast_s[::-1]
        n_t = c["n_targets"]
        clades = rng.choice(self.n_clades, n_t - 1, replace=False)
        tgt = np.concatenate([[0], [rng.choice(self.members_nonhuman[k]) for k in clades]]).astype(np.int64)
        inp = msa[:, tgt].copy()
        tgt_clade = self.labels[tgt]
        clade_sel = rng.random((WINDOW, self.n_clades)) < c["mask_prob"]
        sel = clade_sel[:, tgt_clade] & (inp != GAP)
        labels = np.where(sel, inp.astype(np.int64), -100)
        if c["flip_nonconserved"] > 0:
            flip = ((phast_s < c["flip_nonconserved"]) & (rng.random(WINDOW) < 0.5))[:, None] & sel
            labels = np.where(flip, rng.integers(1, 5, labels.shape), labels)
        inp[sel & (rng.random(sel.shape) < 0.9)] = MASK
        src = msa.copy()
        clade_mask = np.zeros((WINDOW, self.n_clades), bool)
        for j in range(n_t):
            clade_mask[:, tgt_clade[j]] |= sel[:, j]
        src[clade_mask[:, self.labels]] = MASK
        w = np.where(lower, 0.1, 1.0) * np.fmax(phylop, 1.0) * (0.1 + phast_s)
        return {"input_ids": torch.from_numpy(inp), "source_ids": torch.from_numpy(np.ascontiguousarray(src)),
                "target_species": torch.from_numpy(tgt), "labels": torch.from_numpy(labels),
                "weight": torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)), "kind": torch.tensor(STAR)}

    def _mol(self, i: int, rng) -> dict:
        corp = self.ccre
        row = int(corp.rows[i])
        if self.site is None:
            off = int(rng.integers(0, 2 * JITTER + 1)) if self.train else JITTER
        else:
            off = 16 * int(rng.integers(0, 7)) if self.train else 48
        start, chrom = int(corp.start[row]) + off, str(corp.chrom[row])
        msa = read_msa(self._stores, chrom, start, start + WINDOW)
        if self.ctx > WINDOW:
            fl = (self.ctx - WINDOW) // 2
            human = _LUT[np.frombuffer(self._genome.fetch(chrom, start - fl, start + WINDOW + fl).encode("ascii"), np.uint8)]
        else:
            human = msa[:, 0]
        out = {}
        if self.site is not None:
            dn, dm, fp, fm = self.site.window(row, off)
        rc = rng.random() < 0.5
        if rc:
            msa, human = COMPLEMENT[msa[::-1]], COMPLEMENT[human[::-1]]
            if self.site is not None:
                dn, dm, fp, fm = dn[::-1], dm[::-1], fp[::-1], fm[::-1]
        if self.site is not None:
            out = {"site_y": torch.from_numpy(np.ascontiguousarray(dn)), "site_m": torch.from_numpy(np.ascontiguousarray(dm)),
                   "fp_y": torch.from_numpy(np.ascontiguousarray(fp)), "fp_m": torch.from_numpy(np.ascontiguousarray(fm))}
        z, m = mol_targets(self.table, int(corp.idx[row]), cage=self.reg)
        return {"human": torch.from_numpy(np.ascontiguousarray(human)), "source_ids": torch.from_numpy(np.ascontiguousarray(msa)),
                "mol_z": torch.from_numpy(z), "mol_m": torch.from_numpy(m), **out}


def mol_loss(outs, b: dict, load: torch.Tensor, pts: torch.Tensor, n_bin: int, reg_w: float, site_w: tuple[float, float]):
    """outs = StarMol.mol_outputs -> (per-sample molecular loss (B,), binary part, element regression 0.5*MSE, per-bin DNase 0.5*MSE, per-base footprint 0.5*MSE)."""
    logits, site, fp = outs
    z, m = b["mol_z"], b["mol_m"]
    ll = factor_loglik(logits[:, :n_bin], z[:, :n_bin], m[:, :n_bin], load[:n_bin], pts)
    nll = -ll / m[:, :n_bin].sum(1).clamp(min=1)
    zero = torch.zeros_like(nll)
    reg = cage_mse(logits[:, n_bin:], z[:, n_bin:], m[:, n_bin:]) if logits.shape[1] > n_bin else zero
    if site is None:
        return nll + reg_w * reg, nll, reg, zero, zero
    sm = b["site_m"][:, :, None].float().expand_as(site)
    sl = (0.5 * (site.float() - b["site_y"]) ** 2 * sm).sum((1, 2)) / sm.sum((1, 2)).clamp(min=1)
    fm = b["fp_m"].float()
    fl = (0.5 * (fp.float() - b["fp_y"]) ** 2 * fm).sum(1) / fm.sum(1).clamp(min=1)
    return nll + reg_w * reg + site_w[0] * sl + site_w[1] * fl, nll, reg, sl, fl


@torch.no_grad()
def validate(model: StarMol, star_loader, mol_loader, device, pts, n_bin, reg_w, site_w) -> dict[str, float]:
    model.eval()
    num, den = 0.0, 0.0
    for b in star_loader:
        b = to_dev(b, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t = loss_terms(model.star_logits(b["input_ids"], b["source_ids"], b["target_species"]), b)["star"]
        num, den = num + t[0].item(), den + t[1].item()
    acc = np.zeros(5)
    n = 0
    for b in mol_loader:
        b = to_dev(b, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = model.mol_outputs(b["human"], b["source_ids"])
        parts = mol_loss(outs, b, model.mol_head.load, pts, n_bin, reg_w, site_w)
        acc += np.array([p.sum().item() for p in parts])
        n += len(b["human"])
    model.train()
    return {"star": num / den, "mol": acc[0] / n, "mol_bin": acc[1] / n, "mol_reg": acc[2] / n, "site": acc[3] / n, "fp": acc[4] / n}


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local % torch.cuda.device_count())
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=1))
    torch.manual_seed(cfg["seed"] + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    mc = cfg["mol"]
    table = BiosampleTable(mc["table"])
    reg = CageTable(mc["cage"]["table"]) if mc.get("cage") else None
    assert reg is None or reg.kind == "regression"
    n_bin = 4 * table.n
    assert mc["n_out"] == n_bin + (reg.n if reg else 0), "mol.n_out = 4*n_bios + number of regression outputs"
    reg_w = mc["cage"]["weight"] if reg else 0.0
    site = SiteTable(mc["site"]["table"]) if mc.get("site") else None
    assert site is None or site.n_dnase == mc["site"]["n_dnase"]
    site_w = (mc["site"]["w_dnase"], mc["site"]["w_fp"]) if site else (0.0, 0.0)
    model = build(cfg)
    out = RES / cfg["experiment"]
    d = cfg["data"]
    labels = model.star.info.labels
    train_ds = StarMolDataset(d, labels, table, reg, split=d["split"], train=True, site=site)
    step = 0
    last = out / "ckpt/last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        step = ck["step"]
    else:  # new run: molecular head bias = target baseline (4,000 random cCRE windows)
        r = np.random.default_rng(cfg["seed"])
        zm = [mol_targets(table, int(train_ds.ccre.idx[int(train_ds.ccre.rows[i])]), cage=reg) for i in r.choice(len(train_ds.ccre), 4000, replace=False)]
        init_mol_bias(model, np.stack([a for a, _ in zm]), np.stack([b for _, b in zm]), n_bin)
        if site is not None:  # per-site head bias = target mean (DNase bins standardized ~0; footprint uses build-time mean)
            with torch.no_grad():
                model.fp_head.bias.fill_(float(site.meta["mean_fp"]))
    if rank == 0:
        write_run_info(out, cfg)
        (out / "ckpt").mkdir(exist_ok=True)
        (out / "logs").mkdir(exist_ok=True)
    model = model.to(device)
    groups = {"star": [p for n, p in model.named_parameters() if n.startswith("star.")],
              "new": [p for n, p in model.named_parameters() if n.startswith(("mol_head.", "site_head.", "fp_head."))]}
    opt = torch.optim.AdamW([{"params": groups[g], "lr": cfg[f"lr_{g}"], "base_lr": cfg[f"lr_{g}"], "name": g} for g in ("star", "new")],
                            weight_decay=cfg["weight_decay"])
    if last.exists():
        opt.load_state_dict(ck["opt"])
        if rank == 0:
            print(f"resuming from {last} (step {step})", flush=True)
        del ck
    net = DDP(model, device_ids=[device.index]) if world > 1 else model
    core = model
    pts = normal_points(mc["points"], model.mol_head.load.shape[1]).to(device)

    def loader(kind, n, bs, fixed=0, nw=None):
        ds = train_ds if not fixed else StarMolDataset(d, labels, table, reg, split=cfg["val_split"], train=False, site=site)
        s = KindSampler(kind, len(ds.star) if kind == STAR else len(ds.ccre), cfg["seed"] * 1000 + step, rank, fixed)
        return DataLoader(ds, batch_size=bs, sampler=s, num_workers=nw if nw is not None else cfg["num_workers"], pin_memory=True,
                          persistent_workers=not fixed, prefetch_factor=4)
    it_star = iter(loader(STAR, 0, cfg["batch_star"]))
    it_mol = iter(loader(CCRE, 0, cfg["batch_mol"]))
    vs = vm = None
    if rank == 0 and cfg["val_size"] > 0:
        vs = loader(STAR, 0, cfg["batch_star"], fixed=cfg["val_size"] // 4, nw=4)
        vm = loader(CCRE, 0, cfg["batch_mol"], fixed=cfg["val_size"], nw=4)
    tb = SummaryWriter(out / "logs/tb") if rank == 0 else None
    log_path = out / "logs/train_log.tsv"
    cols = ["star", "mol", "mol_bin", "mol_reg", "site", "fp"]
    if rank == 0 and not log_path.exists():
        log_path.write_text("step\ttrain_loss\t" + "\t".join(f"train_{k}" for k in cols) + "\t" + "\t".join(f"val_{k}" for k in cols)
                            + "\tsamples_per_s\tmax_mem_gb\telapsed_s\n")
    if rank == 0 and vs is not None and step == 0:
        v = validate(core, vs, vm, device, pts, n_bin, reg_w, site_w)
        print(f"step 0 val {v}", flush=True)
        with log_path.open("a") as fh:
            fh.write("0\tnan\t" + "\tnan" * len(cols) + "".join(f"\t{v[k]:.5f}" for k in cols) + "\tnan\tnan\t0\n")
    mw = mc["weight"]
    model.train()
    t0 = t_log = time.time()
    run = np.zeros(7)
    nrun = 0
    last_train = [np.nan] * 8
    per_step = (cfg["batch_star"] + cfg["batch_mol"]) * world
    while step < cfg["max_steps"]:
        f = lr_factor(step, cfg)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        bs, bm = to_dev(next(it_star), device), to_dev(next(it_mol), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):  # one forward for both sub-batches (StarMol.forward); single DDP grad sync
            star_lg, mol_out = net(bs["input_ids"], bs["source_ids"], bs["target_species"], bm["human"], bm["source_ids"], cfg["grad_ckpt"])
        star_loss = combine(loss_terms(star_lg, bs))
        ml, mb, mr, msl, mfl = mol_loss(mol_out, bm, core.mol_head.load, pts, n_bin, reg_w, site_w)
        loss = star_loss + mw * ml.mean()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        run += np.array([loss.item(), star_loss.item(), ml.mean().item(), mb.mean().item(), mr.mean().item(), msl.mean().item(), mfl.mean().item()])
        nrun += 1
        if rank == 0 and step % cfg["log_every"] == 0:
            dt = time.time() - t_log
            vals = run / nrun
            sps = per_step * cfg["log_every"] / dt
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"step {step} loss {vals[0]:.4f} star {vals[1]:.4f} mol {vals[2]:.4f} (bin {vals[3]:.4f} reg {vals[4]:.4f} site {vals[5]:.4f} fp {vals[6]:.4f})gnorm {gnorm:.3f} "
                  f"lr_star {opt.param_groups[0]['lr']:.2e} {sps:.1f} samples/s mem {mem:.1f} GB", flush=True)
            for k, val in zip(["loss/train", "loss/train_star", "loss/train_mol", "loss/train_mol_bin", "loss/train_mol_reg", "loss/train_site", "loss/train_fp"], vals):
                tb.add_scalar(k, val, step)
            tb.add_scalar("grad_norm", float(gnorm), step)
            tb.add_scalar("throughput/samples_per_s", sps, step)
            tb.add_scalar("mem/max_gb", mem, step)
            last_train = [*vals, sps]
            run[:] = 0
            nrun = 0
            t_log = time.time()
        if step % cfg["val_every"] == 0 or step == cfg["max_steps"]:
            if rank == 0:
                v = validate(core, vs, vm, device, pts, n_bin, reg_w, site_w) if vs is not None else {k: np.nan for k in cols}
                for k, val in v.items():
                    tb.add_scalar(f"val/{k}", val, step)
                with log_path.open("a") as fh:
                    fh.write(f"{step}\t{last_train[0]:.5f}\t" + "\t".join(f"{x:.5f}" for x in last_train[1:7]) + "".join(f"\t{v[k]:.5f}" for k in cols)
                             + f"\t{last_train[7]:.2f}\t{torch.cuda.max_memory_allocated() / 1e9:.1f}\t{time.time() - t0:.0f}\n")
                print(f"step {step} val {v}", flush=True)
            if world > 1:
                dist.barrier()
        if rank == 0 and (step % cfg["save_every"] == 0 or step == cfg["max_steps"]):
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "config": cfg}
            torch.save(ck, out / "ckpt/last.pt.tmp")
            os.replace(out / "ckpt/last.pt.tmp", last)
            if step % cfg["keep_every"] == 0 or step == cfg["max_steps"]:
                torch.save({"model": model.state_dict(), "step": step, "config": cfg}, out / f"ckpt/step{step:06d}.pt")
    if tb is not None:
        tb.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
