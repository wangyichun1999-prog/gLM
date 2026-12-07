"""E111 v1: joint training of the unified model (glm.model.unified).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 helper/env/in_env.sh torchrun --standalone --nproc_per_node 1 -m glm.train.unified_ft CONFIG.yaml

Model: original GPN-Star (star_base) + seq backbone with molecular head (init.seq_ckpt; or init.new_mol for smoke tests) + zero-init bridge.
Data: star conserved windows and cCRE windows mixed by p_star, both with the same GPN-Star base target; seq input is the
co-centered 350 bp human sequence (masked at target positions); molecular loss only on cCRE windows.
Loss = base-head weighted CE + mol_weight * mean(-log p(z | x) / n_defined). AdamW with three lr groups, warmup + cosine, bf16.
Outputs config.yaml (with seq_config), ckpt/{last.pt, step*.pt}, logs/{tb, train_log.tsv} under out_dir or res/<experiment>/.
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
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from glm import paths
from glm.data.biosample import BiosampleTable
from glm.data.genome import MASK_TOKEN, Genome, encode, revcomp_tokens
from glm.data.gpnstar_train import CCRE, JITTER, STAR, WINDOW, Corpus, MixSampler, max_smooth
from glm.data.msa import COMPLEMENT, GAP, MASK, open_stores, read_msa
from glm.model.gpnstar import load_pretrained
from glm.model.molhead import factor_loglik, mol_targets, normal_points
from glm.model.unified import OFFSET, SEQ_WINDOW, UnifiedModel, build_seq
from glm.train.gpnstar_ft import combine, loss_terms, lr_factor, to_dev
from glm.utils.runinfo import write_run_info

DATA, RES = paths.DATA, paths.RES


class UnifiedDataset(Dataset):
    """key = (kind, corpus row, seed) (MixSampler). Base target follows the star branch of glm.data.gpnstar_train.G1Dataset."""

    def __init__(self, cfg: dict, clade_labels: np.ndarray, table: BiosampleTable, split: str = "all", train: bool = True):
        self.cfg, self.train, self.table = cfg, train, table
        self.star = Corpus(cfg["star_corpus"], STAR, split)
        self.ccre = Corpus(cfg["ccre_corpus"], CCRE, split)
        assert self.ccre.idx.max() < table.n_ccre, "cCRE corpus element index exceeds the biosample table"
        self.labels = np.asarray(clade_labels)
        self.n_clades = int(self.labels.max()) + 1
        self.members_nonhuman = [m[m != 0] for m in (np.flatnonzero(self.labels == k) for k in range(self.n_clades))]
        self.human_clade = int(self.labels[0])
        self.msa_root = Path(cfg["msa_root"])
        self._stores = self._genome = None

    def __len__(self):
        return len(self.star) + len(self.ccre)

    def __getitem__(self, key):
        kind, i, seed = key
        if self._stores is None:  # opened per DataLoader worker
            self._stores, self._genome = open_stores(self.msa_root), Genome(str(DATA / "ref/hg38.fa"))
        rng = np.random.default_rng(seed)
        c = self.cfg
        corp = self.star if kind == STAR else self.ccre
        row = int(corp.rows[i])
        off = int(rng.integers(0, 2 * JITTER + 1)) if (kind == CCRE and self.train) else (JITTER if kind == CCRE else 0)
        start = int(corp.start[row]) + off
        chrom = str(corp.chrom[row])
        msa = read_msa(self._stores, chrom, start, start + WINDOW)
        seq = encode(self._genome.fetch(chrom, start - OFFSET, start - OFFSET + SEQ_WINDOW)).astype(np.int64)
        phylop = np.asarray(corp.phylop[row], np.float32)[off:off + WINDOW]
        phast_s = max_smooth(np.asarray(corp.phastcons[row], np.float32) / 255)[off:off + WINDOW]
        lower = np.asarray(corp.lower[row])[off:off + WINDOW]
        if rng.random() < 0.5:  # reverse complement (seq flipped too: GPN-Star pos i = seq pos i + OFFSET on both strands)
            msa = COMPLEMENT[msa[::-1]]
            seq = revcomp_tokens(seq)
            phylop, lower, phast_s = phylop[::-1], lower[::-1], phast_s[::-1]
        n_t = c["n_targets"]
        clades = rng.choice(self.n_clades, n_t - 1, replace=False)
        tgt = np.concatenate([[0], [rng.choice(self.members_nonhuman[k]) for k in clades]]).astype(np.int64)
        inp = msa[:, tgt].copy()
        tgt_clade = self.labels[tgt]
        clade_sel = rng.random((WINDOW, self.n_clades)) < c["mask_prob"]
        sel = clade_sel[:, tgt_clade] & (inp != GAP)
        labels = np.where(sel, inp.astype(np.int64), -100)
        if c["flip_nonconserved"] > 0:  # randomize targets at neutral sites (same for both window kinds)
            flip = ((phast_s < c["flip_nonconserved"]) & (rng.random(WINDOW) < 0.5))[:, None] & sel
            labels = np.where(flip, rng.integers(1, 5, labels.shape), labels)
        inp[sel & (rng.random(sel.shape) < 0.9)] = MASK
        src = msa.copy()
        clade_mask = np.zeros((WINDOW, self.n_clades), bool)
        for j in range(n_t):
            clade_mask[:, tgt_clade[j]] |= sel[:, j]
        src[clade_mask[:, self.labels]] = MASK
        w = np.where(lower, 0.1, 1.0) * np.fmax(phylop, 1.0) * (0.1 + phast_s)
        seq_clean = seq.copy()
        hid = np.flatnonzero(clade_sel[:, self.human_clade]) + OFFSET  # positions selected in the human clade: also masked in seq (even if the human row is a gap)
        seq[hid] = MASK_TOKEN
        if kind == CCRE:
            z, m = mol_targets(self.table, int(self.ccre.idx[row]))
        else:
            z, m = np.zeros(4 * self.table.n, np.float32), np.zeros(4 * self.table.n, bool)
        return {"input_ids": torch.from_numpy(inp), "source_ids": torch.from_numpy(np.ascontiguousarray(src)),
                "target_species": torch.from_numpy(tgt), "labels": torch.from_numpy(labels),
                "weight": torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)), "kind": torch.tensor(kind),
                "seq_masked": torch.from_numpy(np.ascontiguousarray(seq)), "seq_clean": torch.from_numpy(np.ascontiguousarray(seq_clean)),
                "mol_z": torch.from_numpy(z), "mol_m": torch.from_numpy(m), "mol_valid": torch.tensor(kind == CCRE)}


def build_model(cfg: dict) -> tuple[UnifiedModel, dict]:
    """-> (model, seq_config). seq loaded from init.seq_ckpt; init.new_mol builds a new molecular head (smoke tests)."""
    ini = cfg["init"]
    ck = torch.load(ini["seq_ckpt"], map_location="cpu", weights_only=False)
    seq_cfg = {**ck["config"], "model": {**ck["config"]["model"]}}
    if ini.get("new_mol"):
        assert seq_cfg["model"].get("mol_out", 0) == 0
        seq_cfg["model"].update(mol_out=cfg["mol"]["n_out"], mol_factors=cfg["mol"]["factors"])
    seq = build_seq(seq_cfg)
    missing, unexpected = seq.load_state_dict(ck["model"], strict=not ini.get("new_mol"))
    assert not unexpected and all(k.startswith("mol_head.") for k in missing), (missing, unexpected)
    seq.head.requires_grad_(False)  # seq MLM head is unused in the loss (frozen; DDP needs grads for every trainable param)
    star = load_pretrained(DATA / "pretrained/gpn_star" / cfg["star_base"])
    return UnifiedModel(star, seq), seq_cfg


def param_groups(model: UnifiedModel, cfg: dict) -> list[dict]:
    groups = {"star": [], "seq": [], "new": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = "new" if (n.startswith("bridge.") or n.startswith("seq.mol_head.")) else ("star" if n.startswith("star.") else "seq")
        groups[g].append(p)
    return [{"params": groups[g], "lr": cfg[f"lr_{g}"], "base_lr": cfg[f"lr_{g}"], "name": g} for g in ("star", "seq", "new")]


def forward_losses(net, core: UnifiedModel, b: dict, pts: torch.Tensor, grad_ckpt: bool) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """net = core or its DDP wrapper -> (base-head loss_terms, molecular sum(-log p / n_defined) over cCRE windows, n cCRE windows)."""
    star_logits, mol = net(b, grad_ckpt=grad_ckpt)
    terms = loss_terms(star_logits, b)
    ll = factor_loglik(mol, b["mol_z"], b["mol_m"], core.seq.mol_head.load, pts)
    nll = -ll / b["mol_m"].sum(1).clamp(min=1)
    v = b["mol_valid"].float()
    return terms, (nll * v).sum(), v.sum()


@torch.no_grad()
def validate(model: UnifiedModel, loader, device, pts) -> dict[str, float]:
    model.eval()
    acc = {"star": [0.0, 0.0], "ccre": [0.0, 0.0], "mol": [0.0, 0.0]}
    for batch in loader:
        b = to_dev(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terms, mol_sum, n_mol = forward_losses(model, model, b, pts, False)
        for name, (num, den) in terms.items():
            acc[name][0] += num.item()
            acc[name][1] += den.item()
        acc["mol"][0] += mol_sum.item()
        acc["mol"][1] += n_mol.item()
    model.train()
    return {k: n / d for k, (n, d) in acc.items() if d > 0}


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
    model, seq_cfg = build_model(cfg)
    cfg = {**cfg, "seq_config": seq_cfg, "table": cfg["mol"]["table"]}  # scoring (glm.eval.unified_eval) rebuilds the seq backbone from seq_config and reads the biosample table
    out = Path(cfg["out_dir"]) if cfg.get("out_dir") else RES / cfg["experiment"]
    if rank == 0:
        write_run_info(out, cfg)
        (out / "ckpt").mkdir(exist_ok=True)
        (out / "logs").mkdir(exist_ok=True)
    model = model.to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg["weight_decay"])
    step = 0
    last = out / "ckpt/last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        if rank == 0:
            print(f"resuming from {last} (step {step})", flush=True)
    net = DDP(model, device_ids=[device.index]) if world > 1 else model
    pts = normal_points(cfg["mol"]["points"], model.seq.mol_head.load.shape[1]).to(device)
    table = BiosampleTable(cfg["mol"]["table"])
    assert 4 * table.n == model.seq.mol_head.fc2.out_features

    d = cfg["data"]
    labels = model.star.info.labels
    train_ds = UnifiedDataset(d, labels, table, split=d["split"], train=True)
    sampler = MixSampler(len(train_ds.star), len(train_ds.ccre), d["p_star"], cfg["seed"] * 1000 + step, rank)
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler, num_workers=cfg["num_workers"], pin_memory=True,
                        persistent_workers=True, prefetch_factor=4)
    val_loader = None
    if rank == 0 and cfg["val_size"] > 0:
        val_ds = UnifiedDataset(d, labels, table, split=cfg["val_split"], train=False)
        val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], num_workers=min(4, cfg["num_workers"]),
                                sampler=MixSampler(len(val_ds.star), len(val_ds.ccre), 0.5, 0, 0, fixed=cfg["val_size"]))
    tb = SummaryWriter(out / "logs/tb") if rank == 0 else None
    log_path = out / "logs/train_log.tsv"
    if rank == 0 and not log_path.exists():
        log_path.write_text("step\ttrain_loss\ttrain_star\ttrain_ccre\ttrain_mol\tval_star\tval_ccre\tval_mol\tsamples_per_s\tmax_mem_gb\telapsed_s\n")
    if rank == 0 and val_loader is not None and step == 0:
        v = validate(model, val_loader, device, pts)
        print(f"step 0 val {v}", flush=True)
        with log_path.open("a") as fh:
            fh.write(f"0\tnan\tnan\tnan\tnan\t{v.get('star', np.nan):.5f}\t{v.get('ccre', np.nan):.5f}\t{v.get('mol', np.nan):.5f}\tnan\tnan\t0\n")

    it = iter(loader)
    model.train()
    t0, t_log = time.time(), time.time()
    run = {k: 0.0 for k in ("loss", "star", "ccre", "mol", "n", "nstar", "nccre", "nmol")}
    gb = cfg["batch_size"] * cfg["grad_accum"] * world
    mw = cfg["mol"]["weight"]
    last_train = (np.nan,) * 5
    while step < cfg["max_steps"]:
        f = lr_factor(step, cfg)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        for micro in range(cfg["grad_accum"]):
            b = to_dev(next(it), device)
            sync = micro == cfg["grad_accum"] - 1
            ctx = net.no_sync() if (world > 1 and not sync) else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    terms, mol_sum, n_mol = forward_losses(net, model, b, pts, cfg["grad_ckpt"])
                base = combine(terms)
                mol_loss = mol_sum / n_mol.clamp(min=1)
                loss = base + mw * mol_loss
                (loss / cfg["grad_accum"]).backward()
            run["loss"] += loss.item()
            run["n"] += 1
            for name in ("star", "ccre"):
                num, den = terms[name]
                if den > 0:
                    run[name] += (num / den).item()
                    run["n" + name] += 1
            if n_mol > 0:
                run["mol"] += mol_loss.item()
                run["nmol"] += 1
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if rank == 0 and step % cfg["log_every"] == 0:
            dt = time.time() - t_log
            sps = gb * cfg["log_every"] / dt
            vals = [run["loss"] / run["n"], run["star"] / max(run["nstar"], 1), run["ccre"] / max(run["nccre"], 1), run["mol"] / max(run["nmol"], 1)]
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"step {step} loss {vals[0]:.4f} star {vals[1]:.4f} ccre {vals[2]:.4f} mol {vals[3]:.4f} gnorm {gnorm:.3f} "
                  f"lr_star {opt.param_groups[0]['lr']:.2e} {sps:.1f} samples/s mem {mem:.1f} GB", flush=True)
            for k, val in zip(("loss/train", "loss/train_star", "loss/train_ccre", "loss/train_mol"), vals):
                tb.add_scalar(k, val, step)
            for g in opt.param_groups:
                tb.add_scalar(f"lr/{g['name']}", g["lr"], step)
            tb.add_scalar("grad_norm", float(gnorm), step)
            tb.add_scalar("throughput/samples_per_s", sps, step)
            tb.add_scalar("mem/max_gb", mem, step)
            tb.add_scalar("bridge/weight_norm", float(model.bridge.weight.norm()), step)
            last_train = (*vals, sps)
            run = {k: 0.0 for k in run}
            t_log = time.time()
        if step % cfg["val_every"] == 0 or step == cfg["max_steps"]:
            if rank == 0:
                v = validate(model, val_loader, device, pts) if val_loader is not None else {}
                for k, val in v.items():
                    tb.add_scalar(f"val/{k}", val, step)
                tl, ts, tc, tm, sps = last_train
                with log_path.open("a") as fh:
                    fh.write(f"{step}\t{tl:.5f}\t{ts:.5f}\t{tc:.5f}\t{tm:.5f}\t{v.get('star', np.nan):.5f}\t{v.get('ccre', np.nan):.5f}\t"
                             f"{v.get('mol', np.nan):.5f}\t{sps:.2f}\t{torch.cuda.max_memory_allocated() / 1e9:.1f}\t{time.time() - t0:.0f}\n")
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
