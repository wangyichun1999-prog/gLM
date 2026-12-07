"""G1a: GPN-Star-M447 fine-tuning + molecular conditioning (adaLN-Zero, zero-init) + null mode (from 2026-11-23).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_P2P_DISABLE=1 helper/env/in_env.sh \\
      torchrun --standalone --nproc_per_node 4 -m glm.train.gpnstar_ft CONFIG.yaml

Model: glm.model.gpnstar.GPNStarCond = released GPN-Star weights (base, data/pretrained/gpn_star/<base>) + zero-init per-layer adaLN modulation + CondEncoder (6 z_local groups).
Data: glm.data.gpnstar_train (star conserved windows : cCRE windows = p_star : 1 - p_star; cCRE windows get all-null features with prob p_null; control arm p_null = 1).
Loss: weighted mean cross-entropy per window type (loss positions only), averaged over the types present in the batch.
Optim: AdamW (wd 0.01), lr_backbone for the backbone, lr_new for new params; warmup then cosine to lr x min_lr_frac; bf16 autocast;
  global batch = batch_size x grad_accum x n_gpus.
Output res/<experiment>/: config.yaml, git_commit.txt, code.diff, ckpt/{last.pt, step*.pt}, logs/tb, logs/train_log.tsv; resumes from ckpt/last.pt.
  Validation (curves only): fixed val_size samples (half star / half cCRE); cCRE loss with features vs null,
  null - features = loss reduction from features (0 at zero init).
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
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from glm import paths
from glm.data.gpnstar_train import CCRE, STAR, G1Dataset, MixSampler
from glm.model.gpnstar import GPNStarCond, load_pretrained
from glm.utils.runinfo import write_run_info

DATA, RES = paths.DATA, paths.RES


def build_model(cfg: dict) -> GPNStarCond:
    m = cfg["model"]
    star = load_pretrained(DATA / "pretrained/gpn_star" / cfg["base"], d_cond=m["d_cond"])
    return GPNStarCond(star, d_group=m["d_group"], p_cond_drop=m["p_cond_drop"])


def param_groups(model: GPNStarCond, cfg: dict) -> list[dict]:
    new = [p for n, p in model.named_parameters() if n.startswith("cond.") or ".mod." in n]
    old = [p for n, p in model.named_parameters() if not (n.startswith("cond.") or ".mod." in n)]
    return [{"params": old, "lr": cfg["lr_backbone"], "base_lr": cfg["lr_backbone"]},
            {"params": new, "lr": cfg["lr_new"], "base_lr": cfg["lr_new"]}]


def lr_factor(step: int, cfg: dict) -> float:
    if step < cfg["warmup_steps"]:
        return (step + 1) / cfg["warmup_steps"]
    t = min(1.0, (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"]))
    return cfg["min_lr_frac"] + (1 - cfg["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * t))


def loss_terms(logits: torch.Tensor, batch: dict) -> dict[str, torch.Tensor]:
    """logits (B, L, T, 6) -> {kind: (sum w*ce, sum w)}: weighted CE numerator and denominator per window type (positions with labels != -100 only)."""
    lab = batch["labels"]
    ce = F.cross_entropy(logits.float().flatten(0, 2), lab.flatten(), ignore_index=-100, reduction="none").view(lab.shape)
    w = batch["weight"][:, :, None] * (lab != -100)
    out = {}
    for k, name in ((STAR, "star"), (CCRE, "ccre")):
        m = batch["kind"] == k
        out[name] = ((ce * w)[m].sum(), w[m].sum())
    return out


def combine(terms: dict) -> torch.Tensor:
    parts = [num / den for num, den in terms.values() if den > 0]
    return sum(parts) / len(parts)


def to_dev(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def validate(model: GPNStarCond, loader, device) -> dict[str, float]:
    """Loss on fixed samples: star, cCRE (with features), cCRE (null)."""
    model.eval()
    acc = {"star": [0.0, 0.0], "ccre_cond": [0.0, 0.0], "ccre_null": [0.0, 0.0]}
    for batch in loader:
        b = to_dev(batch, device)
        for tag, pres in (("cond", b["present"]), ("null", torch.zeros_like(b["present"]))):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(b["input_ids"], b["source_ids"], b["target_species"], b["feats"], pres)
            t = loss_terms(logits, b)
            for name, (num, den) in t.items():
                key = name if name == "star" else f"ccre_{tag}"
                if name == "star" and tag == "null":
                    continue
                acc[key][0] += num.item()
                acc[key][1] += den.item()
    model.train()
    out = {k: n / d for k, (n, d) in acc.items() if d > 0}
    out["ccre_gain"] = out["ccre_null"] - out["ccre_cond"]
    return out


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local % torch.cuda.device_count())  # fewer GPUs than processes (gloo test): ranks share a GPU
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group(cfg.get("dist_backend", "nccl"), timeout=timedelta(hours=1))  # gloo only for testing the DDP code path on one GPU
    out = Path(cfg["out_dir"]) if cfg.get("out_dir") else RES / cfg["experiment"]
    if rank == 0:
        write_run_info(out, cfg)
        (out / "ckpt").mkdir(exist_ok=True)
        (out / "logs").mkdir(exist_ok=True)
    torch.manual_seed(cfg["seed"] + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = build_model(cfg).to(device)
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
    ddp = DDP(model, device_ids=[device.index]) if world > 1 else model

    d = cfg["data"]
    labels = model.star.info.labels
    train_ds = G1Dataset(d, labels, split=d["split"], train=True)
    sampler = MixSampler(len(train_ds.star), len(train_ds.ccre), d["p_star"], cfg["seed"] * 1000 + step, rank)
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler, num_workers=cfg["num_workers"], pin_memory=True,
                        persistent_workers=True, prefetch_factor=4)
    val_loader = None
    if rank == 0 and cfg["val_size"] > 0:
        val_ds = G1Dataset({**d, "p_null": 0.0}, labels, split=cfg["val_split"], train=False)
        val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], num_workers=min(4, cfg["num_workers"]),
                                sampler=MixSampler(len(val_ds.star), len(val_ds.ccre), 0.5, 0, 0, fixed=cfg["val_size"]))
    tb = SummaryWriter(out / "logs/tb") if rank == 0 else None
    log_path = out / "logs/train_log.tsv"
    if rank == 0 and not log_path.exists():
        log_path.write_text("step\tlr_backbone\ttrain_loss\ttrain_star\ttrain_ccre\tval_star\tval_ccre_cond\tval_ccre_null\tval_ccre_gain\tsamples_per_s\telapsed_s\n")
    if rank == 0 and val_loader is not None and step == 0:
        v = validate(model, val_loader, device)
        print(f"step 0 val {v}", flush=True)
        with log_path.open("a") as fh:
            fh.write(f"0\t0\tnan\tnan\tnan\t{v['star']:.5f}\t{v['ccre_cond']:.5f}\t{v['ccre_null']:.5f}\t{v['ccre_gain']:.6f}\tnan\t0\n")

    it = iter(loader)
    model.train()
    t0, t_log = time.time(), time.time()
    run = {"loss": 0.0, "star": 0.0, "ccre": 0.0, "n": 0, "nstar": 0, "nccre": 0}
    gb = cfg["batch_size"] * cfg["grad_accum"] * world
    last_train = (float("nan"),) * 4
    assert cfg["val_every"] % cfg["log_every"] == 0
    while step < cfg["max_steps"]:
        f = lr_factor(step, cfg)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        for micro in range(cfg["grad_accum"]):
            b = to_dev(next(it), device)
            sync = micro == cfg["grad_accum"] - 1
            ctx = ddp.no_sync() if (world > 1 and not sync) else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = ddp(b["input_ids"], b["source_ids"], b["target_species"], b["feats"], b["present"], grad_ckpt=cfg["grad_ckpt"])
                terms = loss_terms(logits, b)
                loss = combine(terms)
                (loss / cfg["grad_accum"]).backward()
            run["loss"] += loss.item()
            run["n"] += 1
            for name in ("star", "ccre"):
                num, den = terms[name]
                if den > 0:
                    run[name] += (num / den).item()
                    run["n" + name] += 1
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if rank == 0 and step % cfg["log_every"] == 0:
            dt = time.time() - t_log
            sps = gb * cfg["log_every"] / dt
            tl = run["loss"] / run["n"]
            print(f"step {step} loss {tl:.4f} star {run['star'] / max(run['nstar'], 1):.4f} ccre {run['ccre'] / max(run['nccre'], 1):.4f} "
                  f"gnorm {gnorm:.3f} lr {opt.param_groups[0]['lr']:.2e} {sps:.1f} samples/s mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            for k, val in (("loss/train", tl), ("loss/train_star", run["star"] / max(run["nstar"], 1)),
                           ("loss/train_ccre", run["ccre"] / max(run["nccre"], 1)), ("lr/backbone", opt.param_groups[0]["lr"]),
                           ("lr/new", opt.param_groups[1]["lr"]), ("grad_norm", float(gnorm)), ("throughput/samples_per_s", sps),
                           ("mem/max_gb", torch.cuda.max_memory_allocated() / 1e9)):
                tb.add_scalar(k, val, step)
            last_train = (tl, run["star"] / max(run["nstar"], 1), run["ccre"] / max(run["nccre"], 1), sps)
            run = {k: 0 for k in run}
            t_log = time.time()
        if step % cfg["val_every"] == 0 or step == cfg["max_steps"]:
            if rank == 0:
                v = validate(model, val_loader, device) if val_loader is not None else {}
                for k, val in v.items():
                    tb.add_scalar(f"val/{k}", val, step)
                tl, ts, tc, sps = last_train
                with log_path.open("a") as fh:
                    fh.write(f"{step}\t{opt.param_groups[0]['lr']:.3e}\t{tl:.5f}\t{ts:.5f}\t{tc:.5f}\t{v.get('star', float('nan')):.5f}\t"
                             f"{v.get('ccre_cond', float('nan')):.5f}\t{v.get('ccre_null', float('nan')):.5f}\t{v.get('ccre_gain', float('nan')):.6f}\t"
                             f"{sps:.2f}\t{time.time() - t0:.0f}\n")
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
