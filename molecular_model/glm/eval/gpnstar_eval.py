"""Unified scoring of G1a models (glm.train.gpnstar_ft): one rule for all benchmarks (AGENT.md 3.7: one model, one fixed scoring rule).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 helper/env/in_env.sh python -u -m glm.eval.gpnstar_eval RUN_DIR BENCH[,BENCH...] \\
      [--ckpt last.pt] [--name NAME] [--out OUT] [--n N] [--batch-size 32] [--dtype bf16|fp16|fp32]

Rule: a 256 bp window centered on the variant (glm.data.msa.variant_msa, forward-strand window [pos0 - 128, pos0 + 128), the human row masked at the variant site),
  LLR = logit(alt) − logit(ref) averaged over both strands; condition = node features of the variant's own ccre_id (variants.parquet ccre_id → feature_matrix row;
  variants not in a cCRE use null). Outputs per variant:
  - llr: LLR with features; llr_null: LLR in null mode; pmi = llr - llr_null (0 when there is no cCRE);
  - llr_cal / llr_null_cal: minus the calibration table published with base (calibration_table/llr.parquet, neutral mean per center 5-mer + alt; GPN-Star llr_calibrated).
Output (same layout as res/E102_gpnstar_port): <OUT>/benchmark/<bench>/scores.parquet (chrom, pos, ref, alt + <NAME>.<column>, row order = variants.parquet;
  merged by column when the file exists) and metrics.tsv (glm.eval.metrics.evaluate, computed for each of llr / llr_null / pmi / llr_cal).
  OUT defaults to RUN_DIR, NAME defaults to experiment name@step. --n N: score only N evenly spaced variants (smoke test), metrics not written.
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch

from glm import paths
from glm.data.msa import variant_msa
from glm.data.node_features import feature_matrix
from glm.eval.metrics import BENCH_TASK, SCORE_TRANSFORMS, evaluate
from glm.train.gpnstar_ft import build_model

DATA = paths.DATA
KEY = ["chrom", "pos", "ref", "alt"]
TOK = {"A": 1, "C": 2, "G": 3, "T": 4}
DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def load_run(run_dir: Path, ckpt: str = "last.pt"):
    ck = torch.load(Path(run_dir) / "ckpt" / ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck["config"], ck["step"]


def variant_features(v: pl.DataFrame, features: str) -> tuple[np.ndarray, np.ndarray]:
    """variants ccre_id → (feats (n, F), present (n, G)); variants not in a cCRE are all null."""
    x, pres = feature_matrix(features)
    ids = pl.read_parquet(DATA / "annot" / features / "node_features.parquet", columns=["idx", "ccre_id"]).drop_nulls("ccre_id")
    row = v.select("ccre_id").join(ids, on="ccre_id", how="left", maintain_order="left")["idx"]
    assert row.null_count() == v["ccre_id"].null_count(), "some ccre_id are not found in the node feature table"
    r = row.fill_null(-1).to_numpy()
    feats = np.where(r[:, None] >= 0, x[np.maximum(r, 0)], 0).astype(np.float32)
    present = np.where(r[:, None] >= 0, pres[np.maximum(r, 0)], False)
    return feats, present


def score_bench(model, cfg: dict, bench: str, idx: np.ndarray, batch_size: int, dtype, device) -> dict[str, np.ndarray]:
    v = pl.read_parquet(DATA / "benchmark" / bench / "variants.parquet")
    msa = variant_msa(bench)
    ref = torch.tensor([TOK[x] for x in v["ref"]])
    alt = torch.tensor([TOK[x] for x in v["alt"]])
    feats, present = variant_features(v, cfg["data"]["features"])
    out = {"llr": np.zeros(len(idx), np.float32), "llr_null": np.zeros(len(idx), np.float32)}
    for s in range(0, len(idx), batch_size):
        j = idx[s:s + batch_size]
        m = torch.from_numpy(np.asarray(msa[j])).to(device)
        r, a = ref[j].to(device), alt[j].to(device)
        f = torch.from_numpy(feats[j]).to(device)
        p = torch.from_numpy(present[j]).to(device)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None and device != "cpu"):
            null = model.variant_llr(m, r, a, f, torch.zeros_like(p)).cpu().numpy()
            has = p.any(1)
            cond = null.copy()
            if has.any():
                k = has.nonzero().squeeze(1)
                cond[k.cpu().numpy()] = model.variant_llr(m[k], r[k], a[k], f[k], p[k]).cpu().numpy()
        out["llr_null"][s:s + len(j)], out["llr"][s:s + len(j)] = null, cond
    out["pmi"] = out["llr"] - out["llr_null"]
    cal = pl.read_parquet(DATA / "pretrained/gpn_star" / cfg["base"] / "calibration_table/llr.parquet")
    lut = dict(zip(cal["pentanuc_mut"], cal["llr_neutral_mean"]))
    w = msa.shape[1]
    penta = np.asarray(msa[idx, w // 2 - 2:w // 2 + 3, 0])
    mean = np.array([lut.get("".join("-ACGT?"[t] for t in pp) + "_" + x, np.nan) for pp, x in zip(penta, v["alt"].to_numpy()[idx])], np.float32)
    out["llr_cal"], out["llr_null_cal"] = out["llr"] - mean, out["llr_null"] - mean
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("benches")
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = a.device
    model, cfg, step = load_run(Path(a.run_dir), a.ckpt)
    model = model.to(device)
    name = a.name or f"{cfg['experiment']}@{step}"
    out_root = Path(a.out or a.run_dir)
    for bench in a.benches.split(","):
        v = pl.read_parquet(DATA / "benchmark" / bench / "variants.parquet")
        idx = np.linspace(0, v.height - 1, a.n).round().astype(np.int64) if a.n else np.arange(v.height)
        s = score_bench(model, cfg, bench, idx, a.batch_size, DTYPES[a.dtype], device)
        print(f"[{bench}] {name}: {len(idx)} variants; {int((s['pmi'] != 0).sum())} with cCRE features; "
              f"pmi std {s['pmi'].std():.4f}; missing calibration class {int(np.isnan(s['llr_cal']).sum())}", flush=True)
        if a.n:
            continue
        bdir = out_root / "benchmark" / bench
        bdir.mkdir(parents=True, exist_ok=True)
        f = bdir / "scores.parquet"
        scores = pl.read_parquet(f) if f.exists() else v.select(KEY)
        assert scores.select(KEY).equals(v.select(KEY))
        scores = scores.with_columns(**{f"{name}.{k}": pl.Series(x) for k, x in s.items()})
        scores.write_parquet(f)
        task, rows = BENCH_TASK[bench], []
        for c in [c for c in scores.columns if c.rsplit(".", 1)[-1] in ("llr", "llr_null", "pmi", "llr_cal")]:
            x = scores[c].to_numpy()
            x = np.where(np.isnan(x), np.nanmin(x), x)
            for tname, fn in SCORE_TRANSFORMS[task].items():
                rows += evaluate(v, task, c, tname, fn(x))
        pl.DataFrame(rows).with_columns(benchmark=pl.lit(bench)).write_csv(bdir / "metrics.tsv", separator="\t")


if __name__ == "__main__":
    main()
