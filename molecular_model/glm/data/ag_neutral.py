"""AlphaGenome "molecularly neutral" site table (E120+): AG Atlas per-SNV max |effect| over 8 regulatory modalities, median-normalized;
site score s = max over 3 alts x 8 modalities, stored as quantile code 0..253 (255 = uncovered or benchmark site). Sites with
code < 127 get softened MLM targets in training. Usage: python -m glm.data.ag_neutral ag_neutral_D4_v1 [N_PROC]
"""
import glob
import json
import os
import multiprocessing as mp
import sys
import zlib

import numpy as np
import polars as pl

from glm import paths

DATA = paths.DATA
ALL_TRACK = os.environ.get("AG_ATLAS_ALL_TRACK", "alphagenome_atlas/all_track")  # AlphaGenome Atlas per-variant predictions (not included)
MODS = ["MAX_ABS_ATAC", "MAX_ABS_DNASE", "MAX_ABS_CHIP_TF", "MAX_ABS_CHIP_HISTONE", "MAX_ABS_CAGE", "MAX_ABS_PROCAP", "MAX_ABS_RNA_SEQ",
        "MAX_ABS_CONTACT_MAPS"]
FLANK, WINDOW = 50, 350
UNKNOWN = 255
NEUTRAL_MAX_CODE = 126  # code <= 126 <=> s below the median (127 / 254 = 0.5)


def _files(chrom: str) -> list[str]:
    """State files for this chromosome (some states lack some chromosomes) + pad. chrY / chrM absent in the Atlas (empty -> all 255)."""
    fs = sorted(f for f in glob.glob(f"{ALL_TRACK}/*/{chrom}.parquet") if "/quickpass/" not in f and "/bench/" not in f)
    assert not fs or f"{ALL_TRACK}/pad/{chrom}.parquet" in fs, (chrom, fs)
    return fs


def _read(chrom: str) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(f, columns=["pos"] + MODS) for f in _files(chrom)])


def _sample(chrom: str) -> np.ndarray:
    if not _files(chrom):
        return np.zeros((0, len(MODS)), np.float32)
    df = _read(chrom)
    rng = np.random.default_rng(zlib.crc32(chrom.encode()))
    keep = rng.random(df.height) < 0.01
    return df.filter(pl.Series(keep)).select(MODS).to_numpy()


def _scores(args) -> tuple[str, np.ndarray, np.ndarray]:
    chrom, med = args
    if not _files(chrom):
        return chrom, np.zeros(0, np.int64), np.zeros(0, np.float32)
    df = _read(chrom)
    x = df.select(MODS).to_numpy() / med[None, :].astype(np.float32)
    s = pl.DataFrame({"pos": df["pos"].to_numpy(), "s": x.max(1).astype(np.float32)}).group_by("pos").agg(pl.col("s").max(), pl.len().alias("n")).sort("pos")
    return chrom, s["pos"].to_numpy().astype(np.int64), s["s"].to_numpy()


def build(name: str, n_proc: int = 24, corpus: str = "D4_v1") -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "chrom", "win_start", "source"])
    assert (el["idx"].to_numpy() == np.arange(el.height)).all()
    chroms = sorted(el["chrom"].unique().to_list())
    ctx = mp.get_context("spawn")  # polars + fork deadlocks (helper/README.md)
    with ctx.Pool(n_proc) as pool:
        samp = np.concatenate(pool.map(_sample, chroms))
        med = np.median(samp, axis=0)
        print("medians: " + ", ".join(f"{m} {v:.4g}" for m, v in zip(MODS, med)), flush=True)
        assert (med > 0).all()
        res = pool.map(_scores, [(c, med) for c in chroms])
    s_all = np.concatenate([r[2] for r in res])
    edges = np.quantile(s_all, np.arange(1, 254) / 254)  # 253 cut points -> code 0..253
    thr = float(np.median(s_all))
    print(f"covered sites {len(s_all):,}; median s {thr:.4g} (lower bound of code 127 {edges[126]:.4g})", flush=True)
    fai = pl.read_csv(DATA / "ref/hg38.fa.fai", separator="\t", has_header=False, new_columns=["chrom", "len", "a", "b", "c"])
    clen = dict(zip(fai["chrom"], fai["len"]))
    bench = pl.concat([pl.read_parquet(f, columns=["chrom", "pos"]) for f in sorted(glob.glob(str(DATA / "benchmark/*/variants.parquet")))]).unique()
    code = np.full((el.height, FLANK + WINDOW + FLANK), UNKNOWN, np.uint8)
    n_bench = 0
    for chrom, pos, s in res:
        g = np.full(clen[chrom], UNKNOWN, np.uint8)
        g[pos] = np.searchsorted(edges, s, side="right").astype(np.uint8)
        b = bench.filter(pl.col("chrom") == chrom)["pos"].to_numpy() - 1  # 1-based → 0-based
        b = b[(b >= 0) & (b < len(g))]
        n_bench += int((g[b] != UNKNOWN).sum())
        g[b] = UNKNOWN
        rows = np.flatnonzero((el["chrom"].to_numpy() == chrom) & (el["source"].to_numpy() == "ccre"))
        st = el["win_start"].to_numpy()[rows] - FLANK
        for j, a in zip(rows, st):
            lo, hi = max(a, 0), min(a + FLANK + WINDOW + FLANK, len(g))
            code[j, lo - a:hi - a] = g[lo:hi]
    np.save(out / "code.u8.npy", code)
    is_ccre = el["source"].to_numpy() == "ccre"
    c = code[is_ccre][:, FLANK:FLANK + WINDOW]
    cov = c != UNKNOWN
    meta = {"mods": MODS, "median": med.tolist(), "s_median": thr, "edges": edges.tolist(), "neutral_max_code": NEUTRAL_MAX_CODE,
            "corpus": corpus, "source": ALL_TRACK}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    lines = [f"- covered sites (hg38 sites in the AG table): {len(s_all):,}; benchmark sites set to 255: {n_bench:,}",
             f"- central 350 bp of cCRE windows: coverage {cov.mean():.4f}; neutral among covered (code <= {NEUTRAL_MAX_CODE}) {(c[cov] <= NEUTRAL_MAX_CODE).mean():.4f}",
             f"- per-modality medians: " + ", ".join(f"{m.replace('MAX_ABS_', '')} {v:.4g}" for m, v in zip(MODS, med)),
             f"- median s {thr:.4g} (= neutral threshold)"]
    print("\n".join(lines), flush=True)
    (out / "README.md").write_text(
        f"# {name}: AlphaGenome molecularly-neutral site table (softens MLM targets in training; not used at inference)\n\n- definition: src/glm/data/ag_neutral.py; corpus {corpus}; source {ALL_TRACK}\n"
        + "\n".join(lines) + f"\n- generated by: `python -m glm.data.ag_neutral {name}`\n", encoding="utf-8")
    print(f"[{name}] -> {out}")


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24)
