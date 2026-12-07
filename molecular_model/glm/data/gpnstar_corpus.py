"""G1a training corpora (2026-11-23+): GPN-Star M447-style conserved windows (star) + cCRE-centered windows (ccre).
Only coordinates and per-position tracks are stored; the 447-column MSA is read from the local zarr at training time.

star (default M447win_v1): rebuild of GPN-Star M447 training windows (dataset cactus447way/447/256/128/True/defined.phastCons470way.percentile-75_0.05_0.001):
  256 bp / stride-128 windows over defined hg38 intervals on all main chromosomes; score = 75th percentile of phastCons470way;
  keep the top 5% plus a random 0.1% of the rest (seed 42); strand is sampled at training time.
ccre (default G1ccre_v1): 256 bp window [c - 128, c + 128) around each ENCODE V4 cCRE center (idx as D4_v1 / D0_v1);
  tracks stored over [c - 178, c + 178) (356 bp) for +-50 bp training jitter.
Files: windows.parquet or elements.parquet; phylop.f16.npy (N, W) phyloP447way (NaN missing); phastcons.u8.npy (N, W)
  round(255 x phastCons470way) (missing 0); lower.u1.npy (N, W) soft-mask; W = 256 (star) / 356 (ccre); README.md.
Usage: python -m glm.data.gpnstar_corpus star M447win_v1 [procs] / ... ccre G1ccre_v1 [procs]
  For a small smoke corpus give an absolute name path and a comma-separated chromosome list as the fourth argument.
"""
import subprocess
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import pyBigWig
import pyfaidx

from glm import paths
from glm.data.corpus import SPLITS

DATA = paths.DATA
FASTA = DATA / "ref/hg38.fa"
PHASTCONS = DATA / "ref/conservation/hg38.phastCons470way.bw"
PHYLOP = DATA / "ref/conservation/hg38.phyloP447way.bw"
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
WINDOW, STEP = 256, 128
TOP_FRAC, RANDOM_FRAC, SEED = 0.05, 0.001, 42
JITTER = 50
DEFINED = np.zeros(256, bool)
DEFINED[np.frombuffer(b"ACGTacgt", np.uint8)] = True


def split_np(chrom: np.ndarray) -> np.ndarray:
    return np.where(np.isin(chrom, list(SPLITS["val"])), "val", np.where(np.isin(chrom, list(SPLITS["test"])), "test", "train"))


def _chrom_bytes(chrom: str) -> np.ndarray:
    fa = pyfaidx.Fasta(str(FASTA), as_raw=True, sequence_always_upper=False, rebuild=False)
    return np.frombuffer(fa[chrom][:].encode("ascii"), np.uint8)


def _bw(path: Path, chrom: str) -> np.ndarray:
    bw = pyBigWig.open(str(path))
    return np.asarray(bw.values(chrom, 0, bw.chroms()[chrom], numpy=True), np.float32)


def _window_starts(seq: np.ndarray) -> np.ndarray:
    d = np.concatenate([[False], DEFINED[seq], [False]])
    edges = np.flatnonzero(np.diff(d.astype(np.int8)))
    runs = edges.reshape(-1, 2)  # [start, end)
    out = [np.arange(a, b - WINDOW + 1, STEP) for a, b in runs if b - a >= WINDOW]
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def _star_scores(chrom: str) -> tuple[str, np.ndarray, np.ndarray]:
    seq = _chrom_bytes(chrom)
    cons = _bw(PHASTCONS, chrom)
    assert len(cons) == len(seq), (chrom, len(cons), len(seq))
    starts = _window_starts(seq)
    p75 = np.empty(len(starts), np.float32)
    off = np.arange(WINDOW)
    for s in range(0, len(starts), 200_000):
        x = cons[starts[s:s + 200_000, None] + off]
        p75[s:s + 200_000] = np.quantile(x, 0.75, axis=1)  # NaN if any NaN (same as the original np.quantile)
    print(f"{chrom}: {len(starts)} windows, NaN {np.isnan(p75).mean():.3f}", flush=True)
    return chrom, starts, p75


def _tracks(args) -> int:
    """Write [start, start + width) tracks for (chrom, rows, starts) into the three memmaps in out_dir."""
    out_dir, chrom, rows, starts, width = args
    seq = _chrom_bytes(chrom)
    cons, pp = _bw(PHASTCONS, chrom), _bw(PHYLOP, chrom)
    n = len(seq)
    ph = np.load(out_dir / "phylop.f16.npy", mmap_mode="r+")
    pc = np.load(out_dir / "phastcons.u8.npy", mmap_mode="r+")
    lo = np.load(out_dir / "lower.u1.npy", mmap_mode="r+")
    off = np.arange(width)
    for s in range(0, len(rows), 100_000):
        r, pos = rows[s:s + 100_000], starts[s:s + 100_000, None] + off
        ok = (pos >= 0) & (pos < n)
        p = np.clip(pos, 0, n - 1)
        ph[r] = np.where(ok, pp[p], np.nan).astype(np.float16)
        pc[r] = np.where(ok, np.round(np.nan_to_num(cons[p], nan=0.0) * 255), 0).astype(np.uint8)
        lo[r] = ok & (seq[p] >= ord("a"))
    for a in (ph, pc, lo):
        a.flush()
    return len(rows)


def _write_tracks(out: Path, chrom: np.ndarray, starts: np.ndarray, width: int, procs: int) -> None:
    n = len(chrom)
    np.lib.format.open_memmap(out / "phylop.f16.npy", "w+", np.float16, (n, width)).flush()
    np.lib.format.open_memmap(out / "phastcons.u8.npy", "w+", np.uint8, (n, width)).flush()
    np.lib.format.open_memmap(out / "lower.u1.npy", "w+", np.bool_, (n, width)).flush()
    jobs = [(out, c, np.flatnonzero(chrom == c), starts[chrom == c].astype(np.int64), width) for c in CHROMS if (chrom == c).any()]
    with get_context("spawn").Pool(procs) as p:
        assert sum(p.imap_unordered(_tracks, jobs)) == n


def _commit() -> str:
    r = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[3]), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "NO_COMMIT"


def _out(name: str) -> Path:
    out = Path(name) if name.startswith("/") else DATA / "train" / name
    out.mkdir(parents=True, exist_ok=False)
    return out


def build_star(name: str, procs: int, chroms: list[str] = CHROMS) -> None:
    out = _out(name)
    with get_context("spawn").Pool(procs) as p:
        res = sorted(p.map(_star_scores, chroms), key=lambda r: CHROMS.index(r[0]))
    chrom = np.concatenate([np.full(len(s), c) for c, s, _ in res])
    starts = np.concatenate([s for _, s, _ in res])
    p75 = np.concatenate([q for _, _, q in res])
    thr = float(np.nanquantile(p75, 1 - TOP_FRAC))  # like pandas quantile: skip NaN, linear interpolation
    top = p75 >= thr
    rest = np.flatnonzero(~top)
    rnd = np.random.default_rng(SEED).choice(rest, size=int(round(RANDOM_FRAC * len(rest))), replace=False)
    keep = np.sort(np.concatenate([np.flatnonzero(top), rnd]))
    src = np.where(top[keep], "top", "random")
    w = pl.DataFrame({"idx": np.arange(len(keep), dtype=np.int64), "chrom": chrom[keep], "start": starts[keep], "cons_p75": p75[keep],
                      "source": src, "split": split_np(chrom[keep])})
    w.write_parquet(out / "windows.parquet")
    _write_tracks(out, chrom[keep], starts[keep], WINDOW, procs)
    pc = np.load(out / "phastcons.u8.npy", mmap_mode="r")
    by_chrom = w.group_by("chrom").len().sort("chrom")
    (out / "README.md").write_text(
        f"# {name}: GPN-Star M447-style training windows (G1a, glm.data.gpnstar_corpus)\n\n"
        "- Rule (reproduces the GPN-Star workflow `cactus447way/447/256/128/True/defined.phastCons470way.percentile-75_0.05_0.001`): "
        "defined (ACGTacgt) hg38 intervals >= 256 bp cut into 256 bp windows with stride 128; window score = 75th percentile of phastCons470way; "
        f"keep windows with score >= the 95th percentile of non-missing scores (= {thr:.4f}), plus a random 0.1% of the rest (seed {SEED})\n"
        "- **All chromosomes (chr1-22, X, Y)**: our production models use all chromosomes (AGENT.md 3.1); the paper trained on chr1-20, X, Y. split column is diagnostic only\n"
        f"- Candidate windows {len(p75):,} (score missing {np.isnan(p75).mean():.3%}); kept {len(keep):,}: top {int(top.sum()):,}, random {len(rnd):,}\n"
        f"- Mean phastCons of kept windows {pc[::97].mean() / 255:.3f}; windows per chromosome: {dict(zip(by_chrom['chrom'], by_chrom['len']))}\n"
        "- Files: windows.parquet (idx, chrom, start, cons_p75, source, split); phylop.f16.npy (N, 256) phyloP447way (NaN missing); "
        "phastcons.u8.npy (N, 256) round(255 x phastCons470way) (missing 0); lower.u1.npy (N, 256) hg38.fa lowercase\n"
        "- Sources: data/ref/hg38.fa, data/ref/conservation/hg38.phastCons470way.bw, hg38.phyloP447way.bw\n"
        f"- Generated by: `python -m glm.data.gpnstar_corpus star {name} {procs}` (commit {_commit()}, uncommitted changes in git diff)\n", encoding="utf-8")
    print(f"[{name}] threshold {thr:.4f}, kept {len(keep)} windows -> {out}")


def build_ccre(name: str, procs: int, chroms: list[str] = CHROMS) -> None:
    out = _out(name)
    el = pl.read_parquet(DATA / "train/D4_v1/elements.parquet").filter(pl.col("source") == "ccre")
    assert el["idx"].to_list() == list(range(el.height)) and el.height == 2_348_854
    f = pl.read_parquet(DATA / "annot/ccre_features_d4_v2/node_features.parquet", columns=["idx", "ccre_id"]).head(el.height)
    assert (f["ccre_id"] == el["ccre_id"]).all(), "D4 elements do not match the rows of ccre_features_d4_v2"
    el = el.filter(pl.col("chrom").is_in(chroms))  # no-op for the full set; idx is always the D0 / D4 element index (= node-feature row)
    center = (el["start"] + el["end"]) // 2
    span = center - WINDOW // 2 - JITTER
    e = el.select("idx", "chrom", pl.col("start").alias("ccre_start"), pl.col("end").alias("ccre_end"), "ccre_id", "ccre_class") \
        .with_columns(span_start=span, split=pl.Series(split_np(el["chrom"].to_numpy())))
    e.write_parquet(out / "elements.parquet")
    width = WINDOW + 2 * JITTER
    _write_tracks(out, e["chrom"].to_numpy(), e["span_start"].to_numpy(), width, procs)
    pc = np.load(out / "phastcons.u8.npy", mmap_mode="r")
    lo = np.load(out / "lower.u1.npy", mmap_mode="r")
    (out / "README.md").write_text(
        f"# {name}: cCRE-centered 256 bp windows (G1a, glm.data.gpnstar_corpus)\n\n"
        "- Elements: 2,348,854 ENCODE V4 cCREs, idx same as D0_v1 / D4_v1 (= rows of feature_matrix(\"ccre_features_d4_v2\"))\n"
        f"- Window: center c = (start + end) // 2, core [c - 128, c + 128); +-{JITTER} bp jitter in training, so tracks cover [c - 178, c + 178) (356 bp from span_start)\n"
        f"- Mean phastCons {pc[::97].mean() / 255:.3f}, lowercase fraction {lo[::97].mean():.3f}\n"
        "- Files: elements.parquet (idx, chrom, ccre_start, ccre_end, ccre_id, ccre_class, span_start, split); phylop.f16.npy (N, 356); "
        "phastcons.u8.npy (N, 356); lower.u1.npy (N, 356) (same definitions as M447win_v1)\n"
        f"- Generated by: `python -m glm.data.gpnstar_corpus ccre {name} {procs}` (commit {_commit()}, uncommitted changes in git diff)\n", encoding="utf-8")
    print(f"[{name}] {e.height} elements -> {out}")


if __name__ == "__main__":
    kind, name = sys.argv[1], sys.argv[2]
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    chroms = sys.argv[4].split(",") if len(sys.argv) > 4 else CHROMS
    {"star": build_star, "ccre": build_ccre}[kind](name, procs, chroms)
