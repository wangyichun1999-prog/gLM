"""Per-position conservation labels for a training corpus (from 2026-11-21; alignments are training labels only).

For each element's 450 bp span [win_start - 50, win_start + 400) (same columns as seq.u8.npy), store phyloP
(cactus241way / 447way) as float16 (N, 450), NaN where missing. Labels for phyloP / multi-scale conservation heads.
Usage: python -m glm.data.cons_labels build CORPUS NAME [PROCS] -> data/annot/<NAME>/{phylop241,phylop447}.f16.npy, README.md
"""
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from glm import paths
from glm.data.corpus import JITTER, WINDOW

DATA = paths.DATA
TRACKS = {"phylop241": "ref/conservation/cactus241way.phyloP.bw", "phylop447": "ref/conservation/hg38.phyloP447way.bw"}
SPAN = WINDOW + 2 * JITTER


def _chrom(args) -> tuple[str, np.ndarray, dict]:
    """One chromosome: read each track whole and slice windows. Returns (chrom, rows, {track: (n, SPAN) float16})."""
    import pyBigWig
    chrom, rows, starts = args
    out = {}
    for name, path in TRACKS.items():
        bw = pyBigWig.open(str(DATA / path))
        n = bw.chroms()[chrom]
        full = np.asarray(bw.values(chrom, 0, n, numpy=True), dtype=np.float32)  # missing = NaN
        pad = np.full(JITTER + SPAN, np.nan, np.float32)
        full = np.concatenate([pad, full, pad])  # windows may extend past chromosome ends
        a = starts - JITTER + len(pad)
        idx = a[:, None] + np.arange(SPAN)[None]
        out[name] = full[idx].astype(np.float16)
    return chrom, rows, out


def build(corpus: str, name: str, procs: int = 24) -> None:
    el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "chrom", "win_start"])
    assert el["idx"].to_list() == list(range(el.height)), "elements.parquet idx must be 0..N-1"
    out_dir = DATA / "annot" / name
    out_dir.mkdir(parents=True, exist_ok=False)
    arrs = {k: np.lib.format.open_memmap(out_dir / f"{k}.f16.npy", mode="w+", dtype=np.float16, shape=(el.height, SPAN)) for k in TRACKS}
    jobs = [(c, g["idx"].to_numpy(), g["win_start"].to_numpy()) for (c,), g in el.group_by(["chrom"], maintain_order=True)]
    with get_context("spawn").Pool(procs) as pool:  # fork deadlocks in a parent that used polars (helper/README.md)
        for chrom, rows, res in pool.imap_unordered(_chrom, jobs):
            for k, x in res.items():
                arrs[k][rows] = x
            print(f"{chrom}: {len(rows):,} windows", flush=True)
    stats = []
    for k, a in arrs.items():
        a.flush()
        mid = np.asarray(a[:, JITTER:JITTER + WINDOW], dtype=np.float32)
        stats.append(f"- {k}.f16.npy: ({el.height:,}, {SPAN}) float16; central {WINDOW} bp missing fraction {np.isnan(mid).mean():.4f}, "
                     f"fraction >= 2.27 {(np.nan_to_num(mid, nan=-99) >= 2.27).mean():.4f}, mean {np.nanmean(mid):.3f}")
    (out_dir / "README.md").write_text(
        f"# {name}: per-position phyloP for {corpus} windows (training labels, not used at inference)\n\n"
        f"- Built with: `python -m glm.data.cons_labels build {corpus} {name}` (2026-11-21)\n"
        f"- Columns match data/train/{corpus}/seq.u8.npy: span [win_start - {JITTER}, win_start + {WINDOW + JITTER}), row = element idx.\n"
        f"- Tracks: phylop241 = {TRACKS['phylop241']} (Zoonomia 241-way), phylop447 = {TRACKS['phylop447']}; missing = NaN.\n"
        + "\n".join(stats) + "\n")
    print("\n".join(stats))


if __name__ == "__main__":
    assert sys.argv[1] == "build"
    build(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 24)
