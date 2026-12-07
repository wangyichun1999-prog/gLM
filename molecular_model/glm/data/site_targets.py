"""Per-position molecular targets (training targets only, never inputs): DNase signal in 16 bp bins (48 panel biosamples)
and Vierstra 2020 consensus footprint occupancy per base, over cCRE windows (G1ccre_v1) or single-sequence D4_v1 spans.
Bins/bases containing benchmark variants are masked from the loss. Usage: python -m glm.data.site_targets NAME [N_PROC] [CORPUS]
"""
import glob
import json
import multiprocessing as mp
import sys

import numpy as np
import polars as pl

from glm import paths

DATA = paths.DATA
BW = DATA / "raw/encode_dnase_signal_v1"
FP = DATA / "raw/vierstra2020_footprints/consensus_footprints_and_motifs_hg38.bed.gz"
SPAN, BIN, NBIN = 356, 16, 22  # G2 (G1ccre_v1)
D4_JITTER, D4_SPAN = 50, 450  # single-sequence (D4_v1): covered span [win_start - 50, win_start + 400)
FP_SCALE = 40.0
WINDOW = 350


def _bins(args) -> tuple[str, np.ndarray]:
    """One bigWig -> mean signal of nbin 16 bp bins per element, (n, nbin) float32 (missing = 0)."""
    import pyBigWig
    path, chrom_arr, start_arr, nbin = args
    bw = pyBigWig.open(path)
    sizes = bw.chroms()
    out = np.zeros((len(start_arr), nbin), np.float32)
    edges = start_arr[:, None] + np.arange(nbin + 1)[None, :] * BIN  # (n, nbin + 1)
    for c in np.unique(chrom_arr):
        assert c in sizes, (path, c)
        r = np.flatnonzero(chrom_arr == c)
        v = np.nan_to_num(np.asarray(bw.values(c, 0, sizes[c], numpy=True), dtype=np.float64))
        cs = np.concatenate([[0.0], np.cumsum(v)])
        e = np.clip(edges[r], 0, sizes[c])
        s = cs[e]
        out[r] = (np.diff(s, axis=1) / BIN).astype(np.float32)
    bw.close()
    return path, out


def build(name: str, n_proc: int = 24, corpus: str = "G1ccre_v1") -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    if corpus == "G1ccre_v1":
        span = SPAN
        el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "chrom", "span_start"])
        start = el["span_start"].to_numpy().astype(np.int64)
    else:  # single-sequence corpus (D4_v1 etc.): training coverage span
        span = D4_SPAN
        el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "chrom", "win_start"])
        assert (el["idx"].to_numpy() == np.arange(el.height)).all()
        start = el["win_start"].to_numpy().astype(np.int64) - D4_JITTER
    nbin = -(-span // BIN)
    n = el.height
    chrom = el["chrom"].to_numpy()
    # 1. binned DNase
    man = pl.read_csv(BW / "manifest.tsv", separator="\t").sort("col")
    files = [str(BW / f"{f}.bigWig") for f in man["file"]]
    with mp.get_context("spawn").Pool(n_proc) as pool:
        res = dict(pool.map(_bins, [(p, chrom, start, nbin) for p in files]))
    x = np.log1p(np.stack([res[p] for p in files], -1).astype(np.float64))  # (n, nbin, 48)
    del res
    mu, sd = x.mean((0, 1)), x.std((0, 1))
    assert (sd > 0).all()
    dn = ((x - mu) / sd).astype(np.float16)
    del x
    np.save(out / "dnase.f16.npy", dn)
    # 2. footprint occupancy (paint consensus footprints onto bases per chromosome, keep max num_samples)
    fp = np.zeros((n, span), np.uint8)
    fpt = pl.read_csv(FP, separator="\t", has_header=False, columns=[0, 1, 2, 5]).rename(
        {"column_0": "chrom", "column_1": "start", "column_2": "end", "column_5": "num_samples"})
    for c in np.unique(chrom):
        f = fpt.filter(pl.col("chrom") == c)
        r = np.flatnonzero(chrom == c)
        if f.height == 0:
            continue
        hi = int(max(f["end"].max(), start[r].max() + span))
        g = np.zeros(hi + 1, np.uint8)
        ns = np.minimum(f["num_samples"].to_numpy(), 255)
        q = np.round(np.log1p(ns) * FP_SCALE).astype(np.uint8)
        order = np.argsort(q)  # write small first, large last -> each base keeps the max
        for s0, e0, qq in zip(f["start"].to_numpy()[order], f["end"].to_numpy()[order], q[order]):
            g[s0:e0] = qq
        idx = start[r][:, None] + np.arange(span)[None, :]
        fp[r] = g[np.clip(idx, 0, hi)]
    np.save(out / "fp.u8.npy", fp)
    # 3. benchmark sites
    bench = pl.concat([pl.read_parquet(f, columns=["chrom", "pos"]) for f in sorted(glob.glob(str(DATA / "benchmark/*/variants.parquet")))]).unique()
    bm = np.zeros((n, span), bool)
    for c in np.unique(chrom):
        b = np.sort(bench.filter(pl.col("chrom") == c)["pos"].to_numpy().astype(np.int64) - 1)
        r = np.flatnonzero(chrom == c)
        if not len(b):
            continue
        lo, hi = np.searchsorted(b, start[r]), np.searchsorted(b, start[r] + span)
        for i, a, z in zip(r, lo, hi):
            if z > a:
                bm[i, b[a:z] - start[i]] = True
    np.save(out / "bench.u1.npy", bm)
    fpf = fp.astype(np.float32) / FP_SCALE
    meta = {"corpus": corpus, "span": span, "bin": BIN, "n_bin": nbin, "span_offset": 0 if corpus == "G1ccre_v1" else -D4_JITTER, "fp_scale": FP_SCALE, "dnase_mu": mu.tolist(), "dnase_sd": sd.tolist(),
            "var_dnase": float(dn[::97].astype(np.float32).var()), "var_fp": float(fpf[::97].var()), "mean_fp": float(fpf[::97].mean())}
    (out / "meta.json").write_text(json.dumps(meta))
    man.select("col", "biosample", "experiment", "file").write_csv(out / "samples.tsv", separator="\t")
    lines = [f"- elements {n:,} ({corpus}); span {span} bp; DNase {dn.shape[2]} biosamples x {nbin} bins x 16 bp; footprint per base (log1p(num_samples) quantized x{FP_SCALE:g})",
             f"- fraction of bases in footprints {float((fp > 0).mean()):.3f}; DNase bin z variance {meta['var_dnase']:.3f}; footprint target mean {meta['mean_fp']:.3f}, variance {meta['var_fp']:.3f}",
             f"- benchmark-site bases (no loss): {int(bm.sum()):,} (elements involved {int(bm.any(1).sum()):,})"]
    print("\n".join(lines), flush=True)
    (out / "README.md").write_text(f"# {name}: per-position molecular targets (binned DNase + footprint occupancy, training targets only)\n\n- definition: src/glm/data/site_targets.py\n"
                                   + "\n".join(lines) + f"\n- generated by: `python -m glm.data.site_targets {name}`\n", encoding="utf-8")
    print(f"[{name}] -> {out}")


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24, sys.argv[3] if len(sys.argv) > 3 else "G1ccre_v1")


class SiteTable:
    """Read build output (mmap). Row = row index in the corpus elements.parquet (not element idx)."""

    def __init__(self, name: str):
        d = DATA / "annot" / name
        self.meta = json.loads((d / "meta.json").read_text())
        self.dnase = np.load(d / "dnase.f16.npy", mmap_mode="r")
        self.fp = np.load(d / "fp.u8.npy", mmap_mode="r")
        self.bench = np.load(d / "bench.u1.npy", mmap_mode="r")
        self.n_dnase = self.dnase.shape[2]
        self.scale = float(self.meta["fp_scale"])

    def window(self, row: int, off: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """256 bp from offset off (multiple of 16) -> (DNase (16, n) f32, bin mask (16,), footprint (256,) f32, base mask (256,)); mask = counts in loss."""
        assert off % BIN == 0 and 0 <= off <= SPAN - 256
        bm = np.asarray(self.bench[row, off:off + 256])
        dn = np.asarray(self.dnase[row, off // BIN:off // BIN + 256 // BIN], dtype=np.float32)
        fp = np.asarray(self.fp[row, off:off + 256], dtype=np.float32) / self.scale
        return dn, ~bm.reshape(-1, BIN).any(1), fp, ~bm

    def view(self, row: int, off: int, rc: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-sequence version (D4_v1): the 350 positions of a training view (offset off in [0, 100], optional revcomp, as WindowDataset.draw_view)
        -> (DNase (350, n) f16 = value of each position's 16 bp bin, DNase mask (350,), footprint (350,) f16, footprint mask (350,));
        masks exclude benchmark sites; ordered along the view (reversed under revcomp; signals are unstranded)."""
        span, nbin = self.meta["span"], self.meta["n_bin"]
        assert span == D4_SPAN and 0 <= off <= span - WINDOW
        bm = np.asarray(self.bench[row])
        bad = np.pad(bm, (0, nbin * BIN - span)).reshape(nbin, BIN).any(1)
        b = (off + np.arange(WINDOW)) // BIN
        dn = np.asarray(self.dnase[row])[b]
        dm = ~bad[b]
        fp = (np.asarray(self.fp[row, off:off + WINDOW], dtype=np.float32) / self.scale).astype(np.float16)
        fm = ~bm[off:off + WINDOW]
        if rc:
            dn, dm, fp, fm = dn[::-1], dm[::-1], fp[::-1], fm[::-1]
        return np.ascontiguousarray(dn), np.ascontiguousarray(dm), np.ascontiguousarray(fp), np.ascontiguousarray(fm)
