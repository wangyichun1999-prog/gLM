"""AG Atlas per-modality variant-effect targets (cheap variant-effect supervision as an auxiliary training target; AVI not used).

Source: AlphaGenome Atlas all_track (16 state dirs + pad/ only; bench/ and quickpass/ are never read). Target per position x 3 alts x 10 modalities:
y = (log1p(x / s) - mu) / sigma; windows within MARGIN bp of any benchmark variant are all NaN (no loss).
Output data/annot/<name>/: y.f16.npy (n_ccre, 450, 3, 10), excl.u1.npy, meta.json, README.md.
Usage (host, CPU): python -m glm.data.ag_atlas_targets NAME [N_PROC] [MARGIN]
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
MODS = ["MERGED_SPLICING", "MAX_ABS_ATAC", "MAX_ABS_CONTACT_MAPS", "MAX_ABS_DNASE", "MAX_ABS_CHIP_TF", "MAX_ABS_CHIP_HISTONE",
        "MAX_ABS_CAGE", "MAX_ABS_PROCAP", "MAX_ABS_RNA_SEQ", "MAX_ABS_POLYADENYLATION"]
BENCHES = ["traitgym_mendelian_v1", "traitgym_complex_v1", "dart_yoruba_dsqtl_v1", "dart_african_caqtl_v1", "mpra_kircher_v1", "calib_ccre_random_v1"]
JITTER, WINDOW = 50, 350
SPAN = WINDOW + 2 * JITTER
CORPUS = "D4_v1"
BASE = np.full(256, 255, np.uint8)  # hg38 byte -> 0-3
BASE[np.frombuffer(b"ACGT", np.uint8)] = np.arange(4, dtype=np.uint8)


def _files(chrom: str) -> list[str]:
    """Files for this chromosome in the 16 state dirs + pad/ (bench/, quickpass/ not read). chrY / chrM are absent from the Atlas (returns empty)."""
    fs = sorted(f for f in glob.glob(f"{ALL_TRACK}/*/{chrom}.parquet") if "/quickpass/" not in f and "/bench/" not in f)
    assert not fs or f"{ALL_TRACK}/pad/{chrom}.parquet" in fs, (chrom, fs)
    assert len(fs) <= 17, fs
    return fs


def _read(chrom: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """-> (pos int64 0-based, ref 0-3, alt 0-3, x (n, 10) float32), sorted by (pos, alt); duplicate (pos, alt) raises."""
    df = pl.concat([pl.read_parquet(f, columns=["pos", "ref", "alt"] + MODS).with_columns(pl.col("pos").cast(pl.Int64))
                    for f in _files(chrom)])
    pos = df["pos"].to_numpy()
    ref, alt = _codes(df["ref"]), _codes(df["alt"])
    x = df.select(MODS).to_numpy().astype(np.float32)
    del df
    assert (ref < 4).all() and (alt < 4).all() and (ref != alt).all(), chrom
    order = np.lexsort((alt, pos))
    pos, ref, alt, x = pos[order], ref[order], alt[order], x[order]
    dup = (np.diff(pos) == 0) & (np.diff(alt) == 0)
    assert not dup.any(), f"{chrom}: {int(dup.sum())} duplicate (pos, alt)"
    assert np.isfinite(x).all() and (x >= 0).all(), chrom
    return pos, ref, alt, x


def _codes(s: pl.Series) -> np.ndarray:
    """Single-character base column -> 0-3 (others 255)."""
    return s.cast(pl.String).replace_strict({"A": 0, "C": 1, "G": 2, "T": 3}, default=255, return_dtype=pl.UInt8).to_numpy()


def _sample(chrom: str) -> np.ndarray:
    if not _files(chrom):
        return np.zeros((0, len(MODS)), np.float32)
    df = pl.concat([pl.read_parquet(f, columns=MODS) for f in _files(chrom)])
    keep = np.random.default_rng(zlib.crc32(chrom.encode())).random(df.height) < 0.01
    return df.filter(pl.Series(keep)).to_numpy().astype(np.float32)


def _build_chrom(args) -> dict:
    """One chromosome: read Atlas -> arrange as (npos, 3, 10) -> transform -> write its rows into the shared y.f16.npy."""
    chrom, rows, starts, excl, out_path, s, mu, sd = args
    from pyfaidx import Fasta
    st = {"chrom": chrom, "rows": int(len(rows)), "excluded": int(excl.sum())}
    y = np.load(out_path, mmap_mode="r+")
    if not _files(chrom):
        y[rows] = np.nan  # no Atlas for the whole chromosome (chrY / chrM)
        y.flush()
        st.update(atlas_rows=0)
        return st
    pos, ref, alt, x = _read(chrom)
    st["atlas_rows"] = int(len(pos))
    seq = np.frombuffer(str(Fasta(str(DATA / "ref/hg38.fa"))[chrom][:]).upper().encode(), np.uint8)
    assert (BASE[seq[pos]] == ref).all(), f"{chrom}: hg38[pos] != ref (pos should be 0-based)"
    upos, n_alt = np.unique(pos, return_counts=True)
    st["positions"] = int(len(upos))
    st["positions_not_3_alts"] = int((n_alt != 3).sum())
    slot = alt - (alt > ref)  # index 0-2 among ACGT with ref removed
    vals = np.full((len(upos), 3, len(MODS)), np.nan, np.float32)
    pi = np.repeat(np.arange(len(upos)), n_alt)
    z = ((np.log1p(x / s[None, :]) - mu[None, :]) / sd[None, :]).astype(np.float32)
    vals[pi, slot] = z
    del x, z, pos, ref, alt
    core = (np.arange(SPAN) >= JITTER) & (np.arange(SPAN) < JITTER + WINDOW)
    n_core = n_span = 0
    for a in range(0, len(rows), 20000):  # write in chunks to bound memory
        r, s0, ex = rows[a:a + 20000], starts[a:a + 20000], excl[a:a + 20000]
        q = s0[:, None] + np.arange(SPAN)[None, :]
        k = np.clip(np.searchsorted(upos, q), 0, len(upos) - 1)
        hit = (upos[k] == q) & ~ex[:, None]
        blk = np.full((len(r), SPAN, 3, len(MODS)), np.nan, np.float16)
        blk[hit] = vals[k[hit]].astype(np.float16)
        y[r] = blk
        n_core += int(hit[:, core].sum())
        n_span += int(hit.sum())
    y.flush()
    kept = int((~excl).sum())
    st["cov_core_kept"] = n_core / (kept * WINDOW) if kept else float("nan")  # fraction of central 350 bp positions with Atlas values in kept rows
    st["cov_span_kept"] = n_span / (kept * SPAN) if kept else float("nan")
    return st


def _excluded(el: pl.DataFrame, margin: int) -> tuple[np.ndarray, dict]:
    ch = el["chrom"].to_numpy()
    lo_all, hi_all = el["win_start"].to_numpy() - JITTER, el["win_start"].to_numpy() - JITTER + SPAN
    tot, per = np.zeros(el.height, bool), {}
    for bn in BENCHES:
        v = pl.read_parquet(DATA / "benchmark" / bn / "variants.parquet", columns=["chrom", "pos"]).unique()
        m = np.zeros(el.height, bool)
        for (c,), g in v.group_by("chrom"):
            r = np.flatnonzero(ch == c)
            if not len(r):
                continue
            b = np.sort(g["pos"].to_numpy().astype(np.int64) - 1)  # 1-based → 0-based
            m[r] = np.searchsorted(b, hi_all[r] + margin) > np.searchsorted(b, lo_all[r] - margin)
        per[bn] = int(m.sum())
        tot |= m
    return tot, per


def build(name: str, n_proc: int = 12, margin: int = 25) -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    el = pl.read_parquet(DATA / "train" / CORPUS / "elements.parquet", columns=["idx", "chrom", "win_start", "source"])
    assert (el["idx"].to_numpy() == np.arange(el.height)).all()
    src = el["source"].to_numpy()
    n_ccre = int((src == "ccre").sum())
    assert (src[:n_ccre] == "ccre").all() and (src[n_ccre:] != "ccre").all(), "the first n_ccre rows of the D4 corpus must be cCRE windows"
    excl, per = _excluded(el, margin)
    print(f"Excluded (windows within {margin} bp of a benchmark variant): {int(excl.sum()):,} / {el.height:,}; " + ", ".join(f"{k} {v:,}" for k, v in per.items()), flush=True)
    np.save(out / "excl.u1.npy", excl)
    chroms = sorted(el["chrom"][:n_ccre].unique().to_list())
    ctx = mp.get_context("spawn")  # polars + fork deadlocks (helper/README.md)
    with ctx.Pool(n_proc) as pool:
        samp = np.concatenate(pool.map(_sample, chroms))
    s = np.array([np.median(c[c > 0]) for c in samp.T], np.float64)
    assert (s > 0).all()
    ls = np.log1p(samp / s[None, :])
    mu, sd = ls.mean(0), ls.std(0)
    zero = (samp == 0).mean(0)
    print("s (nonzero median): " + ", ".join(f"{m.replace('MAX_ABS_', '')} {v:.4g}" for m, v in zip(MODS, s)), flush=True)
    path = out / "y.f16.npy"
    np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n_ccre, SPAN, 3, len(MODS))).flush()
    ch = el["chrom"].to_numpy()[:n_ccre]
    st0 = el["win_start"].to_numpy()[:n_ccre].astype(np.int64) - JITTER
    jobs = []
    for c in sorted(chroms, key=lambda c: -int((ch == c).sum())):  # largest chromosomes first
        r = np.flatnonzero(ch == c)
        jobs.append((c, r, st0[r], excl[r], str(path), s.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)))
    with ctx.Pool(n_proc) as pool:
        stats = []
        for st in pool.imap_unordered(_build_chrom, jobs):
            print(json.dumps(st, ensure_ascii=False), flush=True)
            stats.append(st)
    kept = sum(st["rows"] - st["excluded"] for st in stats)
    cov_core = sum((st["rows"] - st["excluded"]) * st.get("cov_core_kept", 0) for st in stats if st["rows"] > st["excluded"]) / kept
    meta = {"corpus": CORPUS, "n_ccre": n_ccre, "span": SPAN, "jitter": JITTER, "mods": MODS, "alt_slots": "ACGT with ref removed, in ACGT order; on reverse complement both positions and slots are reversed",
            "scale_nonzero_median": s.tolist(), "log_mu": mu.tolist(), "log_sd": sd.tolist(), "zero_frac": zero.tolist(),
            "margin": margin, "benches": BENCHES, "excluded_rows": int(excl.sum()), "excluded_per_bench": per,
            "cov_core_kept": cov_core, "source": ALL_TRACK, "chrom_stats": stats}
    zs = (ls - mu[None, :]) / sd[None, :]
    meta["kurtosis"] = (zs ** 4).mean(0).tolist()
    meta["frac_z_gt4"] = (zs > 4).mean(0).tolist()
    meta["frac_below_quarter_scale"] = (samp < s[None, :] / 4).mean(0).tolist()
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    import subprocess
    commit = subprocess.run(["git", "-C", ".", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", ".", "status", "--porcelain", "src/glm/data/ag_atlas_targets.py"], capture_output=True, text=True).stdout.strip()
    tab = "\n".join(f"| {m.replace('MAX_ABS_', '')} | {s[i]:.4g} | {zero[i]:.3f} | {meta['frac_below_quarter_scale'][i]:.3f} | {meta['kurtosis'][i]:.1f} | {meta['frac_z_gt4'][i]:.4f} |"
                    for i, m in enumerate(MODS))
    (out / "README.md").write_text(f"""# {name}: AG Atlas per-modality variant-effect targets (training target only; not used at inference)

Atlas per-modality variant-effect predictions as cheap variant-effect supervision (auxiliary training target); AVI not used; how they enter the final score is up to our model.
**Confirm the target definition with the user before training.** Definition and code: `src/glm/data/ag_atlas_targets.py`.

- Source: 16 state dirs + pad/ of `{ALL_TRACK}` (read-only; pos 0-based, hg38[pos] == ref checked row by row). bench/ and quickpass/ not read.
- Corpus {CORPUS}: only the first {n_ccre:,} rows (cCRE windows) are stored; the remaining {el.height - n_ccre:,} conserved-window rows have no Atlas values (AtlasTable.view returns all NaN).
- `y.f16.npy` ({n_ccre}, {SPAN}, 3, {len(MODS)}) float16: columns = 450 bp covered interval [win_start - {JITTER}, win_start + {WINDOW + JITTER}) (same as seq.u8.npy),
  alt slots = ACGT with ref removed, in ACGT order; on reverse complement positions and slots are reversed (handled by AtlasTable.view). NaN = no loss (no Atlas value, or row excluded).
- Transform: y = (log1p(x / s) - mu) / sigma; s = nonzero median per modality (SPLICING / POLYA are about half zeros), mu / sigma = mean / SD after transform (1% random rows per chromosome).
- Exclusion: windows whose covered interval is within {margin} bp of a benchmark variant are all NaN: {int(excl.sum()):,} rows ({', '.join(f'{k} {v:,}' for k, v in per.items())}; overlapping).
  gnomad_af_test_v1 is not excluded (unlabeled AF-consistency test; excluding it would remove most chr20 / chr22 windows). `excl.u1.npy` marks excluded rows (length = all {el.height:,} rows).
- Coverage: fraction of central 350 bp positions with Atlas values in kept cCRE windows {cov_core:.4f} (the +-50 bp flanks only have values if they fall inside another padded interval).

| modality | s (nonzero median) | zero fraction | fraction x < s/4 | kurtosis after transform | fraction z > 4 |
|---|---|---|---|---|---|
{tab}

- Note: RNA_SEQ and CONTACT_MAPS remain heavy-tailed after transform (see kurtosis); use a Huber loss or clipping in training (the heavy-tailed E115 CAGE regression hurt the shared backbone).
  CONTACT_MAPS is a distance-normalized log ratio on 2 kb contact maps; a 350 bp window may learn little of it.
- Generated by: `python -m glm.data.ag_atlas_targets {name} {n_proc} {margin}` (host), git commit {commit}{' (ag_atlas_targets.py uncommitted: ' + dirty + ')' if dirty else ''}
""", encoding="utf-8")
    print(f"[{name}] -> {out}; kept cCRE windows central 350 bp coverage {cov_core:.4f}", flush=True)


class AtlasTable:
    """Reads the build output (mmap). Row = D4 corpus element index; rows >= n_ccre (conserved windows) have no Atlas values."""

    def __init__(self, name: str):
        d = DATA / "annot" / name
        self.meta = json.loads((d / "meta.json").read_text())
        self.y = np.load(d / "y.f16.npy", mmap_mode="r")
        self.n_ccre, self.n_mod = self.meta["n_ccre"], len(self.meta["mods"])

    def view(self, row: int, off: int, rc: bool) -> np.ndarray:
        """Training view (offset off in [0, 100] within the covered interval, optional reverse complement, as in glm.data.dataset.WindowDataset.draw_view) for 350 positions
        -> (350, 3, 10) float16, NaN = no loss; on reverse complement positions and alt slots are reversed (complement reverses the ACGT-minus-ref order)."""
        assert 0 <= off <= SPAN - WINDOW
        if row >= self.n_ccre:
            return np.full((WINDOW, 3, self.n_mod), np.nan, np.float16)
        v = np.asarray(self.y[row, off:off + WINDOW])
        if rc:
            v = v[::-1, ::-1]
        return np.array(v, order="C")  # copy: mmap slices are read-only and torch.from_numpy would warn


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12, int(sys.argv[3]) if len(sys.argv) > 3 else 25)
