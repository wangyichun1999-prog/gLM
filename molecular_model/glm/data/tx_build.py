"""Measured transcription-initiation target tables (E176+; definition pre-registered in res/E176_tx_initiation/README.md).
PRO-cap (ENCODE, per-biosample CPM) and FANTOM5 CAGE (robust peaks, 64 k-means sample groups) as stranded per-base
profiles + central-350 bp log1p counts on D4_v1 elements; reader: glm.data.tx_targets. Usage: python -m glm.data.tx_build tx_initiation_v1 [N_PROC]
"""
import gzip
import json
import multiprocessing as mp
import re
import subprocess
import sys
import time
import urllib.parse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from glm import paths

DATA = paths.DATA
CORPUS = "D4_v1"
JITTER, SPAN, WINDOW = 50, 450, 350
CHANNELS = ("procap_plus", "procap_minus", "cage_plus", "cage_minus")
STRANDS = ("plus", "minus")
BENCH_PAD = 8
PROCAP = DATA / "raw/encode_procap_v2"
F5 = DATA / "raw/fantom5_hg38"
F5_BED = F5 / "CAGE_peaks/hg38_fair+new_CAGE_peaks_phase1and2.bed.gz"
F5_TPM = F5 / "CAGE_peaks_expression/hg38_fair+new_CAGE_peaks_phase1and2_tpm_ann.osc.txt.gz"
K_GROUPS, PCA_DIM, SEED = 64, 50, 0
FP16_MAX = 65504.0
# Known strong promoters (sanity check (a))
CHECK_GENES = ("GAPDH", "ACTB", "EEF1A1", "RPLP0", "TUBB", "MYC", "HSPA8", "UBC")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _elements() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the corpus as in the single-sequence site_targets: (chrom, win_start, source); row = element idx."""
    el = pl.read_parquet(DATA / "train" / CORPUS / "elements.parquet", columns=["idx", "chrom", "win_start", "source"])
    assert (el["idx"].to_numpy() == np.arange(el.height)).all()
    return el["chrom"].to_numpy(), el["win_start"].to_numpy().astype(np.int64), el["source"].to_numpy()


def _chrom_sizes() -> dict[str, int]:
    out = {}
    for line in open(DATA / "ref/hg38.fa.fai"):
        f = line.split("\t")
        out[f[0]] = int(f[1])
    return out


def _pairs(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand each half-open interval [lo_i, hi_i) into (i, j) index arrays."""
    n = hi - lo
    i = np.repeat(np.arange(len(lo)), n)
    j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
    return i, j


def _extract(g: np.ndarray, start: np.ndarray, span: int) -> np.ndarray:
    """Per-base array g of one chromosome -> values (k, span) at each element [start, start + span); out-of-range positions are 0 / False."""
    idx = start[:, None] + np.arange(span)[None, :]
    ok = (idx >= 0) & (idx < len(g))
    return np.where(ok, g[np.clip(idx, 0, len(g) - 1)], np.zeros((), g.dtype))


# ---------------- PRO-cap (spawn pool; each process reads the corpus once) ----------------
_EL = None


def _el_cached():
    global _EL
    if _EL is None:
        chrom, ws, _ = _elements()
        _EL = (ws, {c: np.flatnonzero(chrom == c) for c in np.unique(chrom)}, _chrom_sizes())
    return _EL


def _read_bw(path: str, sizes: dict[str, int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """bigWig -> {chrom: (per-base positions int64, |counts| float64)}; intervals wider than 1 bp are expanded per base."""
    import pyBigWig
    bw = pyBigWig.open(path)
    out = {}
    for c, L in bw.chroms().items():
        assert c in sizes and sizes[c] == L, (path, c, L)
        iv = bw.intervals(c)
        if not iv:
            continue
        a = np.asarray(iv, dtype=np.float64)
        s, e, v = a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), np.abs(a[:, 2])
        w = e - s
        assert (w > 0).all() and (s[1:] >= e[:-1]).all() and e[-1] <= L, (path, c)
        assert (v == np.round(v)).all() and (v > 0).all(), (path, c)
        pos = np.repeat(s, w) + (np.arange(w.sum()) - np.repeat(np.cumsum(w) - w, w))
        out[c] = (pos, np.repeat(v, w))
    bw.close()
    return out


def _procap_exp(args):
    """One experiment -> (acc, central-350 bp CPM sums (n, 2) float32, {(strand, chrom): (pos int32, CPM float32)}, rechecked total reads)."""
    acc, files, total = args
    ws, by, sizes = _el_cached()
    cnt = np.zeros((len(ws), 2), np.float32)
    sparse, tot = {}, 0.0
    for si, strand in enumerate(STRANDS):
        acc_c = {}
        for path, s in files:
            if s == strand:
                for c, pv in _read_bw(path, sizes).items():
                    acc_c.setdefault(c, []).append(pv)
        for c, lst in acc_c.items():
            p = np.concatenate([x[0] for x in lst])
            v = np.concatenate([x[1] for x in lst])
            u, inv = np.unique(p, return_inverse=True)
            val = np.bincount(inv, weights=v)
            tot += float(val.sum())
            cpm = val / total * 1e6
            sparse[(si, c)] = (u.astype(np.int32), cpm.astype(np.float32))
            if c in by:
                r = by[c]
                cs = np.concatenate([[0.0], np.cumsum(cpm)])
                lo, hi = np.searchsorted(u, ws[r]), np.searchsorted(u, ws[r] + WINDOW)
                cnt[r, si] = cs[hi] - cs[lo]
    return acc, cnt, sparse, tot


def _procap(chrom, start, by, sizes, n_proc):
    man = pl.read_csv(PROCAP / "manifest.tsv", separator="\t")
    exps = man.group_by("experiment", "biosample", maintain_order=True).agg(pl.col("bw_reads").sum().alias("total"), pl.len().alias("n_files")).sort("biosample")
    assert exps["biosample"].n_unique() == exps.height, "each biosample may have only one experiment"
    tasks = []
    for acc, total in zip(exps["experiment"], exps["total"]):
        m = man.filter(pl.col("experiment") == acc)
        tasks.append((acc, [(str(PROCAP / f"{f}.bigWig"), s) for f, s in zip(m["file"], m["strand"])], float(total)))
    col_of = {acc: j for j, acc in enumerate(exps["experiment"])}
    n, ne = len(start), exps.height
    counts = np.zeros((n, 2 * ne), np.float32)
    G = [{c: np.zeros(sizes[c], np.float32) for c in by} for _ in STRANDS]
    done = 0
    with mp.get_context("spawn").Pool(n_proc) as pool:
        for acc, cnt, sparse, tot in pool.imap_unordered(_procap_exp, tasks):
            total = tasks[col_of[acc]][2]
            assert abs(tot - total) <= 0.5, (acc, tot, total)  # total count after per-base expansion = sum of bw_reads in the manifest
            j = col_of[acc]
            counts[:, 2 * j:2 * j + 2] = cnt
            for (si, c), (u, cpm) in sparse.items():
                if c in G[si]:
                    G[si][c][u] += cpm
            done += 1
            if done % 10 == 0 or done == ne:
                _log(f"PRO-cap {done}/{ne}")
    prof = np.zeros((n, SPAN, 2), np.float32)
    for si in range(2):
        for c, r in by.items():
            prof[r, :, si] = _extract(G[si][c], start[r], SPAN) / ne
        G[si] = None
    cols = [("procap", b, s, 1) for b in exps["biosample"] for s in STRANDS]
    return prof, counts, cols, exps, man


def _procap_direct_check(exps, man, chrom, ws, counts, sizes, rng) -> str:
    """Recompute central counts for some elements directly with pyBigWig.values (no sparse expansion) to check coordinates and strand."""
    import pyBigWig
    j = int(np.argmax(exps["total"].to_numpy()))
    acc, total = exps["experiment"][j], float(exps["total"][j])
    m = man.filter(pl.col("experiment") == acc)
    nz = np.flatnonzero(counts[:, 2 * j] + counts[:, 2 * j + 1] > 0)
    rows = np.concatenate([rng.choice(nz, 150, replace=False), rng.choice(len(ws), 50, replace=False)])
    bws = [(pyBigWig.open(str(PROCAP / f"{f}.bigWig")), STRANDS.index(s)) for f, s in zip(m["file"], m["strand"])]
    worst = 0.0
    for r in rows:
        exp = np.zeros(2)
        a, b = int(ws[r]), int(ws[r]) + WINDOW
        for bw, si in bws:
            if chrom[r] not in bw.chroms():
                continue
            v = np.asarray(bw.values(chrom[r], max(a, 0), min(b, sizes[chrom[r]]), numpy=True), dtype=np.float64)
            exp[si] += np.abs(np.nan_to_num(v)).sum()
        exp = exp / total * 1e6
        worst = max(worst, float(np.abs(exp - counts[r, 2 * j:2 * j + 2]).max() / max(exp.max(), 1.0)))
    for bw, _ in bws:
        bw.close()
    assert worst < 1e-4, (acc, worst)
    return f"PRO-cap direct check ({acc}, {len(rows)} elements, central 350 bp two-strand CPM recomputed with pyBigWig.values): max relative error {worst:.2e}"


# ---------------- CAGE ----------------
def _cage(chrom, ws, start, by, sizes):
    bed = pl.read_csv(F5_BED, separator="\t", has_header=False,
                      new_columns=["chrom", "start", "end", "id", "score", "strand", "thick_start", "thick_end", "rgb"])
    assert bed["id"].n_unique() == bed.height
    # summit = thickStart (pre-registered); thick intervals are mostly 1 bp, 299 peaks are 2-3 bp (ties), always take thickStart
    assert ((bed["thick_start"] >= bed["start"]) & (bed["thick_end"] > bed["thick_start"]) & (bed["thick_end"] <= bed["end"])).all()
    assert set(bed["strand"].unique().to_list()) == {"+", "-"}
    tab = pl.read_csv(F5_TPM, separator="\t", comment_prefix="##", infer_schema_length=0)
    stat = tab.filter(pl.col("00Annotation").str.starts_with("0"))
    assert set(stat["00Annotation"].to_list()) == {"01STAT:MAPPED", "02STAT:NORM_FACTOR"}, stat["00Annotation"].to_list()
    tab = tab.filter(~pl.col("00Annotation").str.starts_with("0"))
    scols = [c for c in tab.columns if c.startswith("tpm.")]
    cnhs = [re.search(r"\.(CNhs\d+)\.", c).group(1) for c in scols]
    assert len(cnhs) == 1829 and len(set(cnhs)) == len(cnhs), len(cnhs)
    j = bed.select("id", "chrom", "strand", "thick_start").join(tab.select("00Annotation", *scols).rename({"00Annotation": "id"}), on="id", how="inner", maintain_order="left")
    assert j.height == bed.height == tab.height, (j.height, bed.height, tab.height)
    tpm = j.select(scols).cast(pl.Float32).to_numpy()
    pk = j.select("chrom", "strand", pl.col("thick_start").alias("summit"))
    del tab, j
    assert np.isfinite(tpm).all() and (tpm >= 0).all()
    _log(f"CAGE peaks {tpm.shape[0]:,} × samples {tpm.shape[1]}")
    # Sample grouping: log1p TPM -> PCA 50 -> k-means 64
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    z = PCA(n_components=PCA_DIM, random_state=SEED).fit_transform(np.log1p(tpm.T))
    lab = KMeans(n_clusters=K_GROUPS, random_state=SEED, n_init=10).fit_predict(z)
    size = np.bincount(lab, minlength=K_GROUPS)
    assert (size > 0).all()
    gm = (tpm @ np.eye(K_GROUPS, dtype=np.float32)[lab]) / size[None, :].astype(np.float32)  # (peaks, 64) within-group mean TPM
    mean_tpm = tpm.mean(1, dtype=np.float64)
    desc = [urllib.parse.unquote(c[4:].split(f".{k}.")[0]) for c, k in zip(scols, cnhs)]
    groups = pl.DataFrame({"cnhs": cnhs, "group": [f"g{g:02d}" for g in lab], "description": desc})
    del tpm
    # profile and central counts
    n = len(ws)
    prof = np.zeros((n, SPAN, 2), np.float32)
    counts = np.zeros((n, 2 * K_GROUPS), np.float32)
    pc, pst, psm = pk["chrom"].to_numpy(), pk["strand"].to_numpy(), pk["summit"].to_numpy().astype(np.int64)
    n_in = 0
    for si, s in enumerate(("+", "-")):
        for c, r in by.items():
            q = np.flatnonzero((pc == c) & (pst == s))
            if not len(q):
                continue
            o = np.argsort(psm[q], kind="stable")
            q, sm = q[o], psm[q][o]
            assert sm[-1] < sizes[c], (c, sm[-1])
            # profile: summit inside the 450 bp interval
            lo, hi = np.searchsorted(sm, start[r]), np.searchsorted(sm, start[r] + SPAN)
            i, k = _pairs(lo, hi)
            off = sm[k] - start[r][i]
            assert ((off >= 0) & (off < SPAN)).all()
            np.add.at(prof[:, :, si], (r[i], off), mean_tpm[q[k]].astype(np.float32))
            # counts: summit inside the central 350 bp
            lo, hi = np.searchsorted(sm, ws[r]), np.searchsorted(sm, ws[r] + WINDOW)
            i, k = _pairs(lo, hi)
            n_in += len(np.unique(q[k]))
            np.add.at(counts[:, si::2], r[i], gm[q[k]])
    cols = [("cage", f"g{g:02d}", st, int(size[g])) for g in range(K_GROUPS) for st in STRANDS]
    return prof, counts, cols, groups, size, pk.height, n_in, mean_tpm


# ---------------- benchmark sites +-8 bp ----------------
BENCH_EXCLUDE = ("gnomad_af_test_v1",)  # 12-03: same user decision as the 11-27 Atlas target table; sites of the AF-consistency evaluation set are not benchmark sites (otherwise about half of the bases on chr20 / chr22 would be masked)


def _bench(chrom, start, by, sizes):
    files = sorted(f for f in DATA.glob("benchmark/*/variants.parquet") if f.parent.name not in BENCH_EXCLUDE)
    bench = pl.concat([pl.read_parquet(f, columns=["chrom", "pos"]).with_columns(bench=pl.lit(f.parent.name)) for f in files])
    assert bench["chrom"].str.starts_with("chr").all()
    sites = bench.select("chrom", "pos").unique()
    bm = np.zeros((len(start), SPAN), bool)
    for c, r in by.items():
        b = np.sort(sites.filter(pl.col("chrom") == c)["pos"].to_numpy().astype(np.int64) - 1)
        if not len(b):
            continue
        L = sizes[c]
        assert b[0] >= 0 and b[-1] < L, c
        d = np.zeros(L + 1, np.int32)
        np.add.at(d, np.clip(b - BENCH_PAD, 0, L), 1)
        np.add.at(d, np.clip(b + BENCH_PAD + 1, 0, L), -1)
        bm[r] = _extract(np.cumsum(d[:L]) > 0, start[r], SPAN)
    # Bases each benchmark alone would mask (diagnostic, written to README)
    per = {}
    for name in sorted(bench["bench"].unique().to_list()):
        tot = 0
        sub = bench.filter(pl.col("bench") == name)
        for c, r in by.items():
            b = np.sort(sub.filter(pl.col("chrom") == c)["pos"].to_numpy().astype(np.int64) - 1)
            if not len(b):
                continue
            L = sizes[c]
            d = np.zeros(L + 1, np.int32)
            np.add.at(d, np.clip(b - BENCH_PAD, 0, L), 1)
            np.add.at(d, np.clip(b + BENCH_PAD + 1, 0, L), -1)
            tot += int(_extract(np.cumsum(d[:L]) > 0, start[r], SPAN).sum())
        per[name] = (sub.height, tot)
    return bm, per, [str(f.relative_to(DATA)) for f in files]


# ---------------- checks ----------------
def _check_seq(chrom, start, rng) -> str:
    """Corpus seq.u8 coverage intervals match hg38 (coordinate convention check)."""
    from glm.data.genome import Genome, encode
    seq = np.load(DATA / "train" / CORPUS / "seq.u8.npy", mmap_mode="r")
    assert seq.shape == (len(start), SPAN), seq.shape
    g = Genome(str(DATA / "ref/hg38.fa"))
    rows = rng.choice(len(start), 2000, replace=False)
    for r in rows:
        tok = encode(g.fetch(chrom[r], int(start[r]), int(start[r]) + SPAN)).astype(np.uint8)
        assert (np.asarray(seq[r]) & 7 == tok).all(), (r, chrom[r], start[r])
    return f"Corpus coordinates: seq.u8 ([win_start − 50, win_start + 400)) of {len(rows)} random elements matches hg38 base by base"


def _canonical_tss(chroms: set[str]) -> pl.DataFrame:
    """TSS (0-based) of GENCODE v48 protein_coding Ensembl_canonical transcripts."""
    rows = []
    with gzip.open(DATA / "ref/gencode.v48.annotation.gtf.gz", "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            if f[2] != "transcript" or f[0] not in chroms or 'tag "Ensembl_canonical"' not in f[8] or 'gene_type "protein_coding"' not in f[8]:
                continue
            name = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
            tss = int(f[3]) - 1 if f[6] == "+" else int(f[4]) - 1
            rows.append((f[0], tss, f[6], name))
    return pl.DataFrame(rows, schema=["chrom", "tss", "strand", "gene"], orient="row")


def _tss_checks(prof, chrom, ws, start, by) -> tuple[list[str], dict]:
    """(a) Position and strand at known strong promoters; (d) whether sense-strand signal dominates within +-50 bp of all canonical coding TSSs (by gene strand)."""
    tss = _canonical_tss(set(by))
    lines, stat = [], {}
    sense_frac = {}
    pick = []
    for c, r in by.items():
        t = tss.filter(pl.col("chrom") == c)
        if not t.height:
            continue
        o = np.argsort(ws[r], kind="stable")
        rs, w = r[o], ws[r][o]
        tp, tst, tg = t["tss"].to_numpy(), t["strand"].to_numpy(), t["gene"].to_numpy()
        k = np.searchsorted(w, tp, side="right") - 1  # last element whose central window start ≤ TSS
        ok = (k >= 0) & (tp < w[np.clip(k, 0, None)] + WINDOW)
        for i in np.flatnonzero(ok):
            pick.append((rs[k[i]], tp[i], tst[i], tg[i]))
    rows = np.array([p[0] for p in pick])
    off = np.array([p[1] for p in pick]) - start[rows]
    gst = np.array([p[2] for p in pick])
    assert ((off >= JITTER) & (off < JITTER + WINDOW)).all()
    pos = np.clip(off[:, None] + np.arange(-50, 51)[None, :], 0, SPAN - 1)
    loc = prof[rows[:, None], pos]  # (k, 101, 4)
    for src, ch in (("PRO-cap", 0), ("CAGE", 2)):
        for s in ("+", "-"):
            m = gst == s
            sense = loc[m, :, ch if s == "+" else ch + 1].astype(np.float64).sum(1)
            anti = loc[m, :, ch + 1 if s == "+" else ch].astype(np.float64).sum(1)
            has = (sense + anti) > 0
            fr = float((sense[has] > anti[has]).mean())
            sense_frac[f"{src}_{s}"] = fr
            # Distance of the sense-strand peak from the TSS
            sch = loc[m][has][:, :, ch if s == "+" else ch + 1]
            d = np.abs(np.argmax(sch, 1) - 50)
            lines.append(f"  - {src}, gene on strand {s} (n = {m.sum():,}, signal within ±50 bp {has.mean():.3f}): fraction with sense > antisense signal {fr:.3f}; "
                         f"median distance of sense-strand maximum from TSS {np.median(d):.0f} bp, fraction ≤ 5 bp {(d <= 5).mean():.3f}")
            assert fr > 0.6, (src, s, fr)  # far below 0.5 here if strand direction is reversed
    stat["sense_frac"] = sense_frac
    stat["n_tss"] = int(len(rows))
    # (a) Specific genes
    genes = {p[3]: (p[0], p[1], p[2]) for p in pick}
    lines.append("  - Specific genes (element idx; per-channel peak position in the 450 bp interval relative to TSS, positive = larger genomic coordinate; sum of both strands within ±50 bp):")
    for gname in CHECK_GENES:
        if gname not in genes:
            lines.append(f"    - {gname}: TSS is not within the central 350 bp of any element")
            continue
        r, t, s = genes[gname]
        o = t - start[r]
        win = prof[r, max(o - 50, 0):o + 51].astype(np.float64)
        parts = []
        for k, ch in enumerate(CHANNELS):
            col = prof[r, :, k].astype(np.float64)
            parts.append(f"{ch} peak {int(np.argmax(col)) - o:+d}, ±50 sum {win[:, k].sum():.2f}" if col.max() > 0 else f"{ch} no signal")
        lines.append(f"    - {gname} ({chrom[r]}:{t + 1}, strand {s}, element {r}): " + "; ".join(parts))
        if gname in ("GAPDH", "ACTB"):
            sc = (0, 2) if s == "+" else (1, 3)
            ac = (1, 3) if s == "+" else (0, 2)
            for a, b in zip(sc, ac):
                assert win[:, a].sum() > win[:, b].sum(), (gname, CHANNELS[a], CHANNELS[b])
    return lines, stat


def _git() -> str:
    repo = str(Path(__file__).resolve().parents[3])
    c = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", "src/glm/data/tx_build.py"], capture_output=True, text=True, check=True).stdout.strip()
    return c + (" (tx_build.py has uncommitted changes)" if dirty else "")


def build(name: str, n_proc: int = 16) -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(0)
    chrom, ws, source = _elements()
    n = len(ws)
    start = ws - JITTER
    sizes = _chrom_sizes()
    by = {c: np.flatnonzero(chrom == c) for c in np.unique(chrom)}
    assert set(by) <= set(sizes)
    checks = [_check_seq(chrom, start, rng)]
    _log(checks[-1])
    # 1. PRO-cap
    p_prof, p_cnt, p_cols, exps, man = _procap(chrom, start, by, sizes, n_proc)
    checks.append(_procap_direct_check(exps, man, chrom, ws, p_cnt, sizes, rng))
    _log(checks[-1])
    # 2. CAGE
    c_prof, c_cnt, c_cols, groups, gsize, n_peaks, n_in, mean_tpm = _cage(chrom, ws, start, by, sizes)
    _log("CAGE done")
    prof = np.concatenate([p_prof, c_prof], axis=2)
    del p_prof, c_prof
    for k, ch in enumerate(CHANNELS):
        mx = float(prof[:, :, k].max())
        assert mx < FP16_MAX, (ch, mx)
    # profile and counts are computed by two independent paths: the central-350 bp profile sum should equal the (weighted) mean of count columns; checks offset and strand
    central = prof[:, JITTER:JITTER + WINDOW].sum(1, dtype=np.float64)  # (n, 4)
    ref = np.stack([p_cnt[:, 0::2].mean(1, dtype=np.float64), p_cnt[:, 1::2].mean(1, dtype=np.float64),
                    c_cnt[:, 0::2].astype(np.float64) @ gsize / gsize.sum(), c_cnt[:, 1::2].astype(np.float64) @ gsize / gsize.sum()], 1)
    err = np.abs(central - ref) / np.maximum(np.abs(ref), 1.0)
    assert err.max() < 1e-3, err.max(0)
    checks.append(f"profile central 350 bp sum vs mean of count columns (PRO-cap equal weights, CAGE weighted by group size; two independent paths): max relative error over the 4 channels {err.max():.1e}")
    _log(checks[-1])
    # 3. benchmark ±8 bp
    bm, per_bench, bench_files = _bench(chrom, start, by, sizes)
    _log("bench done")
    # sanity checks (in float32)
    tss_lines, tss_stat = _tss_checks(prof, chrom, ws, start, by)
    _log("TSS checks done")
    total = prof.sum(1, dtype=np.float64)
    is_ccre = source == "ccre"
    frac_nz = {ch: {"all": float((central[:, k] > 0).mean()), "ccre": float((central[is_ccre, k] > 0).mean()), "cons": float((central[~is_ccre, k] > 0).mean())}
               for k, ch in enumerate(CHANNELS)}
    pro_tot, cage_tot = np.log1p(central[:, :2].sum(1)), np.log1p(central[:, 2:].sum(1))
    from scipy.stats import pearsonr, spearmanr
    either = (pro_tot > 0) | (cage_tot > 0)
    corr = {"pearson_log1p_all": float(pearsonr(pro_tot, cage_tot)[0]), "spearman_all": float(spearmanr(pro_tot, cage_tot)[0]),
            "pearson_log1p_either_nonzero": float(pearsonr(pro_tot[either], cage_tot[either])[0]),
            "spearman_either_nonzero": float(spearmanr(pro_tot[either], cage_tot[either])[0]), "n_either_nonzero": int(either.sum())}
    # 4. Write outputs
    counts = np.log1p(np.concatenate([p_cnt, c_cnt], axis=1).astype(np.float64))
    del p_cnt, c_cnt
    mu, sd = counts.mean(0), counts.std(0)
    assert (sd > 0).all()
    np.save(out / "counts.f16.npy", counts.astype(np.float16))
    del counts
    np.save(out / "profile.f16.npy", prof.astype(np.float16))
    del prof
    np.save(out / "bench.u1.npy", bm)
    cols = p_cols + c_cols
    pl.DataFrame({"col": np.arange(len(cols)), "source": [c[0] for c in cols], "sample": [c[1] for c in cols],
                  "strand": [c[2] for c in cols], "n_samples": [c[3] for c in cols]}).write_csv(out / "columns.tsv", separator="\t")
    groups.write_csv(out / "cage_groups.tsv", separator="\t")
    exps.select("experiment", "biosample", pl.col("total").alias("total_reads"), "n_files").write_csv(out / "procap_samples.tsv", separator="\t")
    sizes_mb = {f.name: f.stat().st_size / 1e6 for f in sorted(out.iterdir())}
    md5 = {line.split()[1]: line.split()[0] for line in open(F5 / "md5.txt")}
    meta = {"corpus": CORPUS, "span": SPAN, "jitter": JITTER, "central": WINDOW, "span_offset": -JITTER, "channels": list(CHANNELS),
            "n_elements": n, "n_count_cols": len(cols), "n_procap": exps.height, "n_cage_groups": K_GROUPS,
            "count_mu": mu.tolist(), "count_sd": sd.tolist(),
            "profile_total_mean": {ch: float(total[:, k].mean()) for k, ch in enumerate(CHANNELS)},
            "profile_central_total_mean": {ch: float(central[:, k].mean()) for k, ch in enumerate(CHANNELS)},
            "frac_central_nonzero": {ch: frac_nz[ch]["all"] for ch in CHANNELS}, "frac_central_nonzero_by_source": frac_nz,
            "profile_units": {"procap": "CPM (mean over selected biosamples)", "cage": "TPM (mean over 1,829 samples, placed at summit)"},
            "bench_pad": BENCH_PAD, "bench_files": bench_files, "procap_vs_cage_central_total": corr, "tss_sense_frac": tss_stat["sense_frac"], "tss_n": tss_stat["n_tss"],
            "build_date": str(date.today()), "git_commit": _git(),
            "sources": {"procap_manifest": str((PROCAP / "manifest.tsv").relative_to(DATA)), "procap_experiments": exps["experiment"].to_list(),
                        "cage_peaks": str(F5_BED.relative_to(DATA)), "cage_tpm": str(F5_TPM.relative_to(DATA)),
                        "cage_tpm_md5": md5["CAGE_peaks_expression/hg38_fair+new_CAGE_peaks_phase1and2_tpm_ann.osc.txt.gz"],
                        "corpus_elements": f"train/{CORPUS}/elements.parquet"},
            "cage_kmeans": {"pca_dim": PCA_DIM, "k": K_GROUPS, "random_state": SEED, "n_init": 10, "group_sizes": gsize.tolist()},
            "file_sizes_mb": sizes_mb}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    _readme(out, name, meta, checks, tss_lines, per_bench, bm, exps, gsize, n_peaks, n_in, mean_tpm, frac_nz, corr, is_ccre, sizes_mb)
    _log(f"[{name}] -> {out}")


def _readme(out, name, meta, checks, tss_lines, per_bench, bm, exps, gsize, n_peaks, n_in, mean_tpm, frac_nz, corr, is_ccre, sizes_mb) -> None:
    n = meta["n_elements"]
    L = [f"# {name}: measured targets of the transcription initiation layer (PRO-cap + FANTOM5 CAGE, per strand, per base + central window counts, used only as training targets)", "",
         "- Definition: `src/glm/data/tx_build.py`; pre-registration: `res/E176_tx_initiation/README.md` (target definition); reader: `glm.data.tx_targets.TxTable`",
         f"- Generated by: `python -m glm.data.tx_build {name} [N_PROC]` ({meta['build_date']}, git {meta['git_commit']})",
         f"- Corpus {CORPUS}: {n:,} elements (cCRE {int(is_ccre.sum()):,}, conserved windows {int((~is_ccre).sum()):,}), row = element idx; interval [win_start − 50, win_start + 400) (450 bp), central 350 bp = interval positions 50–399",
         "", "## Files", "",
         f"- `profile.f16.npy` ({n}, 450, 4) float16: channels procap_plus / procap_minus / cage_plus / cage_minus (genomic strand in reference orientation)",
         f"  - PRO-cap = per-base CPM mean over {exps.height} biosamples (per experiment: 5' end counts of unique reads from all replicates / re-sequencing summed, divided by Σ|value| × 1e6 over all bigWigs of the experiment; absolute value for minus-strand bigWigs)",
         f"  - CAGE = each of {n_peaks:,} FANTOM5 robust peaks places the mean TPM of 1,829 samples at its summit (thickStart, 0-based) on its own strand (0 where no signal); median of per-peak mean TPM {np.median(mean_tpm):.3f}, max {mean_tpm.max():.0f}",
         f"- `counts.f16.npy` ({n}, {meta['n_count_cols']}) float16 = log1p(per-strand central 350 bp sum): first {2 * exps.height} columns = Σ CPM per PRO-cap biosample × (plus, minus); "
         f"last {2 * K_GROUPS} columns = FANTOM5 sample group × (plus, minus) Σ within-group mean TPM (peaks whose summit falls in the central 350 bp; {n_in:,} peaks fall in at least one element). Per-column mean / SD in count_mu / count_sd of meta.json",
         "- `columns.tsv`: col, source (procap | cage), sample (PRO-cap = biosample term_name; CAGE = group id g00–g63), strand, n_samples (PRO-cap: 1 = one biosample (replicates already summed); CAGE = number of samples in the group)",
         "- `cage_groups.tsv`: FANTOM5 sample (CNhs) → group id, with sample description; `procap_samples.tsv`: selected PRO-cap experiments, biosample, total reads (CPM denominator), number of bigWig files",
         f"- `bench.u1.npy` ({n}, 450) bool: bases within ±{BENCH_PAD} bp of any benchmark variant site ({len(meta['bench_files'])} variants.parquet files, same glob as site_targets), excluded from profile loss",
         "- `meta.json`: the constants above, count_mu / count_sd, mean total signal per element for each channel (full-interval profile_total_mean, central profile_central_total_mean), central nonzero fraction, sources and file sizes",
         "", "## Samples", "",
         f"- PRO-cap: {exps.height} experiments (one per term_name; rules and decisions in `data/raw/encode_procap_v2/SOURCE.md`, `candidates.tsv`); median total reads per experiment {np.median(exps['total'].to_numpy()) / 1e6:.1f} M ({exps['total'].min() / 1e6:.1f}–{exps['total'].max() / 1e6:.1f} M)",
         f"- CAGE groups: log1p(TPM) sample × peak matrix → PCA {PCA_DIM} dims → k-means K = {K_GROUPS} (random_state {SEED}, n_init 10); group sizes {sorted(gsize.tolist(), reverse=True)} (min {gsize.min()}, median {int(np.median(gsize))}, max {gsize.max()})",
         "", "## Checks", ""]
    L += [f"- {c}" for c in checks]
    L.append("- (a)(d) Comparison with TSS of GENCODE v48 protein_coding Ensembl_canonical transcripts (TSS within the central 350 bp of some element: "
             f"{meta['tss_n']:,} genes):")
    L += tss_lines
    L.append("- (b) Cross-element correlation of PRO-cap and CAGE totals over the central 350 bp (two-strand sum, log1p): "
             f"all elements Pearson {corr['pearson_log1p_all']:.3f} / Spearman {corr['spearman_all']:.3f}; "
             f"{corr['n_either_nonzero']:,} elements with at least one nonzero: Pearson {corr['pearson_log1p_either_nonzero']:.3f} / Spearman {corr['spearman_either_nonzero']:.3f}")
    L.append("- (c) Fraction of elements with nonzero central 350 bp signal (all / cCRE / conserved windows): " + "; ".join(
        f"{ch} {v['all']:.3f} / {v['ccre']:.3f} / {v['cons']:.3f}" for ch, v in frac_nz.items()))
    L.append(f"- Bases masked by benchmarks: {int(bm.sum()):,} in total ({bm.mean():.4f} of all, {int(bm.any(1).sum()):,} elements involved); masked by each benchmark alone: "
             + "; ".join(f"{k} ({v[0]:,} variants) {v[1]:,}" for k, v in per_bench.items()))
    L.append("- (e) Size: " + "; ".join(f"{k} {v:,.1f} MB" for k, v in sizes_mb.items() if v > 0.01)
             + f"; mmap at read time, per-element profile {SPAN * 4 * 2} B, counts {meta['n_count_cols'] * 2} B")
    (out / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def rebuild_bench(name: str) -> None:
    """Rebuild only bench.u1.npy (profile / counts unchanged): keep the old one as bench_prev.u1.npy; record new bench_files and exclusions in meta.json."""
    out = DATA / "annot" / name
    meta = json.loads((out / "meta.json").read_text())
    chrom, ws, _ = _elements()
    start = ws - JITTER
    sizes = _chrom_sizes()
    by = {c: np.flatnonzero(chrom == c) for c in np.unique(chrom)}
    bm, per_bench, bench_files = _bench(chrom, start, by, sizes)
    (out / "bench.u1.npy").rename(out / "bench_prev.u1.npy")
    np.save(out / "bench.u1.npy", bm)
    meta["bench_files"], meta["bench_exclude"] = bench_files, list(BENCH_EXCLUDE)
    (out / "meta.json").write_text(json.dumps(meta))
    c20 = np.isin(chrom, ["chr20", "chr22"])
    msg = (f"bench rebuild (excluding {', '.join(BENCH_EXCLUDE)}): masked base fraction all {bm.mean():.4f}, chr20/22 {bm[c20].mean():.4f}, others {bm[~c20].mean():.4f}; "
           f"elements involved {int(bm.any(1).sum()):,}")
    _log(msg)
    with open(out / "README.md", "a", encoding="utf-8") as f:
        f.write(f"\n## 2026-12-03 update: benchmark mask rebuild\n- {msg}\n- Old mask (including gnomad_af_test_v1) kept as bench_prev.u1.npy. Generated by: `python -m glm.data.tx_build rebuild-bench {name}`\n")


if __name__ == "__main__":
    if sys.argv[1] == "rebuild-bench":
        rebuild_bench(sys.argv[2])
    else:
        build(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
