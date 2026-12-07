"""D4 corpus: D0 plus conserved non-coding elements outside D0 windows (phyloP241 >= 2.27 runs, gap-merged, non-CDS).

Writes data/train/<name>/ (elements.parquet, seq.u8.npy; D0 rows first) and data/annot/<features>/node_features.parquet (null for cons rows).
Usage: python -m glm.data.conserved D4_v1 ccre_features_d4_v1; features only: python -m glm.data.conserved features D4_v1 ccre_features_d4_v2 ccre_features_v2
"""
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import pyBigWig

from glm import paths
from glm.data.corpus import JITTER, WINDOW, pack, split_of
from glm.data.genome import Genome

DATA = paths.DATA
PHYLOP = DATA / "ref/conservation/cactus241way.phyloP.bw"
GTF = DATA / "ref/gencode.v48.annotation.gtf.gz"
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
PHYLOP_CONS, MAX_GAP, MIN_CONS, GROUP_SPAN = 2.27, 10, 10, 300


def conserved_segments(chrom: str) -> pl.DataFrame:
    """Runs of phyloP >= 2.27, merged when the gap <= MAX_GAP. Returns chrom, start, end (0-based half-open), n_cons."""
    bw = pyBigWig.open(str(PHYLOP))
    v = bw.values(chrom, 0, bw.chroms(chrom), numpy=True)
    m = np.nan_to_num(v, nan=-99) >= PHYLOP_CONS
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    k = np.flatnonzero(np.r_[True, s[1:] - e[:-1] > MAX_GAP])
    return pl.DataFrame({"chrom": chrom, "start": s[k], "end": np.maximum.reduceat(e, k), "n_cons": np.add.reduceat(e - s, k)})


def overlaps(el: pl.DataFrame, iv: pl.DataFrame) -> np.ndarray:
    """Whether each row of el overlaps the interval set iv (chrom, start, end)."""
    out = np.zeros(el.height, bool)
    for (c,), g in el.with_row_index("rid").group_by("chrom"):
        t = iv.filter(pl.col("chrom") == c).sort("start")
        if t.height == 0:
            continue
        s, e = t["start"].to_numpy(), np.maximum.accumulate(t["end"].to_numpy())
        i = np.searchsorted(s, g["end"].to_numpy(), side="left") - 1  # last interval with start < element end
        out[g["rid"].to_numpy()] = (i >= 0) & (e[np.maximum(i, 0)] > g["start"].to_numpy())
    return out


def cds_intervals() -> pl.DataFrame:
    t = pl.read_csv(GTF, separator="\t", has_header=False, quote_char=None, infer_schema=False, comment_prefix="#")
    t = t.select(chrom=pl.col(t.columns[0]), feat=pl.col(t.columns[2]),
                 start=pl.col(t.columns[3]).cast(pl.Int64) - 1, end=pl.col(t.columns[4]).cast(pl.Int64))
    return t.filter(pl.col("feat") == "CDS").select("chrom", "start", "end")


def group_windows(el: pl.DataFrame) -> pl.DataFrame:
    """Conserved elements -> windows. Returns chrom, start, end (group span), n_cons, win_start."""
    rows = []
    for (c,), g in el.sort("chrom", "start").group_by("chrom", maintain_order=True):
        s, e, n = g["start"].to_numpy(), g["end"].to_numpy(), g["n_cons"].to_numpy()
        gs, ge, gn = s[0], e[0], 0
        for a, b, k in zip(s, e, n):
            if b - gs > GROUP_SPAN and gn > 0:
                rows.append((c, gs, ge, gn))
                gs, ge, gn = a, b, 0
            ge, gn = max(ge, b), gn + k
        rows.append((c, gs, ge, gn))
    out = []
    for c, gs, ge, gn in rows:
        span = ge - gs
        if span <= WINDOW:
            out.append((c, gs, ge, gn, gs - (WINDOW - span) // 2))
        else:
            for ws in np.round(np.linspace(gs, ge - WINDOW, int(np.ceil(span / WINDOW)))).astype(np.int64):
                out.append((c, gs, ge, gn, int(ws)))
    return pl.DataFrame(out, schema=["chrom", "start", "end", "n_cons", "win_start"], orient="row")


def build(name: str, features: str, base: str = "D0_v1", base_features: str = "ccre_features_v2") -> None:
    out = DATA / "train" / name
    fout = DATA / "annot" / features
    out.mkdir(parents=True, exist_ok=False)
    fout.mkdir(parents=True, exist_ok=False)
    d0 = pl.read_parquet(DATA / "train" / base / "elements.parquet")
    n0 = d0.height
    with get_context("spawn").Pool(len(CHROMS)) as p:  # spawn: parent already used polars (thread pool); forked children deadlock
        seg = pl.concat(p.map(conserved_segments, CHROMS))
    n_seg = seg.height
    seg = seg.filter(pl.col("n_cons") >= MIN_CONS)
    n_min = seg.height
    d0_win = d0.select("chrom", start="win_start", end=pl.col("win_start") + WINDOW)
    seg = seg.filter(~pl.Series(overlaps(seg, d0_win)))
    n_out = seg.height
    seg = seg.filter(~pl.Series(overlaps(seg, cds_intervals())))
    win = group_windows(seg)
    cons = win.with_columns(idx=pl.int_range(n0, n0 + win.height, dtype=d0["idx"].dtype), split=split_of(pl.col("chrom")),
                            source=pl.lit("cons"))
    el = pl.concat([d0.with_columns(source=pl.lit("ccre"), n_cons=pl.lit(None, pl.Int64)), cons], how="diagonal_relaxed")
    el = el.select(d0.columns + ["source", "n_cons"])
    assert el["idx"].to_list() == list(range(el.height))

    span = WINDOW + 2 * JITTER
    seq = np.lib.format.open_memmap(out / "seq.u8.npy", mode="w+", dtype=np.uint8, shape=(el.height, span))
    seq[:n0] = np.load(DATA / "train" / base / "seq.u8.npy", mmap_mode="r")
    genome = Genome(str(DATA / "ref/hg38.fa"))
    for (chrom,), sub in cons.group_by("chrom", maintain_order=True):
        chrom_seq = genome.fetch(chrom, 0, genome.chrom_sizes[chrom])
        for i, ws in zip(sub["idx"].to_numpy(), sub["win_start"].to_numpy()):
            a = ws - JITTER
            s = chrom_seq[max(a, 0):a + span]
            seq[i] = pack("N" * max(0, -a) + s + "N" * (span - len(s) - max(0, -a)))
    seq.flush()
    el.write_parquet(out / "elements.parquet")

    write_features(name, features, base_features, fout)

    counts = dict(cons.group_by("split").len().sort("split").iter_rows())
    cons_seq = np.asarray(seq[n0:, JITTER:JITTER + WINDOW])
    soft = ((cons_seq & 8) > 0).mean()
    (out / "README.md").write_text(
        f"# {name}: D4 = {base} + conserved non-coding elements outside windows\n\n"
        f"- Conserved runs: `{PHYLOP.relative_to(DATA)}` >= {PHYLOP_CONS}, gaps <= {MAX_GAP} bp merged; chr1-22, chrX: {n_seg:,}\n"
        f"- Conserved bases per element >= {MIN_CONS}: {n_min:,}; after removing overlaps with {base} windows: {n_out:,}; "
        f"after removing GENCODE v48 CDS overlaps: {seg.height:,} (conserved bases {seg['n_cons'].sum():,})\n"
        f"- Windows: greedy groups with span <= {GROUP_SPAN} bp, centered window if span <= {WINDOW}, else evenly tiled -> {win.height:,} new windows"
        f" (+{win.height / n0:.1%}); per split: {counts}; soft-mask fraction of new windows {soft:.3f}\n"
        f"- elements.parquet: first {n0:,} rows = {base} (source = ccre), then source = cons (n_cons = conserved bases in group, cCRE fields null)\n"
        f"- seq.u8.npy: ({el.height:,}, {span}) uint8, same format as D0\n"
        f"- Node features: `data/annot/{features}` (cons rows all null)\n"
        f"- Built with: `python -m glm.data.conserved {name} {features}` (src/glm/data/conserved.py)\n", encoding="utf-8")
    print(f"[{name}] {win.height:,} conserved windows (+{win.height / n0:.1%}), splits {counts} -> {out}")


def write_features(corpus: str, features: str, base_features: str, fout: Path) -> None:
    """Node features for the D4 corpus: cCRE rows = base_features as is; conserved-window rows null except idx/chrom/start/end."""
    el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "chrom", "start", "end", "source"])
    f0 = pl.read_parquet(DATA / "annot" / base_features / "node_features.parquet")
    n0 = f0.height
    assert f0["idx"].to_list() == list(range(n0)) and (el["source"][:n0] == "ccre").all() and (el["source"][n0:] == "cons").all()
    f = pl.concat([f0, el[n0:].select("idx", "chrom", "start", "end")], how="diagonal_relaxed").select(f0.columns)
    f.write_parquet(fout / "node_features.parquet")
    (fout / "README.md").write_text(
        f"# {features}: node features of {corpus}\n\n- First {n0:,} rows = `{base_features}`; the next {el.height - n0:,} rows are conserved windows of {corpus}, "
        "null except idx/chrom/start/end (each group uses a learnable null in the model)\n"
        f"- Built with: `python -m glm.data.conserved features {corpus} {features} {base_features}` (src/glm/data/conserved.py)\n", encoding="utf-8")
    print(f"[{features}] {n0:,} cCRE rows from {base_features} + {el.height - n0:,} null rows -> {fout}")


if __name__ == "__main__":
    if sys.argv[1] == "features":  # rebuild only the D4 node features (e.g. after a node-feature upgrade)
        fout = DATA / "annot" / sys.argv[3]
        fout.mkdir(parents=True, exist_ok=False)
        write_features(sys.argv[2], sys.argv[3], sys.argv[4], fout)
    else:
        build(sys.argv[1], sys.argv[2])
