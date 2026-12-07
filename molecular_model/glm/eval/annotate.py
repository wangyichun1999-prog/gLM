"""Add stratification annotations to a variant table: phyloP (241-way / 447-way), containing V4 cCRE and its class, and whether in a Vierstra consensus footprint.

All inputs use 1-based chrom/pos (chrom like "chr1").
"""
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pyBigWig
from glm import paths

DATA = paths.DATA
PHYLOP = {
    "phylop241": DATA / "ref/conservation/cactus241way.phyloP.bw",
    "phylop447": DATA / "ref/conservation/hg38.phyloP447way.bw",
}
CCRE_BED = DATA / "raw/screen_v4_hg38/GRCh38-cCREs.bed"
FOOTPRINT_BED = DATA / "raw/vierstra2020_footprints/consensus_footprints_and_motifs_hg38.bed.gz"
PHYLOP_CONSERVED = 2.27  # Zoonomia 241-way conservation threshold (FDR 5%)


def phylop_at(chrom: np.ndarray, pos: np.ndarray, bigwig: Path) -> np.ndarray:
    bw = pyBigWig.open(str(bigwig))
    out = np.full(len(pos), np.nan)
    for i, (c, p) in enumerate(zip(chrom, pos)):
        v = bw.values(c, int(p) - 1, int(p))[0]
        out[i] = v
    bw.close()
    return out


def _point_in_intervals(chrom: np.ndarray, pos: np.ndarray, iv: pl.DataFrame):
    """iv: chrom/start/end (0-based half-open), may overlap. Returns (inside any interval, row of the last interval starting at or before the point)."""
    hit = np.zeros(len(pos), dtype=bool)
    idx = np.full(len(pos), -1)
    p0 = pos.astype(np.int64) - 1
    for c, sub in iv.with_row_index("row").group_by("chrom"):
        sub = sub.sort("start")
        starts, ends, rows = sub["start"].to_numpy(), sub["end"].to_numpy(), sub["row"].to_numpy()
        cummax_end = np.maximum.accumulate(ends)
        sel = np.flatnonzero(chrom == c[0])
        j = np.searchsorted(starts, p0[sel], side="right") - 1
        ok = j >= 0
        hit[sel[ok]] = cummax_end[j[ok]] > p0[sel[ok]]
        idx[sel[ok]] = rows[j[ok]]
    return hit, idx


@cache
def load_ccre() -> pl.DataFrame:
    df = pl.read_csv(CCRE_BED, separator="\t", has_header=False,
                     new_columns=["chrom", "start", "end", "rdhs_id", "ccre_id", "ccre_class"])
    # V4 cCREs do not overlap; otherwise the "last start" interval need not contain the point
    s = df.sort("chrom", "start")
    assert (s.group_by("chrom").agg((pl.col("start").shift(-1) >= pl.col("end")).drop_nulls().all())["start"]).all()
    return df


@cache
def load_footprints() -> pl.DataFrame:
    df = pl.read_csv(FOOTPRINT_BED, separator="\t", has_header=False, columns=[0, 1, 2])
    return df.rename(dict(zip(df.columns, ["chrom", "start", "end"])))


def annotate(variants: pl.DataFrame) -> pl.DataFrame:
    chrom, pos = variants["chrom"].to_numpy(), variants["pos"].to_numpy()
    cols = {name: phylop_at(chrom, pos, path) for name, path in PHYLOP.items()}

    ccre = load_ccre()
    in_ccre, j = _point_in_intervals(chrom, pos, ccre)
    ids, classes = ccre["ccre_id"].to_list(), ccre["ccre_class"].to_list()
    cols["ccre_id"] = pl.Series([ids[k] if h else None for h, k in zip(in_ccre, j)], dtype=pl.String)
    cols["ccre_class"] = pl.Series([classes[k] if h else "none" for h, k in zip(in_ccre, j)], dtype=pl.String)

    cols["in_footprint"], _ = _point_in_intervals(chrom, pos, load_footprints())
    return variants.with_columns(**{k: pl.Series(k, v) for k, v in cols.items()})
