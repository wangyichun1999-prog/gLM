"""Per-base gene-structure track (E080+): transcript region type x strand, used as a token-level conditioning input.

Source: GENCODE v48 Ensembl_canonical transcripts. Classes (uint8): 0 intergenic; odd/even pairs for +/- strand: 1/2 intron, 3/4 5'UTR,
5/6 CDS, 7/8 3'UTR, 9/10 lncRNA exon, 11/12 small-RNA exon, 13/14 other exon; 15 = masked. Overlap priority: CDS > 5'UTR > 3'UTR >
small-RNA exon > lncRNA exon > other exon > intron > intergenic. Reverse complement flips order and swaps +/- classes (flip_strand).
Output: data/annot/<name>/<chrom>.u8.npy + README.md. Usage: python -m glm.data.tx_track build tx_track_v1
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl
from glm import paths

DATA = paths.DATA
GTF = DATA / "ref/gencode.v48.annotation.gtf.gz"
N_TX = 16
TX_MASK = 15
SMALL = {"snRNA", "snoRNA", "scaRNA", "miRNA", "misc_RNA", "ribozyme", "rRNA", "Mt_rRNA", "Mt_tRNA", "vault_RNA", "sRNA", "scRNA"}
_FLIP = np.arange(N_TX, dtype=np.uint8)
_FLIP[1:15] = np.array([2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13], dtype=np.uint8)
CHROMS = [f"chr{c}" for c in list(range(1, 23)) + ["X", "Y"]]


def flip_strand(t: np.ndarray) -> np.ndarray:
    """Reverse-complement view: reverse order and swap strand classes."""
    return _FLIP[t[..., ::-1]]


def _gtf() -> pl.DataFrame:
    g = pl.read_csv(GTF, separator="\t", comment_prefix="#", has_header=False, quote_char=None,
                    new_columns=["chrom", "src", "feat", "start", "end", "score", "strand", "frame", "attr"])
    g = g.filter(pl.col("attr").str.contains("Ensembl_canonical") & pl.col("feat").is_in(["transcript", "exon", "UTR", "CDS"]))
    return g.with_columns(tx=pl.col("attr").str.extract(r'transcript_id "([^"]+)"'),
                          ttype=pl.col("attr").str.extract(r'transcript_type "([^"]+)"')).drop("attr", "src", "score", "frame")


def build(name: str) -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=True)
    g = _gtf()
    cds = g.filter(pl.col("feat") == "CDS").group_by("tx").agg(cds_lo=pl.col("start").min(), cds_hi=pl.col("end").max())
    g = g.join(cds, on="tx", how="left")
    s = (pl.col("strand") == "+")
    plus = pl.when(s).then(0).otherwise(1)  # + strand -> odd classes, - strand -> even classes
    layers = [  # (filter, base class), applied from lowest to highest priority
        (pl.col("feat") == "transcript", 1),
        ((pl.col("feat") == "exon") & ~pl.col("ttype").is_in(list(SMALL | {"lncRNA", "protein_coding"})), 13),
        ((pl.col("feat") == "exon") & (pl.col("ttype") == "lncRNA"), 9),
        ((pl.col("feat") == "exon") & pl.col("ttype").is_in(list(SMALL)), 11),
        ((pl.col("feat") == "UTR") & ((s & (pl.col("start") > pl.col("cds_hi"))) | (~s & (pl.col("end") < pl.col("cds_lo")))), 7),
        ((pl.col("feat") == "UTR") & ((s & (pl.col("end") < pl.col("cds_lo"))) | (~s & (pl.col("start") > pl.col("cds_hi")))), 3),
        (pl.col("feat") == "CDS", 5),
    ]
    import pyfaidx
    fa = pyfaidx.Fasta(str(DATA / "ref/hg38.fa"))
    stats = []
    for chrom in CHROMS:
        n = len(fa[chrom])
        arr = np.zeros(n, np.uint8)
        gc = g.filter(pl.col("chrom") == chrom)
        for cond, base in layers:
            f = gc.filter(cond).with_columns(cat=base + plus)
            for a, b, c in zip(f["start"].to_numpy(), f["end"].to_numpy(), f["cat"].to_numpy()):
                arr[a - 1:b] = c  # GTF 1-based closed interval
        np.save(out / f"{chrom}.u8.npy", arr)
        stats.append(np.bincount(arr, minlength=N_TX))
        print(chrom, n, flush=True)
    tot = np.sum(stats, 0)
    names = ["intergenic", "intron+", "intron-", "5'UTR+", "5'UTR-", "CDS+", "CDS-", "3'UTR+", "3'UTR-", "lncRNA exon+", "lncRNA exon-",
             "small RNA exon+", "small RNA exon-", "other exon+", "other exon-", "mask"]
    rows = "\n".join(f"| {k} | {nm} | {int(c):,} | {c / tot.sum():.4f} |" for k, (nm, c) in enumerate(zip(names, tot)) if k < 15)
    (out / "README.md").write_text(f"""# {name}: per-base gene-structure track (GENCODE v48 Ensembl_canonical)

- Built with: `python -m glm.data.tx_track build {name}` (src/glm/data/tx_track.py; class definitions and priority in the module docstring)
- One `<chrom>.u8.npy` per chromosome (same length as hg38, 0-based index); chr1-22, X, Y.

| class | meaning | bases | fraction |
|---|---|---|---|
{rows}
""")


class TxTrack:
    """Read build output. window(chrom, start, length, rc): classes of 0-based [start, start + length), 0-padded off-chromosome; rc gives the reverse-complement view."""

    def __init__(self, name: str):
        self.dir = DATA / "annot" / name
        self.arr = {c: np.load(self.dir / f"{c}.u8.npy", mmap_mode="r") for c in CHROMS}

    def window(self, chrom: str, start: int, length: int, rc: bool = False) -> np.ndarray:
        a = self.arr.get(chrom)
        out = np.zeros(length, np.uint8)
        if a is not None:
            lo, hi = max(start, 0), min(start + length, len(a))
            if hi > lo:
                out[lo - start:hi - start] = a[lo:hi]
        return flip_strand(out) if rc else out


if __name__ == "__main__":
    assert sys.argv[1] == "build"
    build(sys.argv[2])
