"""Mouse part of D3: training corpus, z_local node features and trans co-activity edges for mouse cCRE V4 (mm10).
Same formats and definitions as human (corpus.build_d0 / node_features.build / graph.build_trans); idx = mm10-cCREs.bed row.

Usage:
python -m glm.data.mouse corpus D3mouse_v1
python -m glm.data.mouse features ccre_features_mm10_v2
python -m glm.data.mouse graph functional_graph_mm10_v2 D3mouse_v1 ccre_features_mm10_v2
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from glm import paths
from glm.data.corpus import JITTER, SOFTMASK_BIT, WINDOW, pack, split_of
from glm.data.genome import Genome
from glm.data.graph import EDGE_TYPES, trans_coact_edges
from glm.data.node_features import node_feature_table

DATA = paths.DATA
BED = DATA / "raw/screen_v4_mm10/mm10-cCREs.bed"
# data/ref/mm10.fa has only chr1-19, chrX; chrY (252 cCREs) comes from a separately downloaded UCSC mm10 chrY
FASTAS = [DATA / "ref/mm10.fa", DATA / "raw/ucsc_mm10_chrY/chrY.fa"]
CHAIN = DATA / "ref/mm10ToHg38.over.chain.gz"
# Lenient cross-species liftOver: split by human position if >=10% of the element aligns (errs toward val/test to avoid leakage)
LIFT_MIN_MATCH = 0.1
SPLIT_RANK = {"train": 0, "val": 1, "test": 2}


def read_ccres() -> pl.DataFrame:
    el = pl.read_csv(BED, separator="\t", has_header=False,
                     new_columns=["chrom", "start", "end", "rdhs_id", "ccre_id", "ccre_class"]).with_row_index("idx")
    assert el["ccre_id"].is_unique().all() and el["rdhs_id"].is_unique().all()
    return el


def lift_to_hg38(el: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """liftOver element intervals to hg38 (-multiple). Returns (one row per hit: ccre_id, hg38 interval; failure-reason counts)."""
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        src, dst, unmapped = (f"{tmp}/{f}" for f in ("mm10.bed", "hg38.bed", "unmapped.bed"))
        el.select("chrom", "start", "end", "ccre_id").write_csv(src, separator="\t", include_header=False)
        subprocess.run(["liftOver", "-multiple", f"-minMatch={LIFT_MIN_MATCH}", src, str(CHAIN), dst, unmapped], check=True)
        hits = pl.read_csv(dst, separator="\t", has_header=False,
                           new_columns=["hg38_chrom", "hg38_start", "hg38_end", "ccre_id", "hit"]).drop("hit")
        reasons = [line.strip() for line in open(unmapped) if line.startswith("#")]
    assert hits["ccre_id"].n_unique() + len(reasons) == el.height
    return hits, dict(pl.Series(reasons).value_counts().sort("count", descending=True).iter_rows())


def ortholog_split(hits: pl.DataFrame) -> pl.DataFrame:
    """One row per element: hg38_n_hits, hg38 interval if unique hit (else null), split = strictest over hits (test > val > train).
    alt / random contigs map to their main chromosome; chrM / chrUn do not constrain the split."""
    main = pl.col("hg38_chrom").str.extract(r"^(chr[0-9XY]+)(?:_|$)", 1).fill_null("")
    per = hits.with_columns(r=split_of(main).replace_strict(SPLIT_RANK)).group_by("ccre_id").agg(
        pl.len().cast(pl.Int32).alias("hg38_n_hits"), pl.col("r").max(), pl.col("hg38_chrom", "hg38_start", "hg38_end").first())
    return per.select(
        "ccre_id", pl.col("r").replace_strict({v: k for k, v in SPLIT_RANK.items()}).alias("split"),
        *[pl.when(pl.col("hg38_n_hits") == 1).then(pl.col(c)).alias(c) for c in ("hg38_chrom", "hg38_start", "hg38_end")],
        "hg38_n_hits")


def write_windows(el: pl.DataFrame, fastas: list[Path], path: Path) -> np.ndarray:
    """As corpus.build_d0: write [win_start - JITTER, win_start + WINDOW + JITTER) per element, N-padded past chromosome ends.
    Each chromosome must appear in exactly one of the fastas."""
    genomes = [Genome(str(f)) for f in fastas]
    span = WINDOW + 2 * JITTER
    seq = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(el.height, span))
    for (chrom,), sub in el.group_by("chrom", maintain_order=True):
        (genome,) = [g for g in genomes if chrom in g.chrom_sizes]
        chrom_seq = genome.fetch(chrom, 0, genome.chrom_sizes[chrom])
        for i, ws in zip(sub["idx"].to_numpy(), sub["win_start"].to_numpy()):
            a = ws - JITTER
            s = chrom_seq[max(a, 0):a + span]
            seq[i] = pack("N" * max(0, -a) + s + "N" * (span - len(s) - max(0, -a)))
        print(f"  {chrom}: {sub.height}", flush=True)
    seq.flush()
    return seq


def build_corpus(name: str) -> None:
    out = DATA / "train" / name
    out.mkdir(parents=True, exist_ok=False)
    el = read_ccres()
    assert (el["end"] - el["start"]).max() <= WINDOW
    hits, reasons = lift_to_hg38(el)
    el = el.with_columns(win_start=pl.col("start") - (WINDOW - (pl.col("end") - pl.col("start"))) // 2) \
        .join(ortholog_split(hits), on="ccre_id", how="left", maintain_order="left") \
        .with_columns(pl.col("split").fill_null("train"), pl.col("hg38_n_hits").fill_null(0)) \
        .select("idx", "chrom", "start", "end", "rdhs_id", "ccre_id", "ccre_class", "win_start", "split",
                "hg38_chrom", "hg38_start", "hg38_end", "hg38_n_hits")
    assert el["idx"].to_list() == list(range(el.height))
    seq = write_windows(el, FASTAS, out / "seq.u8.npy")
    el.write_parquet(out / "elements.parquet")

    span = WINDOW + 2 * JITTER
    win = seq[:, JITTER:JITTER + WINDOW]
    sm_frac = float(((win & SOFTMASK_BIT) > 0).mean())
    n_frac = float(((win & 7) == 4).mean())
    n_hit = el["hg38_n_hits"]
    n_lift, n_multi = int((n_hit > 0).sum()), int((n_hit > 1).sum())
    n_unplaced = hits.filter(~pl.col("hg38_chrom").str.contains(r"^chr[0-9XY]+(?:_|$)"))["ccre_id"].n_unique()
    counts = dict(el.group_by("split").len().sort("split").iter_rows())
    counts_lift = dict(el.filter(n_hit > 0).group_by("split").len().sort("split").iter_rows())
    counts_multi = dict(el.filter(n_hit > 1).group_by("split").len().sort("split").iter_rows())
    (out / "README.md").write_text(
        f"# {name}: mouse corpus of D3 (mouse cCRE V4, mm10)\n\n"
        "- Source: `data/raw/screen_v4_mm10/mm10-cCREs.bed` (SCREEN cCRE V4), all elements, unfiltered; idx = bed row\n"
        f"- Window: as D0, element-centred {WINDOW} bp, win_start = start - ({WINDOW} - L)//2\n"
        f"- seq.u8.npy: ({el.height}, {span}) uint8, covering [win_start - {JITTER}, win_start + {WINDOW + JITTER}); "
        f"low 3 bits token (A0 C1 G2 T3 N4), bit {SOFTMASK_BIT} = soft-mask (UCSC mm10; `data/ref/mm10.fa` lacks chrY, "
        "chrY elements come from `data/raw/ucsc_mm10_chrY/chrY.fa`)\n"
        f"- Soft-masked fraction in 350 bp windows {sm_frac:.4f} (human D0 ~0.371), N fraction {n_frac:.2e}\n"
        f"- Human ortholog position: liftOver of element intervals (`data/ref/mm10ToHg38.over.chain.gz`, -multiple -minMatch={LIFT_MIN_MATCH}, "
        "i.e. >=10% of bases aligned; lenient threshold to avoid leakage)\n"
        f"  - lifted {n_lift}/{el.height} ({n_lift / el.height:.1%}), unique {n_lift - n_multi}, multiple {n_multi}; "
        f"failed {el.height - n_lift}, reasons: {reasons}\n"
        "  - hg38_chrom / hg38_start / hg38_end: hg38 interval (0-based half-open) if unique, null if failed or multiple; "
        "hg38_n_hits: number of hits (0 = no human ortholog)\n"
        f"  - {n_unplaced} elements have hits on chrM / chrUn (unplaceable, do not constrain the split); alt / random contigs map to the main chromosome\n"
        "- split (AGENT.md 3.1: mouse sequences follow the split of their human ortholog position): hg38 val = chr6, chr21; "
        "test = chr5, 10, 14, 18, 20, 22; rest train. Multiple hits take the strictest (test > val > train). "
        "liftOver failures (no human ortholog) go to train\n"
        f"- Elements per split: {counts}\n"
        f"  - with human ortholog: {counts_lift} (multiple: {counts_multi}); no ortholog, assigned to train: {el.height - n_lift}\n"
        f"- Built by: `python -m glm.data.mouse corpus {name}` (src/glm/data/mouse.py)\n",
        encoding="utf-8")
    print(f"[{name}] {el.height} elements -> {out}; lifted {n_lift} ({n_lift / el.height:.1%}, multi {n_multi}); "
          f"splits {counts}; lifted per split {counts_lift}; multi per split {counts_multi}; unplaced-contig {n_unplaced}; "
          f"softmask {sm_frac:.4f}; N {n_frac:.2e}; win_start min {el['win_start'].min()}; unmapped {reasons}")


def build_features(name: str) -> None:
    """As node_features.build (v2: per-biosample V4 cCRE classification), with mouse bed and biosample files (rows = mm10-cCREs.bed order)."""
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    lines = node_feature_table(read_ccres(), "mm10", out)
    (out / "README.md").write_text(
        f"# {name}: mouse cCRE node features z_local v2 (AGENT.md 3.3)\n\n"
        "- Source: ENCODE / SCREEN V4 mm10 per-biosample cCRE classification, aligned to mm10-cCREs.bed by cCRE accession; columns as human ccre_features_v2\n"
        "- Row order = mm10-cCREs.bed row order = idx of D3mouse_* elements.parquet\n" + "\n".join(lines) + "\n"
        f"- Built by: `python -m glm.data.mouse features {name}` (src/glm/data/mouse.py)\n", encoding="utf-8")
    print(f"[{name}] -> {out}")


def build_graph(name: str, corpus: str, features: str) -> None:
    """As graph.build_trans (graph.trans_coact_edges), with the mouse element table and DNase activity profiles."""
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "chrom", "win_start", "ccre_id"])
    assert el["idx"].to_list() == list(range(el.height))
    nf = pl.read_parquet(DATA / "annot" / features / "node_features.parquet", columns=["ccre_id"])
    assert nf["ccre_id"].to_list() == el["ccre_id"].to_list()
    edges, part = trans_coact_edges(el, features, out)
    edges.write_parquet(out / "edges_trans.parquet")
    msg = (f"# {name}: mouse functional graph (trans co-activity edges, AGENT.md 3.4)\n\n"
           f"- Nodes = elements of {corpus} (idx aligned to elements.parquet / {features}/node_features.parquet); directed edges focal -> partner\n"
           f"- Same method and parameters as human graph.build_trans (graph.trans_coact_edges), input = mouse DNase activity of {features}\n" + part +
           f"- edges_trans.parquet: src, dst, edge_type (= {EDGE_TYPES['trans_coact']}), weight (= cos)\n"
           "- No mouse cis edges yet (rE2G is human only); split / dedup-cluster exclusion is applied at sampling time\n"
           f"- Built by: `python -m glm.data.mouse graph {name} {corpus} {features}` (src/glm/data/mouse.py)\n")
    (out / "README.md").write_text(msg, encoding="utf-8")
    print(msg)


if __name__ == "__main__":
    {"corpus": lambda: build_corpus(sys.argv[2]),
     "features": lambda: build_features(sys.argv[2]),
     "graph": lambda: build_graph(sys.argv[2], sys.argv[3], sys.argv[4])}[sys.argv[1]]()
