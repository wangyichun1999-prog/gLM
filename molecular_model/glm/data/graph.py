"""Functional link graph ("functional MSA"): nodes = cCREs, directed edges focal -> partner. Edge types: cis_ep (rE2G enhancer <-> promoter),
cis_ee (enhancers sharing a target gene), trans_coact (kNN on TF-IDF + TruncatedSVD of DNase activity profiles). Partners overlapping
the focal window are dropped. Usage: python -m glm.data.graph cis NAME; python -m glm.data.graph trans NAME FEATURES
"""
import gzip
import os
import re
import sys
from pathlib import Path

import faiss
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from glm import paths
from glm.data.corpus import WINDOW

DATA = paths.DATA
RE2G = DATA / "raw/screen_v4_hg38/V4-hg38.Gene-Links.Computational-Methods.rE2G.txt.gz"
GENCODE = Path(os.environ.get("GENCODE_GTF", "gencode.v48.annotation.gtf.gz"))
EDGE_TYPES = {"trans_coact": 0, "cis_ep": 1, "cis_ee": 2}
PROM_WIN, MIN_BIOS, TOP_EE = 500, 2, 20
MIN_ACTIVE_BIOS, N_PC, K_TRANS, MIN_COS = 2, 64, 16, 0.5


def load_elements() -> pl.DataFrame:
    el = pl.read_parquet(DATA / "train/D0_v1/elements.parquet", columns=["idx", "chrom", "start", "end", "ccre_id", "ccre_class", "win_start"])
    assert el["idx"].to_list() == list(range(el.height))
    return el


def drop_overlapping(edges: pl.DataFrame, el: pl.DataFrame) -> pl.DataFrame:
    pos = el.select("idx", "chrom", "win_start")
    e = edges.join(pos.rename({"idx": "src", "chrom": "c1", "win_start": "w1"}), on="src") \
        .join(pos.rename({"idx": "dst", "chrom": "c2", "win_start": "w2"}), on="dst")
    keep = (pl.col("c1") != pl.col("c2")) | ((pl.col("w1") - pl.col("w2")).abs() >= WINDOW)
    return e.filter(keep & (pl.col("src") != pl.col("dst"))).select(edges.columns)


def gene_tss() -> pl.DataFrame:
    rows = []
    pat = re.compile(r'gene_id "(ENSG\d+)')
    with gzip.open(GENCODE, "rt") as f:
        for line in f:
            if line[0] == "#":
                continue
            c = line.split("\t", 9)
            if c[2] != "transcript":
                continue
            tss = int(c[3]) if c[6] == "+" else int(c[4])
            rows.append((pat.search(c[8]).group(1), c[0], tss))
    return pl.DataFrame(rows, schema={"gene_id": pl.String, "chrom": pl.String, "tss": pl.Int64}, orient="row").unique()


def promoters(el: pl.DataFrame) -> pl.DataFrame:
    """gene_id -> promoter cCRE idx (PLS within PROM_WIN of some TSS)."""
    pls = el.filter(pl.col("ccre_class") == "PLS").select("idx", "chrom", "start", "end").sort("chrom", "start")
    tss = gene_tss().sort("chrom", "tss")
    j = tss.join_asof(pls.with_columns(pl.col("start").alias("tss_key")), left_on="tss", right_on="tss_key",
                      by="chrom", strategy="nearest")
    # nearest matches by start, then confirm with interval distance
    dist = pl.max_horizontal(pl.col("start") - pl.col("tss"), pl.col("tss") - pl.col("end"), pl.lit(0))
    return j.filter(dist <= PROM_WIN).select("gene_id", pl.col("idx").alias("prom")).unique()


def build_cis(name: str) -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=True)
    el = load_elements()
    links = pl.read_csv(RE2G, separator="\t", has_header=False, columns=[0, 1, 7], infer_schema=False)
    links = links.rename(dict(zip(links.columns, ["ccre_id", "gene_id", "biosample"])))
    n_rows = links.height
    links = links.group_by("ccre_id", "gene_id").agg(pl.col("biosample").n_unique().alias("n_bios")) \
        .filter(pl.col("n_bios") >= MIN_BIOS) \
        .join(el.select("idx", "ccre_id"), on="ccre_id", how="inner")
    prom = promoters(el)
    ep = links.join(prom, on="gene_id", how="inner").filter(pl.col("idx") != pl.col("prom"))
    ep = ep.group_by("idx", "prom").agg(pl.col("n_bios").max())
    e_ep = pl.concat([ep.select(pl.col("idx").alias("src"), pl.col("prom").alias("dst"), "n_bios"),
                      ep.select(pl.col("prom").alias("src"), pl.col("idx").alias("dst"), "n_bios")])
    top = links.sort("n_bios", descending=True).group_by("gene_id").head(TOP_EE)
    ee = top.join(top, on="gene_id", suffix="_b").filter(pl.col("idx") != pl.col("idx_b")) \
        .group_by("idx", "idx_b").agg(pl.min_horizontal("n_bios", "n_bios_b").max().alias("n_bios"))
    edges = pl.concat([
        e_ep.select("src", "dst", pl.lit(EDGE_TYPES["cis_ep"], pl.Int8).alias("edge_type"), pl.col("n_bios").cast(pl.Float32).alias("weight")),
        ee.select(pl.col("idx").alias("src"), pl.col("idx_b").alias("dst"), pl.lit(EDGE_TYPES["cis_ee"], pl.Int8).alias("edge_type"),
                  pl.col("n_bios").cast(pl.Float32).alias("weight")),
    ]).unique(["src", "dst", "edge_type"])
    edges = drop_overlapping(edges, el).sort("src", "edge_type", "dst")
    edges.write_parquet(out / "edges_cis.parquet")
    stats = edges.group_by("edge_type").agg(pl.len(), pl.col("src").n_unique().alias("n_src")).sort("edge_type")
    msg = (f"## cis edges (rE2G)\n- rE2G raw rows {n_rows:,}; (cCRE, gene) links with n_bios >= {MIN_BIOS} and cCRE in V4: {links.height:,}\n"
           f"- genes with a promoter node: {prom['gene_id'].n_unique():,} (PLS within {PROM_WIN} bp of TSS, GENCODE v48)\n"
           + "\n".join(f"- edge_type {t}: {n:,} edges, {s:,} focals" for t, n, s in stats.iter_rows()) + "\n")
    (out / "README_cis.md").write_text(msg, encoding="utf-8")
    print(msg)


def trans_coact_edges(el: pl.DataFrame, features: str, out: Path) -> tuple[pl.DataFrame, str]:
    """el: idx, chrom, win_start (aligned with node_features rows of features). Returns (edges, README section); embedding saved to out."""
    nf = pl.read_parquet(DATA / "annot" / features / "node_features.parquet", columns=["idx", "ccre_id", "dnase_nhigh"])
    assert nf["idx"].to_list() == el["idx"].to_list()
    act = np.load(DATA / "annot" / features / "act_dnase.u8.npy", mmap_mode="r")
    assert act.shape[0] == el.height
    active = np.flatnonzero(nf["dnase_nhigh"].to_numpy() >= MIN_ACTIVE_BIOS)
    x = csr_matrix(np.asarray(act[active], dtype=np.float32))
    df = np.asarray(x.sum(0)).ravel()
    x = normalize(x.multiply(np.log(len(active) / (1 + df))[None, :]).tocsr())
    rng = np.random.default_rng(0)
    svd = TruncatedSVD(N_PC, algorithm="randomized", random_state=0).fit(x[rng.choice(len(active), min(500_000, len(active)), replace=False)])
    y = svd.transform(x).astype(np.float32)
    del x
    np.save(out / "trans_svd.npy", y)
    np.save(out / "trans_active_idx.npy", active)
    faiss.normalize_L2(y)
    quantizer = faiss.IndexFlatIP(N_PC)  # must keep a Python reference, else it is garbage-collected and segfaults
    index = faiss.IndexIVFFlat(quantizer, N_PC, 4096, faiss.METRIC_INNER_PRODUCT)
    index.train(y[rng.choice(len(y), 200_000, replace=False)])
    index.add(y)
    index.nprobe = 32
    # query extra neighbors so ~K_TRANS remain after dropping self and overlapping windows
    sim, nb = index.search(y, K_TRANS + 8)
    src = np.repeat(active, nb.shape[1])
    dst = active[nb.ravel().clip(min=0)]
    ok = (nb.ravel() >= 0) & (sim.ravel() >= MIN_COS)
    edges = pl.DataFrame({"src": src[ok], "dst": dst[ok], "edge_type": np.full(ok.sum(), EDGE_TYPES["trans_coact"], np.int8),
                          "weight": sim.ravel()[ok].astype(np.float32)})
    edges = drop_overlapping(edges, el).sort("src", pl.col("weight"), descending=[False, True]).group_by("src", maintain_order=True).head(K_TRANS)
    deg = edges.group_by("src").len()["len"]
    msg = (f"## trans co-activity edges (DNase activity profiles of {features})\n"
           f"- active elements (DNase-high in >= {MIN_ACTIVE_BIOS} biosamples): {len(active):,} / {el.height:,}; DNase biosamples {act.shape[1]}\n"
           f"- TF-IDF + TruncatedSVD {N_PC} dims (explained variance {svd.explained_variance_ratio_.sum():.3f}), "
           f"faiss IVF cosine kNN (nlist 4096, nprobe 32), at most {K_TRANS} per focal, cos >= {MIN_COS}; partners overlapping the focal window dropped\n"
           f"- edges {edges.height:,}; focals with edges {deg.len():,}; median edges per focal {int(deg.median())}\n")
    return edges, msg


def build_trans(name: str, features: str) -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=True)
    edges, msg = trans_coact_edges(load_elements(), features, out)
    edges.write_parquet(out / "edges_trans.parquet")
    (out / "README_trans.md").write_text(msg, encoding="utf-8")
    print(msg)


if __name__ == "__main__":
    {"cis": lambda: build_cis(sys.argv[2]), "trans": lambda: build_trans(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
