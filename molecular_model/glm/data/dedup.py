"""Deduplication: near-duplicate clustering of 350 bp windows, giving sampling weights of 1/sqrt(cluster size) (AGENT.md 3.2).

Method: the forward strand and reverse complement of each window are each one sequence (MMseqs2 linclust has no strand-direction option),
`mmseqs easy-linclust --min-seq-id 0.9 -c 0.8 --cov-mode 0`; elements within the same linclust cluster are connected by edges,
then connected components are taken as element-level clusters (so exact duplicates, reverse-complement duplicates and near-duplicates are all merged).
Clusters are also used to exclude partners in the same cluster as the focal when sampling the functional graph (to prevent a copy shortcut).

Several corpora can be clustered together (D3: human D0_v1 + mouse D3mouse_v1; cross-species near-duplicates enter the same cluster, and cluster_size sums both species).
Output data/train/<name>/: clusters.parquet when there is one corpus; with several corpora, one subdirectory per corpus <corpus>/clusters.parquet
(idx = index within that corpus, cluster (global id), cluster_size, weight = 1/sqrt(cluster_size)); and README.md.
The sequences themselves are not copied; data/train/<corpus>/seq.u8.npy is still used.
Usage (large machine): python -m glm.data.dedup D1_v1 /local$OUT_DIR 128 [corpus ..., default D0_v1]
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from glm import paths
from glm.data.corpus import JITTER, WINDOW

DATA = paths.DATA
MIN_SEQ_ID, COV = 0.9, 0.8
DECODE = np.frombuffer(b"ACGTN", dtype=np.uint8)
RC = np.frombuffer(b"TGCAN", dtype=np.uint8)


def write_fasta(path: Path, seqs: list[np.ndarray]) -> None:
    """Sequence name = global index (concatenated in corpus order) + f/r (forward / reverse complement)."""
    off = 0
    with open(path, "wb") as f:
        for seq in seqs:
            for i in range(0, len(seq), 100_000):
                tok = (np.asarray(seq[i:i + 100_000, JITTER:JITTER + WINDOW]) & 7)
                fwd, rev = DECODE[tok], RC[tok][:, ::-1]
                for k in range(len(tok)):
                    f.write(b">%df\n%s\n>%dr\n%s\n" % (off + i + k, fwd[k].tobytes(), off + i + k, rev[k].tobytes()))
            off += len(seq)


def build(name: str, tmp: str, threads: int, bases: list[str]) -> None:
    out = DATA / "train" / name
    out.mkdir(parents=True, exist_ok=False)
    seqs = [np.load(DATA / "train" / b / "seq.u8.npy", mmap_mode="r") for b in bases]
    sizes_in = [len(x) for x in seqs]
    off = np.concatenate([[0], np.cumsum(sizes_in)])
    n = int(off[-1])
    work = Path(tmp)
    work.mkdir(parents=True, exist_ok=True)
    fa = work / "windows.fa"
    write_fasta(fa, seqs)
    print("fasta written", flush=True)
    subprocess.run(["mmseqs", "easy-linclust", str(fa), str(work / "clu"), str(work / "mmtmp"),
                    "--min-seq-id", str(MIN_SEQ_ID), "-c", str(COV), "--cov-mode", "0", "--threads", str(threads)], check=True)
    pairs = pl.read_csv(work / "clu_cluster.tsv", separator="\t", has_header=False, new_columns=["rep", "member"])
    rep = pairs["rep"].str.slice(0, pairs["rep"].str.len_chars() - 1).cast(pl.Int64).to_numpy()
    mem = pairs["member"].str.slice(0, pairs["member"].str.len_chars() - 1).cast(pl.Int64).to_numpy()
    g = coo_matrix((np.ones(len(rep), dtype=np.int8), (rep, mem)), shape=(n, n))
    n_comp, comp = connected_components(g, directed=False)
    sizes = np.bincount(comp)
    size = sizes[comp]
    lines = [f"# {name}: deduplication (corpora: {' + '.join(bases)})", "",
             f"- MMseqs2 easy-linclust (--min-seq-id {MIN_SEQ_ID} -c {COV} --cov-mode 0), forward strand and reverse complement as one sequence each,"
             "elements in the same linclust cluster are connected by edges and connected components are taken",
             f"- Elements {n:,}, clusters {n_comp:,}; singleton clusters {int((sizes == 1).sum()):,};"
             f"elements covered by clusters of size >= 2: {int(sizes[sizes > 1].sum()):,}; largest cluster {int(sizes.max()):,}"]
    if len(bases) > 1:
        corpus_of = np.repeat(np.arange(len(bases)), sizes_in)
        n_corpus = pl.DataFrame({"c": comp, "k": corpus_of}).group_by("c").agg(pl.col("k").n_unique())
        cross = n_corpus.filter(pl.col("k") > 1)
        in_cross = np.isin(comp, cross["c"].to_numpy())
        lines.append(f"- Cross-corpus clusters: {cross.height:,}, involving elements " +
                     ", ".join(f"{b} {int(in_cross[off[j]:off[j + 1]].sum()):,}" for j, b in enumerate(bases)))
    for j, b in enumerate(bases):
        sl = slice(off[j], off[j + 1])
        clusters = pl.DataFrame({"idx": np.arange(sizes_in[j]), "cluster": comp[sl], "cluster_size": size[sl],
                                 "weight": (1 / np.sqrt(size[sl])).astype(np.float32)})
        d = out if len(bases) == 1 else out / b
        d.mkdir(exist_ok=True)
        clusters.write_parquet(d / "clusters.parquet")
        el = pl.read_parquet(DATA / "train" / b / "elements.parquet", columns=["idx", "split"])
        cross_split = clusters.join(el, on="idx").group_by("cluster").agg(pl.col("split").n_unique().alias("k")).filter(pl.col("k") > 1).height
        lines.append(f"- {b}: elements {sizes_in[j]:,}, of which in clusters of size >= 2: {int((size[sl] > 1).sum()):,};"
                     f"clusters spanning train/val/test within this corpus {cross_split:,} (split is still by chromosome, not adjusted by clustering);"
                     f"output {d.relative_to(DATA / 'train')}/clusters.parquet")
    lines += ["- Training sampling weight weight = 1/sqrt(cluster_size); when sampling the functional graph, partners in the same cluster as the focal are excluded",
              f"- Sequences: {', '.join(f'data/train/{b}/seq.u8.npy' for b in bases)} (not copied)",
              f"- Generated by: `python -m glm.data.dedup {name} <tmp> <threads> {' '.join(bases)}` (src/glm/data/dedup.py)", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[{name}] {n_comp} clusters, max size {sizes.max()} -> {out}")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:] or ["D0_v1"])
