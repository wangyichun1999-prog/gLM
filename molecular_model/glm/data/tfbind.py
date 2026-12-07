"""TF-binding target for the molecular head (from E119): whether each TF has a ChIP peak in the element window
(ReMap 2022 CRMs, aggregated across cell types). Training target only, never an input.

Usage: python -m glm.data.tfbind tf_remap2022_v1
"""
import json
import sys

import numpy as np
import polars as pl
import scipy.sparse as sp

from glm import paths

DATA = paths.DATA
CRM = DATA / "raw/remap2022/remap2022_crm_macs2_hg38_v1_0.bed.gz"
WINDOW = 350
MIN_CRM = 2000


def build(name: str, corpus: str = "D4_v1") -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    crm = pl.read_csv(CRM, separator="\t", has_header=False, infer_schema_length=0,
                      new_columns=["chrom", "start", "end", "tfs", "score", "strand", "summit", "summit_end", "rgb"])
    crm = crm.select("chrom", "tfs", pl.col("summit").cast(pl.Int64))
    lists = crm["tfs"].str.split(",")
    counts = lists.explode().value_counts().filter(pl.col("count") >= MIN_CRM).sort("tfs")
    tfs = counts["tfs"].to_list()
    col = {t: i for i, t in enumerate(tfs)}
    # CRM x TF indicator matrix
    flat = lists.explode()
    crm_row = np.repeat(np.arange(crm.height), lists.list.len().to_numpy())
    keep = flat.is_in(tfs).to_numpy()
    B = sp.csr_matrix((np.ones(keep.sum(), np.float32), (crm_row[keep], np.array([col[t] for t in flat.filter(pl.Series(keep)).to_list()]))),
                      shape=(crm.height, len(tfs)))
    el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "chrom", "win_start", "source"])
    assert (el["idx"].to_numpy() == np.arange(el.height)).all()
    # element x CRM indicator: CRM summit falls inside the element window
    ri, ci = [], []
    cchrom, csum = crm["chrom"].to_numpy(), crm["summit"].to_numpy()
    for c in el["chrom"].unique().to_list():
        si = np.flatnonzero(cchrom == c)
        if not len(si):
            continue
        o = np.argsort(csum[si])
        s, si = csum[si][o], si[o]
        e = np.flatnonzero(el["chrom"].to_numpy() == c)
        ws = el["win_start"].to_numpy()[e]
        lo, hi = np.searchsorted(s, ws), np.searchsorted(s, ws + WINDOW)
        n = hi - lo
        ri.append(np.repeat(e, n))
        ci.append(np.concatenate([si[a:b] for a, b in zip(lo, hi)]) if n.sum() else np.zeros(0, np.int64))
    ri, ci = np.concatenate(ri), np.concatenate(ci)
    A = sp.csr_matrix((np.ones(len(ri), np.float32), (ri, ci)), shape=(el.height, crm.height))
    rows = np.flatnonzero(np.diff(A.indptr) > 0).astype(np.uint32)
    Y = (A[rows] @ B)
    Y.data[:] = 1
    y = np.zeros((len(rows), len(tfs)), np.uint8)
    for k in range(0, len(rows), 200_000):
        y[k:k + 200_000] = (Y[k:k + 200_000].toarray() > 0)
    nz = y.sum(1) > 0  # elements with summits but all TFs filtered out are treated as all-zero (not stored)
    rows, y = rows[nz], y[nz]
    np.save(out / "rows.u32.npy", rows)
    np.save(out / "y.u8.npy", y)
    pl.DataFrame({"col": np.arange(len(tfs)), "tf": tfs, "n_crm": counts["count"].to_numpy()}).write_csv(out / "samples.tsv", separator="\t")
    (out / "meta.json").write_text(json.dumps({"kind": "binary", "file": "y.u8.npy", "active": 0.5, "readout": "mol_tf_active_dlogit", "modality": "tf"}))
    n_ccre = int((el["source"] == "ccre").sum())
    is_ccre = rows < n_ccre
    prev = y.sum(0, dtype=np.float64) / el.height  # positive rate over all elements (zero rows count as 0)
    pc = np.clip(prev, 1e-6, 1 - 1e-6)
    h = float(np.mean(-(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))))
    lines = [f"- CRMs {crm.height:,}; TFs {len(tfs)} (genome-wide >= {MIN_CRM:,} CRMs; ReMap 2022 total {lists.explode().n_unique()})",
             f"- elements with >= 1 positive TF: {len(rows):,} / {el.height:,} (cCRE {is_ccre.sum():,} / {n_ccre:,}, conserved windows {(~is_ccre).sum():,})",
             f"- positive TFs per nonzero element: median {int(np.median(y.sum(1)))}, mean {y.sum(1).mean():.1f}",
             f"- positive rate over all elements: TF mean {prev.mean():.4f} (median {np.median(prev):.4f}, max {prev.max():.3f}); "
             f"baseline BCE predicting the positive rate (mean over TFs) {h:.4f}"]
    print("\n".join(lines), flush=True)
    (out / "README.md").write_text(
        f"# {name}: TF-binding target for the molecular head (ReMap 2022 CRM, per-TF peak in the element 350 bp window)\n\n- Definition in src/glm/data/tfbind.py; corpus {corpus}\n"
        + "\n".join(lines) + f"\n- Built with: `python -m glm.data.tfbind {name}`\n", encoding="utf-8")
    print(f"[{name}] -> {out}")


if __name__ == "__main__":
    build(sys.argv[1])
