"""z_local: element-level, cross-biosample aggregated functional-state features for each cCRE (V4) (AGENT.md 3.3).

v2 (from 2026-11-18): input is the ENCODE / SCREEN V4 per-biosample cCRE classification (data/raw/screen_v4_biosample_ccres/<assembly>,
helper/download/J12), aligned by cCRE accession. The v1 SCREEN Z-score matrix had misaligned row IDs (see helper/README.md);
v1 tables (ccre_features_v1 / ccre_features_mm10_v1) are kept only to evaluate old checkpoints trained on them.

Column 10 of each biosample file is that biosample's classification (Low-DNase / DNase-high classes, or High-H3K4me3 / High-H3K27ac / High-CTCF).
"High": dnase = DNase-high classes; h3k4me3 = PLS, CA-H3K4me3, High-H3K4me3; h3k27ac = pELS, dELS, High-H3K27ac; ctcf = CA-CTCF, High-CTCF.
An assay is "available" in a biosample if at least one element is high for it there (Low-DNase also counts as available for DNase).
Output data/annot/<name>/: node_features.parquet (per assay a: a_nhigh, a_navail, a_frac = a_nhigh / a_navail),
act_dnase.u8.npy (n_cCRE x n_DNase_biosample, 0/1 DNase-high) + biosamples_dnase.tsv for the trans co-activity graph,
and README.md (with a consistency check against the cCRE class definitions).

Usage: python -m glm.data.node_features ccre_features_v2 (mouse: python -m glm.data.mouse features ccre_features_mm10_v2)
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from glm import paths

DATA = paths.DATA
BIOSAMPLE_DIR = DATA / "raw/screen_v4_biosample_ccres"
CCRE_CLASSES = ["PLS", "pELS", "dELS", "CA-H3K4me3", "CA-CTCF", "CA-TF", "CA", "TF"]
ASSAYS = ("dnase", "h3k4me3", "h3k27ac", "ctcf")
DNASE_HIGH = {"CA-only", "CA-H3K4me3", "CA-CTCF", "CA-TF", "PLS", "pELS", "dELS"}
MARK_HIGH = {"h3k4me3": {"PLS", "CA-H3K4me3", "High-H3K4me3"}, "h3k27ac": {"pELS", "dELS", "High-H3K27ac"},
             "ctcf": {"CA-CTCF", "High-CTCF"}}
KNOWN = DNASE_HIGH | {"Low-DNase", "Unclassified", "High-H3K4me3", "High-H3K27ac", "High-CTCF"}
BIT = {"dnase": 1, "h3k4me3": 2, "h3k27ac": 4, "ctcf": 8}
DNASE_MEASURED = 16  # element has a DNase classification in this biosample (incl. Low-DNase)
# Alignment check: (class, assay, control class, min diff): the fraction "high in at least one biosample" must exceed the control class by min diff.
# Cannot require ~1: biosample classes only flag other marks when DNase is also high. Misaligned (v1) tables give equal fractions (diff ~0).
# Thresholds set on a 332-biosample subset (diffs only grow with all biosamples):
# PLS/h3k4me3 0.87 vs CA 0.00; dELS/h3k27ac 0.65 vs 0.00; CA-CTCF/ctcf 0.24 vs 0.00; CA-H3K4me3/h3k4me3 0.26 vs 0.00; PLS/dnase 0.94 vs TF 0.00.
CLASS_CHECKS = [("PLS", "h3k4me3", "CA", 0.5), ("CA-H3K4me3", "h3k4me3", "CA", 0.15), ("pELS", "h3k27ac", "CA", 0.5),
                ("dELS", "h3k27ac", "CA", 0.3), ("CA-CTCF", "ctcf", "CA", 0.15), ("PLS", "dnase", "TF", 0.5)]


def _label_bits(label: str) -> int:
    toks = set(label.split(","))
    assert toks <= KNOWN, f"unknown classification {label}"
    b = BIT["dnase"] if toks & DNASE_HIGH else 0
    for a, s in MARK_HIGH.items():
        b |= BIT[a] if toks & s else 0
    b |= DNASE_MEASURED if toks & (DNASE_HIGH | {"Low-DNase"}) else 0
    return b


def _read_biosample(path: Path) -> tuple[np.ndarray, np.ndarray]:
    t = pl.read_csv(path, separator="\t", has_header=False, columns=[3, 9])
    t.columns = ["acc", "lab"]
    lut = {lab: _label_bits(lab) for lab in t["lab"].unique().to_list()}
    return t["acc"].to_numpy(), t["lab"].replace_strict(lut, return_dtype=pl.UInt8).to_numpy()


def biosample_bits(assembly: str, ccre_ids: np.ndarray, threads: int = 16) -> tuple[np.ndarray, pl.DataFrame]:
    """-> (bits (n_cCRE, n_biosample) uint8, rows in ccre_ids order; manifest (without agnostic)). All files must share the same accession order."""
    d = BIOSAMPLE_DIR / assembly
    man = pl.read_csv(d / "manifest.tsv", separator="\t").filter(pl.col("biosample") != "agnostic")
    acc0, _ = _read_biosample(d / f"{man['file'][0]}.bed.gz")
    pos = pl.DataFrame({"acc": acc0}).with_row_index("p").join(pl.DataFrame({"acc": ccre_ids}).with_row_index("q"), on="acc", how="inner")
    assert pos.height == len(ccre_ids) == len(acc0), f"cCRE sets differ between biosample files and element table: {pos.height} / {len(ccre_ids)} / {len(acc0)}"
    order = pos.sort("q")["p"].to_numpy()  # file row of element q
    bits = np.empty((len(ccre_ids), man.height), np.uint8)

    def one(j_f):
        j, f = j_f
        acc, b = _read_biosample(d / f"{f}.bed.gz")
        assert len(acc) == len(acc0) and acc[0] == acc0[0] and acc[-1] == acc0[-1] and (acc[::9973] == acc0[::9973]).all(), f
        bits[:, j] = b[order]
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, enumerate(man["file"].to_list())))
    return bits, man


def node_feature_table(el: pl.DataFrame, assembly: str, out: Path) -> list[str]:
    """el: idx, chrom, start, end, rdhs_id, ccre_id, ccre_class (idx = 0..n-1). Writes node_features.parquet, act_dnase.u8.npy,
    biosamples_dnase.tsv; returns README lines. Raises if the class consistency check fails."""
    assert el["idx"].to_list() == list(range(el.height))
    assert set(el["ccre_class"].unique()) == set(CCRE_CLASSES)
    bits, man = biosample_bits(assembly, el["ccre_id"].to_numpy())
    feats = el.with_columns(log_len=(pl.col("end") - pl.col("start")).cast(pl.Float32).log())
    lines = [f"- Input: `data/raw/screen_v4_biosample_ccres/{assembly}`, {man.height} biosamples (without agnostic)"]
    for a in ASSAYS:
        avail = ((bits & (DNASE_MEASURED if a == "dnase" else BIT[a])) > 0).any(0)
        nhigh = ((bits[:, avail] & BIT[a]) > 0).sum(1).astype(np.int32)
        feats = feats.with_columns(pl.Series(f"{a}_nhigh", nhigh), pl.lit(int(avail.sum()), pl.Int32).alias(f"{a}_navail"),
                                   pl.Series(f"{a}_frac", (nhigh / max(int(avail.sum()), 1)).astype(np.float32)))
        lines.append(f"- {a}: {int(avail.sum())} available biosamples; fraction of elements high in at least one biosample {(nhigh > 0).mean():.3f}; "
                     f"median nhigh {int(np.median(nhigh))}")
        if a == "dnase":
            np.save(out / "act_dnase.u8.npy", ((bits[:, avail] & BIT["dnase"]) > 0).astype(np.uint8))
            man.filter(pl.Series(avail)).write_csv(out / "biosamples_dnase.tsv", separator="\t")
    del bits
    lines.append("- Consistency with cCRE class definitions (fraction high in at least one biosample: class vs control class; diff must be >= threshold):")
    rate = lambda c, a: float(feats.filter(pl.col("ccre_class") == c).select((pl.col(f"{a}_nhigh") > 0).mean()).item())  # noqa: E731
    bad = []
    for cls, a, ref, dmin in CLASS_CHECKS:
        v, r = rate(cls, a), rate(ref, a)
        lines.append(f"  - {a}: {cls} {v:.3f} vs {ref} {r:.3f} (threshold +{dmin})")
        if v - r < dmin:
            bad.append(f"{cls}/{a}={v:.3f} vs {ref} {r:.3f}")
    print("\n".join(lines), flush=True)
    assert not bad, f"node features inconsistent with cCRE class definitions: {bad}"
    feats.write_parquet(out / "node_features.parquet")
    return lines


def build(name: str) -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    el = pl.read_csv(DATA / "raw/screen_v4_hg38/GRCh38-cCREs.bed", separator="\t", has_header=False,
                     new_columns=["chrom", "start", "end", "rdhs_id", "ccre_id", "ccre_class"]).with_row_index("idx")
    lines = node_feature_table(el, "GRCh38", out)
    (out / "README.md").write_text(
        f"# {name}: cCRE node features z_local v2 (AGENT.md 3.3)\n\n"
        "- Source: ENCODE / SCREEN V4 per-biosample cCRE classification, aligned to GRCh38-cCREs.bed by cCRE accession (definitions in src/glm/data/node_features.py)\n"
        "- Row order = GRCh38-cCREs.bed row order = idx of D0 elements.parquet\n" + "\n".join(lines) + "\n"
        "- act_dnase.u8.npy: cCRE x DNase biosample 0/1 (DNase high), columns in biosamples_dnase.tsv, used to build the trans co-activity graph\n"
        f"- Generated by: `python -m glm.data.node_features {name}` (src/glm/data/node_features.py)\n", encoding="utf-8")
    print(f"[{name}] -> {out}")


if __name__ == "__main__":
    build(sys.argv[1])


# ---------------- Model input: node_features.parquet -> (N, F) feature matrix + (N, G) group-present mask ----------------
FEATURE_GROUPS = {"dnase": 2, "h3k4me3": 2, "h3k27ac": 2, "ctcf": 2, "class": len(CCRE_CLASSES), "len": 1}  # group name -> dim
N_FEATURES = sum(FEATURE_GROUPS.values())


def feature_groups(profile_dim: int = 0) -> dict[str, int]:
    """Model feature groups; if profile_dim > 0, a profile group (cross-biosample DNase activity-profile embedding, see feature_matrix) is appended."""
    return {**FEATURE_GROUPS, "profile": profile_dim} if profile_dim else dict(FEATURE_GROUPS)
LOG_LEN_CENTER = 5.5  # log(245); cCRE length 150-350 bp


def feature_matrix(name: str, profile: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return x (N, F) float32 and present (N, G) bool, rows = cCRE idx; missing groups get x = 0, present = False.
    Per assay: v2 = [frac, log1p(nhigh) / log1p(navail)]; v1 (misaligned, old checkpoints only) = [max Z clipped to [-5, 15] / 5, frac]; plus class one-hot and log_len - LOG_LEN_CENTER.
    profile = {graph, dim} (optional, E022+): row-normalized trans-graph TF-IDF + SVD activity embedding times sqrt(dim); missing for inactive rows or graph None."""
    f = pl.read_parquet(DATA / "annot" / name / "node_features.parquet")
    assert f["idx"].to_list() == list(range(f.height))
    v2 = "dnase_nhigh" in f.columns
    cols, present = [], []
    for a in ("dnase", "h3k4me3", "h3k27ac", "ctcf"):
        if v2:
            nh, fr = f[f"{a}_nhigh"].to_numpy().astype(np.float32), f[f"{a}_frac"].to_numpy().astype(np.float32)
            nav = f[f"{a}_navail"].to_numpy().astype(np.float32)
            ok = ~np.isnan(nh)
            cols += [np.where(ok, fr, 0), np.where(ok, np.log1p(np.nan_to_num(nh)) / np.log1p(np.nan_to_num(nav, nan=1.0)), 0)]
        else:
            mx, fr = f[f"{a}_max"].to_numpy().astype(np.float32), f[f"{a}_frac"].to_numpy().astype(np.float32)
            ok = ~np.isnan(mx)
            cols += [np.where(ok, np.clip(mx, -5, 15) / 5, 0), np.where(ok, fr, 0)]
        present.append(ok)
    # non-cCRE rows (D4 conserved windows, glm.data.conserved) have null class and log_len: mark these groups missing too
    cls = f["ccre_class"].to_numpy()
    cols += [(cls == c).astype(np.float32) for c in CCRE_CLASSES]
    present.append(f["ccre_class"].is_not_null().to_numpy())
    log_len = f["log_len"].to_numpy().astype(np.float32)
    cols.append(np.nan_to_num(log_len - LOG_LEN_CENTER, nan=0.0))
    present.append(~np.isnan(log_len))
    x = np.stack(cols, axis=1).astype(np.float32)
    assert x.shape[1] == N_FEATURES
    pres = np.stack(present, axis=1)
    if profile:
        emb, ok = np.zeros((len(x), profile["dim"]), np.float32), np.zeros(len(x), bool)
        if profile["graph"]:
            svd = np.load(DATA / "annot" / profile["graph"] / "trans_svd.npy").astype(np.float32)
            idx = np.load(DATA / "annot" / profile["graph"] / "trans_active_idx.npy")
            assert svd.shape == (len(idx), profile["dim"]) and idx.max() < len(x)
            norm = np.linalg.norm(svd, axis=1, keepdims=True)
            assert (norm > 0).all()
            emb[idx], ok[idx] = svd / norm * np.sqrt(profile["dim"]), True
        x, pres = np.concatenate([x, emb], axis=1), np.concatenate([pres, ok[:, None]], axis=1)
    return x, pres
