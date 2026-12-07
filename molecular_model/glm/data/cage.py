"""CAGE target for the molecular head (from E115): transcription-initiation activity of element windows across FANTOM5 samples.
y = log1p(sum TPM) over robust CAGE peak summits (both strands) plus transcribed enhancers without a peak summit, in the 350 bp window.
Only nonzero rows are stored: rows.u32.npy (element idx, ascending) + y.f16.npy (n_nz, n_samples).

Usage: python -m glm.data.cage cage_fantom5_v1
"""
import json
import re
import sys

import numpy as np
import polars as pl
import scipy.sparse as sp

from glm import paths

DATA = paths.DATA
RAW = DATA / "raw/fantom5_hg38"
WINDOW = 350
ACTIVE = float(np.log1p(1.0))


def _peaks() -> tuple[pl.DataFrame, np.ndarray, list[str]]:
    """Robust CAGE peaks: (chrom, summit 0-based, id), TPM matrix (n_peaks, n_samples) float32, and sample CNhs list."""
    bed = pl.read_csv(RAW / "CAGE_peaks/hg38_fair+new_CAGE_peaks_phase1and2.bed.gz", separator="\t", has_header=False,
                      new_columns=["chrom", "start", "end", "id", "score", "strand", "thick_start", "thick_end", "rgb"])
    tab = pl.read_csv(RAW / "CAGE_peaks_expression/hg38_fair+new_CAGE_peaks_phase1and2_tpm_ann.osc.txt.gz", separator="\t",
                      comment_prefix="##", infer_schema_length=0)
    tab = tab.filter(~pl.col("00Annotation").str.starts_with("0"))  # drop 01STAT / 02STAT rows
    scols = [c for c in tab.columns if c.startswith("tpm.")]
    cnhs = [re.search(r"\.(CNhs\d+)\.", c).group(1) for c in scols]
    assert len(set(cnhs)) == len(cnhs)
    j = bed.select("id", "chrom", "thick_start").join(tab.select("00Annotation", *scols).rename({"00Annotation": "id"}), on="id", how="inner")
    assert j.height == bed.height == tab.height, (j.height, bed.height, tab.height)
    tpm = j.select(scols).cast(pl.Float32).to_numpy()
    return j.select("chrom", pl.col("thick_start").alias("summit"), "id"), tpm, cnhs


def _enhancers(cnhs: list[str], peaks: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    bed = pl.read_csv(RAW / "enhancer/F5.hg38.enhancers.bed.gz", separator="\t", has_header=False,
                      new_columns=["chrom", "start", "end", "id", "score", "strand", "thick_start", "thick_end", "rgb", "n", "sizes", "starts"])
    mat = pl.read_csv(RAW / "enhancer/F5.hg38.enhancers.expression.tpm.matrix.gz", separator="\t", infer_schema_length=0)
    mat = mat.rename({mat.columns[0]: "id"})
    missing = set(cnhs) - set(mat.columns)
    assert not missing, f"enhancer table is missing {len(missing)} samples"
    j = bed.select("id", "chrom", "start", "end", "thick_start").join(mat.select("id", *cnhs), on="id", how="inner")
    assert j.height == bed.height
    # skip enhancers that contain a robust peak summit (those tags are already counted in the peak)
    keep = np.ones(j.height, bool)
    for c in j["chrom"].unique().to_list():
        s = np.sort(peaks.filter(pl.col("chrom") == c)["summit"].to_numpy())
        r = np.flatnonzero(j["chrom"].to_numpy() == c)
        lo = np.searchsorted(s, j["start"].to_numpy()[r])
        hi = np.searchsorted(s, j["end"].to_numpy()[r])
        keep[r] = hi == lo
    j = j.filter(pl.Series(keep))
    return j.select("chrom", pl.col("thick_start").alias("summit"), "id"), j.select(cnhs).cast(pl.Float32).to_numpy()


def build(name: str, corpus: str = "D4_v1") -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    peaks, tpm_p, cnhs = _peaks()
    enh, tpm_e = _enhancers(cnhs, peaks)
    src = pl.concat([peaks.with_columns(kind=pl.lit("peak")), enh.with_columns(kind=pl.lit("enhancer"))])
    tpm = np.concatenate([tpm_p, tpm_e])
    del tpm_p, tpm_e
    el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "chrom", "win_start", "source"])
    assert (el["idx"].to_numpy() == np.arange(el.height)).all()
    # indicator matrix A (n_el, n_src): source summit falls inside the element window
    ri, ci = [], []
    for c in el["chrom"].unique().to_list():
        si = np.flatnonzero(src["chrom"].to_numpy() == c)
        if not len(si):
            continue
        o = np.argsort(src["summit"].to_numpy()[si])
        s, si = src["summit"].to_numpy()[si][o], si[o]
        e = np.flatnonzero(el["chrom"].to_numpy() == c)
        ws = el["win_start"].to_numpy()[e]
        lo, hi = np.searchsorted(s, ws), np.searchsorted(s, ws + WINDOW)
        n = hi - lo
        ri.append(np.repeat(e, n))
        ci.append(np.concatenate([si[a:b] for a, b in zip(lo, hi)]) if n.sum() else np.zeros(0, np.int64))
    ri, ci = np.concatenate(ri), np.concatenate(ci)
    A = sp.csr_matrix((np.ones(len(ri), np.float32), (ri, ci)), shape=(el.height, len(src)))
    rows = np.flatnonzero(np.diff(A.indptr) > 0).astype(np.uint32)
    y = np.log1p(np.asarray(A[rows] @ tpm, dtype=np.float32)).astype(np.float16)
    np.save(out / "rows.u32.npy", rows)
    np.save(out / "y.f16.npy", y)
    pl.DataFrame({"col": np.arange(len(cnhs)), "cnhs": cnhs}).write_csv(out / "samples.tsv", separator="\t")
    (out / "meta.json").write_text(json.dumps({"kind": "regression", "file": "y.f16.npy", "active": ACTIVE, "readout": "mol_cage_active_dpred", "modality": "cage"}))
    is_ccre = rows < int((el["source"] == "ccre").sum())
    act = (y.astype(np.float32) >= ACTIVE)
    used = np.zeros(len(src), bool)
    used[np.unique(ci)] = True
    lines = [f"- Sources: {peaks.height:,} robust CAGE peaks + {enh.height:,} transcribed enhancers without a peak summit; {len(cnhs)} samples (CNhs)",
             f"- Elements with at least one source in the window: {len(rows):,} / {el.height:,} (cCRE {is_ccre.sum():,}, conserved windows {(~is_ccre).sum():,}); "
             f"sources falling in some element window {used.mean():.3f} (peaks {used[:peaks.height].mean():.3f}, enhancers {used[peaks.height:].mean():.3f})",
             f"- Samples with TPM >= 1 among nonzero elements: median {int(np.median(act.sum(1)))}, mean {act.sum(1).mean():.0f}; fraction with no TPM >= 1 sample {(act.sum(1) == 0).mean():.3f}",
             f"- Mean y over all elements x samples {float(y.astype(np.float64).sum() / (el.height * len(cnhs))):.4f} (zero rows count as 0)"]
    print("\n".join(lines), flush=True)
    (out / "README.md").write_text(
        f"# {name}: CAGE target for the molecular head (FANTOM5, log1p(TPM) in the element 350 bp window)\n\n- Definition in src/glm/data/cage.py; corpus {corpus}\n"
        + "\n".join(lines) + f"\n- Built by: `python -m glm.data.cage {name}`\n", encoding="utf-8")
    print(f"[{name}] -> {out}")


def build_tss(name: str, src: str = "cage_fantom5_v1") -> None:
    """Binary TSS-activity target (from E130): binarize src (the CAGE regression table) per sample at y >= log1p(1) (sum TPM >= 1).
    Loss = per-sample mean BCE (as TF); readout mol_tss_active_dlogit = mean dlogit over samples with y = 1 (all samples if none)."""
    d, out = DATA / "annot" / src, DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    rows = np.load(d / "rows.u32.npy")
    y = np.asarray(np.load(d / "y.f16.npy", mmap_mode="r")).astype(np.float32) >= ACTIVE
    keep = y.any(1)  # elements with no sample at TPM >= 1 are all zero (not stored)
    rows, y = rows[keep], y[keep].astype(np.uint8)
    n_all = pl.read_parquet(DATA / "train/D4_v1/elements.parquet", columns=["idx"]).height
    np.save(out / "rows.u32.npy", rows)
    np.save(out / "y.u8.npy", y)
    pl.read_csv(d / "samples.tsv", separator="\t").write_csv(out / "samples.tsv", separator="\t")
    (out / "meta.json").write_text(json.dumps({"kind": "binary", "file": "y.u8.npy", "active": 0.5, "readout": "mol_tss_active_dlogit", "modality": "tss", "src": src}))
    prev = y.sum(0, dtype=np.float64) / n_all
    pc = np.clip(prev, 1e-6, 1 - 1e-6)
    h = float(np.mean(-(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))))
    lines = [f"- Binarized from {src} at sum TPM >= 1; {y.shape[1]} samples (FANTOM5 CNhs)",
             f"- Elements active in at least one sample: {len(rows):,} / {n_all:,}; active samples among nonzero elements median {int(np.median(y.sum(1)))}, mean {y.sum(1).mean():.0f}",
             f"- Positive rate over all elements: sample mean {prev.mean():.5f} (median {np.median(prev):.5f}, max {prev.max():.4f}); baseline BCE predicting the positive rate (sample mean) {h:.5f}"]
    print("\n".join(lines), flush=True)
    (out / "README.md").write_text(f"# {name}: binary TSS-activity target for the molecular head (FANTOM5 CAGE, sum TPM >= 1 in the element 350 bp window)\n\n- Definition in src/glm/data/cage.py build_tss\n"
                                   + "\n".join(lines) + f"\n- Built by: `python -m glm.data.cage tss {name}`\n", encoding="utf-8")
    print(f"[{name}] -> {out}")


class CageTable:
    """Dense element x sample target table (shared by CAGE regression and TF-binding binary); nonzero rows read via mmap.
    targets(idx) -> y (n,) float32 (0 for elements not in the table). meta.json: kind, file, active (readout threshold y >= active)."""

    def __init__(self, name: str):
        d = DATA / "annot" / name
        self.name = name
        meta = json.loads((d / "meta.json").read_text())
        self.kind, self.active = meta["kind"], float(meta["active"])
        self.readout, self.modality = meta["readout"], meta["modality"]  # readout column name and U1 modality name (in meta.json from E123)
        assert self.kind in ("regression", "binary"), self.kind
        self.rows = np.load(d / "rows.u32.npy").astype(np.int64)  # int64: searchsorted keys are Python ints; a uint32 array would be converted on every call (~9 ms)
        self.y = np.load(d / meta["file"], mmap_mode="r")
        self.n = self.y.shape[1]
        assert len(self.rows) == len(self.y) and (np.diff(self.rows.astype(np.int64)) > 0).all()

    def targets(self, idx: int) -> np.ndarray:
        k = int(np.searchsorted(self.rows, idx))
        if k < len(self.rows) and self.rows[k] == idx:
            return np.asarray(self.y[k], dtype=np.float32)
        return np.zeros(self.n, np.float32)


if __name__ == "__main__":
    if sys.argv[1] == "tss":
        build_tss(sys.argv[2])
    else:
        build(sys.argv[1])
