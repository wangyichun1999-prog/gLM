"""Training corpus construction.

D0 (ARSENAL corpus): all cCRE V4 (GRCh38-cCREs.bed, 2,348,854 elements), one element-centered 350 bp window each
(win_start = cCRE start - (350 - L)//2, as in ARSENAL BedDatasetWithRepeatMasking), no filtering.

Output directory data/train/<name>/:
- elements.parquet: idx, chrom, start, end (cCRE), rdhs_id, ccre_id, ccre_class, win_start, split
- seq.u8.npy: uint8 (N, W + 2*J), covering [win_start - J, win_start + W + J), J = max shift 50.
  Low 3 bits are the token (A0 C1 G2 T3 N4); bit 4 (value 8) is the soft-mask flag.
- README.md

Usage: python -m glm.data.corpus D0_v1 (same for D2_v1)
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

from glm import paths
from glm.data.genome import Genome, encode, soft_mask

DATA = paths.DATA
WINDOW, JITTER = 350, 50
SOFTMASK_BIT = 8
SPLITS = {"val": {"chr6", "chr21"}, "test": {"chr5", "chr10", "chr14", "chr18", "chr20", "chr22"}}


def split_of(chrom: pl.Expr) -> pl.Expr:
    return pl.when(chrom.is_in(list(SPLITS["val"]))).then(pl.lit("val")) \
        .when(chrom.is_in(list(SPLITS["test"]))).then(pl.lit("test")).otherwise(pl.lit("train"))


def pack(seq: str) -> np.ndarray:
    return encode(seq) | (soft_mask(seq).astype(np.uint8) * SOFTMASK_BIT)


def build_d0(name: str) -> None:
    out = DATA / "train" / name
    out.mkdir(parents=True, exist_ok=False)
    el = pl.read_csv(DATA / "raw/screen_v4_hg38/GRCh38-cCREs.bed", separator="\t", has_header=False,
                     new_columns=["chrom", "start", "end", "rdhs_id", "ccre_id", "ccre_class"])
    assert (el["end"] - el["start"]).max() <= WINDOW
    el = el.with_row_index("idx").with_columns(
        win_start=pl.col("start") - (WINDOW - (pl.col("end") - pl.col("start"))) // 2,
        split=split_of(pl.col("chrom")),
    )
    genome = Genome(str(DATA / "ref/hg38.fa"))
    span = WINDOW + 2 * JITTER
    seq = np.lib.format.open_memmap(out / "seq.u8.npy", mode="w+", dtype=np.uint8, shape=(el.height, span))
    for (chrom,), sub in el.group_by("chrom", maintain_order=True):
        chrom_seq = genome.fetch(chrom, 0, genome.chrom_sizes[chrom])
        for i, ws in zip(sub["idx"].to_numpy(), sub["win_start"].to_numpy()):
            a = ws - JITTER
            s = chrom_seq[max(a, 0):a + span]
            seq[i] = pack("N" * max(0, -a) + s + "N" * (span - len(s) - max(0, -a)))
        print(f"  {chrom}: {sub.height}")
    seq.flush()
    el.write_parquet(out / "elements.parquet")
    counts = el.group_by("split").len().sort("split")
    (out / "README.md").write_text(
        f"# {name}: D0 (ARSENAL corpus)\n\n"
        "- Source: `data/raw/screen_v4_hg38/GRCh38-cCREs.bed` (SCREEN cCRE V4), all elements, unfiltered\n"
        f"- Window: element-centered {WINDOW} bp, win_start = start - ({WINDOW} - L)//2 (same as ARSENAL)\n"
        f"- seq.u8.npy: ({el.height}, {span}) uint8, covering [win_start - {JITTER}, win_start + {WINDOW + JITTER}); "
        f"low 3 bits = token (A0 C1 G2 T3 N4), bit value {SOFTMASK_BIT} = soft-mask (UCSC hg38, same genome as ARSENAL)\n"
        "- split: val = chr6, chr21; test = chr5, 10, 14, 18, 20, 22; rest train\n"
        f"- Elements per split: {dict(counts.iter_rows())}\n"
        f"- Built with: `python -m glm.data.corpus {name}` (src/glm/data/corpus.py)\n",
        encoding="utf-8")
    print(f"[{name}] {el.height} elements -> {out}")


def build_tiles(name: str, max_softmask: float = 0.5, max_n: int = 0) -> None:
    """G1 (from 2026-11-21): genome-wide tiled windows (for the conservation stream; labels in glm.data.cons_labels).
    chr1-22 + X tiled with step WINDOW, same span as D0: [win_start - JITTER, win_start + WINDOW + JITTER);
    drops windows with > max_n N in the core WINDOW bp or soft-mask (repeat) fraction > max_softmask.
    elements.parquet: idx, chrom, win_start, split, frac_softmask (core)."""
    out = DATA / "train" / name
    out.mkdir(parents=True, exist_ok=False)
    genome = Genome(str(DATA / "ref/hg38.fa"))
    span = WINDOW + 2 * JITTER
    chroms = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
    keep_rows, packs = [], []
    for chrom in chroms:
        n = genome.chrom_sizes[chrom]
        a = pack(genome.fetch(chrom, 0, n))
        starts = np.arange(JITTER, n - WINDOW - JITTER, WINDOW)
        core = np.lib.stride_tricks.sliding_window_view(a, WINDOW)[starts]
        n_n = ((core & 7) == 4).sum(1)
        sm = ((core & SOFTMASK_BIT) > 0).mean(1)
        ok = (n_n <= max_n) & (sm <= max_softmask)
        s = starts[ok]
        packs.append(np.lib.stride_tricks.sliding_window_view(a, span)[s - JITTER].copy())
        keep_rows.append(pl.DataFrame({"chrom": chrom, "win_start": s.astype(np.int64), "frac_softmask": sm[ok].astype(np.float32)}))
        print(f"  {chrom}: {len(starts):,} tiled windows, kept {ok.sum():,}", flush=True)
    el = pl.concat(keep_rows).with_row_index("idx").with_columns(split=split_of(pl.col("chrom")))
    seq = np.lib.format.open_memmap(out / "seq.u8.npy", mode="w+", dtype=np.uint8, shape=(el.height, span))
    off = 0
    for p in packs:
        seq[off:off + len(p)] = p
        off += len(p)
    seq.flush()
    el.write_parquet(out / "elements.parquet")
    counts = el.group_by("split").len().sort("split")
    (out / "README.md").write_text(
        f"# {name}: genome-wide tiled windows (conservation stream)\n\n"
        f"- Built with: `python -m glm.data.corpus tiles {name}` (2026-11-21)\n"
        f"- chr1-22 + X, tiled with step {WINDOW}; covering [win_start - {JITTER}, win_start + {WINDOW + JITTER}), encoding as D0 (low 3 bits token, bit 4 soft-mask).\n"
        f"- Filter: in the core {WINDOW} bp, N <= {max_n} and soft-mask fraction <= {max_softmask}. {el.height:,} windows in total; "
        + ", ".join(f"{r['split']} {r['len']:,}" for r in counts.iter_rows(named=True)) + ".\n"
        f"- Per-site phyloP labels: `python -m glm.data.cons_labels build {name} phylop_{name}`.\n")


def build_d2(name: str, base: str = "D0_v1", aug: str = "gnomad_aug_v1") -> None:
    """D2 augmentation index: SNVs usable for augmentation within each element's 450 bp span (CSR). Sequences still come from base's seq.u8.npy.
    aug_offsets.npy (N+1,) int64; aug_rel.npy uint16 (relative to span start); aug_alt.npy uint8 (token); aug_af.npy float32."""
    out = DATA / "train" / name
    out.mkdir(parents=True, exist_ok=False)
    el = pl.read_parquet(DATA / "train" / base / "elements.parquet", columns=["idx", "chrom", "win_start"])
    seq = np.load(DATA / "train" / base / "seq.u8.npy", mmap_mode="r")
    span = seq.shape[1]
    snv = pl.read_parquet(DATA / "annot" / aug / "aug_snv.parquet")
    counts = np.zeros(el.height, dtype=np.int64)
    rel_l, alt_l, af_l, owner_l = [], [], [], []
    for (chrom,), sub in el.group_by("chrom", maintain_order=True):
        s = snv.filter(pl.col("chrom") == chrom)
        p0 = s["pos"].to_numpy() - 1
        a = sub["win_start"].to_numpy() - JITTER
        lo, hi = np.searchsorted(p0, a), np.searchsorted(p0, a + span)
        idx = sub["idx"].to_numpy()
        counts[idx] = hi - lo
        for i, l, h, st in zip(idx, lo, hi, a):
            if h > l:
                rel_l.append(p0[l:h] - st)
                alt_l.append(np.arange(l, h))
                owner_l.append(np.full(h - l, i))
    owner = np.concatenate(owner_l)
    order = np.argsort(owner, kind="stable")
    rel = np.concatenate(rel_l)[order].astype(np.uint16)
    rows = np.concatenate(alt_l)[order]
    # each SNV row number is within its per-chromosome subtable; re-fetch ref/alt/af by (chrom, row)
    chrom_of = el["chrom"].to_numpy()[owner[order]]
    alt_tok = np.empty(len(rows), dtype=np.uint8)
    ref_tok = np.empty(len(rows), dtype=np.uint8)
    af = np.empty(len(rows), dtype=np.float32)
    for chrom in np.unique(chrom_of):
        m = chrom_of == chrom
        s = snv.filter(pl.col("chrom") == chrom)
        r = rows[m]
        alt_tok[m] = encode("".join(s["alt"].to_numpy()[r]))
        ref_tok[m] = encode("".join(s["ref"].to_numpy()[r]))
        af[m] = s["af"].to_numpy()[r]
    owner_sorted = owner[order]
    assert (np.asarray(seq[owner_sorted, rel]) & 7 == ref_tok).all(), "augmentation SNV ref does not match corpus sequence"
    offsets = np.concatenate([[0], np.cumsum(counts)])
    for k, v in {"aug_offsets": offsets, "aug_rel": rel, "aug_alt": alt_tok, "aug_af": af}.items():
        np.save(out / f"{k}.npy", v)
    split = pl.read_parquet(DATA / "train" / base / "elements.parquet", columns=["split"])["split"].to_numpy()
    (out / "README.md").write_text(
        f"# {name}: D2 augmentation index (sequence = {base}, SNV = data/annot/{aug})\n\n"
        f"- Usable SNVs within each element's {span} bp span (incl. +/-{JITTER} shift margin), CSR: aug_offsets / aug_rel / aug_alt / aug_af\n"
        f"- {len(rel):,} entries in total (adjacent spans overlap, so an SNV may appear more than once); median per element {int(np.median(counts))}, "
        f"fraction of elements with >= 1 SNV {(counts > 0).mean():.3f}; mean sum(af) over train elements = "
        f"{np.bincount(owner_sorted, weights=af, minlength=el.height)[split == 'train'].mean():.3f}\n"
        "- ref checked against the corpus sequence for every entry\n"
        "- In training: augment with prob p_aug; each SNV in the span is independently replaced by alt with prob af (before shift cropping and reverse complement)\n"
        f"- Built with: `python -m glm.data.corpus {name}` (src/glm/data/corpus.py build_d2)\n", encoding="utf-8")
    print(f"[{name}] {len(rel)} SNV entries -> {out}")


def build_flank(src: str, name: str, flank: int, genome: str) -> None:
    """Long context (from E043): same elements as src (elements.parquet copied verbatim), but each span extended by flank bp on both sides:
    seq.u8.npy (N, WINDOW + 2*JITTER + 2*flank) covering [win_start - JITTER - flank, win_start + WINDOW + JITTER + flank), padded with N past chromosome ends.
    The middle WINDOW + 2*JITTER columns are byte-identical to src's seq.u8.npy (checked after build). genome: hg38 or mm10 (mouse via glm.data.mouse.FASTAS, incl. separately downloaded chrY).
    WindowDataset infers flank from the column count; flanks are input only (no loss), see glm.data.packing.add_flanks."""
    from glm.data.mouse import FASTAS as MM10_FASTAS
    fastas = {"hg38": [DATA / "ref/hg38.fa"], "mm10": MM10_FASTAS}[genome]
    s_dir, out = DATA / "train" / src, DATA / "train" / name
    out.mkdir(parents=True, exist_ok=False)
    el = pl.read_parquet(s_dir / "elements.parquet")
    old = np.load(s_dir / "seq.u8.npy", mmap_mode="r")
    assert old.shape == (el.height, WINDOW + 2 * JITTER)
    span = WINDOW + 2 * JITTER + 2 * flank
    seq = np.lib.format.open_memmap(out / "seq.u8.npy", mode="w+", dtype=np.uint8, shape=(el.height, span))
    genomes = [Genome(str(f)) for f in fastas]
    for (chrom,), sub in el.group_by("chrom", maintain_order=True):
        (g,) = [g for g in genomes if chrom in g.chrom_sizes]
        chrom_seq = g.fetch(chrom, 0, g.chrom_sizes[chrom])
        for i, ws in zip(sub["idx"].to_numpy(), sub["win_start"].to_numpy()):
            a = ws - JITTER - flank
            s = chrom_seq[max(a, 0):a + span]
            seq[i] = pack("N" * max(0, -a) + s + "N" * (span - len(s) - max(0, -a)))
        print(f"  {chrom}: {sub.height}", flush=True)
    seq.flush()
    for a in range(0, el.height, 200_000):  # the middle part must match the original corpus
        assert np.array_equal(seq[a:a + 200_000, flank:flank + WINDOW + 2 * JITTER], old[a:a + 200_000]), f"rows from {a} differ from {src}"
    el.write_parquet(out / "elements.parquet")
    n_frac = float(((seq[:, :flank] & 7) == 4).mean() + ((seq[:, -flank:] & 7) == 4).mean()) / 2
    sm_frac = float(((seq[:, :flank] & SOFTMASK_BIT) > 0).mean() + ((seq[:, -flank:] & SOFTMASK_BIT) > 0).mean()) / 2
    (out / "README.md").write_text(
        f"# {name}: {src} + {flank} bp flanks on each side (long-context test, from E043)\n\n"
        f"- Elements identical to {src} (elements.parquet copied verbatim, {el.height:,} rows); reference genome {genome}\n"
        f"- seq.u8.npy: ({el.height:,}, {span}) uint8, covering [win_start - {JITTER} - {flank}, win_start + {WINDOW} + {JITTER} + {flank}), format as D0; "
        f"middle {WINDOW + 2 * JITTER} columns byte-identical to {src} (all rows checked at build)\n"
        f"- Flank N fraction {n_frac:.2e}, soft-mask fraction {sm_frac:.3f}\n"
        "- Usage: point the training config corpus here; WindowDataset infers flank from the column count, element() still gives the core 350 bp, context() gives the flanks (no loss)\n"
        f"- Built with: `python -m glm.data.corpus flank {src} {name} {flank} {genome}` (src/glm/data/corpus.py build_flank)\n", encoding="utf-8")
    print(f"[{name}] {el.height} rows, span {span} -> {out}")


BUILDERS = {"D0_v1": build_d0, "D2_v1": build_d2}

if __name__ == "__main__":
    if sys.argv[1] == "flank":
        build_flank(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    elif sys.argv[1] == "tiles":
        build_tiles(sys.argv[2])
    else:
        BUILDERS[sys.argv[1]](sys.argv[1])
