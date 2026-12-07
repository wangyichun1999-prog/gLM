"""Evolutionary MSA (AGENT.md 3.4b): extract ortholog sequences for each training window from the hg38-column 447-way Cactus alignment.
Species: drop those within D_MIN of human, then farthest-point sample S species; outputs species.parquet, orth.u8.npy, stats.u8.npy.

Usage (host, after untarring to local disk): python -m glm.data.orthologs build orth447_D4_v1 D4_v1 128 48 $OUT_DIR
"""
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import zarr

from glm import paths
from glm.data.corpus import JITTER, WINDOW
from glm.data.genome import N_TOKEN

DATA = paths.DATA
ZARR_ROOT = DATA / "raw/hg38_cactus447way"  # contains 243/243/all.zarr, 204/204/all.zarr; for bulk extraction pass an unpacked local-disk copy (per-chunk NFS reads are slow)
PAIRWISE = DATA / "raw/gpn_star_m447_phylo/phylo_dist/pairwise.npy"
GAP_TOKEN = 6
D_MIN = 0.05
SPAN = WINDOW + 2 * JITTER
RUN_GAP, MAX_RUN = 2048, 1_000_000  # merge windows with gap <= RUN_GAP into one zarr read, at most 1 Mb per read

_LUT = np.full(256, GAP_TOKEN, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)], _LUT[ord(_c.lower())] = _i, _i
_LUT[ord("N")] = _LUT[ord("n")] = N_TOKEN


def _maximin(pw: np.ndarray, cand: np.ndarray, n: int) -> list[int]:
    """Farthest-point sampling: start from human (column 0), add the candidate farthest from the chosen set each step."""
    chosen, mind = [], pw[0, cand].copy()
    for _ in range(n):
        j = int(np.argmax(mind))
        chosen.append(int(cand[j]))
        mind = np.minimum(mind, pw[cand[j], cand])
        mind[j] = -1
    return chosen


def select_species(s: int) -> pl.DataFrame:
    """Farthest-point sample primates (first 243 M447 columns) and non-primates separately, primates get s // 4:
    global sampling alone gives only 11 primates out of 128 (nearest at 0.12), hiding recent constraint."""
    pw = np.load(PAIRWISE)
    assert pw.shape == (447, 447)
    far = pw[0] >= D_MIN
    primate = np.arange(447) < 243
    chosen = _maximin(pw, np.flatnonzero(far & primate), s // 4) + _maximin(pw, np.flatnonzero(far & ~primate), s - s // 4)
    m = np.array(sorted(chosen, key=lambda c: pw[0, c]))
    return pl.DataFrame({"k": np.arange(s), "m447": m, "dist": pw[0, m]})


def _read(root: Path, chrom: str, a: int, b: int, m447: np.ndarray) -> np.ndarray:
    """hg38 [a, b) x species m447 -> (b - a, len(m447)) tokens. Positions outside the chromosome are GAP."""
    key = chrom.removeprefix("chr")
    z243, z204 = (zarr.open(str(root / f"{n}/{n}/all.zarr"), mode="r")[key] for n in (243, 204))
    out = np.full((b - a, len(m447)), GAP_TOKEN, np.uint8)
    lo = max(a, 0)
    for z, sel, base in ((z243, m447 < 243, 0), (z204, m447 >= 243, 243)):
        hi = min(b, z.shape[0])  # the two stores may differ in chromosome length (unaligned ends trimmed); clip each
        if sel.any() and hi > lo:
            raw = z.get_orthogonal_selection((slice(lo, hi), m447[sel] - base))
            out[lo - a:hi - a, sel] = _LUT[raw.view(np.uint8)]
    return out


def _runs(a0: np.ndarray, span: int) -> list[np.ndarray]:
    """Group start-sorted windows into zarr reads: adjacent starts within RUN_GAP and total span <= MAX_RUN."""
    runs, start = [], 0
    for r in range(1, len(a0)):
        if a0[r] - a0[r - 1] > RUN_GAP or a0[r] + span - a0[start] > MAX_RUN:
            runs.append(np.arange(start, r))
            start = r
    runs.append(np.arange(start, len(a0)))
    return runs


def _extract_chrom(args) -> tuple[str, int, int]:
    chrom, idx, win_start, m447, out_dir, corpus, root = args
    orth = np.load(out_dir / "orth.u8.npy", mmap_mode="r+")
    stats = np.load(out_dir / "stats.u8.npy", mmap_mode="r+")
    seq = np.load(DATA / "train" / corpus / "seq.u8.npy", mmap_mode="r")
    cols = np.concatenate([[0], m447])  # column 0 = human, for validation
    order = np.argsort(win_start)
    idx, a0 = idx[order], win_start[order] - JITTER
    n_bad = 0
    for run in _runs(a0, SPAN):
        a, b = int(a0[run[0]]), int(a0[run[-1]]) + SPAN
        block = _read(root, chrom, a, b, cols)
        for r in run:
            w = block[a0[r] - a:a0[r] - a + SPAN]  # (450, 1 + S)
            human = seq[idx[r]] & 7
            ok = (human != N_TOKEN) & (w[:, 0] < 4)  # skip positions where human is N in the alignment (e.g. chrY PAR1)
            n_bad += int((w[ok, 0] != human[ok]).any())
            o = w[:, 1:].T  # (S, 450)
            orth[idx[r]] = o
            c = o[:, JITTER:JITTER + WINDOW]
            aligned = c < 4
            stats[idx[r], :, 0] = np.round(aligned.mean(1) * 255)
            same = (c == human[None, JITTER:JITTER + WINDOW]) & aligned
            stats[idx[r], :, 1] = np.round(same.sum(1) / np.maximum(aligned.sum(1), 1) * 255)
    orth.flush()
    stats.flush()
    return chrom, len(idx), n_bad


def build(name: str, corpus: str, s: int, procs: int, root: Path) -> None:
    out = DATA / "annot" / name
    out.mkdir(parents=True, exist_ok=False)
    sp = select_species(s)
    sp.write_parquet(out / "species.parquet")
    el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "chrom", "win_start"])
    assert el["idx"].to_list() == list(range(el.height))
    np.lib.format.open_memmap(out / "orth.u8.npy", mode="w+", dtype=np.uint8, shape=(el.height, s, SPAN)).flush()
    np.lib.format.open_memmap(out / "stats.u8.npy", mode="w+", dtype=np.uint8, shape=(el.height, s, 2)).flush()
    m447 = sp["m447"].to_numpy()
    jobs = [(c, g["idx"].to_numpy(), g["win_start"].to_numpy(), m447, out, corpus, root)
            for (c,), g in el.group_by("chrom", maintain_order=True)]
    jobs.sort(key=lambda j: -len(j[1]))  # large chromosomes first
    done = []
    with get_context("spawn").Pool(procs) as p:  # spawn: parent has used polars, forked children may deadlock
        for chrom, n, bad in p.imap_unordered(_extract_chrom, jobs):
            print(f"  {chrom}: {n:,} windows, windows with human column mismatching the corpus {bad}", flush=True)
            done.append((chrom, n, bad))
    n_bad = sum(d[2] for d in done)
    assert n_bad == 0, f"{n_bad} windows have zarr human column mismatching the corpus sequence"
    st = np.load(out / "stats.u8.npy", mmap_mode="r")
    sub = np.asarray(st[np.random.default_rng(0).choice(el.height, 100_000, replace=False)]).astype(np.float32) / 255
    cov, ident = sub[..., 0].mean(0), np.where(sub[..., 0] > 0, sub[..., 1], np.nan)
    ident = np.nanmean(ident, 0)
    d = sp["dist"].to_numpy()
    lines = [f"| {lo:.2f}–{hi:.2f} | {((d >= lo) & (d < hi)).sum()} | {cov[(d >= lo) & (d < hi)].mean():.3f} | "
             f"{np.nanmean(ident[(d >= lo) & (d < hi)]):.3f} |"
             for lo, hi in ((0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.6)) if ((d >= lo) & (d < hi)).any()]
    (out / "README.md").write_text(
        f"# {name}: 447-way ortholog sequences for each window of {corpus} ({s} species)\n\n"
        f"- Alignment: `data/raw/hg38_cactus447way` (extraction read a copy unpacked from the same tarballs on host local disk) (M447 column order = [243 primates (0 = human), 204 non-primates])\n"
        f"- Species: drop {int((np.load(PAIRWISE)[0] < D_MIN).sum())} species within {D_MIN} of human (incl. human), "
        f"then farthest-point sample {s // 4} primates + {s - s // 4} non-primates separately, sorted by distance (species.parquet)\n"
        f"- orth.u8.npy: ({el.height:,}, {s}, {SPAN}) uint8, rows and span match `{corpus}/seq.u8.npy`; A0 C1 G2 T3 N4 gap/unaligned {GAP_TOKEN}\n"
        f"- stats.u8.npy: ({el.height:,}, {s}, 2): alignment coverage of the central {WINDOW} bp, identity to human at aligned positions (x255)\n"
        f"- Check: zarr human column matches the corpus sequence in all windows (except N)\n\n"
        "Mean coverage and identity by distance to human, 100k random windows:\n\n| distance | species | coverage | identity |\n|---|---|---|---|\n"
        + "\n".join(lines) + "\n\n"
        f"- Built by: `python -m glm.data.orthologs build {name} {corpus} {s} {procs}` (src/glm/data/orthologs.py)\n", encoding="utf-8")
    print(f"[{name}] done -> {out}")


# ---------------- used at training and scoring time ----------------
MIN_COV, IDENT_BIN = 0.5, 0.05


def window_stats(orth: np.ndarray, human: np.ndarray) -> np.ndarray:
    """orth (S, L) tokens, human (L,) tokens -> (S, 2) float: alignment coverage, identity at aligned positions (as stats.u8.npy)."""
    aligned = orth < 4
    same = (orth == human[None]) & aligned
    return np.stack([aligned.mean(1), same.sum(1) / np.maximum(aligned.sum(1), 1)], axis=1)


def choose_species(stats: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n species for sequence diversity (AGENT.md 3.4b): species with coverage >= MIN_COV are binned by identity (IDENT_BIN),
    weight = coverage / species in bin, sampled without replacement; if fewer than n qualify, top up by highest coverage."""
    cov, ident = stats[:, 0], stats[:, 1]
    ok = np.flatnonzero(cov >= MIN_COV)
    take = []
    if len(ok):
        b = np.floor(ident[ok] / IDENT_BIN).astype(int)
        w = cov[ok] / np.bincount(b)[b]
        take = list(ok[rng.choice(len(ok), min(n, len(ok)), replace=False, p=w / w.sum())])
    if len(take) < n:
        chosen = set(take)
        take += [k for k in np.argsort(-cov, kind="stable") if k not in chosen][:n - len(take)]
    return np.array(take, dtype=np.int64)


class OrthologStore:
    """Reads build output. window(idx, view) gives (S, 350) ortholog tokens in the same view (shift, revcomp) as the focal."""

    def __init__(self, name: str):
        d = DATA / "annot" / name
        self.name = name
        self.orth = np.load(d / "orth.u8.npy", mmap_mode="r")
        self.stats_u8 = np.load(d / "stats.u8.npy", mmap_mode="r")
        self.species = pl.read_parquet(d / "species.parquet")
        self.n_species = self.species.height
        assert self.orth.shape[1:] == (self.n_species, SPAN)

    def window(self, idx: int, view: tuple[int, bool]) -> np.ndarray:
        off, rc = view
        o = np.asarray(self.orth[idx, :, off:off + WINDOW])
        return revcomp(o) if rc else o.copy()

    def stats(self, idx: int) -> np.ndarray:
        return np.asarray(self.stats_u8[idx]).astype(np.float32) / 255


def revcomp(o: np.ndarray) -> np.ndarray:
    """Reverse-complement along the last axis; A/C/G/T complemented, N and gap unchanged."""
    r = o[..., ::-1]
    return np.ascontiguousarray(np.where(r < 4, 3 - r, r).astype(o.dtype))


def _variant_chrom(args) -> tuple[np.ndarray, np.ndarray]:
    root, chrom, rows, a0, window, m447 = args
    order = np.argsort(a0)
    rows, a0 = rows[order], a0[order]
    out = np.empty((len(rows), len(m447), window), np.uint8)
    for run in _runs(a0, window):
        a, b = int(a0[run[0]]), int(a0[run[-1]]) + window
        block = _read(root, chrom, a, b, m447)
        for r in run:
            out[r] = block[a0[r] - a:a0[r] - a + window].T
    return rows, out


def variant_orthologs(bench: str, store: "OrthologStore", window: int = WINDOW, procs: int = 16) -> np.ndarray:
    """Variant-centred windows [pos0 - W//2, pos0 - W//2 + W) for all benchmark variants x store species -> (n, S, W) uint8.
    Read from the NFS zarr the first time, cached at data/benchmark/<bench>/orth/<store>_w<W>.npy."""
    cache = DATA / "benchmark" / bench / "orth" / f"{store.name}_w{window}.npy"
    v = pl.read_parquet(DATA / "benchmark" / bench / "variants.parquet", columns=["chrom", "pos"])
    if cache.exists():
        out = np.load(cache, mmap_mode="r")
        assert out.shape == (v.height, store.n_species, window)
        return out
    a0 = v["pos"].to_numpy() - 1 - window // 2
    chrom = v["chrom"].to_numpy()
    m447 = store.species["m447"].to_numpy()
    jobs = [(ZARR_ROOT, c, np.flatnonzero(chrom == c), a0[chrom == c], window, m447) for c in np.unique(chrom)]
    out = np.empty((v.height, len(m447), window), np.uint8)
    with get_context("spawn").Pool(procs) as p:
        for rows, o in p.imap_unordered(_variant_chrom, jobs):
            out[rows] = o
    cache.parent.mkdir(exist_ok=True)
    np.save(cache.with_suffix(".tmp.npy"), out)
    cache.with_suffix(".tmp.npy").rename(cache)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    assert cmd == "build", cmd
    build(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6]) if len(sys.argv) > 6 else ZARR_ROOT)
