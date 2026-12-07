"""GPN-Star M447 MSA input (E102+, G1): read all 447 species from the hg38_cactus447way zarr, tokens identical to GPN-Star.

Alignment: data/raw/hg38_cactus447way/{243,204}/<N>/all.zarr (zarr v2, one array per chrom, rows = hg38 0-based, bytes A/C/G/T/-).
Column order [243 (col 0 = human), 204], matching phylo_dist/pairwise.npy; positions past the end of the 204 store are gap.
Tokens (vocab "-ACGT?"): gap/other 0, A 1, C 2, G 3, T 4, MASK 5. Variant window [pos0 - W/2, pos0 + W/2), W = 256.
Usage: python -m glm.data.msa variants <bench> [procs]  (caches data/benchmark/<bench>/msa/m447_w256.u8.npy)
"""
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import zarr
from glm import paths

DATA = paths.DATA
ZARR_ROOT = DATA / "raw/hg38_cactus447way"
STORES = (243, 204)  # column order (GPN-Star: largest store first)
N_SPECIES = sum(STORES)
GAP, MASK = 0, 5
WINDOW = 256  # M447 context
COMPLEMENT = np.array([0, 4, 3, 2, 1, 5], np.uint8)  # complement in token space: A<->T, C<->G; gap / MASK unchanged
RUN_GAP, MAX_RUN = 2048, 1_000_000  # merge sorted windows with gaps <= RUN_GAP into one zarr read, at most 1 Mb each

_LUT = np.zeros(256, np.uint8)
for _i, _c in enumerate("ACGT", start=1):
    _LUT[ord(_c)], _LUT[ord(_c.lower())] = _i, _i


def open_stores(root: Path = ZARR_ROOT) -> list:
    return [zarr.open(str(root / f"{n}/{n}/all.zarr"), mode="r") for n in STORES]


def read_msa(stores: list, chrom: str, start: int, end: int) -> np.ndarray:
    """hg38 [start, end) -> (end - start, 447) uint8 tokens; positions past the chromosome (or a store end) are gap."""
    key = chrom.removeprefix("chr")
    out = np.zeros((end - start, N_SPECIES), np.uint8)
    col = 0
    for z, n in zip(stores, STORES):
        arr = z[key]
        assert arr.shape[1] == n, (key, arr.shape, n)
        lo, hi = max(start, 0), min(end, arr.shape[0])
        if hi > lo:
            out[lo - start:hi - start, col:col + n] = _LUT[np.asarray(arr[lo:hi]).view(np.uint8)]
        col += n
    return out


def reverse_complement(msa: np.ndarray) -> np.ndarray:
    """(..., L, N) tokens -> reverse complement (flip position axis + complement), equivalent to GPN-Star's ReverseComplementer."""
    return COMPLEMENT[np.flip(msa, axis=-2)]


def _runs(a0: np.ndarray, span: int) -> list[np.ndarray]:
    runs, start = [], 0
    for r in range(1, len(a0)):
        if a0[r] - a0[r - 1] > RUN_GAP or a0[r] + span - a0[start] > MAX_RUN:
            runs.append(np.arange(start, r))
            start = r
    runs.append(np.arange(start, len(a0)))
    return runs


def _variant_chrom(args) -> int:
    root, path, chrom, rows, a0, window = args
    stores = open_stores(root)
    out = np.load(path, mmap_mode="r+")
    order = np.argsort(a0, kind="stable")
    rows, a0 = rows[order], a0[order]
    for run in _runs(a0, window):
        a, b = int(a0[run[0]]), int(a0[run[-1]]) + window
        block = read_msa(stores, chrom, a, b)
        for r in run:
            out[rows[r]] = block[a0[r] - a:a0[r] - a + window]
    out.flush()
    return len(rows)


def variant_msa(bench: str, window: int = WINDOW, procs: int = 16, root: Path = ZARR_ROOT) -> np.ndarray:
    """Forward-strand windows [pos0 - W/2, pos0 + W/2) x 447 for all benchmark variants -> (n, W, 447) uint8 (memmap).
    Read from zarr the first time and cached to data/benchmark/<bench>/msa/m447_w<W>.u8.npy."""
    cache = DATA / "benchmark" / bench / "msa" / f"m447_w{window}.u8.npy"
    v = pl.read_parquet(DATA / "benchmark" / bench / "variants.parquet", columns=["chrom", "pos", "ref"])
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_suffix(".tmp.npy")
        np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(v.height, window, N_SPECIES)).flush()
        a0 = v["pos"].to_numpy().astype(np.int64) - 1 - window // 2
        chrom = v["chrom"].to_numpy()
        jobs = [(root, tmp, c, np.flatnonzero(chrom == c), a0[chrom == c], window) for c in np.unique(chrom)]
        with get_context("spawn").Pool(procs) as p:
            assert sum(p.imap_unordered(_variant_chrom, jobs)) == v.height
        tmp.rename(cache)
    out = np.load(cache, mmap_mode="r")
    assert out.shape == (v.height, window, N_SPECIES), (out.shape, v.height)
    ref = _LUT[np.frombuffer("".join(v["ref"].to_list()).encode(), np.uint8)]
    center = np.asarray(out[:, window // 2, 0])
    bad = (center != ref) & (center != GAP)
    assert not bad.any(), f"{bench}: {bad.sum()} variants whose aligned human column disagrees with ref"
    return out


if __name__ == "__main__":
    assert sys.argv[1] == "variants", sys.argv
    m = variant_msa(sys.argv[2], procs=int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    print(sys.argv[2], m.shape, "variants with gap in the human column", int((np.asarray(m[:, WINDOW // 2, 0]) == GAP).sum()))
