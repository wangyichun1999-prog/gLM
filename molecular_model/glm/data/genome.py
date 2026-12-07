"""Reference genome access and token encoding.

Tokens match ARSENAL: A=0 C=1 G=2 T=3 N=4 MASK=5; the model outputs 4 classes (A/C/G/T).
Coordinates: fetch uses 0-based half-open intervals; variant-table pos is 1-based.
"""
import numpy as np
import pyfaidx

N_TOKEN = 4
MASK_TOKEN = 5
VOCAB_SIZE = 6
N_OUT = 4

_LUT = np.full(256, N_TOKEN, dtype=np.int8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i
BASE_INDEX = {b: i for i, b in enumerate("ACGT")}


def encode(seq: str) -> np.ndarray:
    """String -> int8 tokens (case-insensitive; non-ACGT becomes N)."""
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def soft_mask(seq: str) -> np.ndarray:
    """Bool array of soft-masked (lowercase) positions."""
    return np.frombuffer(seq.encode("ascii"), dtype=np.uint8) >= ord("a")


def revcomp_tokens(tokens: np.ndarray) -> np.ndarray:
    """Reverse complement along the last axis; A/C/G/T complemented, N and MASK unchanged."""
    rev = tokens[..., ::-1]
    return np.where(rev < N_TOKEN, 3 - rev, rev).astype(tokens.dtype)


def repeat_stretch_mask(is_lower: np.ndarray, min_stretch: int) -> np.ndarray:
    """ARSENAL repeat definition: soft-mask runs longer than min_stretch count as repeats (no loss)."""
    padded = np.concatenate(([0], is_lower.astype(np.int8), [0]))
    diff = np.diff(padded)
    out = np.zeros(len(is_lower), dtype=bool)
    for s, e in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)):
        if e - s > min_stretch:
            out[s:e] = True
    return out


class Genome:
    """pyfaidx wrapper. Parts of the interval beyond chromosome ends are padded with N (window length kept)."""

    def __init__(self, fasta_path: str):
        self.fa = pyfaidx.Fasta(fasta_path, as_raw=True, sequence_always_upper=False, rebuild=False)
        self.chrom_sizes = {k: len(v) for k, v in self.fa.items()}

    def fetch(self, chrom: str, start: int, end: int) -> str:
        size = self.chrom_sizes[chrom]
        left, right = max(0, -start), max(0, end - size)
        return "N" * left + self.fa[chrom][max(start, 0):min(end, size)] + "N" * right
