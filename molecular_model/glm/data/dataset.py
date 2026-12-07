"""Single-window MLM Dataset (seq-only; D0 reproduces ARSENAL, D1 dedup sampling, D2 population augmentation).

Training: start shifted uniformly in [-J, +J], reverse complement with p=0.5; optional gnomAD AF augmentation before cropping.
Returns tokens (W,) int64 and loss_mask (W,) bool (repeats and N excluded); flank corpora also give side context via context().
"""
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, Sampler

from glm.data.corpus import JITTER, SOFTMASK_BIT, WINDOW
from glm.data.genome import N_TOKEN, repeat_stretch_mask, revcomp_tokens


class WindowDataset(Dataset):
    def __init__(self, corpus_dir: str, split: str, train: bool, min_stretch: int = 30, rc_prob: float = 0.5,
                 aug_dir: str | None = None, p_aug: float = 0.0):
        d = Path(corpus_dir)
        self.corpus_dir = str(d)
        el = pl.read_parquet(d / "elements.parquet", columns=["idx", "split"])
        assert split in ("train", "val", "test", "all"), split
        # "all": all chromosomes (production models train on all chromosomes since 2026-11-21, see AGENT.md 3.1)
        self.rows = (el if split == "all" else el.filter(pl.col("split") == split))["idx"].to_numpy()
        self.seq = np.load(d / "seq.u8.npy", mmap_mode="r")
        # long-context corpus (glm.data.corpus.build_flank) has flank extra columns on each side; element() gives the core, context() the flanks
        extra = self.seq.shape[1] - (WINDOW + 2 * JITTER)
        assert extra >= 0 and extra % 2 == 0, f"seq.u8.npy has {self.seq.shape[1]} columns, not {WINDOW + 2 * JITTER} + 2*flank"
        self.flank = extra // 2
        self.train, self.min_stretch, self.rc_prob = train, min_stretch, rc_prob
        self.p_aug = p_aug
        if aug_dir is not None:
            assert self.flank == 0, "augmentation index is built on the 450 bp span; flank corpora not supported"
            a = Path(aug_dir)
            self.aug_off = np.load(a / "aug_offsets.npy")
            self.aug_rel, self.aug_alt, self.aug_af = (np.load(a / f"aug_{k}.npy") for k in ("rel", "alt", "af"))
            assert len(self.aug_off) == len(self.seq) + 1
        else:
            assert p_aug == 0.0
            self.aug_off = None

    def __len__(self):
        return len(self.rows)

    def _augment(self, idx: int, tok: np.ndarray) -> np.ndarray:
        lo, hi = self.aug_off[idx], self.aug_off[idx + 1]
        if hi == lo:
            return tok
        hit = np.random.rand(hi - lo) < self.aug_af[lo:hi]
        if hit.any():
            tok = tok.copy()
            tok[self.aug_rel[lo:hi][hit]] = self.aug_alt[lo:hi][hit]
        return tok

    def __getitem__(self, i):
        tokens, loss_mask = self.element(self.rows[i])
        return torch.from_numpy(tokens), torch.from_numpy(loss_mask)

    def draw_view(self) -> tuple[int, bool]:
        """(offset in the 450 bp span, reverse-complement flag): random shift and RC in training; centered forward strand in eval."""
        if not self.train:
            return JITTER, False
        return JITTER + np.random.randint(-JITTER, JITTER + 1), bool(np.random.rand() < self.rc_prob)

    def element(self, idx: int, view: tuple[int, bool] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Window for element idx (not split index): (tokens int64, loss_mask bool), with augmentation in training.
        view = (offset, rc); None draws one; ortholog segments must reuse the focal view (glm.data.orthologs)."""
        raw = self.span(idx)
        tok_span = (raw & 7).astype(np.int64)
        if self.train and self.aug_off is not None and np.random.rand() < self.p_aug:
            tok_span = self._augment(idx, tok_span)
        off, rc = self.draw_view() if view is None else view
        tokens = tok_span[off:off + WINDOW]
        repeat = repeat_stretch_mask((raw[off:off + WINDOW] & SOFTMASK_BIT) > 0, self.min_stretch)
        if rc:
            tokens, repeat = revcomp_tokens(tokens), repeat[::-1]
        loss_mask = ~repeat & (tokens != N_TOKEN)
        return np.ascontiguousarray(tokens), np.ascontiguousarray(loss_mask)

    def span(self, idx: int) -> np.ndarray:
        """450 bp span of element idx (raw uint8 with soft-mask bits); flank columns removed for flank corpora."""
        return np.asarray(self.seq[idx, self.flank:self.flank + WINDOW + 2 * JITTER])

    def context(self, idx: int, view: tuple[int, bool]) -> tuple[np.ndarray, np.ndarray]:
        """Flank corpora: left/right flank tokens (flank each, int64) for the same view as element(idx, view); swapped under RC."""
        assert self.flank > 0
        off, rc = view
        tok = (np.asarray(self.seq[idx]) & 7).astype(np.int64)
        left, right = tok[off:off + self.flank], tok[self.flank + off + WINDOW:2 * self.flank + off + WINDOW]
        if rc:
            left, right = revcomp_tokens(right), revcomp_tokens(left)
        return np.ascontiguousarray(left), np.ascontiguousarray(right)


def cluster_weights(dedup_dir: str, rows: np.ndarray) -> np.ndarray:
    """D1 weights 1/sqrt(cluster_size), in dataset.rows order."""
    c = pl.read_parquet(Path(dedup_dir) / "clusters.parquet", columns=["idx", "weight"])
    assert c["idx"].to_list() == list(range(c.height))
    return c["weight"].to_numpy()[rows]


class DistributedWeightedSampler(Sampler):
    """Each epoch draws num_samples indices with replacement by weight (same global sequence, split by rank); all-1 weights = uniform."""

    def __init__(self, weights: np.ndarray, num_samples: int, rank: int, world: int, seed: int):
        self.w = torch.as_tensor(weights, dtype=torch.double)
        self.per_rank = math.ceil(num_samples / world)
        self.rank, self.world, self.seed, self.epoch = rank, world, seed, 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.per_rank

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        idx = torch.multinomial(self.w, self.per_rank * self.world, replacement=True, generator=g)
        return iter(idx[self.rank::self.world].tolist())
