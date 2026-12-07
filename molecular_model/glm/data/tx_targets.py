"""Measured transcription-initiation targets (E176, main line B; pre-registration in res/E176_tx_initiation/README.md).
Reads the glm.data.tx_build output (mmap) from data/annot/<name>/: profile.f16.npy (n, 450, 4) stranded initiation signal,
counts.f16.npy (n, C) log1p stranded window counts, bench.u1.npy (n, 450) benchmark mask, meta.json. Reverse-complement views
reverse positions and swap strands (profile channels [1, 0, 3, 2]; counts mapped to the other-strand column)."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from glm import paths

SPAN, JITTER, WINDOW = 450, 50, 350
CHANNELS = ("procap_plus", "procap_minus", "cage_plus", "cage_minus")
CHAN_RC = np.array([1, 0, 3, 2])


class TxTable:
    def __init__(self, name: str):
        d = Path(name) if Path(name).is_absolute() else paths.DATA / "annot" / name  # absolute paths only for unit tests
        self.name = name
        self.meta = json.loads((d / "meta.json").read_text())
        assert self.meta["span"] == SPAN and self.meta["jitter"] == JITTER, "tx-initiation table span must match the D4_v1 training view"
        assert tuple(self.meta["channels"]) == CHANNELS, self.meta["channels"]
        self.profile = np.load(d / "profile.f16.npy", mmap_mode="r")
        self.counts = np.load(d / "counts.f16.npy", mmap_mode="r")
        self.bench = np.load(d / "bench.u1.npy", mmap_mode="r")
        assert self.profile.shape[1:] == (SPAN, len(CHANNELS)) and self.bench.shape == self.profile.shape[:2]
        assert len(self.counts) == len(self.profile)
        self.cols = pl.read_csv(d / "columns.tsv", separator="\t")
        self.n = self.counts.shape[1]
        assert self.cols.height == self.n
        self.mu = np.asarray(self.meta["count_mu"], np.float32)
        self.sd = np.asarray(self.meta["count_sd"], np.float32)
        assert len(self.mu) == len(self.sd) == self.n and (self.sd > 0).all()
        # column each column maps to in the reverse-complement view (same source, same sample, other strand)
        key = {(s, m, t): i for i, (s, m, t) in enumerate(zip(self.cols["source"], self.cols["sample"].cast(pl.Utf8), self.cols["strand"]))}
        other = {"plus": "minus", "minus": "plus"}
        self.col_rc = np.array([key[(s, m, other[t])] for s, m, t in zip(self.cols["source"], self.cols["sample"].cast(pl.Utf8), self.cols["strand"])])
        # predicted total per profile channel = weighted mean of expm1(count) over same-source same-strand columns (PRO-cap equal; CAGE by group size)
        w = np.zeros((len(CHANNELS), self.n), np.float32)
        for c, ch in enumerate(CHANNELS):
            src, strand = ch.split("_")
            sel = (self.cols["source"] == src) & (self.cols["strand"] == strand)
            ww = np.ones(self.n, np.float32) if src == "procap" else self.cols["n_samples"].to_numpy().astype(np.float32)
            ww = np.where(sel.to_numpy(), ww, 0)
            assert ww.sum() > 0, ch
            w[c] = ww / ww.sum()
        self.chan_w = w

    def view(self, row: int, off: int, rc: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> (profile (350, 4) f16, profile mask (350,) bool = in loss, standardized counts (C,) f16), in view orientation."""
        assert 0 <= off <= SPAN - WINDOW
        p = np.array(self.profile[row, off:off + WINDOW])  # copy: mmap is read-only and torch.from_numpy rejects read-only arrays
        m = ~np.asarray(self.bench[row, off:off + WINDOW])
        z = (np.asarray(self.counts[row], np.float32) - self.mu) / self.sd
        if rc:
            p, m, z = p[::-1][:, CHAN_RC], m[::-1], z[self.col_rc]
        return np.ascontiguousarray(p), np.ascontiguousarray(m), z.astype(np.float16)

    def raw_counts(self, row: int) -> np.ndarray:
        """Reference-orientation log1p counts (C,) float32 (used in eval to pick active columns)."""
        return np.asarray(self.counts[row], np.float32)
