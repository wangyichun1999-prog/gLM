"""G1a training samples (GPN-Star backbone + molecular-conditioning fine-tuning, glm.train.gpnstar_ft).
Mixes GPN-Star-style conserved windows (star, null features, neutral-target randomization) with cCRE-centred windows
(ccre, with node features or null); per-sample MSA, target rows, masking and loss weights follow GPN-Star's train.py.
"""
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, Sampler

from glm import paths
from glm.data.msa import COMPLEMENT, GAP, MASK, open_stores, read_msa
from glm.data.node_features import feature_matrix

DATA = paths.DATA
WINDOW, JITTER = 256, 50
STAR, CCRE = 0, 1


def max_smooth(x: np.ndarray, k: int = 7) -> np.ndarray:
    """k bp sliding max over the last axis of (..., L), zero-padded at both ends (gpn.star.utils.max_smooth)."""
    pad = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(k // 2, k // 2)])
    return np.lib.stride_tricks.sliding_window_view(pad, k, axis=-1).max(-1)


class Corpus:
    """Coordinates and tracks (memmap) of one corpus. star: one fixed window per row; ccre: a 356 bp track span per row, 256 bp taken at training."""

    def __init__(self, name: str, kind: int, split: str = "all"):
        d = Path(name) if name.startswith("/") else DATA / "train" / name  # absolute path = small smoke-test corpus
        t = pl.read_parquet(d / ("windows.parquet" if kind == STAR else "elements.parquet"))
        self.kind = kind
        self.rows = np.arange(t.height) if split == "all" else np.flatnonzero(t["split"].to_numpy() == split)
        self.chrom = t["chrom"].to_numpy()
        self.idx = t["idx"].to_numpy()  # ccre: D0 / D4 element id = node-feature row (differs from row number for small corpora)
        self.start = (t["start"] if kind == STAR else t["span_start"]).to_numpy().astype(np.int64)
        self.phylop = np.load(d / "phylop.f16.npy", mmap_mode="r")
        self.phastcons = np.load(d / "phastcons.u8.npy", mmap_mode="r")
        self.lower = np.load(d / "lower.u1.npy", mmap_mode="r")
        self.width = WINDOW if kind == STAR else WINDOW + 2 * JITTER
        assert self.phylop.shape == (t.height, self.width), (name, self.phylop.shape)

    def __len__(self):
        return len(self.rows)


class G1Dataset(Dataset):
    """key = (kind, corpus row, seed) (from MixSampler). cfg: the data block of the training config (see glm.train.gpnstar_ft)."""

    def __init__(self, cfg: dict, clade_labels: np.ndarray, split: str = "all", train: bool = True):
        self.cfg, self.train = cfg, train
        self.star = Corpus(cfg["star_corpus"], STAR, split)
        self.ccre = Corpus(cfg["ccre_corpus"], CCRE, split)
        self.x, self.present = feature_matrix(cfg["features"])
        assert self.ccre.idx.max() < len(self.x), "cCRE corpus element ids exceed the node-feature table"
        self.labels = np.asarray(clade_labels)
        self.n_clades = int(self.labels.max()) + 1
        self.members = [np.flatnonzero(self.labels == k) for k in range(self.n_clades)]
        self.members_nonhuman = [m[m != 0] for m in self.members]
        self.msa_root = Path(cfg["msa_root"])
        self._stores = None

    def stores(self):
        if self._stores is None:  # opened separately in each DataLoader worker
            self._stores = open_stores(self.msa_root)
        return self._stores

    def __len__(self):
        return len(self.star) + len(self.ccre)

    def __getitem__(self, key):
        kind, i, seed = key
        rng = np.random.default_rng(seed)
        c = self.cfg
        corp = self.star if kind == STAR else self.ccre
        row = int(corp.rows[i])
        off = int(rng.integers(0, 2 * JITTER + 1)) if (kind == CCRE and self.train) else (JITTER if kind == CCRE else 0)
        start = int(corp.start[row]) + off
        msa = read_msa(self.stores(), str(corp.chrom[row]), start, start + WINDOW)  # (L, N)
        phylop = np.asarray(corp.phylop[row], np.float32)
        phast = np.asarray(corp.phastcons[row], np.float32) / 255
        lower = np.asarray(corp.lower[row])
        phast_s = max_smooth(phast)[off:off + WINDOW]  # smooth the stored full span, then slice (for star, same as original zero-padded smoothing in the window)
        phylop, lower = phylop[off:off + WINDOW], lower[off:off + WINDOW]
        if rng.random() < 0.5:  # reverse complement
            msa = COMPLEMENT[msa[::-1]]
            phylop, lower, phast_s = phylop[::-1], lower[::-1], phast_s[::-1]
        # target rows: human + n_targets - 1 clades (without replacement), one non-human species each
        n_t = c["n_targets"]
        clades = rng.choice(self.n_clades, n_t - 1, replace=False)
        tgt = np.concatenate([[0], [rng.choice(self.members_nonhuman[k]) for k in clades]]).astype(np.int64)
        inp = msa[:, tgt].copy()  # (L, T)
        tgt_clade = self.labels[tgt]
        sel = (rng.random((WINDOW, self.n_clades)) < c["mask_prob"])[:, tgt_clade] & (inp != GAP)  # (L, T)
        labels = np.where(sel, inp.astype(np.int64), -100)
        has_feat = kind == CCRE and rng.random() >= c["p_null"]
        as_star = kind == STAR or (c["ccre_null_as_star"] and not has_feat)  # null-mode cCRE windows train on the GPN-Star objective
        if (as_star or (kind == CCRE and c["ccre_flip"])) and c["flip_nonconserved"] > 0:  # ccre_flip: randomize neutral targets in all cCRE windows (features or null)
            flip = ((phast_s < c["flip_nonconserved"]) & (rng.random(WINDOW) < 0.5))[:, None] & sel
            labels = np.where(flip, rng.integers(1, 5, labels.shape), labels)
        inp[sel & (rng.random(sel.shape) < 0.9)] = MASK
        src = msa.copy()
        clade_mask = np.zeros((WINDOW, self.n_clades), bool)
        for j in range(n_t):
            clade_mask[:, tgt_clade[j]] |= sel[:, j]
        src[clade_mask[:, self.labels]] = MASK
        w = np.where(lower, 0.1, 1.0)
        if as_star or c["ccre_weight"] == "conservation":
            w = w * np.fmax(phylop, 1.0) * (0.1 + phast_s)  # np.fmax ignores NaN (missing phyloP counts as 1, as in the original)
        else:
            assert c["ccre_weight"] == "uniform", c["ccre_weight"]
        if has_feat:
            feats, pres = self.x[self.ccre.idx[row]], self.present[self.ccre.idx[row]]
        else:
            feats, pres = np.zeros(self.x.shape[1], np.float32), np.zeros(self.present.shape[1], bool)
        return {"input_ids": torch.from_numpy(inp), "source_ids": torch.from_numpy(np.ascontiguousarray(src)),
                "target_species": torch.from_numpy(tgt), "labels": torch.from_numpy(labels),
                "weight": torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)), "kind": torch.tensor(kind),
                "feats": torch.from_numpy(np.asarray(feats, np.float32)), "present": torch.from_numpy(np.asarray(pres))}


class MixSampler(Sampler):
    """Infinite sampler of (kind, row, seed): star window with prob p_star, else cCRE window, each uniform; per-rank RNG.
    fixed=True (validation) yields a fixed set (first n_val, half star / half ccre, fixed seeds)."""

    def __init__(self, n_star: int, n_ccre: int, p_star: float, seed: int, rank: int, fixed: int = 0):
        self.n_star, self.n_ccre, self.p_star, self.fixed = n_star, n_ccre, p_star, fixed
        self.rng = np.random.default_rng([seed, rank])

    def __len__(self):
        return self.fixed if self.fixed else 2 ** 62

    def __iter__(self):
        if self.fixed:
            r = np.random.default_rng(12345)
            half = self.fixed // 2
            for kind, n, m in ((STAR, self.n_star, half), (CCRE, self.n_ccre, self.fixed - half)):
                for i, s in zip(r.choice(n, m, replace=False), r.integers(0, 2 ** 62, m)):
                    yield kind, int(i), int(s)
            return
        while True:
            kind = STAR if self.rng.random() < self.p_star else CCRE
            yield kind, int(self.rng.integers(self.n_star if kind == STAR else self.n_ccre)), int(self.rng.integers(2 ** 62))
