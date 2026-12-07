"""Functional-graph packing (AGENT.md 3.4, M1): focal + up to K partners as S = K+1 blocks of 350 bp.

PartnerGraph builds a CSR of train-split partners (excluding same-cluster partners); partner_sampling is type_uniform
or degree_balanced (exposure-balanced via balance_exposure). PackedDataset returns tokens, loss_mask, edge_type, feats,
present, plus optional evolutionary MSA (ortholog blocks, column features) and flank blocks (edge_type FLANK_EDGE, input only).
"""
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, Sampler

from glm import paths
from glm.data.biosample import BIOS_STATE_DIM
from glm.model.molhead import mol_targets
from glm.data.corpus import JITTER, SOFTMASK_BIT, WINDOW
from glm.data.dataset import WindowDataset
from glm.data.genome import N_TOKEN, repeat_stretch_mask, revcomp_tokens
from glm.data.node_features import feature_matrix
from glm.data.orthologs import GAP_TOKEN, OrthologStore, choose_species, window_stats

DATA = paths.DATA
ORTHOLOG_EDGE = 4
FLANK_EDGE = 5


def balance_exposure(src: np.ndarray, dst: np.ndarray, q: np.ndarray, is_train: np.ndarray, iters: int = 30) -> np.ndarray:
    """Per-element multiplier c so each element is drawn as a partner by train focals about equally often.
    Iterative proportional scaling (Sinkhorn-like); elements with no training exposure keep the initial 1/in-degree."""
    n = len(is_train)
    c = 1.0 / np.maximum(np.bincount(dst, minlength=n), 1)
    a = is_train[src].astype(np.float64)
    for _ in range(iters):
        x = q * c[dst]
        expo = np.bincount(dst, weights=a * x / np.bincount(src, weights=x, minlength=n)[src], minlength=n)
        hit = expo > 0
        c[hit] *= np.sqrt(expo[hit].mean() / expo[hit])
    return c


class PartnerGraph:
    def __init__(self, graph: str, corpus: str, dedup: str, edge_files: tuple[str, ...], sampling: str):
        assert sampling in ("type_uniform", "degree_balanced"), sampling
        self.sampling = sampling
        el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "split"])
        is_train = (el["split"] == "train").to_numpy()
        cluster = pl.read_parquet(DATA / "train" / dedup / "clusters.parquet", columns=["idx", "cluster"])["cluster"].to_numpy()
        # cis edge src/dst are UInt32 (from with_row_index), trans are Int64; unify dtype before concatenating
        schema = {"src": pl.Int64, "dst": pl.Int64, "edge_type": pl.Int8, "weight": pl.Float32}
        e = pl.concat([pl.read_parquet(DATA / "annot" / graph / f).cast(schema) for f in edge_files])
        src, dst = e["src"].to_numpy(), e["dst"].to_numpy()
        keep = is_train[dst] & (cluster[dst] != cluster[src])
        e = e.filter(pl.Series(keep))
        self.n_edges_dropped = int((~keep).sum())
        if sampling == "type_uniform":
            e = e.sort("src", "edge_type", "weight", descending=[False, False, True])
        else:
            q = pl.col("weight") / pl.col("weight").sum().over("src", "edge_type") / pl.col("edge_type").n_unique().over("src")
            e = (e.with_columns(q=q)
                 .group_by("src", "dst").agg(pl.col("q").sum(), pl.col("edge_type").sort_by("q", descending=True).first()))
            q, d = e["q"].to_numpy().astype(np.float64), e["dst"].to_numpy()
            c = balance_exposure(e["src"].to_numpy(), d, q, is_train)
            e = e.with_columns(weight=pl.Series(q * c[d])).sort("src", "weight", descending=[False, True])
        self.dst = e["dst"].to_numpy()
        self.etype = e["edge_type"].to_numpy().astype(np.int64) + 1
        self.weight = e["weight"].to_numpy().astype(np.float64)
        counts = np.bincount(e["src"].to_numpy(), minlength=el.height)
        self.off = np.concatenate([[0], np.cumsum(counts)])

    def neighbors(self, idx: int):
        lo, hi = self.off[idx], self.off[idx + 1]
        return self.dst[lo:hi], self.etype[lo:hi], self.weight[lo:hi]

    def sample(self, idx: int, k: int, rng: np.random.Generator) -> list[tuple[int, int]]:
        dst, et, w = self.neighbors(idx)
        if self.sampling == "degree_balanced":
            if min(k, len(dst)) == 0:  # focal only, or no partner
                return []
            j = rng.choice(len(dst), min(k, len(dst)), replace=False, p=w / w.sum())
            return [(int(dst[i]), int(et[i])) for i in j]
        avail = np.ones(len(dst), bool)
        out = []
        while len(out) < k and avail.any():
            t = rng.choice(np.unique(et[avail]))
            cand = np.flatnonzero(avail & (et == t))
            j = rng.choice(cand, p=w[cand] / w[cand].sum())
            out.append((int(dst[j]), int(t)))
            avail[j] = False
        return out

    def top(self, idx: int, k: int) -> list[tuple[int, int]]:
        dst, et, _ = self.neighbors(idx)  # type_uniform: sorted by (edge_type, weight desc); degree_balanced: by weight desc
        if self.sampling == "degree_balanced":
            return [(int(d), int(t)) for d, t in zip(dst[:k], et[:k])]
        per_type = [list(zip(dst[et == t], et[et == t])) for t in np.unique(et)]
        out = []
        while len(out) < k and any(per_type):
            for lst in per_type:
                if lst and len(out) < k:
                    d, t = lst.pop(0)
                    out.append((int(d), int(t)))
        return out


class PackedDataset(Dataset):
    """Sample by key = (index within split, n partners, with evo) chosen by BucketBatchSampler.
    Training samples partners at random, eval takes the deterministic top; no padding and no seg_valid.
    evo (optional): {store, n_orth, column, p_no_evo, p_col_species_drop}, store is an OrthologStore."""

    def __init__(self, windows: WindowDataset, graph: PartnerGraph, features: str, k: int, evo: dict | None = None,
                 store: OrthologStore | None = None, distill: dict | None = None, profile: dict | None = None, phylo: bool = False,
                 cons: np.ndarray | None = None, tx: dict | None = None, bios: dict | None = None, mol=None, cage=None, tf=None, agn: np.ndarray | None = None,
                 tss=None, site=None, atlas=None, txi=None):
        """Optional targets/conditions, each given in the same view as the focal: txi (tx initiation), cage/tf/tss/mol
        (molecular-head targets mol_z / mol_m), bios (cell-type condition), tx (gene-structure track), distill (soft targets),
        phylo (alignment columns), cons (phyloP labels), atlas (AG Atlas per-site targets; NaN = no loss)."""
        self.w, self.graph, self.k = windows, graph, k
        self.x, self.present = feature_matrix(features, profile)  # profile: optional activity-profile embedding group (feature_matrix)
        assert len(self.x) == len(windows.seq)
        assert (evo is None and distill is None and not phylo) == (store is None)
        self.evo, self.store, self.distill, self.phylo = evo, store, distill, phylo
        self.cons = cons
        self.tx = tx
        self.bios = bios
        self.mol, self.cage, self.tf, self.tss = mol, cage, tf, tss  # tss (E130+): binary TSS activity target, after TF
        self.site = site  # E128+: per-site molecular targets (glm.data.site_targets.SiteTable, single-sequence), per-position by view
        self.atlas = atlas
        self.txi = txi
        assert (cage is None and tf is None and tss is None and site is None and atlas is None and txi is None) or mol is not None
        assert txi is None or windows.flank == 0, "tx-initiation targets (E176) not yet used with flanks"
        if mol is not None:  # flanks allowed: molecular rows take flanks as input, the molecular head reads only the focal block (from 2026-11-27)
            assert k == 0, "molecular head not yet used with packing"
            assert site is None or windows.flank == 0, "per-site targets (E128) not yet used with flanks"
            assert len(windows.seq) >= mol.n_ccre, "first n_ccre corpus rows must be cCRE windows (D0 / D4 row order)"
        if atlas is not None:
            assert atlas.n_ccre <= len(windows.seq), "Atlas table has more rows than the corpus"
        if bios is not None:
            assert k == 0 and windows.flank == 0, "biosample condition not yet used with packing / flanks"
        if tx is not None:  # element hg38 coordinates (core window start win_start; the 450 bp span starts at win_start - JITTER)
            el = pl.read_parquet(Path(windows.corpus_dir) / "elements.parquet", columns=["idx", "chrom", "win_start"])
            assert (el["idx"].to_numpy() == np.arange(len(windows.seq))).all()
            assert windows.flank == 0, "gene-structure track not yet used with flanks"
            self.tx_chrom, self.tx_start = el["chrom"].to_numpy(), el["win_start"].to_numpy()
        if cons is not None:
            assert cons.shape == windows.seq.shape, f"conservation label shape {cons.shape} does not match corpus {windows.seq.shape}"
        self.agn = agn  # E120+: AG molecular-neutral site table (N, 450) uint8 (glm.data.ag_neutral); outputs agn (350,) in the focal view
        if agn is not None:
            assert agn.shape == windows.seq.shape and windows.flank == 0, f"AG neutral table shape {agn.shape} does not match corpus {windows.seq.shape}"
        if store is not None:
            assert len(store.orth) == len(windows.seq), "ortholog store and corpus row counts differ"
        self.flank = windows.flank
        if self.flank:
            assert self.flank == WINDOW, f"flank blocks must be {WINDOW} bp (got {self.flank})"
            assert evo is None, "flanks not yet used with evolutionary MSA (ortholog blocks / column features)"

    def __len__(self):
        return len(self.w)

    @property
    def rows(self):
        return self.w.rows

    @property
    def n_orth(self) -> int:
        return 0 if self.evo is None else self.evo["n_orth"]

    def max_partners(self) -> np.ndarray:
        """Max partners per sample (index within split) = min(K, available partners)."""
        return np.minimum(self.k, np.diff(self.graph.off)[self.w.rows])

    def n_flank(self) -> np.ndarray:
        """Flank blocks per sample (2 for flank corpora, else 0)."""
        return np.full(len(self), 2 if self.flank else 0, np.int64)

    def __getitem__(self, key):
        i, n_part, evo = key
        idx = int(self.w.rows[i])
        if self.w.train:
            rng = np.random.default_rng(np.random.randint(2**62))
            partners = self.graph.sample(idx, n_part, rng)
        else:
            rng = np.random.default_rng(idx)
            partners = self.graph.top(idx, n_part)
        assert len(partners) == n_part
        view = self.w.draw_view()
        focal = self.w.element(idx, view)
        orth = self.store.window(idx, view) if evo else None
        if orth is not None and self.w.train and self.evo["p_col_species_drop"] > 0:
            orth[rng.random(len(orth)) < self.evo["p_col_species_drop"]] = GAP_TOKEN
        out = pack(self.w, [(idx, 0)] + partners, self.x, self.present, focal=(*focal, self.x[idx], self.present[idx]),
                   orth=orth, evo=self.evo, rng=rng)
        del out["seg_valid"]
        if self.flank:
            add_flanks(out, *self.w.context(idx, view), self.x[idx], self.present[idx])
        if self.distill is not None or self.phylo:
            col = orth if orth is not None else self.store.window(idx, view)
            if self.distill is not None:
                out["distill_q"] = torch.from_numpy(distill_target(col, focal[0], self.distill))
            if self.phylo:
                out["phylo_col"] = torch.from_numpy(np.ascontiguousarray(col, dtype=np.uint8))
        if self.cons is not None:
            off, rc = view
            lab = np.asarray(self.cons[idx, off:off + WINDOW], dtype=np.float32)
            out["cons_lab"] = torch.from_numpy(np.ascontiguousarray(lab[::-1] if rc else lab))
        if self.agn is not None:
            off, rc = view
            a = np.array(self.agn[idx, off:off + WINDOW])  # copy (mmap is read-only; from_numpy would warn)
            out["agn"] = torch.from_numpy(np.ascontiguousarray(a[::-1]) if rc else a)
        if self.tx is not None:
            off, rc = view
            t = np.zeros(out["tokens"].numel(), np.uint8)
            if not (self.w.train and np.random.rand() < self.tx["p_drop"]):
                t[:WINDOW] = self.tx["track"].window(str(self.tx_chrom[idx]), int(self.tx_start[idx]) - JITTER + off, WINDOW, rc)
            out["tx"] = torch.from_numpy(t)
        if self.bios is not None:
            tab, n_seg = self.bios["table"], len(out["edge_type"])
            b, st = torch.zeros(n_seg, dtype=torch.int64), torch.zeros(n_seg, BIOS_STATE_DIM)
            if self.w.train and idx < tab.n_ccre and rng.random() < self.bios["p"]:
                col = tab.sample(idx, rng, self.bios["p_active"])
                b[0], st[0] = col + 1, torch.from_numpy(tab.state(idx, col))
            out["bios"], out["bios_state"] = b, st
        if self.mol is not None:
            z, m = mol_targets(self.mol, idx, self.cage, self.tf, self.tss)
            out["mol_z"], out["mol_m"] = torch.from_numpy(z), torch.from_numpy(m)
        if self.site is not None:  # E128: per-position targets in the focal view (SiteTable rows = corpus element ids)
            dn, dm, fp, fm = self.site.view(idx, *view)
            out["site_dn"], out["site_dm"] = torch.from_numpy(dn), torch.from_numpy(dm)
            out["site_fp"], out["site_fm"] = torch.from_numpy(fp), torch.from_numpy(fm)
        if self.atlas is not None:  # AG Atlas: per-position x alt slot x modality targets in the focal view (all NaN for conserved / excluded rows)
            out["atlas_y"] = torch.from_numpy(self.atlas.view(idx, *view))
        if self.txi is not None:  # tx initiation (E176): stranded profile and window counts in the focal view
            p, pm, z = self.txi.view(idx, *view)
            out["txi_prof"], out["txi_pm"], out["txi_cnt"] = torch.from_numpy(p), torch.from_numpy(pm), torch.from_numpy(z)
            out["txi_ok"] = torch.tensor(True)
        return out


def distill_target(col: np.ndarray, human: np.ndarray, cfg: dict) -> np.ndarray:
    """Soft targets for conservation distillation (350, 4) float32: q = (1 - lam_eff)*onehot(human) + lam_eff*p_col.
    p_col = base distribution over species_mask species plus pseudo counts; lam_eff = lam * n / (n + min_aligned).
    Positions where the human base is N get a uniform placeholder (no loss)."""
    o = col[cfg["species_mask"]]  # (S', 350)
    counts = np.stack([(o == b).sum(0) for b in range(4)], axis=1).astype(np.float32)  # (350, 4)
    n = counts.sum(1, keepdims=True)
    p_col = (counts + cfg["pseudo"] / 4) / (n + cfg["pseudo"])
    lam = cfg["lam"] * n / (n + cfg["min_aligned"])
    h = np.where(human < 4, human, 0)
    onehot = np.eye(4, dtype=np.float32)[h]
    q = (1 - lam) * onehot + lam * p_col
    q[human >= 4] = 0.25
    return q.astype(np.float32)


class OrthologWindows(Dataset):
    """Multi-species single-sequence samples (generalizes D3 mouse; no alignment at inference): per train human window,
    draw one species (coverage >= min_cov), take its gap-removed ortholog sequence over the 450 bp span and crop 350 bp.
    Repeats use the human soft-mask; N and padding have no loss. No node features (all null), no partners."""

    def __init__(self, windows: WindowDataset, store: OrthologStore, min_cov: float, n_feat: int, n_groups: int, rc_prob: float = 0.5):
        """n_feat / n_groups: node feature dim and group count (same as the human part, all null)."""
        assert windows.train
        self.w, self.store, self.rc_prob = windows, store, rc_prob
        self.n_feat, self.n_groups = n_feat, n_groups
        cov = np.asarray(store.stats_u8[windows.rows, :, 0]).astype(np.float32) / 255
        ok = (cov >= min_cov).any(1)
        self.rows = windows.rows[ok]
        self.min_cov = min_cov
        self.n_dropped = int((~ok).sum())
        self.flank = 0  # ortholog single-sequence samples have no flanks

    def n_flank(self) -> np.ndarray:
        return np.zeros(len(self.rows), np.int64)

    def __len__(self):
        return len(self.rows)

    def max_partners(self) -> np.ndarray:
        return np.zeros(len(self.rows), np.int64)

    def __getitem__(self, key):
        i, n_part, evo = key
        assert n_part == 0 and not evo
        idx = int(self.rows[i])
        rng = np.random.default_rng(np.random.randint(2**62))
        st = self.store.stats(idx)
        st[st[:, 0] < self.min_cov, 0] = 0  # species with insufficient coverage are not sampled
        k = int(choose_species(st, 1, rng)[0])
        o = np.asarray(self.store.orth[idx, k])  # (450,)
        soft = (self.w.span(idx) & SOFTMASK_BIT) > 0  # human 450 bp span (flanks removed for flank corpora)
        keep = o != GAP_TOKEN
        o, soft = o[keep].astype(np.int64), soft[keep]
        if len(o) < WINDOW:
            pad = WINDOW - len(o)
            o, soft = np.concatenate([o, np.full(pad, N_TOKEN)]), np.concatenate([soft, np.zeros(pad, bool)])
        off = rng.integers(0, len(o) - WINDOW + 1)
        tok, rep = o[off:off + WINDOW], repeat_stretch_mask(soft[off:off + WINDOW], self.w.min_stretch)
        if rng.random() < self.rc_prob:
            tok, rep = revcomp_tokens(tok), rep[::-1]
        lm = ~rep & (tok < 4)
        return {"tokens": torch.from_numpy(np.ascontiguousarray(tok)), "loss_mask": torch.from_numpy(np.ascontiguousarray(lm)),
                "edge_type": torch.zeros(1, dtype=torch.int64), "feats": torch.zeros(1, self.n_feat),
                "present": torch.zeros(1, self.n_groups, dtype=torch.bool)}


class NullWindows(Dataset):
    """Null-mode samples (E021): human train windows, single window, all-null node features (= uncond scoring input).
    Trains the null mode without D4 conserved windows / orthologs. Key as in PackedDataset, partner count always 0."""

    def __init__(self, human: PackedDataset):
        assert human.w.train and human.evo is None and human.distill is None
        self.human = human
        self.flank = human.flank

    def n_flank(self) -> np.ndarray:
        return self.human.n_flank()

    def __len__(self):
        return len(self.human)

    @property
    def rows(self):
        return self.human.rows

    def max_partners(self) -> np.ndarray:
        return np.zeros(len(self), np.int64)

    def __getitem__(self, key):
        i, n_part, evo = key
        assert n_part == 0 and not evo
        out = self.human[(i, 0, False)]
        out["feats"].zero_()
        out["present"].zero_()
        if "bios" in out:
            out["bios"].zero_()
            out["bios_state"].zero_()
        return out


class SpeciesConcat(Dataset):
    """Multi-species concatenation (D3+): parts[0] human, parts[1] mouse, then optional OrthologWindows / NullWindows.
    Indices are contiguous over parts; each species uses its own corpus, graph and features (partners within species).
    Adds species = species[part] (default = part index)."""

    def __init__(self, parts: list, distill: bool = False, species: list[int] | None = None, phylo_species: int = 0, cons: bool = False,
                 tx: bool = False, bios: bool = False, mol_out: int = 0, agn: bool = False, site_dn: int = 0, atlas_mods: int = 0,
                 txi: tuple[int, int] = (0, 0)):
        """parts: PackedDataset, OrthologWindows or NullWindows. When the human part has extra targets (mol, distill, phylo,
        cons, ...), the other parts are padded with neutral values and masks set so they contribute no loss."""
        self.parts, self.distill, self.phylo_species, self.cons = parts, distill, phylo_species, cons
        self.tx = tx  # True if the human part has a gene-structure track; other parts padded with 0 (intergenic / unannotated)
        self.bios = bios  # True if the human part has a biosample condition; other parts padded with 0 (no biosample)
        self.mol_out = mol_out
        self.site_dn = site_dn  # >0 if the human part has per-site targets (E128); other parts padded with 0, mask all False
        self.atlas_mods = atlas_mods  # >0 if the human part has Atlas targets atlas_y; other parts padded with NaN (no loss)
        self.txi = txi  # (profile channels, count columns); >0 if human part has tx-initiation targets (E176); others padded with 0, txi_ok = False
        self.agn = agn  # True if the human part has the AG neutral table agn; other parts padded with 255 (uncovered: no softening)
        self.species = list(range(len(parts))) if species is None else species
        assert len(self.species) == len(parts)
        self.off = np.cumsum([0] + [len(p) for p in parts])
        self.with_offset = any(p.flank for p in parts)  # if any part has flanks, every sample gets seg_offset (0 when no flanks)

    def __len__(self):
        return int(self.off[-1])

    def max_partners(self) -> np.ndarray:
        return np.concatenate([p.max_partners() for p in self.parts])

    def n_flank(self) -> np.ndarray:
        return np.concatenate([p.n_flank() for p in self.parts])

    def __getitem__(self, key):
        i, n_part, evo = key
        sp = int(np.searchsorted(self.off, i, side="right")) - 1
        assert not evo, "multi-species concatenation (D3) does not support evolutionary MSA yet"
        out = self.parts[sp][(i - int(self.off[sp]), n_part, evo)]
        out["species"] = torch.tensor(self.species[sp])
        if self.distill and "distill_q" not in out:
            t = out["tokens"][:WINDOW]
            out["distill_q"] = torch.nn.functional.one_hot(torch.where(t < 4, t, 0), 4).float()
        if self.phylo_species and "phylo_col" not in out:
            out["phylo_col"] = torch.full((self.phylo_species, WINDOW), GAP_TOKEN, dtype=torch.uint8)
        if self.cons and "cons_lab" not in out:
            out["cons_lab"] = torch.full((WINDOW,), float("nan"))
        if self.tx and "tx" not in out:
            out["tx"] = torch.zeros(out["tokens"].numel(), dtype=torch.uint8)
        if self.bios and "bios" not in out:
            out["bios"] = torch.zeros(len(out["edge_type"]), dtype=torch.int64)
            out["bios_state"] = torch.zeros(len(out["edge_type"]), BIOS_STATE_DIM)
        if self.agn and "agn" not in out:
            out["agn"] = torch.full((WINDOW,), 255, dtype=torch.uint8)
        if self.mol_out and "mol_z" not in out:
            out["mol_z"], out["mol_m"] = torch.zeros(self.mol_out), torch.zeros(self.mol_out, dtype=torch.bool)
        if self.with_offset and "seg_offset" not in out:
            out["seg_offset"] = torch.zeros(len(out["edge_type"]), dtype=torch.int64)
        if self.site_dn and "site_dn" not in out:
            out["site_dn"], out["site_dm"] = torch.zeros(WINDOW, self.site_dn, dtype=torch.float16), torch.zeros(WINDOW, dtype=torch.bool)
            out["site_fp"], out["site_fm"] = torch.zeros(WINDOW, dtype=torch.float16), torch.zeros(WINDOW, dtype=torch.bool)
        if self.atlas_mods and "atlas_y" not in out:
            out["atlas_y"] = torch.full((WINDOW, 3, self.atlas_mods), float("nan"), dtype=torch.float16)
        if self.txi[0] and "txi_prof" not in out:
            out["txi_prof"] = torch.zeros(WINDOW, self.txi[0], dtype=torch.float16)
            out["txi_pm"] = torch.zeros(WINDOW, dtype=torch.bool)
            out["txi_cnt"] = torch.zeros(self.txi[1], dtype=torch.float16)
            out["txi_ok"] = torch.tensor(False)
        return out


class BucketBatchSampler(Sampler):
    """Batches share the same block count (no padding, no attention mask); batch size = tokens_per_rank // (s * WINDOW).
    Key = (index, n partners, with evo); s = 1 + partners + evo * n_orth (+ n_flank, which does not count toward tokens).
    Training draws num_samples by weight per epoch (p_single: no partners, p_no_evo: no evo) and deals batches to ranks;
    eval uses given indices with full partners and evo_eval. has_evo = False disables evo."""

    def __init__(self, max_partners: np.ndarray, tokens_per_rank: int, rank: int, world: int, seed: int, train: bool,
                 weights: np.ndarray | None = None, num_samples: int | None = None, p_single: float = 0.0,
                 indices: np.ndarray | None = None, n_orth: int = 0, has_evo: bool = False, p_no_evo: float = 0.0,
                 evo_eval: bool = False, n_flank: np.ndarray | None = None):
        self.max_partners, self.tokens_per_rank = max_partners, tokens_per_rank
        self.n_flank = np.zeros(len(max_partners), np.int64) if n_flank is None else n_flank
        assert len(self.n_flank) == len(max_partners)
        self.rank, self.world, self.seed, self.train = rank, world, seed, train
        self.weights, self.num_samples, self.p_single, self.indices = weights, num_samples, p_single, indices
        self.n_orth, self.has_evo, self.p_no_evo, self.evo_eval = n_orth, has_evo, p_no_evo, evo_eval
        self.set_epoch(0)

    def set_epoch(self, epoch: int):
        rng = np.random.default_rng(self.seed * 100_003 + epoch)
        if self.train:
            pos = rng.choice(len(self.max_partners), self.num_samples, replace=True, p=self.weights / self.weights.sum())
            n_part = np.where(rng.random(len(pos)) < self.p_single, 0, self.max_partners[pos])
            # models without evo draw no extra random numbers, keeping the earlier sampling sequence (E003-E006 resumes unchanged)
            evo = rng.random(len(pos)) >= self.p_no_evo if self.has_evo else np.zeros(len(pos), bool)
        else:
            pos = self.indices
            n_part = self.max_partners[pos]
            evo = np.full(len(pos), self.has_evo and self.evo_eval)
        fl = self.n_flank[pos]
        seg = 1 + n_part + evo * self.n_orth + fl
        batches = []
        for s, f in sorted(set(zip(seg.tolist(), fl.tolist()))):
            members = np.flatnonzero((seg == s) & (fl == f))
            if self.train:
                members = rng.permutation(members)
            bs = max(1, self.tokens_per_rank // ((int(s) - int(f)) * WINDOW))
            batches += [[(int(pos[m]), int(n_part[m]), bool(evo[m])) for m in members[j:j + bs]]
                        for j in range(0, len(members), bs)
                        if not self.train or j + bs <= len(members)]  # training keeps full batches only: one shape per block count, so torch.compile needs no dynamic shapes
        if self.train:
            batches = [batches[j] for j in rng.permutation(len(batches))]
            batches = batches[:len(batches) // self.world * self.world]
        self.batches = batches[self.rank::self.world]

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)


def add_flanks(out: dict, left: np.ndarray, right: np.ndarray, feats: np.ndarray, pres: np.ndarray) -> dict:
    """Append left/right flank blocks (WINDOW tokens each) to pack output: edge_type = FLANK_EDGE, features as focal,
    loss_mask all False; seg_offset 0 for existing blocks, -WINDOW / +WINDOW for flanks (RoPE continuous with the core)."""
    assert len(left) == len(right) == WINDOW and "seg_offset" not in out
    n = len(out["edge_type"])
    out["tokens"] = torch.cat([out["tokens"], torch.from_numpy(np.concatenate([left, right]).astype(np.int64))])
    out["loss_mask"] = torch.cat([out["loss_mask"], torch.zeros(2 * WINDOW, dtype=torch.bool)])
    out["edge_type"] = torch.cat([out["edge_type"], torch.full((2,), FLANK_EDGE, dtype=torch.int64)])
    out["feats"] = torch.cat([out["feats"], torch.from_numpy(np.stack([feats, feats]).astype(np.float32))])
    out["present"] = torch.cat([out["present"], torch.from_numpy(np.stack([pres, pres]))])
    if "seg_valid" in out:
        out["seg_valid"] = torch.cat([out["seg_valid"], torch.ones(2, dtype=torch.bool)])
    if "orth_species" in out:
        out["orth_species"] = torch.cat([out["orth_species"], torch.zeros(2, dtype=torch.int64)])
    out["seg_offset"] = torch.tensor([0] * n + [-WINDOW, WINDOW], dtype=torch.int64)
    return out


def pack(windows: WindowDataset, segs: list[tuple[int, int]], x: np.ndarray, present: np.ndarray,
         focal: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], n_pad: int = 0,
         orth: np.ndarray | None = None, evo: dict | None = None, rng: np.random.Generator | None = None) -> dict:
    """segs: [(element idx, edge_type)], first is the focal (idx may be -1: variant outside cCREs).
    focal = (tokens, loss_mask, feats, present); partners come from windows.element; n_pad padding blocks (seg_valid False).
    With evo, also outputs orth_species / col / col_present; orth (n_species, 350) are ortholog tokens in the focal view,
    None means no evo info. With evo, n_orth species are drawn as ortholog blocks (ORTHOLOG_EDGE); column features only for focal."""
    f_tok, f_lm, f_x, f_p = focal
    blocks = [(f_tok, f_lm, f_x, f_p, 0, 0)]
    no_x, no_p = np.zeros(x.shape[1], np.float32), np.zeros(present.shape[1], bool)
    if orth is not None and evo["n_orth"] > 0:
        repeat = ~f_lm & (f_tok != N_TOKEN)  # focal positions without loss that are not N = repeats
        for k in choose_species(window_stats(orth, f_tok), evo["n_orth"], rng):
            o = orth[k].astype(np.int64)
            blocks.append((o, (o < 4) & ~repeat, no_x, no_p, ORTHOLOG_EDGE, int(k) + 1))
    for idx, t in segs[1:]:
        tok, lm = windows.element(idx)
        blocks.append((tok, lm, x[idx], present[idx], t, 0))
    s = len(blocks) + n_pad
    tokens = np.full((s, WINDOW), N_TOKEN, dtype=np.int64)
    loss_mask = np.zeros((s, WINDOW), bool)
    feats = np.zeros((s, x.shape[1]), np.float32)
    pres = np.zeros((s, present.shape[1]), bool)
    edge_type = np.zeros(s, np.int64)
    orth_species = np.zeros(s, np.int64)
    seg_valid = np.zeros(s, bool)
    for j, (tok, lm, fx, fp, t, sp) in enumerate(blocks):
        tokens[j], loss_mask[j], feats[j], pres[j], edge_type[j], orth_species[j], seg_valid[j] = tok, lm, fx, fp, t, sp, True
    out = {"tokens": torch.from_numpy(tokens.reshape(-1)), "loss_mask": torch.from_numpy(loss_mask.reshape(-1)),
           "seg_valid": torch.from_numpy(seg_valid), "edge_type": torch.from_numpy(edge_type),
           "feats": torch.from_numpy(feats), "present": torch.from_numpy(pres)}
    if evo is not None:
        out["orth_species"] = torch.from_numpy(orth_species)
        n_sp = evo["n_species"]
        col = np.full((WINDOW, n_sp), GAP_TOKEN, np.uint8) if orth is None or not evo["column"] else np.ascontiguousarray(orth.T)
        out["col"] = torch.from_numpy(col)
        out["col_present"] = torch.tensor(orth is not None and evo["column"])
    return out
