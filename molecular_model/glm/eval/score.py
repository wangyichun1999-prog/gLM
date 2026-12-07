"""Variant scoring: variant-centered window ([pos0 - W//2, pos0 + W//2), variant at index W//2, as in DART-Eval),
variant site replaced by MASK, LLR = log p(alt) - log p(ref); forward and reverse complement are averaged.
"""
import numpy as np
import polars as pl
import torch

from glm import paths
from glm.data.biosample import BIOS_STATE_DIM
from glm.data.genome import BASE_INDEX, MASK_TOKEN, Genome, encode, revcomp_tokens
from glm.data.node_features import feature_groups, feature_matrix
from glm.data.orthologs import revcomp
from glm.data.packing import add_flanks, pack
from glm.data.tx_track import flip_strand
from glm.model.molhead import effective_n, factor_loglik, mol_targets, normal_points
from glm.model.phylo import f81_params
from glm.data.corpus import WINDOW

NB_WIDTHS = (5, 25)  # neighbourhood log mu of the phylo head: 1..w bp on each side of the variant
NB_MAX = max(NB_WIDTHS)


def variant_windows(genome: Genome, v: pl.DataFrame, window: int) -> np.ndarray:
    c = window // 2
    tokens = np.stack([encode(genome.fetch(ch, p - 1 - c, p - 1 - c + window)) for ch, p in zip(v["chrom"], v["pos"])])
    ref = np.array([BASE_INDEX[r] for r in v["ref"]])
    bad = (tokens[:, c] != ref).sum()
    assert bad == 0, f"{bad} window center bases disagree with ref"
    return tokens


@torch.no_grad()
def _masked_logp(model, tokens: np.ndarray, center: int, batch_size: int, device: str, dtype: torch.dtype) -> np.ndarray:
    out = []
    for i in range(0, len(tokens), batch_size):
        x = torch.from_numpy(tokens[i:i + batch_size]).to(device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            logits = model(x)[:, center].float()
        out.append(torch.log_softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out)


def score_llr(model, genome: Genome, v: pl.DataFrame, window: int = 350, batch_size: int = 512,
              device: str = "cuda", dtype: torch.dtype = torch.float32) -> pl.DataFrame:
    model = model.to(device).eval()
    c = window // 2
    tokens = variant_windows(genome, v, window)
    tokens[:, c] = MASK_TOKEN
    ref = np.array([BASE_INDEX[r] for r in v["ref"]])
    alt = np.array([BASE_INDEX[a] for a in v["alt"]])
    rows = np.arange(len(ref))
    lp_f = _masked_logp(model, tokens, c, batch_size, device, dtype)
    lp_r = _masked_logp(model, revcomp_tokens(tokens), window - 1 - c, batch_size, device, dtype)
    llr_f = lp_f[rows, alt] - lp_f[rows, ref]
    llr_r = lp_r[rows, 3 - alt] - lp_r[rows, 3 - ref]
    return v.select("chrom", "pos", "ref", "alt").with_columns(
        llr_fwd=pl.Series(llr_f), llr_rc=pl.Series(llr_r), llr=pl.Series((llr_f + llr_r) / 2),
        logp_ref_fwd=pl.Series(lp_f[rows, ref]),
    )


@torch.no_grad()
def packed_inputs(genome: Genome, v: pl.DataFrame, packer, window: int = 350, batch_size: int = 64,
                  uncond: bool = True, orth: np.ndarray | None = None, ref_visible: bool = False) -> tuple[dict, np.ndarray]:
    """Assemble scoring inputs for a conditioned model (CPU only, model-independent, so QuickEval can cache them).
    In a cCRE: focal = variant-centered window + the element's z_local, partners = deterministic top-K neighbours; otherwise
    single window + all-null features. Optional passes: uncond (null features), noevo (MSA models), flanks (long context),
    refvis (variant site unmasked, for phylo heads). Batches are grouped by segment count (no padding).
    Returns ({pass name: (variant position in focal, [(variant rows, batch)])}, n_partners)."""
    c = window // 2
    fl = packer.flank
    full = variant_windows(genome, v, window + 2 * fl)
    full_ref = full.copy()
    full[:, fl + c] = MASK_TOKEN
    full_rc = revcomp_tokens(full)
    tokens = full[:, fl:fl + window]
    ctx = {"fwd": (full[:, :fl], full[:, fl + window:]), "rc": (full_rc[:, :fl], full_rc[:, fl + window:])} if fl else {"fwd": None, "rc": None}
    focal_idx = packer.element_index(v)
    n_partners = np.array([packer.n_partners(i) for i in focal_idx])
    has_evo = packer.evo is not None
    assert (orth is not None) == has_evo, "orth must be given iff the model is an evolutionary-MSA model"
    n_orth = packer.evo["n_orth"] if has_evo else 0

    tx_fwd = None
    if packer.tx is not None:  # gene-structure track: classes of variant window [pos0 - c, pos0 - c + window) (forward view); rc pass reverses and swaps strands
        assert fl == 0, "gene-structure track has not been used with flanks yet"
        tx_fwd = np.stack([packer.tx.window(ch, p - 1 - c, window) for ch, p in zip(v["chrom"].to_list(), v["pos"].to_list())])

    def batches(tok: np.ndarray, conditioned: bool, o: np.ndarray | None, flanks: tuple | None, txw: np.ndarray | None = None) -> list:
        assert (flanks is not None) == (fl > 0)
        n_seg = 1 + n_partners + (n_orth if o is not None else 0) if conditioned else np.ones(len(tok), int)
        out = []
        for s in np.unique(n_seg):
            group = np.flatnonzero(n_seg == s)
            bs = batch_size * (packer.k + 1) // s
            for i in range(0, len(group), bs):
                js = group[i:i + bs]
                items = [packer.item(tok[j], focal_idx[j] if conditioned else -1, None if o is None else o[j], seed=int(j),
                                     flanks=None if flanks is None else (flanks[0][j], flanks[1][j]))
                         for j in js]
                assert all(it["seg_valid"].all() for it in items)
                b = {"tokens": torch.stack([it["tokens"] for it in items]).to(torch.uint8),
                     **{k: torch.stack([it[k] for it in items]) for k in items[0] if k not in ("tokens", "loss_mask", "seg_valid")}}
                if packer.tx is not None:
                    t = np.zeros(b["tokens"].shape, np.uint8)
                    if txw is not None:
                        t[:, :window] = txw[js]
                    b["tx"] = torch.from_numpy(t)
                out.append((js, b))
        return out

    orth_rc = None if orth is None else revcomp(np.ascontiguousarray(orth))
    tokens_rc = full_rc[:, fl:fl + window]
    tx_rc = None if tx_fwd is None else flip_strand(tx_fwd)
    passes = {"fwd": (c, batches(tokens, True, orth, ctx["fwd"], tx_fwd)), "rc": (window - 1 - c, batches(tokens_rc, True, orth_rc, ctx["rc"], tx_rc))}
    if uncond:  # since 2026-11-24 uncond is also stranded (E110: forward-only gave noisy PMI outside cCREs)
        passes["uncond"] = (c, batches(tokens, False, None, ctx["fwd"]))
        passes["uncond_rc"] = (window - 1 - c, batches(tokens_rc, False, None, ctx["rc"]))
        if has_evo:
            passes["noevo"] = (c, batches(tokens, True, None, ctx["fwd"], tx_fwd))
    if ref_visible:
        assert not has_evo, "refvis phylo readout is only for models scored without evolutionary input"
        ctx_ref = (full_ref[:, :fl], full_ref[:, fl + window:]) if fl else None
        passes["refvis"] = (c, batches(full_ref[:, fl:fl + window], True, None, ctx_ref, tx_fwd))
        passes["refvis_uncond"] = (c, batches(full_ref[:, fl:fl + window], False, None, ctx_ref))
    return passes, n_partners


@torch.no_grad()
def run_packed(model, passes: dict, v: pl.DataFrame, device: str, dtype: torch.dtype) -> tuple[dict, dict]:
    """Run the model on each pass of packed_inputs; returns ({pass: per-variant LLR}, {pass: log p at the variant (n, 4)}), rc mapped back.
    Phylo-head models also store lps["phylo:<pass>"] (n, heads, 5), lps["phylonb:<pass>"] (mean neighbourhood log mu over 1..w bp)
    and lps["phylonbr:<pass>"] (mean neighbourhood log rate of leaving the reference base)."""
    n_ph = getattr(model.cfg, "phylo_heads", 0)
    n_cs = getattr(model.cfg, "cons_scales", 0)  # conservation head: lps["cons:<pass>"] = per-scale (mean, log variance) at the variant, (n, scales, 2)
    model = model.to(device).eval()
    ref = np.array([BASE_INDEX[r] for r in v["ref"]])
    alt = np.array([BASE_INDEX[a] for a in v["alt"]])
    rows = np.arange(len(ref))
    out, lps = {}, {}
    for name, (center, batches) in passes.items():
        lp = np.empty((len(ref), 4), np.float32)
        ph = np.empty((len(ref), n_ph, 5), np.float32) if n_ph else None
        nb = np.empty((len(ref), n_ph, len(NB_WIDTHS)), np.float32) if n_ph else None
        nbr = np.empty((len(ref), n_ph, len(NB_WIDTHS)), np.float32) if n_ph else None
        cs = np.empty((len(ref), n_cs, 2), np.float32) if n_cs else None
        for js, b in batches:
            b = {k: x.to(device, non_blocking=True) for k, x in b.items()}
            with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                res = model(b["tokens"].long(), **{k: x for k, x in b.items() if k != "tokens"}, **({"return_phylo": True} if n_ph else {}),
                            **({"return_cons": True} if n_cs else {}))
            if n_ph or n_cs:
                logits, *aux = res
                ph_res = aux.pop(0) if n_ph else None
                cs_res = aux.pop(0) if n_cs else None
            else:
                logits = res
            if n_cs:
                cs[js] = cs_res[:, center].float().view(-1, n_cs, 2).cpu().numpy()  # phyloP is strand-independent, no rc swap
            lp[js] = torch.log_softmax(logits[:, center].float(), dim=-1).cpu().numpy()
            if n_ph:
                ph[js] = ph_res[:, center].float().view(-1, n_ph, 5).cpu().numpy()
                w_out = ph_res[:, center - NB_MAX:center + NB_MAX + 1].float().view(len(js), -1, n_ph, 5)
                lm = torch.nn.functional.softplus(w_out[..., 4]).log()
                off = torch.arange(-NB_MAX, NB_MAX + 1, device=lm.device).abs()
                nb[js] = torch.stack([lm[:, (off >= 1) & (off <= w)].mean(1) for w in NB_WIDTHS], -1).cpu().numpy()
                # rate of leaving the reference base log(beta*mu*(1 - pi_ref)) (E042); neighbours are unmasked, so the reference is the input token
                logpi, mu, beta = f81_params(w_out)
                tok = b["tokens"][:, center - NB_MAX:center + NB_MAX + 1].long().clamp(max=3)[:, :, None, None].expand(-1, -1, n_ph, 1)
                lr = beta.log() + mu.clamp(min=1e-8).log() + torch.log1p(-logpi.gather(-1, tok)[..., 0].exp().clamp(max=1 - 1e-6))
                nbr[js] = torch.stack([lr[:, (off >= 1) & (off <= w)].mean(1) for w in NB_WIDTHS], -1).cpu().numpy()
        lp = lp[:, ::-1] if name in ("rc", "uncond_rc") else lp  # rc base b corresponds to forward base 3 - b
        if n_ph:
            if name == "rc":
                ph = np.concatenate([ph[..., 3::-1], ph[..., 4:]], axis=-1)
            lps[f"phylo:{name}"], lps[f"phylonb:{name}"], lps[f"phylonbr:{name}"] = ph, nb, nbr
        if n_cs:
            lps[f"cons:{name}"] = cs
        out[name], lps[name] = lp[rows, alt] - lp[rows, ref], lp
    return out, lps


def score_llr_packed(model, genome: Genome, v: pl.DataFrame, packer, window: int = 350,
                     batch_size: int = 64, device: str = "cuda", dtype: torch.dtype = torch.float32,
                     orth: np.ndarray | None = None) -> pl.DataFrame:
    """Score a conditioned model (CondLM): llr = mean of forward and rc; llr_uncond = single window + null features (stranded); pmi = llr - llr_uncond.
    Molecular-head models also output mol and molecular diagnostics (see score_mol); MSA models also output llr_noevo.
    Site confidence: logp_ref / entropy at the masked site (conditioned), and logp_ref_uncond / entropy_uncond (null mode)."""
    n_ph = getattr(model.cfg, "phylo_heads", 0)
    n_cs = getattr(model.cfg, "cons_scales", 0)
    passes, n_partners = packed_inputs(genome, v, packer, window, batch_size, uncond=True, orth=orth, ref_visible=n_ph > 0 or n_cs > 0)
    r, lps = run_packed(model, passes, v, device, dtype)
    llr = (r["fwd"] + r["rc"]) / 2
    llr_unc = (r["uncond"] + r["uncond_rc"]) / 2
    extra = {"llr_noevo": pl.Series(r["noevo"])} if "noevo" in r else {}
    rows = np.arange(v.height)
    ref = np.array([BASE_INDEX[b] for b in v["ref"]])
    ent = {k: -(np.exp(x) * x).sum(1) for k, x in lps.items() if not k.startswith(("phylo", "cons"))}
    if getattr(model.cfg, "mol_out", 0) > 0:
        extra |= {k: pl.Series(x) for k, x in score_mol(model, genome, v, packer, device=device, dtype=dtype).items()}
    extra |= {"logp_ref": pl.Series((lps["fwd"][rows, ref] + lps["rc"][rows, ref]) / 2), "entropy": pl.Series((ent["fwd"] + ent["rc"]) / 2),
              "logp_ref_uncond": pl.Series(lps["uncond"][rows, ref]), "entropy_uncond": pl.Series(ent["uncond"])}
    alt = np.array([BASE_INDEX[b] for b in v["alt"]])
    # phylo head j: phylo{j} = log pi_alt - log pi_ref; phylo{j}_logmu = log mu (lower = more conserved); phylo{j}_lograte = rate of leaving ref.
    # suffixes: none = variant masked (stranded mean); _uncond = null mode; _refvis / _refvis_uncond = variant visible (for conservation readouts).
    for j in range(n_ph):
        for suffix, ps in (("", ("fwd", "rc")), ("_uncond", ("uncond",)), ("_refvis", ("refvis",)), ("_refvis_uncond", ("refvis_uncond",))):
            o = [torch.from_numpy(lps[f"phylo:{p}"][:, j]) for p in ps]
            lpi = [torch.log_softmax(x[:, :4], -1).numpy() for x in o]
            extra[f"phylo{j}{suffix}"] = pl.Series(np.mean([x[rows, alt] - x[rows, ref] for x in lpi], axis=0))
            extra[f"phylo{j}_logmu{suffix}"] = pl.Series(np.mean([torch.nn.functional.softplus(x[:, 4]).log().numpy() for x in o], axis=0))
            # rate of leaving the reference base at the site, log(beta*mu*(1 - pi_ref))
            rate = []
            for x in o:
                logpi, mu, beta = f81_params(x)
                rate.append((beta.log() + mu.clamp(min=1e-8).log() + torch.log1p(-logpi[torch.from_numpy(rows), torch.from_numpy(ref)].exp().clamp(max=1 - 1e-6))).numpy())
            extra[f"phylo{j}_lograte{suffix}"] = pl.Series(np.mean(rate, axis=0))
            for i, w in enumerate(NB_WIDTHS):  # neighbourhood log mu and rate of leaving ref (1..w bp each side, site excluded)
                extra[f"phylo{j}_nblogmu{w}{suffix}"] = pl.Series(np.mean([lps[f"phylonb:{p}"][:, j, i] for p in ps], axis=0))
                extra[f"phylo{j}_nbrate{w}{suffix}"] = pl.Series(np.mean([lps[f"phylonbr:{p}"][:, j, i] for p in ps], axis=0))
    # conservation head: cons{j} = -(predicted phyloP mean at scale j), same direction as log mu (lower = more conserved);
    # suffixes as above (_refvis = variant visible, used for conservation readouts)
    for j in range(n_cs):
        for suffix, ps in (("", ("fwd", "rc")), ("_uncond", ("uncond",)), ("_refvis", ("refvis",)), ("_refvis_uncond", ("refvis_uncond",))):
            extra[f"cons{j}{suffix}"] = pl.Series(-np.mean([lps[f"cons:{p}"][:, j, 0] for p in ps], axis=0))
    return v.select("chrom", "pos", "ref", "alt").with_columns(
        llr_fwd=pl.Series(r["fwd"]), llr_rc=pl.Series(r["rc"]), llr=pl.Series(llr), llr_uncond=pl.Series(llr_unc),
        pmi=pl.Series(llr - llr_unc), n_partners=pl.Series(n_partners), **extra)


@torch.no_grad()
def score_mol(model, genome: Genome, v: pl.DataFrame, packer, n_points: int = 512, batch_size: int = 32, device: str = "cuda",
              dtype: torch.dtype = torch.float32) -> dict[str, np.ndarray]:
    """Molecular-head readouts (E109+, glm.model.molhead): mol = log p(z_obs | alt) - log p(z_obs | ref) (factor likelihood, stranded mean),
    with z_obs the state of the containing cCRE on its 350 bp training window (outside cCREs: variant-centered window, all-low z_obs).
    Diagnostics: mol_dnase_dlogit / mol_dnase_active_dlogit (mean DNase delta logit over all / active biosamples), mol_cl (composite
    likelihood), plus per-table readouts for CAGE / TF / TSS outputs (mean alt - ref over active samples, else over all)."""
    tab = packer.mol
    assert tab is not None, "molecular-head scoring needs PackedScorer.mol (molecular target table)"
    model = model.to(device).eval()
    points = normal_points(n_points, model.cfg.mol_factors, seed=0).to(device)
    idx = packer.element_index(v)
    ref = np.array([BASE_INDEX[b] for b in v["ref"]])
    alt = np.array([BASE_INDEX[b] for b in v["alt"]])
    tok, off = np.empty((v.height, WINDOW), np.int64), np.empty(v.height, np.int64)
    for i, (ch, p) in enumerate(zip(v["chrom"].to_list(), v["pos"].to_list())):
        ws = int(packer.win_start[idx[i]]) if idx[i] >= 0 else p - 1 - WINDOW // 2
        tok[i] = encode(genome.fetch(ch, ws, ws + WINDOW))
        off[i] = p - 1 - ws
    assert ((off >= 0) & (off < WINDOW)).all(), "variant outside the cCRE window"
    assert (tok[np.arange(v.height), off] == ref).all(), "base at the variant position in the window disagrees with ref"
    n_g = packer.present.shape[1]
    if not hasattr(packer, "mol_neff"):
        packer.mol_neff = effective_n(tab)
    nb = 4 * tab.n
    cage, tfb, tss = getattr(packer, "cage", None), getattr(packer, "tf", None), getattr(packer, "tss", None)
    nc, nt, ns = (cage.n if cage is not None else 0), (tfb.n if tfb is not None else 0), (tss.n if tss is not None else 0)
    assert model.cfg.mol_out == nb + nc + nt + ns, "molecular head CAGE / TF / TSS outputs must match PackedScorer cage / tf / tss"
    keys = ("mol", "mol_dnase_dlogit", "mol_dnase_active_dlogit", "mol_cl") + tuple(t.readout for t in (cage, tfb, tss) if t is not None)  # readout column names come from the target tables' meta.json
    out = {k: np.zeros(v.height) for k in keys}
    for i0 in range(0, v.height, batch_size):
        js = np.arange(i0, min(i0 + batch_size, v.height))
        zm = [mol_targets(tab, int(idx[j]) if idx[j] >= 0 else tab.n_ccre) for j in js]
        z = torch.from_numpy(np.stack([a for a, _ in zm])).to(device)
        m = torch.from_numpy(np.stack([b for _, b in zm])).to(device)
        acc = {k: np.zeros(len(js)) for k in out}
        for strand in (0, 1):
            t_ref = tok[js].copy()
            t_alt = t_ref.copy()
            t_alt[np.arange(len(js)), off[js]] = alt[js]
            if strand:
                t_ref, t_alt = revcomp_tokens(t_ref), revcomp_tokens(t_alt)
            lg = []
            for t in (t_ref, t_alt):
                x = torch.from_numpy(t).to(device)
                kw = {"edge_type": torch.zeros(len(js), 1, dtype=torch.long, device=device),
                      "feats": torch.zeros(len(js), 1, packer.x.shape[1], device=device),
                      "present": torch.zeros(len(js), 1, n_g, dtype=torch.bool, device=device)}
                if model.cfg.n_species > 1:
                    kw["species"] = torch.zeros(len(js), dtype=torch.long, device=device)
                if model.cfg.n_biosamples > 0:
                    kw["bios"] = torch.zeros(len(js), 1, dtype=torch.long, device=device)
                    kw["bios_state"] = torch.zeros(len(js), 1, BIOS_STATE_DIM, device=device)
                with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                    _, mo = model(x, **kw, return_mol=True)
                lg.append(mo.float())
            ll = [factor_loglik(g[:, :nb], z, m, model.mol_head.load[:nb], points) for g in lg]
            acc["mol"] += ((ll[1] - ll[0]) / 2).cpu().numpy()
            for tt, sl in ((cage, slice(nb, nb + nc)), (tfb, slice(nb + nc, nb + nc + nt)), (tss, slice(nb + nc + nt, nb + nc + nt + ns))):
                if tt is None:
                    continue
                key = tt.readout
                dc = (lg[1] - lg[0])[:, sl]
                ac = torch.from_numpy(np.stack([tt.targets(int(idx[j])) >= tt.active if idx[j] >= 0 else np.zeros(tt.n, bool) for j in js])).to(device)
                acc[key] += (torch.where(ac.any(1), (dc * ac).sum(1) / ac.sum(1).clamp(min=1), dc.mean(1)) / 2).cpu().numpy()
            d = (lg[1] - lg[0])[:, :tab.n]
            act = z[:, :tab.n] > 0
            acc["mol_dnase_dlogit"] += (d.mean(1) / 2).cpu().numpy()
            acc["mol_dnase_active_dlogit"] += (torch.where(act.any(1), (d * act).sum(1) / act.sum(1).clamp(min=1), d.mean(1)) / 2).cpu().numpy()
            zd = z[:, :tab.n]
            lb = [-torch.nn.functional.binary_cross_entropy_with_logits(g[:, :tab.n], zd, reduction="none").sum(1) for g in lg]
            acc["mol_cl"] += (packer.mol_neff / tab.n * (lb[1] - lb[0]) / 2).cpu().numpy()
        for k in out:
            out[k][js] = acc[k]
    return out


class PackedScorer:
    """Packed inputs for variant scoring: focal = variant window, partners from graph.top; MSA models also get orthologs and column features."""

    def __init__(self, windows, graph, features: str, k: int, corpus: str = "D0_v1", swap_partners: bool = False, seed: int = 0,
                 species: int | None = None, evo: dict | None = None, store=None, focal_features: str = "own",
                 profile: dict | None = None, tx=None, bios: dict | None = None, mol=None, cage=None, tf=None, tss=None):
        """bios (C1, E101+): for n_biosamples > 0 models, {table: BiosampleTable, col: int | None} gives the element state in biosample col.
        tx: TxTrack for gene-structure-track models. species: species id for multi-species models (human = 0), else None.
        swap_partners / focal_features (own | swap_class | class_len): diagnostics that replace partners or focal features.
        evo / store: evolutionary-MSA config (training evo plus n_species) and OrthologStore."""
        self.windows, self.graph, self.k = windows, graph, k
        self.flank = windows.flank  # > 0 when the training corpus has flanks (long context): scoring inputs carry flank blocks too
        self.x, self.present = feature_matrix(features, profile)  # profile: the training config's profile (activity-profile embedding group)
        el = pl.read_parquet(paths.DATA / f"train/{corpus}/elements.parquet", columns=["idx", "ccre_id", "split"])
        self.ccre_to_idx = {c: i for c, i in zip(el["ccre_id"].to_list(), el["idx"].to_list()) if c is not None}
        self.swap = swap_partners
        self.species = species
        self.evo, self.store = evo, store
        self.tx = tx
        self.bios = bios
        self.mol = mol  # molecular-head models (E109+): BiosampleTable; score_mol uses the element win_start for the cCRE-centered window
        self.cage = cage  # CAGE outputs (E115+): glm.data.cage.CageTable
        self.tf = tf  # TF binding outputs (E119+): CageTable (kind = binary, glm.data.tfbind)
        self.tss = tss  # TSS activity outputs (E130+): CageTable (kind = binary, glm.data.cage.build_tss)
        if mol is not None:
            ws = pl.read_parquet(paths.DATA / f"train/{corpus}/elements.parquet", columns=["idx", "win_start"])
            assert (ws["idx"].to_numpy() == np.arange(ws.height)).all()
            self.win_start = ws["win_start"].to_numpy()
        if focal_features not in ("own", "swap_class", "class_len"):
            raise ValueError(f"unknown focal_features {focal_features}")
        self.focal_features = focal_features
        fg = feature_groups(profile["dim"] if profile else 0)
        groups = list(fg)
        offs = np.cumsum([0] + list(fg.values()))
        # class_len: keep only class and length; other groups (4 assays and optional profile) set missing
        self.drop_groups = np.array([g not in ("class", "len") for g in groups])
        self.drop_dims = np.repeat(self.drop_groups, list(fg.values()))
        train = np.flatnonzero((el["split"] == "train").to_numpy())
        if focal_features == "swap_class":
            g = groups.index("class")
            cls = np.where(self.present[:, g], self.x[:, offs[g]:offs[g + 1]].argmax(1), -1)
            self.cls = cls
            self.class_pool = {c: train[cls[train] == c] for c in np.unique(cls[train]) if c >= 0}
            self.focal_rng = np.random.default_rng(seed + 1)
            self.focal_map = {}
        if swap_partners:
            act = np.where(self.present[:, 0], self.x[:, 0], -np.inf)
            edges = np.quantile(act[np.isfinite(act)], np.linspace(0, 1, 21)[1:-1])
            self.bin = np.digitize(act, edges)
            self.pool = {b: train[self.bin[train] == b] for b in np.unique(self.bin[train])}
            self.rng = np.random.default_rng(seed)

    def element_index(self, v: pl.DataFrame) -> np.ndarray:
        return np.array([self.ccre_to_idx[c] if c is not None else -1 for c in v["ccre_id"].to_list()])

    def n_partners(self, idx: int) -> int:
        return 0 if idx < 0 else len(self.graph.top(idx, self.k))

    def item(self, focal_tokens: np.ndarray, idx: int, orth: np.ndarray | None = None, seed: int = 0,
             flanks: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
        """orth: ortholog tokens (n_species, window) on the same strand as focal_tokens, or None; seed: ortholog sampling seed (variant row).
        flanks: (left, right) on the same strand, required iff self.flank > 0."""
        assert (flanks is not None) == (self.flank > 0), "flanks must be given iff the model is long-context"
        if idx < 0:
            feats, pres, segs = np.zeros(self.x.shape[1], np.float32), np.zeros(self.present.shape[1], bool), [(-1, 0)]
        else:
            partners = self.graph.top(idx, self.k)
            if self.swap:
                partners = [(int(self.rng.choice(self.pool[self.bin[d]])), t) for d, t in partners]
            feats, pres, segs = self.x[idx], self.present[idx], [(idx, 0)] + partners
            if self.focal_features == "swap_class":  # same substitute for both strands of a variant
                j = self.focal_map.setdefault(idx, int(self.focal_rng.choice(self.class_pool[self.cls[idx]])))
                feats, pres = self.x[j], self.present[j]
            elif self.focal_features == "class_len":
                feats, pres = feats.copy(), pres.copy()
                feats[self.drop_dims], pres[self.drop_groups] = 0, False
        lm = np.ones(len(focal_tokens), bool)
        out = pack(self.windows, segs, self.x, self.present, focal=(focal_tokens, lm, feats, pres),
                   orth=orth, evo=self.evo, rng=np.random.default_rng(seed))
        if flanks is not None:
            add_flanks(out, *flanks, feats, pres)
        if self.species is not None:
            out["species"] = torch.tensor(self.species)
        if self.bios is not None:
            tab, col, n_seg = self.bios["table"], self.bios["col"], len(out["edge_type"])
            out["bios"], out["bios_state"] = torch.zeros(n_seg, dtype=torch.int64), torch.zeros(n_seg, BIOS_STATE_DIM)
            if col is not None and 0 <= idx < tab.n_ccre:
                out["bios"][0], out["bios_state"][0] = col + 1, torch.from_numpy(tab.state(idx, col))
        return out
