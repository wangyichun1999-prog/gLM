"""Scoring for the unified model (glm.model.unified, from E111): one rule for all benchmarks (AGENT.md 3.7).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 helper/env/in_env.sh python -u -m glm.eval.unified_eval RUN_DIR BENCH[,BENCH...] \\
      [--ckpt v0.pt] [--name NAME] [--out OUT] [--n N] [--batch-size 32] [--dtype bf16|fp32]

Per variant: base-head llr / llr_cal (GPN-Star + bridge, variant-centered 256 bp MSA window, strand-averaged); molecular-head readouts
(mol and DNase / CAGE / TF / TSS / per-site / Atlas / transcription-initiation alt - ref deltas, averaged over active samples); combined S, S_u1, S_u2, S_w2, S_w3.
Output: <OUT>/benchmark/<bench>/scores.parquet (merged by column) and metrics.tsv; --n N scores N evenly spaced variants without writing files.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from glm import paths
from glm.data.biosample import BiosampleTable
from glm.data.cage import CageTable
from glm.data.genome import BASE_INDEX, MASK_TOKEN, Genome, encode, revcomp_tokens
from glm.data.tx_targets import CHAN_RC, TxTable
from glm.data.msa import variant_msa
from glm.eval.metrics import BENCH_TASK, SCORE_TRANSFORMS, evaluate
from glm.model.gpnstar import COMPLEMENT, variant_inputs
from glm.model.molhead import factor_loglik, mol_targets, normal_points
from glm.model.unified import OFFSET, SEQ_WINDOW, load_run

DATA = paths.DATA
KEY = ["chrom", "pos", "ref", "alt"]
TOK = {"A": 1, "C": 2, "G": 3, "T": 4}
DTYPES = {"fp32": None, "bf16": torch.bfloat16}
FLANK = 100
METRIC_COLS = ("llr_cal", "mol", "S", "S_w2", "S_w3", "mol_dnase_dlogit", "mol_dnase_active_dlogit", "mol_cage_active_dpred", "mol_tf_active_dlogit", "mol_dnq_active_dpred",
               "mol_tss_active_dlogit", "mol_dnsite_dpred", "mol_fp_dpred", "S_u1", "S_u2", "txi_count_active_dpred", "txi_local")
ATLAS_PREFIX = "mol_atlas_"  # Atlas readout columns (one per modality) also get metrics
SITE_BIN, SITE_JITTER = 16, 50  # per-site DNase bins: same as single-sequence glm.data.site_targets (span start = window start - 50)


def regional_phylop447(bench: str, v: pl.DataFrame) -> np.ndarray:
    cache = DATA / "benchmark" / bench / "regional" / "phylop447_pm100.f32.npy"
    if not cache.exists():
        import pyBigWig
        bw = pyBigWig.open(str(DATA / "ref/conservation/hg38.phyloP447way.bw"))
        out = np.full(v.height, np.nan, np.float32)
        for i, (c, p) in enumerate(zip(v["chrom"].to_list(), v["pos"].to_list())):
            x = np.array(bw.values(c, p - 1 - FLANK, p + FLANK), dtype=float)
            x[FLANK] = np.nan
            if np.isfinite(x).any():
                out[i] = np.nanmean(x)
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, out)
    r = np.load(cache)
    assert len(r) == v.height
    return np.nan_to_num(r, nan=0.0)  # all missing (no alignment) -> 0 = neutral


def element_windows(genome: Genome, v: pl.DataFrame, corpus: str, n_ccre: int, flank: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (tokens (n, 350 + 2*flank) int8 reference (genome order [left flank, core, right flank]), variant position in core window (n,), element index (n,); not in cCRE = n_ccre)."""
    el = pl.read_parquet(DATA / "train" / corpus / "elements.parquet", columns=["idx", "ccre_id", "win_start"]).drop_nulls("ccre_id")
    j = v.select("ccre_id").join(el, on="ccre_id", how="left", maintain_order="left")
    assert j["idx"].null_count() == v["ccre_id"].null_count(), "some ccre_id not found in the corpus element table"
    pos0 = v["pos"].to_numpy().astype(np.int64) - 1
    has = j["idx"].is_not_null().to_numpy()
    start = np.where(has, j["win_start"].fill_null(0).to_numpy(), pos0 - SEQ_WINDOW // 2)
    idx = np.where(has, j["idx"].fill_null(0).to_numpy(), n_ccre).astype(np.int64)
    off = pos0 - start
    assert ((off >= 0) & (off < SEQ_WINDOW)).all(), "variant outside the element window"
    tok = np.stack([encode(genome.fetch(c, int(s) - flank, int(s) + SEQ_WINDOW + flank)) for c, s in zip(v["chrom"].to_list(), start)])
    ref = np.array([BASE_INDEX[r] for r in v["ref"]])
    assert (tok[np.arange(len(tok)), flank + off] == ref).all(), "variant site in window does not match ref"
    return tok, off, idx


def corpus_flank(corpus: str) -> int:
    """Flank width on each side of a training-corpus row (glm.data.corpus.build_flank; 0 without flanks)."""
    from glm.data.corpus import JITTER, WINDOW
    extra = np.load(DATA / "train" / corpus / "seq.u8.npy", mmap_mode="r").shape[1] - (WINDOW + 2 * JITTER)
    assert extra >= 0 and extra % 2 == 0
    return extra // 2


def model_order(tok: np.ndarray, flank: int) -> np.ndarray:
    """Genome order [left flank, core, right flank] (already on the needed strand) -> model input order [core, left flank, right flank] (glm.data.packing.add_flanks).
    Reverse strand: revcomp_tokens the whole span first, then slice here (flanks swap automatically, as in WindowDataset.context)."""
    if not flank:
        return tok
    assert flank == SEQ_WINDOW and tok.shape[1] == 3 * SEQ_WINDOW
    return np.concatenate([tok[:, flank:flank + SEQ_WINDOW], tok[:, :flank], tok[:, flank + SEQ_WINDOW:]], axis=1)


def site_active_table(cfg: dict) -> CageTable | None:
    """seq with per-site head (from E128): element-level quantitative table (mol.site.active, e.g. dnase_quant_v1); columns must match the per-site DNase biosample order."""
    sc = (cfg["seq_config"].get("mol") or {}).get("site")
    if not sc:
        return None
    t = CageTable(sc["active"])
    a = pl.read_csv(DATA / "annot" / sc["active"] / "samples.tsv", separator="\t")["file"].to_list()
    b = pl.read_csv(DATA / "annot" / sc["table"] / "samples.tsv", separator="\t")["file"].to_list()
    assert a == b, "biosample order differs between quantitative and per-site tables"
    return t


@torch.no_grad()
def score_bench(model, cfg: dict, bench: str, sel: np.ndarray, batch_size: int, dtype, device, genome: Genome, table: BiosampleTable,
                cage: CageTable | None = None, calib: dict | None = None, tf: CageTable | None = None, tss: CageTable | None = None,
                site_act: CageTable | None = None) -> dict:
    v = pl.read_parquet(DATA / "benchmark" / bench / "variants.parquet")
    msa = variant_msa(bench)
    ref_t = np.array([TOK[x] for x in v["ref"]])
    alt_t = np.array([TOK[x] for x in v["alt"]])
    ref_b, alt_b = ref_t - 1, alt_t - 1  # seq backbone tokens (A0 C1 G2 T3)
    use_bridge = bool(model.bridge.weight.abs().sum() > 0 or model.bridge.bias.abs().sum() > 0)  # all zero (v0): seq has no effect on the base head, skip that pass
    flank = corpus_flank(cfg["seq_config"]["corpus"])  # long-context models (from 2026-11-27): scoring input also has flanks
    el_tok, el_off, el_idx = element_windows(genome, v[sel] if len(sel) < v.height else v, cfg["seq_config"]["corpus"], table.n_ccre, flank)
    if use_bridge:
        c = SEQ_WINDOW // 2
        var_tok = np.stack([encode(genome.fetch(ch, p - 1 - c, p - 1 - c + SEQ_WINDOW)) for ch, p in zip(v["chrom"].to_numpy()[sel], v["pos"].to_numpy()[sel])])
        var_tok[:, c] = MASK_TOKEN
    pts = normal_points(cfg.get("mol_points", 512), model.seq.mol_head.load.shape[1]).to(device)
    n_b = table.n
    nb = 4 * n_b
    nc, nt, ns = (cage.n if cage is not None else 0), (tf.n if tf is not None else 0), (tss.n if tss is not None else 0)
    assert model.seq.cfg.mol_out == nb + nc + nt + ns, "molecular-head CAGE / TF / TSS outputs must match cage / tf / tss (given only if present)"
    site_on = model.seq.site_head is not None
    atlas_on = getattr(model.seq, "atlas_head", None) is not None
    if atlas_on:
        from glm.data.ag_atlas_targets import AtlasTable
        from glm.train.mlm import atlas_name
        atlas_names = [atlas_name(x) for x in AtlasTable(cfg["seq_config"]["mol"]["atlas"]["table"]).meta["mods"]]
        assert model.seq.cfg.atlas_out == 3 * len(atlas_names)
    assert site_on == (site_act is not None), "a model with a per-site head needs site_act (element-level quantitative table to pick active biosamples)"
    txi_on = getattr(model.seq, "txi_prof_head", None) is not None  # from E176: transcription-initiation readouts
    if txi_on:
        txi = TxTable(cfg["seq_config"]["mol"]["txi"]["table"])
        assert model.seq.cfg.txi_count == txi.n
        t_mu, t_sd = torch.from_numpy(txi.mu).to(device), torch.from_numpy(txi.sd).to(device)
        t_rc, t_w = torch.from_numpy(txi.col_rc).to(device), torch.from_numpy(txi.chan_w).to(device)
        ch_rc = torch.from_numpy(CHAN_RC).to(device)
    comp = torch.tensor(COMPLEMENT, device=device)
    keys = ("llr", "mol", "mol_dnase_dlogit", "mol_dnase_active_dlogit") + tuple(t.readout for t in (cage, tf, tss) if t is not None)  # readout names from the target tables' meta.json
    keys += ("mol_dnsite_dpred", "mol_fp_dpred") if site_on else ()
    keys += tuple(ATLAS_PREFIX + x for x in atlas_names) if atlas_on else ()
    keys += ("txi_count_active_dpred", "txi_local") if txi_on else ()
    out = {k: np.zeros(len(sel), np.float32) for k in keys}
    ac = lambda: torch.autocast("cuda", dtype=dtype, enabled=dtype is not None and device != "cpu")  # noqa: E731
    for s in range(0, len(sel), batch_size):
        js = np.arange(s, min(s + batch_size, len(sel)))
        j = sel[js]
        row = torch.arange(len(j), device=device)
        r, a = torch.from_numpy(ref_t[j]).to(device), torch.from_numpy(alt_t[j]).to(device)
        # base head
        inp_f, src_f, inp_r, src_r, pf, pr = variant_inputs(torch.from_numpy(np.asarray(msa[j])).to(device))
        tgt = torch.zeros(len(j), 1, dtype=torch.long, device=device)
        sf = sr = None
        if use_bridge:
            sf = torch.from_numpy(var_tok[js]).to(device)
            sr = torch.from_numpy(revcomp_tokens(var_tok[js])).to(device)
        with ac():
            lf = model.star_logits(inp_f, src_f, tgt, sf)[:, pf, 0].float()
            lr = model.star_logits(inp_r, src_r, tgt, sr)[:, pr, 0].float()
        out["llr"][js] = (((lf[row, a] - lf[row, r]) + (lr[row, comp[a]] - lr[row, comp[r]])) / 2).cpu().numpy()
        # molecular head: ref / alt x forward / reverse strand
        tr = el_tok[js].astype(np.int64)  # genome order ([left, core, right] with flanks)
        ta = tr.copy()
        ta[np.arange(len(js)), flank + el_off[js]] = alt_b[j]
        assert (tr[np.arange(len(js)), flank + el_off[js]] == ref_b[j]).all()
        toks = np.concatenate([model_order(x, flank) for x in (tr, ta, revcomp_tokens(tr), revcomp_tokens(ta))])
        with ac():
            res = model.seq_forward(torch.from_numpy(toks).to(device), return_mol=True, return_site=site_on, return_atlas=atlas_on, return_txi=txi_on)
        lg = res[1].float()
        if site_on:
            sg = res[2].float()
        if atlas_on:
            ag = res[-1 - 2 * int(txi_on)].float()
        zm = [mol_targets(table, int(i)) for i in el_idx[js]]
        z = torch.from_numpy(np.stack([x[0] for x in zm])).to(device)
        m = torch.from_numpy(np.stack([x[1] for x in zm])).to(device)
        z4, m4 = z.repeat(4, 1), m.repeat(4, 1)
        ll = torch.cat([factor_loglik(lg[k:k + 32, :nb], z4[k:k + 32], m4[k:k + 32], model.seq.mol_head.load[:nb], pts) for k in range(0, len(lg), 32)])
        n = len(js)
        ll = ll.view(4, n)
        out["mol"][js] = (((ll[1] - ll[0]) + (ll[3] - ll[2])) / 2).cpu().numpy()
        dl = lg.view(4, n, -1)[..., :n_b]
        out["mol_dnase_dlogit"][js] = (((dl[1] - dl[0]).mean(-1) + (dl[3] - dl[2]).mean(-1)) / 2).cpu().numpy()
        act = z[:, :n_b] > 0  # biosamples where the element is DNase-high; if none (incl. non-cCRE) average over all (as score.score_mol)
        d = ((dl[1] - dl[0]) + (dl[3] - dl[2])) / 2
        out["mol_dnase_active_dlogit"][js] = torch.where(act.any(1), (d * act).sum(1) / act.sum(1).clamp(min=1), d.mean(1)).cpu().numpy()
        for tt, osl in ((cage, slice(nb, nb + nc)), (tf, slice(nb + nc, nb + nc + nt)), (tss, slice(nb + nc + nt, nb + nc + nt + ns))):
            if tt is None:
                continue
            key = tt.readout
            dc = lg.view(4, n, -1)[..., osl]
            dc = ((dc[1] - dc[0]) + (dc[3] - dc[2])) / 2
            cact = torch.from_numpy(np.stack([tt.targets(int(i)) >= tt.active if i < table.n_ccre else np.zeros(tt.n, bool) for i in el_idx[js]])).to(device)
            out[key][js] = torch.where(cact.any(1), (dc * cact).sum(1) / cact.sum(1).clamp(min=1), dc.mean(1)).cpu().numpy()
        if site_on:
            sv = sg.view(4, n, SEQ_WINDOW, -1)
            dsi = ((sv[1] - sv[0]) + (sv[3] - sv[2]).flip(1)) / 2  # (n, 350, nd + 1), forward-strand positions
            nd = dsi.shape[-1] - 1
            q = torch.arange(SEQ_WINDOW, device=device)
            o = torch.from_numpy(el_off[js]).to(device)
            same = ((q[None] + SITE_JITTER) // SITE_BIN) == ((o[:, None] + SITE_JITTER) // SITE_BIN)
            dn = (dsi[..., :nd] * same[..., None]).sum(1) / same.sum(1, keepdim=True)  # (n, nd)
            sact = torch.from_numpy(np.stack([site_act.targets(int(i)) >= site_act.active if i < table.n_ccre else np.zeros(nd, bool) for i in el_idx[js]])).to(device)
            out["mol_dnsite_dpred"][js] = torch.where(sact.any(1), (dn * sact).sum(1) / sact.sum(1).clamp(min=1), dn.mean(1)).cpu().numpy()
            near = (q[None] - o[:, None]).abs() <= 2
            out["mol_fp_dpred"][js] = ((dsi[..., nd] * near).sum(1) / near.sum(1)).cpu().numpy()
        if atlas_on:  # prediction on ref sequence at the variant site, actual alt slot; reverse copy (2nd) has positions and slots reversed
            av = ag.view(4, n, SEQ_WINDOW, 3, -1)
            o = torch.from_numpy(el_off[js]).to(device)
            slot = torch.from_numpy(alt_b[j] - (alt_b[j] > ref_b[j])).to(device)
            rr = torch.arange(n, device=device)
            a_f = av[0, rr, o, slot]  # (n, n_mod)
            a_r = av[2, rr, SEQ_WINDOW - 1 - o, 2 - slot]
            a_m = ((a_f + a_r) / 2).cpu().numpy()
            for k, x in enumerate(atlas_names):
                out[ATLAS_PREFIX + x][js] = a_m[:, k]
        if txi_on:  # transcription initiation (E176, see res/E176_tx_initiation/README.md); map reverse copies back to forward (reverse positions, swap strands)
            pv = res[-2].float().view(4, n, SEQ_WINDOW, -1)  # profile logits
            cu = (res[-1].float() * t_sd + t_mu).view(4, n, -1)  # log1p counts
            pv = torch.stack([pv[0], pv[1], pv[2].flip(1)[..., ch_rc], pv[3].flip(1)[..., ch_rc]])
            cu = torch.stack([cu[0], cu[1], cu[2][:, t_rc], cu[3][:, t_rc]])
            dcnt = ((cu[1] - cu[0]) + (cu[3] - cu[2])) / 2  # (n, C)
            tact = torch.from_numpy(np.stack([txi.raw_counts(int(i)) >= np.log1p(1.0) if i < table.n_ccre else np.zeros(txi.n, bool) for i in el_idx[js]])).to(device)
            out["txi_count_active_dpred"][js] = torch.where(tact.any(1), (dcnt * tact).sum(1) / tact.sum(1).clamp(min=1), dcnt.mean(1)).cpu().numpy()
            tot = torch.expm1(cu) @ t_w.T  # (4 copies, n, 4 channels): predicted total per profile channel
            ex = torch.softmax(pv, dim=2) * tot[:, :, None, :]  # expected counts (4, n, 350, 4)
            dex = ((ex[1] - ex[0]).abs() + (ex[3] - ex[2]).abs()) / 2
            q = torch.arange(SEQ_WINDOW, device=device)
            near = ((q[None] - torch.from_numpy(el_off[js]).to(device)[:, None]).abs() <= 50).float()  # (n, 350)
            out["txi_local"][js] = ((dex * near[..., None]).sum(1)).mean(1).cpu().numpy()
    cal = pl.read_parquet(DATA / "pretrained/gpn_star" / cfg["star_base"] / "calibration_table/llr.parquet")
    lut = dict(zip(cal["pentanuc_mut"], cal["llr_neutral_mean"]))
    w = msa.shape[1]
    penta = np.asarray(msa[sel, w // 2 - 2:w // 2 + 3, 0])
    mean = np.array([lut.get("".join("-ACGT?"[t] for t in pp) + "_" + x, np.nan) for pp, x in zip(penta, v["alt"].to_numpy()[sel])], np.float32)
    out["llr_cal"] = out["llr"] - mean
    rr = regional_phylop447(bench, v)[sel]
    out["r447"] = rr
    out["S"] = out["llr_cal"] + out["mol"]
    out["S_w2"] = (rr >= 0) * out["llr_cal"] + out["mol"]
    out["S_w3"] = np.clip(rr, 0, 1) * out["llr_cal"] + out["mol"]
    out["in_ccre"] = (el_idx < table.n_ccre).astype(np.float32)
    if calib is not None:
        from glm.eval.unified_rule import DACT_COLS, combine, combine_u2
        dact = {k: out[c] for k, c in DACT_COLS.items() if k in calib["sd"]}
        out["S_u1"] = combine(out["llr_cal"], v["phylop241"].to_numpy()[sel], dact, calib).astype(np.float32)
        out["S_u2"] = combine_u2(out["llr_cal"], v["phylop241"].to_numpy()[sel], dact, calib).astype(np.float32)  # disease benchmarks only (-S_u2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("benches")
    ap.add_argument("--ckpt", default="v0.pt")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--calib", default=None, help="constants.json for unified scoring rule U1 (output of glm.eval.unified_rule calibrate)")
    a = ap.parse_args()
    model, cfg, step = load_run(Path(a.run_dir), a.ckpt)
    model = model.to(a.device)
    name = a.name or f"{cfg['experiment']}@{step}"
    out_root = Path(a.out or a.run_dir)
    genome = Genome(str(DATA / "ref/hg38.fa"))
    table = BiosampleTable(cfg["table"])
    cc = (cfg["seq_config"].get("mol") or {}).get("cage")
    cage = CageTable(cc["table"]) if cc else None
    tc = (cfg["seq_config"].get("mol") or {}).get("tf")
    tf = CageTable(tc["table"]) if tc else None
    tsc = (cfg["seq_config"].get("mol") or {}).get("tss")
    tss = CageTable(tsc["table"]) if tsc else None
    site_act = site_active_table(cfg)
    calib = None
    if a.calib:
        import json
        calib = json.loads(Path(a.calib).read_text())
    for bench in a.benches.split(","):
        t0 = time.time()
        v = pl.read_parquet(DATA / "benchmark" / bench / "variants.parquet")
        sel = np.unique(np.linspace(0, v.height - 1, a.n).round().astype(np.int64)) if a.n else np.arange(v.height)
        s = score_bench(model, cfg, bench, sel, a.batch_size, DTYPES[a.dtype], a.device, genome, table, cage, calib, tf, tss, site_act)
        print(f"[{bench}] {name}: {len(sel)} variants ({time.time() - t0:.0f} s); in cCRE {s['in_ccre'].mean():.3f}; "
              f"llr_cal SD {np.nanstd(s['llr_cal']):.3f}, mol SD {s['mol'].std():.4f}, missing calib class {int(np.isnan(s['llr_cal']).sum())}", flush=True)
        if a.n:
            continue
        bdir = out_root / "benchmark" / bench
        bdir.mkdir(parents=True, exist_ok=True)
        f = bdir / "scores.parquet"
        scores = pl.read_parquet(f) if f.exists() else v.select(KEY)
        assert scores.select(KEY).equals(v.select(KEY))
        scores = scores.with_columns(**{f"{name}.{k}": pl.Series(x) for k, x in s.items()})
        scores.write_parquet(f)
        task, rows = BENCH_TASK[bench], []
        for c in [c for c in scores.columns if c.rsplit(".", 1)[-1] in METRIC_COLS or c.rsplit(".", 1)[-1].startswith(ATLAS_PREFIX)]:
            x = scores[c].to_numpy().astype(float)
            x = np.where(np.isnan(x), np.nanmin(x), x)
            for tname, fn in SCORE_TRANSFORMS[task].items():
                rows += evaluate(v, task, c, tname, fn(x))
        pl.DataFrame(rows).with_columns(benchmark=pl.lit(bench)).write_csv(bdir / "metrics.tsv", separator="\t")


if __name__ == "__main__":
    main()
