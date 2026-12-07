"""Scoring for G2 (glm.model.starmol, E124+): evolutionary and molecular terms from one network, unified rules U1 / U2 (glm.eval.unified_rule).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 helper/env/in_env.sh python -u -m glm.eval.starmol_eval RUN_DIR BENCH[,BENCH...] \\
      --ckpt stepNNNNNN.pt [--calib constants.json] [--out OUT] [--n N] [--batch-size 32]
  Calibration (U1 constants): ... starmol_eval RUN_DIR calibrate --ckpt stepNNNNNN.pt --out OUT (scores calib_ccre_random_v1 -> OUT/constants.json)

Per variant: llr / llr_cal from the base head (variant-centered 256 bp MSA window, human row masked, both strands, minus the published calibration);
molecular readouts (factor likelihood mol, DNase / regression Delta averaged over active biosamples) from ref/alt x both strands, using the
cCRE-centered window when the variant falls inside it, else the variant-centered window; S_u1 / S_u2 when --calib is given.
Output as in unified_eval: <OUT>/benchmark/<bench>/{scores.parquet, metrics.tsv}, model name = experiment@step.
"""
import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import torch

from glm import paths
from glm.data.biosample import BiosampleTable
from glm.data.cage import CageTable
from glm.data.gpnstar_train import JITTER
from glm.data.genome import Genome
from glm.data.msa import _LUT, GAP, N_SPECIES, WINDOW, ZARR_ROOT, _variant_chrom, variant_msa
from glm.eval.metrics import BENCH_TASK, SCORE_TRANSFORMS, evaluate
from glm.eval.unified_rule import DACT_COLS, combine, combine_u2, constants
from glm.model.gpnstar import COMPLEMENT, variant_inputs
from glm.model.molhead import factor_loglik, mol_targets, normal_points
from glm.model.starmol import load_run

DATA = paths.DATA
KEY = ["chrom", "pos", "ref", "alt"]
TOK = {"A": 1, "C": 2, "G": 3, "T": 4}
METRIC_COLS = ("llr_cal", "mol", "mol_dnase_active_dlogit", "mol_dnq_active_dpred", "mol_dnsite_dpred", "mol_fp_dpred", "S_u1", "S_u2", "S_u3")
CALIB = "calib_ccre_random_v1"


def element_msa(bench: str, v: pl.DataFrame, n_ccre: int, procs: int = 16, center: int = JITTER) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """-> (windows (n, 256, 447) uint8 memmap, variant offset in window (n,), element index (n,; n_ccre = variant-centered), window start (n,)).
    center = element-window start within the 356 bp span (E124 = JITTER 50; E126 per-site targets 16 bp aligned = 48). Cache: data/benchmark/<bench>/msa/m447_el256[_o48].*."""
    el = pl.read_parquet(DATA / "train/G1ccre_v1/elements.parquet", columns=["idx", "ccre_id", "span_start"])
    j = v.select("ccre_id").join(el, on="ccre_id", how="left", maintain_order="left")
    assert j["idx"].null_count() == v["ccre_id"].null_count(), "some ccre_id not found in G1ccre_v1"
    pos0 = v["pos"].to_numpy().astype(np.int64) - 1
    st_el = j["span_start"].fill_null(-10 ** 12).to_numpy() + center
    use_el = j["idx"].is_not_null().to_numpy() & (pos0 >= st_el) & (pos0 < st_el + WINDOW)
    start = np.where(use_el, st_el, pos0 - WINDOW // 2)
    idx = np.where(use_el, j["idx"].fill_null(0).to_numpy(), n_ccre).astype(np.int64)
    off = pos0 - start
    cache = DATA / "benchmark" / bench / "msa" / ("m447_el256.u8.npy" if center == JITTER else f"m447_el256_o{center}.u8.npy")
    meta = cache.with_suffix(".start.npy")
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_suffix(".tmp.npy")
        np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(v.height, WINDOW, N_SPECIES)).flush()
        chrom = v["chrom"].to_numpy()
        jobs = [(ZARR_ROOT, tmp, c, np.flatnonzero(chrom == c), start[chrom == c], WINDOW) for c in np.unique(chrom)]
        with get_context("spawn").Pool(procs) as p:
            assert sum(p.imap_unordered(_variant_chrom, jobs)) == v.height
        np.save(meta, start)
        tmp.rename(cache)
    assert (np.load(meta) == start).all(), "element-window cache does not match the current rule"
    out = np.load(cache, mmap_mode="r")
    ref = np.array([TOK[r] for r in v["ref"]])
    c = np.asarray(out[np.arange(v.height), off, 0])
    assert not ((c != ref) & (c != GAP)).any(), f"{bench}: human column at the variant in element windows does not match ref"
    return out, off, idx, start


@torch.no_grad()
def score_bench(model, cfg: dict, bench: str, sel: np.ndarray, batch_size: int, device, table: BiosampleTable, reg: CageTable | None,
                calib: dict | None) -> dict:
    v = pl.read_parquet(DATA / "benchmark" / bench / "variants.parquet")
    msa = variant_msa(bench)
    site = model.site_head is not None
    ctx = cfg["data"].get("ctx", WINDOW)
    fl = (ctx - WINDOW) // 2
    genome = Genome(str(DATA / "ref/hg38.fa")) if fl else None
    el_msa, el_off, el_idx, el_start = element_msa(bench, v, table.n_ccre, center=48 if site else JITTER)
    chrom = v["chrom"].to_numpy()
    ref_t = np.array([TOK[x] for x in v["ref"]])
    alt_t = np.array([TOK[x] for x in v["alt"]])
    nb = 4 * table.n
    nr = reg.n if reg is not None else 0
    assert model.mol_head.fc2.out_features == nb + nr
    pts = normal_points(512, model.mol_head.load.shape[1]).to(device)
    comp = torch.tensor(COMPLEMENT, device=device)
    keys = ("llr", "p_ref", "mol", "mol_dnase_active_dlogit") + ((reg.readout,) if reg is not None else ()) + (("mol_dnsite_dpred", "mol_fp_dpred") if site else ())
    out = {k: np.zeros(len(sel), np.float32) for k in keys}
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    for s in range(0, len(sel), batch_size):
        js = np.arange(s, min(s + batch_size, len(sel)))
        j = sel[js]
        n = len(j)
        row = torch.arange(n, device=device)
        r, a = torch.from_numpy(ref_t[j]).to(device), torch.from_numpy(alt_t[j]).to(device)
        inp_f, src_f, inp_r, src_r, pf, pr = variant_inputs(torch.from_numpy(np.asarray(msa[j])).to(device))
        tgt = torch.zeros(n, 1, dtype=torch.long, device=device)
        with ac():
            lf = model.star_logits(inp_f, src_f, tgt)[:, pf, 0].float()
            lr = model.star_logits(inp_r, src_r, tgt)[:, pr, 0].float()
        out["llr"][js] = (((lf[row, a] - lf[row, r]) + (lr[row, comp[a]] - lr[row, comp[r]])) / 2).cpu().numpy()
        qf, qr = torch.softmax(lf[:, 1:5], -1), torch.softmax(lr[:, 1:5], -1)  # U3 gate: base-head probability of ref (both strands averaged)
        out["p_ref"][js] = ((qf[row, r - 1] + qr[row, comp[r] - 1]) / 2).cpu().numpy()
        # molecular head
        w = torch.from_numpy(np.asarray(el_msa[j])).to(device)  # (n, 256, N)
        off = torch.from_numpy(el_off[j]).to(device)
        if fl:  # long context: human row from hg38, middle 256 bp = MSA window
            h_ref = torch.from_numpy(np.stack([_LUT[np.frombuffer(genome.fetch(c, int(st) - fl, int(st) + WINDOW + fl).encode("ascii"), np.uint8)]
                                               for c, st in zip(chrom[j], el_start[j])])).to(device)
        else:
            h_ref = w[:, :, 0].clone()
        h_alt = h_ref.clone()
        h_alt[row, off + fl] = a.to(h_alt.dtype)
        w_rc = comp[w.flip(1).long()].to(w.dtype)
        hr_rc, ha_rc = comp[h_ref.flip(1).long()].to(w.dtype), comp[h_alt.flip(1).long()].to(w.dtype)
        with ac():
            outs = [model.mol_outputs(h, src) for h, src in ((h_ref, w), (h_alt, w), (hr_rc, w_rc), (ha_rc, w_rc))]
        lg = torch.cat([o[0] for o in outs]).float()
        if site:  # per-site readouts: flip reverse-strand output back to forward coords, Delta = mean (alt - ref) over strands
            ds = ((outs[1][1] - outs[0][1]) + (outs[3][1] - outs[2][1]).flip(1)).float() / 2  # (n, 16, n_site)
            dfp = ((outs[1][2] - outs[0][2]) + (outs[3][2] - outs[2][2]).flip(1)).float() / 2  # (n, 256)
            db = ds[row, off // 16]  # 16 bp bin containing the variant (n, n_site)
            ra = torch.from_numpy(np.stack([reg.targets(int(i)) >= reg.active if i < table.n_ccre else np.zeros(reg.n, bool) for i in el_idx[j]])).to(device)
            out["mol_dnsite_dpred"][js] = torch.where(ra.any(1), (db * ra).sum(1) / ra.sum(1).clamp(min=1), db.mean(1)).cpu().numpy()
            pos = (off[:, None] + torch.arange(-2, 3, device=device)[None]).clamp(0, WINDOW - 1)
            out["mol_fp_dpred"][js] = dfp.gather(1, pos).mean(1).cpu().numpy()
        zm = [mol_targets(table, int(i), cage=reg) for i in el_idx[j]]
        z = torch.from_numpy(np.stack([x[0] for x in zm])).to(device)
        m = torch.from_numpy(np.stack([x[1] for x in zm])).to(device)
        ll = torch.cat([factor_loglik(lg[k:k + 32, :nb], z.repeat(4, 1)[k:k + 32, :nb], m.repeat(4, 1)[k:k + 32, :nb], model.mol_head.load[:nb], pts)
                        for k in range(0, 4 * n, 32)]).view(4, n)
        out["mol"][js] = (((ll[1] - ll[0]) + (ll[3] - ll[2])) / 2).cpu().numpy()
        g = lg.view(4, n, -1)
        d = ((g[1] - g[0]) + (g[3] - g[2])) / 2
        act = z[:, :table.n] > 0
        dd = d[:, :table.n]
        out["mol_dnase_active_dlogit"][js] = torch.where(act.any(1), (dd * act).sum(1) / act.sum(1).clamp(min=1), dd.mean(1)).cpu().numpy()
        if reg is not None:
            dr = d[:, nb:]
            ra = torch.from_numpy(np.stack([reg.targets(int(i)) >= reg.active if i < table.n_ccre else np.zeros(reg.n, bool) for i in el_idx[j]])).to(device)
            out[reg.readout][js] = torch.where(ra.any(1), (dr * ra).sum(1) / ra.sum(1).clamp(min=1), dr.mean(1)).cpu().numpy()
    cal = pl.read_parquet(DATA / "pretrained/gpn_star" / cfg["star_base"] / "calibration_table/llr.parquet")
    lut = dict(zip(cal["pentanuc_mut"], cal["llr_neutral_mean"]))
    penta = np.asarray(msa[sel, WINDOW // 2 - 2:WINDOW // 2 + 3, 0])
    mean = np.array([lut.get("".join("-ACGT?"[t] for t in pp) + "_" + x, np.nan) for pp, x in zip(penta, v["alt"].to_numpy()[sel])], np.float32)
    out["llr_cal"] = out["llr"] - mean
    out["in_ccre"] = (el_idx[sel] < table.n_ccre).astype(np.float32)
    assert site is False or reg is not None, "active biosamples for per-site readouts come from the element-level quantitative table (mol.cage = dnase_quant_v1)"
    if calib is not None:
        dact = {k: out[c] for k, c in DACT_COLS.items() if k in calib["sd"]}
        out["S_u1"] = combine(out["llr_cal"], v["phylop241"].to_numpy()[sel], dact, calib).astype(np.float32)
        out["S_u2"] = combine_u2(out["llr_cal"], v["phylop241"].to_numpy()[sel], dact, calib).astype(np.float32)
        if "tau" in calib:  # U3 (production rule from E125): w = 1[phyloP241 >= 2.27 or p_ref >= tau]; tau, c_u3 computed per model on the calibration set
            p = v["phylop241"].to_numpy()[sel].astype(float)
            w3 = ((np.isfinite(p) & (p >= 2.27)) | (out["p_ref"] >= calib["tau"])).astype(float)
            m = np.mean([np.asarray(dact[k], dtype=np.float64) / calib["sd"][k] for k in sorted(calib["sd"])], axis=0)
            out["S_u3"] = (np.nan_to_num(w3 * out["llr_cal"], nan=0.0) + calib["c_u3"] * m).astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("benches")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--calib", default=None)
    a = ap.parse_args()
    model, cfg, step = load_run(Path(a.run_dir), a.ckpt)
    model = model.cuda()
    name = f"{cfg['experiment']}@{step}"
    out_root = Path(a.out or Path(a.run_dir) / "eval" / f"step{step:06d}")
    table = BiosampleTable(cfg["mol"]["table"])
    reg = CageTable(cfg["mol"]["cage"]["table"]) if cfg["mol"].get("cage") else None
    if a.benches == "calibrate":
        v = pl.read_parquet(DATA / "benchmark" / CALIB / "variants.parquet")
        s = score_bench(model, cfg, CALIB, np.arange(v.height), a.batch_size, "cuda", table, reg, None)
        sc = v.select(*KEY, "phylop241").with_columns(**{k: pl.Series(x) for k, x in s.items()})
        out_root.mkdir(parents=True, exist_ok=True)
        sc.write_parquet(out_root / "calib_scores.parquet")
        dact = {m: sc[c].to_numpy() for m, c in DACT_COLS.items() if c in sc.columns}
        k = constants(sc["llr_cal"].to_numpy(), sc["phylop241"].to_numpy(), dact)
        p = sc["phylop241"].to_numpy().astype(float)
        k["tau"] = float(np.quantile(sc["p_ref"].to_numpy()[np.isfinite(p) & (p < 0)], 0.95))
        w3 = ((np.isfinite(p) & (p >= 2.27)) | (sc["p_ref"].to_numpy() >= k["tau"])).astype(float)
        mm = np.mean([np.asarray(dact[x], dtype=np.float64) / k["sd"][x] for x in sorted(k["sd"])], axis=0)
        k["c_u3"] = float(np.std(np.nan_to_num(w3 * sc["llr_cal"].to_numpy(), nan=0.0)) / np.std(mm))
        k["frac_gated_u3"] = float(w3.mean())
        k.update(run_dir=str(a.run_dir), ckpt=a.ckpt, step=step, calib=CALIB, n=v.height, n_llr_cal_nan=int(np.isnan(sc["llr_cal"].to_numpy()).sum()))
        (out_root / "constants.json").write_text(json.dumps(k, indent=1, ensure_ascii=False))
        print(json.dumps(k, ensure_ascii=False), flush=True)
        return
    calib = json.loads(Path(a.calib).read_text()) if a.calib else None
    for bench in a.benches.split(","):
        t0 = time.time()
        v = pl.read_parquet(DATA / "benchmark" / bench / "variants.parquet")
        sel = np.unique(np.linspace(0, v.height - 1, a.n).round().astype(np.int64)) if a.n else np.arange(v.height)
        s = score_bench(model, cfg, bench, sel, a.batch_size, "cuda", table, reg, calib)
        print(f"[{bench}] {name}: {len(sel)} variants ({time.time() - t0:.0f} s); in cCRE {s['in_ccre'].mean():.3f}; "
              f"llr_cal SD {np.nanstd(s['llr_cal']):.3f}, DNase Δact SD {s['mol_dnase_active_dlogit'].std():.4f}", flush=True)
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
        for c in [c for c in scores.columns if c.rsplit(".", 1)[-1] in METRIC_COLS]:
            x = scores[c].to_numpy().astype(float)
            x = np.where(np.isnan(x), np.nanmin(x), x)
            for tname, fn in SCORE_TRANSFORMS[task].items():
                rows += evaluate(v, task, c, tname, fn(x))
        pl.DataFrame(rows).with_columns(benchmark=pl.lit(bench)).write_csv(bdir / "metrics.tsv", separator="\t")


if __name__ == "__main__":
    main()
