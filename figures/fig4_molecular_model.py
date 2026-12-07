"""Thesis v2 Figure 4 (Section III): what a molecular model for integration needs.

Panels
  A  MPRA mean within-element AUROC (21 Kircher elements, p-only labels), stepwise components
  B  dsQTL detection AP, common-coverage cohort (same cohort as the 2026-12-01 F3 table)
  C  caQTL detection AP, common-coverage cohort
  D  cell channels: signed Pearson r among positives (full cohort), two models
  E  cell channels: detection AP (full cohort), two models
  F  rank of GM12878 / other LCL channels among all 1,321 DNase output channels (needs all_channels npz)
Supplementary outputs (separate figures, same script): MPRA matched-cell channel test, scratch-arm snapshot (if E171 is
evaluated), E104/E108 biosample-as-input contrast (figS_cellcond), lineage table.

Reads only existing files; no benchmark-label fitting (labels are used only to compute metrics).
Usage: helper/env/in_env.sh python helper/analysis/thesis_v2/fig4_molecular_model.py [--replot] [--scratch-ep 19]
"""
import os
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'evaluation'))
import style, stats  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RES = Path(os.environ.get('GLM_ROOT', '.') + '/res')
DATA = Path(os.environ.get('GLM_ROOT', '.') + '/data')
BENCH = DATA / 'benchmark'
TAB = style.TAB_DIR
WORK = style.WORK
CACHE = WORK / 'fig4_cache'
K = ['chrom', 'pos', 'ref', 'alt']
B = stats.B_DEFAULT
SEED = stats.SEED
QTL = {'dart_yoruba_dsqtl_v1': 'dsQTL', 'dart_african_caqtl_v1': 'caQTL'}
MPRA = 'mpra_kircher_v1'
DACT = {'dnase': 'mol_dnase_active_dlogit', 'tf': 'mol_tf_active_dlogit'}
NOISE = {'qtl': 0.02, 'mpra': 0.02, 'traitgym': 0.01}   # known seed fluctuation (AGENT.md E052/E118/E139)

# ---------------------------------------------------------------- readouts
STEPS_A = [  # (display name, run dir, epoch, readout)
    ('State model (M)', 'E133_ss_A_cont', 113, 'M'),
    ('State + Atlas (M)', 'E140_ss_A_atlas', 113, 'M'),
    ('State + Atlas (M+A)', 'E140_ss_A_atlas', 113, 'MA'),
    ('State + Atlas, 1,050 bp (M+A)', 'E137_ss_D_ctx_atlas', 113, 'MA'),
]
SCRATCH = [  # snapshot option (same epoch); E165 has no molecular head -> base (masked null) LLR
    ('Scratch: state only (M)', 'E171_mol_state_scratch_nomlm', 'M'),
    ('Scratch: state + MLM (M)', 'E173_mol_state_scratch_mlm', 'M'),
    ('Scratch: state + Atlas (M)', 'E148_mol_atlas_scratch_nomlm', 'M'),
    ('Scratch: state + Atlas (M+A)', 'E148_mol_atlas_scratch_nomlm', 'MA'),
    ('Scratch: state + Atlas + MLM (M)', 'E149_mol_atlas_scratch_mlm', 'M'),
    ('Scratch: state + Atlas + MLM (M+A)', 'E149_mol_atlas_scratch_mlm', 'MA'),
    ('Scratch: MLM only (base LLR)', 'E165_scratch_mlmonly', 'LLR'),
]
EXT = {'AG-CAGE': 'AG-CAGE', 'AG-ATAC': 'AG-ATAC', 'ChromBPNet (GM12878)': 'ChromBPNet_GM12878', 'GPN-Star M447': 'GPN-Star-M447'}
UNSIGNED = ('MA', 'A')  # readouts used as is; everything else |x| for detection (as in the 2026-12-01 F3 table)


def unified_readouts(run, ep):
    """{bench: DataFrame[K + M (+A, MA)]}; M = mean of DNase/TF active Δlogit / calib SD; MA as registered in
    helper/analysis/ss_arms_compare.py (A = mean of 10 Atlas readouts / calib SD; MA = (|M|/SD|M| + A/SD_A)/2)."""
    u = RES / run / 'unified' / f'ep{ep:03d}'
    sd = json.loads((u / 'constants.json').read_text())['sd']
    cal = pl.read_parquet(u / 'calib_scores.parquet')
    mods = [c for c in cal.columns if c.startswith('mol_atlas_')]
    out = {}
    if mods:
        sd_at = {c: float(np.std(cal[c].to_numpy().astype(float))) for c in mods}
        absm_cal = np.abs(np.mean([cal[DACT[m]].to_numpy().astype(float) / sd[m] for m in sd], 0))
        a_cal = np.mean([cal[c].to_numpy().astype(float) / sd_at[c] for c in mods], 0)
        sd_m, sd_a = float(np.std(absm_cal)), float(np.std(a_cal))
    pre = f'{run}_ep{ep:03d}.'
    for b in [*QTL, MPRA]:
        s = pl.read_parquet(u / 'benchmark' / b / 'scores.parquet')
        M = np.mean([s[pre + DACT[m]].to_numpy().astype(float) / sd[m] for m in sd], 0)
        cols = {'M': M}
        if mods:
            A = np.mean([s[pre + c].to_numpy().astype(float) / sd_at[c] for c in mods], 0)
            cols['A'] = A
            cols['MA'] = (np.abs(M) / sd_m + A / sd_a) / 2
        out[b] = s.select(K).with_columns(**{k: pl.Series(v) for k, v in cols.items()})
    return out


def base_llr(run, ep):
    """Masked null base LLR (sequence_channels), for the MLM-only arm."""
    out = {}
    for b in [*QTL, MPRA]:
        s = pl.read_parquet(RES / run / 'sequence_channels' / f'ep{ep:03d}' / f'{b}.parquet')
        out[b] = s.select(K + ['null_llr']).rename({'null_llr': 'LLR'})
    return out


def variants(b):
    cols = K + ['label', 'effect', 'phylop241'] + (['element', 'cell_line', 'bios_annotation', 'bios_match'] if b == MPRA else [])
    return pl.read_parquet(BENCH / b / 'variants.parquet').select(cols).with_row_index('row')


GPN_SAME_PIPELINE = RES / 'E102_gpnstar_port' / 'benchmark'   # GPN-Star M447 200m calibrated LLR (reproduces released scores, E102)


def external(b, name):
    if name == 'GPN-Star M447' and b in (*QTL, MPRA):
        # thesis convention (writer request 01): QTL/MPRA GPN-Star reference = same-pipeline 200m calibrated LLR
        s = pl.read_parquet(GPN_SAME_PIPELINE / b / 'scores.parquet')
        return s.select(K + [pl.col('GPN-Star-M447-200m.llr_cal').alias('score')])
    f = BENCH / b / 'external_scores' / f'{EXT[name]}.parquet'
    if not f.exists():
        return None
    return pl.read_parquet(f).select(K + ['score'])


def detection(name, x):
    """Orientation for detection metrics: |x| except unsigned Atlas readouts (as in F3)."""
    return x if name.endswith(('(M+A)', '(A)')) or name.startswith('AG-') else np.abs(x)


# ---------------------------------------------------------------- fast metrics + bootstrap draws
def fast_ap(y, s):
    """Average precision identical to sklearn (ties grouped at distinct thresholds)."""
    o = np.argsort(-s, kind='mergesort')
    ss, yy = s[o], y[o]
    tps = np.cumsum(yy)
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    tp = tps[last]
    prec = tp / (last + 1)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def boot_variant_ap(y, scores, seed=SEED):
    rng = np.random.default_rng(seed)
    est = {k: fast_ap(y, s) for k, s in scores.items()}
    D = {k: np.empty(B) for k in scores}
    n = len(y)
    for i in range(B):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        for k, s in scores.items():
            D[k][i] = fast_ap(yy, s[idx])
    return est, D


def boot_pearson(x_by, eff, seed=SEED):
    rng = np.random.default_rng(seed)
    est = {k: stats.pearson(x, eff) for k, x in x_by.items()}
    D = {k: np.empty(B) for k in x_by}
    n = len(eff)
    for i in range(B):
        idx = rng.integers(0, n, n)
        for k, x in x_by.items():
            D[k][i] = np.corrcoef(x[idx], eff[idx])[0, 1]
    return est, D


def per_element_auroc(y, s, element):
    out = {}
    for e in np.unique(element):
        m = element == e
        if 0 < y[m].sum() < m.sum():
            out[e] = roc_auc_score(y[m], s[m])
    return out


def boot_elements(per, seed=SEED):
    """per: {score: {element: auroc}} -> est mean, draws (element bootstrap)."""
    names = list(per)
    els = sorted(per[names[0]])
    A = {k: np.array([per[k][e] for e in els]) for k in names}
    rng = np.random.default_rng(seed)
    picks = [rng.integers(0, len(els), len(els)) for _ in range(B)]
    est = {k: float(A[k].mean()) for k in names}
    D = {k: np.array([A[k][p].mean() for p in picks]) for k in names}
    return est, D, els


def ci(d):
    return tuple(np.percentile(d, [2.5, 97.5]))


def summarise(est, D, order, task, extra=None, pair='previous'):
    """Rows with estimate, CI, paired diff vs previous (or vs first) in `order`."""
    rows = []
    for i, k in enumerate(order):
        r = dict(score=k, est=est[k], lo=ci(D[k])[0], hi=ci(D[k])[1])
        if i > 0:
            ref = order[i - 1] if pair == 'previous' else order[0]
            dd = D[k] - D[ref]
            lo, hi = ci(dd)
            r.update(diff_vs=ref, diff=est[k] - est[ref], diff_lo=lo, diff_hi=hi,
                     ci_excludes_0=bool(lo > 0 or hi < 0), exceeds_seed=bool(abs(est[k] - est[ref]) > NOISE[task]))
        if extra:
            r.update(extra(k))
        rows.append(r)
    return rows


# ---------------------------------------------------------------- panel data
def load_steps(scratch_ep=None):
    """Return {bench: DataFrame (variants + one column per displayed score)} for A-C (common cohort)."""
    reads = {}
    for name, run, ep, ro in STEPS_A:
        reads.setdefault((run, ep), unified_readouts(run, ep))
    rows_sc = []
    if scratch_ep is not None:
        for name, run, ro in SCRATCH:
            try:
                if ro == 'LLR':
                    reads[(run, scratch_ep)] = base_llr(run, scratch_ep)
                else:
                    reads.setdefault((run, scratch_ep), unified_readouts(run, scratch_ep))
                rows_sc.append((name, run, scratch_ep, ro))
            except FileNotFoundError:
                print('scratch arm not available:', run, scratch_ep)
    out = {}
    for b in [*QTL, MPRA]:
        v = variants(b)
        for name, run, ep, ro in STEPS_A + rows_sc:
            d = reads[(run, ep)][b]
            assert d.select(K).equals(v.select(K)), (run, b)
            v = v.with_columns(pl.Series(name, d[ro].to_numpy().astype(float)))
        for name in ['AG-CAGE', 'AG-ATAC', 'GPN-Star M447'] + (['ChromBPNet (GM12878)'] if b in QTL else []):
            e = external(b, name)
            assert e.select(K).equals(v.select(K)), (name, b)
            v = v.with_columns(pl.Series(name, e['score'].to_numpy().astype(float)))
        out[b] = v
    return out, [r[0] for r in rows_sc]


def common_cohort(v, cols):
    m = np.ones(len(v), bool)
    for c in cols:
        m &= np.isfinite(v[c].to_numpy())
    return v.filter(pl.Series(m))


def verify_against_f3(data):
    """Recomputed readouts must reproduce the 2026-12-01 F3 per-variant columns (common cohort)."""
    src = Path('deliverables/gLM_thesis_figures_20261201/source')
    cmap = {'State model (M)': 'E133_ss_A_cont__ep113__M', 'State + Atlas (M)': 'E140_ss_A_atlas__ep113__M',
            'State + Atlas (M+A)': 'E140_ss_A_atlas__ep113__MA', 'State + Atlas, 1,050 bp (M+A)': 'E137_ss_D_ctx_atlas__ep113__MA'}
    rep = {}
    for b in [*QTL, MPRA]:
        f3 = pl.read_parquet(src / f'{b}_F3_common.parquet')
        j = f3.select(K + list(cmap.values())).join(data[b], on=K, how='left')
        rep[b] = dict(n_f3=len(f3))
        for name, col in cmap.items():
            r = np.corrcoef(j[col].to_numpy(), j[name].to_numpy())[0, 1]
            rep[b][name] = float(np.max(np.abs(j[col].to_numpy() - j[name].to_numpy())))
            assert r > 0.99999, (b, name, r)
    return rep


def panel_mpra(v, names, refs):
    y = v['label'].cast(bool).to_numpy()
    el = v['element'].to_numpy()
    per = {k: per_element_auroc(y, detection(k, v[k].to_numpy()), el) for k in names + refs}
    est, D, els = boot_elements(per)
    rows = summarise(est, D, names, 'mpra')
    rows += [dict(score=k, est=est[k], lo=ci(D[k])[0], hi=ci(D[k])[1], reference=True) for k in refs]
    for r in rows:
        r.update(bench=MPRA, metric='mean within-element AUROC (|M| for M; M+A as is)', n=len(v), npos=int(y.sum()),
                 n_elements=len(els))
    return rows, per


def panel_qtl_ap(v, names, refs, b):
    y = v['label'].cast(bool).to_numpy().astype(np.int8)
    sc = {k: detection(k, v[k].to_numpy()) for k in names + refs}
    est, D = boot_variant_ap(y, sc)
    rows = summarise(est, D, names, 'qtl')
    rows += [dict(score=k, est=est[k], lo=ci(D[k])[0], hi=ci(D[k])[1], reference=True,
                  diff_vs=names[-1], diff=est[k] - est[names[-1]], diff_lo=ci(D[k] - D[names[-1]])[0],
                  diff_hi=ci(D[k] - D[names[-1]])[1]) for k in refs]
    for r in rows:
        r.update(bench=b, metric='detection AP (common-coverage cohort)', n=len(v), npos=int(y.sum()))
    return rows


# ---- cell channels (D, E) ----
CH_RUNS = [('Continued model', 'E140_ss_A_atlas', 113), ('From-scratch model', 'E149_mol_atlas_scratch_mlm', 19)]
CH_SCORES = [('Active-channel mean', 'dnase_active'), ('GM12878', 'dnase_GM12878'), ('K562', 'dnase_K562'), ('HepG2', 'dnase_HepG2')]


def panel_channels():
    rows = []
    for b, lab in QTL.items():
        v = variants(b)
        y = v['label'].cast(bool).to_numpy()
        eff = v['effect'].to_numpy().astype(float)
        cbp = external(b, 'ChromBPNet (GM12878)')
        assert cbp.select(K).equals(v.select(K))
        cb = cbp['score'].to_numpy().astype(float)
        for model, run, ep in CH_RUNS:
            s = pl.read_parquet(RES / run / 'sequence_channels' / f'ep{ep:03d}' / f'{b}.parquet')
            assert s.select(K).equals(v.select(K))
            X = {nm: s[c].to_numpy().astype(float) for nm, c in CH_SCORES}
            X['ChromBPNet (GM12878)'] = cb
            assert all(np.isfinite(x).all() for x in X.values())
            order = [nm for nm, _ in CH_SCORES]
            # r among positives (signed)
            est, D = boot_pearson({k: x[y] for k, x in X.items()}, eff[y])
            for r in summarise(est, D, order, 'qtl', pair='first'):
                r.update(metric='Pearson r (positives)', n=int(y.sum()))
                rows.append(r)
            dd = D['ChromBPNet (GM12878)'] - D['GM12878']
            rows.append(dict(score='ChromBPNet (GM12878)', est=est['ChromBPNet (GM12878)'], lo=ci(D['ChromBPNet (GM12878)'])[0],
                             hi=ci(D['ChromBPNet (GM12878)'])[1], reference=True, metric='Pearson r (positives)', n=int(y.sum()),
                             diff_vs='GM12878', diff=est['ChromBPNet (GM12878)'] - est['GM12878'], diff_lo=ci(dd)[0], diff_hi=ci(dd)[1]))
            for r in rows[-5:]:
                r.update(bench=b, model=model, run=run, epoch=ep, npos=int(y.sum()))
            # AP full cohort (|x|)
            est, D = boot_variant_ap(y.astype(np.int8), {k: np.abs(x) for k, x in X.items()})
            for r in summarise(est, D, order, 'qtl', pair='first'):
                r.update(metric='detection AP (full cohort)', n=len(v))
                rows.append(r)
            dd = D['ChromBPNet (GM12878)'] - D['GM12878']
            rows.append(dict(score='ChromBPNet (GM12878)', est=est['ChromBPNet (GM12878)'], lo=ci(D['ChromBPNet (GM12878)'])[0],
                             hi=ci(D['ChromBPNet (GM12878)'])[1], reference=True, metric='detection AP (full cohort)', n=len(v),
                             diff_vs='GM12878', diff=est['ChromBPNet (GM12878)'] - est['GM12878'], diff_lo=ci(dd)[0], diff_hi=ci(dd)[1]))
            for r in rows[-5:]:
                r.update(bench=b, model=model, run=run, epoch=ep, npos=int(y.sum()))
            print('channels', b, model, flush=True)
    return rows


# ---- all channels (F) + MPRA matched channel ----
ALLCH = {'Continued model': RES / 'E140_ss_A_atlas/all_channels/ep113', 'From-scratch model': RES / 'E149_mol_atlas_scratch_mlm/all_channels/ep019'}
LCL_NAMES = ['GM06990', 'GM10248', 'GM10266', 'GM12864', 'GM12865', 'GM12878', 'GM12891', 'GM12892', 'GM13976', 'GM13977', 'GM20000']
YRI = ['GM18507', 'GM19238', 'GM19239', 'GM19240']


def biosamples():
    t = pl.read_csv(DATA / 'annot/ccre_biosample_state_v1/biosamples.tsv', separator='\t')
    t = t.with_columns(treated=pl.col('description').str.contains(r'\(treated\)'),
                       lcl=pl.col('biosample').is_in(LCL_NAMES),
                       lymph=(pl.col('classification') == 'primary cell') & pl.col('biosample').str.contains(r'T cell|T-cell|B cell|killer cell|T-helper'))
    return t


def all_channel_metrics(model, b):
    f = ALLCH[model] / f'{b}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    Dm = z['delta'].astype(np.float32)
    v = variants(b)
    y = v['label'].cast(bool).to_numpy()
    eff = v['effect'].to_numpy().astype(float)
    # r among positives, vectorised
    Xp = Dm[y]
    Xc = Xp - Xp.mean(0)
    ec = eff[y] - eff[y].mean()
    r = (Xc * ec[:, None]).sum(0) / np.sqrt((Xc ** 2).sum(0) * (ec ** 2).sum())
    yi = y.astype(np.int8)
    ap = np.array([fast_ap(yi, np.abs(Dm[:, j])) for j in range(Dm.shape[1])])
    act = z['active']
    am = np.where(act.any(1), (Dm * act).sum(1) / np.maximum(act.sum(1), 1), Dm.mean(1))
    ref = dict(active_r=stats.pearson(am[y], eff[y]), active_ap=fast_ap(yi, np.abs(am)),
               all_r=stats.pearson(Dm.mean(1)[y], eff[y]), all_ap=fast_ap(yi, np.abs(Dm.mean(1))), n=len(y), npos=int(y.sum()))
    return r, ap, ref


def panel_allchannels():
    bios = biosamples()
    rows, refs = [], []
    for model in ALLCH:
        for b, lab in QTL.items():
            res = all_channel_metrics(model, b)
            if res is None:
                print('missing all-channel npz:', model, b)
                continue
            r, ap, ref = res
            t = bios.select('col', 'biosample', 'description', 'classification', 'treated', 'lcl', 'lymph').with_columns(
                r=pl.Series(r), ap=pl.Series(ap))
            t = t.with_columns(rank_r=pl.col('r').rank('min', descending=True).cast(int),
                               rank_ap=pl.col('ap').rank('min', descending=True).cast(int),
                               model=pl.lit(model), bench=pl.lit(b), n=pl.lit(ref['n']), npos=pl.lit(ref['npos']))
            rows.append(t)
            top = {f'top20_{m}_{k}': int(t.sort(f'rank_{m}').head(20)[k].sum()) for m in ('r', 'ap') for k in ('lcl', 'lymph')}
            refs.append(dict(model=model, bench=b, **ref, **top, n_lcl=int(t['lcl'].sum()), n_lymph=int(t['lymph'].sum()),
                             active_rank_r=int((r > ref['active_r']).sum() + 1), active_rank_ap=int((ap > ref['active_ap']).sum() + 1)))
            print('all channels', model, b, flush=True)
    return (pl.concat(rows) if rows else None), refs


def panel_mpra_matched():
    bios = biosamples()
    v = variants(MPRA)
    y = v['label'].cast(bool).to_numpy()
    el = v['element'].to_numpy()
    meta = v.group_by('element').agg(pl.col('cell_line').first(), pl.col('bios_annotation').first(), pl.col('bios_match').first())
    out_rows, per_rows = [], []
    for model in ALLCH:
        f = ALLCH[model] / f'{MPRA}.npz'
        if not f.exists():
            print('missing MPRA all-channel npz:', model)
            continue
        z = np.load(f)
        Dm = z['delta'].astype(np.float32)
        act = z['active']
        am = np.where(act.any(1), (Dm * act).sum(1) / np.maximum(act.sum(1), 1), Dm.mean(1))
        matched = np.full(len(v), np.nan)
        for r in meta.iter_rows(named=True):
            if r['bios_annotation'] is None:
                continue
            cols = bios.filter(pl.col('annotation') == r['bios_annotation'])['col'].to_list()
            assert cols, r
            m = el == r['element']
            matched[m] = Dm[m][:, cols].mean(1)
        # per element: AUROC of |active mean| vs |matched channel| + rank of matched channel among all channels
        has = meta.filter(pl.col('bios_annotation').is_not_null())
        per = {'Active-channel mean': {}, 'Matched-cell channel': {}}
        for r in has.iter_rows(named=True):
            m = el == r['element']
            if not (0 < y[m].sum() < m.sum()):
                continue
            a1 = roc_auc_score(y[m], np.abs(am[m]))
            a2 = roc_auc_score(y[m], np.abs(matched[m]))
            per['Active-channel mean'][r['element']] = a1
            per['Matched-cell channel'][r['element']] = a2
            allc = np.array([roc_auc_score(y[m], np.abs(Dm[m][:, j])) for j in range(Dm.shape[1])])
            cols = bios.filter(pl.col('annotation') == r['bios_annotation'])['col'].to_list()
            per_rows.append(dict(model=model, element=r['element'], cell_line=r['cell_line'], bios_annotation=r['bios_annotation'],
                                 match=r['bios_match'], channel_cols=','.join(map(str, cols)),
                                 channel_biosample=bios.filter(pl.col('col').is_in(cols))['biosample'].to_list()[0],
                                 n=int(m.sum()), npos=int(y[m].sum()), auroc_active=a1, auroc_matched=a2,
                                 matched_rank=int((allc > a2).sum() + 1), n_channels=len(allc),
                                 best_channel_auroc=float(allc.max()), median_channel_auroc=float(np.median(allc))))
        for subset, keep in [('exact + proxy', None), ('exact', 'exact')]:
            sel = {k: {e: a for e, a in d.items() if keep is None or has.filter(pl.col('element') == e)['bios_match'][0] == keep}
                   for k, d in per.items()}
            est, D, els = boot_elements(sel)
            dd = D['Matched-cell channel'] - D['Active-channel mean']
            for k in sel:
                out_rows.append(dict(model=model, subset=subset, score=k, est=est[k], lo=ci(D[k])[0], hi=ci(D[k])[1],
                                     n_elements=len(els), n=int(np.isin(el, els).sum()), npos=int(y[np.isin(el, els)].sum()),
                                     diff=est['Matched-cell channel'] - est['Active-channel mean'] if k != 'Active-channel mean' else None,
                                     diff_lo=ci(dd)[0] if k != 'Active-channel mean' else None,
                                     diff_hi=ci(dd)[1] if k != 'Active-channel mean' else None))
        print('mpra matched', model, flush=True)
    return out_rows, per_rows


# ---------------------------------------------------------------- plotting helpers
def fmt_d(x):
    s = f'{x:+.3f}'
    return s.replace('0.', '.').replace('-', '−')


def seg_ref(ax, x0, x1, y, who, label, fs=5.8, ha='left', dy=0.0, text_x=None):
    ax.hlines(y, x0, x1, colors=style.REF[who], linestyles='--', lw=0.9, zorder=1)
    ax.text(x1 if text_x is None else text_x, y + dy, label, color=style.REF[who], fontsize=fs, ha=ha, va='bottom')


# ---------------------------------------------------------------- main figure
def ref_lines(ax, items, xlab):
    """Dashed reference lines across the axis with direct labels in a reserved zone right of the bars.
    items: list of (y, who, label); labels of close lines are pushed apart vertically."""
    lo, hi = ax.get_ylim()
    ys = sorted(items, key=lambda t: t[0])
    pos = []
    for y, who, lab in ys:
        yy = y
        if pos and yy - pos[-1] < 0.085 * (hi - lo):
            yy = pos[-1] + 0.085 * (hi - lo)
        pos.append(yy)
        ax.axhline(y, color=style.REF[who], ls='--', lw=0.9, zorder=1)
        ax.text(xlab, yy, lab, color=style.REF[who], fontsize=5.7, ha='left', va='center', linespacing=0.95,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.4, alpha=0.9), zorder=4)


def bars(ax, xs, rows, colors, width=0.72, dlabels=True, ymin=0.0):
    for x, r, c in zip(xs, rows, colors):
        ax.bar(x, r['est'] - ymin, bottom=ymin, width=width, color=c, edgecolor='none', zorder=2)
        ax.errorbar(x, r['est'], yerr=[[r['est'] - r['lo']], [r['hi'] - r['est']]], color='#333333', lw=0.7, capsize=1.5, zorder=3)
        if dlabels and r.get('diff') is not None and not r.get('reference'):
            star = '*' if r.get('ci_excludes_0') else ''
            span = ax.get_ylim()[1] - ax.get_ylim()[0]
            ax.text(x, ymin + 0.02 * span, 'Δ' + fmt_d(r['diff']) + star, ha='center', va='bottom', fontsize=5.6,
                    color='white', rotation=90, zorder=4)


def plot_main(res):
    fig = plt.figure(figsize=(style.WIDTH, 7.0))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.05], hspace=0.7, wspace=0.42,
                          left=0.085, right=0.99, top=0.935, bottom=0.065)
    names = [s[0] for s in STEPS_A]
    cols = style.STEPS[1:5]
    # ---- A
    ax = fig.add_subplot(gs[0, 0])
    rows = {r['score']: r for r in res['A']}
    ax.set_ylim(0.5, 0.78)
    bars(ax, range(4), [rows[n] for n in names], cols, ymin=0.5)
    ax.set_xlim(-0.55, 5.6)
    ref_lines(ax, [(rows['AG-CAGE']['est'], 'AlphaGenome', 'AG-CAGE'), (rows['GPN-Star M447']['est'], 'GPN-Star', 'GPN-Star\nM447')], 3.55)
    ax.set_xticks([])
    ax.set_ylabel('MPRA AUROC\n(mean within element)')
    ax.text(0.0, -0.05, f"{rows[names[0]]['n_elements']} elements, {rows[names[0]]['n']:,} variants", transform=ax.transAxes,
            ha='left', va='top', fontsize=5.9, color='#555555')
    style.panel_label(ax, 'A', x=-0.33)
    # ---- B, C
    for j, (b, lab) in enumerate(QTL.items()):
        ax = fig.add_subplot(gs[0, 1 + j])
        rows = {r['score']: r for r in res['BC'][b]}
        top = max(rows['AG-ATAC']['est'], rows[names[-1]]['hi']) * 1.22
        ax.set_ylim(0, top)
        bars(ax, range(4), [rows[n] for n in names], cols)
        ax.set_xlim(-0.55, 5.6)
        ref_lines(ax, [(rows['AG-ATAC']['est'], 'AlphaGenome', 'AG-ATAC'),
                       (rows['ChromBPNet (GM12878)']['est'], 'ChromBPNet', 'ChromBPNet\n(GM12878)')], 3.55)
        ax.set_xticks([])
        ax.set_ylabel(f'{lab} detection AP')
        n0 = rows[names[0]]
        ax.text(0.0, -0.05, f"{n0['npos']:,} positives / {n0['n']:,} variants", transform=ax.transAxes, ha='left', va='top',
                fontsize=5.9, color='#555555')
        style.panel_label(ax, 'BC'[j], x=-0.33)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(cols, names)], loc='upper center', ncol=4,
               bbox_to_anchor=(0.53, 0.998), fontsize=6.6, handlelength=1.0, columnspacing=1.2)
    # ---- D, E
    chcols = {'Active-channel mean': style.STEPS[1], 'GM12878': style.STEPS[4], 'K562': '#CFCFCF', 'HepG2': '#9A9A9A'}
    order = [nm for nm, _ in CH_SCORES]
    sub = gs[1, :].subgridspec(1, 2, wspace=0.22)
    for j, metric in enumerate(['Pearson r (positives)', 'detection AP (full cohort)']):
        ax = fig.add_subplot(sub[0, j])
        t = [r for r in res['DE'] if r['metric'] == metric]
        x0 = 0
        xt, xl = [], []
        for b, lab in QTL.items():
            gstart = x0
            for model, run, ep in CH_RUNS:
                s_ = {r['score']: r for r in t if r['bench'] == b and r['model'] == model}
                xs = [x0 + i for i in range(4)]
                bars(ax, xs, [s_[o] for o in order], [chcols[o] for o in order], width=0.8, dlabels=False)
                xt.append(x0 + 1.5)
                xl.append('Continued' if model.startswith('Continued') else 'From\nscratch')
                x0 += 4.8
            cbr = s_['ChromBPNet (GM12878)']
            ax.hlines(cbr['est'], gstart - 0.5, x0 - 1.3, colors=style.REF['ChromBPNet'], linestyles='--', lw=0.9, zorder=1)
            ax.text((gstart + x0 - 1.8) / 2, -0.17, lab, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=7)
            if b == list(QTL)[0]:
                ax.axvline(x0 - 0.2, color='#BBBBBB', lw=0.6, ls=':')
            x0 += 1.0
        ax.set_xticks(xt)
        ax.set_xticklabels(xl, fontsize=6.4)
        ax.tick_params(axis='x', length=0)
        if metric.startswith('Pearson'):
            ax.set_ylim(0, 0.85)
            ax.set_ylabel('QTL effect Pearson r\n(positives)')
        else:
            ax.set_ylim(0, 0.5)
            ax.set_ylabel('QTL detection AP\n(full cohort)')
        ax.set_xlim(-0.8, x0 - 1.2)
        style.panel_label(ax, 'DE'[j], x=-0.13)
    hs = [Patch(color=chcols[o], label=o + ('' if o == 'Active-channel mean' else ' channel')) for o in order]
    hs.append(Line2D([], [], color=style.REF['ChromBPNet'], ls='--', lw=0.9, label='ChromBPNet (GM12878)'))
    y_leg = gs[1, 0].get_position(fig).y1 + 0.018
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.53, y_leg), ncol=5, fontsize=6.5, handlelength=1.0, columnspacing=1.1)
    # ---- F, G
    if res.get('F') is not None:
        plot_rank_panel(fig, gs[2, :], res['F'], res['F_ref'])
    return fig


def plot_rank_panel(fig, gspec, t, refs):
    sub = gspec.subgridspec(1, 2, wspace=0.22)
    combos = [(m, b) for b in QTL for m in ALLCH]
    rng = np.random.default_rng(0)
    for j, (metric, lab) in enumerate([('r', 'Per-channel Pearson r\n(positives)'), ('ap', 'Per-channel detection AP\n(full cohort)')]):
        ax = fig.add_subplot(sub[0, j])
        xt, xl = [], []
        for i, (m, b) in enumerate(combos):
            d = t.filter((pl.col('model') == m) & (pl.col('bench') == b))
            if len(d) == 0:
                continue
            vals = d[metric].to_numpy()
            g = (d['biosample'] == 'GM12878').to_numpy()
            lcl = d['lcl'].to_numpy() & ~g
            ly = d['lymph'].to_numpy()
            other = ~lcl & ~g & ~ly
            jit = rng.uniform(-0.3, 0.3, len(vals))
            ax.scatter(i + jit[other], vals[other], s=1.0, color='#C8C8C8', lw=0, zorder=2, rasterized=True)
            ax.scatter(i + jit[ly], vals[ly], s=1.6, color=style.STEPS[1], lw=0, zorder=2.5, rasterized=True)
            ax.scatter(i + jit[lcl] * 0.6, vals[lcl], s=7, color=style.STEPS[3], lw=0.3, edgecolor='white', zorder=3)
            ax.scatter([i], vals[g], s=24, marker='D', color=style.STEPS[4], lw=0.5, edgecolor='white', zorder=4)
            rk = int(d.filter(pl.col('biosample') == 'GM12878')[f'rank_{metric}'][0])
            ax.text(i + 0.36, vals[g][0], f'{rk}', fontsize=5.9, va='center', ha='left', color=style.STEPS[4])
            rr = [x for x in refs if x['model'] == m and x['bench'] == b][0]
            ax.hlines(rr[f'active_{metric}'], i - 0.38, i + 0.38, color='#333333', lw=1.0, zorder=3.5)
            if metric == 'r' and (vals < -0.14).any():
                ax.text(i, -0.137, f'↓{int((vals < -0.14).sum())}', fontsize=5.5, color='#888888', ha='center', va='bottom')
            xt.append(i)
            xl.append('Continued' if m.startswith('Continued') else 'From scratch')
        for k, (bb, blab) in enumerate(QTL.items()):
            ax.text(0.5 + 2 * k, -0.17, blab, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=7)
        ax.axvline(1.5, color='#BBBBBB', lw=0.6, ls=':')
        ax.set_xticks(xt)
        ax.set_xticklabels(xl, fontsize=6.4)
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.6, 3.8)
        if metric == 'r':
            ax.set_ylim(-0.14, 0.82)
        ax.set_ylabel(lab)
        if j == 0:
            style.panel_label(ax, 'F', x=-0.13)
    hs = [Line2D([], [], marker='D', ls='', color=style.STEPS[4], markersize=4, label='GM12878 (rank of 1,321)'),
          Line2D([], [], marker='o', ls='', color=style.STEPS[3], markersize=3.2, label='Other lymphoblastoid lines (10)'),
          Line2D([], [], marker='o', ls='', color=style.STEPS[1], markersize=2.6, label='Primary lymphocytes'),
          Line2D([], [], marker='o', ls='', color='#C8C8C8', markersize=2.6, label='Other channels'),
          Line2D([], [], color='#333333', lw=1.0, label='Active-channel mean')]
    y_leg = gspec.get_position(fig).y1 + 0.018
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.53, y_leg), ncol=5, fontsize=6.3, handlelength=1.0, columnspacing=0.9)


# ---------------------------------------------------------------- supplementary: E104/E108 input conditioning
def cellcond():
    rows = []
    for exp, lab in [('E104_E101_ep89_bios', 'Input-conditioned model, epoch 89'), ('E108_E101_ep96_bios', 'Input-conditioned model, epoch 96')]:
        for b, blab in QTL.items():
            v = variants(b)
            y = v['label'].cast(bool).to_numpy()
            eff = v['effect'].to_numpy().astype(float)
            s = pl.read_parquet(RES / exp / f'scores_{b}.parquet')
            assert s.select(K).equals(v.select(K))
            u = s['llr_uncond'].to_numpy().astype(float)
            X = {'Aggregate features': s['llr_agg'].to_numpy() - u}
            for c in ['GM12878', 'K562', 'HepG2', 'GM12891', 'GM12892']:
                X[f'{c} state'] = s[f'llr_{c}'].to_numpy() - u
            order = list(X)
            est, D = boot_pearson({k: x[y] for k, x in X.items()}, eff[y])
            for r in summarise(est, D, order, 'qtl', pair='first'):
                r.update(exp=exp, model=lab, bench=b, metric='Pearson r (positives)', n=int(y.sum()), npos=int(y.sum()))
                rows.append(r)
            est, D = boot_variant_ap(y.astype(np.int8), {k: np.abs(x) for k, x in X.items()})
            for r in summarise(est, D, order, 'qtl', pair='first'):
                r.update(exp=exp, model=lab, bench=b, metric='detection AP (full cohort)', n=len(y), npos=int(y.sum()))
                rows.append(r)
            print('cellcond', exp, b, flush=True)
    return rows


def plot_cellcond(cc, de):
    """Paired difference vs the cell-agnostic readout: input-conditioned (E104/E108) vs output channels (E140, E149)."""
    fig, axes = plt.subplots(2, 2, figsize=(style.WIDTH, 4.0), sharex=True)
    groups = [('Input state,\n+3 epochs', 'E104', [r for r in cc if r['exp'].startswith('E104')]),
              ('Input state,\n+10 epochs', 'E108', [r for r in cc if r['exp'].startswith('E108')]),
              ('Output,\ncontinued', 'E140', [r for r in de if r.get('model') == 'Continued model']),
              ('Output,\nfrom scratch', 'E149', [r for r in de if r.get('model') == 'From-scratch model'])]
    keymap = {'GM12878': ['GM12878 state', 'GM12878'], 'K562': ['K562 state', 'K562'], 'HepG2': ['HepG2 state', 'HepG2']}
    ccol = {'GM12878': style.STEPS[4], 'K562': '#CFCFCF', 'HepG2': '#9A9A9A'}
    out = []
    for i, metric in enumerate(['Pearson r (positives)', 'detection AP (full cohort)']):
        for j, (b, blab) in enumerate(QTL.items()):
            ax = axes[i, j]
            x0 = 0
            xt = []
            for gl, gk, rows in groups:
                sub = {r['score']: r for r in rows if r['bench'] == b and r['metric'] == metric}
                for k, c in enumerate(['GM12878', 'K562', 'HepG2']):
                    r = next(sub[kk] for kk in keymap[c] if kk in sub)
                    ax.bar(x0 + k, r['diff'], width=0.8, color=ccol[c], zorder=2)
                    ax.errorbar(x0 + k, r['diff'], yerr=[[r['diff'] - r['diff_lo']], [r['diff_hi'] - r['diff']]], color='#333333',
                                lw=0.7, capsize=1.3, zorder=3)
                    out.append(dict(group=gl.replace('\n', ' '), source=gk, bench=b, metric=metric, channel=c, est=r['est'],
                                    baseline=r['diff_vs'], diff=r['diff'], diff_lo=r['diff_lo'], diff_hi=r['diff_hi'], n=r['n'], npos=r['npos']))
                xt.append(x0 + 1)
                x0 += 3.8
            ax.axhline(0, color='#555555', lw=0.6, zorder=2.5)
            ax.axvline(7.6 - 0.9, color='#BBBBBB', lw=0.6, ls=':')
            ax.set_xticks(xt)
            ax.set_xticklabels([g[0] for g in groups], fontsize=6.3)
            ax.tick_params(axis='x', length=0)
            if j == 0:
                ax.set_ylabel(('Δ Pearson r (positives)' if i == 0 else 'Δ detection AP') + '\nvs cell-agnostic readout')
            if i == 0:
                n = next(r for r in out if r['bench'] == b)['npos']
                ax.text(0.5, 1.02, f'{blab} ({n:,} positives)', transform=ax.transAxes, ha='center', va='bottom', fontsize=7)
            style.panel_label(ax, 'ABCD'[2 * i + j], x=-0.2 if j == 0 else -0.12)
    fig.legend(handles=[Patch(color=ccol[c], label=c) for c in ccol], loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=6.6)
    fig.subplots_adjust(wspace=0.22, hspace=0.32, top=0.9)
    return fig, out


# ---------------------------------------------------------------- lineage table
def lineage():
    e = pl.read_csv(RES / 'EXPERIMENTS.tsv', separator='\t', infer_schema_length=0, quote_char=None, truncate_ragged_lines=True)
    rows = [
        ('E086', 'MLM base (all chromosomes)', 'E020 ep76 (E010 recipe without packing)', 'Masked-language model on D4 cCRE + conserved windows, mouse cCREs, 128-species ortholog sequences; adaLN node-feature conditioning', 86),
        ('E109', 'Molecular head', 'E086 ep86', 'Adds an output head predicting element DNase / H3K4me3 / H3K27ac / CTCF high-vs-low state in 1,321 biosamples from sequence (node features null), trained jointly with MLM (factor likelihood)', '87-91'),
        ('E116', 'Molecular head, continued (control)', 'E109 ep91', 'No new target: E109 continued 5 epochs; sibling control for E115/E119 (not on the E140 path)', '92-96'),
        ('E119', '+ TF binding target', 'E109 ep91', 'Adds 1,011 ReMap TF-binding binary outputs (element level)', '92-96'),
        ('E129', 'TF model, continued', 'E119 ep96', 'No new target: continued 5 epochs (ep97-101); branch point for E133-E141', '97-101'),
        ('E133', 'State model', 'E129 ep101', 'No new target: continued to convergence (evaluated at ep113); DNase/mark state + TF outputs, MLM weight 1', '102-113 (to 127)'),
        ('E134', 'State model, MLM loss off', 'E129 ep101', 'As E133 with MLM loss weight 0 (same molecular rows); stopped at ep113', '102-113'),
        ('E140', 'State + Atlas', 'E129 ep101', 'As E133 + Atlas substitution head (3 alt x 10 AlphaGenome Atlas modalities, Huber, weight 0.528; benchmark windows excluded)', '102-113'),
        ('E136', 'State model, 1,050 bp', 'E129 ep101', 'As E133 with +/-350 bp input-only flanks', '102-113'),
        ('E137', 'State + Atlas, 1,050 bp', 'E129 ep101', 'As E136 + Atlas head (same as E140)', '102-113'),
    ]
    out = pl.DataFrame(rows, schema=['run', 'display_name', 'parent', 'what_changed', 'epochs'], orient='row')
    assert set(out['run']) <= set(e[e.columns[0]].to_list())
    return out.with_columns(source=pl.lit(str(RES / 'EXPERIMENTS.tsv') + ' + res/<run>/branched_from.txt / config.yaml'))


def e134_vs_e133():
    t = pl.read_csv(RES / 'E138_ss_arms_compare/all_epochs.tsv', separator='\t', infer_schema_length=10000)
    t = t.filter((pl.col('arm') == 'E134') & (pl.col('ctrl') == 'E133') & (pl.col('readout') == 'M'))
    last = t['ep'].max()
    t = t.filter(pl.col('ep') == last).select('ep', 'bench', 'metric', 'primary', 'arm_val', 'ctrl_val', 'diff', 'se')
    conv = pl.read_csv(RES / 'E138_ss_arms_compare/convergence.tsv', separator='\t', infer_schema_length=10000).filter(
        (pl.col('arm') == 'E134') & (pl.col('ctrl') == 'E133') & (pl.col('readout') == 'M')).select('bench', 'metric', 'noise', 'converged', 'verdict_if_converged')
    return t.join(conv, on=['bench', 'metric'], how='left').with_columns(
        diff_lo=pl.col('diff') - 1.96 * pl.col('se'), diff_hi=pl.col('diff') + 1.96 * pl.col('se'),
        source=pl.lit(str(RES / 'E138_ss_arms_compare/all_epochs.tsv')))


# ---------------------------------------------------------------- run
def write(rows, name):
    df = pl.DataFrame(rows, infer_schema_length=None) if isinstance(rows, list) else rows
    df.write_csv(TAB / name, separator='\t')
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--replot', action='store_true')
    p.add_argument('--scratch-ep', type=int, default=None, help='0-based epoch for the scratch snapshot (e.g. 19)')
    a = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    cf = CACHE / 'fig4_results.pkl'
    res = pickle.loads(cf.read_bytes()) if cf.exists() else {}
    t0 = time.time()
    if not a.replot or 'A' not in res:
        data, _ = load_steps()
        res['verify'] = verify_against_f3(data)
        names = [s[0] for s in STEPS_A]
        cohort = {}
        for b in data:
            req = names + ['AG-CAGE', 'AG-ATAC', 'GPN-Star M447'] + (['ChromBPNet (GM12878)'] if b in QTL else [])
            cohort[b] = common_cohort(data[b], req)
        res['A'], res['A_per'] = panel_mpra(cohort[MPRA], names, ['AG-CAGE', 'AG-ATAC', 'GPN-Star M447'])
        print('A done', time.time() - t0, flush=True)
        res['BC'] = {b: panel_qtl_ap(cohort[b], names, ['AG-ATAC', 'ChromBPNet (GM12878)', 'AG-CAGE', 'GPN-Star M447'], b) for b in QTL}
        # signed r on the common cohort (table only)
        res['BC_r'] = []
        for b in QTL:
            v = cohort[b]
            y = v['label'].cast(bool).to_numpy()
            eff = v['effect'].to_numpy().astype(float)
            sig = [n for n in names if n.endswith('(M)')] + ['ChromBPNet (GM12878)']
            est, D = boot_pearson({k: v[k].to_numpy()[y] for k in sig}, eff[y])
            for r in summarise(est, D, sig, 'qtl'):
                r.update(bench=b, metric='Pearson r (positives, common cohort)', n=int(y.sum()), npos=int(y.sum()))
                res['BC_r'].append(r)
        print('BC done', time.time() - t0, flush=True)
        pickle.dump(res, open(cf, 'wb'))
    if not a.replot or 'DE' not in res:
        res['DE'] = panel_channels()
        pickle.dump(res, open(cf, 'wb'))
        print('DE done', time.time() - t0, flush=True)
    # F and MPRA matched: recompute whenever new npz files appear
    have = sorted(str(f) for d in ALLCH.values() for f in d.glob('*.npz')) if any(d.exists() for d in ALLCH.values()) else []
    if res.get('F_have') != have:
        res['F'], res['F_ref'] = panel_allchannels()
        res['MM'], res['MM_per'] = panel_mpra_matched()
        res['F_have'] = have
        pickle.dump(res, open(cf, 'wb'))
        print('F done', time.time() - t0, flush=True)
    if 'CC' not in res:
        res['CC'] = cellcond()
        pickle.dump(res, open(cf, 'wb'))
    # scratch snapshot (optional)
    if a.scratch_ep is not None:
        sc = res.get('SC') if isinstance(res.get('SC'), dict) else {}
        # v4 --replot: reuse a cached snapshot unless the state + MLM arm (E173) became available since it was cached
        e173 = RES / 'E173_mol_state_scratch_mlm' / 'unified' / f'ep{a.scratch_ep:03d}' / 'constants.json'
        cached_ok = a.scratch_ep in sc and ('Scratch: state + MLM (M)' in {r['score'] for r in sc[a.scratch_ep]} or not e173.exists())
        if not (style.V4 and a.replot and cached_ok):
            sc[a.scratch_ep] = scratch_snapshot(a.scratch_ep)
            res['SC'] = sc
            pickle.dump(res, open(cf, 'wb'))
        else:
            print('scratch snapshot: cached', a.scratch_ep)

    # ---- tables
    rowsA = [dict(panel='A', **r, source='res/{E133_ss_A_cont,E140_ss_A_atlas,E137_ss_D_ctx_atlas}/unified/ep113 + data/benchmark/mpra_kircher_v1/external_scores') for r in res['A']]
    rowsBC = [dict(panel='BC'[list(QTL).index(r['bench'])], **r, source='res/*/unified/ep113 + external_scores; cohort = 2026-12-01 F3 common coverage') for b in QTL for r in res['BC'][b]]
    write(rowsA + rowsBC + [dict(panel='B/C table only', **r) for r in res['BC_r']], 'fig4_ABC_stepwise.tsv')
    write([dict(panel='D' if r['metric'].startswith('Pearson') else 'E', **r, source=f"res/{r['run']}/sequence_channels/ep{r['epoch']:03d}" if r.get('run') else '') for r in res['DE']], 'fig4_DE_cell_channels.tsv')
    if res.get('F') is not None:
        res['F'].write_csv(TAB / 'fig4_F_all_channels.tsv', separator='\t')
        write(res['F_ref'], 'fig4_F_reference_readouts.tsv')
        rk = res['F'].filter(pl.col('lcl')).select('model', 'bench', 'biosample', 'description', 'treated', 'r', 'rank_r', 'ap', 'rank_ap', 'n', 'npos')
        rk.sort(['model', 'bench', 'rank_r']).write_csv(TAB / 'fig4_F_lcl_ranks.tsv', separator='\t')
    if res.get('MM'):
        write(res['MM'], 'discussion_mpra_matched_channel.tsv')   # not in thesis (request 04); Discussion sentence only
        write(res['MM_per'], 'discussion_mpra_matched_channel_per_element.tsv')
    write([dict(**r) for r in res['CC']], 'figS3_cellcond_input_vs_output.tsv')
    lineage().write_csv(TAB / 'fig4_lineage.tsv', separator='\t')
    e134_vs_e133().write_csv(TAB / 'fig4_lineage_E134_minus_E133.tsv', separator='\t')
    (CACHE / 'verify_vs_F3.json').write_text(json.dumps(res['verify'], indent=2))

    # ---- figures
    fig = plot_main_v4(res) if style.V4 else plot_main(res)
    style.save(fig, 'fig4_molecular_components')
    fig, out = (plot_cellcond_v4 if style.V4 else plot_cellcond)(res['CC'], res['DE'])
    style.save(fig, 'figS3_cellcond_input_vs_output')
    write(out, 'figS3_cellcond_plotted.tsv')
    # MPRA matched-channel figure dropped from the thesis (request 04); tables kept as discussion_mpra_matched_channel*.tsv
    if res.get('SC'):
        for ep, rows in sorted(res['SC'].items()) if isinstance(res['SC'], dict) else []:
            if style.V4 and ep != a.scratch_ep:     # v4: render only the requested snapshot
                continue
            name = 'figS2_scratch_snapshot' if ep == 19 else f'figS2_scratch_snapshot_ep{ep + 1}'
            write(rows, f'{name}.tsv')
            style.save((plot_scratch_v4 if style.V4 else plot_scratch)(rows), name)
    print('done', time.time() - t0)


def plot_mpra_matched(mm, per):
    fig, axes = style.fig(2.5, ncols=2, gridspec_kw=dict(width_ratios=[1, 1.6]))
    ax = axes[0]
    x0 = 0
    xt, xl = [], []
    col = {'Active-channel mean': style.STEPS[1], 'Matched-cell channel': style.STEPS[4]}
    for model in ALLCH:
        for i, k in enumerate(col):
            r = [r for r in mm if r['model'] == model and r['subset'] == 'exact + proxy' and r['score'] == k]
            if not r:
                continue
            r = r[0]
            ax.bar(x0 + i, r['est'] - 0.5, bottom=0.5, width=0.8, color=col[k], zorder=2)
            ax.errorbar(x0 + i, r['est'], yerr=[[r['est'] - r['lo']], [r['hi'] - r['est']]], color='#333', lw=0.7, capsize=1.3, zorder=3)
            if k == 'Matched-cell channel':
                ax.text(x0 + i, 0.505, 'Δ' + fmt_d(r['diff']), rotation=90, color='white', fontsize=5.6, ha='center', va='bottom', zorder=4)
        xt.append(x0 + 0.5)
        xl.append('Continued' if model.startswith('Continued') else 'From scratch')
        x0 += 2.8
    ax.set_xticks(xt)
    ax.set_xticklabels(xl)
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(0.5, 0.75)
    ax.set_ylabel('MPRA AUROC, mean within element\n(16 human elements)')
    style.panel_label(ax, 'A', x=-0.42)
    ax = axes[1]
    p = pl.DataFrame(per).filter(pl.col('model') == 'Continued model').sort('auroc_active')
    ys = np.arange(len(p))
    for i, r in enumerate(p.iter_rows(named=True)):
        ax.plot([r['auroc_active'], r['auroc_matched']], [i, i], color='#BBBBBB', lw=0.8, zorder=1)
    ax.scatter(p['auroc_active'], ys, s=12, color=style.STEPS[1], zorder=2)
    ax.scatter(p['auroc_matched'], ys, s=12, color=style.STEPS[4], zorder=3)
    lbl = [f"{e} ({c}{'' if m == 'exact' else ', proxy'})" for e, c, m in zip(p['element'], p['cell_line'], p['match'])]
    ax.set_yticks(ys)
    ax.set_yticklabels(lbl, fontsize=5.6)
    ax.set_xlabel('Within-element AUROC (Continued model)')
    ax.grid(axis='x', color='#E6E6E6', lw=0.5)
    ax.grid(axis='y', visible=False)
    style.panel_label(ax, 'B', x=-0.6)
    fig.legend(handles=[Patch(color=c, label=k) for k, c in col.items()], loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.07), fontsize=6.6)
    fig.subplots_adjust(wspace=0.85)
    return fig


SCRATCH_CHAIN = ['Scratch: state only (M)', 'Scratch: state + Atlas (M)', 'Scratch: state + Atlas (M+A)', 'Scratch: state + Atlas + MLM (M+A)']
SCRATCH_EXTRA = [('Scratch: state + MLM (M)', 'Scratch: state only (M)'), ('Scratch: state + Atlas + MLM (M)', 'Scratch: state + Atlas (M)'), ('Scratch: MLM only (base LLR)', None)]


def scratch_snapshot(ep):
    """Same-epoch snapshot of the from-scratch arms on the A-C cohorts. Chain diffs vs previous step; E149 M vs E148 M;
    MLM-only arm reported without a paired step (different readout)."""
    data, avail = load_steps(scratch_ep=ep)
    chain = [n for n in SCRATCH_CHAIN if n in avail]
    extra = [(n, ref) for n, ref in SCRATCH_EXTRA if n in avail]
    names = chain + [n for n, _ in extra]
    rows = []
    for b in [*QTL, MPRA]:
        req = names + ['AG-CAGE', 'AG-ATAC', 'GPN-Star M447'] + (['ChromBPNet (GM12878)'] if b in QTL else []) + [s[0] for s in STEPS_A]
        v = common_cohort(data[b], req)
        y = v['label'].cast(bool).to_numpy()
        if b == MPRA:
            el = v['element'].to_numpy()
            refs = ['AG-CAGE', 'GPN-Star M447']
            per = {k: per_element_auroc(y, detection(k, v[k].to_numpy()), el) for k in names + refs}
            est, D, els = boot_elements(per)
            meta = dict(metric='mean within-element AUROC', n_elements=len(els))
        else:
            refs = ['AG-ATAC', 'ChromBPNet (GM12878)']
            est, D = boot_variant_ap(y.astype(np.int8), {k: detection(k, v[k].to_numpy()) for k in names + refs})
            meta = dict(metric='detection AP (common-coverage cohort)')
        r = summarise(est, D, chain, 'mpra' if b == MPRA else 'qtl')
        for n, ref in extra:
            x = dict(score=n, est=est[n], lo=ci(D[n])[0], hi=ci(D[n])[1])
            if ref and ref in est:
                dd = D[n] - D[ref]
                x.update(diff_vs=ref, diff=est[n] - est[ref], diff_lo=ci(dd)[0], diff_hi=ci(dd)[1],
                         ci_excludes_0=bool(ci(dd)[0] > 0 or ci(dd)[1] < 0))
            r.append(x)
        r += [dict(score=k, est=est[k], lo=ci(D[k])[0], hi=ci(D[k])[1], reference=True) for k in refs]
        for x in r:
            x.update(bench=b, epoch=ep + 1, n=len(v), npos=int(y.sum()), **meta)
        rows += r
        print('scratch', b, flush=True)
    return rows


def plot_scratch(rows):
    fig, axes = style.fig(2.5, ncols=3)
    chain = [n for n in SCRATCH_CHAIN if any(r['score'] == n for r in rows)]
    has = lambda n: any(r['score'] == n for r in rows)
    SM = 'Scratch: state + MLM (M)'   # side branch from state only (paired vs state only); hatched
    show = chain[:1] + ([SM] if has(SM) else []) + chain[1:] + (['Scratch: MLM only (base LLR)'] if has('Scratch: MLM only (base LLR)') else [])
    pal = {n: c for n, c in zip(SCRATCH_CHAIN, style.STEPS[1:5])}
    pal[SM] = style.STEPS[1]
    pal['Scratch: MLM only (base LLR)'] = style.REF['Other LM']
    for j, (b, lab) in enumerate([(MPRA, 'MPRA AUROC\n(mean within element)'), *[(k, f'{v} detection AP') for k, v in QTL.items()]]):
        ax = axes[j]
        rr = {r['score']: r for r in rows if r['bench'] == b}
        ymin = 0.5 if b == MPRA else 0.0
        ax.set_ylim(ymin, 0.78 if b == MPRA else max(rr['AG-ATAC']['est'], max(rr[n]['hi'] for n in show)) * 1.22)
        n0 = len(ax.patches)
        bars(ax, range(len(show)), [rr[n] for n in show], [pal[n] for n in show], ymin=ymin)
        if SM in show:
            p = ax.patches[n0 + show.index(SM)]
            p.set_hatch('//////'); p.set_edgecolor(style.STEPS[3]); p.set_linewidth(0)
        ax.set_xlim(-0.55, len(show) + 1.7)
        if b == MPRA:
            ref_lines(ax, [(rr['AG-CAGE']['est'], 'AlphaGenome', 'AG-CAGE'), (rr['GPN-Star M447']['est'], 'GPN-Star', 'GPN-Star\nM447')], len(show) - 0.4)
        else:
            ref_lines(ax, [(rr['AG-ATAC']['est'], 'AlphaGenome', 'AG-ATAC'), (rr['ChromBPNet (GM12878)']['est'], 'ChromBPNet', 'ChromBPNet\n(GM12878)')], len(show) - 0.4)
        ax.set_xticks([])
        ax.set_ylabel(lab)
        style.panel_label(ax, 'ABC'[j], x=-0.33)
    ep = rows[0]['epoch']
    fig.legend(handles=[Patch(facecolor=pal[n], edgecolor=style.STEPS[3] if n == SM else 'none', hatch='//////' if n == SM else None, linewidth=0,
                              label=n.replace('Scratch: s', 'S').replace('Scratch: M', 'M')) for n in show], loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 1.13), fontsize=6.4, title=f'From scratch, {ep} epochs', title_fontsize=6.6)
    fig.subplots_adjust(wspace=0.55)
    return fig


# ================================================================ v4 layouts (request 12: >= 8 pt at 6.5 in, dark text only)
# Same cached statistics as v3; only the drawing changes. Reference lines go into one shared legend (no direct coloured
# labels), no per-bar values, no epoch/seed text.
LEG = dict(frameon=False, fontsize=9, handlelength=1.3, handletextpad=0.5, columnspacing=1.1, borderaxespad=0.0)
REFSTY = {'AlphaGenome': dict(color=style.REF['AlphaGenome'], ls='--', lw=1.0),
          'GPN-Star M447': dict(color=style.REF['GPN-Star'], ls='--', lw=1.0),
          'ChromBPNet': dict(color=style.REF['ChromBPNet'], ls='--', lw=1.0)}


def ax_in(fig, x, top, w, h):
    """Axes placed in inches: x from the left edge, top from the top edge."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])


def letter_in(fig, ax, letter, dx=0.48, dy=0.06):
    """Panel letter dx inches left of the axes' left edge, dy inches above its top."""
    W, H = fig.get_size_inches()
    p = ax.get_position()
    fig.text(p.x0 - dx / W, p.y1 + dy / H, letter, fontsize=style.PANEL_FS, fontweight='bold', color='black', ha='left', va='bottom')


def hline(ax, y, who):
    ax.axhline(y, zorder=1, **REFSTY[who])


def ref_handle(who):
    return Line2D([], [], label=who, **REFSTY[who])


def vbars(ax, xs, rows, colors, width=0.72, ymin=0.0, edge=None):
    for i, (x, r, c) in enumerate(zip(xs, rows, colors)):
        ec = edge[i] if edge else None
        ax.bar(x, r['est'] - ymin, bottom=ymin, width=width, color=c, edgecolor=ec or 'none', lw=1.2 if ec else 0, zorder=2)
        ax.errorbar(x, r['est'], yerr=[[r['est'] - r['lo']], [r['hi'] - r['est']]], color='#333333', lw=0.8, capsize=1.8, zorder=3)


def group_label(ax, x, text, dy=-15):
    ax.annotate(text, xy=(x, 0), xycoords=('data', 'axes fraction'), xytext=(0, dy), textcoords='offset points',
                ha='center', va='top', fontsize=9, color='#222222')


def plot_main_v4(res):
    W, H = style.WIDTH, 6.25
    fig = plt.figure(figsize=(W, H))
    names = [s[0] for s in STEPS_A]
    cols = style.STEPS[1:5]
    X3, W3 = [0.50, 2.70, 4.90], 1.52          # three panels in row 1
    X2, W2 = [0.50, 3.80], 2.62                # two panels in rows 2, 3
    T1, H1 = 0.72, 1.28                        # row 1 top / height (inches from the top)
    T2, H2 = 2.52, 1.15
    T3, H3 = 4.60, 1.15
    # ---- A: MPRA
    ax = ax_in(fig, X3[0], T1, W3, H1)
    rows = {r['score']: r for r in res['A']}
    ax.set_ylim(0.5, 0.80)
    vbars(ax, range(4), [rows[n] for n in names], cols, ymin=0.5)
    hline(ax, rows['AG-CAGE']['est'], 'AlphaGenome')
    hline(ax, rows['GPN-Star M447']['est'], 'GPN-Star M447')
    # the one step the text cites: M -> M + A of the same model
    r1, r2 = rows[names[1]], rows[names[2]]
    yb = max(r1['hi'], r2['hi']) + 0.016
    ax.plot([1, 1, 2, 2], [yb - 0.006, yb, yb, yb - 0.006], color='#333333', lw=0.8, zorder=4)
    ax.text(1.5, yb + 0.003, f"+{r2['est'] - r1['est']:.3f}", ha='center', va='bottom', fontsize=8, color='#222222')
    ax.set_xlim(-0.6, 3.6)
    ax.set_xticks([])
    ax.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax.set_ylabel('MPRA AUROC')
    letter_in(fig, ax, 'A')
    # ---- B, C: QTL detection AP (common cohort)
    for j, (b, lab) in enumerate(QTL.items()):
        ax = ax_in(fig, X3[1 + j], T1, W3, H1)
        rows = {r['score']: r for r in res['BC'][b]}
        ax.set_ylim(0, 0.6 if b == 'dart_yoruba_dsqtl_v1' else 0.5)
        vbars(ax, range(4), [rows[n] for n in names], cols)
        hline(ax, rows['AG-ATAC']['est'], 'AlphaGenome')
        hline(ax, rows['ChromBPNet (GM12878)']['est'], 'ChromBPNet')
        ax.set_xlim(-0.6, 3.6)
        ax.set_xticks([])
        ax.set_ylabel(f'{lab} detection AP')
        letter_in(fig, ax, 'BC'[j])
    lab4 = ['State model (M)', 'State + Atlas (M)', 'State + Atlas (M + A)', 'State + Atlas, 1,050 bp (M + A)']
    hs = [Patch(color=c, label=n) for c, n in zip(cols, lab4)] + [ref_handle('AlphaGenome'), ref_handle('GPN-Star M447'), ref_handle('ChromBPNet')]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 1 - 0.02 / H), ncol=4, **LEG)
    # ---- D, E: cell channels
    chcols = {'Active-channel mean': style.STEPS[1], 'GM12878': style.STEPS[4], 'K562': '#CFCFCF', 'HepG2': '#9A9A9A'}
    order = [nm for nm, _ in CH_SCORES]
    for j, metric in enumerate(['Pearson r (positives)', 'detection AP (full cohort)']):
        ax = ax_in(fig, X2[j], T2, W2, H2)
        t = [r for r in res['DE'] if r['metric'] == metric]
        x0 = 0
        xt, xl = [], []
        for b, lab in QTL.items():
            gstart = x0
            for model, run, ep in CH_RUNS:
                s_ = {r['score']: r for r in t if r['bench'] == b and r['model'] == model}
                vbars(ax, [x0 + i for i in range(4)], [s_[o] for o in order], [chcols[o] for o in order], width=0.8)
                xt.append(x0 + 1.5)
                xl.append('Continued' if model.startswith('Continued') else 'From\nscratch')
                x0 += 4.8
            ax.hlines(s_['ChromBPNet (GM12878)']['est'], gstart - 0.5, x0 - 1.3, zorder=1, colors=REFSTY['ChromBPNet']['color'],
                      linestyles='--', lw=1.0)
            group_label(ax, (gstart + x0 - 1.8) / 2, lab, dy=-23)
            if b == list(QTL)[0]:
                ax.axvline(x0 - 0.2, color='#BBBBBB', lw=0.6, ls=':')
            x0 += 1.0
        ax.set_xticks(xt)
        ax.set_xticklabels(xl)
        ax.tick_params(axis='x', length=0, pad=2)
        ax.set_xlim(-0.8, x0 - 1.2)
        if metric.startswith('Pearson'):
            ax.set_ylim(0, 0.85)
            ax.set_ylabel('Effect Pearson r')
        else:
            ax.set_ylim(0, 0.5)
            ax.set_ylabel('Detection AP')
        letter_in(fig, ax, 'DE'[j])
    hs = [Patch(color=chcols[o], label=o) for o in order]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 1 - (T2 - 0.40) / H), ncol=4, **LEG)
    # ---- F: all 1,321 channels
    plot_rank_panel_v4(fig, res['F'], res['F_ref'], X2, W2, T3, H3)
    return fig


def plot_rank_panel_v4(fig, t, refs, X2, W2, T3, H3):
    H = fig.get_size_inches()[1]
    combos = [(m, b) for b in QTL for m in ALLCH]
    rng = np.random.default_rng(0)
    for j, (metric, lab) in enumerate([('r', 'Effect Pearson r'), ('ap', 'Detection AP')]):
        ax = ax_in(fig, X2[j], T3, W2, H3)
        xt, xl = [], []
        for i, (m, b) in enumerate(combos):
            d = t.filter((pl.col('model') == m) & (pl.col('bench') == b))
            vals = d[metric].to_numpy()
            g = (d['biosample'] == 'GM12878').to_numpy()
            lcl = d['lcl'].to_numpy() & ~g
            ly = d['lymph'].to_numpy()
            other = ~lcl & ~g & ~ly
            jit = rng.uniform(-0.3, 0.3, len(vals))
            ax.scatter(i + jit[other], vals[other], s=1.2, color='#C8C8C8', lw=0, zorder=2, rasterized=True)
            ax.scatter(i + jit[ly], vals[ly], s=1.8, color=style.STEPS[1], lw=0, zorder=2.5, rasterized=True)
            ax.scatter(i + jit[lcl] * 0.6, vals[lcl], s=9, color=style.STEPS[3], lw=0.3, edgecolor='white', zorder=3)
            ax.scatter([i], vals[g], s=30, marker='D', color=style.STEPS[4], lw=0.5, edgecolor='white', zorder=4)
            rk = int(d.filter(pl.col('biosample') == 'GM12878')[f'rank_{metric}'][0])
            ax.text(i + 0.36, vals[g][0], f'{rk}', fontsize=8, va='center', ha='left', color='#222222')
            rr = [x for x in refs if x['model'] == m and x['bench'] == b][0]
            ax.hlines(rr[f'active_{metric}'], i - 0.38, i + 0.38, color='#222222', lw=1.1, zorder=3.5)
            xt.append(i)
            xl.append('Continued' if m.startswith('Continued') else 'From\nscratch')
        for k, (bb, blab) in enumerate(QTL.items()):
            group_label(ax, 0.5 + 2 * k, blab, dy=-23)
        ax.axvline(1.5, color='#BBBBBB', lw=0.6, ls=':')
        ax.set_xticks(xt)
        ax.set_xticklabels(xl)
        ax.tick_params(axis='x', length=0, pad=2)
        ax.set_xlim(-0.6, 3.75)
        if metric == 'r':
            ax.set_ylim(-0.14, 0.82)
        ax.set_ylabel(lab)
        if j == 0:
            letter_in(fig, ax, 'F')
    hs = [Line2D([], [], marker='D', ls='', color=style.STEPS[4], markersize=5, label='GM12878 (rank)'),
          Line2D([], [], marker='o', ls='', color=style.STEPS[3], markersize=4, label='Other LCLs'),
          Line2D([], [], marker='o', ls='', color=style.STEPS[1], markersize=3.5, label='Lymphocytes'),
          Line2D([], [], marker='o', ls='', color='#C8C8C8', markersize=3.5, label='Other channels'),
          Line2D([], [], color='#222222', lw=1.1, label='Active-channel mean')]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 1 - (T3 - 0.40) / H), ncol=5, **LEG)


SCRATCH_V4 = [('Scratch: state only (M)', 'state only', style.STEPS[1]),
              ('Scratch: state + MLM (M)', 'state + MLM', style.STEPS[2]),
              ('Scratch: state + Atlas (M)', 'state + Atlas', style.STEPS[3]),
              ('Scratch: state + Atlas + MLM (M)', 'state + Atlas + MLM', style.STEPS[4]),
              ('Scratch: MLM only (base LLR)', 'MLM only (LLR)', 'white')]   # open bar: no molecular head, base-head LLR


def plot_scratch_v4(rows):
    W, H = style.WIDTH, 2.45
    fig = plt.figure(figsize=(W, H))
    have = {r['score'] for r in rows}
    show = [s for s in SCRATCH_V4 if s[0] in have]
    X3, W3, T, Hh = [0.50, 2.70, 4.90], 1.52, 0.62, 1.70
    for j, (b, lab) in enumerate([(MPRA, 'MPRA AUROC'), *[(k, f'{v} detection AP') for k, v in QTL.items()]]):
        ax = ax_in(fig, X3[j], T, W3, Hh)
        rr = {r['score']: r for r in rows if r['bench'] == b}
        ymin = 0.5 if b == MPRA else 0.0
        ax.set_ylim(ymin, 0.80 if b == MPRA else (0.6 if b == 'dart_yoruba_dsqtl_v1' else 0.5))
        vbars(ax, range(len(show)), [rr[n] for n, _, _ in show], [c for _, _, c in show], ymin=ymin,
              edge=[style.STEPS[1] if c == 'white' else None for _, _, c in show])
        if b == MPRA:
            hline(ax, rr['AG-CAGE']['est'], 'AlphaGenome')
            hline(ax, rr['GPN-Star M447']['est'], 'GPN-Star M447')
            ax.set_yticks([0.5, 0.6, 0.7, 0.8])
        else:
            hline(ax, rr['AG-ATAC']['est'], 'AlphaGenome')
            hline(ax, rr['ChromBPNet (GM12878)']['est'], 'ChromBPNet')
        ax.set_xlim(-0.6, len(show) - 0.4)
        ax.set_xticks([])
        ax.set_ylabel(lab)
        letter_in(fig, ax, 'ABC'[j])
    hs = [Patch(facecolor=c, edgecolor=style.STEPS[1] if c == 'white' else 'none', lw=1.2 if c == 'white' else 0, label=l)
          for _, l, c in show] + [ref_handle('AlphaGenome'), ref_handle('GPN-Star M447'), ref_handle('ChromBPNet')]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 1 - 0.02 / H), ncol=4, **LEG)
    return fig


def plot_cellcond_v4(cc, de):
    """As plot_cellcond (same plotted values and table), v4 layout: no epoch text, 8-9 pt."""
    W, H = style.WIDTH, 3.95
    fig = plt.figure(figsize=(W, H))
    groups = [('Input,\nearly', 'E104', [r for r in cc if r['exp'].startswith('E104')]),
              ('Input,\nlate', 'E108', [r for r in cc if r['exp'].startswith('E108')]),
              ('Output,\ncontinued', 'E140', [r for r in de if r.get('model') == 'Continued model']),
              ('Output,\nfrom scratch', 'E149', [r for r in de if r.get('model') == 'From-scratch model'])]
    keymap = {'GM12878': ['GM12878 state', 'GM12878'], 'K562': ['K562 state', 'K562'], 'HepG2': ['HepG2 state', 'HepG2']}
    ccol = {'GM12878': style.STEPS[4], 'K562': '#CFCFCF', 'HepG2': '#9A9A9A'}
    X, Wa = [0.95, 3.85], 2.55
    T, Ha = [0.50, 2.16], 1.28
    out = []
    for i, metric in enumerate(['Pearson r (positives)', 'detection AP (full cohort)']):
        for j, (b, blab) in enumerate(QTL.items()):
            ax = ax_in(fig, X[j], T[i], Wa, Ha)
            x0 = 0
            xt = []
            for gl, gk, rows in groups:
                sub = {r['score']: r for r in rows if r['bench'] == b and r['metric'] == metric}
                for k, c in enumerate(['GM12878', 'K562', 'HepG2']):
                    r = next(sub[kk] for kk in keymap[c] if kk in sub)
                    ax.bar(x0 + k, r['diff'], width=0.8, color=ccol[c], zorder=2)
                    ax.errorbar(x0 + k, r['diff'], yerr=[[r['diff'] - r['diff_lo']], [r['diff_hi'] - r['diff']]], color='#333333',
                                lw=0.8, capsize=1.5, zorder=3)
                    out.append(dict(group=gl.replace('\n', ' '), source=gk, bench=b, metric=metric, channel=c, est=r['est'],
                                    baseline=r['diff_vs'], diff=r['diff'], diff_lo=r['diff_lo'], diff_hi=r['diff_hi'], n=r['n'], npos=r['npos']))
                xt.append(x0 + 1)
                x0 += 3.8
            ax.axhline(0, color='#555555', lw=0.6, zorder=2.5)
            ax.axvline(7.6 - 0.9, color='#BBBBBB', lw=0.6, ls=':')
            ax.set_xlim(-0.8, x0 - 1.0)
            ax.set_xticks(xt)
            ax.set_xticklabels([g[0] for g in groups] if i == 1 else [])
            ax.tick_params(axis='x', length=0, pad=2)
            if j == 0:
                ax.set_ylabel(('Δ Pearson r' if i == 0 else 'Δ detection AP') + '\nvs cell-agnostic')
            if i == 0:
                ax.set_title(blab, fontsize=9, pad=4)
            letter_in(fig, ax, 'ABCD'[2 * i + j], dx=0.62 if j == 0 else 0.48)
    fig.legend(handles=[Patch(color=ccol[c], label=c) for c in ccol], loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 1 - 0.02 / H), **LEG)
    return fig, out


if __name__ == '__main__':
    main()
