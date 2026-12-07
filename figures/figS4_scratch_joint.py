"""Thesis v2 Figure 6 (Section V): from-scratch joint training of molecular and MLM objectives.

Re-runnable; reads only existing score files and picks up any new evaluation epoch automatically
(including the state-only arm E171 as its ep004/009/014/019 evaluations appear).

Arms (same architecture, human+mouse+ortholog corpus, seed 0, global token budget; all node conditions null):
  E171 Scratch: state only               (DNase/TF state targets; no Atlas, MLM weight 0)   4-GPU DDP
  E148 Scratch: state + Atlas            (state + Atlas substitution targets, MLM weight 0)  1 GPU
  E173 Scratch: state + MLM              (E149 minus Atlas; MLM weight 1)                     1 GPU
  E149 Scratch: state + Atlas + MLM      (same + MLM weight 1)                                1 GPU
  E165 Scratch: MLM only                 (molecular weight 0, MLM weight 1)                  4-GPU DDP
Molecular panels form the 2x2 state only -> + Atlas / + MLM -> + Atlas + MLM; base-head panels compare MLM only with
state + Atlas + MLM (and state + MLM once its sequence_channels evaluation exists).
Readouts
  M        mean over keys of constants.json 'sd' of mol_<k>_active_dlogit / sd[k] (fixed calibration set, no labels)
  base LLR masked null-condition LLR (log p(alt) - log p(ref)), both strands (sequence_channels/epNNN)
Metrics (no fitting on benchmark labels): QTL detection AP of |score| on the full cohort; signed Pearson r among
QTL positives; MPRA mean within-element AUROC of |score| (21 elements); TraitGym AP (|M| or -LLR) on the
phyloP241<2.27 stratum. 95% CIs: paired bootstrap (stats.py, B=1000, fixed seed): QTL variants, MPRA elements,
TraitGym match groups.
"""
import sys, json, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'evaluation'))
import style, stats
import numpy as np
import polars as pl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

RES = Path(os.environ.get('GLM_ROOT', '.') + '/res')
BENCH_DIR = Path(os.environ.get('GLM_ROOT', '.') + '/data/benchmark')
K = ['chrom', 'pos', 'ref', 'alt']
EPOCHS = [4, 9, 14, 19]                      # file index; completed epochs = index + 1
CACHE = style.WORK / 'fig6_cache'
CACHE.mkdir(parents=True, exist_ok=True)
SEED_BAND = {'qtl': 0.02, 'mpra': 0.02, 'tg': 0.01}

ARMS = {
    'state': dict(run='E171_mol_state_scratch_nomlm', name='Scratch: state only', color=style.STEPS[1], marker='o', ls='-', mfc=None),
    'smlm':  dict(run='E173_mol_state_scratch_mlm', name='Scratch: state + MLM', color=style.STEPS[2], marker='^', ls='-', mfc=None),
    'atlas': dict(run='E148_mol_atlas_scratch_nomlm', name='Scratch: state + Atlas', color=style.STEPS[3], marker='s', ls='-', mfc=None),
    'joint': dict(run='E149_mol_atlas_scratch_mlm', name='Scratch: state + Atlas + MLM', color=style.STEPS[4], marker='D', ls='-', mfc=None),
    'mlm':   dict(run='E165_scratch_mlmonly', name='Scratch: MLM only', color=style.STEPS[1], marker='o', ls='--', mfc='white'),
}
METRICS = {   # id: bench, stratum, kind, axis label
    'ds_AP':      ('dart_yoruba_dsqtl_v1', 'all', 'AP', 'dsQTL detection AP'),
    'ca_AP':      ('dart_african_caqtl_v1', 'all', 'AP', 'caQTL detection AP'),
    'ds_r':       ('dart_yoruba_dsqtl_v1', 'all', 'r', 'dsQTL effect r'),
    'ca_r':       ('dart_african_caqtl_v1', 'all', 'r', 'caQTL effect r'),
    'mpra_AUROC': ('mpra_kircher_v1', 'all', 'mpra', 'MPRA AUROC'),
    'cx_nc_AP':   ('traitgym_complex_v1', 'nonconserved', 'tg', 'Complex non-cons. AP'),
    'me_nc_AP':   ('traitgym_mendelian_v1', 'nonconserved', 'tg', 'Mendelian non-cons. AP'),
    'mpra_nc_AUROC': ('mpra_kircher_v1', 'nonconserved', 'mpra', 'MPRA non-cons. AUROC'),
    'me_AP':      ('traitgym_mendelian_v1', 'all', 'tg', 'Mendelian AP'),
    'cx_AP':      ('traitgym_complex_v1', 'all', 'tg', 'Complex AP'),
}
# comparisons: readout, base arm, changed arm, label
PAIRS = [('M', 'state', 'atlas', '+ Atlas (vs state only)'), ('M', 'state', 'smlm', '+ MLM (vs state only)'),
         ('M', 'atlas', 'joint', '+ MLM (vs state + Atlas)'), ('M', 'smlm', 'joint', '+ Atlas (vs state + MLM)'),
         ('base', 'mlm', 'joint', '+ state + Atlas (vs MLM only)'), ('base', 'mlm', 'smlm', '+ state (vs MLM only)'),
         ('base', 'smlm', 'joint', '+ Atlas (vs state + MLM)')]

_V = {}
def variants(bench):
    if bench not in _V:
        _V[bench] = pl.read_parquet(BENCH_DIR / bench / 'variants.parquet')
    return _V[bench]

def m_dir(run, ep):
    return RES / run / 'unified' / f'ep{ep:03d}'

def m_files(run, ep):
    d = m_dir(run, ep)
    benches = {m[0] for m in METRICS.values()}
    fs = [d / 'constants.json'] + [d / 'benchmark' / b / 'scores.parquet' for b in benches]
    return fs

def base_files(run, ep):
    d = RES / run / 'sequence_channels' / f'ep{ep:03d}'
    benches = {m[0] for m in METRICS.values()}
    return [d / 'SOURCE.json'] + [d / f'{b}.parquet' for b in benches]

def available(readout, arm, ep):
    run = ARMS[arm]['run']
    fs = m_files(run, ep) if readout == 'M' else base_files(run, ep)
    if not all(f.exists() for f in fs):
        return False
    if max(f.stat().st_mtime for f in fs) > time.time() - 120:   # still being written / synced
        return False
    if readout == 'base':
        return bool(json.loads(fs[0].read_text()).get('all_five_complete'))
    return True

def load(readout, arm, ep, bench):
    run = ARMS[arm]['run']
    v = variants(bench)
    if readout == 'M':
        d = m_dir(run, ep)
        sd = json.loads((d / 'constants.json').read_text())['sd']
        s = pl.read_parquet(d / 'benchmark' / bench / 'scores.parquet')
        assert s.select(K).equals(v.select(K)), (run, ep, bench)
        cols = {}
        for k in sd:
            c = [c for c in s.columns if c.endswith(f'.mol_{k}_active_dlogit')]
            assert len(c) == 1, (run, ep, k, c)
            cols[k] = c[0]
        return np.mean([s[cols[k]].to_numpy().astype(float) / sd[k] for k in sd], axis=0), str(d / 'benchmark' / bench / 'scores.parquet')
    f = RES / run / 'sequence_channels' / f'ep{ep:03d}' / f'{bench}.parquet'
    s = pl.read_parquet(f)
    assert s.select(K).equals(v.select(K)), (run, ep, bench)
    return s['null_llr'].to_numpy().astype(float), str(f)

def detect(readout, bench, x):
    if readout == 'base' and bench.startswith('traitgym'):
        return -x
    return np.abs(x)

def compute(readout, metric, ep, a, b):
    """Paired bootstrap for arms a (baseline) and b (one change) at one epoch; cached by source mtimes."""
    bench, stratum, kind, _ = METRICS[metric]
    xa, fa = load(readout, a, ep, bench)
    xb, fb = load(readout, b, ep, bench)
    sig = f'{os.path.getmtime(fa):.0f}_{os.path.getmtime(fb):.0f}'
    cf = CACHE / f'{readout}_{metric}_ep{ep:03d}_{a}_{b}.json'
    if cf.exists():
        c = json.loads(cf.read_text())
        if c.get('sig') == sig:
            return c
    v = variants(bench)
    y = v['label'].to_numpy().astype(int)
    phy = v['phylop241'].to_numpy()
    mask = np.ones(len(v), bool) if stratum == 'all' else (np.isfinite(phy) & (phy < 2.27))
    if kind == 'r':
        ef = v['effect'].to_numpy().astype(float)
        pos = mask & (y == 1) & np.isfinite(ef) & np.isfinite(xa) & np.isfinite(xb)
        r = stats.boot_pearson({a: xa[pos], b: xb[pos]}, ef[pos])
        n, npos, units = int(pos.sum()), int(pos.sum()), int(pos.sum())
    elif kind == 'mpra':
        el = v['element'].to_numpy()
        r = stats.boot_mpra(y[mask], {a: detect(readout, bench, xa)[mask], b: detect(readout, bench, xb)[mask]}, el[mask])
        n, npos, units = int(mask.sum()), int(y[mask].sum()), r['n_elements']
    else:
        groups = v['match_group'].to_numpy()[mask] if kind == 'tg' else None
        r = stats.boot(stats.ap, y[mask], {a: detect(readout, bench, xa)[mask], b: detect(readout, bench, xb)[mask]}, groups=groups)
        n, npos = int(mask.sum()), int(y[mask].sum())
        units = int(len(np.unique(groups))) if groups is not None else n
    out = dict(sig=sig, readout=readout, metric=metric, bench=bench, stratum=stratum, kind=kind, epoch_file=ep, epochs=ep + 1,
               a=a, b=b, est_a=r['est'][a], est_b=r['est'][b], ci_a=list(r['ci'][a]), ci_b=list(r['ci'][b]),
               diff=r['diff'][b], diff_ci=list(r['diff_ci'][b]), n=n, npos=npos, units=units, src_a=fa, src_b=fb)
    cf.write_text(json.dumps(out, indent=1))
    return out

def _task(args):
    return compute(*args)

def references():
    """Point estimates of external / reference scores on the same full cohorts and metric definitions."""
    rows = []
    def ext(bench, name):
        if name == 'ARSENAL_released':   # same source as Fig. 5A: our pipeline's scoring of the released weights (E001)
            f = RES / 'E001_external_baselines' / 'benchmark' / bench / 'scores.parquet'
            e = pl.read_parquet(f).select(K + ['ARSENAL_v3.llr']).rename({'ARSENAL_v3.llr': 'score'})
            src = f'{f}::ARSENAL_v3.llr'
        else:
            f = BENCH_DIR / bench / 'external_scores' / f'{name}.parquet'
            e = pl.read_parquet(f); src = str(f)
        s = variants(bench).select(K).join(e, on=K, how='left', maintain_order='left', validate='1:1')
        return s['score'].to_numpy().astype(float), src
    for metric, (bench, stratum, kind, _) in METRICS.items():
        v = variants(bench); y = v['label'].to_numpy().astype(int); phy = v['phylop241'].to_numpy()
        mask = np.ones(len(v), bool) if stratum == 'all' else (np.isfinite(phy) & (phy < 2.27))
        names = {'dart': ['GPN-Star-M447', 'ARSENAL_released', 'ChromBPNet_GM12878'],
                 'mpra': ['GPN-Star-M447', 'AG-CAGE'], 'trai': ['GPN-Star-M447']}[bench[:4]]
        for name in names:
            x, f = ext(bench, name)
            cov = mask & np.isfinite(x)
            if cov.sum() < 0.999 * mask.sum():   # only (near-)full-cohort references in a full-cohort panel
                continue
            mask_ref = cov
            mk = mask_ref
            if kind == 'r':
                ef = v['effect'].to_numpy(); pos = mk & (y == 1) & np.isfinite(ef)
                val = stats.pearson(x[pos], ef[pos]); n = int(pos.sum()); npos = n
            elif kind == 'mpra':
                det = x if name.startswith('AG') else np.abs(x)
                val = stats.mpra_auroc(y[mk], det[mk], v['element'].to_numpy()[mk]); n = int(mk.sum()); npos = int(y[mk].sum())
            else:   # TraitGym external scores are already oriented (higher = more likely causal); QTL use |score|
                det = x if bench.startswith('traitgym') or name.startswith('AG') else np.abs(x)
                val = stats.ap(y[mk], det[mk]); n = int(mk.sum()); npos = int(y[mk].sum())
            rows.append(dict(metric=metric, reference=name, value=val, n=n, npos=npos, source=f))
        if kind in ('AP', 'tg'):
            rows.append(dict(metric=metric, reference='random', value=float(y[mask].mean()), n=int(mask.sum()), npos=int(y[mask].sum()), source='prevalence'))
        if kind == 'mpra':
            rows.append(dict(metric=metric, reference='random', value=0.5, n=int(mask.sum()), npos=int(y[mask].sum()), source='chance'))
    return pl.DataFrame(rows)

REF_NAME = {'GPN-Star-M447': 'GPN-Star M447', 'ARSENAL_released': 'ARSENAL (released)',
            'ChromBPNet_GM12878': 'ChromBPNet (GM12878)', 'AG-CAGE': 'AG-CAGE', 'random': 'Random'}
REF_COLOR = {'GPN-Star-M447': style.REF['GPN-Star'], 'ARSENAL_released': style.REF['Other LM'],
             'ChromBPNet_GM12878': style.REF['ChromBPNet'], 'AG-CAGE': style.REF['AlphaGenome'], 'random': '#9A9A9A'}

def main():
    tasks = []
    for readout, a, b, _ in PAIRS:
        metrics = list(METRICS)
        for ep in EPOCHS:
            if available(readout, a, ep) and available(readout, b, ep):
                tasks += [(readout, m, ep, a, b) for m in metrics]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('FIG6_WORKERS', 8))) as ex:
        res = list(ex.map(_task, tasks))
    R = pl.DataFrame([{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items() if k != 'sig'} for r in res])
    refs = references()
    write_tables(R, refs)
    if style.V4:   # v2 (figures/) and v3 are frozen; only v4 renders
        plot(res, refs)
        plot_supp(res, refs)
    else:
        print('THESIS_V4 not set: tables updated, figures not rendered (v2/v3 frozen)')
    return res, refs

def write_tables(R, refs):
    T = style.TAB_DIR; T.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in R.iter_rows(named=True):
        ci_a, ci_b, dci = json.loads(r['ci_a']), json.loads(r['ci_b']), json.loads(r['diff_ci'])
        band = SEED_BAND['tg' if r['kind'] == 'tg' else ('mpra' if r['kind'] == 'mpra' else 'qtl')]
        rows.append(dict(readout=r['readout'], metric=r['metric'], bench=r['bench'], stratum=r['stratum'], epochs=r['epochs'],
                         baseline=ARMS[r['a']]['name'], changed=ARMS[r['b']]['name'],
                         baseline_value=r['est_a'], baseline_ci_lo=ci_a[0], baseline_ci_hi=ci_a[1],
                         changed_value=r['est_b'], changed_ci_lo=ci_b[0], changed_ci_hi=ci_b[1],
                         diff=r['diff'], diff_ci_lo=dci[0], diff_ci_hi=dci[1],
                         ci_excludes_0=bool(dci[0] > 0 or dci[1] < 0), seed_band=band, exceeds_seed_band=bool(abs(r['diff']) > band),
                         n=r['n'], npos=r['npos'], resample_units=r['units'],
                         unit_type={'r': 'positive variants', 'mpra': 'elements', 'tg': 'match groups', 'AP': 'variants'}[r['kind']],
                         source_baseline=r['src_a'], source_changed=r['src_b']))
    P = pl.DataFrame(rows).sort(['readout', 'changed', 'metric', 'epochs'])
    P.write_csv(T / 'fig6_paired.tsv', separator='\t')
    # long table of every plotted curve point (marginal CI from the paired call that contains the arm)
    pts = {}
    for r in rows:
        for side in ('baseline', 'changed'):
            key = (r['readout'], r[side], r['metric'], r['epochs'])
            if key not in pts:
                pts[key] = dict(readout=r['readout'], model=r[side], metric=r['metric'], bench=r['bench'], stratum=r['stratum'],
                                epochs=r['epochs'], value=r[f'{side}_value'], ci_lo=r[f'{side}_ci_lo'], ci_hi=r[f'{side}_ci_hi'],
                                n=r['n'], npos=r['npos'], resample_units=r['resample_units'], unit_type=r['unit_type'],
                                source=r[f'source_{side}'])
    pl.DataFrame(list(pts.values())).sort(['readout', 'model', 'metric', 'epochs']).write_csv(T / 'fig6_curves.tsv', separator='\t')
    refs.write_csv(T / 'fig6_references.tsv', separator='\t')

REF_LS = {'random': (0, (1, 1.5)), 'ARSENAL_released': '-.'}
MDOT = (0, (1, 1.2))
M_ARMS = ['state', 'smlm', 'atlas', 'joint']

def _disp(arm):
    return ARMS[arm]['name'].replace('Scratch: ', '')

def _rcol(name):
    return style.CHANCE if name == 'random' else REF_COLOR[name]

def _points(res):
    pts = {}
    for r in res:
        for arm, est, ci in ((r['a'], r['est_a'], r['ci_a']), (r['b'], r['est_b'], r['ci_b'])):
            pts.setdefault((r['readout'], arm, r['metric']), {})[r['epochs']] = (est, ci)
    return pts

def _curve(ax, pts, ref, readout, arms, metric, ylab, refs_here, ylim, letter=None, xlabel=True, lx=-0.3, nticks=4):
    for name in refs_here:
        if (metric, name) in ref:
            ax.axhline(ref[(metric, name)], color=_rcol(name), ls=REF_LS.get(name, '--'), lw=0.9, zorder=1)
    for arm in arms:
        d = pts.get((readout, arm, metric))
        if not d:
            continue
        ep = sorted(d)
        A = ARMS[arm]
        ax.plot(ep, [d[e][0] for e in ep], color=A['color'], ls=A['ls'], marker=A['marker'], ms=4,
                mfc=A['mfc'] or A['color'], mec=A['color'], mew=1.0, lw=1.4, zorder=3, clip_on=False)
    ax.set_xticks([5, 10, 15, 20]); ax.set_xlim(3.5, 21.5); ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nticks))
    if xlabel:
        ax.set_xlabel('Training epochs')
    else:
        ax.tick_params(axis='x', labelbottom=False)
    ax.set_ylabel(ylab, labelpad=3)
    if letter:
        style.panel_label(ax, letter, x=lx, y=1.04)

def _ref_handles(names):
    return ([Line2D([], [], color=_rcol(n), ls=REF_LS.get(n, '--'), lw=1.0) for n in names],
            [('Chance' if n == 'random' else REF_NAME[n]) for n in names])

def _arm_handle(a):
    A = ARMS[a]
    return Line2D([], [], color=A['color'], marker=A['marker'], ls=A['ls'], ms=4.5, lw=1.4,
                  mfc=A['mfc'] or A['color'], mec=A['color'], mew=1.0)

def _legend(fig, slot, handles, labels, ncol):
    lax = fig.add_subplot(slot); lax.axis('off')
    lax.legend(handles, labels, ncol=ncol, loc='center', fontsize=9, frameon=False, columnspacing=1.4,
               handlelength=2.4, handletextpad=0.5, labelspacing=0.35, borderpad=0.0)

def _b_arms(res):
    return ['mlm'] + (['smlm'] if any(r['readout'] == 'base' and 'smlm' in (r['a'], r['b']) for r in res) else []) + ['joint']

def plot(res, refs):
    """Main figure (v3/v4 Fig. 5): A-C molecular readout M; D-E base-head effect r; F base-head detection AP and MPRA AUROC."""
    pts = _points(res)
    ref = {(q['metric'], q['reference']): q['value'] for q in refs.iter_rows(named=True)}
    fig = plt.figure(figsize=(style.WIDTH, 5.75))
    outer = GridSpec(4, 1, figure=fig, height_ratios=[0.5, 1, 0.0, 1.25], hspace=0.36,
                     left=0.095, right=0.985, top=0.995, bottom=0.08)
    g1 = outer[1].subgridspec(1, 3, wspace=0.5)
    g2 = outer[3].subgridspec(1, 3, wspace=0.5)
    spec1 = [('A', 'ds_AP', 'dsQTL AP (M)', ['ChromBPNet_GM12878', 'random'], (0.0, 0.41)),
             ('B', 'ca_AP', 'caQTL AP (M)', ['ChromBPNet_GM12878', 'random'], (0.05, 0.42)),
             ('C', 'mpra_AUROC', 'MPRA AUROC (M)', ['GPN-Star-M447', 'AG-CAGE', 'random'], (0.49, 0.73))]
    for i, (L, metric, ylab, rn, yl) in enumerate(spec1):
        _curve(fig.add_subplot(g1[0, i]), pts, ref, 'M', M_ARMS, metric, ylab, rn, yl, letter=L)
    b_arms = _b_arms(res)
    mcol = ARMS['joint']['color']
    for i, (L, metric, ylab, yl) in enumerate([('D', 'ds_r', 'dsQTL r (base LLR)', (-0.03, 0.75)),
                                                ('E', 'ca_r', 'caQTL r (base LLR)', (-0.03, 0.62))]):
        ax = fig.add_subplot(g2[0, i])
        dm = pts.get(('M', 'joint', metric))
        if dm:
            ax.axhline(dm[max(dm)][0], color=mcol, ls=MDOT, lw=1.0, zorder=1)
        _curve(ax, pts, ref, 'base', b_arms, metric, ylab, ['GPN-Star-M447', 'ARSENAL_released'], yl, letter=L)
    gf = g2[0, 2].subgridspec(3, 1, hspace=0.25)
    fspec = [('ds_AP', 'dsQTL\nAP', (0.015, 0.040)), ('ca_AP', 'caQTL\nAP', (0.077, 0.100)),
             ('mpra_AUROC', 'MPRA\nAUROC', (0.48, 0.69))]
    for k, (metric, ylab, (lo, hi)) in enumerate(fspec):
        ax = fig.add_subplot(gf[k, 0])
        dm = pts.get(('M', 'joint', metric))
        if dm and dm[max(dm)][0] <= hi:
            ax.axhline(dm[max(dm)][0], color=mcol, ls=MDOT, lw=1.0, zorder=1)
        _curve(ax, pts, ref, 'base', b_arms, metric, ylab, ['GPN-Star-M447', 'ARSENAL_released', 'random'], (lo, hi),
               letter='F' if k == 0 else None, xlabel=(k == 2), nticks=2, lx=-0.3)
        ax.yaxis.set_label_coords(-0.27, 0.5)
    names = ['ChromBPNet_GM12878', 'ARSENAL_released', 'random']
    rh, rl = _ref_handles(['GPN-Star-M447', 'AG-CAGE'] + names)
    handles = [_arm_handle(a) for a in M_ARMS] + [_arm_handle('mlm'), Line2D([], [], color=mcol, ls=MDOT, lw=1.2)] + rh
    labels = [_disp(a) for a in M_ARMS] + [_disp('mlm'), 'M, state + Atlas + MLM'] + rl
    order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    _legend(fig, outer[0], [handles[k] for k in order], [labels[k] for k in order], 3)
    style.save(fig, 'figS4_scratch_joint')

def plot_supp(res, refs):
    """Supplementary figure (v3/v4 Supp. S3): non-conserved strata of M and paired differences at the latest common epoch."""
    pts = _points(res)
    ref = {(q['metric'], q['reference']): q['value'] for q in refs.iter_rows(named=True)}
    fig = plt.figure(figsize=(style.WIDTH, 6.0))
    g_leg = GridSpec(1, 1, figure=fig, left=0.02, right=0.98, top=0.995, bottom=0.90)
    g1 = GridSpec(1, 3, figure=fig, left=0.29, right=0.985, top=0.855, bottom=0.66, wspace=0.10)
    g3 = GridSpec(1, 3, figure=fig, left=0.29, right=0.985, top=0.53, bottom=0.08, wspace=0.10)
    # A-C: endpoint (last evaluated epoch of each model) with 95% CI; no epoch axis (v4 rule)
    spec1 = [('A', 'cx_nc_AP', 'Complex AP (non-cons.)', ['GPN-Star-M447', 'random'], (0.08, 0.18)),
             ('B', 'me_nc_AP', 'Mendelian AP (non-cons.)', ['GPN-Star-M447', 'random'], (0.0, 0.31)),
             ('C', 'mpra_nc_AUROC', 'MPRA AUROC (non-cons.)', ['GPN-Star-M447', 'AG-CAGE', 'random'], (0.49, 0.72))]
    ypos_arm = np.arange(len(M_ARMS))[::-1]
    for i, (L, metric, xlab, rn, xl) in enumerate(spec1):
        ax = fig.add_subplot(g1[0, i])
        for name in rn:
            if (metric, name) in ref:
                ax.axvline(ref[(metric, name)], color=_rcol(name), ls=REF_LS.get(name, '--'), lw=0.9, zorder=1)
        for yy, arm in zip(ypos_arm, M_ARMS):
            d = pts.get(('M', arm, metric))
            if not d:
                continue
            est, ci = d[max(d)]
            A = ARMS[arm]
            ax.errorbar(est, yy, xerr=[[est - ci[0]], [ci[1] - est]], fmt=A['marker'], color=A['color'], ms=4.5,
                        mew=1.0, lw=1.1, capsize=1.8, zorder=3)
        ax.set_yticks(ypos_arm); ax.set_yticklabels([_disp(a) for a in M_ARMS] if i == 0 else [])
        if i:
            ax.tick_params(axis='y', length=0)
        ax.set_ylim(-0.6, len(M_ARMS) - 0.4); ax.set_xlim(*xl)
        ax.grid(axis='y', visible=False); ax.grid(axis='x', visible=True)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.set_xlabel(xlab)
        style.panel_label(ax, L, x=-0.06 if i else -0.98, y=1.05)
    order = ['ds_r', 'ca_r', 'ds_AP', 'ca_AP', 'mpra_AUROC', 'mpra_nc_AUROC', 'cx_nc_AP', 'me_nc_AP']
    rowlab = {'ds_r': 'dsQTL r', 'ca_r': 'caQTL r', 'ds_AP': 'dsQTL AP', 'ca_AP': 'caQTL AP', 'mpra_AUROC': 'MPRA AUROC',
              'mpra_nc_AUROC': 'MPRA AUROC (non-cons.)', 'cx_nc_AP': 'Complex AP (non-cons.)', 'me_nc_AP': 'Mendelian AP (non-cons.)'}
    letters = iter('DEF')
    def diff_panel(ax, comps, xlab, ylabels=True):
        ypos = np.arange(len(order))[::-1]
        for yy, metric in zip(ypos, order):
            band = SEED_BAND['tg' if METRICS[metric][2] == 'tg' else 'qtl']
            if not style.V5:   # request 14: no run-to-run band in v5
                ax.add_patch(plt.Rectangle((-band, yy - 0.42), 2 * band, 0.84, color='#E6E6E6', lw=0, zorder=0))
        ax.axvline(0, color='#555555', lw=0.7, zorder=1)
        for k, (readout, a, b) in enumerate(comps):
            mfc = 'white' if a == 'smlm' else ARMS[b]['color']   # hollow marker = compared with state + MLM
            sel = [r for r in res if r['readout'] == readout and r['a'] == a and r['b'] == b]
            if not sel:
                continue
            ep = max(r['epochs'] for r in sel)
            off = -(k - (len(comps) - 1) / 2) * 0.26
            for yy, metric in zip(ypos, order):
                r = [q for q in sel if q['metric'] == metric and q['epochs'] == ep]
                if not r:
                    continue
                r = r[0]
                ax.errorbar(r['diff'], yy + off, xerr=[[r['diff'] - r['diff_ci'][0]], [r['diff_ci'][1] - r['diff']]],
                            fmt=ARMS[b]['marker'], color=ARMS[b]['color'], mfc=mfc, mew=1.0, ms=4, lw=1.1, capsize=1.8, zorder=3)
        ax.set_yticks(ypos); ax.set_yticklabels([rowlab[m] for m in order] if ylabels else [])
        if not ylabels:
            ax.tick_params(axis='y', length=0)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.grid(axis='y', visible=False); ax.grid(axis='x', visible=True)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.set_xlabel(xlab)
        style.panel_label(ax, next(letters), x=-0.06 if not ylabels else -0.98, y=1.03)
    ax_j = fig.add_subplot(g3[0, 0]); ax_k = fig.add_subplot(g3[0, 1]); ax_l = fig.add_subplot(g3[0, 2])
    diff_panel(ax_j, [('M', 'state', 'atlas'), ('M', 'smlm', 'joint')], 'Δ M, adding Atlas')
    diff_panel(ax_k, [('M', 'state', 'smlm'), ('M', 'atlas', 'joint')], 'Δ M, adding MLM', ylabels=False)
    diff_panel(ax_l, [('base', 'mlm', 'joint'), ('base', 'mlm', 'smlm'), ('base', 'smlm', 'joint')],
               'Δ base LLR, adding\nmolecular targets', ylabels=False)
    rh, rl = _ref_handles(['GPN-Star-M447', 'AG-CAGE', 'random'])
    handles = [Line2D([], [], color=ARMS[a]['color'], marker=ARMS[a]['marker'], ls='none', ms=4.5) for a in M_ARMS] + rh + [
        Line2D([], [], color=ARMS['joint']['color'], marker='D', ls='none', ms=4.5, mfc='white', mew=1.0),
        Patch(color='#E6E6E6')]
    labels = [_disp(a) for a in M_ARMS] + rl + ['Compared with state + MLM', 'Run-to-run variation']
    if style.V5:
        handles, labels = handles[:-1], labels[:-1]
    _legend(fig, g_leg[0, 0], handles, labels, 3)
    style.save(fig, 'figS4_joint_paired')

if __name__ == '__main__':
    main()
