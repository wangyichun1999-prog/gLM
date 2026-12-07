"""Thesis v2 supplementary figure (Section II, optional): AlphaGenome vs GPN-Star within the E145 conservation strata,
2026-12-02.

Full TraitGym matched_9 benchmarks (3,380 Mendelian / 11,400 complex variants; not the midterm complete-coverage subset).
Strata (E145 main suite P, thresholds fixed before any AUPRC was computed; see res/E145_conservation_strata/README.md):
  A        site conserved (phyloP241 >= 2.27)
  B∪C      site not conserved at phyloP241, but conserved at another time scale (site) or in the surrounding region
  D_aln    annotations complete, no constraint detected, 447-way alignment adequate (>= 50% primates and non-primates)
  D_lowaln annotations complete, no constraint detected, alignment insufficient
Scores (higher = more likely causal): GPN-Star V100, GPN-Star M447 (released calibrated scores, TraitGym external_scores),
AG max modality (midterm definition: per-modality Atlas max|effect| -> percentile on the midterm chr21 grid
-> -log10(1 - q + 1e-4), max over 10 modalities; reproduces the midterm values to 6e-5), AG AVI.
Metric: pooled AUPRC within stratum; 95% CI and paired differences from 1,000 match-group cluster bootstrap resamples
(stats.boot). No model is fitted on labels.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'evaluation'))
import style, stats
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = os.environ.get('GLM_ROOT', '.') + '/data/benchmark'
E145 = os.environ.get('GLM_ROOT', '.') + '/res/E145_conservation_strata/variant_strata.tsv'
GRID = os.environ.get('AG_GPN_ROOT', '.') + '/data/percentile_grid.npz'   # read-only data file (midterm percentile grid)
K = ['chrom', 'pos', 'ref', 'alt']
AGMAP = {'AG-Splicing': 'MERGED_SPLICING', 'AG-ATAC': 'MAX_ABS_ATAC', 'AG-Contact': 'MAX_ABS_CONTACT_MAPS',
         'AG-DNase': 'MAX_ABS_DNASE', 'AG-ChIP-TF': 'MAX_ABS_CHIP_TF', 'AG-ChIP-histone': 'MAX_ABS_CHIP_HISTONE',
         'AG-CAGE': 'MAX_ABS_CAGE', 'AG-PRO-cap': 'MAX_ABS_PROCAP', 'AG-RNA-seq': 'MAX_ABS_RNA_SEQ',
         'AG-PolyA': 'MAX_ABS_POLYADENYLATION'}
MODELS = [('GPN-Star V100', style.REF['GPN-Star V100'], 'D', style.REF['GPN-Star']),
          ('GPN-Star M447', style.REF['GPN-Star'], 'D', style.REF['GPN-Star']),
          ('AG max modality', style.REF['AlphaGenome'], 'o', style.REF['AlphaGenome']),
          ('AG AVI', 'white', 'o', style.REF['AlphaGenome'])]
STRATA = [('A', 'Site conserved'), ('B∪C', 'Constraint at other\nscale or region'),
          ('D_aln', 'No constraint detected,\nalignment adequate'), ('D_lowaln', 'No constraint detected,\nalignment poor')]


def pct(x, grid):
    lo, hi = np.searchsorted(grid, x, 'left'), np.searchsorted(grid, x, 'right')
    return (lo + hi) / (2 * len(grid))


grid = np.load(GRID)
vs = pd.read_csv(E145, sep='\t')
vs['grp'] = np.where(vs.stratum.isin(['B', 'C']), 'B∪C', np.where(vs.stratum == 'A', 'A', vs.substratum))
data = {}
for bench, ds in (('traitgym_mendelian_v1', 'mendelian'), ('traitgym_complex_v1', 'complex')):
    v = pd.read_parquet(f'{D}/{bench}/variants.parquet')[K + ['label', 'match_group']]
    for n in ('GPN-Star-V100', 'GPN-Star-M447', 'AlphaGenome-AVI', *AGMAP):
        v = v.merge(pd.read_parquet(f'{D}/{bench}/external_scores/{n}.parquet').rename(columns={'score': n}), on=K, how='left')
    for n, c in AGMAP.items():
        v[n + '_t'] = -np.log10(1 - pct(v[n].to_numpy(), grid[c]) + 1e-4)
    v['AG max modality'] = v[[n + '_t' for n in AGMAP]].max(axis=1)
    v = v.rename(columns={'GPN-Star-V100': 'GPN-Star V100', 'GPN-Star-M447': 'GPN-Star M447', 'AlphaGenome-AVI': 'AG AVI'})
    s = vs[vs.bench == ds][K + ['grp', 'stratum', 'substratum']]
    v = v.merge(s, on=K, how='left', validate='one_to_one')
    assert v.grp.notna().all(), ds
    assert v[[m for m, *_ in MODELS]].notna().all().all(), ds
    data[ds] = v

rows = []
res = {}
for ds, v in data.items():
    for key, _ in STRATA:
        x = v[v.grp == key]
        y = x.label.to_numpy().astype(int)
        grp = x.match_group.to_numpy()
        sc = {m: x[m].to_numpy(float) for m, *_ in MODELS}
        r = stats.boot(stats.ap, y, {'GPN-Star M447': sc['GPN-Star M447'], **{m: sc[m] for m in sc if m != 'GPN-Star M447'}},
                       groups=grp)
        r_v = stats.boot(stats.ap, y, {'GPN-Star V100': sc['GPN-Star V100'], 'AG max modality': sc['AG max modality'],
                                       'AG AVI': sc['AG AVI']}, groups=grp)
        res[(ds, key)] = r
        for m, *_ in MODELS:
            rows.append(dict(benchmark=f'TraitGym {ds}', stratum=key, model=m, auprc=r['est'][m], lo=r['ci'][m][0], hi=r['ci'][m][1],
                             diff_vs_M447=r['diff'][m], diff_vs_M447_lo=r['diff_ci'][m][0], diff_vs_M447_hi=r['diff_ci'][m][1],
                             frac_boot_gt_M447=1 - r['p_le0'][m],
                             diff_vs_V100=r_v['diff'].get(m, np.nan),
                             diff_vs_V100_lo=r_v['diff_ci'][m][0] if m in r_v['diff_ci'] else np.nan,
                             diff_vs_V100_hi=r_v['diff_ci'][m][1] if m in r_v['diff_ci'] else np.nan,
                             n=len(y), n_pos=int(y.sum()), n_match_groups=len(np.unique(grp)), random=y.mean(),
                             note='pooled AUPRC within E145 stratum (suite P); match-group cluster bootstrap B=1000',
                             source=f'{E145}; {D}/<bench>/external_scores'))

# v4 (request 12): >= 8 pt at 6.5 in, dark text, names as in the text (AG max), no in-figure legend (caption explains)
NAME = {'AG max modality': 'AG max'}
TITLES = {'A': 'Site conserved', 'B∪C': 'Constraint at other\nscale or in region',
          'D_aln': 'No constraint,\nwell aligned', 'D_lowaln': 'No constraint,\npoorly aligned'}
W, H = style.WIDTH, 4.2
fig = plt.figure(figsize=(W, H))
X0, PW, GAP = 1.2, 1.1, 0.2            # inches: left edge of first panel, panel width, gap
Y0S, PH = (2.35, 0.48), 1.18               # bottom of the Mendelian / complex rows, panel height
for i, ds in enumerate(('mendelian', 'complex')):
    for j, (key, _) in enumerate(STRATA):
        ax = fig.add_axes([(X0 + j * (PW + GAP)) / W, Y0S[i] / H, PW / W, PH / H])
        r = res[(ds, key)]
        y = data[ds][data[ds].grp == key].label.to_numpy()
        for k, (m, face, mk, edge) in enumerate(MODELS):
            lo, hi = r['ci'][m]
            ax.plot([lo, hi], [k, k], color=edge, lw=1.1, zorder=1, solid_capstyle='butt')
            ax.scatter(r['est'][m], k, marker=mk, s=24, facecolor=face, edgecolor=edge, lw=1.0, zorder=3)
        ax.axvline(y.mean(), color=style.CHANCE, lw=0.8, ls='--', zorder=0)
        if key == 'A':
            ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1.0], ['0', '0.5', '1'])
        elif ds == 'mendelian':
            ax.set_xlim(0, 0.65); ax.set_xticks([0, 0.3, 0.6], ['0', '0.3', '0.6'])
        else:
            xm = 0.4 if key == 'B∪C' else 0.3
            ax.set_xlim(0, xm); ax.set_xticks([0, 0.2, 0.4] if xm == 0.4 else [0, 0.1, 0.2, 0.3],
                                              ['0', '0.2', '0.4'] if xm == 0.4 else ['0', '0.1', '0.2', '0.3'])
        ax.set_ylim(len(MODELS) - 0.5, -0.6)
        ax.set_yticks(range(len(MODELS)), [NAME.get(m, m) for m, *_ in MODELS] if j == 0 else [])
        ax.tick_params(axis='y', length=0 if j else 2.5)
        ax.grid(axis='y', visible=False)
        ax.grid(axis='x', visible=True)
        ax.set_xlabel(f'AP\nn = {len(y):,}; {int(y.sum())} pos.', linespacing=1.1, labelpad=2)
        if i == 0:
            ax.set_title(TITLES[key], fontsize=9, pad=5, linespacing=1.1)
        if j == 0:
            ax.text(-1.06, 0.5, 'Mendelian' if ds == 'mendelian' else 'Complex', transform=ax.transAxes, rotation=90,
                    va='center', ha='center', fontsize=9, fontweight='bold', color='#222222')
        style.panel_label(ax, 'ABCDEFGH'[4 * i + j], x=-0.15 if j else -0.98, y=1.03)
style.save(fig, 'retired_strata_ag_gpn')  # request 06: now Fig 2D (fig3_complementarity.py)
TAB = (style.WORK / 'v4_tables') if style.V4 else style.TAB_DIR   # v4: never overwrite the frozen v3 tables
TAB.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(TAB / 'fig2D_strata_ag_gpn.tsv', sep='\t', index=False)
print(pd.DataFrame(rows)[['benchmark', 'stratum', 'model', 'auprc', 'lo', 'hi', 'diff_vs_M447', 'diff_vs_M447_lo', 'diff_vs_M447_hi',
                          'n', 'n_pos', 'n_match_groups']].round(3).to_string())
