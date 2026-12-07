"""Thesis v2 Figure 2 (Section II; midterm AlphaGenome x GPN-Star V100 results), 2026-12-02.

Panels (writer's order, request 01): (A) agreement of AG-feature constraint models with GPN-Star V100 by off-primate
conservation class (midterm Fig 3a); (B) TraitGym complex traits, non-conserved-positive groups (midterm Fig 4c);
(C) Kircher MPRA, all sites and non-conserved sites in one panel (midterm Fig 5a,c; midterm MPRA definition);
(D) label-supervised LOCO logistic combinations, complex and Mendelian side by side (midterm Fig 7a,b).
AG AVI is computed and written to the table but not plotted (not discussed in the text).

Sources: midterm handoff copy (byte-identical to $AG_GPN_ROOT/results (midterm project), checked with cmp) and the
per-variant score tables extracted for the 2026-12-01 package (source/old_traitgym_scores.parquet,
source/old_mpra_scores.parquet), which reproduce the midterm AUPRC/AUROC values exactly.
CIs: B -> 1,000 match-group bootstrap resamples (stats.boot); C -> 1,000 element bootstrap resamples (stats.boot_mpra);
D -> CIs stored by the midterm analysis (1,000 match-group resamples; per-variant LOCO predictions not retained).
A -> Spearman on 2.4-5.0 M held-out sites per class; sampling CIs negligible, not shown.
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
from matplotlib.patches import Patch

R = 'deliverables/gLM_thesis_handoff_20261201_v1/prior_research/results'
PKG = 'deliverables/gLM_thesis_figures_20261201/source'
SRC = {'state': f'{R}/paper/tables/crossfit_recovery_by_state.tsv',
       'tg': f'{PKG}/old_traitgym_scores.parquet',
       'mpra': f'{PKG}/old_mpra_scores.parquet',
       'sup': f'{R}/phase1/traitgym_supervised/auprc.tsv',
       'tg_mid': f'{R}/crossfit/summary/traitgym_crossfit.tsv',
       'mpra_mid': f'{R}/mpra/summary.tsv'}
VAL = 6.0

# score column -> (display name, colour, marker, filled)
G_FACE, G_EDGE = style.REF['GPN-Star V100'], style.REF['GPN-Star']
AG = style.REF['AlphaGenome']
L1, L3 = style.STEPS[1], style.STEPS[3]
ROWS = [('GPN-Star V100', 'GPN-V', 'GPN-V', G_FACE, 'D', G_EDGE),
        ('Lasso (all sites)', 'Lasso · all · ≤ ±100 kb · cross-fit', 'Lasso · all', L1, 's', L1),
        ('NGBoost (all sites)', 'NGBoost · all · ≤ ±100 kb · cross-fit', 'NGBoost · all', L1, 'o', L1),
        ('Lasso (conserved sites)', 'Lasso · con · ≤ ±100 kb · cross-fit', 'Lasso · con', L3, 's', L3),
        ('NGBoost (conserved sites)', 'NGBoost · con · ≤ ±100 kb · cross-fit', 'NGBoost · con', L3, 'o', L3),
        ('AG max modality', 'AG max modality', 'AG max modality', AG, 'o', AG),
        ('AG AVI', 'AVI', 'AVI', 'white', 'o', AG)]
# v4 display names (tables keep the long names); AG max = filled orange circle as in Fig. 1
SHORT = {'Lasso (all sites)': 'Lasso (all)', 'NGBoost (all sites)': 'NGBoost (all)', 'Lasso (conserved sites)': 'Lasso (conserved)',
         'NGBoost (conserved sites)': 'NGBoost (conserved)', 'AG max modality': 'AG max'}
NAMES = [r[0] for r in ROWS]
PLOT = [r for r in ROWS if r[0] != 'AG AVI']
out = []


def dotplot(ax, est, ci, xlim, chance, xlabel, labels=True, fmt='{:.3f}'):
    for k, (nm, _, _, face, mk, edge) in enumerate(PLOT):
        lo, hi = ci[nm]
        ax.plot([lo, hi], [k, k], color=edge, lw=1.1, zorder=1, solid_capstyle='butt')
        ax.scatter(est[nm], k, marker=mk, s=24, facecolor=face, edgecolor=edge, lw=1.0, zorder=3)
    ax.axvline(chance, color=style.CHANCE, lw=0.8, ls='--', zorder=0)
    ax.set_yticks(range(len(PLOT)), [SHORT.get(r[0], r[0]) for r in PLOT] if labels else [])
    ax.set_ylim(len(PLOT) - 0.5, -0.6)
    ax.set_xlim(*xlim)
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', visible=True)
    ax.set_xlabel(xlabel)


AC_ONLY = os.environ.get('FIG2_AC') == '1'   # request 07: appendix version with panels A-C only
W, H = style.WIDTH, (4.75 if AC_ONLY else 4.8)
fig = plt.figure(figsize=(W, H))
def axes(x0, y0, w, h):     # inches -> figure fraction
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])
POS = {'A': (0.62, 3.03, 1.95, 1.55), 'B': (3.85, 3.03, 2.25, 1.55),
       'C': (2.35 if AC_ONLY else 1.30, 0.8, 1.85, 1.55)}
if AC_ONLY:   # v4 (request 12): A on top; B and C side by side below, sharing the model labels
    POS = {'A': (0.55, 3.08, 3.0, 1.45), 'B': (1.32, 0.62, 2.28, 1.72), 'C': (3.95, 0.62, 2.28, 1.72)}

# ---------------- A: agreement with GPN-Star V100 by conservation class (NGBoost, held-out chromosomes)
st = pd.read_csv(SRC['state'], sep='\t')
CL = [('con', 'Conserved'), ('bac', 'Back-\nground'), ('acc', 'Accel-\nerated'), ('abs', 'Low\ncoverage')]
if AC_ONLY:
    CL = [('con', 'Conserved'), ('bac', 'Background'), ('acc', 'Accelerated'), ('abs', 'Low\ncoverage')]
TS = [('all', 'Trained on all sites', L1), ('con', 'Trained on conserved sites', L3)]
ax = axes(*POS['A'])
for i, (ts, lab, c) in enumerate(TS):
    v = [st[(st.train_set == ts) & (st.stratum == s)].spearman_ngb.iloc[0] for s, _ in CL]
    xx = np.arange(4) + (i - 0.5) * 0.36
    ax.bar(xx, v, width=0.34, color=c, label=lab, edgecolor='white', lw=0.5)
    if not AC_ONLY:
        for a_, b_ in zip(xx, v):
            ax.text(a_, max(b_, 0) + 0.006, f'{b_:.2f}', ha='center', va='bottom', fontsize=5.8, color='#333333')
for _, r in st.iterrows():
    out.append(dict(panel='A', item=f'train={r.train_set} | test class={r.stratum}', metric='Spearman rho with GPN-Star V100',
                    value=r.spearman_ngb, lasso_value=r.spearman_lasso, n=int(r.n),
                    note='NGBoost (lasso_value = Lasso); held-out chromosomes, 4 folds; plotted: train all/con, NGBoost',
                    source=SRC['state']))
if not AC_ONLY:
    ax.axhline(0, color='#777777', lw=0.6)
ax.set_xticks(range(4), [l for _, l in CL])
ax.set_ylim(0 if AC_ONLY else -0.01, 0.42)
ax.grid(axis='x', visible=False)
if AC_ONLY:
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4], ['0', '0.1', '0.2', '0.3', '0.4'])
    ax.set_ylabel('Spearman ρ with\nGPN-Star V100')
    ax.set_xlabel('Non-primate conservation class of the cCRE')
    style.panel_label(ax, 'A', x=-0.17)
else:
    ax.set_ylabel('Spearman ρ with GPN-Star V100\n(NGBoost, held-out chromosomes)')
    ax.set_xlabel('Off-primate conservation class')
    ax.legend(loc='upper right', handlelength=1.0)
    style.panel_label(ax, 'A', x=-0.3)

# ---------------- B: TraitGym complex, non-conserved-positive groups
tg = pd.read_parquet(SRC['tg'])
x = tg[(tg.dataset == 'complex') & (tg.stratum == 'non-conserved')]
y = x.label.to_numpy().astype(int)
grp = (x.dataset + '|' + x.match_group).to_numpy()
sc = {nm: x[col].to_numpy(float) for nm, col, _, _, _, _ in ROWS}
rb = stats.boot(stats.ap, y, sc, groups=grp)
pair_b = {}
for a, b in [('NGBoost (conserved sites)', 'NGBoost (all sites)'), ('Lasso (conserved sites)', 'Lasso (all sites)'),
             ('AG max modality', 'NGBoost (conserved sites)')]:
    r2 = stats.boot(stats.ap, y, {b: sc[b], a: sc[a]}, groups=grp)
    pair_b[(a, b)] = (r2['diff'][a], r2['diff_ci'][a], 1 - r2['p_le0'][a])
mid = pd.read_csv(SRC['tg_mid'], sep='\t')
ax = axes(*POS['B'])
dotplot(ax, rb['est'], rb['ci'], (0, 0.44), 0.1, f'Complex-trait AP\n({len(np.unique(grp))} non-conserved-positive groups)')
if AC_ONLY:
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ['0', '0.1', '0.2', '0.3', '0.4'])
    ax.xaxis.label.set_linespacing(1.1)
for nm, col, _, _, _, _ in ROWS:
    m = mid[(mid.dataset == 'complex') & (mid.stratum == 'non-conserved') & (mid.score == col)]
    out.append(dict(panel='B', item=nm, metric='AUPRC (TraitGym complex, non-conserved-positive groups)', value=rb['est'][nm],
                    lo=rb['ci'][nm][0], hi=rb['ci'][nm][1], diff_vs_gpn=rb['diff'][nm], diff_vs_gpn_lo=rb['diff_ci'][nm][0],
                    diff_vs_gpn_hi=rb['diff_ci'][nm][1], frac_boot_gt_gpn=1 - rb['p_le0'][nm], n=len(y), n_pos=int(y.sum()),
                    n_groups=len(np.unique(grp)), midterm_value=m.auprc.iloc[0] if len(m) else np.nan, plotted=nm != 'AG AVI',
                    note='match-group bootstrap B=1000 (seed 20261202)', source=f"{SRC['tg']}:{col}"))
for (a, b), (d, ci, fr) in pair_b.items():
    out.append(dict(panel='B', item=f'{a} minus {b}', metric='paired AUPRC difference', value=d, lo=ci[0], hi=ci[1],
                    frac_boot_gt_0=fr, n=len(y), n_pos=int(y.sum()), n_groups=len(np.unique(grp)),
                    note='same match-group resamples', source=SRC['tg']))
style.panel_label(ax, 'B', x=-0.56 if AC_ONLY else -0.6)

# ---------------- C: Kircher MPRA, all sites and non-conserved sites in one panel
# (midterm definition: p<1e-5 & |log2 effect|>=0.1; >=10 pos and >=10 neg per element and stratum)
mp = pd.read_parquet(SRC['mpra'])
mmid = pd.read_csv(SRC['mpra_mid'], sep='\t')
ax = axes(*POS['C'])
MP_STRATA = [('all sites', np.ones(len(mp), bool), 'all sites', -0.17, True),
             ('non-conserved sites', mp.off.isin(['bac', 'acc', 'abs']).to_numpy(), 'non-conserved (bac/acc/abs)', 0.17, False)]
n_el = {}
for stname, mask, midname, dy, filled in MP_STRATA:
    z = mp[mask]
    cnt = z.groupby('experiment').label.agg(['sum', 'count'])
    ok = cnt[(cnt['sum'] >= 10) & (cnt['count'] - cnt['sum'] >= 10)].index
    z = z[z.experiment.isin(ok)]
    yy = z.label.to_numpy().astype(int)
    el = z.experiment.to_numpy()
    scm = {nm: z[col].to_numpy(float) for nm, _, col, _, _, _ in ROWS}
    rm = stats.boot_mpra(yy, scm, el)
    n_el[stname] = (rm['n_elements'], len(yy), int(yy.sum()))
    for k, (nm, _, _, face, mk, edge) in enumerate(PLOT):
        lo, hi = rm['ci'][nm]
        ax.plot([lo, hi], [k + dy, k + dy], color=edge, lw=1.1, zorder=1, solid_capstyle='butt')
        ax.scatter(rm['est'][nm], k + dy, marker=mk, s=20, facecolor=face if filled else 'white', edgecolor=edge, lw=1.0, zorder=3)
    pairs = {}
    for a, b in [('Lasso (conserved sites)', 'Lasso (all sites)'), ('NGBoost (conserved sites)', 'NGBoost (all sites)'),
                 ('AG max modality', 'NGBoost (conserved sites)')]:
        r2 = stats.boot_mpra(yy, {b: scm[b], a: scm[a]}, el)
        pairs[(a, b)] = (r2['diff'][a], r2['diff_ci'][a])
    for nm, _, col, _, _, _ in ROWS:
        m = mmid[(mmid.stratum == midname) & (mmid.score == col)]
        out.append(dict(panel='C', item=f'{nm} | {stname}', metric=f'mean within-element AUROC (MPRA, {stname})', value=rm['est'][nm],
                        lo=rm['ci'][nm][0], hi=rm['ci'][nm][1], diff_vs_gpn=rm['diff'][nm], diff_vs_gpn_lo=rm['diff_ci'][nm][0],
                        diff_vs_gpn_hi=rm['diff_ci'][nm][1], n=len(yy), n_pos=int(yy.sum()), n_elements=rm['n_elements'],
                        midterm_value=m.mean_auroc.iloc[0] if len(m) else np.nan,
                        midterm_wilcoxon_p_vs_gpn=m.wilcoxon_p_vs_gpn_v.iloc[0] if len(m) else np.nan,
                        plotted=nm != 'AG AVI',
                        note='element bootstrap B=1000; midterm MPRA definition (p<1e-5 & |effect|>=0.1, >=10 per class per element)',
                        source=f"{SRC['mpra']}:{col}"))
    for (a, b), (d, ci) in pairs.items():
        out.append(dict(panel='C', item=f'{a} minus {b} | {stname}', metric='paired difference in mean within-element AUROC', value=d,
                        lo=ci[0], hi=ci[1], n=len(yy), n_pos=int(yy.sum()), n_elements=rm['n_elements'],
                        note='same element resamples', source=SRC['mpra']))
ax.axvline(0.5, color=style.CHANCE, lw=0.8, ls='--', zorder=0)
ax.set_yticks(range(len(PLOT)), [] if AC_ONLY else [r[0] for r in PLOT])
if AC_ONLY:
    ax.tick_params(axis='y', length=0)
ax.set_ylim(len(PLOT) - 0.5, -0.6)
ax.set_xlim(0.3, 0.8)
ax.grid(axis='y', visible=False)
ax.grid(axis='x', visible=True)
(ea, na, pa), (en, nn, pn) = n_el['all sites'], n_el['non-conserved sites']
if AC_ONLY:
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8], ['0.3', '0.4', '0.5', '0.6', '0.7', '0.8'])
    ax.set_xlabel('MPRA AUROC\n(mean within element)', linespacing=1.1)
    # one shared legend (top right): shade = training set (A, and the Lasso/NGBoost rows of B, C); fill = MPRA site set (C)
    fig.legend(handles=[Patch(color=L1, label='Trained on all sites'), Patch(color=L3, label='Trained on conserved sites'),
                        Line2D([], [], marker='o', color='#555555', lw=0, ms=5, label=f'MPRA, all sites ({ea} elements)'),
                        Line2D([], [], marker='o', mfc='white', mec='#555555', mew=1.0, lw=0, ms=5,
                               label=f'MPRA, non-conserved ({en} elements)')],
               loc='upper left', bbox_to_anchor=(3.85 / W, 4.62 / H), ncol=1, handlelength=1.2, handletextpad=0.5,
               labelspacing=0.6, frameon=False)
    style.panel_label(ax, 'C', x=-0.12)
else:
    ax.set_xlabel('Mean within-element AUROC, MPRA')
    ax.legend(handles=[Line2D([], [], marker='o', color='#555555', lw=0, ms=4, label=f'All sites ({ea} elements)'),
                       Line2D([], [], marker='o', mfc='white', mec='#555555', lw=0, ms=4, label=f'Non-conserved ({en} elements)')],
              loc='upper center', bbox_to_anchor=(0.32, -0.27), ncol=2, handletextpad=0.2, columnspacing=1.0)
    style.panel_label(ax, 'C', x=-0.66)

if not AC_ONLY:
    # ---------------- D (request 06): complex-trait AP within E145 conservation strata (was Supp Fig 2); LOCO logistic panel removed
    STR = [('A', 'Conserved\nsite'), ('B∪C', 'Other scale\nor regional'), ('D_aln', 'None detected,\naligned'), ('D_lowaln', 'None detected,\nlow alignment')]
    DM = [('GPN-Star M447', 'GPN-Star M447', style.REF['GPN-Star'], 'D'), ('AG max modality', 'AG max', AG, 'o')]
    stt = pd.read_csv(style.TAB_DIR / 'fig2D_strata_ag_gpn.tsv', sep='\t')
    stt = stt[stt.benchmark == 'TraitGym complex']
    ax = axes(4.2, 0.8, 2.15, 1.55)
    NL = []
    for i_, (code, lab) in enumerate(STR):
        rr = stt[stt.stratum == code].set_index('model')
        ax.hlines(rr['random'].iloc[0], i_ - 0.38, i_ + 0.38, colors='#9A9A9A', linestyles='--', lw=0.8, zorder=0)
        for k, (mkey, nm, col, mk) in enumerate(DM):
            r = rr.loc[mkey]
            x = i_ + (k - 0.5) * 0.36
            ax.plot([x, x], [r.lo, r.hi], color=col, lw=1.0, zorder=1)
            ax.scatter(x, r.auprc, marker=mk, s=18, facecolor=col, edgecolor=col, lw=0.8, zorder=3, label=nm if i_ == 0 else None)
            out.append(dict(panel='D', item=f'{nm} | complex | stratum {code}', metric='pooled AUPRC within E145 stratum', value=r.auprc,
                            lo=r.lo, hi=r.hi, n=int(r.n), n_pos=int(r.n_pos), n_groups=int(r.n_match_groups), random=r['random'], plotted=True,
                            note='match-group cluster bootstrap B=1000; strata mutually exclusive (E145 suite P)', source='tables/fig2D_strata_ag_gpn.tsv'))
        NL.append(f"{lab}\n{int(rr['n'].iloc[0]):,}/{int(rr['n_pos'].iloc[0])}")
    ax.set_xticks(range(len(STR)), NL, fontsize=5.4)
    ax.set_xlim(-0.55, len(STR) - 0.45)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel('Complex-trait AP (95% CI)')
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper right', handletextpad=0.2, fontsize=6.0, borderaxespad=0.2)
    style.panel_label(ax, 'D', x=-0.42)

style.save(fig, 'figA2_conservation_AC' if AC_ONLY else 'fig2_conservation_increment_v3')
if not AC_ONLY:
    pd.DataFrame(out).to_csv(style.TAB_DIR / 'fig2_values.tsv', sep='\t', index=False)
print(pd.DataFrame(out)[['panel', 'item', 'value', 'lo', 'hi']].to_string())
