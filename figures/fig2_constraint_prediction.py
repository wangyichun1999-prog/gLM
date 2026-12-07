"""Thesis v2 Figure 1 (Section I; midterm AlphaGenome x GPN-Star V100 constraint-prediction results), 2026-12-02.

Redraws midterm v3 Fig 2a,c,d (context) and Fig 1a,c,d (modalities, gene annotations) in the thesis-v2 style.
Reads only existing midterm result tables (handoff copy; verified byte-identical to the original project
$AG_GPN_ROOT/results (midterm project) with `cmp`). No model is refitted here.

Outputs: figures/fig2_constraint_prediction.{png,pdf,svg}; tables/fig1_values.tsv, tables/fig1_lasso_path.tsv.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R = 'deliverables/gLM_thesis_handoff_20261201_v1/prior_research/results'
TAB = f'{R}/paper/v2_revision/tables'
SRC = {
    'oof': f'{R}/crossfit/summary/oof_gpn_recovery.tsv',
    'gap': f'{R}/crossfit/summary/memorization_gap.tsv',
    'abl': f'{R}/phase1/y_v_all/ablation.tsv',
    'shs': f'{R}/phase1/summary/shap_by_scale_V_all.tsv',
    'shm': f'{R}/phase1/summary/shap_by_modality_V_all.tsv',
    'ann': f'{R}/phase1/annotation_confound/r2_table.tsv',
    'lp': f'{TAB}/lasso_path_by_modality.tsv',
    'ent': f'{TAB}/lasso_modality_entry.tsv',
}
N_OOF = 15_295_381      # pooled held-out sites, four chromosome folds
N_FIX = 916_069         # fixed split test sites (chr20-22)
N_SHAP = 20_000         # SHAP test subsample

MODN = {'SPLICING': 'Splicing', 'ATAC': 'ATAC-seq', 'CONTACT': 'Contact maps', 'DNASE': 'DNase-seq', 'CHIP_TF': 'TF ChIP-seq',
        'CHIP_HISTONE': 'Histone marks', 'CAGE': 'CAGE', 'PROCAP': 'PRO-cap', 'RNA_SEQ': 'RNA-seq', 'POLYA': 'Polyadenylation'}
TRANSCRIPTION = ['SPLICING', 'RNA_SEQ', 'POLYA', 'CAGE', 'PROCAP']
# all predictors in this figure are AlphaGenome features -> AlphaGenome orange family; shade separates modality family
T_COL, C_COL = '#B8541E', '#F0AE80'
mcol = lambda m: T_COL if m in TRANSCRIPTION else C_COL
CTX = {'site': 'Nucleotide', 'w10': '±10 bp', 'w50': '±50 bp', 'elem': 'cCRE (350 bp)', 'w1k': '±1 kb', 'w10k': '±10 kb',
       'w100k': '±100 kb'}
SCALES = list(CTX)
WIN = [('y_v_all_local', 'cCRE'), ('y_v_all_no100k', '±10 kb'), ('y_v_all', '±100 kb'), ('y_v_all_xl', '±1 Mb')]
NGB_C, LASSO_C = style.STEPS[3], style.STEPS[1]
VAL = 6.0

oof = pd.read_csv(SRC['oof'], sep='\t')
gap = pd.read_csv(SRC['gap'], sep='\t')
abl = pd.read_csv(SRC['abl'], sep='\t')
shs = pd.read_csv(SRC['shs'], sep='\t').set_index('scale')['mean_abs_grouped_shap']
shm = pd.read_csv(SRC['shm'], sep='\t').set_index('modality')['mean_abs_grouped_shap']
ann = pd.read_csv(SRC['ann'], sep='\t').set_index('set')['test_r2']
lp = pd.read_csv(SRC['lp'], sep='\t')
lp = lp[lp.run == 'single split'].sort_values('lambda_index')
ent = pd.read_csv(SRC['ent'], sep='\t')
e1 = ent[ent.run == 'single split'].sort_values(['entry_log10_lambda', 'l1_at_lambda_1se'], ascending=[False, False])
ORDER = e1.modality.tolist()          # Lasso entry order (strongest penalty first)

rows = []   # long-form source table
TAB = (style.WORK / 'v4_tables') if style.V4 else style.TAB_DIR   # v4: never overwrite the frozen v3 tables
TAB.mkdir(exist_ok=True)

# v4 (request 12): >= 8 pt at 6.5 in, dark text only, no per-bar values, two orange shades (transcription-linked /
# chromatin and contact), axes placed in inches so the text fits; every plotted value and the source tables are unchanged.
W, H = style.WIDTH, 6.4
fig = plt.figure(figsize=(W, H))
def axes(x0, y0, w, h):     # inches -> figure fraction
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])
CTX_SHORT = dict(CTX, elem='cCRE')
GRAY = '#555555'

# ---------------- A: held-out R2 vs largest context (NGBoost, Lasso), four chromosome folds
ax = axes(0.5, 4.88, 1.22, 1.38)
x = np.arange(len(WIN))
for mdl, c, lab in (('ngb', NGB_C, 'NGBoost'), ('lasso', LASSO_C, 'Lasso')):
    v = [oof[(oof.tag == t) & (oof.model == mdl)].r2.iloc[0] for t, _ in WIN]
    sd = [gap[(gap.tag == t) & (gap.model == mdl) & (gap.split == 'held_out')].r2_sd.iloc[0] for t, _ in WIN]
    fm = [gap[(gap.tag == t) & (gap.model == mdl) & (gap.split == 'held_out')].r2.iloc[0] for t, _ in WIN]
    ax.errorbar(x, v, yerr=sd, color=c, marker='o', ms=4, lw=1.4, elinewidth=0.8, capsize=1.5, label=lab)
    for xx, vv, s_, f_, (t, w) in zip(x, v, sd, fm, WIN):
        rows.append(dict(panel='A', item=f'{lab} | largest context {w}', metric='pooled held-out R2 (GPN-Star V100 target)',
                         value=vv, lo=np.nan, hi=np.nan, fold_mean=f_, fold_sd=s_, n=N_OOF,
                         note='4 chromosome folds; error bar = SD of per-fold R2', source=SRC['oof'] + ' ; ' + SRC['gap']))
ax.set_xticks(x, [w for _, w in WIN], rotation=40, ha='right', rotation_mode='anchor')
ax.set_xlim(-0.35, len(WIN) - 0.65)
ax.set_ylim(0, 0.21)
ax.set_yticks([0, 0.1, 0.2], ['0', '0.1', '0.2'])
ax.set_xlabel('Largest context')
ax.set_ylabel('Held-out R²')
ax.legend(loc='lower right', handlelength=1.0, handletextpad=0.4, borderaxespad=0.1)
ax.grid(axis='x', visible=False)
style.panel_label(ax, 'A', x=-0.36)

# ---------------- B: cumulative vs single-context OLS (fixed split)
ax = axes(2.28, 4.88, 1.62, 1.38)
cum = abl[abl.kind == 'cumulative scales'].test_r2.to_numpy()
single = abl[abl.kind == 'single scale (+ site)'].test_r2.to_numpy()
cum_sets = abl[abl.kind == 'cumulative scales'].set.tolist()
sin_sets = abl[abl.kind == 'single scale (+ site)'].set.tolist()
ax.plot(range(7), cum, marker='o', color=NGB_C, ms=4, label='Cumulative')
ax.plot(range(1, 7), single[1:], marker='s', color='white', mec=style.STEPS[2], mew=1.1, lw=0, ms=4.2,
        label='Single context')
for s_, v in zip(cum_sets, cum):
    rows.append(dict(panel='B', item=f'cumulative: {s_}', metric='test R2, OLS (GPN-Star V100 target)', value=v, n=N_FIX,
                     note='fixed split, test chr20-22', source=SRC['abl']))
for s_, v in zip(sin_sets, single):
    rows.append(dict(panel='B', item=f'single: {s_}', metric='test R2, OLS (GPN-Star V100 target)', value=v, n=N_FIX,
                     note='fixed split, test chr20-22', source=SRC['abl']))
ax.set_xticks(range(7), [CTX_SHORT[s] for s in SCALES], rotation=45, ha='right', rotation_mode='anchor')
ax.set_ylim(0, 0.125)
ax.set_yticks([0, 0.05, 0.1], ['0', '0.05', '0.1'])
ax.set_xlim(-0.5, 6.4)
ax.set_xlabel('Context added')
ax.set_ylabel('Test R² (OLS)')
ax.legend(loc='lower right', handlelength=1.0, handletextpad=0.4, borderaxespad=0.1)
ax.grid(axis='x', visible=False)
style.panel_label(ax, 'B', x=-0.36)

# ---------------- C: SHAP by context window (NGBoost)
ax = axes(4.72, 4.88, 1.66, 1.38)
v = [shs[s] for s in SCALES]
y = np.arange(7)
ax.barh(y, v, color=style.STEPS[2], height=0.66)
for s_, vv in zip(SCALES, v):
    rows.append(dict(panel='C', item=f'context {CTX[s_]}', metric='mean |grouped SHAP|, NGBoost', value=vv, n=N_SHAP,
                     note='fixed split; SHAP on 20,000 test sites', source=SRC['shs']))
ax.set_yticks(y, [CTX_SHORT[s] for s in SCALES])
ax.set_ylim(6.5, -0.5)
ax.set_xlim(0, 0.25)
ax.set_xticks([0, 0.1, 0.2], ['0', '0.1', '0.2'])
ax.grid(axis='y', visible=False)
ax.grid(axis='x', visible=True)
ax.set_xlabel('Mean |SHAP|')
style.panel_label(ax, 'C', x=-0.5)

# ---------------- D: Lasso path by modality (fixed split); labels outside the axes, linked by leader lines
ax = axes(0.75, 2.55, 4.3, 1.45)
la = lp.log10_lambda.to_numpy()
x1se = lp[lp.is_lambda_1se].log10_lambda.iloc[0]
ends = []
for m in ORDER:
    fam = m in TRANSCRIPTION
    c = T_COL if fam else C_COL
    vv = lp[f'{m}_l1'].to_numpy()
    ax.plot(la, vv, color=c, lw=1.2, ls='-' if fam else (0, (3.5, 1.5)))
    ends.append([vv[-1], m, c])
pd.DataFrame({'log10_lambda': la, **{MODN[m]: lp[f'{m}_l1'].to_numpy() for m in ORDER}}).to_csv(
    TAB / 'fig1_lasso_path.tsv', sep='\t', index=False)
ax.axvline(x1se, color=GRAY, lw=0.8, ls=':')
ax.text(x1se, 1.6, ' selected λ', fontsize=8, color=GRAY, va='top')
ax.set_xlim(la[0], la[-1])
ax.set_ylim(0, 1.62)
ends.sort(key=lambda e: e[0])
for idx, e in enumerate(ends):
    e.append(0.05 + 1.52 * idx / (len(ends) - 1))
trans = ax.get_yaxis_transform()     # x in axes fraction, y in data
for vv, m, c, yl in ends:
    ax.plot([1.0, 1.05], [vv, yl], color=c, lw=0.6, transform=trans, clip_on=False)
    ax.text(1.065, yl, MODN[m], va='center', ha='left', fontsize=8, transform=trans)
for _, r in e1.iterrows():
    rows.append(dict(panel='D', item=MODN[r.modality], metric='entry log10(lambda), Lasso single split', value=r.entry_log10_lambda,
                     l1_at_selected_lambda=r.l1_at_lambda_1se, n=1_000_000,
                     note=f'entry rank {int(r.entry_rank)}; selected log10 lambda (1-SE) {r.log10_lambda_1se:.3f}; '
                          'n = training sites (fixed split)', source=SRC['ent']))
ax.set_xlabel('Lasso penalty, log10 λ')
ax.set_xticks([-1, -2, -3, -4], ['−1', '−2', '−3', '−4'])
ax.set_ylabel('Σ |coefficient|')
ax.set_yticks([0, 0.5, 1.0, 1.5], ['0', '0.5', '1', '1.5'])
ax.grid(axis='x', visible=True)
ax.legend(handles=[Line2D([], [], color=T_COL, lw=1.4, label='Transcription-linked'),
                   Line2D([], [], color=C_COL, lw=1.4, ls=(0, (3.5, 1.5)), label='Chromatin / contact')],
          loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=1, handlelength=1.8)
style.panel_label(ax, 'D', x=-0.14)

# ---------------- E: SHAP by modality (NGBoost), same order as the Lasso entry order
ax = axes(0.98, 0.42, 1.4, 1.55)
v = [shm[m] for m in ORDER]
y = np.arange(len(ORDER))
ax.barh(y, v, color=[mcol(m) for m in ORDER], height=0.66)
for m, vv in zip(ORDER, v):
    rows.append(dict(panel='E', item=MODN[m], metric='mean |grouped SHAP|, NGBoost', value=vv, n=N_SHAP,
                     note='fixed split; SHAP on 20,000 test sites', source=SRC['shm']))
ax.set_yticks(y, [MODN[m] for m in ORDER])
ax.set_ylim(len(ORDER) - 0.5, -0.5)
ax.set_xlim(0, 0.25)
ax.set_xticks([0, 0.1, 0.2], ['0', '0.1', '0.2'])
ax.grid(axis='y', visible=False)
ax.grid(axis='x', visible=True)
ax.set_xlabel('Mean |SHAP|')
style.panel_label(ax, 'E', x=-0.66)

# ---------------- F: gene annotations alone vs AlphaGenome features with / without annotations (LightGBM)
ax = axes(3.62, 0.42, 2.76, 1.55)
a0 = ann['annotation only (5)']
rowsets = [('All 10 modalities', 'AlphaGenome only (140)', 'AlphaGenome + annotation (145)', GRAY)] + \
          [(MODN[m], f'{m} only', f'{m} + annotation', mcol(m)) for m in ORDER]
for i, (lab, a, b, c) in enumerate(rowsets):
    ra, rb = ann[a], ann[b]
    ax.plot([ra, rb], [i, i], color='#D0D0D0', lw=1.6, zorder=1, solid_capstyle='butt')
    ax.scatter(ra, i, facecolor='white', edgecolor=c, s=20, lw=1.1, zorder=3)
    ax.scatter(rb, i, color=c, s=20, zorder=3)
    rows.append(dict(panel='F', item=f'{lab}: features only', metric='test R2, LightGBM (GPN-Star V100 target)', value=ra, n=N_FIX,
                     note='fixed split, test chr20-22', source=SRC['ann']))
    rows.append(dict(panel='F', item=f'{lab}: features + gene annotations', metric='test R2, LightGBM (GPN-Star V100 target)',
                     value=rb, n=N_FIX, note='fixed split, test chr20-22', source=SRC['ann']))
rows.append(dict(panel='F', item='gene annotations only (5 features)', metric='test R2, LightGBM (GPN-Star V100 target)', value=a0,
                 n=N_FIX, note='fixed split, test chr20-22', source=SRC['ann']))
ax.axvline(a0, color=GRAY, lw=0.8, ls='--')
ax.set_yticks(range(len(rowsets)), [r[0] for r in rowsets])
ax.set_ylim(len(rowsets) - 0.5, -0.5)
ax.set_xlim(0, 0.33)
ax.set_xticks([0, 0.1, 0.2, 0.3], ['0', '0.1', '0.2', '0.3'])
ax.grid(axis='y', visible=False)
ax.grid(axis='x', visible=True)
ax.set_xlabel('Test R² (LightGBM)')
ax.legend(handles=[Line2D([], [], marker='o', mfc='white', mec=GRAY, mew=1.1, lw=0, ms=4.5, label='AG features'),
                   Line2D([], [], marker='o', color=GRAY, lw=0, ms=4.5, label='+ gene annotations'),
                   Line2D([], [], color=GRAY, lw=0.8, ls='--', label='Annotations alone')],
          loc='lower right', bbox_to_anchor=(1.0, 0.0), handlelength=1.0, handletextpad=0.4, labelspacing=0.4,
          borderaxespad=0.1)
style.panel_label(ax, 'F', x=-0.42)

style.save(fig, 'fig2_constraint_prediction')
pd.DataFrame(rows).to_csv(TAB / 'fig1_values.tsv', sep='\t', index=False)
print('done')
