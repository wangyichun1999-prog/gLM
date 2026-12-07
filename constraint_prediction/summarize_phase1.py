"""Cross-run summary for phase 1: GPN-Star recovery, conservation transfer, TraitGym. Writes figures + tables to
results/phase1/summary/."""
import json
import os

import numpy as np
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.environ.get('AG_GPN_ROOT', '.') + '/results/phase1'
OUT = f'{ROOT}/summary'
RUNS = ['y_v_all', 'y_v_con', 'y_v_aligned', 'y_m_all', 'y_p_all']
RUN_LABEL = {'y_v_all': 'V · all states', 'y_v_con': 'V · conserved only', 'y_v_aligned': 'V · aligned only',
             'y_m_all': 'M · all states', 'y_p_all': 'P · all states'}
TRAIN_COLOR = {'all': '#2a78d6', 'con': '#eb6834', 'aligned': '#1baf7a'}   # categorical slots 1-3 (all-pairs valid)
MODEL_COLOR = {'lasso_1se': '#2a78d6', 'ngb': '#eb6834'}
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'savefig.dpi': 160})
os.makedirs(OUT, exist_ok=True)
runs = [r for r in RUNS if os.path.exists(f'{ROOT}/{r}/metrics.json')]
M = {r: json.load(open(f'{ROOT}/{r}/metrics.json')) for r in runs}

# ---------------------------------------------------------------- 1. GPN-Star recovery (test chr20-22, all states)
rows = []
for r in runs:
    for k in ('lasso_min', 'lasso_1se', 'ngb'):
        t = M[r]['test'][k]
        rows.append({'run': r, 'model': k, 'r2': t['r2'], 'pearson': t['pearson'], 'spearman': t['spearman'], 'n': t['n']})
rec = pl.DataFrame(rows)
rec.write_csv(f'{OUT}/gpn_recovery.tsv', separator='\t')

fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={'wspace': 0.45})
for ax, met in zip(axes, ('r2', 'spearman')):
    y = np.arange(len(runs))
    for i, mdl in enumerate(('lasso_1se', 'ngb')):
        v = [rec.filter((pl.col('run') == r) & (pl.col('model') == mdl))[met][0] for r in runs]
        ax.barh(y + (0.2 if i == 0 else -0.2), v, height=0.38, color=MODEL_COLOR[mdl], label={'lasso_1se': 'Lasso (λ_1se)', 'ngb': 'NGBoost'}[mdl])
        for yy, x in zip(y + (0.2 if i == 0 else -0.2), v):
            ax.text(max(x, 0), yy, f' {x:.3f}', va='center', fontsize=7.5, color=INK)
    ax.set_yticks(y, [RUN_LABEL[r] for r in runs])
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.6)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel({'r2': 'test R² (chr20–22, all states)', 'spearman': 'test Spearman (chr20–22, all states)'}[met])
axes[0].legend(frameon=False, loc='lower right')
fig.suptitle('How much of GPN-Star do AlphaGenome modality features recover?', x=0.01, ha='left', fontsize=12, color=INK)
fig.savefig(f'{OUT}/fig1_gpn_recovery.png', bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------- 2. conservation transfer: within-stratum Spearman
st = pl.concat([pl.read_csv(f'{ROOT}/{r}/test_by_stratum.tsv', separator='\t').with_columns(pl.lit(r).alias('run'))
                for r in runs if r.startswith('y_v')])
st.write_csv(f'{OUT}/conservation_transfer_by_stratum.tsv', separator='\t')
offs = ['con', 'bac', 'acc', 'abs']
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True, gridspec_kw={'wspace': 0.12})
for ax, mdl in zip(axes, ('lasso_1se', 'ngb')):
    for i, ts in enumerate(('all', 'con', 'aligned')):
        r = f'y_v_{ts}'
        if r not in runs:
            continue
        g = st.filter((pl.col('run') == r) & (pl.col('by') == 'off') & (pl.col('model') == mdl))
        v = [g.filter(pl.col('level') == o)['spearman'][0] if g.filter(pl.col('level') == o).height else np.nan for o in offs]
        x = np.arange(len(offs)) + (i - 1) * 0.27
        ax.bar(x, v, width=0.25, color=TRAIN_COLOR[ts], label=f'trained on {ts}')
        for xx, vv in zip(x, v):
            ax.text(xx, vv, f'{vv:.2f}', ha='center', va='bottom', fontsize=7, color=INK)
    n = st.filter((pl.col('run') == 'y_v_all') & (pl.col('by') == 'off') & (pl.col('model') == mdl))
    labels = []
    for o in offs:
        gg = n.filter(pl.col('level') == o)
        labels.append(f'{o}\nȳ={gg["y_mean"][0]:+.2f}\nn={gg["n"][0] // 1000}k' if gg.height else o)
    ax.set_xticks(range(len(offs)), labels)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.grid(axis='x', visible=False)
    ax.set_title({'lasso_1se': 'Lasso (λ_1se)', 'ngb': 'NGBoost'}[mdl], loc='left', fontsize=10, color=INK)
    ax.set_xlabel('test sites by off-primate conservation call')
axes[0].set_ylabel('Spearman(pred, GPN-Star V) within stratum')
axes[0].legend(frameon=False)
fig.suptitle('Conservation transfer: train on one set of states, predict GPN-Star in every stratum (test chr20–22)',
             x=0.01, ha='left', fontsize=12, color=INK)
fig.savefig(f'{OUT}/fig2_conservation_transfer.png', bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------- 3. TraitGym AUPRC
BASE = ['GPN-V (variant llr)', 'GPN-M (variant llr)', 'GPN-P (variant llr)', 'GPN-V site mean', 'AlphaGenome AVI (phred)']
tg_rows = []
for r in runs:
    t = pl.read_csv(f'{ROOT}/{r}/traitgym_auprc.tsv', separator='\t')
    if r == 'y_v_all':
        tg_rows.append(t.filter(pl.col('score').is_in(BASE)).with_columns(pl.col('score').alias('label'), pl.lit('baseline').alias('kind')))
    model_rows = t.filter(~pl.col('score').is_in(BASE) & ~pl.col('score').str.starts_with('GPN-'))
    if r.startswith('y_v'):
        model_rows = t.filter(~pl.col('score').is_in(BASE) & ~pl.col('score').str.contains('site mean'))
    tg_rows.append(model_rows.with_columns((pl.col('score') + ' · ' + RUN_LABEL[r]).alias('label'), pl.lit(r).alias('kind')))
tg = pl.concat(tg_rows, how='diagonal')
tg.write_csv(f'{OUT}/traitgym_auprc_all_runs.tsv', separator='\t')
loco = pl.concat([pl.read_csv(f'{ROOT}/{r}/traitgym_loco_logistic.tsv', separator='\t').with_columns(pl.lit(r).alias('run')) for r in runs])
loco.write_csv(f'{OUT}/traitgym_loco_logistic_all_runs.tsv', separator='\t')
bys = pl.concat([pl.read_csv(f'{ROOT}/{r}/traitgym_by_state.tsv', separator='\t').with_columns(pl.lit(r).alias('run')) for r in runs])
bys.write_csv(f'{OUT}/traitgym_by_state_all_runs.tsv', separator='\t')

fig, axes = plt.subplots(1, 2, figsize=(15, 0.32 * tg.filter(pl.col('dataset') == 'mendelian').height + 2), gridspec_kw={'wspace': 0.9})
for ax, ds in zip(axes, ('mendelian', 'complex')):
    g = tg.filter(pl.col('dataset') == ds)
    y = np.arange(g.height)
    ref = g.filter(pl.col('score') == 'GPN-V (variant llr)')['auprc'][0]
    col = ['#52514e' if k == 'baseline' else TRAIN_COLOR.get(k.split('_')[-1], '#2a78d6') if k.startswith('y_v') else '#8a8984'
           for k in g['kind']]
    ax.errorbar(g['auprc'], y, xerr=[g['auprc'] - g['lo'], g['hi'] - g['auprc']], fmt='none', ecolor=GRID, elinewidth=2.5)
    ax.scatter(g['auprc'], y, c=col, s=40, zorder=3, edgecolor=SURF, linewidth=1.5)
    for yy, (a_, p_) in enumerate(zip(g['auprc'], g['p_better_than_gpn_v'])):
        ax.text(g['hi'][yy], yy, f'  {a_:.3f}  (P>GPN-V {p_:.2f})', va='center', fontsize=7, color=INK2)
    ax.axvline(ref, color=INK2, lw=0.8, ls=':')
    ax.axvline(0.1, color=GRID, lw=1.2)
    ax.set_yticks(y, g['label'], fontsize=7.5)
    ax.invert_yaxis()
    ax.grid(axis='y', visible=False)
    n, npos = g['n'][0], g['n_pos'][0]
    ax.set_title(f'TraitGym {ds} (fully covered match groups: {npos} pos / {n} variants)', loc='left', fontsize=10, color=INK)
    ax.set_xlabel('AUPRC (95% CI, match-group bootstrap); dotted = GPN-V, solid = random (0.1)')
fig.suptitle('TraitGym: site-level AG→GPN models vs GPN-Star and AlphaGenome AVI', x=0.01, ha='left', fontsize=12, color=INK)
fig.savefig(f'{OUT}/fig3_traitgym.png', bbox_inches='tight')
plt.close(fig)

# LOCO logistic: incremental value over GPN-V
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={'wspace': 0.6})
for ax, ds in zip(axes, ('mendelian', 'complex')):
    g = loco.filter((pl.col('dataset') == ds) & (pl.col('run') == 'y_v_all'))
    order = ['GPN-V', 'AVI', 'Lasso', 'NGBoost', 'GPN-V + Lasso', 'GPN-V + NGBoost', 'GPN-V + AVI', 'GPN-V + NGBoost + AVI']
    g = g.with_columns(pl.col('model').replace_strict({k: i for i, k in enumerate(order)}).alias('o')).sort('o')
    ref = g.filter(pl.col('model') == 'GPN-V')['auprc_loco'][0]
    ax.barh(np.arange(g.height), g['auprc_loco'], color=['#52514e' if m == 'GPN-V' else '#2a78d6' for m in g['model']], height=0.7)
    for i, v in enumerate(g['auprc_loco']):
        ax.text(v, i, f' {v:.3f} ({v - ref:+.3f})', va='center', fontsize=7.5, color=INK)
    ax.set_yticks(np.arange(g.height), g['model'])
    ax.invert_yaxis()
    ax.axvline(ref, color=INK2, lw=0.8, ls=':')
    ax.grid(axis='y', visible=False)
    ax.set_xlim(0, g['auprc_loco'].max() * 1.3)
    ax.set_xlabel('AUPRC, leave-one-chromosome-out logistic regression')
    ax.set_title(f'TraitGym {ds}: added value over GPN-V (models trained on V · all states)', loc='left', fontsize=10, color=INK)
fig.savefig(f'{OUT}/fig4_traitgym_loco.png', bbox_inches='tight')
plt.close(fig)

# TraitGym by conservation call of the positive (hypothesis 3)
keep = ['GPN-V (variant llr)', 'AlphaGenome AVI (phred)', 'Lasso (AG→GPN)', 'NGBoost (AG→GPN)', 'GPN-V + NGBoost (rank avg)']
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={'wspace': 0.25})
for ax, ds in zip(axes, ('mendelian', 'complex')):
    g = bys.filter((pl.col('dataset') == ds) & pl.col('run').str.starts_with('y_v'))
    strata = [o for o in ('con', 'bac', 'acc', 'abs') if g.filter(pl.col('positive_off_primate_call') == o).height]
    series = [('GPN-V (variant llr)', 'y_v_all', '#52514e', 'GPN-V'), ('AlphaGenome AVI (phred)', 'y_v_all', '#8a8984', 'AVI')] + \
             [('NGBoost (AG→GPN)', f'y_v_{ts}', TRAIN_COLOR[ts], f'NGBoost · {ts}') for ts in ('all', 'con', 'aligned')]
    w = 0.8 / len(series)
    for i, (sc, r, c, lab) in enumerate(series):
        v = []
        for o in strata:
            q = g.filter((pl.col('run') == r) & (pl.col('score') == sc) & (pl.col('positive_off_primate_call') == o))
            v.append(q['auprc'][0] if q.height else np.nan)
        ax.bar(np.arange(len(strata)) + (i - (len(series) - 1) / 2) * w, v, width=w * 0.92, color=c, label=lab)
    labs = []
    for o in strata:
        q = g.filter((pl.col('run') == 'y_v_all') & (pl.col('positive_off_primate_call') == o)).head(1)
        labs.append(f'{o}\n({q["n_pos"][0]} pos)')
    ax.set_xticks(range(len(strata)), labs)
    ax.axhline(0.1, color=INK2, lw=0.8, ls=':')
    ax.grid(axis='x', visible=False)
    ax.set_ylabel('AUPRC')
    ax.set_title(f'TraitGym {ds}, by off-primate call at the positive variant', loc='left', fontsize=10, color=INK)
axes[0].legend(frameon=False, fontsize=8, ncol=2)
fig.suptitle('Does a model distilled on conserved regions help where GPN-Star has less signal?', x=0.01, ha='left', fontsize=12, color=INK)
fig.savefig(f'{OUT}/fig5b_traitgym_by_state_detail.png', bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------- 4. interpretability side by side (V · all)
if 'y_v_all' in runs:
    r = M['y_v_all']
    pl.DataFrame({'modality': list(r['shap_by_modality']), 'mean_abs_grouped_shap': list(r['shap_by_modality'].values())}) \
        .sort('mean_abs_grouped_shap', descending=True).write_csv(f'{OUT}/shap_by_modality_V_all.tsv', separator='\t')
    pl.DataFrame({'scale': list(r['shap_by_scale']), 'mean_abs_grouped_shap': list(r['shap_by_scale'].values())}) \
        .write_csv(f'{OUT}/shap_by_scale_V_all.tsv', separator='\t')
print('summary written for runs:', runs)
