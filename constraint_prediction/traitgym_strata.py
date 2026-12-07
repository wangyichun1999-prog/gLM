"""Hypothesis 3 test: in TraitGym match groups whose positive sits in a non-conserved (off-primate bac/acc/abs) cCRE,
does a model distilled from AlphaGenome (esp. one trained only on conserved states) beat GPN-Star?
Match-group bootstrap CIs and paired P(score > GPN-V)."""
import os
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

ROOT = os.environ.get('AG_GPN_ROOT', '.') + '/results/phase1'
runs = {'all': 'y_v_all', 'con': 'y_v_con', 'aligned': 'y_v_aligned'}
base = pl.read_parquet(f'{ROOT}/y_v_all/pred_traitgym.parquet')
d = base.select('dataset', 'chrom', 'pos', 'ref', 'alt', 'label', 'match_group', 'off', 'GPN-V (variant llr)',
                'GPN-M (variant llr)', 'AlphaGenome AVI (phred)')
for ts, r in runs.items():
    p = pl.read_parquet(f'{ROOT}/{r}/pred_traitgym.parquet').select(
        'dataset', 'chrom', 'pos', 'ref', 'alt', pl.col('Lasso (AG→GPN)').alias(f'Lasso · {ts}'),
        pl.col('NGBoost (AG→GPN)').alias(f'NGBoost · {ts}'), pl.col('GPN-V + NGBoost (rank avg)').alias(f'GPN-V + NGBoost · {ts} (rank avg)'))
    d = d.join(p, on=['dataset', 'chrom', 'pos', 'ref', 'alt'])
d = d.with_columns(pl.when(pl.col('label')).then(pl.col('off')).otherwise(None).max().over(['dataset', 'match_group']).alias('pos_off')) \
    .with_columns(pl.when(pl.col('pos_off') == 'con').then(pl.lit('conserved (con)')).otherwise(pl.lit('non-conserved (bac/acc/abs)')).alias('stratum'))
scores = [c for c in d.columns if c not in ('dataset', 'chrom', 'pos', 'ref', 'alt', 'label', 'match_group', 'off', 'pos_off', 'stratum')]
rng = np.random.default_rng(0)
rows = []
for (ds, st), g in d.group_by('dataset', 'stratum'):
    y = g['label'].to_numpy()
    _, gi = np.unique(g['match_group'].to_numpy(), return_inverse=True)
    idx = [np.where(gi == k)[0] for k in range(gi.max() + 1)]
    boots = {s: [] for s in scores}
    for _ in range(2000):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        for s in scores:
            boots[s].append(average_precision_score(y[ii], g[s].to_numpy()[ii]))
    ref = np.array(boots['GPN-V (variant llr)'])
    for s in scores:
        b = np.array(boots[s])
        rows.append({'dataset': ds, 'stratum': st, 'score': s, 'auprc': average_precision_score(y, g[s].to_numpy()),
                     'lo': np.quantile(b, 0.025), 'hi': np.quantile(b, 0.975), 'p_gt_gpn_v': float((b > ref).mean()),
                     'n_pos': int(y.sum()), 'n': len(y)})
out = pl.DataFrame(rows).sort('dataset', 'stratum', 'auprc', descending=[False, False, True])
out.write_csv(f'{ROOT}/summary/traitgym_conserved_vs_nonconserved.tsv', separator='\t')
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(200); pl.Config.set_fmt_str_lengths(45)
print(out.with_columns(pl.col('auprc', 'lo', 'hi').round(3)))

# ---- figure: AUPRC with 95% CI per stratum
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
                     'grid.color': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'savefig.dpi': 160})
show = ['GPN-V (variant llr)', 'GPN-M (variant llr)', 'AlphaGenome AVI (phred)', 'Lasso · all', 'NGBoost · all',
        'Lasso · con', 'NGBoost · con', 'NGBoost · aligned', 'GPN-V + NGBoost · con (rank avg)']
color = {'GPN-V (variant llr)': '#52514e', 'GPN-M (variant llr)': '#52514e', 'AlphaGenome AVI (phred)': '#8a8984',
         'Lasso · all': '#2a78d6', 'NGBoost · all': '#2a78d6', 'Lasso · con': '#eb6834', 'NGBoost · con': '#eb6834',
         'NGBoost · aligned': '#1baf7a', 'GPN-V + NGBoost · con (rank avg)': '#eb6834'}
fig, axes = plt.subplots(2, 2, figsize=(15, 8), gridspec_kw={'hspace': 0.45, 'wspace': 0.75})
for i, ds in enumerate(('mendelian', 'complex')):
    for j, st in enumerate(('conserved (con)', 'non-conserved (bac/acc/abs)')):
        ax = axes[i, j]
        g = out.filter((pl.col('dataset') == ds) & (pl.col('stratum') == st))
        g = pl.DataFrame({'score': show}).join(g, on='score', how='left')
        y = np.arange(g.height)
        ax.errorbar(g['auprc'], y, xerr=[g['auprc'] - g['lo'], g['hi'] - g['auprc']], fmt='none', ecolor=GRID, elinewidth=2.5)
        ax.scatter(g['auprc'], y, c=[color[s] for s in g['score']], s=42, zorder=3, edgecolor=SURF, linewidth=1.5)
        for yy, (a_, p_, hi) in enumerate(zip(g['auprc'], g['p_gt_gpn_v'], g['hi'])):
            ax.text(hi, yy, f'  {a_:.3f}' + ('' if g['score'][yy] == 'GPN-V (variant llr)' else f'  P>GPN-V {p_:.2f}'), va='center', fontsize=7.5, color=INK2)
        ax.axvline(g.filter(pl.col('score') == 'GPN-V (variant llr)')['auprc'][0], color=INK2, lw=0.8, ls=':')
        ax.axvline(0.1, color=GRID, lw=1.2)
        ax.set_yticks(y, g['score'], fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis='y', visible=False)
        ax.set_xlim(0, min(1, g['hi'].max() * 1.35))
        ax.set_title(f'{ds} · positive in {st} cCRE  ({g["n_pos"][0]} pos / {g["n"][0]})', loc='left', fontsize=10, color=INK)
        ax.set_xlabel('AUPRC (95% CI, match-group bootstrap); dotted = GPN-V, solid = random')
fig.suptitle('TraitGym by conservation of the causal variant: blue = trained on all states, orange = conserved only, green = aligned only',
             x=0.01, ha='left', fontsize=11.5, color=INK)
fig.savefig(f'{ROOT}/summary/fig5_traitgym_by_conservation.png', bbox_inches='tight')
