"""Leakage audit summary: memorization gap per feature set, and TraitGym re-evaluated with chromosome cross-fit
(out-of-fold) predictions versus the single-split phase-1 predictions. Output: results/crossfit/summary/."""
import glob
import json
import os

import numpy as np
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = os.environ.get('AG_GPN_ROOT', '.')
CF = f'{ROOT}/results/crossfit'
OUT = f'{CF}/summary'
os.makedirs(OUT, exist_ok=True)
TAGS = {'y_v_all_local': 'all · ≤ element', 'y_v_all_no100k': 'all · ≤ ±10 kb', 'y_v_all': 'all · ≤ ±100 kb',
        'y_v_all_xl': 'all · ≤ ±1 Mb', 'y_v_con': 'con · ≤ ±100 kb', 'y_v_aligned': 'aligned · ≤ ±100 kb'}
TAGS = {k: v for k, v in TAGS.items() if len(glob.glob(f'{CF}/{k}/fold*/metrics.json')) == 4}
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
                     'grid.color': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'savefig.dpi': 160})

# ------------------------------------------------------------ 1. memorization gap
rows = []
for tag in TAGS:
    for f in sorted(glob.glob(f'{CF}/{tag}/fold*/metrics.json')):
        m = json.load(open(f))
        for split in ('train_fit', 'unseen_train_chrom', 'held_out'):
            for mdl in ('lasso', 'ngb'):
                rows.append({'tag': tag, 'fold': m['fold'], 'split': split, 'model': mdl, 'r2': m[split][mdl]['r2'],
                             'spearman': m[split][mdl]['spearman']})
gap = pl.DataFrame(rows)
gap_mean = gap.group_by('tag', 'split', 'model').agg(pl.col('r2').mean(), pl.col('r2').std().alias('r2_sd'), pl.col('spearman').mean()).sort('tag', 'model', 'split')
gap_mean.write_csv(f'{OUT}/memorization_gap.tsv', separator='\t')
SPLIT_COLOR = {'train_fit': '#86b6ef', 'unseen_train_chrom': '#2a78d6', 'held_out': '#0d366b'}
SPLIT_LABEL = {'train_fit': 'training sites (fit)', 'unseen_train_chrom': 'unseen sites, training chromosomes', 'held_out': 'held-out chromosomes'}
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True, gridspec_kw={'wspace': 0.08})
for ax, mdl in zip(axes, ('lasso', 'ngb')):
    tags = [t for t in TAGS if t != 'y_v_con']  # con: negative R² is a level offset, not memorization
    for i, sp in enumerate(SPLIT_COLOR):
        v = [gap_mean.filter((pl.col('tag') == t) & (pl.col('split') == sp) & (pl.col('model') == mdl))['r2'][0] for t in tags]
        x = np.arange(len(tags)) + (i - 1) * 0.27
        ax.bar(x, v, width=0.25, color=SPLIT_COLOR[sp], label=SPLIT_LABEL[sp])
        for xx, vv in zip(x, v):
            ax.text(xx, vv, f'{vv:.3f}', ha='center', va='bottom', fontsize=6.2, color=INK)
    ax.set_xticks(range(len(tags)), [TAGS[t].replace(' · ', '\n') for t in tags])
    ax.set_title({'lasso': 'Lasso (λ_1se)', 'ngb': 'NGBoost'}[mdl], loc='left', fontsize=10, color=INK)
    ax.grid(axis='x', visible=False)
axes[0].set_ylabel('R² vs GPN-Star V (mean of 4 folds)')
axes[0].legend(frameon=False, fontsize=8, loc='upper left')
fig.suptitle('Memorization check: does the model do better on unseen sites of its own training chromosomes?',
             x=0.01, ha='left', fontsize=12, color=INK)
fig.savefig(f'{OUT}/fig_memorization_gap.png', bbox_inches='tight')
plt.close(fig)

# ------------------------------------------------------------ 2. TraitGym: cross-fit vs single split
tgv = pl.read_parquet(f'{ROOT}/data/traitgym/variants.parquet')
base = pl.read_parquet(f'{ROOT}/results/phase1/y_v_all/pred_traitgym.parquet')
cov = base.select('dataset', 'match_group').unique()     # fully covered groups (same rule as phase 1)
d = tgv.join(cov, on=['dataset', 'match_group']).join(
    base.select('dataset', 'chrom', 'pos', 'ref', 'alt', 'off'), on=['dataset', 'chrom', 'pos', 'ref', 'alt'])
d = d.with_columns((-pl.col('gpn_v')).alias('GPN-V'), (-pl.col('gpn_m')).alias('GPN-M'), pl.col('avi_phred').alias('AVI'))
# unsupervised AlphaGenome scores of the exact alt (same encoding as mpra_eval): -log10(1 - genome-wide percentile)
MOD = ['SPLICING', 'ATAC', 'CONTACT', 'DNASE', 'CHIP_TF', 'CHIP_HISTONE', 'CAGE', 'PROCAP', 'RNA_SEQ', 'POLYA']
agv = pl.read_parquet(f'{ROOT}/data/traitgym/ag_var.parquet')
d = d.join(agv, on=['chrom', 'pos', 'alt'], how='left') \
    .with_columns([(-(1 - pl.col(f'{m}_var') + 1e-4).log10()).alias(f'AG {m}') for m in MOD]) \
    .with_columns(pl.max_horizontal([f'AG {m}' for m in MOD]).alias('AG max modality'))
scores = ['GPN-V', 'GPN-M', 'AVI', 'AG max modality'] + [f'AG {m}' for m in MOD]
for tag in TAGS:
    oof = pl.concat([pl.read_parquet(f) for f in glob.glob(f'{CF}/{tag}/fold*/oof_tg.parquet')]) \
        .with_columns(pl.col('chrom').str.strip_prefix('chr'), (pl.col('pos0') + 1).alias('pos')).select('chrom', 'pos', 'lasso', 'ngb')
    d = d.join(oof.rename({'lasso': f'Lasso · {TAGS[tag]} · cross-fit', 'ngb': f'NGBoost · {TAGS[tag]} · cross-fit'}),
               on=['chrom', 'pos'], how='left')
    scores += [f'Lasso · {TAGS[tag]} · cross-fit', f'NGBoost · {TAGS[tag]} · cross-fit']
    d = d.with_columns(-pl.col(f'Lasso · {TAGS[tag]} · cross-fit'), -pl.col(f'NGBoost · {TAGS[tag]} · cross-fit'))
for ts in ('all', 'con', 'aligned'):
    p = pl.read_parquet(f'{ROOT}/results/phase1/y_v_{ts}/pred_traitgym.parquet').select(
        'dataset', 'chrom', 'pos', 'ref', 'alt', pl.col('Lasso (AG→GPN)').alias(f'Lasso · {ts} · ≤ ±100 kb · single split'),
        pl.col('NGBoost (AG→GPN)').alias(f'NGBoost · {ts} · ≤ ±100 kb · single split'))
    d = d.join(p, on=['dataset', 'chrom', 'pos', 'ref', 'alt'], how='left')
    scores += [f'Lasso · {ts} · ≤ ±100 kb · single split', f'NGBoost · {ts} · ≤ ±100 kb · single split']
missing = d.select([pl.col(s).is_null().sum().alias(s) for s in scores]).row(0, named=True)
assert all(v == 0 for v in missing.values()), missing
d = d.with_columns(pl.when(pl.col('label')).then(pl.col('off')).otherwise(None).max().over(['dataset', 'match_group']).alias('pos_off')) \
    .with_columns(pl.when(pl.col('pos_off') == 'con').then(pl.lit('conserved')).otherwise(pl.lit('non-conserved')).alias('stratum'))
d.write_parquet(f'{OUT}/traitgym_scores.parquet')

rng = np.random.default_rng(0)
rows = []
for (ds, st), g in list(d.group_by('dataset', 'stratum')) + [((k[0], 'all'), v) for k, v in d.group_by('dataset')]:
    y = g['label'].to_numpy()
    _, gi = np.unique(g['match_group'].to_numpy(), return_inverse=True)
    idx = [np.where(gi == k)[0] for k in range(gi.max() + 1)]
    B = {s: [] for s in scores}
    for _ in range(1000):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        for s in scores:
            B[s].append(average_precision_score(y[ii], g[s].to_numpy()[ii]))
    ref = np.array(B['GPN-V'])
    for s in scores:
        b = np.array(B[s])
        rows.append({'dataset': ds, 'stratum': st, 'score': s, 'auprc': average_precision_score(y, g[s].to_numpy()),
                     'lo': np.quantile(b, .025), 'hi': np.quantile(b, .975), 'p_gt_gpn_v': float((b > ref).mean()), 'n_pos': int(y.sum())})
tg = pl.DataFrame(rows)
tg.write_csv(f'{OUT}/traitgym_crossfit.tsv', separator='\t')

# LOCO logistic with the cross-fit predictions: added value over GPN-V and over GPN-V + AVI
combos = {'GPN-V': ['GPN-V'], 'GPN-V + AVI': ['GPN-V', 'AVI'], 'GPN-V + AG max modality': ['GPN-V', 'AG max modality']}
for tag in TAGS:
    combos[f'GPN-V + NGBoost · {TAGS[tag]}'] = ['GPN-V', f'NGBoost · {TAGS[tag]} · cross-fit']
    combos[f'GPN-V + AVI + NGBoost · {TAGS[tag]}'] = ['GPN-V', 'AVI', f'NGBoost · {TAGS[tag]} · cross-fit']
lrows = []
for (ds,), g in d.group_by('dataset'):
    y, ch = g['label'].to_numpy(), g['chrom'].to_numpy()
    strat = g['stratum'].to_numpy()
    for name, cols in combos.items():
        X = g.select(cols).to_numpy()
        oof = np.zeros(len(y))
        for c in np.unique(ch):
            tr, te = ch != c, ch == c
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
            oof[te] = LogisticRegression(max_iter=2000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
        lrows.append({'dataset': ds, 'model': name, 'auprc_all': average_precision_score(y, oof),
                      'auprc_conserved': average_precision_score(y[strat == 'conserved'], oof[strat == 'conserved']),
                      'auprc_nonconserved': average_precision_score(y[strat == 'non-conserved'], oof[strat == 'non-conserved'])})
pl.DataFrame(lrows).write_csv(f'{OUT}/traitgym_loco_crossfit.tsv', separator='\t')

# figure: single split vs cross-fit, by stratum
show = ['GPN-V', 'AVI', 'AG max modality'] + [s for s in scores if s.startswith('NGBoost')]
fig, axes = plt.subplots(2, 3, figsize=(18, 9.5), gridspec_kw={'hspace': 0.4, 'wspace': 1.1})
for i, ds in enumerate(('mendelian', 'complex')):
    for j, st in enumerate(('all', 'conserved', 'non-conserved')):
        ax = axes[i, j]
        g = pl.DataFrame({'score': show}).join(tg.filter((pl.col('dataset') == ds) & (pl.col('stratum') == st)), on='score', how='left')
        y = np.arange(g.height)
        col = ['#52514e' if s in ('GPN-V', 'AVI', 'AG max modality') else ('#eb6834' if 'single split' in s else '#2a78d6') for s in g['score']]
        ax.errorbar(g['auprc'], y, xerr=[g['auprc'] - g['lo'], g['hi'] - g['auprc']], fmt='none', ecolor=GRID, elinewidth=2.5)
        ax.scatter(g['auprc'], y, c=col, s=36, zorder=3, edgecolor=SURF, linewidth=1.2)
        for yy, (a_, hi) in enumerate(zip(g['auprc'], g['hi'])):
            ax.text(hi, yy, f' {a_:.3f}', va='center', fontsize=7, color=INK2)
        ax.axvline(g.filter(pl.col('score') == 'GPN-V')['auprc'][0], color=INK2, lw=0.8, ls=':')
        ax.set_yticks(y, [s.replace('NGBoost · ', '') for s in g['score']], fontsize=7.5)
        ax.invert_yaxis()
        ax.grid(axis='y', visible=False)
        ax.set_title(f'{ds} · {st} ({g["n_pos"][0]} pos)', loc='left', fontsize=10, color=INK)
        ax.set_xlabel('AUPRC (95% CI)')
fig.suptitle('TraitGym with leakage-safe cross-fit NGBoost (blue) vs single-split NGBoost (orange); grey = GPN-V, AVI, AG max modality',
             x=0.01, ha='left', fontsize=12, color=INK)
fig.savefig(f'{OUT}/fig_traitgym_crossfit.png', bbox_inches='tight')
plt.close(fig)

# out-of-fold GPN recovery on all autosomes
rec = []
for tag in TAGS:
    o = pl.concat([pl.read_parquet(f) for f in glob.glob(f'{CF}/{tag}/fold*/oof_sites.parquet')])
    y = o['y_v'].to_numpy()
    for mdl in ('lasso', 'ngb'):
        p = o[mdl].to_numpy()
        rec.append({'tag': tag, 'model': mdl, 'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                    'spearman': float(pl.DataFrame({'y': y, 'p': p}).select(pl.corr('y', 'p', method='spearman')).item()), 'n': len(y)})
pl.DataFrame(rec).write_csv(f'{OUT}/oof_gpn_recovery.tsv', separator='\t')
pl.Config.set_tbl_rows(60); pl.Config.set_fmt_str_lengths(60)
print(gap_mean.filter(pl.col('model') == 'ngb'))
print(pl.DataFrame(rec))
print(tg.filter(pl.col('stratum') == 'all').select('dataset', 'score', pl.col('auprc').round(3), 'p_gt_gpn_v'))
print(pl.DataFrame(lrows))
