"""Is the SPLICING / RNA_SEQ signal just 'near a gene'? Add GENCODE distance covariates and ask what each AlphaGenome
modality adds beyond them. LightGBM regression (fast, same nonlinear family as the NGBoost mean), split as phase 1:
train chr1-16 (1M), valid chr17-19 (early stopping), test chr20-22. Target GPN-Star V site mean, all states.
Outputs results/phase1/annotation_confound/{r2_table.tsv, shap_groups.tsv, fig_annotation_confound.png}."""
import os
import sys

import numpy as np
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lightgbm import LGBMRegressor, early_stopping

sys.path.insert(0, os.path.dirname(__file__))
import fit_constraint_models as F

OUT = f'{F.ROOT}/results/phase1/annotation_confound'
os.makedirs(OUT, exist_ok=True)
ANNOT = ['log_dist_tss', 'log_dist_tss_pc', 'log_dist_exon', 'log_dist_ss', 'in_gene_pc']

d = F.load_all('y_v')
an = pl.read_parquet(f'{F.ROOT}/data/site_annotation.parquet').with_columns(
    *[(pl.col(c) + 1).log10().alias(f'log_{c}') for c in ('dist_tss', 'dist_tss_pc', 'dist_exon', 'dist_ss')],
    pl.col('in_gene_pc').cast(pl.Float32)).select('chrom', 'pos0', *ANNOT)
d = d.join(an, on=['chrom', 'pos0'], how='left')
# sanity: our TSS distance vs TraitGym's own tss_dist
tgv = pl.read_parquet(f'{F.ROOT}/data/traitgym/variants.parquet').select('chrom', 'pos', 'tss_dist').unique(['chrom', 'pos'])
chk = d.filter('is_tg').select(pl.col('chrom').str.strip_prefix('chr'), (pl.col('pos0') + 1).alias('pos'), 'log_dist_tss') \
    .join(tgv, on=['chrom', 'pos'])
print('TraitGym tss_dist vs ours (spearman):', chk.select(pl.corr('log_dist_tss', 'tss_dist', method='spearman')).item())

samp = d.filter(pl.col('in_sample') & ~pl.col('is_tg'))
tr = samp.filter(pl.col('c') <= 16).sample(1_000_000, seed=0)
va = samp.filter(pl.col('c').is_between(17, 19)).sample(300_000, seed=0)
te = samp.filter(pl.col('c') >= 20)


def mats(cols):
    f = lambda df: np.column_stack([F.encode(df.select(c).to_numpy()) if c in F.FEATS else df.select(c).to_numpy() for c in cols]).astype(np.float32)
    return f(tr), f(va), f(te)


def fit(cols):
    Xtr, Xva, Xte = mats(cols)
    m = LGBMRegressor(n_estimators=3000, learning_rate=0.05, num_leaves=63, min_child_samples=200, max_bin=63,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=32, verbose=-1, random_state=0)
    m.fit(Xtr, tr['y_v'].to_numpy(), eval_set=[(Xva, va['y_v'].to_numpy())], callbacks=[early_stopping(100, verbose=False)])
    p = m.predict(Xte)
    return m, Xte, F.metrics(te['y_v'].to_numpy(), p)


mod_cols = {m: [f'{m}_{a}' for a in F.AGG] for m in F.MOD}
sets = {'annotation only (5)': ANNOT, 'AlphaGenome only (140)': F.FEATS, 'AlphaGenome + annotation (145)': F.FEATS + ANNOT,
        'chromatin + annotation': sum((mod_cols[m] for m in ('ATAC', 'DNASE', 'CHIP_TF', 'CHIP_HISTONE')), []) + ANNOT,
        'transcription + annotation': sum((mod_cols[m] for m in ('SPLICING', 'RNA_SEQ', 'POLYA', 'CAGE', 'PROCAP')), []) + ANNOT}
for m in F.MOD:
    sets[f'{m} only'] = mod_cols[m]
    sets[f'{m} + annotation'] = mod_cols[m] + ANNOT
rows, full = [], None
for name, cols in sets.items():
    m, Xte, r = fit(cols)
    rows.append({'set': name, 'n_feats': len(cols), 'test_r2': r['r2'], 'test_spearman': r['spearman']})
    print(f'{name:40s} R2 {r["r2"]:.4f} rho {r["spearman"]:.4f}', flush=True)
    if name == 'AlphaGenome + annotation (145)':
        full = (m, Xte, cols)
tab = pl.DataFrame(rows)
r2a = tab.filter(pl.col('set') == 'annotation only (5)')['test_r2'][0]
tab = tab.with_columns((pl.col('test_r2') - pl.when(pl.col('set').str.ends_with('+ annotation')).then(r2a).otherwise(0.0)).alias('gain_over_annotation'))
tab.write_csv(f'{OUT}/r2_table.tsv', separator='\t')

# grouped SHAP of the combined model
m, Xte, cols = full
rng = np.random.default_rng(0)
si = rng.choice(len(Xte), 20000, replace=False)
sv = m.predict(Xte[si], pred_contrib=True)[:, :-1]
groups = {g: [cols.index(c) for c in mod_cols[g]] for g in F.MOD}
groups['ANNOTATION'] = [cols.index(c) for c in ANNOT]
shap = pl.DataFrame({'group': list(groups), 'mean_abs_grouped_shap': [float(np.abs(sv[:, ix].sum(1)).mean()) for ix in groups.values()]}) \
    .sort('mean_abs_grouped_shap', descending=True)
shap.write_csv(f'{OUT}/shap_groups.tsv', separator='\t')
print(shap)

INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
                     'grid.color': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'savefig.dpi': 160})
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={'wspace': 0.75})
g = tab.filter(pl.col('set').is_in(['annotation only (5)', 'AlphaGenome only (140)', 'AlphaGenome + annotation (145)',
                                    'chromatin + annotation', 'transcription + annotation']))
ax = axes[0]
ax.barh(range(g.height), g['test_r2'], color=['#52514e', '#2a78d6', '#2a78d6', '#2a78d6', '#2a78d6'], height=0.7)
ax.set_yticks(range(g.height), g['set'])
ax.invert_yaxis()
for i, v in enumerate(g['test_r2']):
    ax.text(v, i, f' {v:.3f}', va='center', fontsize=7.5, color=INK)
ax.axvline(r2a, color=INK2, lw=0.8, ls=':')
ax.set_xlabel('test R² (LightGBM, chr20–22)')
ax.set_title('feature sets', loc='left', fontsize=10, color=INK)
ax.grid(axis='y', visible=False)
for ax, kind, ttl in ((axes[1], ' only', 'modality alone'), (axes[2], ' + annotation', 'modality gain beyond annotation')):
    g = tab.filter(pl.col('set').str.ends_with(kind) & pl.col('set').str.split(' ').list.get(0).is_in(F.MOD))
    vals = g['gain_over_annotation'].to_numpy() if kind == ' + annotation' else g['test_r2'].to_numpy()
    o = np.argsort(vals)
    ax.barh(range(len(vals)), vals[o], color='#2a78d6', height=0.7)
    ax.set_yticks(range(len(vals)), np.array(g['set'].str.split(' ').list.get(0))[o])
    for i, v in enumerate(vals[o]):
        ax.text(max(v, 0), i, f' {v:.3f}', va='center', fontsize=7.5, color=INK)
    ax.set_xlabel('test R²' if kind == ' only' else 'R²(modality + annotation) − R²(annotation)')
    ax.set_title(ttl, loc='left', fontsize=10, color=INK)
    ax.grid(axis='y', visible=False)
fig.suptitle(f'Annotation confound check — GPN-Star V (annotation alone R² = {r2a:.3f})', x=0.01, ha='left', fontsize=12, color=INK)
fig.savefig(f'{OUT}/fig_annotation_confound.png', bbox_inches='tight')
