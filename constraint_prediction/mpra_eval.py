"""Kircher 2019 saturation-mutagenesis MPRA: do GPN-Star V, the AlphaGenome->GPN models and direct AlphaGenome scores
identify variants with measurable effects on reporter expression, and does this differ by conservation?

Scores (higher = predicted more impactful):
  GPN-V                     -llr_calibrated of the exact alt
  AVI                       AlphaGenome Atlas composite (raw)
  AG max modality           max over the 10 Atlas modalities of the exact alt, -log10(1 - genome-wide percentile)
  <AG modality>             each modality alone (supplementary table)
  Lasso / NGBoost · all|con chromosome cross-fit models (results/crossfit/y_v_<set>/fold<k>), -prediction; each chromosome
                            is scored by the fold that held it out (chrX: mean of the 4 folds). Site level (3 alts share it).
  A + B (rank avg)          mean of within-experiment ranks
  LOEO logistic: ...        logistic regression trained on the other elements (leave-one-element-out), standardized inputs
Label: significant MPRA effect, pValue < 1e-5 and |log2 effect| >= 0.1 (CAGI5 convention). Also Spearman with |effect|.
Conservation: off-primate state of the site (cCRE state, or the padded element's state for pad sites);
conserved = 'con', non-conserved = bac/acc/abs. Strata are evaluated within each experiment, then averaged.
Output: results/mpra/
"""
import os
import pickle
import sys

import joblib
import numpy as np
import polars as pl
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
import fit_constraint_models as F
from fit_crossfit import FOLDS

OUT = f'{F.ROOT}/results/mpra'
os.makedirs(OUT, exist_ok=True)
MIN_CLASS = 10   # per experiment x stratum, both classes need at least this many variants

d = pl.read_parquet(f'{F.ROOT}/data/mpra_kircher/variants.parquet').filter('canonical')
d = d.join(F.element_states(), on='ccreid', how='left') \
    .with_columns(pl.when(pl.col('src') == 'pad').then(pl.col('elem_state')).otherwise(pl.col('src')).alias('state')) \
    .with_columns(pl.col('state').str.split('2').list.get(0).alias('off'),
                  ((pl.col('pvalue') < 1e-5) & (pl.col('effect').abs() >= 0.1)).alias('label'),
                  pl.col('effect').abs().alias('abs_effect'))
print('coverage', d.select(pl.len(), pl.col('src').is_not_null().mean().alias('ag'), pl.col('gpn_v').is_not_null().mean().alias('gpn'),
                           pl.col('avi_raw').is_not_null().mean().alias('avi')).row(0, named=True))
d = d.filter(pl.col('src').is_not_null() & pl.col('gpn_v').is_not_null() & pl.col('avi_raw').is_not_null())

# ---------------------------------------------------------------- cross-fit model predictions
X = F.encode(d.select(F.FEATS).to_numpy())
cnum = d['chrom'].str.strip_prefix('chr').to_numpy()
cols = {}
for ts in ('all', 'con'):
    lp, npred = np.full(d.height, np.nan), np.full(d.height, np.nan)
    lx, nx = [], []
    for k, held in FOLDS.items():
        lm = joblib.load(f'{F.ROOT}/results/crossfit/y_v_{ts}/fold{k}/lasso.joblib')
        ngb = pickle.load(open(f'{F.ROOT}/results/crossfit/y_v_{ts}/fold{k}/ngb.pkl', 'rb'))
        pl_, pn_ = F.lasso_predict(lm, X), ngb.pred_dist(X).params['loc']
        m = np.isin(cnum, [str(c) for c in held])
        lp[m], npred[m] = pl_[m], pn_[m]
        lx.append(pl_), nx.append(pn_)
    x = cnum == 'X'
    lp[x], npred[x] = np.mean(lx, 0)[x], np.mean(nx, 0)[x]
    cols[f'Lasso · {ts}'], cols[f'NGBoost · {ts}'] = -lp, -npred
MODV = [f'{m}_var' for m in F.MOD]
agv = F.encode(d.select(MODV).to_numpy())
d = d.with_columns(pl.Series('GPN-V', -d['gpn_v'].to_numpy()), pl.Series('AVI', d['avi_raw'].to_numpy()),
                   pl.Series('AG max modality', agv.max(1)), *[pl.Series(k, v) for k, v in cols.items()],
                   *[pl.Series(f'AG {m}', agv[:, i]) for i, m in enumerate(F.MOD)])
rk = lambda c: pl.col(c).rank().over('experiment') / pl.len().over('experiment')
for a, b in (('GPN-V', 'AVI'), ('GPN-V', 'AG max modality'), ('GPN-V', 'NGBoost · con'), ('GPN-V', 'NGBoost · all')):
    d = d.with_columns(((rk(a) + rk(b)) / 2).alias(f'{a} + {b} (rank avg)'))

# ---------------------------------------------------------------- leave-one-element-out logistic
LOEO = {'GPN-V': ['GPN-V'], 'AG 10 modalities': [f'AG {m}' for m in F.MOD], 'GPN-V + AVI': ['GPN-V', 'AVI'],
        'GPN-V + AG 10 modalities': ['GPN-V'] + [f'AG {m}' for m in F.MOD],
        'GPN-V + AVI + AG 10 modalities': ['GPN-V', 'AVI'] + [f'AG {m}' for m in F.MOD]}
el = d['element'].to_numpy()
y = d['label'].to_numpy()
for name, fs in LOEO.items():
    Z = d.select(fs).to_numpy().astype(np.float64)
    p = np.empty(d.height)
    for e in np.unique(el):
        tr = el != e
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-9
        lr = LogisticRegression(C=1.0, max_iter=2000).fit((Z[tr] - mu) / sd, y[tr])
        p[~tr] = lr.decision_function((Z[~tr] - mu) / sd)
    d = d.with_columns(pl.Series(f'LOEO logistic: {name}', p))
d.drop(F.FEATS).write_parquet(f'{OUT}/mpra_scored.parquet')

# ---------------------------------------------------------------- evaluation
MAIN = ['GPN-V', 'AVI', 'AG max modality', 'Lasso · all', 'NGBoost · all', 'Lasso · con', 'NGBoost · con',
        'GPN-V + AVI (rank avg)', 'GPN-V + AG max modality (rank avg)', 'GPN-V + NGBoost · all (rank avg)',
        'GPN-V + NGBoost · con (rank avg)'] + [f'LOEO logistic: {k}' for k in LOEO]
SUPP = [f'AG {m}' for m in F.MOD]


def per_experiment(g, scores):
    y = g['label'].to_numpy()
    ok = min(y.sum(), (~y).sum()) >= MIN_CLASS
    out = {}
    for s in scores:
        v = g[s].to_numpy()
        out[s] = (roc_auc_score(y, v) if ok else np.nan, spearmanr(v, g['abs_effect'].to_numpy())[0])
    return out


rows = []
strata = {'all sites': pl.lit(True), 'conserved (con)': pl.col('off') == 'con',
          'non-conserved (bac/acc/abs)': pl.col('off').is_in(['bac', 'acc', 'abs'])}
for st, f in strata.items():
    for (ex,), g in d.filter(f).group_by('experiment'):
        r = per_experiment(g, MAIN + SUPP)
        for s, (auc, rho) in r.items():
            rows.append({'stratum': st, 'experiment': ex, 'score': s, 'auroc': auc, 'spearman_abs_effect': rho,
                         'n': g.height, 'n_pos': int(g['label'].sum()), 'frac_con': (g['off'] == 'con').mean()})
per = pl.DataFrame(rows)
per.write_csv(f'{OUT}/per_experiment.tsv', separator='\t')

summ = []
for st in strata:
    p = per.filter(pl.col('stratum') == st)
    ref = p.filter(pl.col('score') == 'GPN-V').select('experiment', pl.col('auroc').alias('ref_auc'),
                                                       pl.col('spearman_abs_effect').alias('ref_rho'))
    for s in MAIN + SUPP:
        q = p.filter(pl.col('score') == s).join(ref, on='experiment')
        qa = q.filter(pl.col('auroc').is_not_nan() & pl.col('ref_auc').is_not_nan())
        da = (qa['auroc'] - qa['ref_auc']).to_numpy()
        summ.append({'stratum': st, 'score': s, 'n_exp_auroc': qa.height, 'mean_auroc': qa['auroc'].mean(),
                     'median_auroc': qa['auroc'].median(), 'wins_vs_gpn_v': int((da > 0).sum()),
                     'wilcoxon_p_vs_gpn_v': wilcoxon(da).pvalue if s != 'GPN-V' and qa.height >= 5 else np.nan,
                     'n_exp_rho': q.height, 'mean_spearman_abs_effect': q['spearman_abs_effect'].mean()})
summ = pl.DataFrame(summ)
summ.write_csv(f'{OUT}/summary.tsv', separator='\t')
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_width_chars(220); pl.Config.set_fmt_str_lengths(50)
print(summ.with_columns(pl.col(pl.Float64).round(3)))
print(d.group_by('experiment').agg(pl.len(), pl.col('label').mean().alias('frac_sig'), (pl.col('off') == 'con').mean().alias('frac_con'),
                                   pl.col('state').mode().first()).sort('experiment'))

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SHOW = ['GPN-V', 'AVI', 'AG max modality', 'Lasso · all', 'NGBoost · all', 'Lasso · con', 'NGBoost · con',
        'GPN-V + AG max modality (rank avg)', 'GPN-V + NGBoost · con (rank avg)', 'LOEO logistic: AG 10 modalities',
        'LOEO logistic: GPN-V + AG 10 modalities']
COLOR = {'all sites': F.INK2, 'conserved (con)': '#2a78d6', 'non-conserved (bac/acc/abs)': '#eb6834'}
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={'width_ratios': [1.5, 1, 1], 'wspace': 0.35})
ax = axes[0]
for i, st in enumerate(strata):
    g = pl.DataFrame({'score': SHOW}).join(summ.filter(pl.col('stratum') == st), on='score', how='left')
    yy = np.arange(len(SHOW)) + (i - 1) * 0.22
    ax.scatter(g['mean_auroc'], yy, color=COLOR[st], s=34, zorder=3,
               label=f'{st} ({g["n_exp_auroc"][0]} experiments)')
ax.axvline(0.5, color=F.GRID, lw=1.2)
ax.set_yticks(range(len(SHOW)), SHOW, fontsize=8)
ax.invert_yaxis()
ax.grid(axis='y', visible=False)
ax.set_xlabel('mean AUROC over experiments (significant MPRA effect)')
ax.legend(frameon=False, fontsize=7.5, loc='lower right')
ax.set_title('A  scores, by conservation of the site (within-experiment)', loc='left', fontsize=10, color=F.INK)
p = per.filter(pl.col('stratum') == 'all sites').pivot(on='score', index=['experiment', 'frac_con'], values='auroc') \
    .filter(pl.col('GPN-V').is_not_nan())
for ax, s, lab in ((axes[1], 'AG max modality', 'B'), (axes[2], 'NGBoost · con', 'C')):
    sc = ax.scatter(p['GPN-V'], p[s], c=p['frac_con'], cmap=F.DIV.reversed(), vmin=0, vmax=1, s=40, edgecolor=F.SURF, zorder=3)
    for e, a_, b_ in zip(p['experiment'], p['GPN-V'], p[s]):
        ax.annotate(e.split('-')[0], (a_, b_), xytext=(3, 2), textcoords='offset points', fontsize=6.5, color=F.INK2)
    ax.plot([0.3, 0.9], [0.3, 0.9], color=F.GRID, lw=1)
    ax.set_xlim(0.3, 0.9), ax.set_ylim(0.3, 0.9)
    ax.set_xlabel('GPN-V AUROC'), ax.set_ylabel(f'{s} AUROC')
    ax.set_title(f'{lab}  per experiment: {s} vs GPN-V', loc='left', fontsize=10, color=F.INK)
fig.colorbar(sc, ax=axes[2], label='fraction of sites in conserved (con) cCREs', shrink=0.8)
fig.suptitle('Kircher 2019 saturation-mutagenesis MPRA (19 elements with AlphaGenome coverage)', x=0.01, ha='left', fontsize=12, color=F.INK)
fig.savefig(f'{OUT}/fig_mpra.png', bbox_inches='tight')
