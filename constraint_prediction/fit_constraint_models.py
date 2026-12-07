"""Phase 1: Lasso + NGBoost of GPN-Star site score on percentile-calibrated AlphaGenome modality features.

  --target      y_v | y_m | y_p                     (GPN-Star site mean over 3 alts)
  --train-set   all | con | aligned                 (which conservation states the model is trained on)
                  con     = off-primate call 'con' (con2*)
                  aligned = no 'abs' call on either side (alignment present)
Chromosome split: train chr1-16, valid chr17-19 (lambda / early stopping, same state filter as train),
test chr20-22 (all states). TraitGym positions are never used for training.

Outputs in results/phase1/<target>_<train-set>/: models (lasso.joblib, ngb.pkl), predictions
(pred_test.parquet, pred_traitgym.parquet), metrics.json, plots and tables.
"""
import argparse
import json
import os
import pickle
import time

import joblib
import numpy as np
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import lasso_path
from lightgbm import LGBMRegressor
from ngboost import NGBRegressor
from ngboost.distns import Normal

ROOT = os.environ.get('AG_GPN_ROOT', '.')
AG = os.environ.get('EXT_DATA_ROOT', '.') + '/alphagenome/all_track'
MOD = ['SPLICING', 'ATAC', 'CONTACT', 'DNASE', 'CHIP_TF', 'CHIP_HISTONE', 'CAGE', 'PROCAP', 'RNA_SEQ', 'POLYA']
SCALES = ['site', 'w10', 'w50', 'elem', 'w1k', 'w10k', 'w100k']
SCALE_LABEL = {'site': 'site (3 alts)', 'w10': '±10 bp', 'w50': '±50 bp', 'elem': 'cCRE element', 'w1k': '±1 kb',
               'w10k': '±10 kb', 'w100k': '±100 kb'}
AGG = [f'{s}_{t}' for s in SCALES for t in ('mean', 'max')]
FEATS = [f'{m}_{a}' for m in MOD for a in AGG]
SPLIT = {'train': range(1, 17), 'valid': range(17, 20), 'test': range(20, 23)}

INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
SCALE_COLOR = dict(zip(SCALES, ['#86b6ef', '#5598e7', '#2a78d6', '#256abf', '#1c5cab', '#104281', '#0d366b']))
BAR = '#2a78d6'
DIV = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#f0efec', '#e34948'])
SEQ = LinearSegmentedColormap.from_list('seq', ['#f0efec', '#86b6ef', '#2a78d6', '#104281'])
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'savefig.dpi': 160})


# ----------------------------------------------------------------------------------------------- data
def element_states():
    return pl.concat([pl.read_parquet(f'{AG}/{s}/manifest.parquet', columns=['ccreid', 'state'])
                      for s in sorted(os.listdir(AG)) if '2' in s]).unique('ccreid') \
        .with_columns(pl.col('state').str.replace('->', '2').alias('elem_state')).drop('state')


def load_all(target):
    d = pl.scan_parquet(f'{ROOT}/data/sites_v2/chr*.parquet') \
        .with_columns(pl.col('chrom').str.strip_prefix('chr').alias('c')).filter(pl.col('c') != 'X') \
        .with_columns(pl.col('c').cast(pl.Int32)).filter(pl.col(target).is_not_nan()).collect()
    d = d.join(element_states(), on='ccreid', how='left')
    d = d.with_columns(pl.when(pl.col('src') == 'pad').then(pl.col('elem_state')).otherwise(pl.col('src')).alias('state'))
    return d.with_columns(pl.col('state').str.split('2').list.get(0).alias('off'),
                          pl.col('state').str.split('2').list.get(1).alias('pri'))


def encode(X):
    """genome-wide percentile p -> -log10(1 - p): calibrated across modalities (2 = top 1%) but keeps tail magnitude,
    which a linear model needs (plain percentiles halve the linear R², see normalization_comparison.tsv)."""
    return (-np.log10(1 - X + 1e-4)).astype(np.float32)


def train_filter(name):
    return {'all': pl.lit(True), 'con': pl.col('off') == 'con',
            'aligned': (pl.col('off') != 'abs') & (pl.col('pri') != 'abs')}[name]


def metrics(y, p):
    return {'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            'pearson': float(pearsonr(y, p)[0]), 'spearman': float(spearmanr(y, p)[0]), 'n': int(len(y))}


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


# ----------------------------------------------------------------------------------------------- models
def fit_lasso(Xtr, ytr, Xv, yv, blocks, n_alphas, n_boot, seed):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Z = (Xtr - mu) / sd
    ymu = ytr.mean()
    alphas, coefs, _ = lasso_path(Z, ytr - ymu, n_alphas=n_alphas, eps=1e-4, precompute=True)
    Pv = ((Xv - mu) / sd) @ coefs + ymu
    r2v = np.array([r2(yv, Pv[:, j]) for j in range(len(alphas))])
    _, bi = np.unique(blocks, return_inverse=True)
    nb = bi.max() + 1
    sse = np.stack([np.bincount(bi, (yv - Pv[:, j]) ** 2, nb) for j in range(len(alphas))], 1)
    sy, sy2, cnt = np.bincount(bi, yv, nb), np.bincount(bi, yv ** 2, nb), np.bincount(bi, minlength=nb)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, len(alphas)))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, nb, nb), minlength=nb)
        n_, s_, s2_ = (w * cnt).sum(), (w * sy).sum(), (w * sy2).sum()
        boot[b] = 1 - (w @ sse) / (s2_ - s_ ** 2 / n_)
    se = boot.std(0)
    j_min = int(np.argmax(r2v))
    j_1se = int(np.argmax(r2v >= r2v[j_min] - se[j_min]))
    return {'mu': mu, 'sd': sd, 'ymu': ymu, 'alphas': alphas, 'coefs': coefs, 'r2_valid': r2v, 'se': se,
            'nnz': (np.abs(coefs) > 0).sum(0), 'j_min': j_min, 'j_1se': j_1se, 'feats': FEATS}


def lasso_predict(m, X, which='j_1se'):
    return ((X - m['mu']) / m['sd']) @ m['coefs'][:, m[which]] + m['ymu']


def fit_ngb(Xtr, ytr, Xv, yv, n_estimators, seed):
    base = LGBMRegressor(n_estimators=1, num_leaves=31, max_depth=5, learning_rate=1.0, min_child_samples=200,
                         max_bin=63, n_jobs=int(os.environ.get('LGBM_THREADS', 32)), verbose=-1, random_state=seed)
    m = NGBRegressor(Dist=Normal, Base=base, n_estimators=n_estimators, learning_rate=0.1, minibatch_frac=0.2,
                        verbose=True, verbose_eval=50, random_state=seed) \
        .fit(Xtr, ytr, X_val=Xv, Y_val=yv, early_stopping_rounds=50)
    k = m.best_val_loss_itr + 1  # keep boosting stages up to the best validation iteration
    m.base_models, m.scalings, m.col_idxs = m.base_models[:k], m.scalings[:k], m.col_idxs[:k]
    return m


def ngb_shap(m, X):
    """Exact TreeSHAP of the NGBoost location parameter: sum of per-tree LightGBM contributions."""
    contrib = np.zeros((len(X), X.shape[1] + 1))
    for models, s in zip(m.base_models, m.scalings):
        contrib -= m.learning_rate * s * models[0].predict(X, pred_contrib=True)
    return contrib[:, :-1], contrib[:, -1] + m.init_params[0]


# ----------------------------------------------------------------------------------------------- TraitGym
def auprc(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def traitgym_eval(tg, score_cols, n_boot, seed):
    """AUPRC on fully covered match groups, with match-group bootstrap CI and paired difference vs GPN-V."""
    rows = []
    rng = np.random.default_rng(seed)
    for ds, g in tg.group_by('dataset'):
        groups = g['match_group'].to_numpy()
        ug, gi = np.unique(groups, return_inverse=True)
        y = g['label'].to_numpy()
        S = {c: g[c].to_numpy() for c in score_cols}
        idx_by_group = [np.where(gi == k)[0] for k in range(len(ug))]
        boots = {c: [] for c in score_cols}
        for _ in range(n_boot):
            ii = np.concatenate([idx_by_group[k] for k in rng.integers(0, len(ug), len(ug))])
            for c in score_cols:
                boots[c].append(auprc(y[ii], S[c][ii]))
        ref = np.array(boots['GPN-V (variant llr)'])
        for c in score_cols:
            b = np.array(boots[c])
            rows.append({'dataset': ds[0], 'score': c, 'auprc': auprc(y, S[c]), 'lo': float(np.quantile(b, 0.025)),
                         'hi': float(np.quantile(b, 0.975)), 'delta_vs_gpn_v': float(np.mean(b - ref)),
                         'p_better_than_gpn_v': float(np.mean(b > ref)), 'n': len(y), 'n_pos': int(y.sum())})
    return pl.DataFrame(rows)


def loco_logistic(tg, combos):
    """Leave-one-chromosome-out logistic regression on TraitGym: does a score add information beyond GPN-V?"""
    from sklearn.linear_model import LogisticRegression
    rows = []
    for ds, g in tg.group_by('dataset'):
        y = g['label'].to_numpy()
        ch = g['chrom'].to_numpy()
        for name, cols in combos.items():
            X = g.select(cols).to_numpy()
            oof = np.zeros(len(y))
            for c in np.unique(ch):
                tr, te = ch != c, ch == c
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
                lr = LogisticRegression(C=1.0, max_iter=1000).fit((X[tr] - mu) / sd, y[tr])
                oof[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
            rows.append({'dataset': ds[0], 'model': name, 'auprc_loco': auprc(y, oof), 'n': len(y), 'n_pos': int(y.sum())})
    return pl.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- plots
def plot_lasso_path(out, title, m):
    la = np.log10(m['alphas'])
    coefs, r2v, se, nnz = m['coefs'], m['r2_valid'], m['se'], m['nnz']
    style = {'mean': '-', 'max': (0, (3, 2))}
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 0.9, 0.45], hspace=0.55, wspace=0.28)
    ylim = np.abs(coefs).max() * 1.05
    for k, mod in enumerate(MOD):
        ax = fig.add_subplot(gs[k // 5, k % 5])
        for a_ in AGG:
            sc, st = a_.rsplit('_', 1)
            ax.plot(la, coefs[FEATS.index(f'{mod}_{a_}')], color=SCALE_COLOR[sc], ls=style[st], lw=1.4)
        for j in (m['j_min'], m['j_1se']):
            ax.axvline(la[j], color=INK2, lw=0.8, ls=':')
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_ylim(-ylim, ylim)
        ax.invert_xaxis()
        ax.set_title(mod, fontsize=10, color=INK, loc='left')
        if k % 5 == 0:
            ax.set_ylabel('coefficient (per SD)')
        if k >= 5:
            ax.set_xlabel('log10 λ')
    handles = [Line2D([], [], color=SCALE_COLOR[s], lw=2.2, label=SCALE_LABEL[s]) for s in SCALES] + \
              [Line2D([], [], color=INK2, lw=1.6, ls=style[t], label=f'{t} over window') for t in style]
    fig.legend(handles=handles, loc='upper center', ncol=9, frameon=False, bbox_to_anchor=(0.5, 0.965), fontsize=8.5)
    ax = fig.add_subplot(gs[2, :])
    ax.fill_between(la, r2v - se, r2v + se, color='#b7d3f6', lw=0)
    ax.plot(la, r2v, color=BAR, lw=2)
    for j, lab in ((m['j_min'], 'λ_min'), (m['j_1se'], 'λ_1se')):
        ax.axvline(la[j], color=INK2, lw=0.8, ls=':')
        ax.annotate(f'{lab}\nR²={r2v[j]:.4f}, {nnz[j]} feats', (la[j], r2v[j]), xytext=(4, -28),
                    textcoords='offset points', fontsize=8, color=INK)
    ax.set_ylim(max(0, r2v.min()) - 0.002, r2v.max() * 1.15 + 0.001)
    ax.invert_xaxis()
    ax.set_ylabel('valid R²\n(chr17–19, ±1 SE)')
    ax2 = fig.add_subplot(gs[3, :], sharex=ax)
    ax2.step(la, nnz, where='mid', color=INK2, lw=1.4)
    ax2.set_ylabel('# nonzero')
    ax2.set_xlabel('log10 λ  (← stronger penalty)')
    fig.suptitle(f'Lasso path — {title}', x=0.01, ha='left', fontsize=12, color=INK)
    fig.savefig(f'{out}/lasso_path.png', bbox_inches='tight')
    plt.close(fig)


def plot_grid(out, fname, M, title, cbar, diverging, fmt='{:.3f}'):
    fig, ax = plt.subplots(figsize=(11, 5.4))
    v = np.abs(M).max() or 1
    if diverging:
        im = ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -v, v), aspect='auto')
    else:
        im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=v, aspect='auto')
    ax.grid(False)
    short = {'site': 'site', 'w10': '±10', 'w50': '±50', 'elem': 'elem', 'w1k': '±1k', 'w10k': '±10k', 'w100k': '±100k'}
    ax.set_xticks(range(len(AGG)), [f'{short[a.rsplit("_", 1)[0]]}\n{a.rsplit("_", 1)[1]}' for a in AGG], fontsize=7.5)
    ax.set_yticks(range(len(MOD)), MOD)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] != 0:
                ax.text(j, i, fmt.format(M[i, j]), ha='center', va='center', fontsize=6.5,
                        color='white' if abs(M[i, j]) > 0.6 * v else INK)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label(cbar)
    ax.set_title(title, loc='left', fontsize=10, color=INK)
    fig.savefig(f'{out}/{fname}', bbox_inches='tight')
    plt.close(fig)


def plot_shap_groups(out, title, sv, X):
    """grouped |SHAP|: SHAP values are additive, so a group's SHAP = sum over its features."""
    by_mod = {m: np.abs(sv[:, [FEATS.index(f'{m}_{a}') for a in AGG]].sum(1)).mean() for m in MOD}
    by_scale = {s: np.abs(sv[:, [FEATS.index(f'{m}_{s}_{t}') for m in MOD for t in ('mean', 'max')]].sum(1)).mean() for s in SCALES}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={'wspace': 0.5, 'width_ratios': [1, 1, 1.3]})
    for ax, d, ttl in ((axes[0], by_mod, 'by modality'), (axes[1], by_scale, 'by window scale')):
        keys = sorted(d, key=d.get) if ttl == 'by modality' else SCALES[::-1]
        vals = [d[k] for k in keys]
        ax.barh(range(len(keys)), vals, color=BAR, height=0.7)
        ax.set_yticks(range(len(keys)), [SCALE_LABEL.get(k, k) for k in keys])
        for i, x in enumerate(vals):
            ax.text(x, i, f' {x:.3f}', va='center', fontsize=7.5, color=INK)
        ax.set_xlabel('mean |grouped SHAP| (GPN-Star units)')
        ax.set_title(ttl, loc='left', fontsize=10, color=INK)
        ax.grid(axis='y', visible=False)
        ax.set_xlim(0, max(vals) * 1.25)
    # signed effect direction for top features: SHAP vs feature value (rank correlation)
    ax = axes[2]
    imp = np.abs(sv).mean(0)
    top = np.argsort(-imp)[:20][::-1]
    rng = np.random.default_rng(0)
    for r, j in enumerate(top):
        x = X[:, j]
        q = (np.argsort(np.argsort(x)) / len(x))
        jit = rng.uniform(-0.3, 0.3, len(x))
        ax.scatter(sv[:, j], r + jit, c=q, cmap=DIV, s=2, alpha=0.5, lw=0, rasterized=True)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(range(len(top)), [FEATS[j] for j in top], fontsize=7.5)
    ax.set_xlabel('SHAP value (effect on predicted GPN-Star; negative = more constrained)')
    ax.set_title('top 20 features (color: feature value, blue low → red high)', loc='left', fontsize=10, color=INK)
    ax.grid(axis='y', visible=False)
    fig.suptitle(f'NGBoost SHAP — {title}', x=0.01, ha='left', fontsize=12, color=INK)
    fig.savefig(f'{out}/ngb_shap_summary.png', bbox_inches='tight')
    plt.close(fig)
    return by_mod, by_scale


def plot_dependence(out, title, sv, X, k=8):
    imp = np.abs(sv).mean(0)
    top = np.argsort(-imp)[:k]
    fig, axes = plt.subplots(2, k // 2, figsize=(16, 7), gridspec_kw={'hspace': 0.45, 'wspace': 0.3})
    for ax, j in zip(axes.ravel(), top):
        ax.scatter(X[:, j], sv[:, j], s=2, alpha=0.25, color=BAR, lw=0, rasterized=True)
        bins = np.quantile(X[:, j], np.linspace(0, 1, 21))
        mid = 0.5 * (bins[1:] + bins[:-1])
        which = np.clip(np.searchsorted(bins, X[:, j], 'right') - 1, 0, 19)
        ax.plot(mid, [sv[which == b, j].mean() if (which == b).any() else np.nan for b in range(20)], color=INK, lw=1.6)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(FEATS[j], loc='left', fontsize=9, color=INK)
        ax.set_xlabel('feature, −log10(1 − genome-wide percentile)')
    axes[0, 0].set_ylabel('SHAP')
    axes[1, 0].set_ylabel('SHAP')
    fig.suptitle(f'NGBoost SHAP dependence, top {k} features — {title}', x=0.01, ha='left', fontsize=12, color=INK)
    fig.savefig(f'{out}/ngb_shap_dependence.png', bbox_inches='tight')
    plt.close(fig)


def plot_ablation(out, title, abl):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={'wspace': 0.6})
    for ax, kind in zip(axes, ('cumulative scales', 'single scale (+ site)', 'only this modality')):
        d = abl.filter(pl.col('kind') == kind)
        vals = d['test_r2'].to_numpy()
        names = np.array(d['set'])
        o = np.argsort(vals) if kind == 'only this modality' else np.arange(len(vals))[::-1]
        ax.barh(np.arange(len(vals)), vals[o], color=BAR, height=0.7)
        ax.set_yticks(np.arange(len(vals)), names[o], fontsize=8)
        for i, x in enumerate(vals[o]):
            ax.text(max(x, 0), i, f' {x:.4f}', va='center', fontsize=7.5, color=INK)
        ax.set_xlabel('test R² (OLS, chr20–22)')
        ax.set_title(kind, loc='left', fontsize=10, color=INK)
        ax.grid(axis='y', visible=False)
        ax.set_xlim(min(0, vals.min() * 1.1), vals.max() * 1.3 + 1e-6)
    fig.suptitle(f'Window-scale and modality ablations — {title}', x=0.01, ha='left', fontsize=12, color=INK)
    fig.savefig(f'{out}/ablation.png', bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='y_v')
    ap.add_argument('--train-set', default='all', choices=['all', 'con', 'aligned'])
    ap.add_argument('--n-train', type=int, default=1_000_000)
    ap.add_argument('--n-valid', type=int, default=300_000)
    ap.add_argument('--n-alphas', type=int, default=100)
    ap.add_argument('--n-boot', type=int, default=200)
    ap.add_argument('--n-estimators', type=int, default=1500)
    ap.add_argument('--n-shap', type=int, default=20_000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    name = f'{a.target}_{a.train_set}'
    title = f'GPN-Star {a.target[-1].upper()}, trained on {a.train_set} states'
    out = f'{ROOT}/results/phase1/{name}'
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    log = lambda *s: print(f'[{name} {time.time() - t0:5.0f}s]', *s, flush=True)

    d = load_all(a.target)
    samp = d.filter(pl.col('in_sample') & ~pl.col('is_tg'))
    tf = train_filter(a.train_set)
    D = {'train': samp.filter(pl.col('c').is_in(list(SPLIT['train'])) & tf),
         'valid': samp.filter(pl.col('c').is_in(list(SPLIT['valid'])) & tf),
         'test': samp.filter(pl.col('c').is_in(list(SPLIT['test'])))}
    for k, n in (('train', a.n_train), ('valid', a.n_valid)):
        if D[k].height > n:
            D[k] = D[k].sample(n, seed=a.seed)
    X = {k: encode(v.select(FEATS).to_numpy()) for k, v in D.items()}
    Y = {k: v[a.target].to_numpy().astype(np.float64) for k, v in D.items()}
    log({k: v.height for k, v in D.items()})

    # ---- Lasso
    blocks = D['valid']['c'].to_numpy().astype(np.int64) * 1000 + D['valid']['pos0'].to_numpy() // 1_000_000
    lm = fit_lasso(X['train'].astype(np.float64), Y['train'], X['valid'].astype(np.float64), Y['valid'], blocks,
                   a.n_alphas, a.n_boot, a.seed)
    joblib.dump(lm, f'{out}/lasso.joblib')
    log('lasso done')

    # ---- NGBoost
    ngb = fit_ngb(X['train'], Y['train'], X['valid'], Y['valid'], a.n_estimators, a.seed)
    with open(f'{out}/ngb.pkl', 'wb') as f:
        pickle.dump(ngb, f)
    log('ngb done, kept iters', len(ngb.base_models))

    # ---- GPN-Star recovery on test chromosomes (all states)
    te = D['test']
    pt = {'lasso_1se': lasso_predict(lm, X['test'], 'j_1se'), 'lasso_min': lasso_predict(lm, X['test'], 'j_min')}
    dist = ngb.pred_dist(X['test'])
    pt['ngb'], pt['ngb_sd'] = dist.params['loc'], dist.params['scale']
    te = te.select('chrom', 'pos0', 'state', 'off', 'pri', 'ccre_class', a.target).with_columns(
        *[pl.Series(k, v) for k, v in pt.items()])
    te.write_parquet(f'{out}/pred_test.parquet')
    res = {'name': name, 'target': a.target, 'train_set': a.train_set, 'n': {k: int(len(v)) for k, v in Y.items()},
           'lambda_1se': float(lm['alphas'][lm['j_1se']]), 'nnz_1se': int(lm['nnz'][lm['j_1se']]),
           'nnz_min': int(lm['nnz'][lm['j_min']]), 'valid_r2_lasso_min': float(lm['r2_valid'][lm['j_min']]),
           'ngb_iters': len(ngb.base_models), 'test': {}}
    yt = Y['test']
    for k in ('lasso_min', 'lasso_1se', 'ngb'):
        res['test'][k] = metrics(yt, pt[k])
    # interval calibration of NGBoost
    z = np.abs(yt - pt['ngb']) / pt['ngb_sd']
    res['ngb_coverage_90'] = float(np.mean(z < 1.645))
    strat = []
    for col in ('off', 'state', 'ccre_class'):
        for key, g in te.group_by(col):
            if g.height < 500:
                continue
            for k in ('lasso_1se', 'ngb'):
                mm = metrics(g[a.target].to_numpy(), g[k].to_numpy())
                strat.append({'by': col, 'level': str(key[0]), 'model': k, 'n': g.height,
                              'y_mean': float(g[a.target].mean()), **{q: mm[q] for q in ('r2', 'pearson', 'spearman')}})
    pl.DataFrame(strat).sort(['by', 'level', 'model']).write_csv(f'{out}/test_by_stratum.tsv', separator='\t')
    log('test metrics', json.dumps({k: round(v['r2'], 4) for k, v in res['test'].items()}))

    # ---- interpretability
    m1 = lm['coefs'][:, lm['j_1se']]
    pl.DataFrame({'feature': FEATS, 'coef_1se': m1, 'coef_min': lm['coefs'][:, lm['j_min']]}) \
        .write_csv(f'{out}/lasso_coefficients.tsv', separator='\t')
    plot_lasso_path(out, title, lm)
    plot_grid(out, 'lasso_coef_heatmap_1se.png', m1.reshape(len(MOD), len(AGG)),
              f'Lasso coefficients at λ_1se ({res["nnz_1se"]} nonzero) — {title}',
              'coefficient (per SD)\nnegative = more constrained', diverging=True)
    rng = np.random.default_rng(a.seed)
    si = rng.choice(len(X['test']), min(a.n_shap, len(X['test'])), replace=False)
    sv, base = ngb_shap(ngb, X['test'][si].astype(np.float64))
    assert np.allclose(sv.sum(1) + base, pt['ngb'][si], atol=1e-6)
    np.savez_compressed(f'{out}/ngb_shap_test.npz', shap=sv.astype(np.float32), idx=si, feats=np.array(FEATS))
    plot_grid(out, 'ngb_shap_heatmap.png', np.abs(sv).mean(0).reshape(len(MOD), len(AGG)),
              f'NGBoost mean |SHAP| per feature — {title}', 'mean |SHAP|', diverging=False)
    by_mod, by_scale = plot_shap_groups(out, title, sv, X['test'][si])
    plot_dependence(out, title, sv, X['test'][si])
    res['shap_by_modality'] = {k: float(v) for k, v in by_mod.items()}
    res['shap_by_scale'] = {k: float(v) for k, v in by_scale.items()}
    pl.DataFrame({'feature': FEATS, 'mean_abs_shap': np.abs(sv).mean(0),
                  'shap_value_spearman': [spearmanr(X['test'][si][:, j], sv[:, j])[0] for j in range(len(FEATS))]}) \
        .sort('mean_abs_shap', descending=True).write_csv(f'{out}/ngb_shap_importance.tsv', separator='\t')
    log('interpretability done')

    # ---- window-scale / modality ablation (OLS from the train Gram matrix)
    Zt = (X['train'] - lm['mu']) / lm['sd']
    G, bG = Zt.T @ Zt, Zt.T @ (Y['train'] - lm['ymu'])
    Zte = (X['test'] - lm['mu']) / lm['sd']

    def ols(cols):
        beta = np.linalg.solve(G[np.ix_(cols, cols)], bG[cols])
        return float(r2(yt, Zte[:, cols] @ beta + lm['ymu']))

    cidx = lambda scales, mods=MOD: [FEATS.index(f'{m}_{s}_{t}') for m in mods for s in scales for t in ('mean', 'max')]
    abl = []
    for i in range(1, len(SCALES) + 1):
        abl.append({'kind': 'cumulative scales', 'set': ' + '.join(SCALES[:i]), 'test_r2': ols(cidx(SCALES[:i]))})
    for s in SCALES:
        abl.append({'kind': 'single scale (+ site)', 'set': 'site' if s == 'site' else f'site + {s}',
                    'test_r2': ols(cidx(['site'] if s == 'site' else ['site', s]))})
    for m in MOD:
        abl.append({'kind': 'only this modality', 'set': m, 'test_r2': ols(cidx(SCALES, [m]))})
        abl.append({'kind': 'drop this modality', 'set': m, 'test_r2': ols(cidx(SCALES, [x for x in MOD if x != m]))})
    groups = {'chromatin (ATAC, DNASE, CHIP_TF, CHIP_HISTONE)': ['ATAC', 'DNASE', 'CHIP_TF', 'CHIP_HISTONE'],
              'transcription (SPLICING, RNA_SEQ, POLYA, CAGE, PROCAP)': ['SPLICING', 'RNA_SEQ', 'POLYA', 'CAGE', 'PROCAP'],
              'transcription w/o SPLICING': ['RNA_SEQ', 'POLYA', 'CAGE', 'PROCAP']}
    for g, ms in groups.items():
        abl.append({'kind': 'only this group', 'set': g, 'test_r2': ols(cidx(SCALES, ms))})
    abl.append({'kind': 'all', 'set': 'all 140', 'test_r2': ols(list(range(len(FEATS))))})
    abl = pl.DataFrame(abl)
    abl.write_csv(f'{out}/ablation.tsv', separator='\t')
    plot_ablation(out, title, abl)
    log('ablation done')

    # ---- TraitGym (site-level approximation; fully covered match groups only)
    tgv = pl.read_parquet(f'{ROOT}/data/traitgym/variants.parquet')
    tgs = d.filter(pl.col('is_tg')).select('chrom', 'pos0', 'state', 'off', 'pri', a.target, *FEATS) \
        .with_columns(pl.col('chrom').str.strip_prefix('chr'), (pl.col('pos0') + 1).alias('pos')).drop('pos0')
    tg = tgv.join(tgs, on=['chrom', 'pos'], how='left')
    tg = tg.with_columns(pl.col(FEATS[0]).is_not_null().all().over(['dataset', 'match_group']).alias('group_covered'))
    res['traitgym_coverage'] = {r['dataset']: {'groups_covered': int(r['g']), 'groups': int(r['n'])} for r in
                                tg.group_by('dataset', 'match_group').agg(pl.col('group_covered').first())
                                .group_by('dataset').agg(pl.col('group_covered').sum().alias('g'), pl.len().alias('n')).iter_rows(named=True)}
    tg = tg.filter('group_covered')
    Xg = encode(tg.select(FEATS).to_numpy())
    dist = ngb.pred_dist(Xg)
    tg = tg.with_columns(pl.Series('lasso', lasso_predict(lm, Xg)), pl.Series('ngb', dist.params['loc']),
                         pl.Series('ngb_sd', dist.params['scale']))
    # higher score = predicted more deleterious
    sc = {'GPN-V (variant llr)': -pl.col('gpn_v'), 'GPN-M (variant llr)': -pl.col('gpn_m'),
          'GPN-P (variant llr)': -pl.col('gpn_p'), f'GPN-{a.target[-1].upper()} site mean': -pl.col(a.target),
          'AlphaGenome AVI (phred)': pl.col('avi_phred'), 'Lasso (AG→GPN)': -pl.col('lasso'),
          'NGBoost (AG→GPN)': -pl.col('ngb')}
    tg = tg.with_columns(*[e.alias(k) for k, e in sc.items()])
    rk = lambda c: (pl.col(c).rank() / pl.len()).over('dataset')
    tg = tg.with_columns(((rk('GPN-V (variant llr)') + rk('Lasso (AG→GPN)')) / 2).alias('GPN-V + Lasso (rank avg)'),
                         ((rk('GPN-V (variant llr)') + rk('NGBoost (AG→GPN)')) / 2).alias('GPN-V + NGBoost (rank avg)'))
    score_cols = list(sc) + ['GPN-V + Lasso (rank avg)', 'GPN-V + NGBoost (rank avg)']
    tg.select('dataset', 'chrom', 'pos', 'ref', 'alt', 'label', 'match_group', 'consequence', 'state', 'off', 'pri',
              'ngb_sd', *score_cols).write_parquet(f'{out}/pred_traitgym.parquet')
    tge = traitgym_eval(tg, score_cols, 1000, a.seed)
    tge.write_csv(f'{out}/traitgym_auprc.tsv', separator='\t')
    # stratified by the variant's conservation call (positives + their matched controls share a group; strata by group)
    tg2 = tg.with_columns(pl.when(pl.col('label')).then(pl.col('off')).otherwise(None).max().over(['dataset', 'match_group'])
                          .alias('group_off'))
    strat = []
    for (ds, off), g in tg2.group_by('dataset', 'group_off'):
        if g['label'].sum() < 10:
            continue
        for c in score_cols:
            strat.append({'dataset': ds, 'positive_off_primate_call': off, 'score': c, 'auprc': auprc(g['label'].to_numpy(), g[c].to_numpy()),
                          'n': g.height, 'n_pos': int(g['label'].sum())})
    pl.DataFrame(strat).sort(['dataset', 'positive_off_primate_call', 'score']).write_csv(f'{out}/traitgym_by_state.tsv', separator='\t')
    combos = {'GPN-V': ['GPN-V (variant llr)'], 'Lasso': ['Lasso (AG→GPN)'], 'NGBoost': ['NGBoost (AG→GPN)'],
              'AVI': ['AlphaGenome AVI (phred)'], 'GPN-V + Lasso': ['GPN-V (variant llr)', 'Lasso (AG→GPN)'],
              'GPN-V + NGBoost': ['GPN-V (variant llr)', 'NGBoost (AG→GPN)'],
              'GPN-V + AVI': ['GPN-V (variant llr)', 'AlphaGenome AVI (phred)'],
              'GPN-V + NGBoost + AVI': ['GPN-V (variant llr)', 'NGBoost (AG→GPN)', 'AlphaGenome AVI (phred)']}
    loco_logistic(tg, combos).write_csv(f'{out}/traitgym_loco_logistic.tsv', separator='\t')
    res['traitgym'] = {f'{r["dataset"]}|{r["score"]}': round(r['auprc'], 4) for r in tge.iter_rows(named=True)}
    json.dump(res, open(f'{out}/metrics.json', 'w'), indent=1)
    log('all done')


if __name__ == '__main__':
    main()
