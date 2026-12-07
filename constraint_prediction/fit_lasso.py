"""Phase 0: Lasso of GPN-Star site score on site-level AlphaGenome modality features.

Chromosome split: train chr1-16, valid chr17-19 (lambda selection), test chr20-22. chrX held out.
Outputs (results/phase0/<target>/): lasso path plots, coefficient heatmap, ablations, metrics json/tsv.
"""
import argparse
import json
import os
import time

import numpy as np
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import lasso_path
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = os.environ.get('AG_GPN_ROOT', '.')
MOD = ['SPLICING', 'ATAC', 'CONTACT', 'DNASE', 'CHIP_TF', 'CHIP_HISTONE', 'CAGE', 'PROCAP', 'RNA_SEQ', 'POLYA']
AGG = ['site_mean', 'site_max', 'w5_mean', 'w5_max', 'w25_mean', 'w25_max', 'w100_mean', 'w100_max']
FEATS = [f'{m}_{a}' for m in MOD for a in AGG]
SPLIT = {'train': range(1, 17), 'valid': range(17, 20), 'test': range(20, 23)}

# palette (dataviz reference instance, light mode)
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
BLUE_RAMP = {'site': '#86b6ef', 'w5': '#3987e5', 'w25': '#1c5cab', 'w100': '#0d366b'}  # ordinal: window size
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']
DIV_NEG, DIV_POS, DIV_MID = '#2a78d6', '#e34948', '#f0efec'

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'savefig.dpi': 160})


def load(target, n_train, n_valid, seed):
    d = pl.scan_parquet(f'{ROOT}/data/sites/chr*.parquet').filter(pl.col(target).is_not_nan())
    d = d.with_columns(pl.col('chrom').str.strip_prefix('chr').alias('c')).filter(pl.col('c') != 'X')
    d = d.with_columns(pl.col('c').cast(pl.Int32)).collect()
    out = {}
    for s, r in SPLIT.items():
        x = d.filter(pl.col('c').is_in(list(r)))
        n = {'train': n_train, 'valid': n_valid}.get(s)
        if n and x.height > n:
            x = x.sample(n, seed=seed)
        out[s] = x
    return out


def metrics(y, p):
    return {'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            'pearson': float(pearsonr(y, p)[0]), 'spearman': float(spearmanr(y, p)[0]), 'n': int(len(y))}


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def ols_r2(G, b, ymu, Xev, yev, cols):
    """OLS restricted to cols, solved from the train Gram matrix (X standardized on train)."""
    beta = np.linalg.solve(G[np.ix_(cols, cols)], b[cols])
    return float(r2(yev, Xev[:, cols] @ beta + ymu))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='y_v')
    ap.add_argument('--n-train', type=int, default=1_000_000)
    ap.add_argument('--n-valid', type=int, default=300_000)
    ap.add_argument('--n-alphas', type=int, default=100)
    ap.add_argument('--n-boot', type=int, default=200)
    ap.add_argument('--no-gbm', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = f'{ROOT}/results/phase0/{a.target}'
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    D = load(a.target, a.n_train, a.n_valid, a.seed)
    print({k: v.height for k, v in D.items()}, f'{time.time() - t0:.0f}s', flush=True)

    X = {k: v.select(FEATS).to_numpy().astype(np.float64) for k, v in D.items()}
    Y = {k: v[a.target].to_numpy().astype(np.float64) for k, v in D.items()}
    mu, sd = X['train'].mean(0), X['train'].std(0)
    X = {k: (v - mu) / sd for k, v in X.items()}
    ymu = Y['train'].mean()

    # ---- univariate
    uni = pl.DataFrame({'feature': FEATS,
                        'spearman_train': [spearmanr(X['train'][:, i], Y['train'])[0] for i in range(len(FEATS))]})

    # ---- lasso path on train, select lambda on valid
    alphas, coefs, _ = lasso_path(X['train'], Y['train'] - ymu, n_alphas=a.n_alphas, eps=1e-4, precompute=True)
    Pv = X['valid'] @ coefs + ymu                                   # (n_valid, n_alphas)
    yv = Y['valid']
    r2_valid = np.array([r2(yv, Pv[:, j]) for j in range(len(alphas))])
    # block bootstrap (1 Mb blocks on valid chromosomes) for the 1-SE rule
    blk = (D['valid']['c'].to_numpy().astype(np.int64) * 1000 + D['valid']['pos0'].to_numpy() // 1_000_000)
    _, bi = np.unique(blk, return_inverse=True)
    nb = bi.max() + 1
    sse = np.stack([np.bincount(bi, (yv - Pv[:, j]) ** 2, nb) for j in range(len(alphas))], 1)
    sy, sy2, cnt = np.bincount(bi, yv, nb), np.bincount(bi, yv ** 2, nb), np.bincount(bi, minlength=nb)
    rng = np.random.default_rng(a.seed)
    boot = np.empty((a.n_boot, len(alphas)))
    for b in range(a.n_boot):
        w = np.bincount(rng.integers(0, nb, nb), minlength=nb)
        n_, s_, s2_ = (w * cnt).sum(), (w * sy).sum(), (w * sy2).sum()
        boot[b] = 1 - (w @ sse) / (s2_ - s_ ** 2 / n_)
    se = boot.std(0)
    j_min = int(np.argmax(r2_valid))
    j_1se = int(np.argmax(r2_valid >= r2_valid[j_min] - se[j_min]))  # alphas descending -> first = largest lambda
    nnz = (np.abs(coefs) > 0).sum(0)

    def coef_table(j):
        return pl.DataFrame({'feature': FEATS, 'coef': coefs[:, j]})

    res = {'target': a.target, 'n': {k: int(len(v)) for k, v in Y.items()},
           'lambda_min': float(alphas[j_min]), 'lambda_1se': float(alphas[j_1se]),
           'nnz_min': int(nnz[j_min]), 'nnz_1se': int(nnz[j_1se]),
           'valid_r2_min': float(r2_valid[j_min]), 'valid_r2_1se': float(r2_valid[j_1se]), 'valid_r2_se': float(se[j_min])}
    Pt = X['test'] @ coefs[:, [j_min, j_1se]] + ymu
    res['test_lasso_min'] = metrics(Y['test'], Pt[:, 0])
    res['test_lasso_1se'] = metrics(Y['test'], Pt[:, 1])
    print('lasso done', f'{time.time() - t0:.0f}s', json.dumps(res['test_lasso_1se']), flush=True)

    # ---- ablations (OLS; n >> p so unpenalized is fine). Report on valid and test.
    idx = {f: i for i, f in enumerate(FEATS)}
    all_cols = list(range(len(FEATS)))
    site_cols = [idx[f'{m}_{s}'] for m in MOD for s in ('site_mean', 'site_max')]
    abl = [('all 80', all_cols), ('site only (20)', site_cols)]
    for w in ('w5', 'w25', 'w100'):
        abl.append((f'site + {w} (40)', site_cols + [idx[f'{m}_{w}_{s}'] for m in MOD for s in ('mean', 'max')]))
    G = X['train'].T @ X['train']
    bG = X['train'].T @ (Y['train'] - ymu)
    rows = []
    for name, cols in abl:
        rows.append({'set': name, 'kind': 'feature set', 'valid_r2': ols_r2(G, bG, ymu, X['valid'], yv, cols),
                     'test_r2': ols_r2(G, bG, ymu, X['test'], Y['test'], cols)})
    for m in MOD:
        mc = [idx[f'{m}_{s}'] for s in AGG]
        rest = [c for c in all_cols if c not in mc]
        rows.append({'set': m, 'kind': 'only this modality', 'valid_r2': ols_r2(G, bG, ymu, X['valid'], yv, mc),
                     'test_r2': ols_r2(G, bG, ymu, X['test'], Y['test'], mc)})
        rows.append({'set': m, 'kind': 'drop this modality', 'valid_r2': ols_r2(G, bG, ymu, X['valid'], yv, rest),
                     'test_r2': ols_r2(G, bG, ymu, X['test'], Y['test'], rest)})
    abl_df = pl.DataFrame(rows)
    print('ablation done', f'{time.time() - t0:.0f}s', flush=True)

    # ---- nonlinear reference
    if not a.no_gbm:
        gbm = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=200,
                                            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                            random_state=a.seed).fit(X['train'], Y['train'])
        res['test_gbm'] = metrics(Y['test'], gbm.predict(X['test']))
        res['valid_gbm_r2'] = float(r2(yv, gbm.predict(X['valid'])))
        res['gbm_iters'] = int(gbm.n_iter_)
        print('gbm done', f'{time.time() - t0:.0f}s', json.dumps(res['test_gbm']), flush=True)

    # ---- stratified test performance (lasso 1se)
    te = D['test'].with_columns(pl.Series('pred', Pt[:, 1]), pl.Series('y', Y['test']))
    strat = []
    for col in ('src', 'ccre_class'):
        for key, g in te.group_by(col):
            if g.height < 500:
                continue
            m_ = metrics(g['y'].to_numpy(), g['pred'].to_numpy())
            strat.append({'by': col, 'level': str(key[0]), 'n': g.height, 'y_mean': float(g['y'].mean()),
                          'r2': m_['r2'], 'spearman': m_['spearman']})
    strat = pl.DataFrame(strat).sort(['by', 'y_mean'])

    # ---- write tables
    json.dump(res, open(f'{out}/metrics.json', 'w'), indent=1)
    coef_table(j_1se).join(coef_table(j_min), on='feature', suffix='_min').rename({'coef': 'coef_1se'}) \
        .join(uni, on='feature').write_csv(f'{out}/coefficients.tsv', separator='\t')
    abl_df.write_csv(f'{out}/ablation.tsv', separator='\t')
    strat.write_csv(f'{out}/test_by_stratum.tsv', separator='\t')
    np.savez(f'{out}/path.npz', alphas=alphas, coefs=coefs, r2_valid=r2_valid, se=se, nnz=nnz, feats=np.array(FEATS))

    plot_paths(out, a.target, alphas, coefs, r2_valid, se, nnz, j_min, j_1se)
    plot_heatmap(out, a.target, coefs[:, j_1se], res)
    plot_ablation(out, a.target, abl_df)
    plot_strata(out, a.target, strat)
    print('all done', f'{time.time() - t0:.0f}s', flush=True)


def plot_paths(out, target, alphas, coefs, r2v, se, nnz, j_min, j_1se):
    la = np.log10(alphas)
    style = {'mean': '-', 'max': (0, (3, 2))}
    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 0.9, 0.5], hspace=0.55, wspace=0.28)
    ylim = np.abs(coefs).max() * 1.05
    for k, m in enumerate(MOD):
        ax = fig.add_subplot(gs[k // 5, k % 5])
        for a_ in AGG:
            win, stat = a_.rsplit('_', 1)
            ax.plot(la, coefs[FEATS.index(f'{m}_{a_}')], color=BLUE_RAMP[win], ls=style[stat], lw=1.6)
        for j in (j_min, j_1se):
            ax.axvline(la[j], color=INK2, lw=0.8, ls=':')
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_ylim(-ylim, ylim)
        ax.invert_xaxis()
        ax.set_title(m, fontsize=10, color=INK, loc='left')
        if k % 5 == 0:
            ax.set_ylabel('coefficient (per SD)')
        if k >= 5:
            ax.set_xlabel('log10 λ')
    handles = [Line2D([], [], color=c, lw=2, label=w if w != 'site' else 'site (±0)') for w, c in BLUE_RAMP.items()] + \
              [Line2D([], [], color=INK2, lw=1.6, ls=s, label=f'window {n}') for n, s in style.items()]
    for h in handles[1:4]:
        h.set_label(f'±{h.get_label()[1:]} bp')
    fig.legend(handles=handles, loc='upper center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.965))
    ax = fig.add_subplot(gs[2, :])
    ax.fill_between(la, r2v - se, r2v + se, color=BLUE_RAMP['site'], alpha=0.45, lw=0)
    ax.plot(la, r2v, color=BLUE_RAMP['w5'], lw=2)
    for j, lab in ((j_min, 'λ_min'), (j_1se, 'λ_1se')):
        ax.axvline(la[j], color=INK2, lw=0.8, ls=':')
        ax.annotate(f'{lab}\nR²={r2v[j]:.4f}, {nnz[j]} feats', (la[j], r2v[j]), xytext=(4, -26),
                    textcoords='offset points', fontsize=8, color=INK)
    ax.set_ylim(max(0, r2v.min()) - 0.002, r2v.max() * 1.15 + 0.001)
    ax.invert_xaxis()
    ax.set_ylabel('valid R²\n(chr17–19, ±1 SE)')
    ax2 = fig.add_subplot(gs[3, :], sharex=ax)
    ax2.step(la, nnz, where='mid', color=INK2, lw=1.4)
    ax2.set_ylabel('# nonzero')
    ax2.set_xlabel('log10 λ  (← stronger penalty)')
    fig.suptitle(f'Lasso path — GPN-Star {target[-1].upper()} site score ~ AlphaGenome modality features '
                 f'(train chr1–16)', x=0.01, ha='left', fontsize=12, color=INK)
    fig.savefig(f'{out}/lasso_path.png', bbox_inches='tight')
    plt.close(fig)


def plot_heatmap(out, target, coef, res):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    M = coef.reshape(len(MOD), len(AGG))
    v = np.abs(M).max() or 1
    cmap = LinearSegmentedColormap.from_list('div', [DIV_NEG, DIV_MID, DIV_POS])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -v, v), aspect='auto')
    ax.grid(False)
    ax.set_xticks(range(len(AGG)), [x.replace('_', '\n') for x in AGG])
    ax.set_yticks(range(len(MOD)), MOD)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] != 0:
                ax.text(j, i, f'{M[i, j]:.3f}', ha='center', va='center', fontsize=7,
                        color='white' if abs(M[i, j]) > 0.6 * v else INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label('coefficient at λ_1se (per SD)\nnegative = more constrained')
    ax.set_title(f'Lasso coefficients at λ_1se ({res["nnz_1se"]} nonzero) — GPN-Star {target[-1].upper()}',
                 loc='left', fontsize=10, color=INK)
    fig.savefig(f'{out}/coef_heatmap_1se.png', bbox_inches='tight')
    plt.close(fig)


def plot_ablation(out, target, abl):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={'wspace': 0.55})
    full = abl.filter(pl.col('set') == 'all 80')['test_r2'][0]
    panels = [('feature set', 'test R² (OLS)', lambda d: d['test_r2']),
              ('only this modality', 'test R², this modality alone (8 feats)', lambda d: d['test_r2']),
              ('drop this modality', 'test R² lost when modality removed', lambda d: full - d['test_r2'])]
    for ax, (kind, xl, f) in zip(axes, panels):
        d = abl.filter(pl.col('kind') == kind)
        vals = f(d).to_numpy()
        o = np.argsort(vals) if kind != 'feature set' else np.arange(len(vals))[::-1]
        ax.barh(np.arange(len(vals)), vals[o], color=BLUE_RAMP['w5'], height=0.7)
        ax.set_yticks(np.arange(len(vals)), np.array(d['set'])[o])
        for i, x in enumerate(vals[o]):
            ax.text(x, i, f' {x:.4f}', va='center', fontsize=7.5, color=INK)
        ax.set_xlabel(xl)
        ax.grid(axis='y', visible=False)
        ax.set_xlim(min(0, vals.min() * 1.1), vals.max() * 1.3 + 1e-6)
    fig.suptitle(f'Feature-set and modality ablations — GPN-Star {target[-1].upper()} (test chr20–22)',
                 x=0.01, ha='left', fontsize=11, color=INK)
    fig.savefig(f'{out}/ablation.png', bbox_inches='tight')
    plt.close(fig)


def plot_strata(out, target, strat):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={'wspace': 0.75, 'width_ratios': [1.4, 1]})
    for ax, by in zip(axes, ('src', 'ccre_class')):
        d = strat.filter(pl.col('by') == by)
        y = np.arange(d.height)
        ax.barh(y, d['spearman'], color=BLUE_RAMP['w5'], height=0.7)
        ax.set_yticks(y, [f'{l}  (ȳ={m:+.2f}, n={n // 1000}k)' for l, m, n in zip(d['level'], d['y_mean'], d['n'])])
        ax.axvline(0, color=INK2, lw=0.6)
        ax.grid(axis='y', visible=False)
        ax.set_xlabel('test Spearman(pred, GPN-Star), lasso λ_1se')
        ax.set_title({'src': 'by cCRE conservation state (sorted by mean score)', 'ccre_class': 'by ENCODE cCRE class'}[by],
                     loc='left', fontsize=10, color=INK)
    fig.savefig(f'{out}/test_by_stratum.png', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
