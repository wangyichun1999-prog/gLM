"""Conservation-aware combination on TraitGym: GPN-V and the regulatory score get separate weights in conserved vs
non-conserved variants. The gate is the variant's OWN off-primate state (off == 'con'), known without labels; the
evaluation stratum (positive's state per match group) is only used for scoring, as everywhere else.
Same rows, same LOCO logistic (C = 1, standardized on the training chromosomes) as the low-dimensional models in
summarize_crossfit.py. Three nested designs separate the gate from a plain conservation offset:
  global       : [x]                          one weight per score
  + con offset : [x, is_con]                  adds an intercept shift for conserved variants
  gated slopes : [x, x * is_con]              separate weights per state, no offset (the weight switch alone)
  gated        : [x, is_con, x * is_con]      separate weights and intercept per state
Outputs: results/crossfit/summary/traitgym_gate.tsv (AUPRC + 1,000 match-group bootstraps, P(> global) on the same
resamples) and traitgym_gate_oof.parquet."""
import os
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap

OUT = os.environ.get('AG_GPN_ROOT', '.') + '/results/crossfit/summary'
d = pl.read_parquet(f'{OUT}/traitgym_scores.parquet').with_columns((pl.col('off') == 'con').cast(pl.Float64).alias('is_con'))
INPUTS = {'GPN-V + AG max modality': ['GPN-V', 'AG max modality'], 'GPN-V + AVI + AG max modality': ['GPN-V', 'AVI', 'AG max modality']}
DESIGNS = ('global', '+ con offset', 'gated slopes', 'gated')


def design(g, cols, kind):
    X = g.select(cols).to_numpy()
    c = g['is_con'].to_numpy()[:, None]
    return {'global': X, '+ con offset': np.hstack([X, c]), 'gated slopes': np.hstack([X, X * c]), 'gated': np.hstack([X, c, X * c])}[kind]


oof_rows, coef_rows = [], []
for (ds,), g in d.group_by('dataset'):
    g = g.sort('chrom', 'pos', 'alt')
    y, ch = g['label'].to_numpy(), g['chrom'].to_numpy()
    out = g.select('dataset', 'chrom', 'pos', 'alt', 'label', 'match_group', 'stratum', 'off')
    for name, cols in INPUTS.items():
        for kind in DESIGNS:
            X = design(g, cols, kind)
            oof = np.zeros(len(y))
            for c in np.unique(ch):
                tr, te = ch != c, ch == c
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
                oof[te] = LogisticRegression(max_iter=2000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
            out = out.with_columns(pl.Series(f'{name} · {kind}', oof))
            if kind.startswith('gated'):  # full-data fit, per-state slopes per SD of each score (pooled SD)
                sd = X[:, :len(cols)].std(0)
                m = LogisticRegression(max_iter=2000).fit(X, y)
                w, k = m.coef_[0], len(cols)
                for j, s in enumerate(cols):
                    coef_rows.append({'dataset': ds, 'inputs': name, 'design': kind, 'score': s, 'w_nonconserved_per_sd': w[j] * sd[j],
                                      'w_conserved_per_sd': (w[j] + w[X.shape[1] - k + j]) * sd[j],
                                      'con_offset': w[k] if kind == 'gated' else 0.0})
    oof_rows.append(out)
oof = pl.concat(oof_rows)
oof.write_parquet(f'{OUT}/traitgym_gate_oof.parquet')

rng = np.random.default_rng(0)
rows = []
models = [f'{n} · {k}' for n in INPUTS for k in DESIGNS]
for (ds, st), g in sorted(list(oof.group_by('dataset', 'stratum')) + [((k[0], 'all'), v) for k, v in oof.group_by('dataset')], key=lambda x: x[0]):
    y = g['label'].to_numpy()
    _, gi = np.unique(g['match_group'].to_numpy(), return_inverse=True)
    idx = [np.where(gi == k)[0] for k in range(gi.max() + 1)]
    B = {m: [] for m in models}
    for _ in range(1000):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        for m in models:
            B[m].append(ap(y[ii], g[m].to_numpy()[ii]))
    for m in models:
        b, ref = np.array(B[m]), np.array(B[m.rsplit(' · ', 1)[0] + ' · global'])
        rows.append({'dataset': ds, 'stratum': st, 'inputs': m.rsplit(' · ', 1)[0], 'design': m.rsplit(' · ', 1)[1],
                     'auprc': ap(y, g[m].to_numpy()), 'lo': np.quantile(b, .025), 'hi': np.quantile(b, .975),
                     'p_gt_global': float((b > ref).mean()), 'n': len(y), 'n_pos': int(y.sum())})
tab = pl.DataFrame(rows)
tab.write_csv(f'{OUT}/traitgym_gate.tsv', separator='\t')
pl.DataFrame(coef_rows).write_csv(f'{OUT}/traitgym_gate_coef.tsv', separator='\t')
pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_width_chars(220)
print(tab.with_columns(pl.col('auprc', 'lo', 'hi').round(3)).drop('n'))
print(pl.DataFrame(coef_rows))
