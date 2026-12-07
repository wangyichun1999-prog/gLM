"""Paired head-to-head tests between non-GPN scores (the figures only test each score against GPN-V).
TraitGym: 1,000 match-group bootstraps, P(AUPRC_a > AUPRC_b) on the same resample.
MPRA: per-experiment AUROC differences, wins and paired Wilcoxon p.
Output: results/paper/tables/paired_tests.tsv"""
import os
import numpy as np
import polars as pl
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score as ap

R = os.environ.get('AG_GPN_ROOT', '.') + '/results'
CF = lambda ts: f'NGBoost · {ts} · ≤ ±100 kb · cross-fit'
rows = []

d = pl.read_parquet(f'{R}/crossfit/summary/traitgym_scores.parquet')
pairs = [('AG max modality', CF('con')), ('AVI', CF('con')), (CF('con'), CF('all')), ('AG max modality', 'AVI')]
rng = np.random.default_rng(1)
groups = sorted(list(d.group_by('dataset', 'stratum')) + [((k[0], 'all'), v) for k, v in d.group_by('dataset')], key=lambda x: x[0])
for (ds, st), g in groups:
    y = g['label'].to_numpy()
    _, gi = np.unique(g['match_group'].to_numpy(), return_inverse=True)
    idx = [np.where(gi == k)[0] for k in range(gi.max() + 1)]
    wins = {p: 0 for p in pairs}
    for _ in range(1000):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        for a, b in pairs:
            wins[(a, b)] += ap(y[ii], g[a].to_numpy()[ii]) > ap(y[ii], g[b].to_numpy()[ii])
    for (a, b), w in wins.items():
        rows.append({'benchmark': f'TraitGym {ds}', 'stratum': st, 'a': a, 'b': b, 'stat': 'P(a > b), bootstrap', 'value': w / 1000})

pe = pl.read_csv(f'{R}/mpra/per_experiment.tsv', separator='\t')
for st in ('all sites', 'conserved (con)', 'non-conserved (bac/acc/abs)'):
    w = pe.filter((pl.col('stratum') == st) & pl.col('auroc').is_not_nan()).pivot(on='score', index='experiment', values='auroc')
    for a, b in (('AG max modality', 'NGBoost · con'), ('AVI', 'NGBoost · con'), ('NGBoost · con', 'NGBoost · all'),
                 ('Lasso · con', 'Lasso · all'), ('AG max modality', 'AVI')):
        dd = (w[a] - w[b]).to_numpy()
        rows.append({'benchmark': 'Kircher MPRA', 'stratum': st, 'a': a, 'b': b,
                     'stat': f'wins {int((dd > 0).sum())}/{len(dd)}, Wilcoxon p', 'value': float(wilcoxon(dd).pvalue)})
out = pl.DataFrame(rows)
out.write_csv(f'{R}/paper/tables/paired_tests.tsv', separator='\t')
pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_width_chars(200)
print(out)
