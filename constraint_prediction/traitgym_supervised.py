"""Supervised upper bound on TraitGym: how much pathogenicity information do the 140 AlphaGenome site features carry,
alone and on top of GPN-Star / AVI? Leave-one-chromosome-out L2 logistic regression on fully covered match groups
(inner 3-fold chromosome-grouped CV picks C). Reports overall and by conservation stratum of the positive.
Output: results/phase1/traitgym_supervised/{auprc.tsv, auprc_by_stratum.tsv}."""
import os
import sys

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
import fit_constraint_models as F

OUT = f'{F.ROOT}/results/phase1/traitgym_supervised'
os.makedirs(OUT, exist_ok=True)
ANNOT = ['log_dist_tss', 'log_dist_exon', 'log_dist_ss', 'in_gene_pc']

d = F.load_all('y_v').filter('is_tg')
an = pl.read_parquet(f'{F.ROOT}/data/site_annotation.parquet').with_columns(
    *[(pl.col(c) + 1).log10().alias(f'log_{c}') for c in ('dist_tss', 'dist_exon', 'dist_ss')],
    pl.col('in_gene_pc').cast(pl.Float64)).select('chrom', 'pos0', *ANNOT)
d = d.join(an, on=['chrom', 'pos0'], how='left') \
    .with_columns(pl.col('chrom').str.strip_prefix('chr'), (pl.col('pos0') + 1).alias('pos'))
tg = pl.read_parquet(f'{F.ROOT}/data/traitgym/variants.parquet').join(
    d.select('chrom', 'pos', 'off', *F.FEATS, *ANNOT), on=['chrom', 'pos'], how='left')
tg = tg.filter(pl.col(F.FEATS[0]).is_not_null().all().over(['dataset', 'match_group']))
tg = tg.with_columns(pl.when(pl.col('label')).then(pl.col('off')).otherwise(None).max().over(['dataset', 'match_group']).alias('pos_off'),
                     (-pl.col('gpn_v')).alias('neg_gpn_v'), (-pl.col('gpn_m')).alias('neg_gpn_m'))

AG = F.FEATS
SETS = {'GPN-V': ['neg_gpn_v'], 'GPN-M': ['neg_gpn_m'], 'AVI': ['avi_phred'], 'annotation': ANNOT,
        'AG (140)': AG, 'AG + annotation': AG + ANNOT, 'GPN-V + AG': ['neg_gpn_v'] + AG,
        'GPN-V + AVI': ['neg_gpn_v', 'avi_phred'], 'GPN-V + AVI + AG': ['neg_gpn_v', 'avi_phred'] + AG,
        'GPN-M + AVI + AG': ['neg_gpn_m', 'avi_phred'] + AG}
CS = [1e-3, 1e-2, 1e-1, 1]


def prep(X, cols):
    X = X.copy()
    ag = [i for i, c in enumerate(cols) if c in AG]
    if ag:
        X[:, ag] = F.encode(X[:, ag])
    return X


def loco(g, cols):
    y = g['label'].to_numpy()
    ch = g['chrom'].to_numpy()
    X = prep(g.select(cols).to_numpy().astype(np.float64), cols)
    oof = np.zeros(len(y))
    for c in np.unique(ch):
        tr, te = ch != c, ch == c
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        if len(cols) > 2:   # inner chromosome-grouped CV for C
            best, bc = -1, CS[0]
            for C in CS:
                s = []
                for itr, iva in GroupKFold(3).split(Z, y[tr], ch[tr]):
                    lr = LogisticRegression(C=C, max_iter=3000).fit(Z[itr], y[tr][itr])
                    s.append(average_precision_score(y[tr][iva], lr.predict_proba(Z[iva])[:, 1]))
                if np.mean(s) > best:
                    best, bc = np.mean(s), C
        else:
            bc = 1.0
        oof[te] = LogisticRegression(C=bc, max_iter=3000).fit(Z, y[tr]).predict_proba(Zte)[:, 1]
    return oof


rows, srows = [], []
rng = np.random.default_rng(0)
for (ds,), g in tg.group_by('dataset'):
    preds = {name: loco(g, cols) for name, cols in SETS.items()}
    y = g['label'].to_numpy()
    _, gi = np.unique(g['match_group'].to_numpy(), return_inverse=True)
    idx = [np.where(gi == k)[0] for k in range(gi.max() + 1)]
    boots = {k: [] for k in preds}
    for _ in range(1000):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        for k, p in preds.items():
            boots[k].append(average_precision_score(y[ii], p[ii]))
    for k, p in preds.items():
        b = np.array(boots[k])
        rows.append({'dataset': ds, 'model': k, 'auprc': average_precision_score(y, p), 'lo': np.quantile(b, .025),
                     'hi': np.quantile(b, .975), 'p_gt_gpn_v': float((b > np.array(boots['GPN-V'])).mean()),
                     'p_gt_gpn_v_avi': float((b > np.array(boots['GPN-V + AVI'])).mean()), 'n_pos': int(y.sum()), 'n': len(y)})
    strat = np.where(g['pos_off'].to_numpy() == 'con', 'conserved', 'non-conserved')
    for s in ('conserved', 'non-conserved'):
        m = strat == s
        for k, p in preds.items():
            srows.append({'dataset': ds, 'stratum': s, 'model': k, 'auprc': average_precision_score(y[m], p[m]), 'n_pos': int(y[m].sum())})
    print(ds, 'done', flush=True)
out = pl.DataFrame(rows).sort('dataset', 'auprc', descending=[False, True])
out.write_csv(f'{OUT}/auprc.tsv', separator='\t')
pl.DataFrame(srows).sort('dataset', 'stratum', 'auprc', descending=[False, False, True]).write_csv(f'{OUT}/auprc_by_stratum.tsv', separator='\t')
pl.Config.set_tbl_rows(50)
print(out.with_columns(pl.col('auprc', 'lo', 'hi').round(3)))
print(pl.DataFrame(srows).pivot(on='stratum', index=['dataset', 'model'], values='auprc').with_columns(pl.col('conserved', 'non-conserved').round(3)))
