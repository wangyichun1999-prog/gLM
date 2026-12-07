"""Chromosome cross-fitting: leakage-safe out-of-fold predictions for every site and TraitGym variant.

Large-window features (up to +-100kb) are nearly constant across a region, so a flexible model can memorize the
regional GPN-Star level of training sites. Any site or TraitGym variant on a training chromosome then inherits
GPN information through the model. Here every prediction comes from a model that never saw that chromosome.

  folds (autosomes): 0 = 1,5,9,13,17,21  1 = 2,6,10,14,18,22  2 = 3,7,11,15,19  3 = 4,8,12,16,20
  fold k: held out = fold k; valid (lambda / early stopping) = first two chromosomes of fold k+1; train = rest

Also reports the memorization gap: R² on sample sites of *training* chromosomes that were not in the training
subsample, versus R² on the held-out chromosomes.
Outputs: results/crossfit/<target>_<train-set>[_<featset>]/fold<k>/{lasso.joblib, ngb.pkl, oof_sites.parquet, oof_tg.parquet, metrics.json}
"""
import argparse
import json
import os
import pickle
import sys
import time

import joblib
import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(__file__))
import fit_constraint_models as F

FOLDS = {0: [1, 5, 9, 13, 17, 21], 1: [2, 6, 10, 14, 18, 22], 2: [3, 7, 11, 15, 19], 3: [4, 8, 12, 16, 20]}
FEATSETS = {'full': F.SCALES, 'no100k': [s for s in F.SCALES if s != 'w100k'], 'local': ['site', 'w10', 'w50', 'elem'],
            'xl': F.SCALES + ['w300k', 'w1M']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='y_v')
    ap.add_argument('--train-set', default='all', choices=['all', 'con', 'aligned'])
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--featset', default='full', choices=list(FEATSETS))
    ap.add_argument('--n-train', type=int, default=1_000_000)
    ap.add_argument('--n-valid', type=int, default=300_000)
    ap.add_argument('--n-estimators', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    tag = f'{a.target}_{a.train_set}' + ('' if a.featset == 'full' else f'_{a.featset}')
    out = f'{F.ROOT}/results/crossfit/{tag}/fold{a.fold}'
    os.makedirs(out, exist_ok=True)
    feats = [f'{m}_{s}_{t}' for m in F.MOD for s in FEATSETS[a.featset] for t in ('mean', 'max')]
    F.FEATS = feats  # fit_lasso stores feature names from fit_constraint_models.FEATS
    t0 = time.time()
    log = lambda *s: print(f'[{tag} f{a.fold} {time.time() - t0:5.0f}s]', *s, flush=True)

    held = FOLDS[a.fold]
    valid = FOLDS[(a.fold + 1) % 4][:2]
    train = [c for c in range(1, 23) if c not in held and c not in valid]
    d = F.load_all(a.target)
    if a.featset == 'xl':   # +-300kb / +-1Mb windows from build_large_windows.py
        d = d.join(pl.read_parquet(f'{F.ROOT}/data/sites_large/chr*.parquet').drop('n_w300k', 'n_w1M'), on=['chrom', 'pos0'], how='left')
    samp = d.filter(pl.col('in_sample') & ~pl.col('is_tg'))
    tf = F.train_filter(a.train_set)
    tr_all = samp.filter(pl.col('c').is_in(train) & tf).with_row_index('rid')
    tr = tr_all.sample(min(a.n_train, tr_all.height), seed=a.seed)
    va = samp.filter(pl.col('c').is_in(valid) & tf)
    va = va.sample(min(a.n_valid, va.height), seed=a.seed)
    # unseen sites on training chromosomes (any state), for the memorization gap
    unseen = samp.filter(pl.col('c').is_in(train)).join(tr.select('chrom', 'pos0'), on=['chrom', 'pos0'], how='anti')
    unseen = unseen.sample(min(500_000, unseen.height), seed=a.seed)
    ho = samp.filter(pl.col('c').is_in(held))
    X = lambda df: F.encode(df.select(feats).to_numpy())
    Xtr, ytr = X(tr), tr[a.target].to_numpy().astype(np.float64)
    Xva, yva = X(va), va[a.target].to_numpy().astype(np.float64)
    log({'train': tr.height, 'valid': va.height, 'unseen_train_chrom': unseen.height, 'held_out': ho.height, 'n_feats': len(feats)})

    blocks = va['c'].to_numpy().astype(np.int64) * 1000 + va['pos0'].to_numpy() // 1_000_000
    lm = F.fit_lasso(Xtr.astype(np.float64), ytr, Xva.astype(np.float64), yva, blocks, 100, 100, a.seed)
    joblib.dump(lm, f'{out}/lasso.joblib')
    ngb = F.fit_ngb(Xtr, ytr, Xva, yva, a.n_estimators, a.seed)
    with open(f'{out}/ngb.pkl', 'wb') as f:
        pickle.dump(ngb, f)
    log('models done, ngb iters', len(ngb.base_models))

    res = {'tag': tag, 'fold': a.fold, 'held_out': held, 'valid': valid, 'train': train, 'ngb_iters': len(ngb.base_models)}
    for name, df in (('held_out', ho), ('unseen_train_chrom', unseen), ('train_fit', tr.sample(min(300_000, tr.height), seed=1))):
        Xe, ye = X(df), df[a.target].to_numpy().astype(np.float64)
        res[name] = {'lasso': F.metrics(ye, F.lasso_predict(lm, Xe)), 'ngb': F.metrics(ye, ngb.pred_dist(Xe).params['loc'])}
    Xh = X(ho)
    ho.select('chrom', 'pos0', 'state', 'off', 'pri', 'ccre_class', a.target).with_columns(
        pl.Series('lasso', F.lasso_predict(lm, Xh)), pl.Series('ngb', ngb.pred_dist(Xh).params['loc'])) \
        .write_parquet(f'{out}/oof_sites.parquet')
    tg = d.filter(pl.col('is_tg') & pl.col('c').is_in(held))
    Xg = X(tg)
    tg.select('chrom', 'pos0', 'state', 'off', 'pri').with_columns(
        pl.Series('lasso', F.lasso_predict(lm, Xg)), pl.Series('ngb', ngb.pred_dist(Xg).params['loc'])) \
        .write_parquet(f'{out}/oof_tg.parquet')
    json.dump(res, open(f'{out}/metrics.json', 'w'), indent=1)
    log('done', json.dumps({k: round(res[k]['ngb']['r2'], 4) for k in ('train_fit', 'unseen_train_chrom', 'held_out')}))


if __name__ == '__main__':
    main()
