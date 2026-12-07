"""Does the feature normalization matter? Same 10 site-level features (max |effect| over the 3 alts, per modality)
in three encodings, joined on identical sampled sites (v1 and v2 tables share the sampling seed):
  raw         Atlas value                           = expm1(v1 log feature) * scale
  log         log1p(raw / median_positive)          (phase 0)
  percentile  genome-wide percentile (mid-rank)     (phase 1)
Linear fits (OLS, z-scored) on train chr1-16, test chr20-22. Tree models are invariant to monotone transforms,
so only the linear model is compared.
"""
import os
import json

import numpy as np
import polars as pl
from scipy.stats import spearmanr

ROOT = os.environ.get('AG_GPN_ROOT', '.')
MOD = ['SPLICING', 'ATAC', 'CONTACT', 'DNASE', 'CHIP_TF', 'CHIP_HISTONE', 'CAGE', 'PROCAP', 'RNA_SEQ', 'POLYA']
RAW = ['MERGED_SPLICING', 'MAX_ABS_ATAC', 'MAX_ABS_CONTACT_MAPS', 'MAX_ABS_DNASE', 'MAX_ABS_CHIP_TF',
       'MAX_ABS_CHIP_HISTONE', 'MAX_ABS_CAGE', 'MAX_ABS_PROCAP', 'MAX_ABS_RNA_SEQ', 'MAX_ABS_POLYADENYLATION']
scale = json.load(open(f'{ROOT}/data/feature_scales.json'))
F = [f'{m}_site_max' for m in MOD]

v1 = pl.scan_parquet(f'{ROOT}/data/sites/chr*.parquet').select('chrom', 'pos0', 'y_v', *F)
v2 = pl.scan_parquet(f'{ROOT}/data/sites_v2/chr*.parquet').filter('in_sample').select('chrom', 'pos0', *[pl.col(f).alias(f'p_{f}') for f in F])
d = v1.join(v2, on=['chrom', 'pos0']).filter(pl.col('y_v').is_not_nan()) \
    .with_columns(pl.col('chrom').str.strip_prefix('chr').alias('c')).filter(pl.col('c') != 'X') \
    .with_columns(pl.col('c').cast(pl.Int32)).collect()
print('joined sites', d.height)
enc = {'raw': [(np.expm1(pl.col(f)) * scale[r]).alias(f'raw_{f}') for f, r in zip(F, RAW)],
       'log': [pl.col(f).alias(f'log_{f}') for f in F],
       'percentile': [pl.col(f'p_{f}').alias(f'pct_{f}') for f in F],
       'phred_percentile': [(-(1 - pl.col(f'p_{f}') + 1e-4).log10()).alias(f'phred_{f}') for f in F]}
tr = d.filter(pl.col('c') <= 16).sample(1_000_000, seed=0)
te = d.filter(pl.col('c') >= 20)
rows = []
for name, cols in enc.items():
    Xtr, Xte = tr.select(cols).to_numpy().astype(np.float64), te.select(cols).to_numpy().astype(np.float64)
    ytr, yte = tr['y_v'].to_numpy(), te['y_v'].to_numpy()
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Z, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    beta = np.linalg.lstsq(np.c_[np.ones(len(Z)), Z], ytr, rcond=None)[0]
    p = np.c_[np.ones(len(Zte)), Zte] @ beta
    r2 = 1 - ((yte - p) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()
    # robustness: how much of the fit is driven by the top 0.1% of feature values
    skew = float(np.mean([((x - x.mean()) / x.std() > 10).mean() for x in Xtr.T]))
    rows.append({'encoding': name, 'test_r2': float(r2), 'test_spearman': float(spearmanr(yte, p)[0]),
                 'frac_values_beyond_10sd': skew, **{f'coef_{m}': float(b) for m, b in zip(MOD, beta[1:])}})
out = pl.DataFrame(rows)
out.write_csv(f'{ROOT}/results/phase1/normalization_comparison.tsv', separator='\t')
pl.Config.set_tbl_cols(20)
print(out.select('encoding', 'test_r2', 'test_spearman', 'frac_values_beyond_10sd'))
print(out.select('encoding', *[f'coef_{m}' for m in MOD]))
