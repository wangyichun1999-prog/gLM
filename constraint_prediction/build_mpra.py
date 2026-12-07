"""Kircher et al. 2019 saturation-mutagenesis MPRA (GRCh38 SNVs) with the same inputs as the TraitGym analysis.

Per variant: the MPRA effect (log2 Coefficient, pValue), GPN-Star V llr_calibrated of the exact alt, AlphaGenome AVI,
the 10 Atlas modality values of the exact alt (genome-wide percentile, same grid as build_features), and the 140
site-level features of build_features (site / +-10 / +-50 / elem / +-1k / +-10k / +-100k, mean & max) plus the
conservation state of the site, so the phase-1 / cross-fit models can be applied unchanged.
Source: github.com/kircherlab/MPRA_SaturationMutagenesis data/elements.tsv.gz (Pos is 1-based).
Output: data/mpra_kircher/variants.parquet
"""
import os
import subprocess
import sys
import tempfile

N_PROC = int(os.environ.get('N_PROC', 7))
os.environ.setdefault('POLARS_MAX_THREADS', '16')

import numpy as np
import polars as pl
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(__file__))
import build_features as B

OUT = f'{B.ROOT}/data/mpra_kircher'
ATLAS = os.environ.get('EXT_DATA_ROOT', '.') + '/alphagenome/atlas/extracted/alphagenome_variant_impact_score_snvs.tsv.gz'
GPN_V = B.GPN.format(B.GPN_MODELS['y_v'], '{}')
# one experiment per element (replicates / alternative conditions dropped)
CANONICAL = ['BCL11A', 'F9', 'FOXE1', 'GP1BA', 'HBB', 'HBG1', 'HNF4A', 'IRF4', 'IRF6', 'LDLR', 'MSMB', 'MYCrs11986220',
             'MYCrs6983267', 'PKLR-48h', 'RET', 'SORT1', 'TCF7L2', 'TERT-GBM', 'UC88', 'ZFAND3', 'ZRSh-13']


def load_mpra():
    d = pl.read_csv(f'{OUT}/elements.tsv.gz', separator='\t', null_values='NA', schema_overrides={'Chrom': pl.String})
    return d.filter((pl.col('Release') == 'GRCh38') & pl.col('Alt').is_in(['A', 'C', 'G', 'T'])) \
        .select(('chr' + pl.col('Chrom')).alias('chrom'), pl.col('Pos').alias('pos'), pl.col('Ref').alias('ref'),
                pl.col('Alt').alias('alt'), pl.col('Element').alias('experiment'), pl.col('Coefficient').alias('effect'),
                pl.col('pValue').alias('pvalue'), pl.col('Barcodes').alias('barcodes')) \
        .with_columns(pl.col('experiment').is_in(CANONICAL).alias('canonical'),
                      pl.col('experiment').str.replace(r'(\.2|-flip|-24h|-48h|-GAa|-GBM|-GSc|-HEK|h2)$', '').alias('element'))


def read_ag_alt(chrom):
    fs = [(s, f'{B.AG}/{s}/{chrom}.parquet') for s in B.STATES] + [('pad', f'{B.AG}/pad/{chrom}.parquet')]
    parts = [pl.scan_parquet(f).select(pl.col('pos').cast(pl.Int64), 'alt', *[pl.col(c).cast(pl.Float32) for c in B.RAW])
             .with_columns(pl.lit(s).alias('src')) for s, f in fs if os.path.exists(f)]
    return pl.concat(parts).sort('pos', 'alt').collect()


def run_chrom(args):
    chrom, targets = args          # targets: 0-based positions
    grid = B.percentile_grid()
    d = read_ag_alt(chrom)
    n = d.height // 3
    pos = d['pos'].to_numpy()
    assert d.height % 3 == 0 and (pos[0::3] == pos[2::3]).all(), chrom
    pos = pos[0::3]
    ti = np.searchsorted(pos, targets)
    keep = np.unique(ti[(ti < n) & (pos[np.clip(ti, 0, n - 1)] == targets)])
    cols = {'chrom': np.full(len(keep), chrom), 'pos0': pos[keep], 'src': d['src'].to_numpy()[0::3][keep]}

    pe = B.elements(chrom)
    ps, pend = pe['pstart'].to_numpy(), pe['pend'].to_numpy()
    j = np.searchsorted(ps, pos[keep], side='right') - 1
    ok = (j >= 0) & (pos[keep] < pend[np.clip(j, 0, None)])
    jj = np.clip(j, 0, None)
    cols['ccreid'] = np.where(ok, pe['ccreid'].to_numpy()[jj], None)
    cols['ccre_class'] = np.where(ok, pe['ccre_class'].to_numpy()[jj], None)
    ea = np.where(ok, np.searchsorted(pos, ps[jj], 'left'), keep)
    eb = np.where(ok, np.searchsorted(pos, pend[jj], 'left'), keep + 1)
    bounds = {'elem': (ea, eb)}
    for w, bp in B.WINDOWS.items():
        bounds[w] = (np.searchsorted(pos, pos[keep] - bp, 'left'), np.searchsorted(pos, pos[keep] + bp, 'right'))
    max_len = int(max((b - a).max() for a, b in bounds.values()))

    alts = d['alt'].to_numpy().reshape(n, 3)[keep]
    var = {'chrom': np.repeat(cols['chrom'], 3), 'pos0': np.repeat(pos[keep], 3), 'alt': alts.ravel()}
    for c, m in zip(B.RAW, B.MOD):
        x = B.to_percentile(d[c].to_numpy(), grid[c]).reshape(n, 3)
        var[f'{m}_var'] = x[keep].ravel()
        smean = x.mean(1)
        cols[f'{m}_site_mean'] = smean[keep]
        cols[f'{m}_site_max'] = x.max(1)[keep]
        rs = B.RangeStats(smean, max_len)
        for w, (a, b) in bounds.items():
            cols[f'{m}_{w}_mean'], cols[f'{m}_{w}_max'] = rs(a, b)
        del rs, x
    del d
    return pl.DataFrame(cols), pl.DataFrame(var)


def gpn_v(m):
    parts = []
    for c in m['chrom'].unique().to_list():
        p = m.filter(pl.col('chrom') == c).select('pos').unique()
        parts.append(pl.scan_parquet(GPN_V.format(c)).join(p.lazy(), on='pos')
                     .select(pl.lit(c).alias('chrom'), 'pos', 'ref', 'alt', pl.col('llr_calibrated').alias('gpn_v')).collect())
    return pl.concat(parts)


def avi(m):
    with tempfile.NamedTemporaryFile('w', suffix='.bed', delete=False) as f:
        for c, p in m.select('chrom', 'pos').unique().sort('chrom', 'pos').iter_rows():
            f.write(f'{c}\t{p - 1}\t{p}\n')
        bed = f.name
    out = subprocess.run(['tabix', '-R', bed, ATLAS], capture_output=True, text=True, check=True).stdout
    os.remove(bed)
    return pl.DataFrame([l.split('\t') for l in out.strip().split('\n')], schema=['chrom', 'pos', 'ref', 'alt', 'avi_raw', 'avi_phred'],
                        orient='row').with_columns(pl.col('pos').cast(pl.Int64), pl.col('avi_raw').cast(pl.Float64),
                                                   pl.col('avi_phred').cast(pl.Float64)).unique()


if __name__ == '__main__':
    m = load_mpra()
    jobs = [(c, np.unique(g['pos'].to_numpy() - 1)) for (c,), g in m.group_by('chrom')]
    with get_context('spawn').Pool(min(N_PROC, len(jobs))) as p:
        res = p.map(run_chrom, jobs)
    sites = pl.concat([r[0] for r in res])
    var = pl.concat([r[1] for r in res])
    m = m.with_columns((pl.col('pos') - 1).alias('pos0')) \
        .join(var, on=['chrom', 'pos0', 'alt'], how='left') \
        .join(sites, on=['chrom', 'pos0'], how='left') \
        .join(gpn_v(m), on=['chrom', 'pos', 'ref', 'alt'], how='left') \
        .join(avi(m), on=['chrom', 'pos', 'ref', 'alt'], how='left')
    m.write_parquet(f'{OUT}/variants.parquet')
    pl.Config.set_tbl_rows(40)
    print(m.filter('canonical').group_by('experiment').agg(
        pl.len(), pl.col('src').is_not_null().mean().alias('has_ag'), pl.col('gpn_v').is_not_null().mean().alias('has_gpn'),
        pl.col('avi_raw').is_not_null().mean().alias('has_avi'), pl.col('src').drop_nulls().mode().first().alias('src_mode')).sort('experiment'))
