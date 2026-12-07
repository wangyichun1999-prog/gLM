"""Phase 1 site table: percentile-calibrated AlphaGenome modality features at multiple biological scales.

Per chromosome, over every scored site in the ENCODE cCRE registry (+350bp pad):
  * each of the 10 Atlas features is mapped to its genome-wide percentile (mid-rank vs a chr21 reference
    grid, so the ~50% exact zeros of SPLICING / POLYA share one percentile) at the variant level
  * site_mean / site_max over the 3 alts
  * mean / max of site_mean over: +-10bp, +-50bp, the padded cCRE containing the site (elem),
    +-1kb, +-10kb, +-100kb (scored sites only; n_<w> = number of scored sites, an annotation covariate)
  * targets: GPN-Star V/M/P llr_calibrated mean over the 3 alts
Writes a 2% uniform site sample plus every TraitGym (mendelian/complex matched_9) position (is_tg).
"""
import glob
import os
import sys
import time
import zlib

N_PROC = int(os.environ.get('N_PROC', 12))
os.environ.setdefault('POLARS_MAX_THREADS', '16')

import numpy as np
import polars as pl
from multiprocessing import get_context

ROOT = os.environ.get('AG_GPN_ROOT', '.')
AG = os.environ.get('EXT_DATA_ROOT', '.') + '/alphagenome/all_track'
PADEL = os.environ.get('EXT_DATA_ROOT', '.') + '/alphagenome/all_track_pad/padded_elements.parquet'
GPN = os.environ.get('EXT_DATA_ROOT', '.') + '/GPN_star/official_score/data/{}/llr/llr_{}.parquet'
GPN_MODELS = {'y_v': 'gpn-star-hg38-v100-200m', 'y_m': 'gpn-star-hg38-m447-200m', 'y_p': 'gpn-star-hg38-p243-200m'}
TG = [f'{ROOT}/data/traitgym/{s}/test.parquet' for s in ('mendelian_traits_matched_9', 'complex_traits_matched_9')]
OUT = f'{ROOT}/data/sites_v2'
GRID = f'{ROOT}/data/percentile_grid.npz'
SAMPLE_FRAC = float(os.environ.get('SAMPLE_FRAC', 0.02))
WINDOWS = {'w10': 10, 'w50': 50, 'w1k': 1_000, 'w10k': 10_000, 'w100k': 100_000}

RAW = ['MERGED_SPLICING', 'MAX_ABS_ATAC', 'MAX_ABS_CONTACT_MAPS', 'MAX_ABS_DNASE', 'MAX_ABS_CHIP_TF',
       'MAX_ABS_CHIP_HISTONE', 'MAX_ABS_CAGE', 'MAX_ABS_PROCAP', 'MAX_ABS_RNA_SEQ', 'MAX_ABS_POLYADENYLATION']
MOD = ['SPLICING', 'ATAC', 'CONTACT', 'DNASE', 'CHIP_TF', 'CHIP_HISTONE', 'CAGE', 'PROCAP', 'RNA_SEQ', 'POLYA']
STATES = sorted(os.path.basename(d) for d in glob.glob(f'{AG}/*2*'))


def read_ag(chrom):
    fs = [(s, f'{AG}/{s}/{chrom}.parquet') for s in STATES] + [('pad', f'{AG}/pad/{chrom}.parquet')]
    parts = [pl.scan_parquet(f).select(pl.col('pos').cast(pl.Int64), *[pl.col(c).cast(pl.Float32) for c in RAW])
             .with_columns(pl.lit(s).alias('src')) for s, f in fs if os.path.exists(f)]
    return pl.concat(parts).sort('pos').collect()


def percentile_grid():
    if not os.path.exists(GRID):
        d = read_ag('chr21')
        np.savez(GRID, **{c: np.quantile(d[c].to_numpy(), np.linspace(0, 1, 10001)) for c in RAW})
    g = np.load(GRID)
    return {c: g[c] for c in RAW}


def to_percentile(x, grid):
    lo = np.searchsorted(grid, x, 'left')
    hi = np.searchsorted(grid, x, 'right')
    return ((lo + hi) / (2 * len(grid))).astype(np.float32)


class RangeStats:
    """mean / max of v over index ranges [a, b) of a sorted site array (prefix sums + sparse table)."""

    def __init__(self, v, max_len):
        self.cs = np.concatenate([[0.], np.cumsum(v, dtype=np.float64)])
        self.table = [v]
        while 2 ** len(self.table) <= max_len:
            prev, h = self.table[-1], 2 ** (len(self.table) - 1)
            self.table.append(np.maximum(prev, np.concatenate([prev[h:], np.full(h, -np.inf, prev.dtype)])))

    def __call__(self, a, b):
        cnt = b - a
        k = np.floor(np.log2(cnt)).astype(np.int64)
        mx = np.empty(len(a), self.table[0].dtype)
        for lvl in np.unique(k):
            m = k == lvl
            mx[m] = np.maximum(self.table[lvl][a[m]], self.table[lvl][b[m] - 2 ** lvl])
        return ((self.cs[b] - self.cs[a]) / cnt).astype(np.float32), mx


def gpn_site_mean(model, chrom, pos1):
    g = pl.read_parquet(GPN.format(model, chrom), columns=['pos', 'llr_calibrated'])
    gp, gl = g['pos'].to_numpy(), g['llr_calibrated'].to_numpy()
    assert len(gp) % 3 == 0 and (gp[0::3] == gp[2::3]).all(), (model, chrom)
    up, ym = gp[0::3], gl.reshape(-1, 3).mean(1)
    i = np.clip(np.searchsorted(up, pos1), 0, len(up) - 1)
    return np.where(up[i] == pos1, ym[i], np.nan).astype(np.float32)


def elements(chrom):
    pe = pl.read_parquet(PADEL).filter(pl.col('chrom') == chrom).sort('pstart')
    man = pl.concat([pl.read_parquet(f'{AG}/{s}/manifest.parquet', columns=['ccreid', 'ccre_class', 'state']) for s in STATES])
    return pe.join(man.unique('ccreid'), on='ccreid', how='left')


def run_chrom(chrom):
    t0 = time.time()
    out_path = f'{OUT}/{chrom}.parquet'
    if os.path.exists(out_path):
        return chrom, 'exists', 0
    grid = percentile_grid()
    d = read_ag(chrom)
    n = d.height // 3
    pos = d['pos'].to_numpy()
    assert d.height % 3 == 0 and (pos[0::3] == pos[2::3]).all(), chrom
    pos = pos[0::3]

    # output rows: uniform sample + TraitGym positions (0-based)
    tg = pl.concat([pl.read_parquet(f, columns=['chrom', 'pos']) for f in TG]).unique()
    tg = tg.filter(('chr' + pl.col('chrom')) == chrom)['pos'].to_numpy() - 1
    rng = np.random.default_rng(zlib.crc32(chrom.encode()))
    samp = rng.choice(n, size=int(round(n * SAMPLE_FRAC)), replace=False)
    ti = np.searchsorted(pos, tg)
    ti = ti[(ti < n) & (pos[np.clip(ti, 0, n - 1)] == tg)]
    keep = np.union1d(samp, ti)
    cols = {'chrom': np.full(len(keep), chrom), 'pos0': pos[keep], 'src': d['src'].to_numpy()[0::3][keep],
            'in_sample': np.isin(keep, samp), 'is_tg': np.isin(keep, ti)}

    # element (padded cCRE) containing each kept site
    pe = elements(chrom)
    ps, pend = pe['pstart'].to_numpy(), pe['pend'].to_numpy()
    j = np.searchsorted(ps, pos[keep], side='right') - 1
    ok = (j >= 0) & (pos[keep] < pend[np.clip(j, 0, None)])
    jj = np.clip(j, 0, None)
    cols['ccreid'] = np.where(ok, pe['ccreid'].to_numpy()[jj], None)
    cols['ccre_class'] = np.where(ok, pe['ccre_class'].to_numpy()[jj], None)
    ea = np.where(ok, np.searchsorted(pos, ps[jj], 'left'), keep)
    eb = np.where(ok, np.searchsorted(pos, pend[jj], 'left'), keep + 1)

    bounds = {'elem': (ea, eb)}
    for w, bp in WINDOWS.items():
        bounds[w] = (np.searchsorted(pos, pos[keep] - bp, 'left'), np.searchsorted(pos, pos[keep] + bp, 'right'))
    for w, (a, b) in bounds.items():
        cols[f'n_{w}'] = (b - a).astype(np.int32)
    max_len = int(max((b - a).max() for a, b in bounds.values()))

    for c, m in zip(RAW, MOD):
        x = to_percentile(d[c].to_numpy(), grid[c]).reshape(n, 3)
        smean = x.mean(1)
        cols[f'{m}_site_mean'] = smean[keep]
        cols[f'{m}_site_max'] = x.max(1)[keep]
        rs = RangeStats(smean, max_len)
        for w, (a, b) in bounds.items():
            cols[f'{m}_{w}_mean'], cols[f'{m}_{w}_max'] = rs(a, b)
        del rs, x
    del d
    for y, model in GPN_MODELS.items():
        cols[y] = gpn_site_mean(model, chrom, pos[keep] + 1)
    pl.DataFrame(cols).write_parquet(out_path + '.tmp')
    os.replace(out_path + '.tmp', out_path)
    return chrom, n, time.time() - t0


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    percentile_grid()
    chroms = sys.argv[1:] or [f'chr{i}' for i in range(1, 23)] + ['chrX']
    with get_context('spawn').Pool(N_PROC) as p:
        for chrom, n, dt in p.imap_unordered(run_chrom, chroms):
            print(f'{chrom}\tsites={n}\t{dt:.0f}s', flush=True)
