"""Extra-large window features (+-300kb, +-1Mb) for the rows already in data/sites_v2, same construction as
build_features (mean / max of the per-site 3-alt mean percentile over scored sites in the window).
Output: data/sites_large/chr*.parquet with chrom, pos0, n_w300k, n_w1M and <MOD>_{w300k,w1M}_{mean,max}."""
import os
import sys
import time

N_PROC = int(os.environ.get('N_PROC', 3))
os.environ.setdefault('POLARS_MAX_THREADS', '8')
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import polars as pl
from multiprocessing import get_context

import build_features as B

LARGE = {'w300k': 300_000, 'w1M': 1_000_000}
OUT = f'{B.ROOT}/data/sites_large'


def run_chrom(chrom):
    t0 = time.time()
    out_path = f'{OUT}/{chrom}.parquet'
    if os.path.exists(out_path):
        return chrom, 0
    grid = B.percentile_grid()
    keep_pos = pl.read_parquet(f'{B.OUT}/{chrom}.parquet', columns=['pos0'])['pos0'].to_numpy()
    d = B.read_ag(chrom)
    n = d.height // 3
    pos = d['pos'].to_numpy()[0::3]
    bounds = {w: (np.searchsorted(pos, keep_pos - bp, 'left'), np.searchsorted(pos, keep_pos + bp, 'right')) for w, bp in LARGE.items()}
    cols = {'chrom': np.full(len(keep_pos), chrom), 'pos0': keep_pos}
    for w, (a, b) in bounds.items():
        cols[f'n_{w}'] = (b - a).astype(np.int32)
    max_len = int(max((b - a).max() for a, b in bounds.values()))
    for c, m in zip(B.RAW, B.MOD):
        smean = B.to_percentile(d[c].to_numpy(), grid[c]).reshape(n, 3).mean(1)
        rs = B.RangeStats(smean, max_len)
        for w, (a, b) in bounds.items():
            cols[f'{m}_{w}_mean'], cols[f'{m}_{w}_max'] = rs(a, b)
        del rs
    pl.DataFrame(cols).write_parquet(out_path + '.tmp')
    os.replace(out_path + '.tmp', out_path)
    return chrom, time.time() - t0


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    chroms = sys.argv[1:] or [f'chr{i}' for i in range(1, 23)] + ['chrX']
    with get_context('spawn').Pool(N_PROC) as p:
        for chrom, dt in p.imap_unordered(run_chrom, chroms):
            print(f'{chrom}\t{dt:.0f}s', flush=True)
