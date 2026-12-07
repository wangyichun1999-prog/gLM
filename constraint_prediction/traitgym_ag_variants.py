"""Exact-alt AlphaGenome Atlas modality values at TraitGym variants, on the same genome-wide percentile grid as
build_features / build_mpra, so the unsupervised 'AG max modality' and per-modality scores match the MPRA analysis.
TraitGym pos is 1-based without chr prefix; AG parquet pos is 0-based with chr prefix.
Output: data/traitgym/ag_var.parquet (chrom, pos, alt, {MOD}_var percentiles)
"""
import os
import sys

N_PROC = int(os.environ.get('N_PROC', 7))
os.environ.setdefault('POLARS_MAX_THREADS', '16')

import numpy as np
import polars as pl
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(__file__))
import build_features as B
import build_mpra as M


def run_chrom(args):
    chrom, targets = args          # targets: 0-based positions
    grid = B.percentile_grid()
    d = M.read_ag_alt(f'chr{chrom}')
    n = d.height // 3
    pos = d['pos'].to_numpy()
    assert d.height % 3 == 0 and (pos[0::3] == pos[2::3]).all(), chrom
    pos = pos[0::3]
    ti = np.searchsorted(pos, targets)
    keep = np.unique(ti[(ti < n) & (pos[np.clip(ti, 0, n - 1)] == targets)])
    out = {'chrom': np.full(3 * len(keep), chrom), 'pos': np.repeat(pos[keep] + 1, 3),
           'alt': d['alt'].to_numpy().reshape(n, 3)[keep].ravel()}
    for c, m in zip(B.RAW, B.MOD):
        out[f'{m}_var'] = B.to_percentile(d[c].to_numpy(), grid[c]).reshape(n, 3)[keep].ravel()
    return pl.DataFrame(out)


if __name__ == '__main__':
    tg = pl.read_parquet(f'{B.ROOT}/data/traitgym/variants.parquet', columns=['chrom', 'pos'])
    jobs = [(c, np.unique(g['pos'].to_numpy() - 1)) for (c,), g in tg.group_by('chrom')]
    with get_context('spawn').Pool(min(N_PROC, len(jobs))) as p:
        res = pl.concat(p.map(run_chrom, jobs))
    res.write_parquet(f'{B.ROOT}/data/traitgym/ag_var.parquet')
    print(res.height, 'variant rows at', res.select('chrom', 'pos').n_unique(), 'sites')
