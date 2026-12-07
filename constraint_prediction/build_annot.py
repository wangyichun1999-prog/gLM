"""Gene-annotation covariates (GENCODE v50) for every row of data/sites_v2 (sample + TraitGym sites).

  dist_tss       distance (bp) to the nearest transcript start, any gene type
  dist_tss_pc    same, protein-coding transcripts only
  dist_exon      distance to the nearest exon (0 inside an exon), any gene type
  dist_ss        distance to the nearest exon boundary of a protein-coding transcript (splice-site proxy)
  in_gene_pc     inside a protein-coding gene body
GTF is 1-based inclusive; site pos0 is 0-based, so p = pos0 + 1.
"""
import os
import numpy as np
import polars as pl

ROOT = os.environ.get('AG_GPN_ROOT', '.')
GTF = os.environ.get('EXT_DATA_ROOT', '.') + '/Ensembl_gene/gencode.v50.annotation.gtf.gz'

g = pl.read_csv(GTF, separator='\t', comment_prefix='#', has_header=False, quote_char=None,
                columns=[0, 2, 3, 4, 6, 8], new_columns=['chrom', 'feature', 'start', 'end', 'strand', 'attr'])
g = g.filter(pl.col('feature').is_in(['gene', 'transcript', 'exon'])) \
    .with_columns(pl.col('attr').str.extract(r'gene_type "([^"]+)"').alias('gene_type')).drop('attr')
tx = g.filter(pl.col('feature') == 'transcript').with_columns(
    pl.when(pl.col('strand') == '+').then(pl.col('start')).otherwise(pl.col('end')).alias('tss'))
ex = g.filter(pl.col('feature') == 'exon')
genes_pc = g.filter((pl.col('feature') == 'gene') & (pl.col('gene_type') == 'protein_coding'))


def nearest_point(pts, p):
    pts = np.unique(pts)
    i = np.searchsorted(pts, p)
    left = np.where(i > 0, p - pts[np.clip(i - 1, 0, None)], np.inf)
    right = np.where(i < len(pts), pts[np.clip(i, 0, len(pts) - 1)] - p, np.inf)
    return np.minimum(left, right)


def nearest_interval(starts, ends, p):
    o = np.argsort(starts)
    s, e = starts[o], np.maximum.accumulate(ends[o])
    i = np.searchsorted(s, p, side='right')          # intervals with start <= p are [0, i)
    inside = (i > 0) & (e[np.clip(i - 1, 0, None)] >= p)
    left = np.where(i > 0, p - e[np.clip(i - 1, 0, None)], np.inf)
    right = np.where(i < len(s), s[np.clip(i, 0, len(s) - 1)] - p, np.inf)
    return np.where(inside, 0, np.minimum(left, right))


parts = []
for f in sorted(__import__('glob').glob(f'{ROOT}/data/sites_v2/chr*.parquet')):
    d = pl.read_parquet(f, columns=['chrom', 'pos0'])
    c = d['chrom'][0]
    p = d['pos0'].to_numpy() + 1
    t, tpc = tx.filter(pl.col('chrom') == c), tx.filter((pl.col('chrom') == c) & (pl.col('gene_type') == 'protein_coding'))
    e = ex.filter(pl.col('chrom') == c)
    epc = e.filter(pl.col('gene_type') == 'protein_coding')
    gp = genes_pc.filter(pl.col('chrom') == c)
    out = {
        'dist_tss': nearest_point(t['tss'].to_numpy(), p),
        'dist_tss_pc': nearest_point(tpc['tss'].to_numpy(), p),
        'dist_exon': nearest_interval(e['start'].to_numpy(), e['end'].to_numpy(), p),
        'dist_ss': nearest_point(np.concatenate([epc['start'].to_numpy(), epc['end'].to_numpy()]), p),
        'in_gene_pc': nearest_interval(gp['start'].to_numpy(), gp['end'].to_numpy(), p) == 0,
    }
    parts.append(d.with_columns(*[pl.Series(k, np.where(np.isinf(v), 1e8, v).astype(np.float32) if k != 'in_gene_pc' else v)
                                  for k, v in out.items()]))
    print(c, d.height, flush=True)
a = pl.concat(parts)
a.write_parquet(f'{ROOT}/data/site_annotation.parquet')
print(a.describe())
