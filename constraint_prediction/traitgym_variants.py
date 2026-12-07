"""TraitGym (mendelian / complex matched_9) variant table with variant-level baselines.

Adds, per variant (TraitGym pos is 1-based, same as GPN-Star and the Atlas tsv):
  gpn_v / gpn_m / gpn_p : GPN-Star llr_calibrated of the exact alt
  avi_raw / avi_phred   : AlphaGenome Atlas composite AVI score (genome-wide tabix file)
"""
import os
import subprocess
import tempfile

import polars as pl

ROOT = os.environ.get('AG_GPN_ROOT', '.')
GPN = os.environ.get('EXT_DATA_ROOT', '.') + '/GPN_star/official_score/data/{}/llr/llr_chr{}.parquet'
GPN_MODELS = {'gpn_v': 'gpn-star-hg38-v100-200m', 'gpn_m': 'gpn-star-hg38-m447-200m', 'gpn_p': 'gpn-star-hg38-p243-200m'}
ATLAS = os.environ.get('EXT_DATA_ROOT', '.') + '/alphagenome/atlas/extracted/alphagenome_variant_impact_score_snvs.tsv.gz'
SETS = {'mendelian': 'mendelian_traits_matched_9', 'complex': 'complex_traits_matched_9'}

tg = pl.concat([pl.read_parquet(f'{ROOT}/data/traitgym/{d}/test.parquet',
                                columns=['chrom', 'pos', 'ref', 'alt', 'label', 'consequence', 'tss_dist', 'match_group'])
                .with_columns(pl.lit(s).alias('dataset')) for s, d in SETS.items()])

for col, model in GPN_MODELS.items():
    parts = []
    for c in tg['chrom'].unique().to_list():
        p = tg.filter(pl.col('chrom') == c).select('pos').unique()
        parts.append(pl.scan_parquet(GPN.format(model, c)).join(p.lazy(), on='pos')
                     .select(pl.lit(c).alias('chrom'), 'pos', 'ref', 'alt', pl.col('llr_calibrated').alias(col)).collect())
    tg = tg.join(pl.concat(parts), on=['chrom', 'pos', 'ref', 'alt'], how='left')

with tempfile.NamedTemporaryFile('w', suffix='.bed', delete=False) as f:
    for c, p in tg.select('chrom', 'pos').unique().sort('chrom', 'pos').iter_rows():
        f.write(f'chr{c}\t{p - 1}\t{p}\n')
    bed = f.name
out = subprocess.run(['tabix', '-R', bed, ATLAS], capture_output=True, text=True, check=True).stdout
os.remove(bed)
avi = pl.DataFrame([l.split('\t') for l in out.strip().split('\n')], schema=['chrom', 'pos', 'ref', 'alt', 'avi_raw', 'avi_phred'],
                   orient='row').with_columns(pl.col('chrom').str.strip_prefix('chr'), pl.col('pos').cast(pl.Int64),
                                              pl.col('avi_raw').cast(pl.Float64), pl.col('avi_phred').cast(pl.Float64)).unique()
tg = tg.join(avi, on=['chrom', 'pos', 'ref', 'alt'], how='left')
tg.write_parquet(f'{ROOT}/data/traitgym/variants.parquet')
print(tg.group_by('dataset').agg(pl.len(), pl.col('label').sum(), *[pl.col(c).is_not_null().mean().alias(f'has_{c}')
                                 for c in ('gpn_v', 'gpn_m', 'gpn_p', 'avi_raw')]))
