"""allele averaging check + TraitGym coverage numbers.
Reads the midterm data under $MIDTERM_DIR/data.
Definitions replicate the midterm scripts (traitgym_supervised.py, mpra_eval.py):
  TraitGym: match groups whose 140 AG site features are complete (all variants of the group); conserved = the positive's
            cCRE non-primate class is 'con' ; strata complex non-conserved / complex conserved / Mendelian (all).
  MPRA: canonical experiments, label = p < 1e-5 and |log2 effect| >= 0.1, variants with AG, GPN-V and AVI;
        mean within-element AUROC over elements with >= 10 per class.
Scores (higher = more likely functional):
  AG max (allele)      max over 10 modalities of -log10(1 - percentile) of the tested allele (midterm 'AG max modality')
  AG max (position)    the same quantity averaged over the three alternative alleles at the position
  GPN-V (allele)       -GPN-Star V100 LLR of the tested allele
  GPN-V (position)     TraitGym: y_v (midterm constraint target = GPN-Star V100 site score averaged over 3 alts);
                       MPRA: -LLR averaged over the alternative alleles measured at that position
95% CIs: bootstrap over match groups (TraitGym) or elements (MPRA), B = 1000, seed 20261206.
"""
import os
import sys
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures'))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MID = os.environ.get('MIDTERM_DIR', '.')   # midterm project root (data/ inside)
OUT = style.OUT / 'final_report'
OUT.mkdir(exist_ok=True)
MOD = ['SPLICING', 'ATAC', 'CONTACT', 'DNASE', 'CHIP_TF', 'CHIP_HISTONE', 'CAGE', 'PROCAP', 'RNA_SEQ', 'POLYA']
SCALES = ['site', 'w10', 'w50', 'elem', 'w1k', 'w10k', 'w100k']
FEATS = [f'{m}_{s}_{t}' for m in MOD for s in SCALES for t in ('mean', 'max')]
B = 1000
RNG = np.random.default_rng(20261206)


def enc(p):
    return -np.log10(1 - p + 1e-4)


def element_states():
    import os
    ag = os.environ.get('AG_ATLAS_ALL_TRACK', 'alphagenome_atlas/all_track')
    return pl.concat([pl.read_parquet(f'{ag}/{s}/manifest.parquet', columns=['ccreid', 'state'])
                      for s in sorted(os.listdir(ag)) if '2' in s]).unique('ccreid') \
        .with_columns(pl.col('state').str.replace('->', '2').alias('elem_state')).drop('state')


def sites_tg():
    d = pl.scan_parquet(f'{MID}/data/sites_v2/chr*.parquet').filter(pl.col('is_tg') & (pl.col('chrom') != 'chrX') & pl.col('y_v').is_not_nan()) \
        .select('chrom', 'pos0', 'src', 'ccreid', 'y_v', *FEATS).collect()
    d = d.join(element_states(), on='ccreid', how='left')
    d = d.with_columns(pl.when(pl.col('src') == 'pad').then(pl.col('elem_state')).otherwise(pl.col('src')).alias('state'))
    return d.with_columns(pl.col('state').str.split('2').list.get(0).alias('off'),
                          pl.col('chrom').str.strip_prefix('chr'), (pl.col('pos0') + 1).alias('pos'))


def traitgym():
    v = pl.read_parquet(f'{MID}/data/traitgym/variants.parquet')
    s = sites_tg()
    tg = v.join(s.select('chrom', 'pos', 'off', 'y_v', *FEATS), on=['chrom', 'pos'], how='left')
    cov = []
    for ds, g in tg.group_by('dataset'):
        full = g.with_columns(pl.col(FEATS[0]).is_not_null().all().over('match_group').alias('ok'))
        ds = ds[0] if isinstance(ds, tuple) else ds
        cov.append(dict(dataset=ds, groups_total=g['match_group'].n_unique(),
                        groups_complete=full.filter('ok')['match_group'].n_unique(),
                        variants_complete=full.filter('ok').height, positives_complete=int(full.filter('ok')['label'].sum())))
    tg = tg.filter(pl.col(FEATS[0]).is_not_null().all().over(['dataset', 'match_group']))
    tg = tg.with_columns(pl.when(pl.col('label')).then(pl.col('off')).otherwise(None).max().over(['dataset', 'match_group']).alias('pos_off'))
    ag = pl.read_parquet(f'{MID}/data/traitgym/ag_var.parquet')
    ag = ag.with_columns(pl.max_horizontal([pl.col(f'{m}_var') for m in MOD]).map_batches(lambda s: pl.Series(enc(s.to_numpy()))).alias('agmax'))
    agpos = ag.group_by('chrom', 'pos').agg(pl.col('agmax').mean().alias('agmax_pos'), pl.len().alias('n_alt'))
    tg = tg.join(ag.select('chrom', 'pos', 'alt', 'agmax'), on=['chrom', 'pos', 'alt'], how='left') \
        .join(agpos, on=['chrom', 'pos'], how='left')
    tg = tg.with_columns((-pl.col('gpn_v')).alias('gpn_allele'))
    # orient y_v without labels: it must correlate positively with -LLR of the tested allele
    r = np.corrcoef(tg['y_v'].to_numpy(), tg['gpn_allele'].to_numpy())[0, 1]
    tg = tg.with_columns((pl.col('y_v') * np.sign(r)).alias('gpn_pos'))
    print('TraitGym: corr(y_v, -gpn_v) =', round(r, 3), '; alts per position', agpos['n_alt'].value_counts().sort('n_alt').rows())
    return tg, pl.DataFrame(cov).sort('dataset')


def mpra():
    d = pl.read_parquet(f'{MID}/data/mpra_kircher/variants.parquet').filter('canonical')
    d = d.with_columns(((pl.col('pvalue') < 1e-5) & (pl.col('effect').abs() >= 0.1)).alias('label'))
    d = d.filter(pl.col('src').is_not_null() & pl.col('gpn_v').is_not_null() & pl.col('avi_raw').is_not_null())
    d = d.with_columns(pl.max_horizontal([pl.col(f'{m}_var') for m in MOD]).map_batches(lambda s: pl.Series(enc(s.to_numpy()))).alias('agmax'),
                       (-pl.col('gpn_v')).alias('gpn_allele'))
    d = d.with_columns(pl.col('agmax').mean().over('experiment', 'chrom', 'pos').alias('agmax_pos'),
                       pl.col('gpn_allele').mean().over('experiment', 'chrom', 'pos').alias('gpn_pos'),
                       pl.len().over('experiment', 'chrom', 'pos').alias('n_alt'))
    print('MPRA: variants', d.height, 'alts per position', d['n_alt'].value_counts().sort('n_alt').rows())
    return d


SCORES = [('agmax', 'AG max, tested allele'), ('agmax_pos', 'AG max, mean of 3 alleles'),
          ('gpn_allele', 'GPN-Star V100, tested allele'), ('gpn_pos', 'GPN-Star V100, mean of 3 alleles')]


def ap_boot(g, col):
    y, p = g['label'].to_numpy(), g[col].to_numpy()
    est = average_precision_score(y, p)
    groups = g['match_group'].to_numpy()
    ug = np.unique(groups)
    idx = {k: np.flatnonzero(groups == k) for k in ug}
    bs = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in RNG.choice(ug, len(ug))])
        bs.append(average_precision_score(y[ii], p[ii]))
    return est, *np.quantile(bs, [.025, .975])


def mpra_boot(d, col):
    per = []
    for ex, g in d.group_by('experiment'):
        y = g['label'].to_numpy()
        if min(y.sum(), (~y).sum()) >= 10:
            per.append(roc_auc_score(y, g[col].to_numpy()))
    per = np.array(per)
    bs = [per[RNG.integers(0, len(per), len(per))].mean() for _ in range(B)]
    return per.mean(), *np.quantile(bs, [.025, .975]), len(per)


def paired_tg(g, a, b):
    y, pa, pb = g['label'].to_numpy(), g[a].to_numpy(), g[b].to_numpy()
    est = average_precision_score(y, pa) - average_precision_score(y, pb)
    groups = g['match_group'].to_numpy()
    ug = np.unique(groups)
    idx = {k: np.flatnonzero(groups == k) for k in ug}
    bs = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in RNG.choice(ug, len(ug))])
        bs.append(average_precision_score(y[ii], pa[ii]) - average_precision_score(y[ii], pb[ii]))
    return est, *np.quantile(bs, [.025, .975])


def paired_mpra(d, a, b):
    per = []
    for ex, g in d.group_by('experiment'):
        y = g['label'].to_numpy()
        if min(y.sum(), (~y).sum()) >= 10:
            per.append(roc_auc_score(y, g[a].to_numpy()) - roc_auc_score(y, g[b].to_numpy()))
    per = np.array(per)
    bs = [per[RNG.integers(0, len(per), len(per))].mean() for _ in range(B)]
    return per.mean(), *np.quantile(bs, [.025, .975])


def main():
    tg, cov = traitgym()
    cov.write_csv(OUT / 'coverage_traitgym.tsv', separator='\t')
    print(cov)
    rows = []
    sets = [('Complex, non-conserved', tg.filter((pl.col('dataset').str.contains('complex')) & (pl.col('pos_off') != 'con'))),
            ('Complex, conserved', tg.filter((pl.col('dataset').str.contains('complex')) & (pl.col('pos_off') == 'con'))),
            ('Mendelian', tg.filter(pl.col('dataset').str.contains('mendelian')))]
    for name, g in sets:
        for col, lab in SCORES:
            est, lo, hi = ap_boot(g, col)
            rows.append(dict(set=name, score=lab, metric='AP', value=est, ci_lo=lo, ci_hi=hi, n=g.height,
                             n_pos=int(g['label'].sum()), n_units=g['match_group'].n_unique(), unit='match group'))
    for name, g in sets:
        for a, b, lab in (('agmax', 'agmax_pos', 'AG max: tested allele minus mean of 3'), ('gpn_allele', 'gpn_pos', 'GPN-Star V100: tested allele minus mean of 3')):
            est, lo, hi = paired_tg(g, a, b)
            rows.append(dict(set=name, score=lab, metric='paired AP difference', value=est, ci_lo=lo, ci_hi=hi, n=g.height,
                             n_pos=int(g['label'].sum()), n_units=g['match_group'].n_unique(), unit='match group'))
    md = mpra()
    for a, b, lab in (('agmax', 'agmax_pos', 'AG max: tested allele minus mean of 3'), ('gpn_allele', 'gpn_pos', 'GPN-Star V100: tested allele minus mean of 3')):
        est, lo, hi = paired_mpra(md, a, b)
        rows.append(dict(set='MPRA, all elements', score=lab, metric='paired AUROC difference', value=est, ci_lo=lo, ci_hi=hi,
                         n=md.height, n_pos=int(md['label'].sum()), n_units=18, unit='element'))
    for col, lab in SCORES:
        est, lo, hi, ne = mpra_boot(md, col)
        rows.append(dict(set='MPRA, all elements', score=lab, metric='mean within-element AUROC', value=est, ci_lo=lo, ci_hi=hi,
                         n=md.height, n_pos=int(md['label'].sum()), n_units=ne, unit='element'))
    res = pl.DataFrame(rows)
    res.write_csv(OUT / 'allele_avg.tsv', separator='\t')
    with pl.Config(tbl_rows=40, tbl_width_chars=200):
        print(res.with_columns(pl.col('value', 'ci_lo', 'ci_hi').round(3)))
    # figure: final_report_allele_avg_plot.py (request 17 layout) reads allele_avg.tsv


def plot(res):
    sets = res['set'].unique(maintain_order=True).to_list()
    cols = {'AG max, tested allele': (style.REF['AlphaGenome'], 'o', True), 'AG max, mean of 3 alleles': (style.REF['AlphaGenome'], 'o', False),
            'GPN-Star V100, tested allele': (style.REF['GPN-Star'], 's', True), 'GPN-Star V100, mean of 3 alleles': (style.REF['GPN-Star'], 's', False)}
    fig, axes = plt.subplots(len(sets), 1, figsize=(3.2, 5.2), sharex=False)
    for ax, s in zip(axes, sets):
        g = res.filter(pl.col('set') == s)
        for i, r in enumerate(g.iter_rows(named=True)):
            c, m, filled = cols[r['score']]
            ax.errorbar(r['value'], -i, xerr=[[r['value'] - r['ci_lo']], [r['ci_hi'] - r['value']]], fmt=m, color=c,
                        mfc=c if filled else 'white', mec=c, ms=5, capsize=2, lw=1)
        ax.set_yticks([])
        ax.set_ylim(-3.6, 0.6)
        ax.set_xlabel(f'{s}: ' + ('AUROC' if 'MPRA' in s else 'AP'), labelpad=1)
        ax.grid(axis='y', visible=False)
        ax.grid(axis='x', visible=True)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=cols[k][1], color=cols[k][0], mfc=cols[k][0] if cols[k][2] else 'white', ls='none', ms=5, label=k) for k in cols]
    fig.tight_layout(h_pad=0.6, rect=(0, 0.17, 1, 1))
    fig.legend(handles=h, loc='lower center', ncol=1, bbox_to_anchor=(0.5, 0.0), frameon=False)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'allele_avg.{ext}', dpi=320, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)


if __name__ == '__main__':
    main()
