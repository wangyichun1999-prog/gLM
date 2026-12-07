"""EDA figure for the midterm part.
A: constraint target y_v (GPN-Star V100 site score averaged over the 3 alternative alleles; more negative = more constrained)
   by the cCRE's non-primate conservation class, on the midterm held-out nucleotides (test chromosomes 20-22).
B: Spearman correlation of the 140 AlphaGenome features (10 modalities x 7 windows x mean/max) on 50,000 random held-out
   nucleotides, ordered by modality then window.
Reads the midterm data under $MIDTERM_DIR/data. Outputs final_report/eda.{png,pdf}, eda_numbers.tsv.
"""
import os
import sys
import numpy as np
import polars as pl
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures'))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MID = os.environ.get('MIDTERM_DIR', '.')   # midterm project root (data/ inside)
OUT = style.OUT / 'final_report'
OUT.mkdir(exist_ok=True)
MOD = ['SPLICING', 'ATAC', 'CONTACT', 'DNASE', 'CHIP_TF', 'CHIP_HISTONE', 'CAGE', 'PROCAP', 'RNA_SEQ', 'POLYA']
MOD_LAB = ['Splicing', 'ATAC', 'Contact', 'DNase', 'TF ChIP', 'Histone', 'CAGE', 'PRO-cap', 'RNA-seq', 'PolyA']
SCALES = ['site', 'w10', 'w50', 'elem', 'w1k', 'w10k', 'w100k']
FEATS = [f'{m}_{s}_{t}' for m in MOD for s in SCALES for t in ('mean', 'max')]
CLASS = [('con', 'Conserved'), ('bac', 'Background'), ('acc', 'Accelerated'), ('abs', 'Low coverage')]
SHORT = {'Conserved': 'Cons.', 'Background': 'Backgr.', 'Accelerated': 'Accel.', 'Low coverage': 'Low cov.'}


def element_states():
    ag = os.environ.get('AG_ATLAS_ALL_TRACK', 'alphagenome_atlas/all_track')
    return pl.concat([pl.read_parquet(f'{ag}/{s}/manifest.parquet', columns=['ccreid', 'state'])
                      for s in sorted(os.listdir(ag)) if '2' in s]).unique('ccreid') \
        .with_columns(pl.col('state').str.replace('->', '2').alias('elem_state')).drop('state')


def load():
    d = pl.concat([pl.read_parquet(f'{MID}/data/sites_v2/chr{c}.parquet', columns=['src', 'ccreid', 'is_tg', 'y_v', *FEATS])
                   for c in (20, 21, 22)])
    d = d.filter(pl.col('y_v').is_not_nan() & ~pl.col('is_tg'))
    d = d.join(element_states(), on='ccreid', how='left')
    d = d.with_columns(pl.when(pl.col('src') == 'pad').then(pl.col('elem_state')).otherwise(pl.col('src')).alias('state'))
    return d.with_columns(pl.col('state').str.split('2').list.get(0).alias('off'))


def main():
    d = load()
    rows = []
    fig = plt.figure(figsize=(6.3, 2.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.42, left=0.10, right=0.90, bottom=0.20, top=0.95)
    ax = fig.add_subplot(gs[0, 0])
    data, labs = [], []
    for k, lab in CLASS:
        v = d.filter(pl.col('off') == k)['y_v'].to_numpy()
        data.append(v)
        labs.append(f'{SHORT[lab]}\n{len(v):,}')
        rows.append(dict(quantity='median target (y_v)', group=lab, value=float(np.median(v)), n=len(v)))
    lo, hi = np.quantile(np.concatenate(data), [0.005, 0.995])
    parts = ax.violinplot([np.clip(v, lo, hi) for v in data], showextrema=False, widths=0.8)
    for b in parts['bodies']:
        b.set_facecolor(style.OURS)
        b.set_alpha(0.55)
        b.set_edgecolor('none')
    ax.boxplot(data, widths=0.18, showfliers=False, medianprops=dict(color='black', lw=1.0),
               boxprops=dict(lw=0.7), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    ax.set_xticks(range(1, len(labs) + 1), labs, fontsize=8)
    ax.set_ylim(lo, hi)
    ax.set_ylabel('GPN-Star V100 score\n(mean of 3 alleles)')
    ax.grid(axis='x', visible=False)
    style.panel_label(ax, 'A', x=-0.30, y=1.0)

    rng = np.random.default_rng(20261206)
    idx = rng.choice(d.height, size=min(50_000, d.height), replace=False)
    X = d[idx].select(FEATS).to_numpy().astype(np.float64)
    R = np.corrcoef(np.apply_along_axis(rankdata, 0, X), rowvar=False)
    axb = fig.add_subplot(gs[0, 1])
    im = axb.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
    per = len(SCALES) * 2
    for i in range(1, len(MOD)):
        axb.axhline(i * per - 0.5, color='black', lw=0.4)
        axb.axvline(i * per - 0.5, color='black', lw=0.4)
    centers = [i * per + per / 2 - 0.5 for i in range(len(MOD))]
    axb.set_yticks(centers, MOD_LAB, fontsize=8)
    axb.set_xticks([])
    axb.tick_params(length=0)
    axb.grid(False)
    for s in axb.spines.values():
        s.set_visible(False)
    style.panel_label(axb, 'B', x=-0.52, y=1.0)
    cax = axb.inset_axes([1.05, 0.0, 0.05, 1.0])
    cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.set_label('Spearman ρ', fontsize=9)
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_linewidth(0.5)

    mod_of = np.array([f.split('_')[0] if not f.startswith('CHIP') and not f.startswith('RNA') else '_'.join(f.split('_')[:2]) for f in FEATS])
    win_of = np.array([f.split('_')[-2] for f in FEATS])
    A = np.abs(R)
    iu = np.triu_indices(len(FEATS), 1)
    same_mod = mod_of[iu[0]] == mod_of[iu[1]]
    same_win = win_of[iu[0]] == win_of[iu[1]]
    a = A[iu]
    for name, m in [('mean |rho|, same modality (any window)', same_mod), ('mean |rho|, different modalities', ~same_mod),
                    ('mean |rho|, same window, different modalities', same_win & ~same_mod),
                    ('mean |rho|, same modality, different windows', same_mod & ~same_win)]:
        rows.append(dict(quantity=name, group='140 AG features', value=float(a[m].mean()), n=int(m.sum())))
    for w in SCALES:
        m = (win_of[iu[0]] == w) & (win_of[iu[1]] == w) & ~same_mod
        rows.append(dict(quantity='mean |rho|, same window, different modalities', group=w, value=float(a[m].mean()), n=int(m.sum())))
    rows.append(dict(quantity='nucleotides in correlation sample', group='held-out chr20-22', value=float(len(idx)), n=d.height))
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'eda.{ext}', dpi=320, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    t = pl.DataFrame(rows)
    t.write_csv(OUT / 'eda_numbers.tsv', separator='\t')
    with pl.Config(tbl_rows=30, tbl_width_chars=160):
        print(t)


if __name__ == '__main__':
    main()
