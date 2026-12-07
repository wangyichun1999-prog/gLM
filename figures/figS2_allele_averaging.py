"""redraw final_report/allele_avg.{png,pdf} from allele_avg.tsv (same data) as a 6.5 x 2.4 in two-panel
figure: A = TraitGym AP by set (complex non-conserved, complex conserved, Mendelian), B = MPRA mean within-element AUROC.
One four-entry legend above the panels."""
import os
import sys
import polars as pl
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures'))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = style.OUT / 'final_report'
t = pl.read_csv(OUT / 'allele_avg.tsv', separator='\t').filter(~pl.col('metric').str.starts_with('paired'))
SC = [('AG max, tested allele', style.REF['AlphaGenome'], 'o', True), ('AG max, mean of 3 alleles', style.REF['AlphaGenome'], 'o', False),
      ('GPN-Star V100, tested allele', style.REF['GPN-Star'], 's', True), ('GPN-Star V100, mean of 3 alleles', style.REF['GPN-Star'], 's', False)]
OFF = [-0.27, -0.09, 0.09, 0.27]
fig = plt.figure(figsize=(6.5, 2.4))
gs = fig.add_gridspec(1, 2, width_ratios=[3, 1.1], wspace=0.32, left=0.09, right=0.99, bottom=0.22, top=0.72)
axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
for ax, sets, ticks, ylab in ((axa, ['Complex, non-conserved', 'Complex, conserved', 'Mendelian'], ['Complex\nnon-conserved', 'Complex\nconserved', 'Mendelian'], 'AP'),
                              (axb, ['MPRA, all elements'], ['MPRA\n(18 elements)'], 'Mean AUROC')):
    for i, s in enumerate(sets):
        g = {r['score']: r for r in t.filter(pl.col('set') == s).iter_rows(named=True)}
        for (k, c, m, filled), o in zip(SC, OFF):
            r = g[k]
            ax.errorbar(i + o, r['value'], yerr=[[r['value'] - r['ci_lo']], [r['ci_hi'] - r['value']]], fmt=m, color=c,
                        mfc=c if filled else 'white', mec=c, ms=5, capsize=2, lw=1)
    ax.set_xticks(range(len(sets)), ticks)
    ax.set_xlim(-0.55, len(sets) - 0.45)
    ax.set_ylabel(ylab)
    ax.grid(axis='x', visible=False)
    ax.tick_params(axis='x', length=0)
style.panel_label(axa, 'A', x=-0.11, y=1.02)
style.panel_label(axb, 'B', x=-0.42, y=1.02)
h = [Line2D([], [], marker=m, color=c, mfc=c if f else 'white', ls='none', ms=5, label=k) for k, c, m, f in SC]
fig.legend(handles=h, loc='upper center', ncol=2, bbox_to_anchor=(0.50, 1.0), frameon=False, columnspacing=1.5, handletextpad=0.3)
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'allele_avg.{ext}', dpi=320, bbox_inches='tight', pad_inches=0.03)
