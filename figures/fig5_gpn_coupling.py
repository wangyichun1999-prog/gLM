"""Thesis Fig 7 (Section VI): adding molecular information to GPN-Star (gated-sum panel removed per request 04; A_SERIES etc. kept for reference). Draws from the tables written by
fig7_A_gate.py (A), fig7_B_forgetting.py (B) and fig7_codex_E168_E170.py (C: E166/E167, D: E168-E170). Re-runnable.
Panel D is drawn in the main figure only if at least one E168-E170 run has a 'positive (keep)' verdict in
tables/fig7_codex_E168_E170_status.tsv; otherwise it goes to Supplementary figure figS7_gpn_joint.
"""
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

T = style.TAB_DIR
TASKS = [('traitgym_mendelian_v1', 'AP', 'Mendelian AP'), ('traitgym_complex_v1', 'AP', 'Complex trait AP'),
         ('dart_yoruba_dsqtl_v1', 'r_pos', 'dsQTL r (positives)'), ('dart_african_caqtl_v1', 'r_pos', 'caQTL r (positives)'),
         ('mpra_kircher_v1', 'AUROC_abs_within_element', 'MPRA AUROC (within element)')]
A_SERIES = [  # (score key in fig7A table, legend label, colour, hatch)
    ('GPN-Star M447 (25m)', 'GPN-Star M447 alone', style.REF['GPN-Star']),
    ('Molecular alone: State + Atlas (M)', 'Molecular readout alone (State + Atlas, M)', style.STEPS[1]),
    ('Gated sum: Early state head (seed 0)', 'Gated sum, early DNase-state head (2 seeds)', style.STEPS[2]),
    ('Gated sum: State + Atlas (M)', 'Gated sum, State + Atlas (M)', style.STEPS[3]),
    ('Gated sum: Scratch: state + Atlas + MLM', 'Gated sum, from-scratch model (E149-type)', style.STEPS[4]),
    ('Gated sum: AlphaGenome', 'Gated sum, AlphaGenome term (10 modalities)', style.REF['AlphaGenome']),
]
A_SERIES[4] = ('Gated sum: Scratch: state + Atlas + MLM', 'Gated sum, from-scratch model', style.STEPS[4])
SEED2 = 'Gated sum: Early state head (seed 1)'
POSTHOC = 'Capability check (post hoc, E113)'


def panel_a(fig, gs_row):
    a = pl.read_csv(T / 'fig7A_gated_sum.tsv', separator='\t')
    axes = []
    for j, (bench, metric, ylab) in enumerate(TASKS):
        ax = fig.add_subplot(gs_row[j])
        axes.append(ax)
        sub = a.filter((pl.col('bench') == bench) & (pl.col('metric') == metric) & (pl.col('subset') == 'all'))
        get = {r['score']: r for r in sub.iter_rows(named=True)}
        base = 0.5 if bench.startswith('mpra') else 0.0
        for i, (key, lab, col) in enumerate(A_SERIES):
            if key not in get:
                ax.text(i, base + 0.01 if base else 0.01, 'n/a', ha='center', va='bottom', fontsize=5.8, color='#888888', rotation=90)
                continue
            r = get[key]
            ax.bar(i, r['value'] - base, bottom=base, color=col, width=0.78, edgecolor='none', zorder=2)
            ax.errorbar(i, r['value'], yerr=[[r['value'] - r['ci_lo']], [r['ci_hi'] - r['value']]], fmt='none', ecolor='#333333', elinewidth=0.7, zorder=3)
        if SEED2 in get:
            r = get[SEED2]
            ax.plot(2, r['value'], marker='o', ms=3.2, mfc='white', mec='#333333', mew=0.7, zorder=4, ls='none')
        if POSTHOC in get:
            r = get[POSTHOC]
            ax.plot(5.38, r['value'], marker='D', ms=3.6, mfc='white', mec=style.REF['AlphaGenome'], mew=0.9, zorder=4, ls='none')
        ax.set_xticks([])
        ax.set_xlim(-0.7, len(A_SERIES) - 0.3)
        ax.set_ylabel(ylab, labelpad=1.5)
        if bench.startswith('mpra'):
            ax.set_ylim(0.5, 0.76)
        elif metric == 'r_pos':
            ax.set_ylim(-0.05, 0.75)
            ax.axhline(0, color='#888888', lw=0.5, zorder=1)
        elif bench == 'traitgym_mendelian_v1':
            ax.set_ylim(0, 0.9)
        else:
            ax.set_ylim(0, 0.30)
    style.panel_label(axes[0], 'A', x=-0.55)
    return axes


def legend_a(fig, y):
    h = [Patch(facecolor=c, label=l) for _, l, c in A_SERIES]
    h.append(Line2D([], [], marker='o', ms=3.2, mfc='white', mec='#333333', ls='none', label='second seed'))
    h.append(Line2D([], [], marker='D', ms=3.6, mfc='white', mec=style.REF['AlphaGenome'], ls='none',
                    label='AlphaGenome term, post hoc gate and weight (capability check)'))
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, y), ncol=3, fontsize=6.2, columnspacing=1.0, handletextpad=0.5)


# request 13: no step counts / lr in the figure; one row per recipe, the longer runs' midpoint checkpoint as an open marker
FT_ROW = {'Original objective only, 4k steps': ('original objective', True),
          '+ molecular loss, 4k steps': ('+ molecular loss', False),
          '+ molecular loss, 8k steps': ('+ molecular loss', True),
          '+ site targets, 1 kb, lower lr, 4k': ('+ site targets, 1-kb context', False),
          '+ site targets, 1 kb, lower lr, 8k': ('+ site targets, 1-kb context', True)}
SEED_BAND = '#EDEDED'
MS = 4.6   # marker size (v4: 8-9 pt text)


def panel_b(axes, letter='A'):
    """Fine-tuning forgetting, v4: two dot-plot axes (Mendelian | complex trait) sharing the variant rows;
    x = paired dAP vs original GPN-Star (95% CI). One colour (ours), no legend (benchmark = axis label)."""
    b = pl.read_csv(T / 'fig7B_forgetting.tsv', separator='\t').filter(pl.col('subset') == 'all')
    models = [m for m in b['model'].unique(maintain_order=True).to_list() if m != 'GPN-Star M447 (original)']
    for k, (ax, bench, name) in enumerate(zip(axes, ['traitgym_mendelian_v1', 'traitgym_complex_v1'],
                                              ['\u0394 Mendelian AP', '\u0394 Complex trait AP'])):
        ax.grid(False)
        ax.grid(True, axis='x', color='#E6E6E6', lw=0.5)
        if not style.V5:   # request 14: no run-to-run band in v5
            ax.axvspan(-0.01, 0.01, color=SEED_BAND, zorder=0, lw=0)
        ax.axvline(0, color=style.REF['GPN-Star'], ls='--', lw=1.0, zorder=1)
        g = {r['model']: r for r in b.filter(pl.col('bench') == bench).iter_rows(named=True)}
        rows = list(dict.fromkeys(FT_ROW[m][0] for m in models))
        for m in models:
            r, (row, end) = g[m], FT_ROW[m]
            paired = any(not FT_ROW[x][1] and FT_ROW[x][0] == row for x in models)
            i = rows.index(row) + ((0.17 if end else -0.17) if paired else 0)
            ax.errorbar(r['diff_vs_original'], i, xerr=[[r['diff_vs_original'] - r['diff_ci_lo']], [r['diff_ci_hi'] - r['diff_vs_original']]],
                        fmt='o', ms=MS, color=style.OURS, mec=style.OURS, mfc=style.OURS if end else 'white', elinewidth=0.9, capsize=2, zorder=3)
        if k == 0:
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(rows)
            ax.legend(handles=[Line2D([], [], marker='o', ms=MS, color=style.OURS, mfc='white', ls='none', label='midpoint of training'),
                               Line2D([], [], marker='o', ms=MS, color=style.OURS, ls='none', label='end of training')],
                      loc='upper right', bbox_to_anchor=(-0.03, -0.01), handletextpad=0.3, borderaxespad=0.0, labelspacing=0.3)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis='y', length=0)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(-0.088, 0.016)
        ax.set_xticks([-0.08, -0.06, -0.04, -0.02, 0.0])
        ax.set_xticklabels(['\u22120.08', '', '\u22120.04', '', '0'])
        ax.set_xlabel(name)
    letter_at(axes[0], letter)


def letter_at(ax, letter, fig_x=0.004, y=1.0):
    """Panel letter at a fixed figure x (so letters of stacked rows align), y in axes fraction."""
    pos = ax.get_position()
    style.panel_label(ax, letter, x=(fig_x - pos.x0) / pos.width, y=y)


DELTA_TASKS = [('traitgym_mendelian_v1', 'AP', 'Mend.\nAP', 0.01), ('traitgym_complex_v1', 'AP', 'Complex\nAP', 0.01),
               ('dart_yoruba_dsqtl_v1', 'Pearson r (positives)', 'dsQTL\nr', 0.02), ('dart_african_caqtl_v1', 'Pearson r (positives)', 'caQTL\nr', 0.02),
               ('mpra_kircher_v1', 'mean within-element AUROC', 'MPRA\nAUROC', 0.02)]


def panel_delta(ax, table, runs, letter, ylab=True, subset='all', ylim=(-0.075, 0.09), legend_loc='lower left', yticks=None, letter_x=None):
    """Paired change vs frozen GPN-Star per task (dots + paired 95% CI); gray band = seed fluctuation.
    legend_loc=None: no in-panel legend (use shared_handles for a figure legend)."""
    t = pl.read_csv(T / table, separator='\t').filter((pl.col('score') == 'final LLR') & (pl.col('subset') == subset))
    if 'comparison' in t.columns:
        t = t.filter(pl.col('comparison') == 'vs frozen control')
    if 'step' in t.columns:
        t = t.filter(pl.col('step') == t['step'].max())
    n = len(runs)
    for j, (bench, metric, lab, thr) in enumerate(DELTA_TASKS):
        if not style.V5:
            ax.fill_between([j - 0.42, j + 0.42], -thr, thr, color=SEED_BAND, lw=0, zorder=0)
    ax.axhline(0, color=style.REF['GPN-Star'], ls='--', lw=1.0, zorder=1)
    step = 0.24 if n <= 3 else 0.19
    for k, entry in enumerate(runs):
        run, name, col, mk = entry[:4]
        rep = entry[4] if len(entry) > 4 else None   # replicate run: rows from its own paired table, open marker
        dx = (k - (n - 1) / 2) * step
        for j, (bench, metric, lab, thr) in enumerate(DELTA_TASKS):
            r = replicate_row(rep, run, bench, metric, subset) if rep else None
            if not rep:
                rr = t.filter((pl.col('run') == run) & (pl.col('bench') == bench) & (pl.col('metric') == metric))
                r = rr.row(0, named=True) if rr.height else None
            if r is None:
                continue
            ax.errorbar(j + dx, r['diff'], yerr=[[r['diff'] - r['diff_ci_lo']], [r['diff_ci_hi'] - r['diff']]], fmt=mk, ms=MS,
                        color=col, mec=col, mfc='white' if rep else col, mew=1.0, elinewidth=0.9, capsize=2,
                        label=name if j == 0 else None, zorder=3)
    ax.set_xticks(range(len(DELTA_TASKS)))
    ax.set_xticklabels([d[2] for d in DELTA_TASKS])
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.6, len(DELTA_TASKS) - 0.4)
    ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
        ax.set_yticklabels(['0' if v == 0 else f'{v:g}'.replace('-', '\u2212') for v in yticks])
    if ylab:
        ax.set_ylabel('\u0394 vs frozen GPN-Star', labelpad=2)
    if legend_loc:
        ax.legend(loc=legend_loc, handletextpad=0.3, borderaxespad=0.25, labelspacing=0.3)
    if letter_x is None:
        style.panel_label(ax, letter, x=-0.27 if ylab else -0.06)
    else:
        letter_at(ax, letter, fig_x=letter_x)


def shared_handles():
    """Figure-level legend entries shared by every delta panel: the GPN-Star baseline line and the seed band."""
    h = [Line2D([], [], color=style.REF['GPN-Star'], ls='--', lw=1.0, label='GPN-Star baseline (\u0394 = 0)')]
    if not style.V5:
        h.append(Patch(facecolor=SEED_BAND, edgecolor='none', label='Run-to-run variation'))
    return h


REP_METRIC = {'AP': 'AP', 'Pearson r (positives)': 'r_pos', 'mean within-element AUROC': 'AUROC_within_element_absLLR'}


def replicate_row(table, run, bench, metric, subset):
    """Seed-replicate row (vs frozen control) from the coordinator's table tables/fig7D_E172_seed_replicate.tsv
    (helper/analysis/thesis_v2/e172_replicate.py; paired bootstrap B=1000 with the same resampling units)."""
    p = T / table
    if not p.exists():
        return None
    t = pl.read_csv(p, separator='\t').filter((pl.col('bench') == bench) & (pl.col('stratum') == subset) & (pl.col('vs') == 'frozen')
                                              & (pl.col('run') == run) & (pl.col('metric') == REP_METRIC.get(metric, metric)))
    if t.height == 0:
        return None
    r = t.row(0, named=True)
    return {'diff': r['diff'], 'diff_ci_lo': r['lo'], 'diff_ci_hi': r['hi']}


RUNS_C = [('E166_candidate_fullmsa_frozen', 'Frozen molecular model', style.STEPS[2], 'o'),
          ('E167_candidate_fullmsa_joint', 'Joint training', style.STEPS[4], 's')]
RUNS_D = [('E168_reliable_candidate', 'Anchor candidate', style.STEPS[2], 'o'),
          ('E169_reliable_internal', '+ molecular tokens', style.STEPS[3], 's'),
          ('E172', '+ molecular tokens (repeat)', style.STEPS[3], 's', 'fig7D_E172_seed_replicate.tsv'),
          ('E170_reliable_lora', '+ rank-8 LoRA', style.STEPS[4], '^')]


def d_positive():
    p = T / 'fig7_codex_E168_E170_status.tsv'
    if not p.exists() or not (T / 'fig7D_E168_E170_paired.tsv').exists():
        return None
    s = pl.read_csv(p, separator='\t')
    vcol = [c for c in s.columns if 'verdict' in c.lower()][0]
    return any(str(v).lower().startswith('positive') for v in s[vcol].to_list())


def main():
    """v4 (request 12): two rows. A (top) = fine-tuning forgetting, two axes (Mendelian | complex trait);
    B = frozen-GPN candidate coupling; C = anchors / tokens / replicate / LoRA. One shared figure legend for the
    baseline line and seed band; B and C keep their own (different) run legends."""
    fig = plt.figure(figsize=(style.WIDTH, 5.4))
    top = fig.add_gridspec(1, 2, left=0.40, right=0.975, top=0.965, bottom=0.68, wspace=0.10)
    axa = [fig.add_subplot(top[0, 0])]
    axa.append(fig.add_subplot(top[0, 1], sharey=axa[0]))
    panel_b(axa, 'A')
    bot = fig.add_gridspec(1, 2, left=0.105, right=0.975, top=0.525, bottom=0.115, wspace=0.07)
    yl, yt = (-0.092, 0.095), [-0.08, -0.04, 0.0, 0.04, 0.08]
    axb = fig.add_subplot(bot[0, 0])
    panel_delta(axb, 'fig7C_E166_E167_paired.tsv', RUNS_C, 'B', legend_loc='upper left', ylim=yl, yticks=yt, letter_x=0.004)
    axc = fig.add_subplot(bot[0, 1], sharey=axb)
    panel_delta(axc, 'fig7D_E168_E170_paired.tsv', RUNS_D, 'C', ylab=False, ylim=yl, yticks=yt, letter_x=axc.get_position().x0 - 0.035)
    plt.setp(axc.get_yticklabels(), visible=False)
    axc.tick_params(axis='y', length=0)
    fig.legend(handles=shared_handles(), loc='lower center', bbox_to_anchor=(0.54, -0.005), ncol=2, handlelength=2.0, columnspacing=2.0)
    style.save(fig, 'fig7_gpn_molecular')


if __name__ == '__main__':
    main()
