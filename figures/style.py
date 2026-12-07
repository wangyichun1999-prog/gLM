"""Shared figure style for thesis v2 (2026-12-02). Import in every figure script.

Rules (from thesis_requests/00_START.md): no titles/narrative text inside figures; uppercase bold
Helvetica/Arial panel letters; axes, units, legend, minimal labels; descriptive model names (no E ids);
bars/dot plots (no heatmaps); baseline first, then one change per step; fixed colours for external
references (AlphaGenome, ChromBPNet, GPN-Star, phyloP) across the whole thesis; 6.5 in wide;
320 dpi PNG + PDF + SVG (editable text).
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT_DIR = Path(os.environ.get('GLM_ROOT', '.') + '/data/cache/fonts')
for f in FONT_DIR.glob('arial*.ttf'):
    font_manager.fontManager.addfont(str(f))

OUT = Path('deliverables/thesis_v2')
FIG_DIR = OUT / 'figures'
TAB_DIR = OUT / 'tables'
WORK = Path('deliverables/thesis_v2_work')   # not synced: numbers fragments, scratch
WIDTH = 6.5

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#555555', 'axes.labelcolor': '#222222',
    'xtick.color': '#444444', 'ytick.color': '#444444',
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#E6E6E6', 'grid.linewidth': 0.5,
    'axes.axisbelow': True,
    'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.borderaxespad': 0.3,
    'lines.linewidth': 1.4, 'lines.markersize': 4,
    'errorbar.capsize': 1.5,
    'savefig.dpi': 320, 'figure.dpi': 120,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
})

# ---- fixed colours (validated: blue/orange/purple/green pass CVD adjacent separation) ----
REF = {
    'AlphaGenome': '#E07B39',          # orange; AG single modality, AG max modality, AG AVI (use linestyle to separate)
    'ChromBPNet': '#7B4EA3',           # purple
    'GPN-Star': '#2E8B57',             # green (M447 solid; V100 dashed or lighter '#8CC79F')
    'GPN-Star V100': '#8CC79F',
    'phyloP': '#7F7F7F',               # gray
    'Other LM': '#4D4D4D',             # ARSENAL / Evo 2 / NT etc.
}
# our models: stepwise blue ramp, light -> dark = baseline -> more components
STEPS = ['#BDD7EE', '#8DB8E0', '#5A96CC', '#2B6CB0', '#123F73']
OURS = '#2B6CB0'          # single "our model" colour
OURS_ALT = '#8DB8E0'      # second model of a pair (e.g. from-scratch vs continued)
NEUTRAL = '#B0B0B0'

# ---- v4 (request 12, advisor: >= 8 pt at 6.5 in, dark text only, one small palette) ----
import os
V5 = os.environ.get('THESIS_V5') == '1'   # request 14: v4 minus run-to-run bands (implies v4 style)
V4 = os.environ.get('THESIS_V4') == '1' or V5
MIN_FS = 8 if V4 else 0
PANEL_FS = 11 if V4 else 9.5
TEXT_C = '#222222' if V4 else None
if V4:
    FIG_DIR = WORK / ('v5_src' if V5 else 'v4_src')   # make_v4_set.py / make_v5_set.py copy into figures_v4 / figures_v5
    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 9, 'legend.title_fontsize': 9,
        'text.color': '#222222', 'axes.labelcolor': '#222222', 'axes.titlecolor': '#222222',
        'xtick.color': '#222222', 'ytick.color': '#222222', 'axes.edgecolor': '#333333',
        'savefig.dpi': 300,
    })
    # one palette: ours = blue ramp (STEPS/OURS), GPN-Star = green, AlphaGenome = orange,
    # every other external reference and chance = gray/black dashed
    REF.update({'ChromBPNet': '#555555', 'phyloP': '#7F7F7F', 'Other LM': '#4D4D4D'})
    CHANCE = '#333333'
    # safety net: no text below 8 pt (explicit fontsize= in older scripts); layout must still be checked by eye
    import matplotlib.text as _mt
    _orig_set_fs = _mt.Text.set_fontsize
    def _set_fs_floor(self, fontsize):
        _orig_set_fs(self, fontsize)
        if self.get_fontsize() < MIN_FS:
            _orig_set_fs(self, MIN_FS)
    _mt.Text.set_fontsize = _set_fs_floor
else:
    CHANCE = '#888888'


def panel_label(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter.upper(), transform=ax.transAxes, fontsize=PANEL_FS, fontweight='bold',
            va='bottom', ha='left', family='sans-serif', color='black')

def ref_line(ax, y, who, label=None, horizontal=True, ls='--', lw=0.9, text=True, xpos=1.0, ha='right', va='bottom', fs=6.3):
    """Dashed reference line in the fixed colour of an external model, with a small direct label."""
    c = REF[who]
    if horizontal:
        ax.axhline(y, color=c, ls=ls, lw=lw, zorder=1)
        if text:
            ax.text(xpos, y, label or who, color=TEXT_C, fontsize=max(fs, MIN_FS), ha=ha, va=va, transform=ax.get_yaxis_transform())
    else:
        ax.axvline(y, color=c, ls=ls, lw=lw, zorder=1)
        if text:
            ax.text(y, xpos, label or who, color=TEXT_C, fontsize=max(fs, MIN_FS), ha='left', va='top', rotation=90, transform=ax.get_xaxis_transform())

def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(FIG_DIR / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    if V4:   # report final size and every text element below 8 pt / non-dark text colour
        import subprocess, sys as _sys
        subprocess.run([_sys.executable, str(Path(__file__).with_name('check_v4.py')), str(FIG_DIR / f'{name}.svg')])

def fig(height, ncols=1, nrows=1, **kw):
    return plt.subplots(nrows, ncols, figsize=(WIDTH, height), **kw)
