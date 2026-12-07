"""Thesis Figure 2 (v3 numbering; v2 stem fig1_overview): schematic of the molecular sequence model (A), its variant
readouts (B) and the ways it was combined with evolutionary information (C). Pure drawing; reads no data.

v4 (request 12): all text >= 8 pt at 6.5 in, dark text only, white boxes (no fills/shading), our model blue, GPN-Star green,
AlphaGenome orange; fewer words per box (details are in the caption). The v3 drawing is preserved in git history.

Architecture facts are taken from code/configs (details in the Fig. 2 caption / Methods):
  src/glm/model/conditioned.py (CondLM: embed -> 8 CondLayer -> LMHead / MolHead / Atlas head)
  src/glm/model/molhead.py (pooled state head; 4 x 1,321 binary state logits + 1,011 TF logits)
  src/glm/model/candidate_molecular.py (four-candidate energy coupling to frozen GPN-Star M447 200m)
  src/glm/eval/unified_eval.py, unified_rule.py, sequence_channels.py (readouts M, A, cell channel, MLM LLR)
  helper/analysis/ss_arms_compare.py (M+A)
Run: cd ~/work/gLM && THESIS_V4=1 helper/env/in_env.sh python helper/analysis/thesis_v2/fig1_overview.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402  (sets rcParams, fonts, output paths)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Rectangle  # noqa: E402

plt.rcParams.update({'axes.grid': False})

W, H = style.WIDTH - 0.06, 4.62      # saved with 0.03-in padding on each side -> 6.50 in
BLUE = style.STEPS[3]                 # our model
GREEN = style.REF['GPN-Star']
ORANGE = style.REF['AlphaGenome']
INK, INK2 = '#222222', '#444444'      # dark text only
LINE = '#555555'                      # arrows
FT, FB = 9, 8                         # box titles, body

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect('equal')
ax.axis('off')
fig.canvas.draw()
R = fig.canvas.get_renderer()
BOXES = []


def box(x0, y0, x1, y1, ec=BLUE, lw=1.0):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.04', fc='white',
                                ec=ec, lw=lw, zorder=2))
    BOXES.append((x0, y0, x1, y1))


def txt(x, y, s, fs=FB, c=INK, ha='center', va='center', w='normal'):
    return ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w, zorder=5, linespacing=1.15)


def arrow(p0, p1, cs='arc3', c=LINE):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=7, color=c, lw=0.9, shrinkA=0, shrinkB=0,
                                 connectionstyle=cs, zorder=4))


def letter(x, y, s):
    ax.text(x, y, s, fontsize=style.PANEL_FS, fontweight='bold', color='black', ha='left', va='top', zorder=5)


def titled(x0, y0, x1, y1, title, lines, ec=BLUE, pad=0.08, step=0.175):
    """Box with a bold title and left-aligned body lines."""
    box(x0, y0, x1, y1, ec=ec)
    yt = y1 - pad - 0.06
    txt(x0 + pad, yt, title, fs=FT, w='bold', ha='left')
    for k, s in enumerate(lines):
        txt(x0 + pad, yt - (k + 1) * step, s, ha='left')


# ======================================================================================= A: model
TOP = 4.50
letter(0.0, H - 0.02, 'A')
# ---- inputs: the same window as reference, alternative and masked sequence
seq, sx0, bw, bh = 'TGAGC', 0.50, 0.105, 0.17
mid = len(seq) // 2
txt(sx0 + bw * len(seq) / 2, 4.32, '350-bp window', c=INK2)
inputs = [('ref', 3.98, 'A', style.STEPS[4], 'white'), ('alt', 3.68, 'G', style.STEPS[2], 'white'), ('masked', 2.56, '', '#9A9A9A', 'white')]
for name, y, centre, fc, tc in inputs:
    txt(0.03, y, name, ha='left')
    for i, b in enumerate(seq):
        cx = sx0 + bw * (i + 0.5)
        hit = i == mid
        ax.add_patch(Rectangle((cx - bw / 2, y - bh / 2), bw, bh, fc=fc if hit else 'white', ec='#9A9A9A', lw=0.5, zorder=2))
        txt(cx, y, centre if hit else b, c=tc if hit else INK2, w='bold' if hit else 'normal')
SX1 = sx0 + bw * len(seq)
EX0, EX1, EY0, EY1 = 1.20, 1.98, 2.30, 4.40
bx = SX1 + 0.08
ax.plot([SX1 + 0.01, bx, bx, SX1 + 0.01], [3.98, 3.98, 3.68, 3.68], color=LINE, lw=0.9, zorder=3)
arrow((bx, 3.83), (EX0, 3.83))
arrow((SX1 + 0.01, 2.56), (EX0, 2.56))
# ---- shared encoder
box(EX0, EY0, EX1, EY1, lw=1.2)
cx = (EX0 + EX1) / 2
txt(cx, 3.62, 'Shared\nencoder', fs=FT, w='bold')
txt(cx, 3.14, '8 layers')
txt(cx, 2.86, '70.5 M\nparameters')
# ---- heads
HX0, HX1 = 2.18, 3.70
heads = [  # (y0, y1, title, lines, arrow y)
    (3.70, 4.40, 'State head', ['DNase, 1,321 biosamples', 'TF binding, 1,011 TFs'], 4.05),
    (2.92, 3.56, 'Atlas head', ['', '3 alleles × 10 modalities'], 3.24),
    (2.30, 2.80, 'MLM head', ['Masked base (A/C/G/T)'], 2.56),
]
for y0, y1, title, lines, ya in heads:
    titled(HX0, y0, HX1, y1, title, lines)
    arrow((EX1, ya), (HX0, ya))
# AlphaGenome supplies the Atlas-head targets: orange marker in front of its line
ya1 = 3.56 - 0.14 - 0.175
ax.add_patch(Rectangle((HX0 + 0.085, ya1 - 0.045), 0.09, 0.09, fc=ORANGE, ec='none', zorder=5))
txt(HX0 + 0.22, ya1, 'AlphaGenome Atlas', ha='left')

# ======================================================================================= B: readouts
RX0, RX1 = 3.95, 5.33
MX0, MX1 = 5.50, 6.40
letter(RX0 - 0.04, H - 0.02, 'B')
ro = [  # (centre y, name, description, from head y)
    (4.24, 'Cell channel', 'one DNase output', 4.24),
    (3.84, 'M', 'mean of active channels', 3.84),
    (3.24, 'A', 'mean of 10 modalities', 3.24),
    (2.56, 'LLR', 'log p(alt) − log p(ref)', 2.56),
]
RH = 0.34
for yc, name, desc, yh in ro:
    box(RX0, yc - RH / 2, RX1, yc + RH / 2, lw=0.9)
    txt(RX0 + 0.07, yc + 0.075, name, fs=FT, w='bold', ha='left')
    txt(RX0 + 0.07, yc - 0.085, desc, ha='left')
    arrow((HX1, yh), (RX0, yc))
yMA = (3.84 + 3.24) / 2
box(MX0, yMA - 0.20, MX1, yMA + 0.20, lw=0.9)
txt((MX0 + MX1) / 2, yMA + 0.075, 'M + A', fs=FT, w='bold')
txt((MX0 + MX1) / 2, yMA - 0.085, '|M| and A')
arrow((RX1, 3.84), (MX0 + 0.15, yMA + 0.20), cs='arc3,rad=-0.3')
arrow((RX1, 3.24), (MX0 + 0.15, yMA - 0.20), cs='arc3,rad=0.3')

# ======================================================================================= C: integration modes
letter(0.0, 1.95, 'C')
YT, YA, YB, BH = 1.62, 0.98, 0.42, 0.36      # sub-titles, upper / lower box bottoms, box height


def subtitle(x, num, name):
    t = txt(x, YT, num, fs=FT, w='bold', ha='left')
    x1 = t.get_window_extent(R).transformed(ax.transData.inverted()).x1
    txt(x1 + 0.07, YT, name, fs=FT, ha='left')


# ---- (i) joint training of MLM and molecular objectives (from scratch; stated in the caption)
x0 = 0.12
subtitle(x0, 'i', 'Joint training')
box(x0, YB, x0 + 0.72, YA + BH)
txt(x0 + 0.36, (YB + YA + BH) / 2, 'Shared\nencoder')
box(x0 + 0.90, YA, x0 + 1.86, YA + BH)
txt(x0 + 1.38, YA + BH / 2, 'MLM head')
box(x0 + 0.90, YB, x0 + 1.86, YB + BH)
txt(x0 + 1.38, YB + BH / 2, 'State + Atlas')
arrow((x0 + 0.72, YA + BH / 2), (x0 + 0.90, YA + BH / 2))
arrow((x0 + 0.72, YB + BH / 2), (x0 + 0.90, YB + BH / 2))

# ---- (ii) fine-tuning GPN-Star with a molecular head
x0 = 2.27
subtitle(x0, 'ii', 'Fine-tuned GPN-Star')
box(x0, YB, x0 + 0.80, YA + BH, ec=GREEN)
txt(x0 + 0.40, (YB + YA + BH) / 2, 'GPN-Star\nM447')
box(x0 + 0.98, YA, x0 + 1.92, YA + BH, ec=GREEN)
txt(x0 + 1.45, YA + BH / 2, 'Base head')
box(x0 + 0.98, YB, x0 + 1.92, YB + BH)
txt(x0 + 1.45, YB + BH / 2, 'Molecular head')
arrow((x0 + 0.80, YA + BH / 2), (x0 + 0.98, YA + BH / 2))
arrow((x0 + 0.80, YB + BH / 2), (x0 + 0.98, YB + BH / 2))

# ---- (iii) candidate coupling with frozen GPN-Star
x0, bw3 = 4.40, 1.00
subtitle(x0, 'iii', 'Candidate coupling')
box(x0, YA, x0 + bw3, YA + BH, ec=GREEN)
txt(x0 + bw3 / 2, YA + BH / 2, 'GPN-Star\n(frozen)')
box(x0, YB - 0.10, x0 + bw3, YB + BH + 0.02)
txt(x0 + bw3 / 2, YB + BH - 0.08, 'Molecular model')
for k, b in enumerate('ACGT'):          # the four candidate bases at the masked site
    cxk = x0 + 0.215 + k * 0.19
    ax.add_patch(Rectangle((cxk - 0.065, YB - 0.05), 0.13, 0.16, fc='white', ec=BLUE, lw=0.7, zorder=4))
    txt(cxk, YB + 0.03, b, w='bold')
QX0 = x0 + bw3 + 0.14
ym = YB + BH / 2
box(QX0, YB, QX0 + 0.50, YB + BH)
txt(QX0 + 0.25, ym, 'Energy')
arrow((x0 + bw3, ym), (QX0, ym))                                         # candidate molecular predictions
arrow((x0 + 0.80, YA), (QX0 + 0.16, YB + BH))                            # GPN-Star hidden state
px, r = QX0 + 0.50 + 0.22, 0.08
ax.add_patch(Circle((px, ym), r, fc='white', ec=INK, lw=0.8, zorder=4))
txt(px, ym - 0.005, '+', fs=FT)
arrow((x0 + bw3, YA + BH / 2), (px, ym + r), cs='angle,angleA=0,angleB=90,rad=0')   # GPN-Star base logits
arrow((QX0 + 0.50, ym), (px - r, ym))
arrow((px, ym - r), (px, 0.27))
txt(px, 0.17, 'LLR', ha='center')

# ---- sanity: every text box inside the figure, no text below 8 pt
for t in ax.texts:
    bb = t.get_window_extent(R).transformed(ax.transData.inverted())
    assert bb.x0 >= -0.01 and bb.x1 <= W + 0.01 and bb.y0 >= -0.01 and bb.y1 <= H + 0.01, (t.get_text(), bb)
    assert t.get_fontsize() >= 8, t.get_text()

for a in ax.patches + ax.texts + ax.lines:
    bb = a.get_window_extent(R).transformed(fig.dpi_scale_trans.inverted())
    if bb.x1 > W - 0.02 or bb.x0 < 0.0:
        print('near edge:', type(a).__name__, getattr(a, 'get_text', lambda: '')(), round(bb.x0, 3), round(bb.x1, 3))
style.save(fig, 'fig1_overview')
print('saved', style.FIG_DIR / 'fig1_overview.png')
