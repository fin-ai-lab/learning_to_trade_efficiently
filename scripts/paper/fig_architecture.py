"""Figure 1: the core architecture, in three stages trained one after the other.

    uv run scripts/paper/fig_architecture.py            # -> plots/paper/fig_architecture_big.{pdf,png}

Layout: Stage 1 (left) | Stage 2 (right) in one row, Stage 3 across the full width underneath, the stage titles
across the top of bordered panels. Day t-2 is drawn only as "..." and its end-of-day token. Ice cubes mark frozen
modules: a small one inside every stage-2 encoder, none in stage 3. No positional encoding is drawn.
Stage 1 (blue panel): the encoder E of one 15-minute window, trained LeJEPA-style on pairs of random monotone time
warps of the same window (invariance between the pair's latents + SIGReg), drawn top to bottom.
Stage 2 (teal panel): each stock-day is one continuous series cut into back-to-back, non-overlapping 15-minute windows
(the day's grid starts at a random offset, so the exact open and close are left out: 25 windows a day); the frozen,
pre-trained encoder turns every window into a latent z; the world model (a causal transformer with a learned position
vector per slot of a fixed 80-slot grid -- 26 per earlier day, its end-of-day token, 26 for today -- added to every
token) reads today's windows after the two days before, with an end-of-day token after each
earlier day, and forecasts the next window's latent (MSE).
Stage 3 (orange panel): with the world model frozen, its forecasts feed the policy head, trained on whole days at a
time by the batch's -mean/std of 15-minute profits; the gradient updates the policy head only.

Full text width (7.0 in) for a figure* under the abstract. Labels: their sizes below x FS. All data drawn is synthetic
(illustration only).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "plots" / "paper"
W, H = 7.0, 4.21                                     # inches: the drawing's coordinates
YSPLIT = 1.48                                        # the policy part's panel is below this

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# palette: frozen (blue-grey), self-supervised (teal), decoder (amber), data (ink), learned token (violet)
INK, MUTED, RULE = "#1f2328", "#6b7280", "#c9ced6"
FROZEN, FROZEN_BG = "#4c6a92", "#e6ecf4"
PRED, PRED_BG = "#1b7f72", "#e3f3f0"
DEC, DEC_BG = "#c4661f", "#fbeee2"
TOK = "#7a4fb3"
BUY, SELL = "#2a7ab8", "#c8443a"
TGT = "#9aa3ad"                                      # window k+1: not yet seen, only its latent is the target
GRAD = "#b03a2e"

rng = np.random.default_rng(7)
FS = 1.30                                            # every label scaled by this
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


# ---------------------------------------------------------------- helpers
def box(x, y, w, h, fc, ec, lw=0.8, r=0.06, z=1, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z,
                       linestyle=ls)
    ax.add_patch(p)
    return p


def arrow(x0, y0, x1, y1, c=INK, lw=0.7, ms=6, style="-|>", z=3, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=c, lw=lw, zorder=z,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def txt(x, y, s, size=7, c=INK, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=size * FS, color=c, ha=ha, va=va, zorder=6, **kw)


def snowflake(x, y, s=0.075, c=FROZEN, alpha=1.0):
    """the frozen marker: a small ice cube (isometric, pale top, two shaded sides, a highlight), centred on (x, y)"""
    h = s * 0.5                                      # the top face's half-height
    top = [(x, y + s), (x + s, y + s - h), (x, y + s - 2 * h), (x - s, y + s - h)]
    left = [(x - s, y + s - h), (x, y + s - 2 * h), (x, y - s), (x - s, y - s + h)]
    right = [(x, y + s - 2 * h), (x + s, y + s - h), (x + s, y - s + h), (x, y - s)]
    for pts, fc in [(top, "#eef6fd"), (left, "#bcdaf2"), (right, "#93c2e6")]:
        ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=c, lw=0.45, zorder=7, joinstyle="round", alpha=alpha))
    ax.plot([x - s * 0.75, x - s * 0.75], [y - s * 0.05, y + s * 0.35], color="white", lw=0.5, zorder=8,
            solid_capstyle="round", alpha=alpha)


# ================================================================ panels: a coloured border, the stage's title in white on a coloured bar across the top
PX0_, PX1_ = 0.06, 6.94
TABW = 0.0                                           # (no side tabs: the titles run across the top)
BARH = 0.20                                          # the title bar's height
XS2 = 2.24                                          # stage 1's panel is left of this, stage 2's right of it
for (x0, x1, y0, y1, bg, c, lbl) in [
        (PX0_, XS2 - 0.04, YSPLIT + 0.06, H - 0.04, "#f7f9fc", FROZEN, "Stage 1: Encoder"),
        (XS2, PX1_, YSPLIT + 0.06, H - 0.04, "#fafbfc", PRED, "Stage 2: Dynamics Model"),
        (PX0_, PX1_, 0.04, YSPLIT - 0.02, "#fffaf5", DEC, "Stage 3: Policy Head")]:
    pan = box(x0, y0, x1 - x0, y1 - y0, bg, "none", lw=0, r=0.06, z=0)
    bar = Rectangle((x0, y1 - BARH), x1 - x0, BARH, fc=c, ec="none", zorder=0.5)
    ax.add_patch(bar)
    bar.set_clip_path(pan)                           # the bar takes the panel's rounded top corners
    box(x0, y0, x1 - x0, y1 - y0, "none", c, lw=1.0, r=0.06, z=0.6)
    txt(x0 + 0.10, y1 - BARH / 2, lbl, size=6.8, c="white", weight="bold", ha="left")
# stage 2 runs on every day t and window k at once (teacher forcing): said in its bar's right corner
txt(PX1_ - 0.12, H - 0.04 - BARH / 2, r"$\forall\, t, k$", size=7.5, c="white", ha="right")


# ================================================================ stage 1: the encoder on pairs of time-warped views
erng = np.random.default_rng(3)
wser = np.cumsum(erng.normal(0, 0.05, 300)) + 0.25 * np.sin(np.linspace(0, 5, 300))
wser = (wser - wser.min()) / (wser.max() - wser.min())


def warp_map(seed, knots=8, strength=0.75):
    """a random monotone time warp of [0, 1]: 8 segments, interior knots jittered by up to 0.75 of their spacing"""
    r = np.random.default_rng(seed)
    k = np.linspace(0, 1, knots + 1)
    k[1:-1] += r.uniform(-0.5, 0.5, knots - 1) * strength / knots
    return np.sort(k)


def view(x0, y0, w, h, knots=None, c=FROZEN):
    """a window's series in a box; with knots, drawn on that warped time axis, its segment edges marked"""
    ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec=c, lw=0.7, zorder=3))
    u = np.linspace(0, 1, len(wser))
    if knots is not None:                            # the series' time u read at warped time: piecewise linear
        u = np.interp(u, np.linspace(0, 1, len(knots)), knots)
        for kx in knots[1:-1]:
            ax.plot([x0 + kx * w] * 2, [y0, y0 + h], color=c, lw=0.35, alpha=0.45, zorder=3)
    xs = x0 + 0.02 + u * (w - 0.04)
    ys = y0 + 0.05 + wser * (h - 0.10)
    ax.plot(xs, ys, color=INK, lw=0.5, zorder=4)


CX1 = (PX0_ + TABW + XS2 - 0.04) / 2               # the panel's centre line
RW, RH = 0.62, 0.36
ry0 = H - 0.80
view(CX1 - RW / 2, ry0, RW, RH)
txt(CX1, ry0 + RH + 0.10, "One 15-min Window", size=5.8, c=MUTED)
VW, VH = 0.56, 0.30
vy0 = ry0 - 0.24 - VH                                 # the two warped views, side by side
vxa, vxb = CX1 - 0.30 - VW, CX1 + 0.30               # their left edges
for xv, seed in [(vxa, 11), (vxb, 5)]:
    view(xv, vy0, VW, VH, knots=warp_map(seed))
    arrow(CX1 + (-0.12 if xv < CX1 else 0.12), ry0 - 0.01, xv + VW / 2, vy0 + VH + 0.02, c=FROZEN, lw=0.6, ms=4)
txt(CX1, vy0 + VH / 2, "Random\nTime\nWarps", size=5.4, c=FROZEN, linespacing=1.0)
ew, eh, m = 0.42, 0.27, 0.05                          # E, trained here (both copies share its weights)
ye1 = vy0 - 0.10
yz1 = ye1 - eh - 0.09
for xv, lbl in [(vxa, r"$z_a$"), (vxb, r"$z_b$")]:
    xc = xv + VW / 2
    arrow(xc, vy0, xc, ye1, c=FROZEN, lw=0.6, ms=4)
    ax.add_patch(Polygon([(xc - ew / 2, ye1), (xc + ew / 2, ye1), (xc + ew / 2 - m, ye1 - eh),
                          (xc - ew / 2 + m, ye1 - eh)], closed=True, fc=FROZEN_BG, ec=FROZEN, lw=0.7, zorder=3))
    txt(xc, ye1 - eh / 2, r"$E$", size=7, c=FROZEN)
    arrow(xc, ye1 - eh, xc, yz1, c=FROZEN, lw=0.6, ms=4)
    ax.add_patch(Rectangle((xc - 0.075, yz1 - 0.15), 0.15, 0.15, fc=FROZEN, ec="none", zorder=4))
    txt(xc + 0.13, yz1 - 0.075, lbl, size=7, c=FROZEN, ha="left")
txt(CX1, ye1 - eh / 2, "Shared", size=5.4, c=MUTED)
LXW, LXH = 1.74, 0.42                                 # the encoder's loss
ly1 = yz1 - 0.15 - 0.16
for xv in (vxa, vxb):
    xc = xv + VW / 2
    arrow(xc, yz1 - 0.16, CX1 + (xc - CX1) * 0.45, ly1 + 0.01, c=FROZEN, lw=0.6, ms=4)
box(CX1 - LXW / 2, ly1 - LXH, LXW, LXH, "white", FROZEN, lw=1.0, r=0.06)
txt(CX1, ly1 - LXH / 2, r"$\|z_a-z_b\|^2+\lambda\,\mathrm{SIGReg}(z)$", size=8, c=FROZEN)

# ================================================================ layout of the days
# day t-2 only as a ... and its end-of-day token; then
# a day: [offset][window][window][ ... ][window][tail]; today: [offset][window][ ... ][window k][window k+1]
X0, OFF, DOTS, TOKGAP, CW = 2.35, 0.07, 0.24, 0.16, 0.36
DY = 0.06                                            # stage 2 sits this much higher than in the stacked layout
YD0, YD1 = 3.00 + DY, 3.46 + DY                      # the series strips
LBL = [["1", "2", "3", None, "25"], ["1", "2", None, r"$k$", r"$k{+}1$"]]
ELX = X0 + DOTS / 2                                  # day t-2, left out: its centre line
days = []                                            # per day: strip x0, x1, and a list of (x, label) per slot
x = X0 + DOTS + TOKGAP
for d in range(2):
    s0, slots = x, []
    x += OFF
    for lab in LBL[d]:
        w = DOTS if lab is None else CW
        slots.append((x, w, lab))
        x += w
    if d < 1:
        x += OFF
    days.append((s0, x, slots))
    x += TOKGAP
tok_x = [X0 + DOTS + TOKGAP / 2, days[0][1] + TOKGAP / 2]

LATW = 0.26                                          # a latent's width
# the drawn windows' price moves (None: the left-out middle), so the latents' shades span down-a-lot to up-a-lot
WMOVE = [[0 if m is None else m for m in row] for row in [[0.5, -0.9, 0.1, None, 0.8], [0.3, -0.4, None, -0.7, 0.2]]]
paths_, level = [], 0.0
for d in range(2):                                   # one continuous series a day, 400 points per inch
    level += rng.normal(0, 0.5)
    n = int((days[d][1] - days[d][0]) * 400)
    step = rng.normal(0, 0.018, n)
    xs_ = np.linspace(days[d][0], days[d][1], n)
    for (sx, w, lab), mv in zip(days[d][2], WMOVE[d]):   # each drawn window's own move across it
        inw = (xs_ >= sx) & (xs_ < sx + w)
        step[inw] += 1.8 * mv / max(inw.sum(), 1)
    seg = level + np.cumsum(step)
    paths_.append(seg)
    level = seg[-1]
LO, HI = min(p.min() for p in paths_) - 0.2, max(p.max() for p in paths_) + 0.2
LAT = LinearSegmentedColormap.from_list("lat", ["#1f3350", FROZEN, "#b9c8dc"])
VOLH = 0.07                                          # volume bars' height at the strip's foot


def series_y(d, xs):
    s0, s1, _ = days[d]
    p = paths_[d]
    i = np.clip(((xs - s0) / (s1 - s0) * (len(p) - 1)).astype(int), 0, len(p) - 1)
    return YD0 + VOLH + 0.06 + (p[i] - LO) / (HI - LO) * (YD1 - YD0 - VOLH - 0.12), p[i]


cols, targets = [], []                               # x centres of the windows the world model reads; the target's
txt(ELX, (YD0 + YD1) / 2 + 0.02, r"$\cdots$", size=8, c=MUTED)
for d, lbl in enumerate([r"Day $t-1$", r"Day $t$"]):
    s0, s1, slots = days[d]
    txt((s0 + s1) / 2, YD1 + 0.31, lbl, size=7, c=INK if d == 1 else MUTED)
    ax.plot([s0, s1], [YD1 + 0.225] * 2, color=RULE, lw=0.6, zorder=2)
    ax.add_patch(Rectangle((s0, YD0), s1 - s0, YD1 - YD0, fc="white", ec=RULE, lw=0.5, zorder=1.5))
    # the continuous series, broken only where the middle of the day is left out
    pieces, cur = [], [s0]
    for (sx, w, lab) in slots:
        if lab is None:
            cur.append(sx)
            pieces.append(cur)
            cur = [sx + w]
    cur.append(s1)
    pieces.append(cur)
    for a, b in pieces:
        xs = np.linspace(a + 0.005, b - 0.005, max(int((b - a) * 400), 2))
        ys, _ = series_y(d, xs)
        future = (xs > slots[-1][0]) & (d == 1)
        for m, al in [(~future, 1.0), (future, 0.35)]:
            if m.any():
                ax.plot(xs[m], ys[m], color=INK, lw=0.5, alpha=al, zorder=3)
                ax.fill_between(xs[m], ys[m] - 0.012, ys[m] + 0.012, color=FROZEN, alpha=0.25 * al, lw=0, zorder=3)
        nb = max(int((b - a) / 0.03), 1)
        vol = rng.gamma(1.2, 1, nb)
        bx = np.linspace(a + 0.005, b - 0.03, nb)
        fut = (d == 1) & (bx > slots[-1][0])
        for m, al in [(~fut, 0.5), (fut, 0.2)]:
            if m.any():
                ax.bar(bx[m], np.minimum(vol[m] / 4.5, 1) * VOLH, width=0.02, bottom=YD0 + 0.004, color=MUTED,
                       alpha=al, lw=0, zorder=3, align="edge")
    # the windows: back-to-back, non-overlapping blocks laid over the series
    for (sx, w, lab) in slots:
        if lab is None:
            txt(sx + w / 2, (YD0 + YD1) / 2 + 0.02, r"$\cdots$", size=8, c=MUTED)
            continue
        target = d == 1 and lab == r"$k{+}1$"
        ax.add_patch(Rectangle((sx, YD0), w, YD1 - YD0, fc=TGT if target else FROZEN, alpha=0.10 if target else 0.13,
                               ec="none", zorder=2))
        ax.add_patch(Rectangle((sx, YD0), w, YD1 - YD0, fc="none", ec=TGT if target else FROZEN, lw=0.7, zorder=4,
                               ls="--" if target else "-"))
        txt(sx + w / 2, YD0 - 0.08, lab, size=6.2, c=TGT if target else INK)
        (targets if target else cols).append((d, sx + w / 2))
# the 15-minute bracket over the first window
sx, w, _ = days[0][2][0]
yb = YD1 + 0.07
ax.plot([sx, sx, sx + w, sx + w], [yb - 0.03, yb, yb, yb - 0.03], color=FROZEN, lw=0.6, zorder=4)
txt(sx + w / 2, yb + 0.07, "15 min", size=5.6, c=FROZEN)
# the random offset before the first window
ax.annotate("", (days[0][0] + 0.003, YD1 + 0.04), (days[0][0] + OFF - 0.003, YD1 + 0.04),
            arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.5, shrinkA=0, shrinkB=0, mutation_scale=4), zorder=4)
txt(days[0][0] + OFF / 2, YD1 + 0.105, r"$s$", size=5.6, c=MUTED)

# ---------------------------------------------------------------- frozen encoder, one copy per window
YE1, YE0, YT1, YT0 = 2.80 + DY, 2.53 + DY, 2.39 + DY, 2.25 + DY
LX = XS2 + 0.24                               # the left label column

# a latent's shade follows its window's price move: down a lot dark, flat medium, up a lot light
MOVE = {cx: float(np.subtract(*series_y(d, np.array([cx + CW / 2 - 0.006, cx - CW / 2 + 0.006]))[1])) for d, cx in cols}
MUP, MDN = max(MOVE.values()), -min(MOVE.values())
for d, cx in cols + targets:
    target = (d, cx) in targets
    c_e, ls = (TGT, "--") if target else (FROZEN, "-")
    ew, m = CW * 0.86, 0.05
    ax.add_patch(Polygon([(cx - ew / 2, YE1), (cx + ew / 2, YE1), (cx + ew / 2 - m, YE0), (cx - ew / 2 + m, YE0)],
                         closed=True, fc="white" if target else FROZEN_BG, ec=c_e, lw=0.6, zorder=3, ls=ls))
    txt(cx - 0.045, (YE0 + YE1) / 2, r"$E$", size=7, c=c_e)
    snowflake(cx + 0.055, (YE0 + YE1) / 2 + 0.01, s=0.042, alpha=0.45 if target else 1.0)   # frozen
    arrow(cx, YD0 - 0.14, cx, YE1, c=c_e, lw=0.5, ms=4, ls=ls)
    arrow(cx, YE0, cx, YT1, c=c_e, lw=0.5, ms=4, ls=ls)
    mv = MOVE.get(cx, 0)
    sh = 0.5 + 0.5 * mv / (MUP if mv > 0 else MDN)  # the biggest rise lightest, the biggest drop darkest
    ax.add_patch(Rectangle((cx - LATW / 2, YT0), LATW, YT1 - YT0, fc="white" if target else LAT(sh),
                           ec=TGT if target else "none", lw=0.8, ls=ls, zorder=4))
c_t = targets[0][1]
c_k = cols[-1][1]
txt(c_t + LATW / 2 + 0.04, (YT0 + YT1) / 2, r"$z_{k+1}$", size=7, c=TGT, ha="left")
txt(ELX, (YT0 + YT1) / 2, r"$\cdots$", size=8, c=MUTED)

# ---------------------------------------------------------------- world model
PY0, PY1 = 1.62 + DY, 2.02 + DY
px0, px1 = XS2 + (PY0 - (YSPLIT + 0.06)), c_k + 0.20   # left gap to the panel = the bottom gap
box(px0, PY0, px1 - px0, PY1 - PY0, PRED_BG, PRED, lw=0.9, r=0.07, z=2)
for c in [cx for _, cx in cols]:             # each token into the model (positions left out: the text says)
    arrow(c, YT0 - 0.01, c, PY1, c=PRED, lw=0.45, ms=3.5)
txt(px0 + 0.14, (PY0 + PY1) / 2, r"Dynamics Model (Causal Transformer)", size=8, ha="left", weight="bold", c=PRED)
mx, ms_ = px1 - 0.34, 0.27                           # causal mask icon
my = (PY0 + PY1) / 2 - ms_ / 2
for r_ in range(6):
    for c_ in range(6):
        ax.add_patch(Rectangle((mx + c_ * ms_ / 6, my + (5 - r_) * ms_ / 6), ms_ / 6, ms_ / 6,
                               fc=PRED if c_ <= r_ else "white", alpha=0.8 if c_ <= r_ else 1, ec=PRED_BG, lw=0.3,
                               zorder=3))

# forecast out of the world model's right side, under its target, with "MSE" between the two
FX, YF = c_t, (PY0 + PY1) / 2
arrow(px1, YF, FX - 0.055, YF, c=PRED, lw=0.8, ms=5)
ym_ = (YT0 - 0.01 + YF + 0.075) / 2
txt(FX, ym_, "MSE", size=6.5, c=PRED, weight="bold")
arrow(FX, ym_ + 0.07, FX, YT0 - 0.01, c=PRED, lw=0.6, ms=4)
arrow(FX, ym_ - 0.07, FX, YF + 0.075, c=PRED, lw=0.6, ms=4)
txt(FX + 0.10, YF, r"$\hat z_{k+1}$", size=8, c=PRED, ha="left")
ax.add_patch(Rectangle((FX - 0.055, YF - 0.075), 0.11, 0.15, fc=PRED, ec="none", zorder=4))


# ---------------------------------------------------------------- stage 2: the policy head and its loss
def sizes_batch(bx0, by0, bw=1.10, bh=0.72):
    """the sizes of a batch: stacked day sheets (stocks x windows) and the legend to their right"""
    for s in (3, 2, 1):
        ax.add_patch(Rectangle((bx0 + 0.04 * s, by0 + 0.04 * s), bw, bh, fc="white", ec=RULE, lw=0.5, zorder=2))
    nS, nW = 12, 26
    wmat = rng.normal(0, 1, (nS, nW))
    wmat[np.abs(wmat) < 1.05] = 0.0
    ax.imshow(wmat, extent=(bx0, bx0 + bw, by0, by0 + bh),
              cmap=LinearSegmentedColormap.from_list("w", [SELL, "white", BUY]),
              vmin=-2.2, vmax=2.2, zorder=3, aspect="auto", interpolation="nearest")
    ax.add_patch(Rectangle((bx0, by0), bw, bh, fc="none", ec=INK, lw=0.5, zorder=4))
    txt(bx0 + bw / 2, by0 - 0.08, "Windows", size=5.8, c=MUTED)
    txt(bx0 - 0.08, by0 + bh / 2, "Stocks", size=5.8, c=MUTED, rotation=90)
    lx0 = bx0 + bw + 0.17
    for j, (c, l) in enumerate([(BUY, "Buy"), ("white", "None"), (SELL, "Sell")]):
        ax.add_patch(Rectangle((lx0, by0 + bh / 2 + 0.08 - j * 0.15), 0.08, 0.08, fc=c, ec=RULE, lw=0.4, zorder=3))
        txt(lx0 + 0.12, by0 + bh / 2 + 0.12 - j * 0.15, l, size=6, ha="left")


def profits(hx0, hx1, hy0, hy1):
    """the batch's 15-minute profits with their mean and standard deviation"""
    nh = 56
    r = np.random.default_rng(2)                     # its own draws: the bars stay put when the layout changes
    prof = r.normal(0.35, 1.0, nh)
    prof[r.random(nh) < 0.25] *= 0.15
    y0 = hy0 + 0.26
    scale = min((hy1 - y0 - 0.02) / prof.max(), (y0 - hy0 - 0.02) / -prof.min())
    bwid = (hx1 - hx0) / nh
    for j, p in enumerate(prof):
        ax.add_patch(Rectangle((hx0 + (j + 0.1) * bwid, y0), bwid * 0.8, p * scale, fc=BUY if p > 0 else SELL,
                               alpha=0.85, ec="none", zorder=3))
    ax.plot([hx0, hx1], [y0, y0], color=INK, lw=0.5, zorder=4)
    ym = y0 + prof.mean() * scale
    ax.plot([hx0, hx1], [ym, ym], color=DEC, lw=0.9, ls="--", zorder=5)
    txt(hx1 + 0.03, ym, r"$\mu$", size=7, c=DEC, ha="left")
    sd = prof.std() * scale
    ax.annotate("", (hx1 + 0.24, ym + sd), (hx1 + 0.24, ym - sd),
                arrowprops=dict(arrowstyle="<->", color=DEC, lw=0.6, shrinkA=0, shrinkB=0), zorder=5)
    txt(hx1 + 0.24, ym + sd + 0.07, r"$\sigma$", size=7, c=DEC)


YC = 0.84                                   # the row's centre line
PX0, PW, PH = 0.40, 1.30, 0.46                       # policy head
PXC = PX0 + PW / 2
box(PX0, YC - PH / 2, PW, PH, DEC_BG, DEC, lw=0.9, r=0.07)
txt(PXC, YC, r"Policy Head", size=8.5, c=DEC, weight="bold")
bx0 = 2.18
arrow(PX0 + PW, YC, bx0 - 0.17, YC, c=DEC, lw=0.7, ms=5)
sizes_batch(bx0, YC - 0.28, bh=0.56)
hx0, hx1 = 4.14, 5.20
arrow(3.85, YC, hx0 - 0.05, YC, c=DEC, lw=0.7, ms=5)
profits(hx0, hx1, YC - 0.30, YC + 0.30)
LSX, LSW, LSH = 5.76, 1.10, 0.44                     # the loss
arrow(hx1 + 0.35, YC, LSX, YC, c=DEC, lw=0.7, ms=5)
box(LSX, YC - LSH / 2, LSW, LSH, "white", DEC, lw=1.0, r=0.06)
txt(LSX + LSW / 2, YC, r"$\mathcal{L}=-\,\mu\,/\,\sigma$", size=10, c=DEC)
# the backward pass: the gradient of the batch's loss goes to the policy head alone
YB = YC - 0.48
ax.plot([LSX + LSW / 2, LSX + LSW / 2, PXC], [YC - LSH / 2, YB, YB], color=GRAD, lw=1.1, ls=(0, (3, 2)), zorder=3)
arrow(PXC, YB, PXC, YC - PH / 2, c=GRAD, lw=1.1, ms=6, ls=(0, (3, 2)))
txt(3.30, YB - 0.11, r"$\nabla\mathcal{L}$  (Updates Policy Head Only)", size=6.5, c=GRAD, ha="right")
txt(3.54, YB - 0.11, r"One Step = One Batch of Whole Days", size=6.2, c=MUTED, ha="left")

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_architecture_big.pdf")
fig.savefig(OUT / "fig_architecture_big.png", dpi=300)
print(OUT / "fig_architecture_big.pdf")
