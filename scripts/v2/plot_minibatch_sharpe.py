"""The Sharpe ratio of a mini-batch against the Sharpe ratio of the population it is drawn from.

The policy head (train_sharpe_decoder.py) and the supervised model (train_sharpe_transformer.py) are trained on minus
the Sharpe ratio of ONE mini-batch: B whole days, the mean over the standard deviation of their 15-minute windows'
summed profits after costs. A ratio of two sample moments is not an average over days, so its expectation over
mini-batches is not the population's ratio: with few windows the standard deviation is underestimated more often than
not, and a batch's ratio comes out too large on average and widely spread. This figure shows it on one fixed
population -- every 15-minute window of the training years under ONE fixed set of trade sizes (a trained policy
head's, or the warm start's) -- by drawing many mini-batches of B days from it (whole days, without replacement inside
a batch, as the trainer draws them) and plotting the distribution of their Sharpe ratios for each B:

  x      B, whole days in a mini-batch (log scale)
  y      the mini-batch's Sharpe ratio, annualised as the grade's 15-minute Sharpe is (x sqrt(252 x windows a day))
  violin the distribution over --draws mini-batches; the marker its mean (joined by a line across B), the bar its
         5th to 95th percentile
  dashes the population's Sharpe ratio: the same ratio over all its windows
The figure is in the paper's style (plots/style.py) and in the colour, marker and legend name of the arm whose trade
sizes it shows (--arm, the same table as the ablation figures: plot_ablations.ARMS), so that red is the world model's
policy head in every figure; the csv beside it holds every batch size's mean, bias and spread.

The population: <name>_windows.npz, written by train_sharpe_decoder.py --save-windows (day_, view_, profit_ +
train / test _ s<seed> / start _ <year>); --who picks the sizes (s0: seed 0's trained policy head, start: the warm
start's -- the ridge forecast traded as it is, graded at the full cost, which no step of the training sees: the cost is
ramped in; several --who: a panel each) and --part the span (train: the fold's training years, each set's day a day
of its own; test: the test year).

  uv run --no-sync python scripts/v2/plot_minibatch_sharpe.py --windows <...>_windows.npz --year 2021 \\
      [--arm wm] [--who s0 [start]] [--part train] [--B 1 2 4 8 16 32 64 128 256 512] [--draws 5000] [--out plots/v2/minibatch_sharpe_2021]

--arms wm=<npz> frozen=<npz> sup=<npz>: the three arms side by side, a column each in its own colour, on the same
days of the same fold (the supervised model's file: train_sharpe_transformer.py --save-windows, the same keys); the
--who are then the rows -- start: the sizes before the last stage's first step (a policy head: the ridge forecast
traded as it is; the supervised model: its untrained network's), s0: seed 0's at the end; start0: the start's sizes
with no cost charged (the files' gross_ profits) -- the population the first step is in fact trained on, the cost
being ramped in from zero, where start charges the full cost that no early step sees.

Several --year (the ablations' 2021 2022 2023 2024, the files named with {tag} or {year}): each fold is its own
population, and a violin pools the folds' mini-batches as differences from their own fold's population Sharpe (the
folds' levels differ several-fold), the dashed line then 0; --by-year draws a row a year instead, not pooled.
A fold whose file is not there yet is left out and the panel says how many years it holds ("2 of 4 years", or "runs in
progress" for an arm with none): a figure of work in progress.

--synthetic N: no file; a made-up population of N days x 26 windows with heavy tails and a day effect, to try the
script.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "plots")]
WIDTH = 5.5                                                    # the paper's text width in inches
INK = "#222222"
TITLES = {"start": "Warm Start"}                               # s<k>: "Trained Policy Head"
ROWS = {"start0": "Before Training,\nNo Costs", "start": "Before Training,\nWith Costs"}   # --arms: the rows' names; s<k>: "After Training"


def population(args, who: str, path=None, year=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Per day: the sum of its windows' profits, of their squares, and their number."""
    if args.synthetic:
        rng = np.random.default_rng(0)
        day = np.repeat(np.arange(args.synthetic), 26)
        p = 0.08 + rng.standard_t(3, len(day)) * np.exp(0.5 * rng.standard_normal(args.synthetic))[day]
        what = f"a made-up population of {args.synthetic} days"
    else:
        z = np.load(path)
        field, who_ = ("gross", "start") if who == "start0" else ("profit", who)   # start0: the start's sizes, no cost charged
        k = f"{args.part}_{who_}_{year}"
        if f"{field}_{k}" not in z.files and who_ != "start":     # a file another seed's run wrote: its s<seed> is "s0" here
            ks = sorted(n[len(field) + 1:] for n in z.files if n.startswith(f"{field}_{args.part}_s") and n.endswith(f"_{year}")
                        and n.split("_")[2][1:].isdigit())
            k = ks[0] if ks else k
        if f"{field}_{k}" not in z.files:                         # a file written before gross_ was kept
            return None
        day, p = z[f"day_{k}"].astype(np.int64), z[f"{field}_{k}"].astype(np.float64)
        what = f"{args.part} {who} {year}"
    n = int(day.max()) + 1
    s1, s2, m = (np.bincount(day, weights=w, minlength=n) for w in (p, p * p, np.ones_like(p)))
    keep = m > 0
    return s1[keep], s2[keep], m[keep], what


def ratio(s1, s2, m):
    """mean / standard deviation (n - 1, as torch's) of the windows behind the sums; 0 where the windows do not vary."""
    mean = s1 / m
    var = np.maximum(s2 - s1 * mean, 0) / np.maximum(m - 1, 1)
    return np.divide(mean, np.sqrt(var), out=np.zeros_like(mean), where=var > 0)


def draw(s1, s2, m, B: int, draws: int, rng) -> np.ndarray:
    """The ratio of ``draws`` mini-batches of B whole days, drawn without replacement inside a batch."""
    out, n = [], len(m)
    for lo in range(0, draws, 500):
        k = min(500, draws - lo)
        idx = np.argpartition(rng.random((k, n)), B - 1, axis=1)[:, :B] if B < n else np.tile(np.arange(n), (k, 1))
        out.append(ratio(s1[idx].sum(1), s2[idx].sum(1), m[idx].sum(1)))
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default=None)
    ap.add_argument("--year", type=int, nargs="+", default=None, help="the fold's test year; several: a file's name may hold "
                    "{year} and {tag} (the encoder's years, 1620 for 2021), and the folds are pooled -- every mini-batch's "
                    "Sharpe ratio less its own fold's population's -- unless --by-year")
    ap.add_argument("--level", action="store_true", help="several --year pooled: draw the Sharpe ratio itself, not the difference -- "
                    "every fold's mini-batches moved to the folds' mean population Sharpe, which is the dashed line")
    ap.add_argument("--by-year", action="store_true", help="with --arms and several --year: a row a year (the last --who), not pooled")
    ap.add_argument("--arm", choices=["wm", "frozen", "sup"], default="wm", help="whose trade sizes the file holds: its colour, marker and legend name")
    ap.add_argument("--arms", nargs="+", default=None, metavar="ARM=FILE", help="several arms, a column each (wm=<npz> frozen=<npz> "
                    "sup=<npz>) in place of --windows / --arm; the --who are then the rows")
    ap.add_argument("--who", nargs="+", default=["s0"])
    ap.add_argument("--part", choices=["train", "test"], default="train")
    ap.add_argument("--B", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--out", default="plots/paper/fig_minibatch_sharpe")
    args = ap.parse_args()
    assert args.synthetic or ((args.windows or args.arms) and args.year), "--windows or --arms, and --year; or --synthetic"
    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from plot_ablations import ARMS
    from style import apply_style, save_figure
    apply_style()
    size = plt.rcParams["xtick.labelsize"]
    files = dict(a.split("=", 1) for a in args.arms) if args.arms else {args.arm: args.windows}
    assert set(files) <= set(ARMS), f"--arms: {sorted(ARMS)}"
    files = {a: files[a] for a in ARMS if a in files}              # the other figures' order
    grid = bool(args.arms)                                         # columns the arms, rows the --who (or the years)
    years = args.year or [None]
    pooled = len(years) > 1 and not args.by_year                   # y: the difference from the fold's population
    assert grid or not args.by_year, "--by-year: with --arms"
    if not grid:
        spec = [[(args.arm, who, years) for who in args.who]]
    elif args.by_year:
        spec = [[(a, args.who[-1], [y]) for a in files] for y in years]
    else:
        spec = [[(a, who, years) for a in files] for who in args.who]
    nr, nc = len(spec), len(spec[0])
    fig, axes = plt.subplots(nr, nc, figsize=(WIDTH, 0.25 + (1.75 if nr < 3 else 1.45) * nr), squeeze=False,
                             gridspec_kw={"wspace": 0.42 if nc < 3 else 0.5, "hspace": 0.22})
    rows = []
    for r, c in ((r, c) for r in range(nr) for c in range(nc)):
        ax, (arm, who, ys) = axes[r, c], spec[r][c]
        col, mk, arm_name = ARMS[arm]
        folds = []
        for y in ys:
            path = files[arm] and files[arm].format(year=y, tag=f"{(y - 5) % 100:02d}{(y - 1) % 100:02d}" if y else "")
            if path and "," in path:                              # FILE,FILE,...: the first one that is there (a fold
                alts = path.split(",")                            # whose windows were written by another seed's run)
                path = next((q for q in alts if Path(q).exists()), alts[0])
            if path and not Path(path).exists():                  # a fold whose run is not in yet: left out, and said
                print(f"{arm_name}, {y}: no file yet ({Path(path).name})")
                continue
            pop = population(args, who, path, y)
            if pop is None:
                print(f"{arm_name}, {y}: no {who} windows in {Path(path).name}")
                continue
            folds.append((y, *pop))
        ax.grid(False)
        ax.tick_params(axis="both", labelsize=size)
        if c == 0 and nr > 1:                                     # several rows: the row's name; the measure once, beside them
            ax.set_ylabel(str(ys[0]) if args.by_year else ROWS.get(who, "After Training"), fontsize=size)
        elif c == 0:
            ax.set_ylabel("Mini-Batch \u2212 Population\nSharpe" if pooled else "Mini-Batch Sharpe", fontsize=size)
        if r == nr - 1 and (nc < 3 or c == nc // 2):              # three columns: one label, under the middle one
            ax.set_xlabel("Days in a Mini-Batch", fontsize=size)
        if len(folds) < len(ys):                                  # work in progress: the panel says what it holds
            ax.text(0.96, 0.05, "runs in progress" if not folds else f"{len(folds)} of {len(ys)} years", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=size, style="italic", color="#888888")
        if not folds:
            x, step = np.log2(args.B), 2 if nc < 3 else 3
            ax.set_xticks(x[::step])
            ax.set_xticklabels([str(b) for b in args.B[::step]] if r == nr - 1 else [])
            ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
            ax.set_yticks([])
            continue
        Bs = [b for b in args.B if b <= min(len(f[3]) for f in folds)]
        vals, pops = [[] for _ in Bs], []
        for y, s1, s2, m, what in folds:
            ann = (252 * m.mean()) ** 0.5
            pop = float(ratio(s1.sum(keepdims=True), s2.sum(keepdims=True), m.sum(keepdims=True))[0]) * ann
            pops.append(pop)
            rng = np.random.default_rng(1)
            print(f"{arm_name}, {what}: {len(m):,} days, {int(m.sum()):,} windows ({m.mean():.1f} a day); the population's Sharpe ratio {pop:.2f}")
            for k, b in enumerate(Bs):
                v = draw(s1, s2, m, b, args.draws, rng) * ann
                q = np.percentile(v, [5, 25, 50, 75, 95])
                rows.append({"arm": arm_name, "year": y, "sizes": who, "days_in_batch": b, "windows_in_batch": round(b * m.mean()), "draws": len(v),
                             "population_sharpe": f"{pop:.4f}", "mean": f"{v.mean():.4f}", "bias": f"{v.mean() - pop:.4f}",
                             "bias_se": f"{v.std(ddof=1) / len(v) ** 0.5:.4f}", "sd": f"{v.std(ddof=1):.4f}", "p05": f"{q[0]:.4f}",
                             "p25": f"{q[1]:.4f}", "median": f"{q[2]:.4f}", "p75": f"{q[3]:.4f}", "p95": f"{q[4]:.4f}",
                             "share_above_population": f"{(v > pop).mean():.4f}", "share_negative": f"{(v < 0).mean():.4f}"})
                rw = rows[-1]
                print(f"  B {b:4d}: mean {v.mean():8.2f} (bias {float(rw['bias']):+7.2f}, se {float(rw['bias_se']):.2f})  median {q[2]:8.2f}  "
                      f"sd {v.std(ddof=1):7.2f}  5-95% {q[0]:8.2f} to {q[4]:8.2f}  below zero {(v < 0).mean():6.1%}")
                vals[k].append(v - pop if pooled else v)
        vals = [np.concatenate(v) for v in vals]
        ref = 0.0 if pooled else pop
        if pooled and args.level:                                 # the level: the folds' mean population Sharpe
            ref = float(np.mean(pops))
            vals = [v + ref for v in vals]
        if pooled:
            print(f"  the {len(ys)} folds pooled, mini-batch less population: " + "  ".join(f"B {b}: {v.mean():+.2f} (sd {v.std(ddof=1):.2f})" for b, v in zip(Bs, vals)))
        x = np.log2(Bs)
        lo, hi = np.percentile(np.concatenate(vals), [0.5, 99.5])           # the far tails of B = 1 would flatten the rest
        pad = 0.04 * (hi - lo)
        cut = [v[(v > lo - 3 * pad) & (v < hi + 3 * pad)] for v in vals]    # the densities drawn inside the frame only
        parts = ax.violinplot(cut, positions=x, widths=0.85, showextrema=False)
        for body in parts["bodies"]:
            body.set(facecolor=to_rgba(col, 0.18), edgecolor=to_rgba(col, 0.6), linewidth=0.6, alpha=None)   # the bands' shade
        for xi, v in zip(x, vals):
            ax.plot([xi, xi], np.percentile(v, [5, 95]), color=col, lw=1.0, zorder=3)
        ax.plot(x, [v.mean() for v in vals], color=col, lw=1.5, marker=mk, ms=4, mec="white", mew=0.6, zorder=4)   # as the arm's line
        ax.axhline(ref, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=2)
        step = 2 if nc < 3 else 3                                           # three columns: room for every third label
        ax.set_xticks(x[::step])
        ax.set_xticklabels([str(b) for b in Bs[::step]] if r == nr - 1 else [])
        ax.set_xticks([v for i, v in enumerate(x) if i % step], minor=True)
        ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
        ax.set_ylim(lo - pad, hi + pad)
        if not grid and len(args.who) > 1:
            ax.set_title(TITLES.get(who, "Trained Policy Head"), fontsize=size, pad=3)
    if nr > 1:
        span = f", {min(years)}\u2013{str(max(years))[2:]}" if pooled else ""    # the folds pooled (the windows are their training years')
        two = not args.by_year and any("\n" in ROWS.get(w, "") for w in args.who)   # two-line row names: the measure further out
        fig.align_ylabels(axes[:, 0])
        fig.supylabel(("Mini-Batch \u2212 Population Sharpe" if pooled and not args.level else "Mini-Batch Sharpe") + span, fontsize=size,
                      x=-0.085 if two else -0.03,
                      y=(axes[0, 0].get_position().y1 + axes[-1, 0].get_position().y0) / 2)
    top = axes[0, 0].get_position().y1
    handles = [Line2D([], [], color=ARMS[a][0], marker=ARMS[a][1], ms=5, mec="white", mew=0.7, lw=1.5) for a in files]
    names = [ARMS[a][2] + ("" if grid else ": Mini-Batches") for a in files]
    if not pooled or args.level:                                  # pooled differences: the dashed line is 0, no bias -- not in the legend
        handles.append(Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2))))
        names.append("Population")
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, top + (0.06 if not grid and len(args.who) > 1 else 0.01)),
               ncol=3 if len(names) == 3 else 2, frameon=False, fontsize=size, columnspacing=1.0, handlelength=1.8)   # as the ablation figures'
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["arm"])
        w.writeheader()
        w.writerows(rows)
    save_figure(fig, str(out))
    print(f"-> {out}.pdf, .png, .csv")


if __name__ == "__main__":
    main()
