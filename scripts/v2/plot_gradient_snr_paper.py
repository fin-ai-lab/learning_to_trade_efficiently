"""The paper's gradient signal-to-noise figure, in the look of fig_years_test and fig_compute (plot_shift_years.py,
plot_flops_shift.py): two panels by test year, the signal-to-noise ratio of ONE training step's gradient (the squared
length of the average gradient over the variance of one step's gradient around it), every step 128 whole days of data
(gradient_snr_probe.py's files, the statistics from gradient_snr_analyze.py).

  left, start of training   the same untrained transformer under the world model's loss (the error of the latent
                            forecast), under the supervised model's (the Sharpe ratio after costs) and under the
                            frozen return model's (the pairwise rank loss of the traded return, a fresh linear head);
                            and each policy head as its training starts, which is later: built on the fold's trained
                            frozen model (the world model's predictor; the return model) from the ridge readout of
                            what it reads, before its first step (the Sharpe ratio after costs, at the full cost)
  right, end of training    the fold's reported models: the world model's predictor (latent forecast error), the
                            return model (rank loss), the policy head on each of the two frozen models and the
                            supervised model (the Sharpe ratio after costs)

The cost of the Sharpe-loss lines is the one the reported models were trained at (plot_flops_shift.COST): each
stock-day's measured share of the quoted spread, the probes on the models trained at it; with
CFWM_COST=flat the flat half of the spread and that setting's models. The lines whose loss has no cost in it (the world
model's, the return model's) are the same probes in both. Until a fold's probes at the measured cost are in, its
Sharpe-loss points are left out.

The shaded band is the probe's 95% interval (a thin bar where a year has no neighbour); an arrow pointing down is a
probe whose signal could not be told from zero (it starts at the interval's upper end; it runs down the whole panel
where the interval has no upper end inside it). A fold that has not been
probed leaves a gap in the line. 2014, the validation year, has a hollow marker. Reads the probe files; writes only
the figure (plots/paper/fig_gradient_snr) and its numbers (plots/v2/gradient_snr.csv).

The supervised model's ratio is of its whole gradient: the transformer's and its trade head's parameters together
(WHOLE: the probe's two Gram matrices added), as the paper's (theta, phi) says; the return model's likewise (the
transformer and the linear head that scores its output). The transformer alone is within 2.5%
of it at every point but 2022 at the end (0.089 against 0.077).

At the flat cost one point leaves steps out (WITHOUT_DAY; the csv's note column says so): the 2023 fold's trained
supervised model has
a gradient about 70 times the usual size, always in the same direction and almost all of it in the input embedding
and the first layer, on every step whose 128 days include the training day 2020-12-11 (19 of 192; one of them 35,000
times, which alone made the signal impossible to tell from zero). The point is the estimate over the other 173 steps:
steps are left out by the day they hold, never by the size of their gradient. No other fold's model and no other
probe of that fold reacts to the day.

  uv run --no-sync python scripts/v2/plot_gradient_snr_paper.py [--out plots/paper/fig_gradient_snr]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "plots")]
import gradient_snr_analyze as A  # noqa: E402
import plot_flops_shift as fs  # noqa: E402
import gradient_snr_stats as GS  # noqa: E402
from style import apply_style, save_figure  # noqa: E402

WIDTH = 5.5                       # the paper's text width in inches
YEARS = list(range(2014, 2025))
DAYS = 128                        # every probe's step: whole days of data
GREY = "#888888"
# series -> (probe condition, parameter group, colour, marker, line, panel, its name)
SERIES = {
    "wm_start": ("P_mse", "transformer", "tab:red", "o", "-", 0, "World Model"),
    "sup_start": ("P_sharpe", "transformer", "tab:blue", "s", "-", 0, "Supervised"),
    "head_start": ("C0", "head", "#7f1d1d", "D", "--", 0, "Policy Head"),
    "wm_end": ("A", "transformer", "tab:red", "o", "-", 1, "World Model"),
    "head_end": ("C", "head", "#7f1d1d", "D", "--", 1, "Policy Head"),
    "sup_end": ("B", "transformer", "tab:blue", "s", "-", 1, "Supervised"),
    "fr_start": ("R0", "transformer", "tab:green", "^", "-", 0, "Frozen Return"),
    "frhead_start": ("H0", "head", "#14532d", "v", "--", 0, "Frozen Return Policy Head"),
    "fr_end": ("R", "transformer", "tab:green", "^", "-", 1, "Frozen Return"),
    "frhead_end": ("H", "head", "#14532d", "v", "--", 1, "Frozen Return Policy Head"),
}
# the legend's entries and their names there (the csv keeps the names above: other scripts read them)
LEGEND = {"wm_end": "World Model", "fr_end": "Frozen Return", "sup_end": "Supervised (Sharpe)",
          "head_end": "Policy Head (World Model)", "frhead_end": "Policy Head (Frozen Return)"}
# the series whose loss has no trading cost in it (the latent forecast's error; the rank loss of the traded return).
# The others are the Sharpe ratio after costs: probed at the cost of the setting drawn (A.FULL), on its models
NO_COST = ("wm_start", "wm_end", "fr_start", "fr_end")
WHOLE = ("sup_start", "sup_end", "fr_start", "fr_end")   # the series whose ratio is of transformer + head together
# (fold, series) -> a training day whose steps are left out (see above): a property of one model, so by cost setting
WITHOUT_DAY = {} if fs.DYN else {(2023, "sup_end"): "2020-12-11"}
PANELS = ("Signal-to-Noise, Start", "Signal-to-Noise, End")       # of training: the y labels
LIMS = [[1, 3000], [0.01, 1]]     # the panels' y ranges; main() moves a top (a bottom) to the next power of ten
#                                   when a resolved point's interval ends above (below) it: nothing drawn is cut off


def probe(rows, key: str):
    """One series' 128-day probe of a fold at the full cost (the probe with the most steps where several)."""
    cond, grp = SERIES[key][:2]
    best = None
    for r in rows:
        if (r["condition"], r["parameter_group"], r["sampler"], r["batch_size_days"]) == (cond, grp, "whole", DAYS) \
                and A.full_cost(r) and r["probe"].split("_")[0] in ("fold", "pilot") \
                and re.search(r"_(s0|w0|w0d0|r0|r0d0)_", r["probe"]) \
                and (best is None or r["K"] > best["K"]):       # no side checks (native_, check_, conf_); seed 0
            best = r
    return best


def gram(fold: int, r: dict, key: str):
    """The probe's Gram matrix of the series' gradients (transformer + trade head for WHOLE), its metadata, its file."""
    f = str(A.OUTD / str(fold) / r["probe"])                    # the name has a dot in it: no with_suffix
    m, z = json.loads(Path(f + ".json").read_text()), np.load(f + ".npz")
    Q = z[f"gram|{SERIES[key][1]}|all"]
    return (Q + z["gram|head|all"] if key in WHOLE else Q), m, z


def whole(fold: int, r: dict, key: str) -> dict:
    """The probe's statistics of the gradient in the transformer and the trade head together."""
    Q = gram(fold, r, key)[0]
    s = GS.summarize(Q, r["batch_size_days"])
    return r | {k: s[k] for k in ("snr", "snr_ci_low", "snr_ci_high", "rho_eff", "status")}


def without_day(fold: int, r: dict, key: str, day: str) -> dict:
    """The probe's statistics over the steps whose days do not include ``day`` (the same estimator on fewer steps)."""
    Q, m, z = gram(fold, r, key)
    keep = np.where(~(z["days"] == m["day_stems"].index(day)).any(1))[0]
    s = GS.summarize(Q[np.ix_(keep, keep)], r["batch_size_days"])
    return r | {k: s[k] for k in ("snr", "snr_ci_low", "snr_ci_high", "rho_eff", "status")} | {
        "K": len(keep), "note": f"without the {len(Q) - len(keep)} of {len(Q)} steps whose days include {day}"}


def ok(r) -> bool:
    return r is not None and r["status"] == "resolved" and math.isfinite(r["snr"])


def draw(ax, data, key, out):
    _, _, col, mk, ls, panel, name = SERIES[key]
    x = np.array(YEARS)
    v = np.array([[r[k] if ok(r := data.get(y, {}).get(key)) else np.nan for k in ("snr", "snr_ci_low", "snr_ci_high")]
                  for y in YEARS])
    v[:, 1] = np.maximum(v[:, 1], 1e-9)
    val = x == 2014
    ax.fill_between(x, v[:, 1], v[:, 2], color=col, alpha=0.18, lw=0, zorder=2)
    ax.plot(x, v[:, 0], color=col, lw=1.5, ls=ls, zorder=3)
    ax.plot(x[~val], v[~val, 0], marker=mk, ms=4, color=col, mec="white", mew=0.6, ls="none", zorder=4)
    ax.plot(x[val], v[val, 0], marker=mk, ms=4.5, color="white", mec=col, mew=1.1, ls="none", zorder=5)
    for i, y in enumerate(YEARS):
        r = data.get(y, {}).get(key)
        if r is None:
            continue
        alone = not any(0 <= j < len(YEARS) and np.isfinite(v[j, 0]) for j in (i - 1, i + 1))
        if ok(r) and alone:                                     # no neighbour, so no band: the interval as a bar
            ax.plot([y, y], v[i, 1:], color=col, lw=0.8, alpha=0.6, zorder=2)
        elif not ok(r) and r["snr_ci_high"] and r["snr_ci_high"] > 0:
            lo, hi = LIMS[panel]
            top = min(r["snr_ci_high"], hi)                    # an interval that ends above the panel starts at its edge
            full = top >= hi                                    # ... and then runs down the whole panel, behind the lines
            ax.annotate("", xy=(y, lo * 1.12 if full else top * 0.3), xytext=(y, top), zorder=1.5 if full else 4,
                        arrowprops={"arrowstyle": "-|>", "color": col, "lw": 0.9, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})
        out.append({"panel": ("start", "end")[panel] + " of training", "model": name, "test_year": y,
                    "step": f"{DAYS} whole days", "snr": f"{r['snr']:.4g}", "snr_ci_low": f"{r['snr_ci_low']:.4g}",
                    "snr_ci_high": f"{r['snr_ci_high']:.4g}", "days_for_signal_equals_noise": f"{r['rho_eff']:.4g}" if ok(r) else "",
                    "status": r["status"], "steps_in_probe": r["K"], "probe": r["probe"], "note": r.get("note", "")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="plots/paper/fig_gradient_snr")
    ap.add_argument("--csv", default="plots/v2/gradient_snr.csv")
    args = ap.parse_args()
    folds = [y for y in YEARS if (A.OUTD / str(y)).is_dir()]
    data = {y: {k: probe(rows, k) for k in SERIES} for y in folds for rows in [A.rows_of(A.load([y]))[0]]}
    for y in folds:
        for key in WHOLE:
            if data[y].get(key):
                data[y][key] = whole(y, data[y][key], key)
    for (y, key), day in WITHOUT_DAY.items():
        if data.get(y, {}).get(key):
            data[y][key] = without_day(y, data[y][key], key, day)
    series = [k for k in SERIES if any(data[y].get(k) for y in folds)]      # a line no fold has yet is not drawn
    done = [y for y in folds if all(data[y].get(k) for k in series)]
    apply_style()
    size = plt.rcParams["xtick.labelsize"]                      # every piece of text at the tick labels' size
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.0), gridspec_kw={"wspace": 0.5})
    out = []
    for key in series:                                          # before drawing: draw() reads LIMS
        tops = [r["snr_ci_high"] for y in YEARS if (r := data.get(y, {}).get(key)) is not None and ok(r)]
        if tops and max(tops) > LIMS[SERIES[key][5]][1]:
            LIMS[SERIES[key][5]][1] = 10.0 ** np.ceil(np.log10(max(tops)))
        lows = [r["snr_ci_low"] for y in YEARS if (r := data.get(y, {}).get(key)) is not None and ok(r)]
        if lows and min(lows) < LIMS[SERIES[key][5]][0]:
            LIMS[SERIES[key][5]][0] = 10.0 ** np.floor(np.log10(min(lows)))
    for key in series:
        draw(axes[SERIES[key][5]], data, key, out)
    decades = [[10.0 ** e for e in range(int(np.ceil(np.log10(lo))), int(np.floor(np.log10(hi))) + 1)] for lo, hi in LIMS]
    for a, lab, lim, ticks in zip(axes, PANELS, LIMS, decades):
        a.set_yscale("log")
        a.set_ylim(*lim)
        a.set_yticks(ticks)
        a.set_yticklabels([f"{t:,g}" for t in ticks])
        a.minorticks_off()
        a.grid(False)
        a.set_xlim(2013.5, 2024.5)
        a.set_xticks(range(2014, 2025, 3))                      # labelled: 2014, 2017, 2020, 2023
        a.set_xticks(YEARS, minor=True)
        a.tick_params(axis="x", which="minor", length=2)
        a.set_xlabel("Test Year", fontsize=size)
        a.set_ylabel(lab, fontsize=size)
        a.tick_params(axis="both", labelsize=size)
    if not any(k not in NO_COST for k in series):               # the lines of the Sharpe loss: not probed at this cost
        axes[1].text(0.97, 0.06, "Sharpe-loss lines:\nnot probed yet", transform=axes[1].transAxes, ha="right", va="bottom",
                     fontsize=size, style="italic", color=GREY)
    elif len(done) < len(YEARS):
        axes[1].text(0.97, 0.06, "runs in progress", transform=axes[1].transAxes, ha="right", va="bottom", fontsize=size,
                     style="italic", color=GREY)
    def handle(k):
        return Line2D([], [], color=SERIES[k][2], marker=SERIES[k][3], ms=5, mec="white", mew=0.7, lw=1.5, ls=SERIES[k][4])

    third = "fr_end" in series or "fr_start" in series          # the frozen return arm's lines are in
    if not third:
        keys = ["wm_end", "head_end", "sup_end"]
        fig.legend([handle(k) for k in keys], [SERIES[k][6] for k in keys], loc="lower center", bbox_to_anchor=(0.5, 0.88),
                   ncol=3, frameon=False, fontsize=size, columnspacing=1.2, handlelength=2.2)
    else:                                                       # two rows: the three models, then the two policy heads
        kw = {"loc": "lower center", "frameon": False, "fontsize": size, "columnspacing": 1.2, "handlelength": 2.2}
        fig.legend([handle(k) for k in ("wm_end", "fr_end", "sup_end")], [LEGEND[k] for k in ("wm_end", "fr_end", "sup_end")],
                   bbox_to_anchor=(0.5, 0.96), ncol=3, **kw)
        fig.legend([handle(k) for k in ("head_end", "frhead_end")], [LEGEND[k] for k in ("head_end", "frhead_end")],
                   bbox_to_anchor=(0.5, 0.87), ncol=2, **kw)
    save_figure(fig, args.out)
    if out:
        with open(ROOT / args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    for r in out:
        print(f"  {r['test_year']} {r['panel']:17s} {r['model']:25s} {r['snr']:>8s} [{r['snr_ci_low']}, {r['snr_ci_high']}] {r['status']}")
    print(f"folds with every line: {done or 'none'}; folds read: {folds} -> {args.out}.png, {args.csv}")


if __name__ == "__main__":
    main()
