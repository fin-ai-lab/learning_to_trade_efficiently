"""The arms year by year, in the reported design (every stage on shifted sets, graded on the shifted test
year; plot_flops_shift.py's docstring): the Sharpe ratio after costs of the 15-minute windows' profits (left) and the
share of 15-minute windows traded (right) in every year, one line an arm, each at the configuration run in every
year. A year's models are trained on its own five years before (walk-forward). The share traded is on a log axis that
is linear from 0 to 0.01% (the arms stop trading in the late years: on a linear axis those years all sit on zero).

--in-sample (the appendix figure) grades each fold's models on their own five training years instead of the year
after: the decoders on all their training days, the supervised model on 250 evenly spaced ones. A point is still
placed at its fold's test year.

  World Model                    the 10-pass predictor on ten shifted sets, the ridge on its forecast, 2,000-step
                                 decoders over the same ten sets (a seed is a predictor: the mean of its three
                                 decoders)
  Frozen Return                  the third arm: the frozen supervised return model of 38 passes on 38 shifted sets,
                                 the ridge on its layer one back, the same 2,000-step policy heads over ten sets
                                 (a seed is a return model: the mean of its three policy heads)
  Supervised (Sharpe)            the trade transformer from scratch, 2,960 steps of 16 days on 38 shifted sets

The printout gives the other two arms' training FLOPs over the world model's, counted on the validation year (3.3x
and 3.7x).

Each arm at its strongest point of the 2014 compute figure. The supervised run at the world model's compute (680 steps
on 9 sets) is not drawn here: it is in the compute figure (plot_flops_shift.py --years).

2014 is the validation year the configurations were chosen on: its markers are hollow. A point is the mean of the
arm's seeds that are in (three when its runs are done), the band runs from the lowest seed to the highest. An arm is
drawn in every year it has at least one seed in; the years not in yet are left empty, with no line across them, and
while a year is short of an arm's three seeds the figure says "runs in progress". --complete draws only the years in
which EVERY arm has its three seeds. The printout is the table: every year's Sharpe and share traded, and the means over the test years that are in
(2015 on). Writes plots/v2/shift_years.csv.

  uv run --no-sync python scripts/v2/plot_shift_years.py [--complete]                -> plots/paper/fig_years_test
  uv run --no-sync python scripts/v2/plot_shift_years.py --in-sample [--complete]    -> plots/paper/fig_years_in_sample
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import plot_flops_shift as fs
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from style import apply_style, save_figure

YEARS = [str(y) for y in range(2014, 2025)]
ARMS = {"wm": ("tab:red", "o", "-", "World Model"), "frozen": ("tab:green", "^", "-", "Frozen Return"),
        "sup": ("tab:blue", "s", "-", "Supervised (Sharpe)")}


LIN = 0.01   # % of windows: the share-traded axis is linear from 0 to this, log above it (so zero has a place on it)


def year(y: str, grade: str = "test") -> dict:
    """The arms' seeds in a year: arm -> seeds x (Sharpe, % traded)."""
    return {"wm": fs.world_model(y, grade)[fs.REPORTED["wm"]]["runs"],
            "frozen": fs.frozen(y, grade)[fs.REPORTED["frozen"]]["runs"],
            "sup": fs.supervised(y, grade)[fs.REPORTED["sup"]]["runs"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--csv")
    ap.add_argument("--complete", action="store_true", help="only the years with both arms' three seeds in")
    ap.add_argument("--in-sample", action="store_true", help="each fold's models graded on their own five training years")
    args = ap.parse_args()
    grade = "train" if args.in_sample else "test"
    args.out = args.out or ("plots/paper/fig_years_in_sample" if args.in_sample else "plots/paper/fig_years_test") + fs.SUFFIX
    args.csv = args.csv or f"plots/v2/shift_years{'_in_sample' if args.in_sample else ''}{fs.SUFFIX}.csv"
    data = {y: year(y, grade) for y in YEARS}
    fl = {a: f(YEARS[0])[fs.REPORTED[a]]["flops"] for a, f in (("wm", fs.world_model), ("frozen", fs.frozen), ("sup", fs.supervised))}
    mult = {a: fl[a] / fl["wm"] for a in ("frozen", "sup")} if all(fl.values()) else {}   # the other arms' compute over the
    # world model's, on the validation year: in the printout (three names with it do not fit a line at the text width)
    full = [y for y in YEARS if all(len(r) == 3 for r in data[y].values())]
    apply_style()
    size = plt.rcParams["xtick.labelsize"]                      # every piece of text at the tick labels' size
    fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH, 2.0), gridspec_kw={"wspace": 0.5})
    rows, top = [], 0.0
    for arm, (col, mk, ls, name) in ARMS.items():
        ys = full if args.complete else [y for y in YEARS if len(data[y][arm])]
        if not ys:
            continue
        x = np.array([int(y) for y in YEARS])                   # a year not in is a gap: no line across it
        stat = [np.array([f(data[y][arm]) if y in ys else [np.nan, np.nan] for y in YEARS]) for f in
                (lambda r: r.mean(0), lambda r: r.min(0), lambda r: r.max(0))]
        mean, lo, hi = stat
        val = x == 2014
        for k, a in enumerate(axes):
            a.fill_between(x, lo[:, k], hi[:, k], color=col, alpha=0.18, lw=0, zorder=2)
            a.plot(x, mean[:, k], color=col, lw=1.5, ls=ls, zorder=3)
            a.plot(x[~val], mean[~val, k], marker=mk, ms=4, color=col, mec="white", mew=0.6, ls="none", zorder=4)
            a.plot(x[val], mean[val, k], marker=mk, ms=4.5, color="white", mec=col, mew=1.1, ls="none", zorder=5)
        top = max(top, np.nanmax(hi[:, 1]))                     # (an arm with no run in yet is not drawn: its legend entry stays)
        for y, m in zip(ys, mean[[YEARS.index(y) for y in ys]]):
            rows.append({"arm": name, "year": y, "seeds": len(data[y][arm]), "sharpe_15min": f"{m[0]:.2f}",
                         "traded_pct": f"{m[1]:.2f}", "each_seed": " / ".join(f"{v:.2f}" for v in data[y][arm][:, 0])})
    for a, lab in zip(axes, ("Train Net Sharpe" if args.in_sample else "Net Sharpe", "% Traded")):
        a.grid(False)
        a.set_xlim(2013.5, 2024.5)
        a.set_xticks(range(2014, 2025, 3))                      # labelled: 2014, 2017, 2020, 2023
        a.set_xticks(range(2014, 2025), minor=True)
        a.tick_params(axis="x", which="minor", length=2)
        a.set_xlabel("Fold (Test Year)" if args.in_sample else "Test Year", fontsize=size)
        a.set_ylabel(lab, fontsize=size)
        a.tick_params(axis="both", labelsize=size)
    axes[0].axhline(0, color="#999999", lw=0.6, zorder=1)
    short = any(len(r) < 3 for d in data.values() for r in d.values())
    hi_lim = (3.0 if short else 1.8) * max(top, 10 * LIN)       # room above the lines for "runs in progress"
    axes[1].set_yscale("symlog", linthresh=LIN, linscale=1.0)   # 0 to LIN takes the room of one decade
    axes[1].set_ylim(-0.12 * LIN, hi_lim)                       # a little under 0: a marker at 0 is drawn whole
    ticks = [0.0] + [t for t in (0.01, 0.1, 1.0, 10.0) if t <= hi_lim]
    axes[1].set_yticks(ticks)
    axes[1].set_yticklabels([f"{t:g}" for t in ticks])
    axes[1].minorticks_off()
    axes[1].set_xticks(range(2014, 2025), minor=True)
    miss = [y for y in YEARS if y not in full]
    if miss:
        note = f"runs in progress:\n{len(full)} of {len(YEARS)} years in" if args.complete else "runs in progress"
        axes[1].text(0.97, 0.94, note, transform=axes[1].transAxes, ha="right", va="top", fontsize=size, style="italic",
                     color="#888888")
    fig.legend([Line2D([], [], color=c, marker=m, ms=5, mec="white", mew=0.7, lw=1.5, ls=ls) for c, m, ls, _ in ARMS.values()],
               [n for *_, n in ARMS.values()], loc="lower center", bbox_to_anchor=(0.5, 0.88), ncol=len(ARMS), frameon=False,
               fontsize=size, columnspacing=1.0, handlelength=1.8)
    save_figure(fig, args.out)
    out = fs.ROOT / args.csv
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("15-minute Sharpe after costs at % of windows traded (the mean of the seeds in; n seeds)")
    print("year   " + "   ".join(f"{n:>36s}" for *_, n in ARMS.values()))
    both = [y for y in YEARS if all(len(data[y][a]) == 3 for a in fs.MAIN)]   # the two first arms' years
    for y in YEARS:
        cells = [f"{data[y][a][:, 0].mean():7.2f} at {data[y][a][:, 1].mean():.2f}% ({len(data[y][a])})" if len(data[y][a])
                 else "-" for a in ARMS]
        print(f"{y}{'*' if y == '2014' else ' '}  " + "   ".join(f"{c:>36s}" for c in cells) + ("" if y in full else "   not complete"))
    for label, ys, arms in (("folds 2015 on" if args.in_sample else "test years in", [y for y in full if y != "2014"], ARMS),
                            ("years with the first and last arm in", [y for y in both if y != "2014"], fs.MAIN)):
        if ys and not (arms is fs.MAIN and both == full):
            cells = [f"{np.mean([data[y][a][:, 0].mean() for y in ys]):7.2f} at {np.mean([data[y][a][:, 1].mean() for y in ys]):.2f}%"
                     if a in arms else f"{'':>16s}" for a in ARMS]
            print(f"mean, {label} ({len(ys)}: {ys[0]}..{ys[-1]}):  " + "   ".join(cells))
    print("* the validation year")
    if mult:
        print("training compute over the world model's (2014): " + ", ".join(f"{ARMS[a][3]} {m:.1f}x" for a, m in mult.items()))
    print(f"-> {Path(args.out).with_suffix('.png')}, {out}")


if __name__ == "__main__":
    main()
