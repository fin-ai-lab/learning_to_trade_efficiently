"""How fast a fold's models go stale: every fold's frozen models graded on every later year, one line a fold.

    uv run scripts/v2/plot_staleness.py                       # plots/paper/fig_staleness.{pdf,png}, plots/v2/staleness.csv
    uv run scripts/v2/plot_staleness.py --floor -10                  # the Net Sharpe axis runs down to -10
    uv run scripts/v2/plot_staleness.py --arms wm frozen

A column of panels an arm; the top row is the 15-minute Sharpe after costs, the bottom
row the share of windows traded. The x axis is the year traded. A LINE is one fold -- the models fitted on the 5
calendar years before the fold's year (encoder, first stage, policy head) -- and it starts, with the arm's marker, at
the fold's own test year and runs on through every later year with the same frozen models, so the markers alone are
the per-year figure's line (every fold in its own year) and each line leaving a marker is what that fold's models did
afterwards. The lines are the arm's colour, lighter the later the fold (--light old: the other way round). The 2014
fold's marker is hollow: 2014 is the validation year. Every point is the mean over the first-stage seeds that are in
(each the mean of its policy heads). The Net Sharpe axis stops at --floor (0): a fold's line ENDS where it
first falls under it -- the Sharpe line leaves the panel there and is not drawn again if a later year is back above
(three lines would be), and the fold's % Traded line stops at the year before. The csv has every number. --stat median: their median (one Supervised (Sharpe) seed of the 2018 fold trades
3-6% of windows at a Sharpe of -100 to -150 in 2021 and 2024, and is all of that fold's zigzag).

Reads the models' grades on other years (grade_other_years.py): v2/sharpe_decoder/<run>_<head>_p10_stale_years.json (World Model),
..._hidpc64f_p10_dyn_years.json (Frozen Return), v2/sharpe_transformer/<run>_stale/years.json (Supervised (Sharpe):
the saved models graded again, train_sharpe_transformer.py --regrade-of; the last fold's own year from its reported
result.json). While a fold has fewer than --seeds first-stage seeds, or a fold from --first (2014) on is missing, the
figure says "runs in progress".

At the measured cost (CFWM_COST=dyn, the default) the later years are graded by
grade_other_years.py --what later, which writes the same files (..._p10_dyn_years.json, <run>_stale/years.json), on all
stock-days and, under v2/liquid/, on the liquid sample. CFWM_SAMPLE=liquid draws the liquid ones:
plots/paper/fig_staleness_liquid, plots/v2/staleness_liquid.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re

import numpy as np
import plot_flops_shift as fs
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from style import apply_style, save_figure

SUP = "_fl_scratchshr10_p38_d16_lr2p5e-4_s2960"                 # the reported Supervised (Sharpe) runs
# the Frozen Return heads drawn: the float32 pass (names with an f; README). The half-precision heads
# ("_hidpc64_") are not read: their features do not reproduce on another GPU (grade_other_years.py)
FR_FEAT = "_hidpc64f_"
LIN = 0.01    # % of windows: the share-traded axis is linear from 0 to this, log above it (as in plot_shift_years.py)
FADE = 0.68   # the lightest line: this far from the arm's colour to white


def load(arm: str) -> dict:
    """{(fold, year): [(sharpe, traded share) of each first-stage seed]}"""
    cells: dict = {}
    if arm == "sup":
        got = set()                                             # the runs with a regrade on other years
        tag = SUP + (fs.SUP_DYN if fs.DYN else "")
        for f in sorted((fs.RES / "sharpe_transformer").glob(f"*{tag}*_stale/years.json")):
            if ("_dyn" in f.parent.name) != fs.DYN:
                continue
            d = json.loads(f.read_text())
            got.add(f.parent.name[:-len("_stale")])
            for y, v in d["years"].items():
                cells.setdefault((int(d["fold"]), int(y)), []).append((v["panel"]["sharpe_win"], fs.traded(v["panel"])))
        for f in sorted((fs.RES / "sharpe_transformer").glob(f"*{tag}*/result.json")):
            d = json.loads(f.read_text())                       # a run without a regrade (the last fold has no later
            y = int(d["args"]["test"][0][:4])                   # year): its own year is the reported run's own grade
            if f.parent.name.split(tag)[1] in ("", "_s1", "_s2") and f.parent.name not in got:
                cells.setdefault((y, y), []).append((d["test"]["sharpe_win"], fs.traded(d["test"])))
        return cells
    # dynamic EFQ: the later years have not been regraded yet; a fold's own year is in the policy heads'
    # ..._p10_dyn_years.json (the concatenated arm's files, _cat_, are not an arm of this figure)
    for f in sorted((fs.RES / "sharpe_decoder").glob("*_p10_dyn_years.json" if fs.DYN else "*_p10_stale_years.json")):
        if "_cat_" in f.name or "_catf_" in f.name or ("_hidpc" in f.name and FR_FEAT not in f.name):
            continue                          # the other precision's Frozen Return heads are never mixed in
        if (FR_FEAT in f.name) != (arm == "frozen"):
            continue
        d = json.loads(f.read_text())
        for y, v in d["years"].items():
            cells.setdefault((int(d["fold"]), int(y)), []).append(
                (np.mean([s["sharpe_win"] for s in v["seeds"]]), np.mean([fs.traded(s) for s in v["seeds"]])))
    if fs.SAMPLE or fs.MINPOS:                # a reported model not graded on other years yet: its own year is in its
        own = re.compile(r".*_b2t_(sh10n10|supt_sh38n38)(_seed\d)?_wf5_efq1_ridge_ramp0\.1_s2000_sharpe_b1(_hidpc64f)?_p10_dyn")
        for f in sorted((fs.RES / "sharpe_decoder").glob("*_p10_dyn.json")):     # result file (liquid_grades.py)
            if not own.fullmatch(f.stem) or (FR_FEAT in f.name) != (arm == "frozen") or f.with_name(f.stem + "_years.json").exists():
                continue
            for y, v in json.loads(f.read_text())["years"].items():
                cells.setdefault((int(y), int(y)), []).append(
                    (np.mean([s["sharpe_win"] for s in v["seeds"]]), np.mean([fs.traded(s) for s in v["seeds"]])))
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["wm", "frozen", "sup"], choices=list(fs.ARMS))
    ap.add_argument("--light", choices=["new", "old"], default="new", help="which folds' lines are the lighter ones")
    ap.add_argument("--stat", choices=["mean", "median"], default="mean", help="a point: this over the first-stage seeds")
    ap.add_argument("--floor", type=float, default=0.0, help="the Net Sharpe axis stops here: a line under it leaves "
                    "the panel (stale models lose down to -74, which left the years above zero no room)")
    ap.add_argument("--seeds", type=int, default=3, help="first-stage seeds of a complete fold")
    ap.add_argument("--first", type=int, default=2014, help="the earliest fold drawn (2014, the validation year)")
    ap.add_argument("--out", default=str(fs.ROOT / f"plots/paper/fig_staleness{fs.SUFFIX}"))
    ap.add_argument("--csv", default=str(fs.ROOT / f"plots/v2/staleness{fs.SUFFIX}.csv"))
    args = ap.parse_args()
    data = {a: load(a) for a in args.arms}
    data = {a: c for a, c in data.items() if c}
    assert data, "no staleness results"
    folds = sorted({f for c in data.values() for (f, _) in c})
    lo, hi = min(folds), max(y for c in data.values() for (_, y) in c)
    grid = list(range(lo, hi + 1))
    partial = lo > args.first or any(len(v) < args.seeds for c in data.values() for v in c.values()) \
        or any((f, y) not in c for c in data.values() for f in grid for y in grid if y >= f)

    apply_style()
    size = plt.rcParams["xtick.labelsize"]                      # every piece of text at the tick labels' size
    fig, axes = plt.subplots(2, len(data), figsize=(fs.WIDTH, 3.3), sharex=True, sharey="row", squeeze=False,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.12})
    rows, top, stat = [], 0.0, getattr(np, args.stat)
    for k, (arm, cells) in enumerate(data.items()):
        col, mk, name = fs.ARMS[arm]
        base = np.array(to_rgb(col))
        for f in grid:
            ys = [y for y in grid if (f, y) in cells]
            if not ys:
                continue
            t = FADE * (f - lo) / max(1, hi - lo)
            c = base + (1 - base) * (t if args.light == "new" else FADE - t)
            m = np.array([[stat([s for s, _ in cells[f, y]]), 100 * stat([e for _, e in cells[f, y]])] for y in ys])
            top = max(top, m[:, 1].max())
            under = np.flatnonzero(m[:, 0] < args.floor)         # the line ends where it first falls under the floor:
            end = int(under[0]) if len(under) else len(ys)      # the Sharpe is drawn into that year (it leaves the
            for r, ax in enumerate(axes[:, k]):                 # panel), the share traded up to the year before
                n = min(len(ys), end + 1) if r == 0 else max(end, 1)
                ax.plot(ys[:n], m[:n, r], color=c, lw=1.2, zorder=3 + (hi - f) * 0.01, solid_capstyle="round")
                if ys[0] == f:                                  # the fold's own year: the arm's marker
                    ax.plot(f, m[0, r], marker=mk, ms=4.5 if f == 2014 else 4, ls="none", zorder=5,
                            clip_on=r == 1 or m[0, 0] < args.floor,   # a marker on the floor is drawn whole
                            **({"color": "white", "mec": c, "mew": 1.1} if f == 2014 else {"color": c, "mec": "white", "mew": 0.6}))
            for y, (sh, tr) in zip(ys, m):
                rows.append({"arm": name, "fold": f, "year": y, "age": y - f, "seeds": len(cells[f, y]),
                             "sharpe_15min": f"{sh:.2f}", "traded_pct": f"{tr:.4f}",
                             "each_seed": " / ".join(f"{s:.2f}" for s, _ in cells[f, y])})
        axes[0, k].set_title(name, fontsize=size, pad=4)
    for ax in axes.ravel():
        ax.grid(False)
        ax.set_xlim(lo - 0.6, hi + 0.6)
        ax.set_xticks([y for y in grid if (y - lo) % 4 == 0])   # labelled: 2014, 2018, 2022 (a label on the last
        # year would run into the next panel's first)
        ax.set_xticks(grid, minor=True)
        ax.tick_params(axis="x", which="minor", length=2)
        ax.tick_params(axis="both", labelsize=size)
    for ax in axes[0]:
        ax.axhline(0, color="#999999", lw=0.6, zorder=1)
    axes[0, 0].set_ylim(bottom=args.floor)                      # the row shares the axis
    hi_lim = 1.8 * max(top, 10 * LIN)
    for ax in axes[1]:
        ax.set_yscale("symlog", linthresh=LIN, linscale=1.0)    # 0 to LIN takes the room of one decade
        ax.set_ylim(-0.12 * LIN, hi_lim)                        # a little under 0: a marker at 0 is drawn whole
        ticks = [0.0] + [t for t in (0.01, 0.1, 1.0, 10.0) if t <= hi_lim]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xticks(grid, minor=True)
    axes[0, 0].set_ylabel("Net Sharpe", fontsize=size)
    axes[1, 0].set_ylabel("% Traded", fontsize=size)
    axes[1, len(data) // 2].set_xlabel("Year Traded", fontsize=size)
    if partial:
        axes[0, -1].text(0.04, 0.05, "runs in progress", transform=axes[0, -1].transAxes, ha="left", va="bottom",
                         fontsize=size, style="italic", color="#888888")
    save_figure(fig, args.out)
    if rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{args.out}: folds {lo}-{max(folds)} on years through {hi}, arms {', '.join(fs.ARMS[a][2] for a in data)}"
          f"{'; runs in progress' if partial else ''}; {args.csv}")


if __name__ == "__main__":
    main()
