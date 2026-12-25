"""The context-length ablation: how many earlier trading days each method reads besides the day so far.

The reported models read the day so far and the 2 trading days before it (--days-back 2; run names ..._day_b2t). Here
every method is trained again with 0, 1 and 5 earlier days (..._day_b0t, ..._day_b1t, ..._day_b5t; 0: the day so far
alone), everything else as reported:
the fold's encoder and sets, the World Model's predictor and the Frozen Return's return model with their three policy
heads, the Supervised (Sharpe) transformer. ONE model a method, year and context length (seed 0); the 2-day point is
the reported models' seed 0, so every point of a line is one model a year.

Left the Sharpe ratio after costs of the 15-minute windows' profits, right the share of decisions traded, against the
earlier days read; a point is the mean over the test years. Both axes are linear and cover the lines' own range (not
from zero, and not the other figures' log scale for % Traded): the lines are nearly flat and the differences between
context lengths are what the figure is for. Only the years in which every method has every context length enter
(the years differ several-fold in level); while years are missing the Sharpe axis says so.

The grades are read as every figure reads them (plot_flops_shift.py: the minimum position, CFWM_SAMPLE=liquid for the
liquid sample); liquid_sweeps.py --what context writes them for the 0-, 1- and 5-day models.

  uv run --no-sync python scripts/v2/plot_context.py [--years 2015 ... 2024]
      -> plots/paper/fig_context[_liquid] (.pdf, .png), plots/v2/ablation_context[_liquid].csv
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import plot_flops_shift as fs
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from style import apply_style, save_figure

ARMS = {"wm": ("tab:red", "o", "World Model"), "frozen": ("tab:green", "^", "Frozen Return"),
        "sup": ("tab:blue", "s", "Supervised (Sharpe)")}
BACK = (0, 1, 2, 5)                                             # earlier days read; 2 is the reported setting
HEAD = "wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1{feat}_p10_dyn"
PAD = 0.18                                                      # an axis runs this share of the lines' range past them


def grade(arm: str, year: str, back: int) -> tuple[float, float] | None:
    """(15-minute Sharpe, % traded) of the method's seed-0 model with `back` earlier days, or None when it is not in."""
    B = fs.base(year).replace("_day_b2t", f"_day_b{back}t")
    if arm == "sup":
        f = fs.RES / "sharpe_transformer" / f"{B}_fl_scratchshr10_p38_d16_lr2p5e-4_s2960{fs.SUP_DYN}" / "result.json"
        if not f.exists():
            return None
        g = json.loads(f.read_text())["test"]
        return g["sharpe_win"], 100 * fs.traded(g)
    tag, feat = ("sh10n10", "") if arm == "wm" else ("supt_sh38n38", "_hidpc64f")
    f = fs.RES / "sharpe_decoder" / f"{B}_{tag}_{HEAD.format(feat=feat)}.json"
    if not f.exists():
        return None
    seeds = (json.loads(f.read_text())["years"].get(str(year)) or {}).get("seeds")
    if not seeds:
        return None
    return float(np.mean([s["sharpe_win"] for s in seeds])), 100 * float(np.mean([fs.traded(s) for s in seeds]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", default=[str(y) for y in range(2015, 2025)])
    ap.add_argument("--out")
    args = ap.parse_args()
    args.out = args.out or str(fs.ROOT / f"plots/paper/fig_context{fs.SUFFIX}")
    data = {arm: {y: {b: grade(arm, y, b) for b in BACK} for y in args.years} for arm in ARMS}
    whole = [y for y in args.years if all(data[a][y][b] is not None for a in ARMS for b in BACK)]
    rows = []
    print("15-minute Sharpe after costs at % traded, by earlier days of context (one model a cell; * = reported setting)")
    for arm, (_, _, name) in ARMS.items():
        print(name)
        for b in BACK:
            cells = [data[arm][y][b] for y in args.years]
            print(f"  {b} day{'s' if b != 1 else ' '}{'*' if b == 2 else ' '}  "
                  + "   ".join(f"{y}: " + (f"{c[0]:6.2f} at {c[1]:.2f}%" if c else f"{'-':>15s}") for y, c in zip(args.years, cells)))
            rows += [{"arm": name, "year": y, "days_back": b, "sharpe_15min": f"{c[0]:.2f}", "traded_pct": f"{c[1]:.3f}"}
                     for y, c in zip(args.years, cells) if c]
    mean = {arm: np.array([np.mean([data[arm][y][b] for y in whole], axis=0) for b in BACK]) if whole else np.zeros((0, 2))
            for arm in ARMS}
    print(f"mean over {len(whole)} of {len(args.years)} years ({' '.join(whole) or 'none'})")
    for arm, (_, _, name) in ARMS.items():
        if len(mean[arm]):
            print(f"  {name:20s} " + "   ".join(f"{b} back: {m[0]:5.2f} at {m[1]:.2f}%" for b, m in zip(BACK, mean[arm])))

    apply_style()
    size = plt.rcParams["xtick.labelsize"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH, 2.0), gridspec_kw={"wspace": 0.5})
    for k, a in enumerate(axes):
        for arm, (col, mk, _) in ARMS.items():
            if len(mean[arm]):
                a.plot(BACK, mean[arm][:, k], color=col, lw=1.5, marker=mk, ms=4, mec="white", mew=0.6, zorder=3)
        v = np.concatenate([m[:, k] for m in mean.values() if len(m)] or [np.array([0.0, 1.0])])
        a.set_ylim(v.min() - PAD * np.ptp(v), v.max() + PAD * np.ptp(v))
        a.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))   # no tick needs a third decimal
        a.grid(False)
        a.set_xticks(BACK)
        a.set_xlim(BACK[0] - 0.5, BACK[-1] + 0.5)
        a.set_xlabel("Previous Days of Context", fontsize=size)
        a.tick_params(axis="both", labelsize=size)
    span = "" if len(whole) == len(args.years) else fs.some_years(whole, args.years)
    axes[0].set_ylabel("Net Sharpe" + span, fontsize=size)
    axes[1].set_ylabel("% Traded", fontsize=size)
    fig.legend([Line2D([], [], color=c, marker=m, ms=5, mec="white", mew=0.7, lw=1.5) for c, m, _ in ARMS.values()],
               [n for _, _, n in ARMS.values()], loc="lower center", bbox_to_anchor=(0.5, 0.88), ncol=3, frameon=False,
               fontsize=size, columnspacing=1.0, handlelength=1.8)
    save_figure(fig, args.out)
    out = fs.ROOT / f"plots/v2/ablation_context{fs.SUFFIX}.csv"
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"-> {args.out}.png, {out}")


if __name__ == "__main__":
    main()
