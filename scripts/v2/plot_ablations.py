"""The ablations on the last four test years (2021-2024), every arm at settings other than its reported one, nothing
tuned: each fold's encoder, sets and (for the policy-head arms) frozen model are the reported ones; only the last
trained stage is trained again.

  --what batch   the days in a training step, with the steps changed so that the days seen stay the same
                 (policy heads: days x steps = 256,000, the reported 128 x 2,000; supervised from scratch:
                 47,360, the reported 16 x 2,960). x: days in a step (log scale).
  --what cost    the cost charged in training and in the grade, a flat share of the quoted spread (0.25, 0.5 and
                 0.75; CFWM_COST=flat only), each arm at its reported days and steps. x: the cost.

Left the Sharpe ratio after costs of the 15-minute windows' profits, right the share of 15-minute windows traded
(log above 0.01%, linear below, as in the per-year figure). One line an arm:

  World Model                           the fold's three 10-pass predictors, three policy heads each
  Frozen Return                         the same policy head on a frozen supervised return model (--frozen <tag>:
                                        the run tag after the fold's base name, e.g. supt_sh20; --frozen-ridge the
                                        fit that names the layer, ridge_last or ridge_last_hidpc64f)
  Supervised (Sharpe)                   the trade transformer from scratch on 38 sets, three seeds

A point is the mean over --years of each year's mean over its seeds; the band runs from the lowest to the highest
seed (seed k = the mean over the years of every year's k-th seed that is in, so a year still missing seeds only
narrows the band; for a policy-head arm a seed is a frozen model: the mean of its three policy heads). The lines are means over the years done for all -- the years in which
every arm drawn has every setting of its sweep (the years differ several-fold in level, so a mean over some of them is
not comparable) -- and while years are missing the Sharpe axis says so ("Net Sharpe (Most Years)", under half of
them the years themselves; with every year in it is "Net Sharpe" alone); the printout lists every year, seed
count and setting that is in, and --by-year draws one Sharpe panel a year instead.

  uv run --no-sync python scripts/v2/plot_ablations.py --what batch [--years 2021 2022 2023 2024] [--by-year]
  uv run --no-sync python scripts/v2/plot_ablations.py --what cost
      -> plots/paper/fig_ablation_batch | fig_ablation_cost (.pdf, .png), plots/v2/ablation_<what>.csv

CFWM_SAMPLE=liquid: the same models' sizes graded on liquid stock-days alone (liquid_grades.py; the sweep's settings
through liquid_sweeps.py) -> fig_ablation_batch_liquid, ablation_batch_liquid.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re

import numpy as np
import plot_flops_shift as fs
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from style import apply_style, save_figure

ARMS = {"wm": ("tab:red", "o", "World Model"), "frozen": ("tab:green", "^", "Frozen Return"),
        "sup": ("tab:blue", "s", "Supervised (Sharpe)")}
# the batch figure varies the POLICY HEAD's step (the frozen model under it is the reported one), so its two policy-head
# arms carry the gradient figure's policy-head names, colours, markers and dashes (plot_gradient_snr_paper.py SERIES)
DRAW = {"cost": {a: (c, m, "-", n) for a, (c, m, n) in ARMS.items()},
        "batch": {"wm": ("#7f1d1d", "D", "--", "Policy Head (WM)"), "frozen": ("#14532d", "v", "--", "Policy Head (FR)"),
                  "sup": ("tab:blue", "s", "-", "Supervised")}}   # with " (Sharpe)" the row is wider than the figure
REPORTED = {"wm": (128, 2000), "frozen": (128, 2000), "sup": (16, 2960)}       # days in a step, steps
LIN = 0.01                                                                     # % of windows: linear below, log above
COST = "dyn" if fs.DYN else 0.5                                                # the reported cost: a setting's first entry
# under the dynamic EFQ the batch sweep is every test year, ONE first-stage seed a setting (the reported
# setting has its three), and these are the settings a year needs to be in an arm's line: days in a step
SWEEP = {"wm": (4, 8, 16, 32, 64, 128, 256), "frozen": (4, 8, 16, 32, 64, 128, 256), "sup": (4, 16, 64, 256)}


def policy_heads(year, tag: str, ridge: str) -> dict:
    """(cost, days, steps) -> seeds x (Sharpe, % traded) of the policy heads on the fold's frozen models <base>_<tag>
    [_seed1, _seed2]. The reported file of a setting is taken before its rerun (_abl)."""
    out, B = {}, fs.base(year)
    for k, sd in enumerate(("", "_seed1", "_seed2")):
        got = {}
        for f in sorted((fs.RES / "sharpe_decoder").glob(f"{B}_{tag}{sd}_wf5_efq*_sharpe_b1*_p10*.json"), key=lambda p: p.name.endswith("_abl.json")):
            if not re.fullmatch(r".*_p10_dyn(_abl)?\.json" if fs.DYN else r".*_p10(_abl)?\.json", f.name):
                continue
            j = json.loads(f.read_text())
            a, y = j["args"], j["years"].get(str(year))
            if not y or not y.get("seeds") or a["ridge"] != ridge or a["loss"] != "sharpe" or a["ramp"] != 0.1 or a.get("stats") \
                    or bool(a.get("efq_by")) != fs.DYN:
                continue
            key = (COST if fs.DYN else float(a["efq"]), int(a["days"]), int(a["steps"]))
            got.setdefault(key, [np.mean([s["sharpe_win"] for s in y["seeds"]]), 100 * np.mean([fs.traded(s) for s in y["seeds"]])])
        for key, v in got.items():
            out.setdefault(key, {})[k] = v
    return out


def supervised(year) -> dict:
    """The same for the supervised model from scratch on 38 sets (a seed is a run)."""
    out, B = {}, fs.base(year)
    for d in (fs.RES / "sharpe_transformer").glob(f"{B}_fl_scratchshr10_p38_d*_lr2p5e-4_s*"):
        m = re.fullmatch(rf"{B}_fl_scratchshr10_p38_d(\d+)_lr2p5e-4_s(\d+)(?:_efq([\d.]+))?"
                         + (fs.SUP_DYN if fs.DYN else "") + r"(?:_s(\d))?", d.name)   # dynamic EFQ: the ramp-0.5 runs only
        if not m or not (d / "result.json").exists():
            continue
        j = json.loads((d / "result.json").read_text())
        key = (COST if fs.DYN else float(m.group(3) or 0.5), int(m.group(1)), int(m.group(2)))
        out.setdefault(key, {})[int(m.group(4) or 0)] = [j["test"]["sharpe_win"], 100 * fs.traded(j["test"])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["batch", "cost"], required=True)
    ap.add_argument("--years", nargs="+", default=None, help="the test years the mean is over (default: 2015-2024 under "
                    "the dynamic EFQ, 2021-2024 at the flat cost, where the sweeps were run on those years only)")
    ap.add_argument("--frozen", default=None, help="the frozen return models' tag (supt_sh20): draws the third arm")
    ap.add_argument("--frozen-ridge", default="ridge_last")
    ap.add_argument("--by-year", action="store_true", help="one Sharpe panel a year instead of the mean over the years")
    ap.add_argument("--out")
    args = ap.parse_args()
    args.years = args.years or ([str(y) for y in range(2015, 2025)] if fs.DYN else ["2021", "2022", "2023", "2024"])
    if fs.DYN and args.what == "cost":
        raise SystemExit("the cost figure is of the flat cost only (a share of the spread): CFWM_COST=flat")
    args.out = args.out or f"plots/paper/fig_ablation_{args.what}" + ("_years" if args.by_year else "") + fs.SUFFIX
    data = {}                                                   # arm -> year -> setting -> seed -> (Sharpe, % traded)
    for y in args.years:
        data.setdefault("wm", {})[y] = policy_heads(y, "sh10n10", "ridge_last")
        if args.frozen:
            data.setdefault("frozen", {})[y] = policy_heads(y, args.frozen, args.frozen_ridge)
        data.setdefault("sup", {})[y] = supervised(y)

    def keep(arm, key) -> bool:                                 # the settings on this figure's axis
        cost, days, steps = key
        if args.what == "cost":
            return (days, steps) == REPORTED[arm]
        return cost == COST and days * steps == REPORTED[arm][0] * REPORTED[arm][1]

    def xof(key) -> float:
        return key[0] if args.what == "cost" else key[1]

    rows = []
    print("15-minute Sharpe after costs at % of windows traded (the mean of the seeds in; n seeds)")
    for arm, by_year in data.items():
        print(ARMS[arm][2])
        for key in sorted({k for d in by_year.values() for k in d if keep(arm, k)}, key=xof):
            cells = []
            for y in args.years:
                v = np.array(list(by_year[y].get(key, {}).values()))
                cells.append(f"{v[:, 0].mean():6.2f} at {v[:, 1].mean():.2f}% ({len(v)})" if len(v) else f"{'-':>20s}")
                if len(v):
                    rows.append({"arm": ARMS[arm][2], "year": y, "cost": key[0], "days_in_step": key[1], "steps": key[2], "seeds": len(v),
                                 "sharpe_15min": f"{v[:, 0].mean():.2f}", "traded_pct": f"{v[:, 1].mean():.3f}",
                                 "each_seed": " / ".join(f"{s:.2f}" for s in v[:, 0])})
            print(f"  cost {key[0]}, {key[1]:4d} days x {key[2]:6,d} steps" + ("*" if key == (COST,) + REPORTED[arm] else " ") + "  "
                  + "   ".join(f"{y}: {c}" for y, c in zip(args.years, cells)))
    print("* the reported setting")

    def line(arm, years) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """x, and mean / lowest seed / highest seed x (Sharpe, % traded), over the settings every year has."""
        by_year = data[arm]
        if not years:
            return (np.zeros(0),) * 4
        keys = sorted({k for k in by_year[years[0]] if keep(arm, k) and all(k in by_year[y] for y in years)}, key=xof)
        mean, lo, hi = [], [], []
        for key in keys:
            mean.append(np.mean([np.mean(list(by_year[y][key].values()), axis=0) for y in years], axis=0))
            runs = [[by_year[y][key][k] for k in sorted(by_year[y][key])] for y in years]   # a year's seeds that are in, in order
            per = np.array([np.mean([r[k] for r in runs], axis=0) for k in range(min(map(len, runs)))])
            lo.append(per.min(0)); hi.append(per.max(0))
        return np.array([xof(k) for k in keys]), np.array(mean), np.array(lo), np.array(hi)

    apply_style()
    size = plt.rcParams["xtick.labelsize"]
    panels = [(ax_years, k) for ax_years in ([[y] for y in args.years] if args.by_year else [args.years]) for k in ((0,) if args.by_year else (0, 1))]
    fig, axes = plt.subplots(1, len(panels), figsize=(fs.WIDTH, 2.0 if not args.by_year else 1.7),
                             gridspec_kw={"wspace": 0.5 if not args.by_year else 0.42})
    drawn, top, short = [], 0.0, {}

    def swept(arm, years) -> list:
        """The years an arm's line is the mean over. Dynamic EFQ, batch: the years in which EVERY arm drawn has every
        setting of its sweep (every point of every line is over the same years: the years differ several-fold in
        level, so lines over different years would not compare); otherwise the years asked for."""
        if not (fs.DYN and args.what == "batch"):
            return years
        arms = [a for a in DRAW[args.what] if a in data]
        return [y for y in years if all({k[1] for k in data[a][y] if keep(a, k)} >= set(SWEEP[a]) for a in arms)]

    for a, (years, k) in zip(np.atleast_1d(axes), panels):
        for arm, (col, mk, ls, name) in DRAW[args.what].items():
            if arm not in data:
                continue
            got = swept(arm, years)
            if len(got) < len(years):
                short[arm] = got
            x, mean, lo, hi = line(arm, got)
            if not len(x):
                continue
            a.fill_between(x, lo[:, k], hi[:, k], color=col, alpha=0.18, lw=0, zorder=2)
            a.plot(x, mean[:, k], color=col, lw=1.5, ls=ls, marker=mk, ms=4, mec="white", mew=0.6, zorder=3)
            if k == 1:
                top = max(top, hi[:, 1].max())
            if arm not in drawn:
                drawn.append(arm)
        a.grid(False)
        if args.what == "batch":
            a.set_xscale("log", base=2)
            a.set_xticks([4, 16, 64, 256])
            a.set_xticks([8, 32, 128], minor=True)
            a.set_xticklabels(["4", "16", "64", "256"])
            a.set_xticklabels([], minor=True)
            a.set_xlim(2.8, 360)
            a.set_xlabel("Days in a Step", fontsize=size)
        else:
            a.set_xticks([0.25, 0.5, 0.75])
            a.set_xlim(0.18, 0.82)
            a.set_xlabel("Cost (Share of Spread)", fontsize=size)
        a.tick_params(axis="both", labelsize=size)
        if args.by_year:
            a.set_title(years[0], fontsize=size, pad=3)
        if k == 0:
            a.axhline(0, color="#999999", lw=0.6, zorder=1)
    ax = np.atleast_1d(axes)
    over = min(short.values(), key=len) if short else args.years   # the years the lines are means over: on the Sharpe axis
    span = "" if len(args.years) < 2 or args.by_year or len(over) == len(args.years) else fs.some_years(over, args.years)
    ax[0].set_ylabel("Net Sharpe" + span, fontsize=size)
    if not args.by_year:
        ax[1].set_ylabel("% Traded", fontsize=size)
        hi_lim = 1.8 * max(top, 10 * LIN)
        ax[1].set_yscale("symlog", linthresh=LIN, linscale=1.0)
        ax[1].set_ylim(-0.12 * LIN, hi_lim)
        ticks = [0.0] + [t for t in (0.01, 0.1, 1.0, 10.0) if t <= hi_lim]
        ax[1].set_yticks(ticks)
        ax[1].set_yticklabels([f"{t:g}" for t in ticks])
        ax[1].yaxis.set_minor_locator(plt.NullLocator())
    if short:                                                   # the lines are over the years every arm has whole
        if not any(short.values()):                             # (named on the Sharpe axis; no year whole yet: said)
            ax[0].text(0.97, 0.06, "runs in progress", transform=ax[0].transAxes,
                       ha="right", va="bottom", fontsize=size, style="italic", color="#888888")
        for arm, got in short.items():
            print(f"{ARMS[arm][2]}: the line is over {len(got)} of {len(args.years)} years ({' '.join(got) or 'none'})")
    D = DRAW[args.what]
    drawn = drawn or [a for a in D if a in data]
    fig.legend([Line2D([], [], color=D[a][0], marker=D[a][1], ms=5, mec="white", mew=0.7, lw=1.5, ls=D[a][2]) for a in drawn],
               [D[a][3] for a in drawn], loc="lower center", bbox_to_anchor=(0.5, 0.88 if not args.by_year else 0.92),
               ncol=2 if len(drawn) < 3 else 3, frameon=False, fontsize=size, columnspacing=1.0, handlelength=1.8)
    save_figure(fig, args.out)
    out = fs.ROOT / f"plots/v2/ablation_{args.what}{fs.SUFFIX}.csv"
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"-> {args.out}.png, {out}")


if __name__ == "__main__":
    main()
