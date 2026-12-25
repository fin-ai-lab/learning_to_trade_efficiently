"""Performance against training compute: the Sharpe ratio after costs of the 15-minute windows' profits (left) and
the share of 15-minute windows traded (right) against the training FLOPs spent, a curve an arm. Every point is a
run of that length trained on its own (its learning-rate schedule and its cost ramp are that length's), three seeds
a point; nothing here is a longer run graded along the way.

  World Model   the predictor of 2.5 / 5 / 10 passes over the fold's five training years, a shifted set a pass out
                of the fold's first ten (..._sh2p5, _sh5n5, _sh10n10), the ridge on its forecast, three policy heads
                of 2,000 steps of 128 days whose steps go over the ten sets (the forecasts on every one are in the
                count; results ..._sharpe_b1_p10). A seed is a predictor; its Sharpe is the mean of its three
                heads. The 10-pass point is the reported configuration.
  Supervised    the trade transformer from scratch, 340 / 680 / 1,360 / 2,960 steps of 16 days at lr 2.5e-4 on 5 /
                9 / 18 / 38 shifted sets, so no run reads a set twice (--seed 0-2). 2,960 steps is the reported
                configuration.
  Frozen Return the supervised return model (frozen), the ridge that names the layer read (one layer back, in
                float32: ridge_last_hidpc64f) and three policy heads of 2,000 steps over ten sets, exactly the
                world model's last stage. Three lengths of the return model, each of n passes on n shifted sets:
                10 (..._supt_sh10n10), 19 (..._supt_sh19n19) and the reported 38 (..._supt_sh38n38). Its FLOPs are
                the return model's, the forecasts' and the policy head's, plus encoding the sets it reads.

The line is the mean of a point's seeds, the band its standard error; the large marker is the arm's reported
configuration. FLOPs are the runs' own counts (flops.py) plus the cost of encoding the shifted sets the point reads
(below); the encoder's training, shared by the arms, is not in them.

Encoding the sets (in the FLOPs by default; --no-encoding leaves it out): the frozen encoder's forward pass over
every view of every shifted set a point reads, whole sets -- a view is 0.119 GFLOPs (train_lejepa15.py's count of
the reported encoder), a set 25 views for each of the fold's training stock-days (about 3.5 million, so about
1.06e16 FLOPs a set). The world model's points all read ten sets; the supervised points read 5 / 9 / 18 / 38. The
test year's views (grading) are left out, as every grading pass is. The csv has the two parts beside their sum.

The paper's figure (the default, --years 2015 .. 2024) is on the test years, a fold a year (the models of year T
are trained on the five years before it): a point is the mean over the years of its seeds' means, its FLOPs the
mean of the years' counts, and the band the standard error over the seeds once each seed is averaged over the years
(seed k of one year with seed k of the others). A year is in the figure once EVERY point of EVERY arm has its three
seeds in it, so all the points drawn are means over the same years; while some years are missing the Sharpe axis
says so ("Net Sharpe (Most Years)"; under half of them, the years themselves) and the printout names the years left
out. Writes
plots/paper/fig_compute and plots/v2/flops_shift_test.csv; --years 2014 writes the validation year's figure to
plots/v2/flops_shift_2014.

THE MINIMUM POSITION (MINPOS; the environment's CFWM_MINPOS, on by default; min_position.py): the grades read are
of the positions alone -- every size under the model's own training-years size counted as no trade -- and % Traded
is the share of decisions that hold a position (liquid_grades.py writes those grades under v2/minpos and
v2/minpos/liquid). CFWM_MINPOS=0 reads the grades of every size (the trainers' own files, v2/liquid) with the
participation ratio as % Traded; the output names are the same, so give --out. Every figure script that imports
this module follows the switch (traded() is the share to plot).

The cost (COST; the environment's CFWM_COST): "dyn", the default, reads the runs charged each stock-day's measured
share of the quoted spread (the policy heads' files ..._efq1_..._p10_dyn.json, the supervised runs
..._dyn_r50[_s1|_s2], whose cost ramp is half the steps); "flat" reads runs charged half the quoted spread
everywhere. Every figure script that imports this module follows the switch.

  uv run scripts/v2/plot_flops_shift.py [--out plots/paper/fig_compute]
  uv run scripts/v2/plot_flops_shift.py --years 2014 [--out plots/v2/flops_shift_2014]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "plots"), str(ROOT / "scripts" / "v2")]

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
from causal_fwm import paths
from style import apply_style, save_figure

V2 = paths.DATA / "v2"
WIDTH = 5.5                                                    # the paper's text width in inches
YEAR = "2014"
WM = (("sh2p5", 2.5, 500), ("sh5n5", 5, 1000), ("sh10n10", 10, 2000))  # tag, passes, decoder steps
DEC = "_p10"                                                   # the decoders' steps go over ten sets ("": the first four)
SUP = ((5, 340), (9, 680), (18, 1360), (38, 2960))                                          # shifted sets, steps
FROZEN = (("supt_sh10n10", 10, 2000, "_hidpc64f"), ("supt_sh19n19", 19, 2000, "_hidpc64f"),
          ("supt_sh38n38", 38, 2000, "_hidpc64f"))              # the frozen return models: tag, passes (= sets), policy-head steps, layer read
REPORTED = {"wm": 2, "frozen": 2, "sup": 3}                    # the index of each arm's reported configuration
ARMS = {"wm": ("tab:red", "o", "World Model"), "frozen": ("tab:green", "^", "Frozen Return"),
        "sup": ("tab:blue", "s", "Supervised (Sharpe)")}
MAIN = ("wm", "sup")                                           # the arms whose reported runs make a year complete
ENC_VIEW = 2 * 8 * 29 * (12 * 144 ** 2 + 2 * 29 * 144)         # FLOPs of one view through the encoder (8 layers, width 144, 29 tokens)
VIEWS = 25                                                     # 15-minute windows of a shifted day
WM_SETS = 10                                                   # the sets every world-model point's policy heads read
ENCODING = True                                                # the sets' encoding in the FLOPs (--no-encoding: not)
COST = os.environ.get("CFWM_COST", "dyn")                      # "dyn": the dynamic EFQ's runs (reported); "flat": half the spread
assert COST in ("dyn", "flat"), COST
SAMPLE = os.environ.get("CFWM_SAMPLE", "")                     # "liquid": the same models' sizes graded on liquid stock-days alone
assert SAMPLE in ("", "liquid"), SAMPLE                        # (liquid_grades.py writes those grades, under v2/liquid)
MINPOS = os.environ.get("CFWM_MINPOS", "1") != "0"             # the grades of the positions alone (min_position.py; reported)
RES = (V2 / "minpos" if MINPOS else V2) / SAMPLE               # where the result files are read from
SUFFIX = f"_{SAMPLE}" if SAMPLE else ""                        # of the default figure and table names
DYN = COST == "dyn"
SUP_DYN = "_dyn_r50"                                           # the supervised runs under the dynamic EFQ (cost ramp 0.5)


def traded(g: dict) -> float:
    """The share of decisions traded in a grade: under the minimum-position rule the share that hold a position,
    without it the participation ratio (sum |w|)^2 / (N sum w^2)."""
    return g["traded"] if MINPOS else g["eff"]


def span(years) -> str:
    """", 2021-24": the years a figure's means are over, for its Sharpe axis (a run of years; otherwise each one)."""
    ys = sorted(int(y) for y in years)
    if len(ys) > 1 and ys == list(range(ys[0], ys[-1] + 1)):
        return f", {ys[0]}\u2013{ys[-1] % 100:02d}"
    return ", " + ", ".join([str(y) for y in ys[:1]] + [f"{y % 100:02d}" for y in ys[1:]]) if ys else ""


def some_years(over, asked) -> str:
    """For a Sharpe axis whose means are over fewer years than asked: " (Most Years)" with more than half of them in,
    the years themselves (span) under that."""
    return " (Most Years)" if 2 * len(over) > len(asked) else span(over)


def head_file(B: str, tag: str, sd: str, steps: int, feat: str = "") -> Path:
    """The policy heads' result on the fold's frozen model <B>_<tag><sd> at the cost in force."""
    name = f"{B}_{tag}{sd}_wf5_efq{'1' if DYN else '0.5'}_ridge_ramp0.1_s{steps}_sharpe_b1{feat}{DEC}{'_dyn' if DYN else ''}.json"
    return RES / "sharpe_decoder" / name


def sup_dir(B: str, sets: int, steps: int, sd: str = "", days: int = 16) -> Path:
    """The supervised run's directory at the cost in force (sd: "", "_s1", "_s2")."""
    return RES / "sharpe_transformer" / f"{B}_fl_scratchshr10_p{sets}_d{days}_lr2p5e-4_s{steps}{SUP_DYN if DYN else ''}{sd}"


def base(year) -> str:
    """The fold's run base: its encoder is trained on the five years before the test year."""
    t = int(year)
    return f"wml_l15warp{(t - 5) % 100:02d}{(t - 1) % 100:02d}_p16l8w144_s250k_day_b2t"


def set_flops(year) -> float:
    """Encoding one shifted set of the fold's training years: every view of every training stock-day through the
    frozen encoder once (the stock-days = the sequences of one pass of the fold's 10-pass predictor)."""
    log = V2 / "wm_latent" / f"{base(year)}_sh10n10" / "log.jsonl"
    last = json.loads([s for s in log.read_text().splitlines() if s.strip()][-1])
    return last["seen"] / 10 * VIEWS * ENC_VIEW


def with_sets(out: list, sets: list, year) -> list:
    """The points with the encoding of their sets: "own" the runs' count, "enc" the sets', "flops" what is plotted."""
    one = set_flops(year) if ENCODING else 0.0
    for o, n in zip(out, sets):
        o["own"], o["enc"] = o["flops"], n * one
        o["flops"] = None if o["flops"] is None else o["flops"] + o["enc"]
    return out


def world_model(year=YEAR, grade="test", points=None, sets=None) -> list[dict]:
    """A dict a length: the predictors' (Sharpe, % traded) and the training FLOPs (predictor + forecasts + decoder).
    grade "train": the decoders graded on the fold's own five years (all their training days) instead of the test year.
    points: (tag, passes, decoder steps, the file name's layer suffix) of other frozen models with the same last
    stage (frozen()); sets: the shifted sets each point reads."""
    out, ref, B = [], None, base(year)
    for tag, passes, steps, *feat in points or WM:
        runs, flops = [], None
        for sd in ("", "_seed1", "_seed2"):
            f = head_file(B, tag, sd, steps, "".join(feat))
            if not f.exists():
                continue
            y = json.loads(f.read_text())["years"].get(str(year))
            if not y or not y.get("seeds") or (grade != "test" and not all("train" in s for s in y["seeds"])):
                continue
            g = [s if grade == "test" else s["train"] for s in y["seeds"]]
            runs.append([np.mean([s["sharpe_win"] for s in g]), 100 * np.mean([traded(s) for s in g])])
            if y.get("flops") and all("flops_decoder" in s for s in y["seeds"]):
                dec = float(np.mean([s["flops_decoder"] for s in y["seeds"]]))
                flops = y["flops"]["predictor"] + y["flops"]["forecasts"] + dec
                ref = (y["flops"]["predictor"] / passes, y["flops"]["forecasts"], dec / steps)
        out.append({"label": f"{passes:g} passes + {steps:,} decoder steps", "runs": np.array(runs), "flops": flops,
                    "passes": passes, "steps": steps, "counted": flops is not None})
    for o in out:                                              # not counted: the counted run's, in proportion
        if o["flops"] is None and ref is not None:
            o["flops"] = ref[0] * o["passes"] + ref[1] + ref[2] * o["steps"]
    return with_sets(out, sets or [WM_SETS] * len(out), year)


def frozen(year=YEAR, grade="test") -> list[dict]:
    """world_model's dicts for the frozen return models with a policy head, a point a length. A seed is a return model
    (the mean of its three policy heads); the FLOPs are the return model's training, its forecasts and the policy
    head, plus encoding the sets the return model reads (never fewer than the ten the policy head reads)."""
    out = world_model(year, grade, points=FROZEN, sets=[max(n, WM_SETS) for _, n, *_ in FROZEN])
    for o, (_, n, steps, _) in zip(out, FROZEN):
        o["label"] = f"{n} passes + {steps:,} policy-head steps"
    return out


def supervised(year=YEAR, grade="test") -> list[dict]:
    """world_model's dicts for the supervised arm; grade "train": on 250 evenly spaced days of its five training years."""
    out, ref, B = [], None, base(year)
    for sets, steps in SUP:
        runs, flops = [], []
        for sd in ("", "_s1", "_s2"):
            f = sup_dir(B, sets, steps, sd) / "result.json"
            if not f.exists():
                continue
            j = json.loads(f.read_text())
            if grade not in j:
                continue
            runs.append([j[grade]["sharpe_win"], 100 * traded(j[grade])])
            if (j.get("spent") or {}).get("flops"):
                flops.append(j["spent"]["flops"])
        if flops:
            ref = float(np.mean(flops)) / steps
        out.append({"label": f"{steps:,} steps on {sets} sets", "runs": np.array(runs), "steps": steps,
                    "flops": float(np.mean(flops)) if flops else None, "counted": bool(flops)})
    for o in out:
        if o["flops"] is None and ref is not None:
            o["flops"] = ref * o["steps"]
    return with_sets(out, [n for n, _ in SUP], year)


def pooled(years, keep) -> tuple[dict, list]:
    """The arms' points over the test years: (the points as world_model's / supervised's, the years that are in). A
    year is in when it is done for all: every point of every arm (keep(arm, i)) has its three seeds in it. A point's
    runs are its three seeds, each the mean of that seed over the years in."""
    per = {y: {"wm": world_model(y), "frozen": frozen(y), "sup": supervised(y)} for y in years}
    full = lambda p: len(p["runs"]) == 3 and bool(p["flops"])              # noqa: E731
    ok = [y for y in years if all(full(p) for a in ARMS for i, p in enumerate(per[y][a]) if keep(a, i))]
    out = {}
    for a in ARMS:
        out[a] = []
        for i, p0 in enumerate(per[years[0]][a]):
            pts = [per[y][a][i] for y in ok] if keep(a, i) else []
            out[a].append({"label": p0["label"], "counted": all(p["counted"] for p in pts), "wanted": keep(a, i),
                           "runs": np.mean([p["runs"] for p in pts], 0) if pts else np.zeros((0, 2)),
                           "flops": float(np.mean([p["flops"] for p in pts])) if pts else None,
                           "own": float(np.mean([p["own"] for p in pts])) if pts else None,
                           "enc": float(np.mean([p["enc"] for p in pts])) if pts else None,
                           "years": {y: per[y][a][i]["runs"] for y in ok} if pts else {},
                           "short": [y for y in years if y not in ok and not full(per[y][a][i])]})
    return out, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--csv")
    ap.add_argument("--years", nargs="+", default=[str(y) for y in range(2015, 2025)],
                    help="the test years pooled (default 2015-2024); 2014 alone: the validation year's figure, not a paper figure")
    ap.add_argument("--no-20", action="store_true", help="without the world model's 20-pass point")
    ap.add_argument("--encoding", action=argparse.BooleanOptionalAction, default=True,
                    help="the FLOPs include encoding the shifted sets a point reads (--no-encoding: the runs' counts alone)")
    args = ap.parse_args()
    global ENCODING
    ENCODING = args.encoding
    keep = lambda a, i: not (args.no_20 and a == "wm" and i == 3)          # noqa: E731
    if args.years != ["2014"]:
        data, ok = pooled(args.years, keep)
        args.out = args.out or f"plots/paper/fig_compute{SUFFIX}"
        args.csv = args.csv or f"plots/v2/flops_shift_test{SUFFIX}.csv"
        if not ok:                                              # drawn empty: the axes, the legend and the note
            print(f"no year of {' '.join(args.years)} has every point of every arm in yet: the figure is empty")
    else:
        data, ok = {"wm": world_model(), "frozen": frozen(), "sup": supervised()}, None
        for a in ARMS:
            data[a] = [p if keep(a, i) else {**p, "runs": np.zeros((0, 2))} for i, p in enumerate(data[a])]
        args.out = args.out or f"plots/v2/flops_shift_2014{SUFFIX}"
        args.csv = args.csv or f"plots/v2/flops_shift_2014{SUFFIX}.csv"
    apply_style()
    size = plt.rcParams["xtick.labelsize"]                      # every piece of text at the tick labels' size (as the per-year figure)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.0), gridspec_kw={"wspace": 0.5})
    rows, top = [], 0.0
    for arm, (col, mk, name) in ARMS.items():
        pts = [p for p in data[arm] if len(p["runs"]) and p["flops"]]
        if not pts:
            continue
        xs = np.array([p["flops"] for p in pts])
        mean = np.array([p["runs"].mean(0) for p in pts])
        se = np.array([p["runs"].std(0, ddof=1) / np.sqrt(len(p["runs"])) if len(p["runs"]) > 1 else np.zeros(2)
                       for p in pts])
        big = [i for i, p in enumerate(pts) if p is data[arm][REPORTED[arm]]]
        for k, a in enumerate(axes):
            a.fill_between(xs, mean[:, k] - se[:, k], mean[:, k] + se[:, k], color=col, alpha=0.2, lw=0, zorder=2)
            if len(xs) == 1:                                    # an arm of one point: its standard error as a bar
                a.errorbar(xs, mean[:, k], yerr=se[:, k], color=col, lw=1.2, capsize=2, zorder=3)
            a.plot(xs, mean[:, k], color=col, lw=1.6, zorder=3)
            a.plot(xs, mean[:, k], marker=mk, ms=4, color=col, mec="white", mew=0.6, ls="none", zorder=4)
            a.plot(xs[big], mean[big, k], marker=mk, ms=7, color=col, mec="white", mew=0.9, ls="none", zorder=5)
        top = max(top, (mean[:, 1] + se[:, 1]).max())
        for p, m, s in zip(pts, mean, se):
            rows.append({"arm": name, "configuration": p["label"], "seeds": len(p["runs"]), "flops": f"{p['flops']:.4g}",
                         "flops_training": f"{p['own']:.4g}", "flops_encoding_sets": f"{p['enc']:.4g}",
                         "flops_counted_by_the_run": p["counted"], "sharpe_15min": f"{m[0]:.2f}",
                         "sharpe_se": f"{s[0]:.2f}", "traded_pct": f"{m[1]:.2f}", "traded_se": f"{s[1]:.3f}",
                         "each_seed": " / ".join(f"{v:.2f}" for v in p["runs"][:, 0])})
    missing = [f"{ARMS[a][2]}: {p['label']}" for a in ARMS for i, p in enumerate(data[a]) if keep(a, i) and len(p["runs"]) < 3
               and not (a == "frozen" and i != REPORTED[a] and not len(p["runs"]))]   # a shorter return model not run on 2014: not awaited
    if ok is not None:
        missing = [y for y in args.years if y not in ok]
    every = [str(y) for y in range(2015, 2025)]                 # fewer than the ten test years: said on the Sharpe axis
    years_in = "" if ok is None or ok == every or not ok else some_years(ok, every)
    for a, lab in zip(axes, ("Net Sharpe" + years_in, "% Traded")):
        a.set_xscale("log")
        a.grid(False)
        if ENCODING:                                            # the points span 1.6e17 .. 1.4e18: ticks at both ends
            a.set_xlim(1.4e17, 2.1e18)
            a.set_xticks([2e17, 5e17, 1e18, 2e18])
            a.set_xticklabels(["2", "5", "10", "20"])
            a.xaxis.set_minor_locator(FixedLocator([k * 1e17 for k in (3, 4, 6, 7, 8, 9)]))
            a.xaxis.set_minor_formatter(NullFormatter())
            a.set_xlabel(r"Training FLOPs ($\times 10^{17}$)", fontsize=size)
        else:
            a.set_xlim(6e16, 1.3e18)
            a.set_xlabel("Training FLOPs", fontsize=size)
        a.set_ylabel(lab, fontsize=size)
        a.tick_params(axis="both", labelsize=size)
    axes[0].set_ylim(min(0.0, axes[0].get_ylim()[0]), max(36.0, axes[0].get_ylim()[1]) if ok is None else None)
    lin = 0.01                                 # % of windows: linear from 0 to this, log above (plot_shift_years.LIN)
    hi_lim = 1.8 * max(top, 10 * lin)
    axes[1].set_yscale("symlog", linthresh=lin, linscale=1.0)
    axes[1].set_ylim(-0.12 * lin, hi_lim)
    ticks = [0.0] + [t for t in (0.01, 0.1, 1.0, 10.0) if t <= hi_lim]
    axes[1].set_yticks(ticks)
    axes[1].set_yticklabels([f"{t:g}" for t in ticks])
    axes[1].yaxis.set_minor_locator(NullLocator())
    note = "runs in progress" if missing and not ok else ""     # (the years in are on the Sharpe axis; no year in: said)
    if note:
        axes[0].text(0.97, 0.06, note, transform=axes[0].transAxes, ha="right", va="bottom", fontsize=size,
                     style="italic", color="#888888")
    drawn = [a for a in ARMS if any(len(p["runs"]) and p["flops"] for p in data[a])] or list(ARMS)
    fig.legend([Line2D([], [], color=ARMS[a][0], marker=ARMS[a][1], ms=6, mec="white", mew=0.8, lw=1.6) for a in drawn],
               [ARMS[a][2] for a in drawn], loc="lower center", bbox_to_anchor=(0.5, 0.88), ncol=len(drawn), frameon=False,
               fontsize=size, columnspacing=1.0 if len(drawn) > 2 else 1.2, handlelength=1.8 if len(drawn) > 2 else 2.2)
    save_figure(fig, args.out)
    out = ROOT / args.csv
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(f"{r['arm']:22s} {r['configuration']:36s} {r['flops']:>9s} FLOPs{'' if r['flops_counted_by_the_run'] else '*'}"
              f"  {r['sharpe_15min']:>6s} +- {r['sharpe_se']} at {r['traded_pct']}%  ({r['seeds']} seeds: {r['each_seed']})")
    print("* scaled from the arm's counted run")
    if ok is not None:
        print(f"years in ({len(ok)}): {' '.join(ok)}")
        for a in ARMS:
            for p in data[a]:
                if p["years"]:
                    print(f"  {ARMS[a][2]:22s} {p['label']:36s} " + "  ".join(
                        f"{y} {r[:, 0].mean():6.2f} at {r[:, 1].mean():.2f}%" for y, r in p["years"].items()))
    if missing:
        print("not complete: " + "; ".join(missing))
    if ok is not None:
        for a in ARMS:
            for q in data[a]:
                if q["wanted"] and q["short"]:
                    print(f"  still to come: {ARMS[a][2]}, {q['label']}: {' '.join(q['short'])}")
    print(f"-> {Path(args.out).with_suffix('.png')}, {out}")


if __name__ == "__main__":
    main()
