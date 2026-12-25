"""The paper's compute criterion (its Equation 5) evaluated on the measured gradient signal-to-noise ratios
(plots/v2/gradient_snr.csv, the numbers of plot_gradient_snr_paper.py) and the measured compute of a step:

    R = V_hier(alpha*) / V_s = ( sqrt(c_f S_s / (c_s S_f)) + sqrt(c_h S_s / (c_s S_h)) )^2

  S_f, S_h, S_s   signal-to-noise ratio of one step's gradient -- the world model's predictor under the latent
                  forecast loss, the policy head and the supervised model under the Sharpe ratio after costs --
                  every step the same 128 whole days of data
  c_f, c_h, c_s   FLOPs of that same step (forward and backward): the predictor's and the supervised model's as the
                  probe counted them (flops.Meter), the policy head's from its training run (its FLOPs over its steps,
                  each 128 days)

The supervised model's ratio is of its WHOLE gradient -- the transformer's and its trade head's parameters together
(the two groups' Gram matrices of the probe added; the paper's (theta, phi)) -- with the steps the figure leaves out
left out here too (the csv row's note). --supervised transformer: the transformer's parameters alone, the figure's
line (within 2% of the whole in every fold but 2022 at the end, 0.077 against 0.089).

c / S is the compute for a gradient whose signal equals its noise, so the step's size cancels where the ratio grows in
proportion to it. R is the two-stage route's compute over the supervised model's: below one favours the world model.
It is evaluated twice a fold, with the ratios at the start of training and with those at the end (no checkpoint in
between was saved), and in four accountings of the forecasts the policy head reads:

  R            the head's own FLOPs alone (Equation 5 as it stands)
  R_setup      the paper's fixed-cost version (Appendix A.1): R x C / (C - F), F the FLOPs of the forecasts (every
               training day's, once a set) and C the world model route's whole compute (predictor + forecasts + head)
  R_forecasts  + the predictor's forward passes that made its inputs, as the runs did it: every training day's
               forecast once a set, shared by all the head's steps
  R_no_reuse   + a forward pass of the predictor for every day of every step (nothing stored)

Beside them, the allocation the criterion asks for and the runs' own: the predictive stage's share of the compute
(Equation 4's alpha* against predictor / (predictor + head)) and the head's gradient evaluations for each of the
predictor's (Equation 6 against the head's steps over the predictor's passes in 128-day steps).

The interval: each ratio drawn log-normally from its probe's 95% interval, independently (--draws).

TWO ROUTES against the same supervised model (csv column ``route``; the figure draws the first):
  World Model     the predictor under the latent forecast loss, then the policy head on its forecasts
  Frozen Return   the return model (the same transformer under the pairwise rank loss of the traded return), then
                  the policy head on its frozen features -- the folds whose probes are in (gradient_snr_probe.py R,
                  H). Its c_f is the predictor's: the same transformer, one forward and one backward pass of the same
                  128 days (the probe's own count holds a third pass, the device that makes a whole-batch gradient
                  fit, which the return model's trainer does not run). F: the features of every training day.
The paper's Table 1 (theoretical row from the end-of-training ratios, empirical row from the runs) is printed for
both, as LaTeX rows.

  uv run --no-sync python scripts/v2/gradient_snr_criterion.py [--out plots/v2/gradient_snr_criterion]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import re

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "plots")]
import gradient_snr_analyze as A  # noqa: E402
import gradient_snr_stats as GS  # noqa: E402
from style import apply_style, save_figure  # noqa: E402

KINDS = ("R", "R_setup", "R_forecasts", "R_no_reuse")
ROUTES = (("World Model", "World Model", "Policy Head"),          # route, its first stage, its policy head: the
          ("Frozen Return", "Frozen Return", "Frozen Return Policy Head"))   # models' names in the csv


def meta(year: int, probe: str) -> dict:
    return json.loads(Path(str(A.OUTD / str(year) / probe) + ".json").read_text())   # a dot in the name: no with_suffix


def whole_gradient(year: int, r: dict) -> dict:
    """The supervised row with the ratio of the gradient in the transformer AND the trade head (the same steps)."""
    f = str(A.OUTD / str(year) / r["probe"])
    m, z = meta(year, r["probe"]), np.load(f + ".npz")
    Q = z["gram|transformer|all"] + z["gram|head|all"]
    day = re.search(r"days include (\S+)", r.get("note", ""))
    if day:                                                    # the figure's rule: the steps holding that day left out
        keep = np.where(~(z["days"] == m["day_stems"].index(day.group(1))).any(1))[0]
        assert len(keep) == int(r["steps_in_probe"]), (len(keep), r["steps_in_probe"])
        Q = Q[np.ix_(keep, keep)]
    s = GS.summarize(Q, m["B"])
    assert s["status"] == "resolved", (year, r["probe"], s["status"])
    return r | {k: s[k] for k in ("snr", "snr_ci_low", "snr_ci_high")}


def ratio(cf, ch, cs, sf, sh, ss):
    return (np.sqrt(cf * ss / (cs * sf)) + np.sqrt(ch * ss / (cs * sh))) ** 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="plots/v2/gradient_snr.csv")
    ap.add_argument("--out", default="plots/v2/gradient_snr_criterion")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--supervised", choices=("whole", "transformer"), default="whole",
                    help="the supervised gradient: transformer and trade head together, or the transformer alone")
    args = ap.parse_args()
    rows = {(r["panel"].split()[0], r["model"], int(r["test_year"])): r for r in csv.DictReader(open(ROOT / args.csv))}
    years = sorted({k[2] for k in rows})
    if args.supervised == "whole":
        rows |= {k: whole_gradient(k[2], r) for k, r in rows.items() if k[1] == "Supervised"}
    rng = np.random.default_rng(0)
    out = []
    for route, first, head in ROUTES:
        for y in years:
            if ("end", first, y) not in rows or ("end", head, y) not in rows:
                continue                                        # the frozen return route: only the folds probed so far
            mA, mB = meta(y, rows["end", "World Model", y]["probe"]), meta(y, rows["end", "Supervised", y]["probe"])
            mF = meta(y, rows["end", first, y]["probe"])        # the first stage at the end of its training
            mC, mC0 = meta(y, rows["end", head, y]["probe"]), meta(y, rows["start", head, y]["probe"])
            cf, cs = mA["probe_flops"] / mA["K"], mB["probe_flops"] / mB["K"]   # the same transformer in both routes
            ch = mC["flops_decoder"] / mC["checkpoint_step"]
            fore = (mC0["cumulative_flops"] - mF["cumulative_flops"]) / mC["checkpoint_step"]   # the forecasts, a head step
            heads = {"R": ch, "R_setup": ch, "R_forecasts": ch + fore, "R_no_reuse": ch + cf / 3}
            C, F, Pf = mC["cumulative_flops"], fore * mC["checkpoint_step"], mF["cumulative_flops"]
            mult = {"R_setup": C / (C - F)}
            for when in ("start", "end"):
                S, D = {}, {}
                for m in (first, head, "Supervised"):
                    r = rows[when, m, y]
                    S[m] = float(r["snr"])
                    sd = (np.log(float(r["snr_ci_high"])) - np.log(float(r["snr_ci_low"]))) / 3.92
                    D[m] = S[m] * np.exp(sd * rng.standard_normal(args.draws))
                o = {"route": route, "test_year": y, "when": when, "S_f": S[first], "S_h": S[head], "S_s": S["Supervised"],
                     "c_f": cf, "c_h": ch, "c_h_forecasts": ch + fore, "c_s": cs, "C": C, "F": F,
                     "compute_over_supervised_run": C / mB["cumulative_flops"],
                     "alpha_star": 1 / (1 + np.sqrt(ch * S[first] / (cf * S[head]))),
                     "alpha_run": Pf / (Pf + mC["flops_decoder"]),
                     "head_evals_per_predictor_eval_star": np.sqrt(cf * S[first] / (ch * S[head])),
                     "head_evals_per_predictor_eval_run": mC["checkpoint_step"] / (Pf / cf)}
                for k, c in heads.items():
                    d = mult.get(k, 1.0) * ratio(cf, c, cs, D[first], D[head], D["Supervised"])
                    o |= {k: mult.get(k, 1.0) * ratio(cf, c, cs, S[first], S[head], S["Supervised"]),
                          k + "_low": np.quantile(d, 0.025), k + "_high": np.quantile(d, 0.975)}
                out.append(o)
    with open(ROOT / (args.out + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows([{k: f"{v:.4g}" if isinstance(v, float) else v for k, v in o.items()} for o in out])
    def gmean(v):
        return float(np.exp(np.mean(np.log(v))))

    table = []
    for route, _, _ in ROUTES:
        mine = [o for o in out if o["route"] == route]
        if not mine:
            continue
        n = len({o["test_year"] for o in mine})
        print(f"\n== {route} route against the supervised model: {n} of {len(years)} folds")
        print("year  when    S_f      S_h      S_s     c_f/c_s  c_h/c_s   " + "  ".join(f"{k:>24s}" for k in KINDS))
        for o in mine:
            print(f"{o['test_year']}  {o['when']:5s} {o['S_f']:8.4g} {o['S_h']:8.4g} {o['S_s']:8.4g}  {o['c_f'] / o['c_s']:6.3f}  "
                  f"{o['c_h'] / o['c_s']:.2e}  " + "  ".join(f"{o[k]:7.3f} [{o[k + '_low']:.3f}, {o[k + '_high']:.3f}]" for k in KINDS))
        print("year  when   share of compute on the first stage: asked, run   head evaluations a first-stage evaluation: asked, run"
              "   compute over the supervised model's, run")
        for o in mine:
            print(f"{o['test_year']}  {o['when']:5s}  {o['alpha_star']:.3f}  {o['alpha_run']:.3f}   "
                  f"{o['head_evals_per_predictor_eval_star']:7.1f}  {o['head_evals_per_predictor_eval_run']:6.1f}   {o['compute_over_supervised_run']:.3f}")
        for when in ("start", "end"):
            for test in (False, True):
                sel = [o for o in mine if o["when"] == when and (not test or o["test_year"] != 2014)]
                if not sel:
                    continue
                print(f"{when:5s} {'test years 2015-24' if test else f'all {n} folds        '}: " + "; ".join(
                    f"{k} geometric mean {gmean([o[k] for o in sel]):.3f}, range "
                    f"{min(o[k] for o in sel):.3f}-{max(o[k] for o in sel):.3f}, folds below one {sum(o[k] < 1 for o in sel)}/{len(sel)}"
                    for k in KINDS))
        end = [o for o in mine if o["when"] == "end"]
        cells = []
        for k, fmt in (("alpha_star", ".2f"), ("R", ".2f"), ("head_evals_per_predictor_eval_star", ".0f")):   # the table's columns: Equations 4, 5, 6
            v = [o[k] for o in end]
            cells.append(f"${gmean(v):{fmt}}\\;({min(v):{fmt}}$--${max(v):{fmt}})$")
        run = [np.mean([o[k] for o in end]) for k in ("alpha_run", "compute_over_supervised_run", "head_evals_per_predictor_eval_run")]
        table += [f"        {route}, theoretical (end of stages) & " + " & ".join(cells) + " \\\\" + (f"   % {n} of {len(years)} folds" if n < len(years) else ""),
                  f"        {route}, empirical & ${run[0]:.2f}$ & ${run[1]:.2f}$ & ${run[2]:.0f}$ \\\\"]
    print("\nTable 1 (theoretical rows: the folds' geometric mean, in parentheses their range; empirical rows: the folds' mean):")
    print("\n".join(table))

    apply_style()
    size = plt.rcParams["xtick.labelsize"]
    fig, ax = plt.subplots(figsize=(2.75, 2.0))
    x = np.array(years)
    for when, col, mk in (("start", "#555555", "o"), ("end", "black", "s")):
        sel = [o for o in out if o["when"] == when and o["route"] == ROUTES[0][0]]
        for k, ls in (("R", "-"), ("R_setup", "--")):
            v = np.array([[o[k], o[k + "_low"], o[k + "_high"]] for o in sel])
            if k == "R":
                ax.fill_between(x, v[:, 1], v[:, 2], color=col, alpha=0.15, lw=0)
            ax.plot(x, v[:, 0], color=col, lw=1.3, ls=ls, marker=mk if k == "R" else None, ms=3.5, mec="white", mew=0.5)
    ax.axhline(1, color="#888888", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(0.005, 2)
    ax.set_yticks([0.01, 0.1, 1])
    ax.set_yticklabels(["0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.grid(False)
    ax.set_xlim(2013.5, 2024.5)
    ax.set_xticks(range(2014, 2025, 3))
    ax.set_xlabel("Test Year", fontsize=size)
    ax.set_ylabel("Compute Ratio R", fontsize=size)
    ax.tick_params(axis="both", labelsize=size)
    fig.legend([Line2D([], [], color="#555555", marker="o", ms=4, mec="white", lw=1.3),
                Line2D([], [], color="black", marker="s", ms=4, mec="white", lw=1.3),
                Line2D([], [], color="black", lw=1.3, ls="--")], ["Start", "End", "With Setup Cost"], loc="lower center",
               bbox_to_anchor=(0.55, 0.88), ncol=3, frameon=False, fontsize=size, columnspacing=1.0, handlelength=1.8)
    save_figure(fig, args.out)
    print(f"-> {args.out}.png, {args.out}.csv")


if __name__ == "__main__":
    main()
