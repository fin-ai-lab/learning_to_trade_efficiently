"""The table of the policy head on both models' features: World Model, Frozen Return, Both (concat), by test year.

    uv run --no-sync python scripts/v2/concat_table.py [--years 2015 ... 2024] [--latex]

Reads the policy heads' result files at the measured cost (names ending _p10_dyn): the World Model's head on its
forecast, the Frozen Return's head on the return model's features in float32 (_hidpc64f_), and the head on the two
side by side (concat_features.py, run <base>_catf_sh10n10_supt_sh38n38[_seedK]). A cell is the mean over the fold's
three first-stage models of the mean over each one's three heads: the 15-minute Sharpe ratio, and the share of
decisions (a stock in a 15-minute window) that hold a position. The last row is the mean over the years given.

As the figures (plot_flops_shift.py), the grades are those under the minimum position (min_position.py: DATA/v2/minpos,
written from the heads' saved sizes by liquid_grades.py -- the concat heads' sizes are positions/cat_<year>), on all
stock-days; CFWM_SAMPLE=liquid reads the liquid sample's, CFWM_MINPOS=0 the grades of every size (the trainers' own
files, where the share traded is the participation ratio).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from causal_fwm import paths  # noqa: E402

SAMPLE = os.environ.get("CFWM_SAMPLE", "")
MINPOS = os.environ.get("CFWM_MINPOS", "1") != "0"
D = (paths.DATA / "v2" / "minpos" if MINPOS else paths.DATA / "v2") / SAMPLE / "sharpe_decoder"
SHARE = "traded" if MINPOS else "eff"
T = "wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1"
ARMS = (("World Model", "{b}_sh10n10{s}_{T}_p10_dyn.json"),
        ("Frozen Return", "{b}_supt_sh38n38{s}_{T}_hidpc64f_p10_dyn.json"),
        ("Both (concat)", "{b}_catf_sh10n10_supt_sh38n38{s}_{T}_cat_p10_dyn.json"))


def cell(year: int, pat: str) -> tuple[float, float, int]:
    """(15-minute Sharpe, % traded, first-stage models in) of an arm in a test year."""
    b, got = f"wml_l15warp{(year - 5) % 100:02d}{(year - 1) % 100:02d}_p16l8w144_s250k_day_b2t", []
    for s in ("", "_seed1", "_seed2"):
        f = D / pat.format(b=b, s=s, T=T)
        if f.exists():
            seeds = json.loads(f.read_text())["years"][str(year)]["seeds"]
            got.append((np.mean([h["sharpe_win"] for h in seeds]), 100 * np.mean([h[SHARE] for h in seeds])))
    return (*np.mean(got, 0), len(got)) if got else (float("nan"), float("nan"), 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2015, 2025)))
    ap.add_argument("--latex", action="store_true", help="the rows as LaTeX")
    args = ap.parse_args()
    tab = {y: [cell(y, p) for _, p in ARMS] for y in args.years}
    rows = [(str(y), tab[y]) for y in args.years]
    rows.append((f"{args.years[0]}-{args.years[-1] % 100}",
                 [(np.mean([tab[y][a][0] for y in args.years]), np.mean([tab[y][a][1] for y in args.years]), 3)
                  for a in range(len(ARMS))]))
    if args.latex:
        print(r"\begin{tabular}{l" + "rr" * len(ARMS) + "}\n\\toprule")
        print(" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for n, _ in ARMS) + r" \\")
        print("Test year & " + " & ".join(["Net Sharpe", r"\% Traded"] * len(ARMS)) + r" \\" + "\n\\midrule")
        for i, (name, r) in enumerate(rows):
            if i == len(args.years):
                print(r"\midrule")
            best = max(v[0] for v in r)
            print(name + " & " + " & ".join((rf"\textbf{{{v[0]:.2f}}}" if v[0] == best else f"{v[0]:.2f}")
                                            + f" & {v[1]:.2f}" for v in r) + r" \\")
        print("\\bottomrule\n\\end{tabular}")
        return
    print(f"{'':14s}" + "".join(f"{n:>24s}" for n, _ in ARMS))
    for name, r in rows:
        print(f"{name:14s}" + "".join(f"{v[0]:12.2f} at {v[1]:.3f}%" + ("" if v[2] == 3 else f" ({v[2]})") for v in r))


if __name__ == "__main__":
    main()
