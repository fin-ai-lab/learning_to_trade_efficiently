"""The measurements the paper's compute criterion (Section 3, Equations 3-6, Appendix A.1) takes, for each of the three
learning objectives and every fold, read from the runs' own files (seed 0, the reported models):

  objective        World Model (the predictor under the latent forecast loss), Policy Head (on the frozen predictor,
                   the Sharpe ratio after costs), Supervised (the transformer under the Sharpe ratio after costs)
  per gradient evaluation, as trained
                   the step each model is trained with (the predictor 1,024 random stock-days, the policy head 128
                   whole days, the supervised model 16 whole days) and its FLOPs = the run's training FLOPs / its steps
  per gradient evaluation, 128 whole days
                   the FLOPs of the step the signal-to-noise ratios are measured at (the same 128 whole days for all
                   three): the probe's own count for the predictor and the supervised model, the training run's for
                   the policy head (whose step is that one)
  signal-to-noise  of one 128-whole-day step's gradient at the START and the END of training, with the probe's 95%
                   interval (plots/v2/gradient_snr.csv, plot_gradient_snr_paper.py). No checkpoint in between was
                   saved: those columns need reruns that keep snapshots
  gradient evaluations, training FLOPs
                   the run's steps and its FLOPs (flops.py's count: 2 a multiply-add, a pass with a gradient = three
                   forwards; grading passes left out)
  fixed cost       the frozen predictor's forward passes that make the forecasts the policy head reads (every training
                   day's, once a set of shifted windows): F of Appendix A.1. Zero for the other two

Not in any count, and the same for both routes: the encoder's training (about 1.0e17 FLOPs a fold) and building the
sets of view latents (about 1.06e16 a set; the world model reads 10, the supervised model 38).

The second file (<out>_mean.csv) is the same table as one average: the runs' FLOPs and steps over every seed of
every fold (three predictors, each with its three policy heads, and three supervised models a fold), the
signal-to-noise ratios and the 128-day step's FLOPs over the folds at seed 0 -- the only seed probed in every fold --
with their range over the folds and their geometric mean and median beside the mean.

  uv run --no-sync python scripts/v2/gradient_snr_measurements.py [--out plots/v2/gradient_snr_measurements.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "plots")]
import numpy as np  # noqa: E402

import gradient_snr_analyze as A  # noqa: E402
import plot_flops_shift as fs  # noqa: E402

V = A.OUTD.parent
# the reported runs at the cost drawn (plot_flops_shift.COST): the measured one, or with CFWM_COST=flat half the spread
DEC = "wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1_p10_dyn" if fs.DYN else "wf5_efq0.5_ridge_ramp0.1_s2000_sharpe_b1_p10"
SUP = "fl_scratchshr10_p38_d16_lr2p5e-4_s2960" + (fs.SUP_DYN if fs.DYN else "")
OBJ = ("World Model", "Policy Head", "Supervised")


def load(p) -> dict:
    return json.loads(Path(p).read_text())


def fold(year: int, snr: dict) -> list:
    tag = f"{(year - 5) % 100:02d}{(year - 1) % 100:02d}"
    run = f"wml_l15warp{tag}_p16l8w144_s250k_day_b2t"
    wm = [json.loads(s) for s in (V / "wm_latent" / f"{run}_sh10n10" / "log.jsonl").read_text().splitlines() if s.strip()][-1]
    dec = load(str(V / "sharpe_decoder" / f"{run}_sh10n10_{DEC}") + ".json")       # a dot in the name: no with_suffix
    y = dec["years"][str(year)]
    head = y["seeds"][0]["curve"][-1]
    sup = load(V / "sharpe_transformer" / f"{run}_{SUP}" / "result.json")
    probe = {o: load(str(A.OUTD / str(year) / snr[(year, "end", o)]["probe"]) + ".json") for o in OBJ}
    rows = {
        "World Model": {"step": f"{wm['seen'] // wm['step']:,} random stock-days", "evals": wm["step"], "train": wm["flops"],
                        "c128": probe["World Model"]["probe_flops"] / probe["World Model"]["K"], "fixed": 0.0},
        "Policy Head": {"step": f"{dec['args']['days']} whole days", "evals": head["step"], "train": head["flops_decoder"],
                        "c128": head["flops_decoder"] / head["step"], "fixed": y["flops"]["forecasts"]},
        "Supervised": {"step": f"{sup['args']['days']} whole days", "evals": sup["args"]["steps"], "train": sup["spent"]["flops_own"],
                       "c128": probe["Supervised"]["probe_flops"] / probe["Supervised"]["K"], "fixed": 0.0},
    }
    out = []
    for o, r in rows.items():
        s0, s1 = snr[(year, "start", o)], snr[(year, "end", o)]
        out.append({"test_year": year, "objective": o, "training_step": r["step"],
                    "flops_per_gradient_evaluation_as_trained": f"{r['train'] / r['evals']:.4g}",
                    "flops_per_gradient_evaluation_128_days": f"{r['c128']:.4g}",
                    "snr_start_128_days": s0["snr"], "snr_start_low": s0["snr_ci_low"], "snr_start_high": s0["snr_ci_high"],
                    "snr_end_128_days": s1["snr"], "snr_end_low": s1["snr_ci_low"], "snr_end_high": s1["snr_ci_high"],
                    "gradient_evaluations": r["evals"], "training_flops": f"{r['train']:.4g}",
                    "fixed_cost_frozen_predictions_flops": f"{r['fixed']:.4g}", "note": s1.get("note", "")})
    return out


def runs(year: int) -> dict:
    """Every seed's training run of the fold: objective -> [(gradient evaluations, training FLOPs, fixed cost)]."""
    tag = f"{(year - 5) % 100:02d}{(year - 1) % 100:02d}"
    run = f"wml_l15warp{tag}_p16l8w144_s250k_day_b2t"
    out = {o: [] for o in OBJ}
    for k in range(3):
        wm_run = f"{run}_sh10n10" + (f"_seed{k}" if k else "")
        wm = [json.loads(s) for s in (V / "wm_latent" / wm_run / "log.jsonl").read_text().splitlines() if s.strip()][-1]
        out["World Model"].append((wm["step"], wm["flops"], 0.0))
        y = load(str(V / "sharpe_decoder" / f"{wm_run}_{DEC}") + ".json")["years"][str(year)]
        out["Policy Head"] += [(h["curve"][-1]["step"], h["curve"][-1]["flops_decoder"], y["flops"]["forecasts"]) for h in y["seeds"]]
        sup = load(V / "sharpe_transformer" / (f"{run}_{SUP}" + (f"_s{k}" if k else "")) / "result.json")
        out["Supervised"].append((sup["args"]["steps"], sup["spent"]["flops_own"], 0.0))
    return out


def mean_table(rows: list, years: list) -> list:
    every = {o: [r for y in years for r in runs(y)[o]] for o in OBJ}
    out = []
    for o in OBJ:
        mine = [r for r in rows if r["objective"] == o]
        ev, tr, fx = (np.array(c, dtype=float) for c in zip(*every[o]))
        row = {"objective": o, "training_step": mine[0]["training_step"], "folds": len(years), "runs": len(ev),
               "flops_per_gradient_evaluation_as_trained": f"{np.mean(tr / ev):.4g}",
               "flops_per_gradient_evaluation_128_days": f"{np.mean([float(r['flops_per_gradient_evaluation_128_days']) for r in mine]):.4g}"}
        for when in ("start", "end"):
            v = np.array([float(r[f"snr_{when}_128_days"]) for r in mine])
            row |= {f"snr_{when}_mean": f"{v.mean():.4g}", f"snr_{when}_geometric_mean": f"{np.exp(np.log(v).mean()):.4g}",
                    f"snr_{when}_median": f"{np.median(v):.4g}", f"snr_{when}_min": f"{v.min():.4g}", f"snr_{when}_max": f"{v.max():.4g}"}
        out.append(row | {"gradient_evaluations": f"{ev.mean():.6g}", "training_flops": f"{tr.mean():.4g}",
                          "fixed_cost_frozen_predictions_flops": f"{fx.mean():.4g}"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", default="plots/v2/gradient_snr.csv")
    ap.add_argument("--out", default="plots/v2/gradient_snr_measurements.csv")
    args = ap.parse_args()
    snr = {(int(r["test_year"]), r["panel"].split()[0], r["model"]): r for r in csv.DictReader(open(ROOT / args.snr))}
    rows = [r for y in sorted({k[0] for k in snr}) for r in fold(y, snr)]
    with open(ROOT / args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['test_year']} {r['objective']:12s} step {r['training_step']:>26s}  {float(r['flops_per_gradient_evaluation_as_trained']):9.3g} a step "
              f"({float(r['flops_per_gradient_evaluation_128_days']):9.3g} at 128 days)  SNR {float(r['snr_start_128_days']):8.4g} -> "
              f"{float(r['snr_end_128_days']):7.4g}  {r['gradient_evaluations']:6d} evaluations  {float(r['training_flops']):9.3g} FLOPs  "
              f"fixed {float(r['fixed_cost_frozen_predictions_flops']):9.3g}")
    mean = mean_table(rows, sorted({k[0] for k in snr}))
    out_mean = args.out.replace(".csv", "_mean.csv")
    with open(ROOT / out_mean, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mean[0]))
        w.writeheader()
        w.writerows(mean)
    for r in mean:
        print("mean  " + "  ".join(f"{k} {v}" for k, v in r.items() if k not in ("training_step", "folds")))
    print(f"-> {args.out}, {out_mean}")


if __name__ == "__main__":
    main()
