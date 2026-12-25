"""The grades of the models behind fig_ablation_batch, fig_compute and fig_context from their saved sizes: on the
liquid sample and under the minimum-position rule (min_position.py), which is what the figures read -- no model is
trained.

    uv run --no-sync python scripts/v2/liquid_sweeps.py --what batch   [--years 2015 ... 2024] [--dry]
    uv run --no-sync python scripts/v2/liquid_sweeps.py --what compute [--years 2015 ... 2024] [--dry]
    uv run --no-sync python scripts/v2/liquid_sweeps.py --what context [--years 2015 ... 2024] [--dry]

liquid_grades.py grades saved sizes; the reported models' sizes are written already (dump_positions.py, tag dyn).
This script writes the sizes of the other settings the two figures draw, from the weights the runs left here, and
then calls liquid_grades.py on them. A year is done again only when a model has arrived that its positions do not
hold yet, or when its liquid grades are not written, and only the models not written yet are added to the year's
decisions (dump_positions.py --add / --sup); a setting whose weights are not here yet is left out and said so. The
heads' sizes are stored in float32 (dump_positions.py --float32): a head that has all but stopped trading has too few
bits left in float16 for a subset's grade.

  --what batch    DATA/v2/positions/abl_<year>: the policy heads of the batch-size sweep on the fold's first World Model
                  predictor and first return model (labels wm_d<days>, fr_d<days>; ..._d<days>[_hidpc64f]_p10_dyn_abl)
                  and the Supervised (Sharpe) runs at other days a step (sup_d<days>; ..._p38_d<days>_..._dyn_r50).
  --what compute  DATA/v2/positions/cmp_<year>: the shorter-training models -- the World Model's 2.5- and 5-pass
                  predictors with their 500- and 1,000-step heads (wm_sh2p5_f<k>, wm_sh5n5_f<k>), the 10- and 19-pass
                  return models with their heads (fr_sh10n10_f<k>, fr_sh19n19_f<k>), the Supervised (Sharpe) runs on
                  5 / 9 / 18 sets (sup_p<sets>_f<k>).
  --what context  DATA/v2/positions/ctx_<year>: the three methods with 0, 1 and 5 earlier days of context (the
                  reported models read 2: run names ..._day_b2t, tag dyn), one model each (seed 0; the World Model
                  and the Frozen Return with their three policy heads): wm_b<days>, fr_b<days>, sup_b<days>; run
                  names ..._day_b<days>t_... (--days-back).

A first-stage model's test-year forecast or features that are not here are computed first (ridge_wm_latent.py --eval
--dump with the run's own ridge: one pass over the test year's set 1, a few minutes on one GPU) and its heads must then
grade as the trainer graded them: within --tol for the World Model (another GPU's bfloat16 pass), within 0.01 for the
Frozen Return in full precision (2015: 0.0001). The shorter Supervised (Sharpe) runs are held to --tol too: one that
has all but stopped trading grades on a handful of sizes, and another GPU's pass moves that (2017, 18 sets, second
seed, 0.0001% traded: -0.59 here, -0.51 at its trainer). One run is past --tol: 2021, 5 sets, third seed, under
0.00005% traded, -1.04 here and -0.82 at its trainer; its sizes were written by hand with dump_positions.py --sup
--tol 0.3 (the eight other 2021 runs are within 0.01).

THE FROZEN RETURN: only its full-precision heads (names with an f; README) are written here. The half-precision
heads' features do not reproduce on another GPU -- a 4-days-a-step head of the 2015 sweep regraded 0.6 Sharpe off its
trainer's grade here -- so their sizes cannot be written again.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from causal_fwm import paths  # noqa: E402

V2 = paths.DATA / "v2"
HEAD = "wf5_efq1_ridge_ramp0.1_s{steps}_sharpe_b1{days}{feat}_p10_dyn{abl}"
SEEDS = ("", "_seed1", "_seed2")
CARRIER = "wm_reported"                                         # a label written for its decisions alone: not graded here


def base(year: int, back: int = 2) -> str:
    return f"wml_l15warp{(year - 5) % 100:02d}{(year - 1) % 100:02d}_p16l8w144_s250k_day_b{back}t"


def py(*a: str) -> None:
    print("  $ " + " ".join(a), flush=True)
    subprocess.run([sys.executable, *a], check=True, cwd=ROOT)


def forecast(run: str, year: int, fr: bool, dry: bool) -> bool:
    """The run's test-year forecast (World Model) or full-precision features (return model): here, or computed now."""
    d, ridge = V2 / "wm_latent" / run, "ridge_last_hidpc64f" if fr else "ridge_last"
    if not ((d / "last.pt").exists() and (d / f"{ridge}.npz").exists()):
        return False
    if not (d / f"pred_{ridge}_{year}-{year}_x.npy").exists() and not dry:
        py("scripts/v2/ridge_wm_latent.py", "--run", run, *(["--feats", "hidpc", "--pcs", "64", "--precision", "full"] if fr else []),
           "--eval", f"{year}-01-01", f"{year}-12-31", "--dump")
    return True


def sup_ready(run: str) -> bool:
    d = V2 / "sharpe_transformer" / run
    return (d / "last.pt").exists() and (d / "result.json").exists()


def batch(year: int, dry: bool) -> tuple[list[str], list[str], list[str]]:
    """(the heads' LABEL=RUN:NAME, the supervised LABEL=RUN, what is not here yet)."""
    B, heads, sup = base(year), [], []
    for arm, tag, feat in (("wm", "sh10n10", ""), ("fr", "supt_sh38n38", "_hidpc64f")):
        pat = re.compile(re.escape(f"{B}_{tag}_") + r"(wf5_efq1_ridge_ramp0\.1_s\d+_sharpe_b1_d(\d+)" + feat + r"_p10_dyn_abl)_models\.pt")
        for f in sorted((V2 / "sharpe_decoder").glob(f"{B}_{tag}_wf5_efq1_ridge_ramp0.1_s*_sharpe_b1_d*{feat}_p10_dyn_abl_models.pt")):
            m = pat.fullmatch(f.name)
            if m and forecast(f"{B}_{tag}", year, arm == "fr", dry):
                heads.append((int(m.group(2)), f"{arm}_d{m.group(2)}={B}_{tag}:{m.group(1)}"))
    pat = re.compile(re.escape(f"{B}_fl_scratchshr10_p38_d") + r"(\d+)_lr2p5e-4_s\d+_dyn_r50")
    for d in sorted((V2 / "sharpe_transformer").glob(f"{B}_fl_scratchshr10_p38_d*_lr2p5e-4_s*_dyn_r50")):
        m = pat.fullmatch(d.name)
        if m and m.group(1) != "16" and sup_ready(d.name):      # 16 days a step is the reported setting: tag dyn
            sup.append((int(m.group(1)), f"sup_d{m.group(1)}={d.name}"))
    heads, sup = [s for _, s in sorted(heads)], [s for _, s in sorted(sup)]
    have = {s.split("=")[0] for s in heads + sup}
    if sup and not heads:                                       # the decisions are written with a policy head: the
        heads = [f"{CARRIER}={B}_sh10n10:" + HEAD.format(steps=2000, days="", feat="", abl="")]   # reported one's
    want = [f"{a}_d{d}" for a in ("wm", "fr") for d in (4, 8, 16, 32, 64, 256)] + [f"sup_d{d}" for d in (4, 64, 256)]
    return heads, sup, [w for w in want if w not in have]


def compute(year: int, dry: bool) -> tuple[list[str], list[str], list[str]]:
    B, heads, sup, miss = base(year), [], [], []
    for arm, tag, steps, feat in (("wm", "sh2p5", 500, ""), ("wm", "sh5n5", 1000, ""),
                                  ("fr", "sh10n10", 2000, "_hidpc64f"), ("fr", "sh19n19", 2000, "_hidpc64f")):
        for k, sd in enumerate(SEEDS):
            run = f"{B}_{'supt_' if arm == 'fr' else ''}{tag}{sd}"
            name = HEAD.format(steps=steps, days="", feat=feat, abl="")
            if (V2 / "sharpe_decoder" / f"{run}_{name}_models.pt").exists() and forecast(run, year, arm == "fr", dry):
                heads.append(f"{arm}_{tag}_f{k}={run}:{name}")
            else:
                miss.append(f"{arm}_{tag}_f{k}")
    for sets, steps in ((5, 340), (9, 680), (18, 1360)):
        for k, sd in enumerate(("", "_s1", "_s2")):
            run = f"{B}_fl_scratchshr10_p{sets}_d16_lr2p5e-4_s{steps}_dyn_r50{sd}"
            (sup if sup_ready(run) else miss).append(f"sup_p{sets}_f{k}={run}" if sup_ready(run) else f"sup_p{sets}_f{k}")
    return heads, sup, miss


def context(year: int, dry: bool) -> tuple[list[str], list[str], list[str]]:
    heads, sup, miss = [], [], []
    for back in (0, 1, 5):
        B = base(year, back)
        for arm, tag, feat in (("wm", "sh10n10", ""), ("fr", "supt_sh38n38", "_hidpc64f")):
            run, name = f"{B}_{tag}", HEAD.format(steps=2000, days="", feat=feat, abl="")
            if (V2 / "sharpe_decoder" / f"{run}_{name}_models.pt").exists() and forecast(run, year, arm == "fr", dry):
                heads.append(f"{arm}_b{back}={run}:{name}")
            else:
                miss.append(f"{arm}_b{back}")
        run = f"{B}_fl_scratchshr10_p38_d16_lr2p5e-4_s2960_dyn_r50"
        (sup if sup_ready(run) else miss).append(f"sup_b{back}={run}" if sup_ready(run) else f"sup_b{back}")
    return heads, sup, miss


def graded(spec: str) -> bool:
    """Are the grades of LABEL=RUN:NAME (a head run) or LABEL=RUN (a supervised run) from its saved sizes written: on
    the liquid sample, and under the minimum-position rule on all stock-days and on the liquid sample?"""
    run, _, name = spec.split("=", 1)[1].partition(":")
    f = Path("sharpe_decoder") / f"{run}_{name}.json" if name else Path("sharpe_transformer") / run / "result.json"
    return all((V2 / tree / f).exists() for tree in ("liquid", "minpos", "minpos/liquid"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["batch", "compute", "context"], required=True)
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2015, 2025)))
    ap.add_argument("--tol", type=float, default=0.1, help="compute, context: how far a World Model head's 15-minute Sharpe on "
                    "the forecast computed here, or a shorter supervised run's, may be from the trainer's")
    ap.add_argument("--dry", action="store_true", help="say what would be written, write nothing")
    args = ap.parse_args()
    tag = {"batch": "abl", "compute": "cmp", "context": "ctx"}[args.what]
    for year in args.years:
        heads, sup, miss = {"batch": batch, "compute": compute, "context": context}[args.what](year, args.dry)
        labels = {s.split("=")[0] for s in heads + sup}
        meta = V2 / "positions" / f"{tag}_{year}" / "meta.json"
        done = set(json.loads(meta.read_text())["runs"]) if meta.exists() else set()
        ungraded = [s.split("=")[0] for s in heads + sup if s.split("=")[0] != CARRIER and not graded(s)]
        print(f"{year}: {len(heads)} head runs, {len(sup)} supervised runs here; written {len(done & labels)} of "
              f"{len(labels)}, grades from the sizes missing for {len(ungraded)}"
              + (f"; not here yet: {' '.join(miss)}" if miss else ""), flush=True)
        new_heads = [s for s in heads if s.split("=")[0] not in done]
        new_sup = [s for s in sup if s.split("=")[0] not in done]
        if args.dry or not heads or not (new_heads or new_sup or ungraded):   # (the decisions are written with the heads)
            continue
        if new_heads:                                           # the first heads write the decisions, later ones join them
            py("scripts/v2/dump_positions.py", "--year", str(year), "--tag", tag, "--runs", *new_heads, "--float32",
               *(["--add"] if meta.exists() else []),
               "--tol", "fr=0.01", *([f"wm={args.tol:g}"] if args.what != "batch" else []))
        if new_sup:
            py("scripts/v2/dump_positions.py", "--year", str(year), "--tag", tag, "--sup", *new_sup,
               *(["--tol", f"{args.tol:g}"] if args.what != "batch" else []))
        py("scripts/v2/liquid_grades.py", "--years", str(year), "--tag", tag, "--labels", *sorted(labels - {CARRIER}))


if __name__ == "__main__":
    main()
