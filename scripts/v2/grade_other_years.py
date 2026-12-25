"""A fold's frozen models graded on OTHER years than its test year, on all stock-days and on the liquid sample -- no
model is trained or changed.

    uv run --no-sync python scripts/v2/grade_other_years.py --fold 2022 --what later    # fig_staleness
    uv run --no-sync python scripts/v2/grade_other_years.py --fold 2022 --what train    # fig_years_in_sample
    ... [--arms wm frozen sup] [--seeds 0 1 2] [--years 2023] [--keep] [--dry]

A fold's models are fitted on the 5 calendar years before its test year T: the encoder, the first stage (the World
Model's predictor or the return model), the policy heads; the Supervised (Sharpe) transformer. Here the same frozen
models read other years as they read T: the fold's encoder's first shifted set of those years (build_view_latents.py
--aug shift --copies 1, written beside the test year's: <encoder>__shift1), the first stage's forecast or features of
it (ridge_wm_latent.py --eval --dump, the run's own ridge), and the saved policy heads / the saved transformer size
the trades (grade_sharpe_decoder.year_inputs, dump_positions.sup_sizes: the trainers' own test-year route). Each
model's sizes are graded on every decision and on the liquid stock-days alone (liquid_grades.py: over the 20 market
days before, >= $10M traded a day and a trade in >= 20% of one-minute bars; market value >= $1B at the previous close
-- all known before the day opens), costs as the model was trained with (the measured EFQ).

  --what later   every year after T through --last (2024), a year at a time, and T itself (which must be the trainer's
                 own grade, within 0.01). Writes what plot_staleness.py reads, the fold's own year included:
                     v2/sharpe_decoder/<run>_<head>_years.json                  (a year that is there is kept)
                     v2/sharpe_transformer/<run>_stale/years.json
                 and the same files under v2/liquid/ with the liquid grades (CFWM_SAMPLE=liquid), and under
                 v2/minpos/ and v2/minpos/liquid/ with the grades of the positions alone (below).
  --what train   the fold's five training years T-5 ... T-1, pooled into one grade as the trainers' "train" grade is
                 (all their days of set 1). Writes the liquid grade for plot_shift_years.py --in-sample:
                     v2/liquid/sharpe_decoder/<run>_<head>_train.json           (a panel a policy head)
                     v2/liquid/sharpe_transformer/<run>/train.json
                 which liquid_grades.with_train() puts into the liquid result files ("train"). The grade of the same
                 sizes on all stock-days is in the file too, beside the trainer's own: for the policy heads they are
                 the same days and must be close (printed); the Supervised (Sharpe) trainer graded 250 evenly spaced
                 training days, here all of them. The grades of the positions alone go to the same names under
                 v2/minpos/ (all stock-days: what fig_years_in_sample reads) and v2/minpos/liquid/.

THE MINIMUM POSITION (min_position.py; the reported grades): every grade is made twice from the same
sizes -- of every size, as before, and of the positions alone (a size under the model's root-mean-square size on its
OWN training years, read from its trainer's result file, set to 0; the model's reference, whatever year is graded).
The second kind carries traded (the share of the sample's decisions that hold a position), positions and min_size.

THE FROZEN RETURN is graded with its full-precision heads (names with an f) on features computed here in float32:
those reproduce on another GPU (2015: 0.0001 Sharpe), the half-precision features do not (0.6 Sharpe).

A first stage's dumps of other years are deleted once graded (1-1.6 GB a model-year, 3 minutes to make again);
--keep leaves them. The sets built here stay (10.6 GB a year): scripts/v2/grade_other_years.py --fold T --drop-sets
removes the days outside the fold's own cache (before 20 December of T-1, after T) when the fold is done.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "financial"), str(ROOT / "scripts" / "v2")]
import dump_positions as DP  # noqa: E402
import grade_sharpe_decoder as G  # noqa: E402
import liquid_grades as LG  # noqa: E402
import liquidity as LQ  # noqa: E402
import min_position as MP  # noqa: E402
import train_sharpe_decoder as D  # noqa: E402
from causal_fwm import paths  # noqa: E402

V2 = paths.DATA / "v2"
LIQ = V2 / "liquid"
MIN = V2 / MP.TREE
KINDS = ((V2, False, False), (LIQ, True, False), (MIN, False, True), (MIN / "liquid", True, True))   # (tree, liquid sample?, positions alone?)
RULE = {"what": MP.WHAT, "c": MP.C}
HEAD = {"wm": "wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1_p10_dyn", "frozen": "wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1_hidpc64f_p10_dyn"}
TAG = {"wm": "sh10n10", "frozen": "supt_sh38n38"}
RIDGE = {"wm": "ridge_last", "frozen": "ridge_last_hidpc64f"}
SUP = "fl_scratchshr10_p38_d16_lr2p5e-4_s2960_dyn_r50"


def base(year: int) -> str:
    return f"wml_l15warp{(year - 5) % 100:02d}{(year - 1) % 100:02d}_p16l8w144_s250k_day_b2t"


def enc_of(year: int) -> str:
    return f"lejepa15_warp_{(year - 5) % 100:02d}{(year - 1) % 100:02d}_p16l8w144_s250k"


def py(*a: str, env: dict | None = None) -> None:
    import os
    print("  $ " + " ".join(a), flush=True)
    subprocess.run([sys.executable, *a], check=True, cwd=ROOT, env=os.environ | (env or {}))


def write(to: Path, obj: dict) -> None:
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = to.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(to)


def build_sets(fold: int, years: list[int], dry: bool) -> None:
    """The fold's encoder's set 1 of the years (days that are there are not made again)."""
    d = V2 / "view_latents" / f"{enc_of(fold)}__shift1"
    for a, b in runs_of(years):
        n = sum(1 for y in range(a, b + 1) for _ in d.glob(f"{y}-*.npz"))
        print(f"  set 1 of {a}-{b}: {n} days here", flush=True)
        if not dry:
            py("scripts/v2/build_view_latents.py", "--enc", enc_of(fold), "--aug", "shift", "--build", "gpu", "--workers", "12",
               "--copies", "1", "--start", f"{a}-01-01", "--end", f"{b}-12-31", env={"OMP_NUM_THREADS": "1"})
    for y in years:
        n = len(list(d.glob(f"{y}-*.npz")))
        assert dry or n >= 240, f"{d.name} has {n} days of {y}"


def runs_of(years: list[int]) -> list[tuple[int, int]]:
    """Consecutive years as (first, last) spans."""
    out: list[list[int]] = []
    for y in sorted(years):
        if out and y == out[-1][1] + 1:
            out[-1][1] = y
        else:
            out.append([y, y])
    return [(a, b) for a, b in out]


def dump(run: str, year: int, fr: bool) -> Path:
    """The run's forecast (World Model) or float32 features (return model) of the year: here, or computed now."""
    d, ridge = V2 / "wm_latent" / run, "ridge_last_hidpc64f" if fr else "ridge_last"
    assert (d / "last.pt").exists() and (d / f"{ridge}.npz").exists(), f"{run}: no last.pt or {ridge}.npz here"
    f = d / f"pred_{ridge}_{year}-{year}_x.npy"
    if not f.exists():
        py("scripts/v2/ridge_wm_latent.py", "--run", run, *(["--feats", "hidpc", "--pcs", "64", "--precision", "full"] if fr else []),
           "--eval", f"{year}-01-01", f"{year}-12-31", "--dump")
    return f


def drop(run: str, year: int, fr: bool) -> None:
    d, ridge = V2 / "wm_latent" / run, "ridge_last_hidpc64f" if fr else "ridge_last"
    for f in (d / f"pred_{ridge}_{year}-{year}_x.npy", d / f"pred_{ridge}_{year}-{year}.npz"):
        f.unlink(missing_ok=True)


def liquid_mask(year: int, days, files, day: np.ndarray, row: np.ndarray) -> np.ndarray:
    """A bool a decision: its stock-day is in the liquid sample. day: the decisions' day index (sorted), row: their
    rows of the day's cache file."""
    assert (np.diff(day) >= 0).all()
    off = np.concatenate([[0], np.cumsum(np.bincount(day, minlength=len(days)))])
    names = np.empty(len(row), dtype=object)
    for i, f in enumerate(files):
        with np.load(f) as c:
            names[off[i]:off[i + 1]] = c["tickers"][row[off[i]:off[i + 1]]].astype(str)
    tickers, tid = np.unique(names.astype(str), return_inverse=True)
    return LQ.liquid(year, np.asarray(days).astype(str), tickers)[day, tid]


class Year:
    """One model's sizes on one year: w (models, N) with 0 where not tradable, and what grades them."""

    def __init__(self, year, w, ret, cost, day, view, nd, liq, efq):
        self.year, self.w, self.ret, self.cost, self.day, self.view, self.nd, self.liq, self.efq = \
            year, w, ret, cost, day, view, nd, liq, efq

    def panel(self, i: int, liquid: bool, R: float | None = None) -> dict:
        """Model i's grade on all decisions or the liquid ones; R: of its positions alone (sizes under R are 0)."""
        k = self.liq if liquid else slice(None)
        d, v = self.day[k], self.view[k]
        w = self.w[i][k] if R is None else MP.cut(self.w[i][k], R)
        g = D.grade(w, self.ret[k], self.cost[k], d * D.HOURS + v // 4, d, self.nd * D.HOURS, self.nd,
                    self.efq, win=d * 32 + v)[0]
        return g if R is None else g | MP.counts(w) | {"min_size": R}


def pooled(ys: list[Year]) -> Year:
    """The years as one span of days."""
    off = np.concatenate([[0], np.cumsum([y.nd for y in ys])])
    cat = lambda f: torch.cat([f(y, o) for y, o in zip(ys, off)])        # noqa: E731
    return Year(None, torch.cat([y.w for y in ys], 1), cat(lambda y, o: y.ret), cat(lambda y, o: y.cost),
                cat(lambda y, o: y.day + int(o)), cat(lambda y, o: y.view), int(off[-1]), cat(lambda y, o: y.liq), ys[0].efq)


def head_year(run: str, K: dict, year: int, fr: bool, dev: str, cpu: bool) -> Year:
    """The run's policy heads' sizes on the year."""
    ridge, efq = K["args"]["ridge"], K["efq"]
    assert ridge == ("ridge_last_hidpc64f" if fr else "ridge_last"), ridge
    _, efq_by = D.cost_setting(None, None, (efq, K["args"].get("efq_by")))
    run_dir = V2 / "wm_latent" / run
    dump(run, year, fr)
    S = D.Store(run_dir, ridge, dev, only=f"{year}-{year}", efq_by=efq_by)
    assert (S.year == year).all()
    with np.load(run_dir / f"pred_{ridge}_{year}-{year}.npz") as P:
        days, row = P["day"].astype(str), P["row"].astype(np.int64)
    assert (days == np.asarray(S.days).astype(str)).all()
    liq = liquid_mask(year, days, [V2 / "view_latents" / S.enc / f"{d}.npz" for d in days], S.day.cpu().numpy(), row)
    xd, side, rv, _ = G.year_inputs(S, K)
    W = []
    for sd_ in K["models"]:
        model = D.Decoder(K["k"], K["coef"].float(), K["hidden"], True, K["scale"], K["psd"], K["side"]).to(dev)
        model.load_state_dict(sd_)
        model.eval()
        with torch.no_grad():
            W.append(torch.cat([model(xd[s:s + D.CHUNK].float(), side[s:s + D.CHUNK], efq, rv[s:s + D.CHUNK])
                                for s in range(0, len(xd), D.CHUNK)]) * S.ok)
    to = (lambda x: x.cpu()) if cpu else (lambda x: x)
    y = Year(year, to(torch.stack(W)), to(S.ret), to(S.cost), to(S.day), to(S.view), len(S.days),
             to(torch.from_numpy(liq).to(dev)), efq)
    S = xd = side = rv = None
    torch.cuda.empty_cache()
    return y


def sup_year(run: str, fold: int, year: int, dev: str, cpu: bool) -> Year:
    """The Supervised (Sharpe) run's sizes on the year."""
    S = DP.sup_sizes(run, fold, dev, on=year)
    liq = liquid_mask(year, S.days, S.files, S.day, S.row)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to("cpu" if cpu else dev)   # noqa: E731
    y = Year(year, t(S.w)[None], t(S.ret), t(S.cost), t(S.day.astype(np.int64)), t(S.view.astype(np.int64)), len(S.days),
             t(liq), S.efq)
    y.own = S.grade
    torch.cuda.empty_cache()
    return y


def keep(p: dict) -> dict:
    return {k: v for k, v in p.items() if not isinstance(v, (list, dict))}


def later(fold: int, years: list[int], arms: list[str], seeds: list[int], args) -> None:
    dev, B = "cuda", base(fold)
    for arm in arms:
        for k in seeds:
            if arm == "sup":
                run = f"{B}_{SUP}" + ("" if k == 0 else f"_s{k}")
                res = json.loads((V2 / "sharpe_transformer" / run / "result.json").read_text())
                dst = [r / "sharpe_transformer" / f"{run}_stale" / "years.json" for r, _, _ in KINDS]
                head = {"regrade_of": run, "fold": fold, "efq": res["args"]["efq"]}
                trainer = [res["test"]["sharpe_win"]]
                R = [MP.reference(res["train"])]
            else:
                run = f"{B}_{TAG[arm]}" + ("" if k == 0 else f"_seed{k}")
                f = V2 / "sharpe_decoder" / f"{run}_{HEAD[arm]}_models.pt"
                need = [f, V2 / "wm_latent" / run / "last.pt", V2 / "wm_latent" / run / f"{RIDGE[arm]}.npz"]
                if not all(x.exists() for x in need):
                    print(f"{fold} {arm} seed {k}: not here yet: " + ", ".join(x.name for x in need if not x.exists()), flush=True)
                    continue
                K = torch.load(f, map_location="cpu", weights_only=False)
                assert K["year"] == fold
                dst = [r / "sharpe_decoder" / f"{run}_{HEAD[arm]}_years.json" for r, _, _ in KINDS]
                head = {"run": run, "name": HEAD[arm], "ridge": K["args"]["ridge"], "fold": fold, "efq": K["efq"]}
                trainer = [t["sharpe_win"] for t in K["test"]]
                R = MP.of_heads(run, HEAD[arm], fold)           # (the saved heads' file has no in-sample sizes)
                assert len(R) == len(K["models"]), f"{run}: {len(R)} reference sizes, {len(K['models'])} heads"
            out = [head | {"years": json.loads(d.read_text())["years"] if d.exists() else {}} for d in dst]
            for o, (_, liquid, rule) in zip(out, KINDS):
                o |= ({"sample": LG.WHAT} if liquid else {}) | ({"min_position": RULE} if rule else {})
            todo = [y for y in years if any(str(y) not in o["years"] for o in out)]
            print(f"{fold} {arm} seed {k} ({run}): years to grade {todo or 'none'}", flush=True)
            if args.dry:
                continue
            for y in todo:
                Y = sup_year(run, fold, y, dev, False) if arm == "sup" else head_year(run, K, y, arm == "frozen", dev, False)
                for o, (_, liquid, rule) in zip(out, KINDS):
                    P = [Y.panel(i, liquid, R[i] if rule else None) for i in range(len(Y.w))]
                    if y == fold and not liquid and not rule:    # the fold's own year: the trainer's grade again
                        gap = max(abs(p["sharpe_win"] - t) for p, t in zip(P, trainer))
                        print(f"    {y}: against the trainer's own grades, the largest gap in the 15-minute Sharpe {gap:.2g}", flush=True)
                        assert gap < args.tol, "the grades here are not the trainer's"
                    e = {"age": y - fold, "days": Y.nd, "decisions": int(Y.liq.sum()) if liquid else int(len(Y.ret))}
                    e |= {"panel": P[0]} if arm == "sup" else {"seeds": P}
                    if str(y) not in o["years"]:                # a year that is there stays (the trainer's own file)
                        o["years"][str(y)] = e
                    print(f"    {y} ({y - fold:+d}) {'positions alone, ' if rule else ''}{'liquid' if liquid else 'all   '}: " +
                          " / ".join(f"{p['sharpe_win']:.2f}" for p in P) + " at " +
                          " / ".join(f"{100 * p['traded' if rule else 'eff']:.3f}%" for p in P), flush=True)
                for d, o in zip(dst, out):                      # after every year: a stopped run keeps what it graded
                    o["years"] = dict(sorted(o["years"].items()))
                    write(d, o)
                if arm != "sup" and y != fold and not args.keep:
                    drop(run, y, arm == "frozen")


def train(fold: int, years: list[int], arms: list[str], seeds: list[int], args) -> None:
    dev, B = "cuda", base(fold)
    for arm in arms:
        for k in seeds:
            if arm == "sup":
                run = f"{B}_{SUP}" + ("" if k == 0 else f"_s{k}")
                res = json.loads((V2 / "sharpe_transformer" / run / "result.json").read_text())
                dst = [r / "sharpe_transformer" / run / "train.json" for r, _, _ in KINDS[1:]]
                was = [res["train"]["sharpe_win"]]
                R = [MP.reference(res["train"])]
            else:
                run = f"{B}_{TAG[arm]}" + ("" if k == 0 else f"_seed{k}")
                f = V2 / "sharpe_decoder" / f"{run}_{HEAD[arm]}_models.pt"
                need = [f, V2 / "wm_latent" / run / "last.pt", V2 / "wm_latent" / run / f"{RIDGE[arm]}.npz"]
                if not all(x.exists() for x in need):
                    print(f"{fold} {arm} seed {k}: not here yet: " + ", ".join(x.name for x in need if not x.exists()), flush=True)
                    continue
                K = torch.load(f, map_location="cpu", weights_only=False)
                assert K["year"] == fold
                j = json.loads((V2 / "sharpe_decoder" / f"{run}_{HEAD[arm]}.json").read_text())["years"][str(fold)]
                dst = [r / "sharpe_decoder" / f"{run}_{HEAD[arm]}_train.json" for r, _, _ in KINDS[1:]]
                was = [s["train"]["sharpe_win"] for s in j["seeds"]]
                R = [MP.reference(s["train"]) for s in j["seeds"]]
            done = all(d.exists() for d in dst)
            print(f"{fold} {arm} seed {k} ({run}): {'done' if done else 'the training years ' + str(years)}", flush=True)
            if args.dry or done:
                continue
            ys = []
            for y in years:
                ys.append(sup_year(run, fold, y, dev, True) if arm == "sup" else head_year(run, K, y, arm == "frozen", dev, True))
                if arm != "sup" and not args.keep:
                    drop(run, y, arm == "frozen")
            Y = pooled(ys)
            for a in ("w", "ret", "cost", "day", "view", "liq"):
                setattr(Y, a, getattr(Y, a).to(dev))
            P = [[keep(Y.panel(i, liquid, R[i] if rule else None)) for i in range(len(Y.w))] for _, liquid, rule in KINDS]
            print(f"    {years[0]}-{years[-1]} ({Y.nd} days) all: " + " / ".join(f"{p['sharpe_win']:.2f}" for p in P[0]) +
                  " (the trainer's " + " / ".join(f"{w:.2f}" for w in was) + ") | liquid: " +
                  " / ".join(f"{p['sharpe_win']:.2f}" for p in P[1]) + " at " +
                  " / ".join(f"{100 * p['eff']:.3f}%" for p in P[1]) + " || positions alone, all: " +
                  " / ".join(f"{p['sharpe_win']:.2f}" for p in P[2]) + " at " +
                  " / ".join(f"{100 * p['traded']:.3f}%" for p in P[2]) + " | liquid: " +
                  " / ".join(f"{p['sharpe_win']:.2f}" for p in P[3]), flush=True)
            what = {"run": run, "fold": fold, "years": years, "days": Y.nd, "of": int(len(Y.liq)), "all_trainer_sharpe_win": was}
            liq = {"sample": LG.WHAT, "decisions": int(Y.liq.sum())}
            for d, o in zip(dst, (what | liq | {"train": P[1], "all_here": P[0]},
                                  what | {"sample": "all stock-days", "decisions": int(len(Y.liq)), "min_position": RULE, "train": P[2]},
                                  what | liq | {"min_position": RULE, "train": P[3]})):
                write(d, o)
                LG.with_train(d)
            Y = ys = None
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="the fold's test year")
    ap.add_argument("--what", choices=["later", "train"], default=None)
    ap.add_argument("--arms", nargs="+", default=["wm", "frozen", "sup"], choices=["wm", "frozen", "sup"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="the first-stage seeds")
    ap.add_argument("--years", type=int, nargs="+", default=None, help="only these of the years (default: all)")
    ap.add_argument("--last", type=int, default=2024, help="--what later: the last year graded")
    ap.add_argument("--tol", type=float, default=0.01, help="--what later: the fold's own year against the trainer's grade")
    ap.add_argument("--keep", action="store_true", help="the first stages' dumps of the other years stay")
    ap.add_argument("--no-build", action="store_true", help="the sets are here: do not call the builder")
    ap.add_argument("--drop-sets", action="store_true", help="remove the days built here from the fold's set 1 (before "
                    "20 December of the year before the fold's, after the fold's year), and stop")
    ap.add_argument("--dry", action="store_true", help="say what would be graded, compute nothing")
    args = ap.parse_args()
    T = args.fold
    if args.drop_sets:
        d = V2 / "view_latents" / f"{enc_of(T)}__shift1"
        gone = [f for f in sorted(d.glob("2*.npz")) if not f"{T - 1}-12-20" <= f.stem <= f"{T}-12-31"]
        print(f"{d.name}: {len(gone)} days outside {T - 1}-12-20 ... {T}-12-31" + (" would go" if args.dry else " removed"))
        if not args.dry:
            for f in gone:
                f.unlink()
        return
    assert args.what, "--what later | train"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_cudnn_sdp(False)                 # as the trainers
    if args.what == "later":
        other = [y for y in range(T + 1, args.last + 1) if not args.years or y in args.years]
        if other and not args.no_build:
            build_sets(T, other, args.dry)
        later(T, ([T] if not args.years or T in args.years else []) + other, args.arms, args.seeds, args)
    else:
        years = list(range(T - 5, T))
        assert not args.years, "--what train: the five training years together"
        if not args.no_build:
            build_sets(T, years, args.dry)
        train(T, years, args.arms, args.seeds, args)


if __name__ == "__main__":
    main()
