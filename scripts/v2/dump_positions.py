"""Every decision of a test year with the size each trained policy head gives it -- the positions behind a grade.
Nothing is fitted here.

    uv run scripts/v2/dump_positions.py --year 2015                       # the six reported runs of the 2015 fold
    uv run scripts/v2/dump_positions.py --year 2015 --runs wm_f0=RUN:NAME fr_f0=RUN:NAME

The grades (train_sharpe_decoder.py, grade_sharpe_decoder.py) keep sums: a year's Sharpe ratio, its share traded. The
portfolio analysis (scripts/financial/) needs the trades themselves. Here a fold's frozen models read their test year
once more, exactly as grade_sharpe_decoder.py reads a year: the first stage's features of the test year's set 1
(ridge_wm_latent.py --run RUN --eval Y-01-01 Y-12-31 --dump -> pred_<ridge>_Y-Y.npz), standardised by the
constants kept with the policy heads (<run>_<name>_models.pt), and every head's size on every decision. Each head's
15-minute Sharpe is graded again and must be the trainer's own, or the script stops: within 0.01 (and the share
traded within 3% of itself) for the World Model, whose test-year forecasts are the very files its heads were graded
on, and for the Frozen Return, whose test-year features are computed again here, on another GPU, in float32
(ridge_wm_latent.py --precision full, names with an f: they reproduce to 0.0001 Sharpe). meta.json keeps both numbers.
(Heads that read principal coordinates of a hidden state computed in half precision -- names without the f -- do
not reproduce: the later coordinates are small next to bfloat16's rounding, and another GPU's features grade
0.2-1.6 off the trainer's; --tol fr=X admits them.)

--add: the listed --runs are ADDED to a year that is already written (or put in place of the labels of the same
name): the decisions must be the written ones (days, windows, ok, returns and costs equal), only w_<label>.npy and
the labels' entries in meta.json are written, everything else is kept as it is.

A decision is one stock in one 15-minute window of one day: in 10 s after the window starts, out at its end, hedged
with VTI. Its size w is the dollars put in the stock (w < 0: sold short), with -w dollars of VTI against it; the
size's scale is the head's own and means nothing (the Sharpe loss does not see it). A decision's profit after costs is
w x ret_bp - |w| x cost_bp (in bp of a dollar of size).

Default runs (labels): the World Model's three predictors (wm_f0, wm_f1, wm_f2) and the Frozen Return's three return
models (fr_f0 ...) of the fold, each with its three policy heads at the measured cost (names ..._p10_dyn). All runs of
a fold decide on the same decisions (checked), so the decisions are written once.

Writes DATA/v2/positions/<tag>_<year>/ (one .npy an array, to be memory-mapped; N decisions, in the dumps' order: day
by day):

    days.npy        (D,) the test year's days, "YYYY-MM-DD"
    shift.npy       (D,) seconds after the 15-minute grid that the day's windows start (the test year's set 1)
    n.npy           (D,) decisions a day (the day of decision i: np.repeat(np.arange(D), n))
    tickers.npy     the year's tickers; ticker_id.npy (N,) int32 into it
    view.npy        (N,) int8, the day's window traded (window v starts 09:30 + 900 v + shift seconds)
    ok.npy          (N,) bool: the decision can be traded (every component there); sizes are 0 elsewhere
    ret_bp.npy      (N,) float32: the stock's log mid return over the round trip minus VTI's, bp
    cost_bp.npy     (N,) float32: the round trip's cost charged, in + out, bp (the quoted half-spreads x the
                    stock-day's measured share of the spread paid)
    quoted_bp.npy   (N,) float32: the quoted half-spreads in + out, bp (the cost at a share of 1)
    half_spread.npy, vol.npy  (N,) float32: the half-spread and the volatility before the trade (shares of the mid)
    w_<label>.npy   (heads, N) float16 (the policy heads; float32 with --float32) or float32 (the Supervised
                    (Sharpe) runs): each head's sizes over meta.json's scale[label][head] (the head's largest
                    |size|): w = scale x the stored number. float32 for the supervised runs because a run that has
                    all but stopped trading puts nearly all its size on a few decisions, and the rest, 1e-5 of the
                    largest and less, has few bits left in float16: the whole year's grade does not notice, a
                    subset's without the large sizes does (2023, liquid stock-days: -2.89 from float16 sizes, -3.22
                    from the sizes themselves). The same happens to a policy head that has all but stopped trading
                    (2019, the 2.5-pass World Model's 500-step heads, 0.001% traded: 13% of the liquid size under
                    8 bits): liquid_sweeps.py writes the sweeps' heads with --float32.
    meta.json       the runs, each head's scale and its 15-minute Sharpe here / by the trainer / from the stored sizes

THE SUPERVISED (SHARPE) ARM (--sup): a fold's three train_sharpe_transformer.py runs (from scratch, 38 sets, the
measured cost: ..._p38_d16_lr2p5e-4_s2960_dyn_r50[_s1|_s2]) ADDED to a year that is already written -- labels
sup_f0, sup_f1, sup_f2, one head each (the model sizes every window itself: no ridge, no separate decoder). The model
reads the test year's set 1 (its cache, with the two days before each day as context) exactly as the trainer's
evaluate() does -- the run's own constants from its last.pt (the latents' projection, the side inputs' scales), the
backbone in bfloat16, 8 whole days at a time, the outputs less their (day, window) cell's mean -- and its sizes are
put in the written decisions' order. Nothing written before is changed: the decisions must be the same ones (every
day's (ticker, window) pairs, ok, and the returns and costs to float32 rounding) or the script stops; w_sup_f<k>.npy
(1, N) and the labels' entries in meta.json are added (the other labels' entries are kept as they are). Each run's
15-minute Sharpe is graded again on the written decisions and must be the trainer's (result.json's test grade)
within 0.01, the share traded within 3% of itself:

    uv run scripts/v2/dump_positions.py --year 2015 --sup [--backup DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

import grade_sharpe_decoder as G
import train_sharpe_decoder as D
from causal_fwm import paths

WM_NAME = "wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1_p10_dyn"
FR_NAME = "wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1_hidpc64f_p10_dyn"
TOL = {"wm": 0.01, "fr": 0.01}                                  # by a label's first letters: see the docstring


def default_runs(year: int) -> list[str]:
    a, b = (year - 5) % 100, (year - 1) % 100
    base = f"wml_l15warp{a:02d}{b:02d}_p16l8w144_s250k_day_b2t"
    seeds = ("", "_seed1", "_seed2")
    return ([f"wm_f{i}={base}_sh10n10{s}:{WM_NAME}" for i, s in enumerate(seeds)]
            + [f"fr_f{i}={base}_supt_sh38n38{s}:{FR_NAME}" for i, s in enumerate(seeds)])


SUP_NAME = "fl_scratchshr10_p38_d16_lr2p5e-4_s2960_dyn_r50"


def sup_runs(year: int) -> list[str]:
    """The fold's three Supervised (Sharpe) runs (train_sharpe_transformer.py), as LABEL=RUN."""
    a, b = (year - 5) % 100, (year - 1) % 100
    base = f"wml_l15warp{a:02d}{b:02d}_p16l8w144_s250k_day_b2t_{SUP_NAME}"
    return [f"sup_f{i}={base}{s}" for i, s in enumerate(("", "_s1", "_s2"))]


@torch.no_grad()
def sup_sizes(run: str, year: int, dev: str, bf16: bool = True, on: int | None = None):
    """A finished train_sharpe_transformer.py run's sizes on its test year, as its evaluate() makes them: a dict with
    the decisions (day index, the row of the day's cache file, view), their ok / ret / cost (bp, the cost at the
    run's own measured share), the sizes (float32, 0 where not ok), the grade (train_sharpe_decoder.grade on these
    decisions, in this order) and the run's efq; and B (the test days, ST.Days). ``on``: another year than the run's
    test year, read and graded the same way (grade_other_years.py: the cache must hold it)."""
    import train_sharpe_transformer as ST
    import train_wm_latent as L
    from types import SimpleNamespace
    src = ST.OUT / run
    res = json.loads((src / "result.json").read_text())
    a = res["args"]
    assert a["test"] == [f"{year}-01-01", f"{year}-12-31"], f"{run}: its test span is {a['test']}"
    assert not a.get("init_from") and not a.get("regrade_of") and a.get("train_frac", 1.0) == 1.0, run
    efq, efq_by = D.cost_setting(None, None, (a["efq"], a.get("efq_by")))          # the run's own (paths.EFQ here)
    rk = torch.load(src / "last.pt", map_location="cpu", weights_only=False)
    mu, W, pred_kw, back, norm = rk["mu"].numpy(), rk["W"].numpy(), rk["pred_kw"], rk["args"]["days_back"], \
        SimpleNamespace(**rk["norm"])
    files = sorted((L.CACHE / a["enc"]).glob("2*.npz"))
    span = [f"{on}-01-01", f"{on}-12-31"] if on else a["test"]
    te = [f for f in files if span[0] <= f.stem <= span[1]]
    assert te, f"{a['enc']} holds no day of {span[0][:4]}"
    B = ST.Days(te, files, mu, W, dev, back, efq_by=efq_by)
    k = ST.out_dim(pred_kw)                                      # a transformer's, or a History's (--backbone)
    model = ST.Sizer(ST.make_backbone(pred_kw), k, a["hidden"]).to(dev)
    model.load_state_dict(rk["model"])
    model.eval()
    views = torch.arange(ST.VMAX, device=dev)
    out = {x: [] for x in ("day", "row", "view", "ok", "ret", "cost", "w", "hour", "cell")}
    for s in range(0, B.nd, 8):                                  # evaluate(): 8 whole days at a time
        days = torch.arange(s, min(s + 8, B.nd), device=dev)
        rows, pos = B.rows_of(days)
        j = B.k0[rows][:, None] + 1 + views[None, :ST.VMAX - 1]           # position i sizes window k0 + i + 1
        jc = j.clamp(max=ST.VMAX - 1)
        ri, pi = torch.nonzero(B.dec[rows[:, None], jc] & (j < ST.VMAX), as_tuple=True)
        r, v = rows[ri], jc[ri, pi]
        tod = v.float() / 25
        side = torch.stack([(B.ls[r, v] - norm.ls[0]) / norm.ls[1], (B.lv[r, v] - norm.lv[0]) / norm.lv[1], tod,
                            tod * tod], 1)
        rv = (B.rv[r, v] / norm.rv).clamp(0.1, 10.0)
        d = pos[ri] + s
        cell = d * 32 + v
        O = torch.empty((len(ri), k), device=dev)
        for c in range(0, len(rows), ST.CHUNK):
            lo, hi = (int(torch.searchsorted(ri, x)) for x in (c, c + ST.CHUNK))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):    # bf16=False: a check only
                o = L.run_days(model.pred, B.z, B.k0, B.nv, B.prev, rows[c:c + ST.CHUNK], back).float()
            O[lo:hi] = o[ri[lo:hi] - c, pi[lo:hi]]
        nc = int(cell.max()) + 1
        M = torch.zeros((nc, k), device=dev).index_add_(0, cell, O) / torch.bincount(cell, minlength=nc).clamp_min(1)[:, None]
        w, _ = model.head(O - M[cell], side, efq, rv)
        ok = B.ok[r, v]
        for nm, x in (("day", d), ("row", r - B.dstart[d]), ("view", v), ("ok", ok), ("ret", B.ret[r, v]),
                      ("cost", B.cost[r, v]), ("w", w * ok), ("hour", d * D.HOURS + v // 4), ("cell", cell)):
            out[nm].append(x)
    o = {nm: torch.cat(x) for nm, x in out.items()}
    g = D.grade(o["w"], o["ret"], o["cost"], o["hour"], o["day"], B.nd * D.HOURS, B.nd, efq, win=o["cell"])[0]
    return SimpleNamespace(day=o["day"].cpu().numpy(), row=o["row"].cpu().numpy(), view=o["view"].cpu().numpy(),
                           ok=o["ok"].cpu().numpy(), ret=o["ret"].cpu().numpy(), cost=o["cost"].cpu().numpy(),
                           w=o["w"].cpu().numpy(), grade=g, efq=efq, efq_by=efq_by, trainer=res["test"],
                           days=[f.stem for f in te], files=te, efq_note=B.efq_note() if efq_by else None)


def decision_order(key0: np.ndarray, key: np.ndarray) -> np.ndarray:
    """The written decisions' keys (key0, unique) and a model's (key; -1: a decision that cannot be written) -> perm,
    the model's decision at each written one (key[perm] == key0). ValueError, with the counts, unless the two are the
    same set of decisions."""
    only_new = int((key < 0).sum()) + int((~np.isin(key[key >= 0], key0)).sum())
    only_old = int((~np.isin(key0, key)).sum())
    if only_new or only_old or len(key) != len(key0) or len(np.unique(key)) != len(key):
        raise ValueError(f"the model's decisions are not the written ones -- {len(key):,} against {len(key0):,}; "
                         f"{only_new:,} of its decisions are not written, {only_old:,} written ones it does not have")
    o0, o1 = np.argsort(key0, kind="stable"), np.argsort(key, kind="stable")
    assert (key0[o0] == key[o1]).all()
    perm = np.empty(len(key0), np.int64)
    perm[o0] = o1
    return perm


def dump_sup(year: int, runs: list[str], tag: str, tol: float, share_tol: float, backup: Path | None) -> None:
    """--sup: the Supervised (Sharpe) runs' sizes added to the year's written decisions (the module's docstring)."""
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_cudnn_sdp(False)                 # as the trainer
    to = paths.DATA / "v2" / "positions" / f"{tag}_{year}"
    meta = json.loads((to / "meta.json").read_text())
    days = np.load(to / "days.npy").astype(str)
    n = np.load(to / "n.npy").astype(np.int64)
    view = np.load(to / "view.npy").astype(np.int64)
    tickers = np.load(to / "tickers.npy").astype(str)
    tid = np.load(to / "ticker_id.npy").astype(np.int64)
    ok0 = np.load(to / "ok.npy")
    ret0, cost0 = np.load(to / "ret_bp.npy"), np.load(to / "cost_bp.npy")
    N = int(n.sum())
    day0 = np.repeat(np.arange(len(days)), n)
    cell0 = day0 * 32 + view
    key0 = (day0 * len(tickers) + tid) * 32 + view                # a decision: (day, ticker, window)
    assert len(np.unique(key0)) == N, "the written decisions repeat a (day, ticker, window)"
    if backup is not None:
        backup.mkdir(parents=True, exist_ok=True)
        b = backup / f"{tag}_{year}.json"
        if not b.exists():                                       # the meta.json from before any --sup write
            b.write_text((to / "meta.json").read_text())
    new = {}
    for spec in runs:
        label, run = spec.split("=", 1)
        assert label.startswith("sup_"), label
        S = sup_sizes(run, year, dev)
        assert list(S.days) == list(days), f"{run}: other days ({len(S.days)} against {len(days)})"
        # the decisions' tickers: from each day's cache file, by its row
        names = np.empty(len(S.row), dtype=object)
        off = np.concatenate([[0], np.cumsum(np.bincount(S.day, minlength=len(days)))])
        assert (np.diff(S.day) >= 0).all()
        for i, f in enumerate(S.files):
            with np.load(f) as c:
                names[off[i]:off[i + 1]] = c["tickers"][S.row[off[i]:off[i + 1]]].astype(str)
        names = names.astype(str)
        t = np.searchsorted(tickers, names).clip(max=len(tickers) - 1)
        known = tickers[t] == names
        key = np.where(known, (S.day.astype(np.int64) * len(tickers) + t) * 32 + S.view, -1)
        try:
            perm = decision_order(key0, key)                    # written decision i is the model's perm[i]
        except ValueError as e:
            raise SystemExit(f"{run}: {e} ({int((~known).sum()):,} of the model's decisions are a ticker the year's "
                             "written decisions do not have)")
        okd = S.ok[perm]
        if not (okd == ok0).all():
            raise SystemExit(f"{run}: ok differs on {int((okd != ok0).sum()):,} decisions ({int((okd & ~ok0).sum()):,} "
                             f"tradable for the model only, {int((ok0 & ~okd).sum()):,} for the written ones only)")
        dr, dc = np.abs(S.ret[perm] - ret0).max(), np.abs(S.cost[perm] - cost0).max()
        assert dr < 1e-3 and dc < 1e-3, f"{run}: other returns ({dr:.3g} bp) or costs ({dc:.3g} bp)"
        w = S.w[perm].astype(np.float64)
        sc = float(np.abs(w).max())
        w16 = (w / sc).astype(np.float32)                       # (the name is from the float16 days: the docstring)

        def grade(x):                                           # on the written decisions, in their order
            t_ = lambda a: torch.from_numpy(np.asarray(a)).to(dev)
            return D.grade(t_(x), t_(ret0.astype(np.float64)), t_(cost0.astype(np.float64)),
                           t_(day0 * D.HOURS + view // 4), t_(day0), len(days) * D.HOURS, len(days), S.efq,
                           win=t_(cell0))[0]
        here, stored = grade(w), grade(w16.astype(np.float64) * sc)
        tr = S.trainer
        gap, gap16 = abs(here["sharpe_win"] - tr["sharpe_win"]), abs(here["sharpe_win"] - stored["sharpe_win"])
        print(f"{label} {run}: 15-minute Sharpe {here['sharpe_win']:.4f} at {100 * here['eff']:.4f}% traded "
              f"(in the model's own order {S.grade['sharpe_win']:.4f} at {100 * S.grade['eff']:.4f}%); the trainer's "
              f"{tr['sharpe_win']:.4f} at {100 * tr['eff']:.4f}%: gap {gap:.2g}; the stored sizes' gap {gap16:.2g}",
              flush=True)
        assert gap < tol, f"the grade here is not the trainer's (within {tol:g})"
        # (a run that has all but stopped trading holds a handful of sizes, and another GPU's pass moves their ratio:
        #  within share_tol of the trainer's share, or within 0.0002% of all 15-minute windows)
        assert abs(here["eff"] - tr["eff"]) < max(share_tol * tr["eff"], 2e-6), \
            f"the share traded is not the trainer's ({100 * here['eff']:.5f}% here, {100 * tr['eff']:.5f}%)"
        assert gap16 < 0.01, "the stored sizes do not grade as the sizes"
        if S.efq_by:
            assert meta["cost"].startswith(f"{S.efq:g} x each stock-day's measured share"), meta["cost"]
        new[label] = (w16[None], {"run": run, "name": "train_sharpe_transformer", "model": "sharpe_transformer"},
                      sc, here, tr, stored)
        torch.cuda.empty_cache()
    for label, (w16, run_meta, sc, here, tr, stored) in new.items():   # only once every run has passed
        np.save(to / f"w_{label}.npy", w16)
        meta["runs"][label] = run_meta
        meta["scale"][label], meta["sharpe_win"][label] = [sc], [here["sharpe_win"]]
        meta["sharpe_win_trainer"][label], meta["sharpe_win_stored"][label] = [tr["sharpe_win"]], [stored["sharpe_win"]]
        meta["share_traded"][label], meta["share_traded_trainer"][label] = [here["eff"]], [tr["eff"]]
        meta["tolerance"][label] = tol
    tmp = to / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(to / "meta.json")
    print(f"added {', '.join(new)} to {to}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True, help="the fold's test year")
    ap.add_argument("--runs", nargs="+", default=None, metavar="LABEL=RUN:NAME", help="the policy heads "
                    "(v2/sharpe_decoder/<RUN>_<NAME>_models.pt); default: the fold's six reported runs")
    ap.add_argument("--tol", nargs="+", default=[], metavar="[PREFIX=]X", help="how far a head's 15-minute Sharpe "
                    "here may be from the trainer's: X for every label, or by a label's first two letters (fr=1.5); "
                    "default: 0.01")
    ap.add_argument("--share-tol", type=float, default=0.03, help="how far the share traded may be from the "
                    "trainer's, as a share of it (a supervised run within 0.0002%% of all windows passes too)")
    ap.add_argument("--tag", default="dyn", help="the output directory is DATA/v2/positions/<tag>_<year>")
    ap.add_argument("--forecasts", default=None, metavar="DIR", help="a directory of <RUN>/pred_<ridge>_<year>-<year>"
                    "{.npz,_x.npy}: a run whose test-year forecast is there is read from it (the run's last.pt is "
                    "linked beside it), the others from DATA/v2/wm_latent. For a fold whose heads were graded on "
                    "forecasts computed again on the trainer's GPU (2014): the local files are an earlier pass of "
                    "the same model, equal to rounding (correlation 0.99998), and regrade 0.01 Sharpe off")
    ap.add_argument("--sup", nargs="*", default=None, metavar="LABEL=RUN", help="add the Supervised (Sharpe) runs "
                    "(train_sharpe_transformer.py) to the year's written decisions (default: the fold's three, "
                    "sup_f0 sup_f1 sup_f2); nothing written before is changed")
    ap.add_argument("--add", action="store_true", help="add the --runs to the year's written decisions (or replace "
                    "the labels of the same name); nothing else written before is changed")
    ap.add_argument("--backup", default=None, metavar="DIR", help="--sup / --add: copy the year's meta.json to "
                    "DIR/<tag>_<year>.json before the first write (--add: and the w_<label>.npy it replaces to "
                    "DIR/<tag>_<year>/)")
    ap.add_argument("--float32", action="store_true", help="store the policy heads' sizes in float32, not float16 "
                    "(heads that have all but stopped trading: the docstring)")
    args = ap.parse_args()
    if args.sup is not None:
        tol = next((float(t) for t in args.tol if "=" not in t), 0.01)
        dump_sup(args.year, args.sup or sup_runs(args.year), args.tag, tol, args.share_tol,
                 Path(args.backup) if args.backup else None)
        return
    dev, year = "cuda", args.year
    tols = dict(TOL) | {k: float(v) for k, _, v in (t.partition("=") for t in args.tol) if v}
    tol_all = next((float(t) for t in args.tol if "=" not in t), None)
    torch.backends.cuda.matmul.allow_tf32 = True
    src = paths.DATA / "v2" / "sharpe_decoder"
    to = paths.DATA / "v2" / "positions" / f"{args.tag}_{year}"
    to.mkdir(parents=True, exist_ok=True)
    meta = {"year": year, "runs": {}, "scale": {}, "sharpe_win": {}, "sharpe_win_trainer": {}, "sharpe_win_stored": {},
            "share_traded": {}, "share_traded_trainer": {}, "tolerance": {}}
    key, written, new = None, None, {}
    if args.add:                                                # the written decisions: every run must decide on them
        assert args.runs, "--add: with --runs"
        meta = json.loads((to / "meta.json").read_text())
        assert meta["year"] == year
        written = {k: np.load(to / f"{k}.npy") for k in ("days", "n", "view", "ok", "ret_bp", "cost_bp")}
    for spec in args.runs or default_runs(year):
        label, rest = spec.split("=", 1)
        run, name = rest.split(":", 1)
        K = torch.load(src / f"{run}_{name}_models.pt", map_location="cpu", weights_only=False)
        assert K["year"] == year, f"{run}: the heads' test year is {K['year']}"
        ridge, efq = K["args"]["ridge"], K["efq"]
        _, efq_by = D.cost_setting(None, None, (efq, K["args"].get("efq_by")))       # the heads' own cost
        run_dir = paths.DATA / "v2" / "wm_latent" / run
        if args.forecasts and (Path(args.forecasts) / run / f"pred_{ridge}_{year}-{year}.npz").exists():
            ck, run_dir = run_dir / "last.pt", Path(args.forecasts) / run
            if ck.exists() and not (run_dir / "last.pt").exists():
                (run_dir / "last.pt").symlink_to(ck)            # Store reads the cache's name from it
            meta.setdefault("forecasts_from", {})[label] = str(run_dir)
        S = D.Store(run_dir, ridge, dev, only=f"{year}-{year}", efq_by=efq_by)
        assert (S.year == year).all()
        with np.load(run_dir / f"pred_{ridge}_{year}-{year}.npz") as P:
            days, n, row, view = P["day"], P["n"], P["row"].astype(np.int64), P["view"].astype(np.int8)
        assert (days == S.days).all() and (view == S.view.cpu().numpy()).all()
        if written is not None:                                 # --add: the written decisions, not this run's
            assert (written["days"].astype(str) == days.astype(str)).all() and (written["n"] == n).all() \
                and (written["view"] == view).all(), f"{run}: other decisions than the written ones"
            assert (written["ok"] == S.ok.cpu().numpy()).all(), f"{run}: ok differs from the written decisions'"
            assert (written["ret_bp"] == S.ret.cpu().numpy().astype(np.float32)).all() \
                and (written["cost_bp"] == S.cost.cpu().numpy().astype(np.float32)).all(), \
                f"{run}: other returns or costs than the written ones"
            assert meta["cost"].startswith(f"{efq:g} x each stock-day's measured share" if efq_by else f"a flat {efq:g} "), meta["cost"]
        elif key is None:                                       # the decisions, once: the first run's
            key = (days, n, row, view)
            off = np.concatenate([[0], np.cumsum(n)])
            names, shift, quoted = [], [], []
            for i, d in enumerate(days):
                with np.load(paths.DATA / "v2" / "view_latents" / S.enc / f"{d}.npz") as c:
                    r, v = row[off[i]:off[i + 1]], view[off[i]:off[i + 1]]
                    names.append(c["tickers"][r].astype(str))
                    quoted.append((c["hs_in"][r, v] + c["hs_out"][r, v]) * 1e4)
                    shift.append(int(c["shift"]))
            names = np.concatenate(names)
            tickers, tid = np.unique(names, return_inverse=True)
            ok = S.ok.cpu().numpy()
            quoted = np.nan_to_num(np.concatenate(quoted)).astype(np.float32) * ok
            for nm, a in (("days", days.astype(str)), ("shift", np.array(shift, np.int32)), ("n", n.astype(np.int32)),
                          ("tickers", tickers), ("ticker_id", tid.astype(np.int32)), ("view", view), ("ok", ok),
                          ("ret_bp", S.ret.cpu().numpy().astype(np.float32)),
                          ("cost_bp", S.cost.cpu().numpy().astype(np.float32)),
                          ("quoted_bp", quoted),
                          ("half_spread", S.ls.exp().cpu().numpy().astype(np.float32)),
                          ("vol", S.lv.exp().cpu().numpy().astype(np.float32))):
                np.save(to / f"{nm}.npy", a)
            ret0, cost0 = S.ret.clone(), S.cost.clone()
            meta |= {"days": len(days), "decisions": int(len(view)), "tradable": int(ok.sum()), "tickers": len(tickers),
                     "cost": f"{efq:g} x each stock-day's measured share of the quoted spread" if efq_by
                     else f"a flat {efq:g} of the quoted spread", "efq_note": S.efq_note}
        else:
            assert all((a == b).all() for a, b in zip(key, (days, n, row, view))), f"{run}: other decisions"
            assert torch.equal(S.ret, ret0) and torch.equal(S.cost, cost0), f"{run}: other returns or costs"
        xd, side, rv, p = G.year_inputs(S, K)
        nd, cell = len(S.days), S.day * 32 + S.view

        def sharpe(w):
            return D.grade(w * S.ok, S.ret, S.cost, S.hour, S.day, nd * D.HOURS, nd, efq, win=cell)[0]
        W, scale, here, stored, share = [], [], [], [], []
        for sd_ in K["models"]:
            model = D.Decoder(K["k"], K["coef"].float(), K["hidden"], True, K["scale"], K["psd"], K["side"]).to(dev)
            model.load_state_dict(sd_)
            model.eval()
            with torch.no_grad():
                w = torch.cat([model(xd[s:s + D.CHUNK].float(), side[s:s + D.CHUNK], efq, rv[s:s + D.CHUNK])
                               for s in range(0, len(xd), D.CHUNK)]) * S.ok
            g = sharpe(w)
            sc = float(w.abs().max())
            w16 = (w / sc).float() if args.float32 else (w / sc).half()
            W.append(w16.cpu().numpy())
            scale.append(sc)
            here.append(g["sharpe_win"])
            share.append(g["eff"])
            stored.append(sharpe(w16.float() * sc)["sharpe_win"])
        trainer = [t["sharpe_win"] for t in K["test"]]
        gap = max(abs(a - b) for a, b in zip(here, trainer))
        share_t = [t["eff"] for t in K["test"]]
        tol = tol_all if tol_all is not None else tols.get(label[:2], 0.01)
        gap16 = max(abs(a - b) for a, b in zip(here, stored))
        print(f"{label} {run} {name}: {len(W)} heads, 15-minute Sharpe " + " / ".join(f"{v:.2f}" for v in here)
              + f" at " + " / ".join(f"{100 * v:.2f}%" for v in share) + f" traded; the largest gap to the trainer's "
              f"grades {gap:.2g}, to the stored sizes' {gap16:.2g}", flush=True)
        assert gap < tol, f"the grades here are not the trainer's (within {tol:g})"
        # (as for the supervised runs below: within share_tol of the trainer's share, or within 0.0002% of all
        #  15-minute windows -- a head that has all but stopped trading holds a handful of sizes)
        assert all(abs(a - b) < max(args.share_tol * b, 2e-6) for a, b in zip(share, share_t)), \
            "the share traded is not the trainer's (" + ", ".join(
                f"{100 * a:.5f}% here / {100 * b:.5f}%" for a, b in zip(share, share_t)) + ")"
        assert gap16 < 0.01, "the stored sizes do not grade as the sizes"
        new[label] = (np.stack(W), {"run": run, "name": name, "ridge": ridge}, scale, here, trainer, stored, share,
                      share_t, tol)
        if not args.add:
            np.save(to / f"w_{label}.npy", new[label][0])
        S = xd = side = rv = p = None
        torch.cuda.empty_cache()
    if args.add and args.backup:                                # what is about to be replaced
        b = Path(args.backup)
        (b / f"{args.tag}_{year}").mkdir(parents=True, exist_ok=True)
        if not (b / f"{args.tag}_{year}.json").exists():
            (b / f"{args.tag}_{year}.json").write_text((to / "meta.json").read_text())
        for label in new:
            old = to / f"w_{label}.npy"
            if old.exists() and not (b / f"{args.tag}_{year}" / old.name).exists():
                shutil.copy2(old, b / f"{args.tag}_{year}" / old.name)
    for label, (W, run_meta, scale, here, trainer, stored, share, share_t, tol) in new.items():
        if args.add:                                            # only once every run has passed
            np.save(to / f"w_{label}.npy", W)
        meta["runs"][label] = run_meta
        meta["scale"][label], meta["sharpe_win"][label], meta["sharpe_win_trainer"][label] = scale, here, trainer
        meta["sharpe_win_stored"][label], meta["share_traded"][label] = stored, share
        meta["share_traded_trainer"][label], meta["tolerance"][label] = share_t, tol
    tmp = to / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(to / "meta.json")
    print(f"wrote {to}: {meta['decisions']:,} decisions ({meta['tradable']:,} tradable) of {meta['days']} days, "
          f"{meta['tickers']:,} tickers, {len(meta['runs'])} runs", flush=True)


if __name__ == "__main__":
    main()
