"""The saved models' sizes graded on the liquid sample, and under the minimum-position rule -- no model is trained.

    uv run --no-sync python scripts/v2/liquid_grades.py [--years 2014 ... 2024] [--tag dyn] [--labels wm_f0 ...]

The liquid sample (scripts/financial/liquidity.py, the financial report's liquid universe): a stock-day is in it when,
over the 20 market days before the day, the stock traded at least $10M a day on average and had a trade in at least
20% of the regular session's one-minute bars, and its market value at the previous close was at least $1B. Everything
is known before the day opens; nothing of the day itself or after it enters.

Reads what dump_positions.py wrote (DATA/v2/positions/<tag>_<year>: every decision of the test year's first shifted
set, its return and cost, and each model's size on it), keeps the decisions of liquid stock-days and grades each
model's sizes on them with the trainers' own grade (train_sharpe_decoder.grade: the 15-minute Sharpe sharpe_win, the
share traded eff = (sum |w|)^2 / (N sum w^2) with N the liquid decisions, ...). A size outside the sample is dropped,
not moved: the models are the reported ones, trained on all stock-days.

Writes, for the figures (plot_flops_shift.py and the scripts that read through it, CFWM_SAMPLE=liquid), a copy of each
model's result file under DATA/v2/liquid/ with the same name and layout and the liquid grades in place of the
whole-sample ones:

    liquid/sharpe_decoder/<run>_<name>.json          years[<year>].seeds[i] (a policy head a seed), flops kept
    liquid/sharpe_transformer/<run>/result.json      test, spent kept

The whole-sample files are not touched. What a copy leaves out (the rules, the curves) has not been graded on the
liquid sample; the grade on the fold's training years ("train") is there once grade_other_years.py --what train has
made it (with_train); "sample" in each copy says what was kept. A check on the way: the
sizes graded on all decisions must give the Sharpe dump_positions.py stored (meta.json), within 0.01.

THE MINIMUM POSITION (min_position.py; the reported grades). The same sizes with every one under the
model's own training-years size set to 0, graded the same way, on all stock-days and on the liquid sample: two more
copies with the same names and layout,

    minpos/sharpe_decoder/...,  minpos/sharpe_transformer/...                    all stock-days
    minpos/liquid/sharpe_decoder/...,  minpos/liquid/sharpe_transformer/...      the liquid sample

Each grade there also has traded (the share of the sample's decisions that hold a position: the figures' % traded),
positions (their number) and min_size (the model's reference size, in its own units). The figures read these two by
default; the files without the rule (the trainers' own and liquid/) stay as they are.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "financial"), str(ROOT / "scripts" / "v2")]
import liquidity as LQ  # noqa: E402
import liquid_sweeps as LS  # noqa: E402
import min_position as MP  # noqa: E402
import portfolio as P  # noqa: E402
import train_sharpe_decoder as D  # noqa: E402

V2 = P.DATA / "v2"
OUT = V2 / "liquid"
MIN = V2 / MP.TREE                                              # the grades under the minimum-position rule: all
MIN_LIQ = MIN / "liquid"                                        # stock-days, and the liquid sample
WHAT = ("the liquid sample: over the 20 market days before the day, mean dollars traded >= $10M and a trade in >= 20% "
        "of one-minute bars; market value >= $1B at the previous close")
KEEP_YEAR = ("train_days", "test_days", "sets", "flops")       # of a policy-head file's year: not grades
KEEP_SEED = ("seed", "flops", "flops_decoder", "seconds")


class Decisions:
    """A year's written decisions and their liquid mask."""

    def __init__(self, year: int, tag: str):
        self.year, self.dir = year, V2 / "positions" / f"{tag}_{year}"
        self.meta = json.loads((self.dir / "meta.json").read_text())
        L = lambda n: np.load(self.dir / f"{n}.npy", mmap_mode="r")          # noqa: E731
        self.days, self.tickers = np.asarray(L("days")).astype(str), np.asarray(L("tickers")).astype(str)
        n, self.view = np.asarray(L("n")).astype(np.int64), np.asarray(L("view")).astype(np.int64)
        self.day = np.repeat(np.arange(len(self.days)), n)
        tid = np.asarray(L("ticker_id")).astype(np.int64)
        self.ok = np.asarray(L("ok")).astype(bool)
        self.ret, self.cost = np.asarray(L("ret_bp"), np.float64), np.asarray(L("cost_bp"), np.float64)
        self.efq = P.efq_of(self.meta)
        self.liquid = LQ.liquid(year, self.days, self.tickers)[self.day, tid]
        self.L = L

    def sizes(self, label: str) -> np.ndarray:
        """(heads, N) float64, each head in its own units."""
        return np.asarray(self.L(f"w_{label}"), np.float64) * np.asarray(self.meta["scale"][label], np.float64)[:, None]

    def grade(self, w: np.ndarray, keep: np.ndarray | None = None) -> dict:
        """train_sharpe_decoder.grade of sizes w on the decisions ``keep`` (None: all of them)."""
        k = slice(None) if keep is None else keep
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a[k]))            # noqa: E731
        nd = len(self.days)
        return D.grade(t(w), t(self.ret), t(self.cost), t(self.day * D.HOURS + self.view // 4), t(self.day),
                       nd * D.HOURS, nd, self.efq, win=t(self.day * 32 + self.view))[0]


def with_train(side: Path, out: dict | None = None) -> dict | None:
    """The liquid grade on the fold's training years (grade_other_years.py --what train: <result>_train.json beside a
    policy head's file, train.json in a supervised run's directory) put into the liquid result file as "train", where
    the figures read the in-sample grade. ``out``: the result about to be written (returned with it); None: the file
    that is there is written again with it, if there is one."""
    sup = side.name == "train.json"
    to = side.parent / "result.json" if sup else side.with_name(side.name.replace("_train.json", ".json"))
    if not side.exists() or (out is None and not to.exists()):
        return out
    t = json.loads(side.read_text())
    res = out if out is not None else json.loads(to.read_text())
    if sup:
        res["train"] = t["train"][0]
    else:
        seeds = res["years"][str(t["fold"])]["seeds"]
        assert len(seeds) == len(t["train"]), f"{to.name}: {len(seeds)} heads, {len(t['train'])} graded in sample"
        for s, g in zip(seeds, t["train"]):
            s["train"] = g
    if out is None:
        tmp = to.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.replace(to)
    return res


def write(to: Path, out: dict) -> None:
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = to.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(to)


def one_year(year: int, tag: str, labels: list[str] | None) -> list[tuple]:
    Y = Decisions(year, tag)
    sample = {"what": WHAT, "decisions": int(Y.liquid.sum()), "of": int(len(Y.liquid)),
              "tradable": int((Y.liquid & Y.ok).sum()), "of_tradable": int(Y.ok.sum()), "positions": str(Y.dir)}
    whole = {"what": "all stock-days", "decisions": int(len(Y.liquid)), "positions": str(Y.dir)}
    rule = {"min_position": {"what": MP.WHAT, "c": MP.C}}
    print(f"{year}: {sample['decisions']:,} of {sample['of']:,} decisions are liquid stock-days "
          f"({100 * sample['decisions'] / sample['of']:.1f}%)", flush=True)
    rows = []
    for label, r in Y.meta["runs"].items():
        if (labels and label not in labels) or label == LS.CARRIER:    # (a carrier is there for its decisions alone)
            continue
        W = Y.sizes(label)
        full = [Y.grade(w) for w in W]
        stored = Y.meta["sharpe_win"][label]
        gap = max(abs(g["sharpe_win"] - s) for g, s in zip(full, stored))
        assert gap < 0.01, f"{year} {label}: the sizes grade {gap:.3g} off what dump_positions.py stored"
        liq = [Y.grade(w, Y.liquid) for w in W]
        if Y.L(f"w_{label}").dtype == np.float16:               # sizes stored with few bits: do they carry the sample?
            coarse = max(float(a[a < 256 * 5.96e-8 * s].sum() / a.sum())
                         for a, s in zip(np.abs(W[:, Y.liquid]), Y.meta["scale"][label]))
            if coarse > 0.01:
                print(f"  {label}: {100 * coarse:.1f}% of its liquid size is stored with under 8 bits (float16)", flush=True)
            assert coarse < 0.05, f"{year} {label}: write its sizes again in float32 (dump_positions.py)"
        kept = float(np.mean([np.abs(w[Y.liquid]).sum() / np.abs(w).sum() for w in W]))
        sup = r.get("model") == "sharpe_transformer"
        R = [MP.of_sup(r["run"])] if sup else MP.of_heads(r["run"], r["name"], year)
        assert len(R) == len(W), f"{year} {label}: {len(R)} reference sizes, {len(W)} heads written"
        C = [MP.cut(w, x) for w, x in zip(W, R)]                # the positions: sizes at least the model's usual one
        cut = [Y.grade(c) | MP.counts(c) | {"min_size": x} for c, x in zip(C, R)]
        cut_liq = [Y.grade(c, Y.liquid) | MP.counts(c[Y.liquid]) | {"min_size": x} for c, x in zip(C, R)]
        kept_cut = float(np.mean([np.abs(c[Y.liquid]).sum() / max(np.abs(c).sum(), 1e-300) for c in C]))
        trees = ((OUT, liq, sample | {"size_kept": kept}), (MIN, cut, whole | rule),
                 (MIN_LIQ, cut_liq, sample | {"size_kept": kept_cut} | rule))
        if sup:
            src = V2 / "sharpe_transformer" / r["run"] / "result.json"
            j = json.loads(src.read_text())
            for tree, g, smp in trees:
                out = {k: j[k] for k in ("args", "steps", "train_days", "spent") if k in j}
                out |= {"sample": smp, "test": g[0]}
                to = tree / "sharpe_transformer" / r["run"] / "result.json"
                with_train(to.with_name("train.json"), out)
                write(to, out)
        else:
            src = V2 / "sharpe_decoder" / f"{r['run']}_{r['name']}.json"
            j = json.loads(src.read_text())
            y = j["years"][str(year)]
            assert len(y["seeds"]) == len(liq), f"{src.name}: {len(y['seeds'])} heads, {len(liq)} written"
            for tree, g, smp in trees:
                seeds = [{k: s[k] for k in KEEP_SEED if k in s} | x for s, x in zip(y["seeds"], g)]
                out = {"args": j["args"], "sample": smp,
                       "years": {str(year): {k: y[k] for k in KEEP_YEAR if k in y} | {"seeds": seeds}}}
                to = tree / "sharpe_decoder" / src.name
                with_train(to.with_name(to.stem + "_train.json"), out)
                write(to, out)
        m = lambda g, k: float(np.mean([x[k] for x in g]))                   # noqa: E731
        rows.append((year, label, m(full, "sharpe_win"), 100 * m(full, "eff"), m(liq, "sharpe_win"),
                     100 * m(liq, "eff"), 100 * kept, m(cut, "sharpe_win"), 100 * m(cut, "traded"),
                     m(cut_liq, "sharpe_win"), 100 * m(cut_liq, "traded")))
        v = rows[-1]
        print(f"  {label:8s} all {v[2]:7.2f} at {v[3]:.3f}% traded | liquid {v[4]:7.2f} at {v[5]:.3f}% ({v[6]:.0f}% of size "
              f"kept) || positions alone: all {v[7]:7.2f}, {v[8]:.3f}% of decisions | liquid {v[9]:7.2f}, {v[10]:.3f}%",
              flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2014, 2025)))
    ap.add_argument("--tag", default="dyn", help="the positions are DATA/v2/positions/<tag>_<year>")
    ap.add_argument("--labels", nargs="+", default=None, help="only these models of the year (default: all written)")
    args = ap.parse_args()
    rows = [r for y in args.years if (V2 / "positions" / f"{args.tag}_{y}" / "meta.json").exists()
            for r in one_year(y, args.tag, args.labels)]
    if args.tag != "dyn":                                       # (an arm's mean is over its seeds: the reported runs)
        return
    arms = sorted({r[1].rsplit("_", 1)[0] for r in rows})
    for cols, what in (((7, 9), "the positions alone (the minimum-position rule): % of decisions with a position"),
                       ((2, 4), "every size, no minimum: participation ratio")):
        print(f"\nmean over the models of an arm: 15-minute Sharpe at % traded, all stock-days | liquid sample -- {what}")
        for y in sorted({r[0] for r in rows}):
            s = [f"{a} " + " | ".join(f"{np.mean([r[i] for r in rows if r[0] == y and r[1].startswith(a + '_')]):6.2f} at "
                                      f"{np.mean([r[i + 1] for r in rows if r[0] == y and r[1].startswith(a + '_')]):.3f}%"
                                      for i in cols) for a in arms]
            print(f"{y}  " + "    ".join(s))


if __name__ == "__main__":
    main()
