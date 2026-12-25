"""The latents-only policy heads (train_sharpe_transformer.py --backbone last | mean | pool | same | recent; runs
<fold>_hist_<kind>_p<sets>_d128_s2000_dyn[_s1|_s2]) under the paper's grade: every run's sizes on its test year
written beside the year's decisions (DATA/v2/positions/hist_<year>, dump_positions.py's --sup route: the model reads
the test year's set 1 as its trainer's evaluate() does, and its 15-minute Sharpe here must be the trainer's), then
graded on all stock-days and on the liquid sample under the minimum position (liquid_grades.py ->
DATA/v2/minpos[/liquid]/sharpe_transformer/<run>/result.json).

    uv run scripts/v2/grade_hist.py --years 2015            # one process a year: run the years side by side

The year's decisions are written with the reported World Model's head (liquid_sweeps.CARRIER), as the sweeps' are.
A year's test days are read to the GPU once for all its runs (the runs of a fold share the latents' projection; a
run with another one reads them again). A run whose grade here is not the trainer's (--tol) is reported and left out;
the others are written; a step the GPU has no room for (the years' processes share the card) is tried again after a
minute. Runs already written are skipped (a year with nothing new is not graded again), so the
script is run again as runs come in.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dump_positions as DP  # noqa: E402
import liquid_sweeps as LS  # noqa: E402
from liquid_sweeps import py  # noqa: E402
import train_sharpe_transformer as ST  # noqa: E402

TAG = "hist"
_days, _memo = ST.Days, {}


def days_once(te, files, mu, W, dev, back, **kw):
    """ST.Days, kept for the next run that asks for the same days with the same projection (one kept)."""
    key = (str(te[0]), len(te), len(files), hashlib.md5(mu.tobytes() + W.tobytes()).hexdigest(), back, repr(sorted(kw.items())))
    if key not in _memo:
        _memo.clear()
        torch.cuda.empty_cache()
        _memo[key] = _days(te, files, mu, W, dev, back, **kw)
    return _memo[key]


def patiently(what, tries: int = 40):
    """what(), again after a minute when the GPU had no room for it (the other years' processes share the card)."""
    for i in range(tries):
        try:
            return what()
        except (torch.OutOfMemoryError, subprocess.CalledProcessError) as e:
            if i == tries - 1 or (isinstance(e, subprocess.CalledProcessError) and i >= 5):
                raise
            _memo.clear()
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  no room on the GPU or a failed step ({type(e).__name__}): again in a minute", flush=True)
            time.sleep(60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--kinds", nargs="+", default=["last", "mean", "pool", "same", "recent4", "recent8"])
    ap.add_argument("--sets", type=int, nargs="+", default=[10, 38])
    ap.add_argument("--tol", type=float, default=0.1, help="how far a run's 15-minute Sharpe here may be from its trainer's")
    ap.add_argument("--share-tol", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=None, help="at most this many new runs a year (a timing check)")
    args = ap.parse_args()
    ST.Days = days_once
    for year in args.years:
        B = LS.base(year)
        to = LS.V2 / "positions" / f"{TAG}_{year}"
        if not (to / "meta.json").exists():                     # the decisions, written with the reported head
            patiently(lambda: py("scripts/v2/dump_positions.py", "--year", str(year), "--tag", TAG, "--runs",
                                    f"{LS.CARRIER}={B}_sh10n10:" + LS.HEAD.format(steps=2000, days="", feat="", abl=""), "--float32"))
        specs = []
        for p in args.sets:
            for k in args.kinds:
                for i, s in enumerate(("", "_s1", "_s2")):
                    run = f"{B}_hist_{k}_p{p}_d128_s2000_dyn{s}"
                    if LS.sup_ready(run):
                        specs.append(f"sup_{k}_p{p}_s{i}={run}")
        done = set(json.loads((to / "meta.json").read_text())["runs"])
        new = [s for s in specs if s.split("=")[0] not in done][:args.limit]
        print(f"{year}: {len(specs)} runs here, {len(specs) - len([s for s in specs if s.split('=')[0] not in done])} written, {len(new)} to write", flush=True)
        if not new and all(LS.graded(s) for s in specs):         # nothing came in since the last time
            continue
        failed = []
        for s in new:
            t = time.time()
            try:
                patiently(lambda: DP.dump_sup(year, [s], TAG, args.tol, args.share_tol, None))
                torch.cuda.empty_cache()
            except (AssertionError, SystemExit) as e:
                failed.append(s)
                print(f"NOT WRITTEN {year} {s}: {e}", flush=True)
            print(f"  ({time.time() - t:.0f} s)", flush=True)
        _memo.clear()
        torch.cuda.empty_cache()
        done = set(json.loads((to / "meta.json").read_text())["runs"])
        labels = sorted(s.split("=")[0] for s in specs if s.split("=")[0] in done)
        if labels:
            py("scripts/v2/liquid_grades.py", "--years", str(year), "--tag", TAG, "--labels", *labels)
        print(f"{year}: graded {len(labels)} runs; not written {len(failed)}: {' '.join(f.split('=')[0] for f in failed)}", flush=True)


if __name__ == "__main__":
    main()
