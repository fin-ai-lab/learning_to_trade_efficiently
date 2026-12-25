"""The latents-only policy heads' table (LaTeX rows): Net Sharpe (15-minute windows) with % traded, under the minimum
position, on the liquid sample and on all stock-days (grade_hist.py's files), ten and 38 sets, FLOPs = the run's own
count + encoding the sets it reads. A year's value is the mean of the seeds that are in; the ten test years 2015-2024
weigh the same.

    PYTHONPATH=plots uv run scripts/v2/hist_table.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

import plot_flops_shift as fs
from liquid_sweeps import V2, base

ROWS = [("last", "Latest embedding alone"), ("mean", r"\quad + mean of all earlier embeddings"),
        ("pool", r"\quad + mean of each day's embeddings"),
        ("same", r"\quad + same time on the two earlier days"), ("recent4", "Latest four embeddings")]
YEARS = range(2015, 2025)


def cell(kind: str, sets: int, tree: str):
    """(Sharpe, % traded, FLOPs, seeds a year) of a configuration: the mean over the years of each year's seed mean."""
    ys, n = [], []
    for y in YEARS:
        v = []
        for s in ("", "_s1", "_s2"):
            f = V2 / tree / "sharpe_transformer" / f"{base(y)}_hist_{kind}_p{sets}_d128_s2000_dyn{s}" / "result.json"
            if f.exists():
                r = json.loads(f.read_text())
                own = r["spent"]["flops"] * (0.75 if r["args"].get("head_rows") else 1.0)   # (--head-rows counts the head 8x, at once 6x)
                v.append((r["test"]["sharpe_win"], 100 * r["test"]["traded"], own + sets * fs.set_flops(y)))
        if not v:
            return None
        ys.append(np.mean(v, axis=0)); n.append(len(v))
    return *np.mean(ys, axis=0), n


def tex(f: float) -> str:
    e = int(np.floor(np.log10(f)))
    return f"${f / 10 ** e:.1f}\\times10^{{{e}}}$"


num = lambda x: f"{x:.2f}".replace("-", "$-$")                  # noqa: E731
for kind, name in ROWS:
    out = [name]
    for sets in (10, 38):
        liq, full = cell(kind, sets, "minpos/liquid"), cell(kind, sets, "minpos")
        if liq is None or full is None:
            out += ["--"] * 3
            print(f"# {kind} p{sets}: a year has no run", file=sys.stderr)
            continue
        out += [tex(full[2]), f"{num(liq[0])} ({liq[1]:.3f})", f"{num(full[0])} ({full[1]:.3f})"]
        print(f"# {kind} p{sets}: seeds a year {full[3]}", file=sys.stderr)
    print(" & ".join(out) + r" \\")
