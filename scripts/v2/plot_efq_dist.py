"""How the share of the quoted spread paid (EFQ) is spread over the universe's stock-days, year by year and month by
month -- and, month by month, the quoted spread it multiplies and the cost that comes out.

    uv run --no-sync python scripts/v2/plot_efq_dist.py [--first 2009] [--last 2024] [--out plots/paper/fig_efq]

Reads efq_table.py's files (paths.EFQ: efq_{year}.parquet, a row a stock-day of the
universe; efq = the day's dollar-weighted effective spread over its time-weighted quoted spread, clipped to [0, 2]) --
the numbers the dynamic EFQ charges by -- and, for the same stock-days, pull_wrds_spreads.py's quoted spread
(time-weighted over the session, as a share of the mid). Every stock-day counts once. Two figures:

    <out>_by_year    a point a year: the EFQ's median stock-day, the middle half (25-75%) and the 10-90% band
    <out>_by_month   a point a month, three panels one over the other:
                       the EFQ (the same picture as by year);
                       the quoted spread, in basis points of the mid;
                       the cost of a round trip, in basis points of the mid: EFQ x quoted spread (in + out; what the
                       stock's own trades paid that day), and dashed the median at the flat 0.5 (half the quote);
                       both on one linear axis, 0 to 60 bp: the 10-90% band's top (90-220 bp) is off the panel, the
                       csv has it

and <out>_by_year.csv / <out>_by_month.csv with the plotted quantiles and the stock-days behind each point. The dashed
line is a flat 0.5, half the quote, for comparison.

CFWM_SAMPLE=liquid: the same over the liquid sample's stock-days alone (scripts/financial/liquidity.py: over the 20
market days before, mean dollars traded >= $10M and a trade in >= 20% of one-minute bars; market value >= $1B at the
previous close) -> <out>_by_month_liquid only (.pdf, .png, .csv); the by-year figure is not drawn for it.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import plot_flops_paper as pp
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from style import apply_style, save_figure

from causal_fwm import paths

SRC = paths.EFQ
FS = 9                                                          # one font size for the whole figure
COL = "tab:blue"
GREY = "#888888"
QS = [0.10, 0.25, 0.50, 0.75, 0.90]
SAMPLE = os.environ.get("CFWM_SAMPLE", "")                      # "liquid": the liquid sample's stock-days alone
assert SAMPLE in ("", "liquid"), SAMPLE


def liquid_rows(year: int, m: pd.DataFrame) -> np.ndarray:
    """(len(m),) bool: the rows of a year's stock-days (date, ticker) that are in the liquid sample."""
    sys.path.insert(0, str(pp.ROOT / "scripts" / "financial"))
    import liquidity as LQ
    days, di = np.unique(m.date.to_numpy().astype(str), return_inverse=True)
    tickers, ti = np.unique(m.ticker.to_numpy().astype(str), return_inverse=True)
    return LQ.liquid(year, days, tickers)[di, ti]
BP_TOP = 40 if os.environ.get("CFWM_SAMPLE") else 60          # the basis-point panels' axis: 0 to this, linear (the liquid sample's spreads are narrower)


def quantiles(d: pd.DataFrame, key: pd.Series, col: str = "efq", prefix: str = "") -> pd.DataFrame:
    g = d[col].groupby(key)
    t = g.quantile(QS).unstack()
    t.columns = [f"{prefix}q{int(100 * q)}" for q in QS]
    t[f"{prefix}mean"] = g.mean()
    return t


def style() -> None:
    apply_style()
    plt.rcParams.update(dict.fromkeys(("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize",
                                       "legend.fontsize"), FS))


def band(ax, x, t: pd.DataFrame, prefix: str = "", marker: bool = False) -> None:
    ax.fill_between(x, t[f"{prefix}q10"], t[f"{prefix}q90"], color=COL, alpha=0.15, lw=0)
    ax.fill_between(x, t[f"{prefix}q25"], t[f"{prefix}q75"], color=COL, alpha=0.30, lw=0)
    ax.plot(x, t[f"{prefix}q50"], color=COL, lw=1.6, **({"marker": "o", "ms": 3.5} if marker else {}))


def legend(target, y: float) -> None:
    target.legend(handles=[Line2D([], [], color=COL, lw=1.6, label="Median"),
                           Patch(color=COL, alpha=0.30, lw=0, label="25-75%"),
                           Patch(color=COL, alpha=0.15, lw=0, label="10-90%"),
                           Line2D([], [], color=GREY, lw=0.9, ls="--", label="Flat 0.5")],
                  loc="upper center", bbox_to_anchor=(0.5, y), ncol=4, frameon=False, fontsize=FS, columnspacing=1.4,
                  handlelength=1.6)


def draw_year(t: pd.DataFrame, out: str) -> None:
    style()
    x = t.index.to_numpy()
    fig, ax = plt.subplots(figsize=(pp.WIDTH, 2.3))
    band(ax, x, t, marker=True)
    ax.axhline(0.5, color=GREY, lw=0.9, ls="--", zorder=1)
    ax.set_ylabel("Share of Quoted Spread Paid")
    ax.set_ylim(0, max(1.5, float(t.q90.max()) * 1.05))
    ax.set_xticks(list(x)[::3])
    ax.set_xlim(x[0] - 0.4, x[-1] + 0.4)
    legend(ax, 1.2)
    save_figure(fig, out)
    plt.close(fig)
    t.to_csv(f"{out}.csv", float_format="%.4f")
    print(f"{out}.pdf / .png / .csv")


def draw_month(t: pd.DataFrame, out: str) -> None:
    style()
    x = pd.to_datetime(t.index + "-15").to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(pp.WIDTH, 5.6), sharex=True)
    ax = axes[0]
    band(ax, x, t)
    ax.axhline(0.5, color=GREY, lw=0.9, ls="--", zorder=1)
    ax.set_ylabel("Share of Quoted\nSpread Paid (EFQ)")
    ax.set_ylim(0, max(1.5, float(t.q90.max()) * 1.05))
    for ax, prefix, label in ((axes[1], "quoted_bp_", "Quoted Spread (bp)"), (axes[2], "cost_bp_", "Round-Trip Cost (bp)")):
        band(ax, x, t, prefix)
        ax.set_ylabel(label)
        ax.set_ylim(0, BP_TOP)                                  # the widest tenth of stock-days runs off the top
        ax.set_yticks(range(0, BP_TOP + 1, 20))
    axes[2].plot(x, t.flat_cost_bp_q50, color=GREY, lw=0.9, ls="--", zorder=3)     # the median round trip at half the quote
    axes[2].set_xlim(x[0], x[-1])
    fig.align_ylabels(axes)
    legend(axes[0], 1.25)
    fig.subplots_adjust(hspace=0.16)
    save_figure(fig, out)
    plt.close(fig)
    t.to_csv(f"{out}.csv", float_format="%.4f")
    print(f"{out}.pdf / .png / .csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=2009)
    ap.add_argument("--last", type=int, default=2024)
    ap.add_argument("--out", default=str(pp.ROOT / "plots/paper/fig_efq"))
    args = ap.parse_args()
    parts = []
    for y in range(args.first, args.last + 1):
        e = pd.read_parquet(SRC / f"efq_{y}.parquet", columns=["date", "ticker", "efq"])
        s = pd.read_parquet(SRC.parent / f"spreads_{y}.parquet", columns=["date", "ticker", "quoted_pct"])
        m = e.merge(s, on=["date", "ticker"], how="left", validate="one_to_one")
        assert m.quoted_pct.notna().all(), f"{y}: a stock-day of the cost table without its quoted spread"
        if SAMPLE:
            keep = liquid_rows(y, m)
            print(f"{y}: {keep.sum():,} of {len(m):,} stock-days are in the liquid sample ({100 * keep.mean():.1f}%)")
            m = m[keep]
        parts.append(m.drop(columns="ticker"))
    d = pd.concat(parts, ignore_index=True)
    d["quoted_bp"] = 1e4 * d.quoted_pct                         # quoted_pct is a share of the mid
    d["cost_bp"] = d.efq * d.quoted_bp                          # in + out: efq x half the quote, twice
    year = d.date.str[:4].astype(int).rename("year")
    ty = quantiles(d, year)
    ty["stock_days"] = d.efq.groupby(year).size()
    print(ty.to_string(float_format=lambda v: f"{v:.3f}"))
    if not SAMPLE:
        draw_year(ty, f"{args.out}_by_year")
    month = d.date.str[:7].rename("month")
    tm = pd.concat([quantiles(d, month), quantiles(d, month, "quoted_bp", "quoted_bp_"),
                    quantiles(d, month, "cost_bp", "cost_bp_")], axis=1)
    tm["flat_cost_bp_q50"] = 0.5 * tm.quoted_bp_q50
    tm["stock_days"] = d.efq.groupby(month).size()
    yr = pd.concat([quantiles(d, year, "quoted_bp", "quoted_bp_"), quantiles(d, year, "cost_bp", "cost_bp_")], axis=1)
    print(yr[["quoted_bp_q10", "quoted_bp_q50", "quoted_bp_q90", "quoted_bp_mean", "cost_bp_q10", "cost_bp_q50",
              "cost_bp_q90", "cost_bp_mean"]].to_string(float_format=lambda v: f"{v:.1f}"))
    draw_month(tm, f"{args.out}_by_month" + (f"_{SAMPLE}" if SAMPLE else ""))


if __name__ == "__main__":
    main()
