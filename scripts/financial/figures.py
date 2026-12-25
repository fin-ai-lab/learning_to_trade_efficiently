"""The report's figures (matplotlib, PDF), one function each. Colours: the arms' own (portfolio.ARMS); indices in
neutral greys with distinct dashes. One font size per figure; one y-axis per panel, never a second.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "plots"))
from style import apply_style  # noqa: E402

import factors as FC  # noqa: E402
from portfolio import ARMS, VALIDATION_YEAR  # noqa: E402

INDEX_STYLE = {"VTI": dict(color="0.15", ls="-"), "SPY": dict(color="0.35", ls="--"),
               "IWM": dict(color="0.5", ls=":"), "QQQ": dict(color="0.65", ls="-.")}
ARM_STYLE = {a.name: dict(color=a.color, ls="-") for a in ARMS}


def _style(size: float = 9) -> None:
    apply_style({"font.size": size, "axes.labelsize": size, "xtick.labelsize": size, "ytick.labelsize": size,
                 "legend.fontsize": size, "axes.titlesize": size, "axes.spines.top": False,
                 "axes.spines.right": False, "axes.grid": True, "grid.color": "0.9", "grid.linewidth": 0.5})


def cumulative(daily: pd.DataFrame, etf: pd.DataFrame, path: Path, title_note: str = "") -> None:
    """Growth of $1 since the first day of the sample: the arms and the four index funds."""
    _style(9)
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    e = etf.reindex(daily.index)
    # years missing from the build: the lines break there (the growth carries on from where it stopped)
    full = pd.bdate_range(daily.index[0], daily.index[-1])
    gap = ~full.year.isin(daily.index.year.unique())

    def show(x):
        y = x.reindex(full).ffill()
        y[gap] = np.nan
        return y
    for a in ARMS:
        if a.name in daily:
            ax.plot(full, show((1 + daily[a.name]).cumprod()), lw=1.4, label=a.name, **ARM_STYLE[a.name])
    for t in FC.ETFS:
        ax.plot(full, show((1 + e[t]).cumprod()), lw=1.0, label=t, **INDEX_STYLE[t])
    ax.axhline(1, color="0.6", lw=0.5)
    ax.set_ylabel("Growth of \\$1")
    ax.legend(ncol=3, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def by_year(daily: pd.DataFrame, etf: pd.DataFrame, path: Path) -> None:
    """A panel a year (two columns): the cumulative return within the year, the arms and the four index funds."""
    years = sorted(daily.index.year.unique())
    _style(7)
    ncol = 2
    nrow = int(np.ceil(len(years) / ncol))
    height = 1.45 * nrow + 0.5                                   # six rows (11 years) fit a page with the caption
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, height), squeeze=False)
    for ax, y in zip(axes.flat, years):
        d = daily[daily.index.year == y]
        e = etf.reindex(d.index)
        for t in FC.ETFS:
            ax.plot(d.index, 100 * ((1 + e[t]).cumprod() - 1), lw=0.8, **INDEX_STYLE[t])
        for a in ARMS:
            if a.name in d:
                ax.plot(d.index, 100 * ((1 + d[a.name]).cumprod() - 1), lw=1.2, **ARM_STYLE[a.name])
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_title(f"{y}" + (" (validation year)" if y == VALIDATION_YEAR else ""), loc="left")
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator([1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        ax.set_ylabel("%")
    for ax in list(axes.flat)[len(years):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], lw=1.2, **ARM_STYLE[a.name]) for a in ARMS] + \
              [plt.Line2D([], [], lw=0.8, **INDEX_STYLE[t]) for t in FC.ETFS]
    fig.legend(handles, [a.name for a in ARMS] + list(FC.ETFS), ncol=len(handles), frameon=False,
               loc="upper center", handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / height))
    fig.savefig(path)
    plt.close(fig)


def intraday_page(year: int, panels: list[dict], path: Path) -> None:
    """8 x 2 panels, a sampled day each: the arms' cumulative return through the day's windows, scaled to IWM's
    volatility over the same windows that day (see the caption), and IWM's own, indexed to 100 at the first entry.
    ``panels``: dicts with date, t (seconds after 09:30 of the path's points), iwm (index path), arms
    {name: (scaled index path, correlation, the day's actual return in %)}."""
    _style(6.5)
    fig, axes = plt.subplots(8, 2, figsize=(7.2, 9.6), sharex=True)
    for ax, p in zip(axes.flat, panels):
        hrs = 9.5 + np.asarray(p["t"]) / 3600
        ax.plot(hrs, p["iwm"], lw=1.0, color="0.3", ls="-")
        txt = []
        for a in ARMS:
            if a.name in p["arms"]:
                path_, rho, day_ret = p["arms"][a.name]
                ax.plot(hrs, path_, lw=1.0, color=a.color, marker=a.marker, ms=1.8)
                txt.append(f"$\\rho_{{\\mathrm{{{a.short.upper()}}}}}$ = {rho:+.2f}")
        ax.text(0.02, 0.96, "   ".join(txt), transform=ax.transAxes, va="top", ha="left")
        dr = "  ".join(f"{a.short.upper()} {p['arms'][a.name][2]:+.3f}%" for a in ARMS if a.name in p["arms"])
        ax.text(0.98, 0.04, f"day: {dr}  IWM {p['iwm_day']:+.2f}%", transform=ax.transAxes, va="bottom",
                ha="right", color="0.3", fontsize=5.5 if len(ARMS) > 2 else None)   # three arms: fits the panel
        ax.set_title(pd.Timestamp(p["date"]).strftime("%a %d %b %Y"), loc="left", pad=2)
        lo, hi = np.nanmin([np.nanmin(p["iwm"])] + [np.nanmin(v[0]) for v in p["arms"].values()]), \
            np.nanmax([np.nanmax(p["iwm"])] + [np.nanmax(v[0]) for v in p["arms"].values()])
        pad = 0.35 * max(hi - lo, 0.05)
        ax.set_ylim(lo - pad, hi + pad)
    for ax in axes[-1]:
        ax.set_xticks([10, 11, 12, 13, 14, 15, 16])
        ax.set_xticklabels(["10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00"])
        ax.set_xlim(9.5, 16.0)
    for ax in axes[:, 0]:
        ax.set_ylabel("index")
    handles = [plt.Line2D([], [], lw=1.0, color=a.color, marker=a.marker, ms=3) for a in ARMS] + \
              [plt.Line2D([], [], lw=1.0, color="0.3", ls="-")]
    fig.legend(handles, [a.name for a in ARMS] + ["IWM (the arms scaled to its volatility)"], ncol=len(ARMS) + 1,
               frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.4, w_pad=0.8)
    fig.savefig(path)
    plt.close(fig)


def exposure_hist(win: pd.DataFrame, caps: pd.Series, path: Path) -> None:
    """Distribution over windows of gross stock exposure / capital and of the VTI hedge |sum w| / capital."""
    _style(8)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    bins = np.linspace(0, 1, 51)
    for a in ARMS:
        g = win[win.arm == a.name]
        c = caps.loc[a.name].reindex(g.year).to_numpy()
        axes[0].hist(g.gross / c, bins=bins, histtype="step", color=a.color, lw=1.2, density=True, label=a.name)
        axes[1].hist(np.abs(g.net) / c, bins=bins, histtype="step", color=a.color, lw=1.2, density=True)
    axes[0].set_xlabel("Gross stock exposure / capital, a window")
    axes[1].set_xlabel("VTI hedge |sum of sizes| / capital, a window")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def positions_hist(win: pd.DataFrame, path: Path) -> None:
    """Distribution of the positions open in a traded window (main definition)."""
    _style(8)
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    hi = int(np.percentile(win.open[win.open > 0], 99.5)) + 1 if (win.open > 0).any() else 10
    bins = np.arange(0, hi + 2) - 0.5
    for a in ARMS:
        g = win[(win.arm == a.name) & (win.open > 0)]
        ax.hist(g.open, bins=bins, histtype="step", color=a.color, lw=1.2, density=True, label=a.name)
    ax.set_xlabel("Positions open in a traded window (names carrying 99% of its gross size)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
