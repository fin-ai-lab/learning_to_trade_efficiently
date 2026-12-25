"""One arm's trades in given names: every decision, the largest by profit, and a table by day.

    uv run --no-sync python scripts/financial/name_trades.py --tickers JELD CRCT --top 100

A trade is one decision of the arm's portfolio (portfolio.py: a stock in one 15-minute window, in 10 s after the
window starts, out at its last second, hedged with VTI). Sizes and profits are shares of the arm's capital of that
year, so a name's summed profit is its "Contribution" in the report's by-name table. Writes, per arm, under
DATA/v2/financial/names/: <tickers>_<arm>_trades.csv (all), _top<N>.csv (per name, by profit), _days.csv
and _positions.csv.
Sizes are continuous and most are next to zero: the days table also counts the trades of at least --min-size (% of
capital, the report's 0.1%), the "positions", which _positions.csv lists.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import portfolio as P


def clock(sec: np.ndarray) -> list[str]:
    """Seconds after 09:30:00 -> HH:MM:SS (New York)."""
    s = np.asarray(sec, np.int64) + 9 * 3600 + 30 * 60
    return [f"{x // 3600:02d}:{x % 3600 // 60:02d}:{x % 60:02d}" for x in s]


def trades(year: int, arm: P.Arm, tickers: list[str]) -> pd.DataFrame:
    Y = P.Year(year)
    ids = np.flatnonzero(np.isin(Y.tickers, tickers))
    if not len(ids):
        return pd.DataFrame()
    w, _ = P.arm_sizes(Y, arm)
    cap = Y.by_window(np.abs(w)).max()
    m = np.flatnonzero(np.isin(Y.tid, ids))
    t_in, t_out = Y.window_seconds()
    wi, cost = Y.win[m], Y.efq * Y.cost[m]
    return pd.DataFrame({
        "ticker": Y.tickers[Y.tid[m]], "date": Y.days[Y.day[m]], "in": clock(t_in[wi]), "out": clock(t_out[wi]),
        "side": np.where(w[m] > 0, "long", "short"), "size_pct_capital": 100 * w[m] / cap,
        "stock_minus_vti_bp": Y.ret[m], "cost_bp": cost, "net_bp_per_dollar": np.sign(w[m]) * Y.ret[m] - cost,
        "profit_bp_capital": 1e4 * Y.profit(w)[m] / cap})


def by_day(t: pd.DataFrame, min_size: float) -> pd.DataFrame:
    lg = t.side == "long"
    big = t.size_pct_capital.abs() >= min_size
    g = t.assign(long=lg, lpos=lg & big, spos=~lg & big, lsz=t.size_pct_capital.where(lg, 0.0), ssz=t.size_pct_capital.where(~lg, 0.0),
                 lpr=t.profit_bp_capital.where(lg, 0.0), spr=t.profit_bp_capital.where(~lg, 0.0)
                 ).groupby(["ticker", "date"], sort=True)
    return pd.DataFrame({
        "windows": g.size(), "windows_long": g.long.sum(), "windows_short": g.size() - g.long.sum(),
        "long_positions": g.lpos.sum(), "short_positions": g.spos.sum(),
        "long_size_pct_capital": g.lsz.sum(), "short_size_pct_capital": g.ssz.sum(),
        "profit_bp_capital": g.profit_bp_capital.sum(), "profit_long_bp": g.lpr.sum(),
        "profit_short_bp": g.spr.sum()}).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=["wm"], help="short names: wm, fr, sup")
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2015, 2025)))
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--min-size", type=float, default=100 * P.BIG_MIN, help="a position: |size| >= this %% of capital")
    a = ap.parse_args()
    out = P.OUT / "names"
    out.mkdir(parents=True, exist_ok=True)
    for arm in P.ARMS:
        if arm.short not in a.arms:
            continue
        t = pd.concat([trades(y, arm, a.tickers) for y in a.years], ignore_index=True)
        stem = out / f"{'_'.join(a.tickers)}_{arm.short}"
        t.round(4).to_csv(f"{stem}_trades.csv", index=False)
        top = t.sort_values("profit_bp_capital", ascending=False).groupby("ticker", sort=False).head(a.top)
        top = top.sort_values(["ticker", "profit_bp_capital"], ascending=[True, False])
        top.insert(0, "rank", top.groupby("ticker").cumcount() + 1)
        top.round(4).to_csv(f"{stem}_top{a.top}.csv", index=False)
        by_day(t, a.min_size).round(4).to_csv(f"{stem}_days.csv", index=False)
        t[t.size_pct_capital.abs() >= a.min_size].round(4).to_csv(f"{stem}_positions.csv", index=False)
        print(f"== {arm.name}: {stem}_*.csv")
        for k, x in t.groupby("ticker"):
            lg, yr = x.side == "long", x.date.str[:4]
            tp = x.nlargest(a.top, "profit_bp_capital").profit_bp_capital.sum()
            print(f"{k}: {len(x):,} trades on {x.date.nunique():,} days, {x.date.min()} .. {x.date.max()}; "
                  f"long {100 * lg.mean():.1f}%; contribution {x.profit_bp_capital.sum() / 100:.3f}% of capital "
                  f"(long {x.profit_bp_capital[lg].sum() / 100:.3f}, short {x.profit_bp_capital[~lg].sum() / 100:.3f}); "
                  f"top {a.top} trades {tp / 100:.3f}%")
            big = x.size_pct_capital.abs() >= a.min_size
            print(f"   positions (>= {a.min_size:g}% of capital): {big.sum():,} ({(big & lg).sum():,} long on "
                  f"{x.date[big & lg].nunique():,} days, {(big & ~lg).sum():,} short on {x.date[big & ~lg].nunique():,} "
                  f"days); their profit {x.profit_bp_capital[big].sum() / 100:.3f}% of capital")
            print("   by year (%):", " ".join(f"{y} {v / 100:.3f}" for y, v in
                                              x.groupby(yr).profit_bp_capital.sum().items()))


if __name__ == "__main__":
    main()
