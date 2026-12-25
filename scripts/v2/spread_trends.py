"""Have spreads widened? The quoted and effective spread of the universe the models trade, year by year.

    uv run scripts/v2/spread_trends.py                 # prints the tables, writes plots/v2/spread_trends.csv

Reads pull_wrds_spreads.py's files (WRDS Intraday Indicators: one row a stock-day of the universe). A
stock-day's numbers:

    quoted spread     ask - bid, time-weighted over the session: in cents, in bp of the mid, and over the stock's
                      15-minute volatility that day (Parkinson's from the session's high and low, ln(H / L) /
                      sqrt(4 ln 2), over sqrt(26): 26 fifteen-minute windows a session)
    effective spread  2 |price - mid| at each trade, dollar-weighted: what the day's trades paid, in + out, in bp
    EFQ               effective / quoted -- the share of the quoted spread paid (a flat half of the quote is 0.5)

Tables, a row a year: (1) every stock-day of the universe: medians, and the dollar-volume-weighted means; (2) the
same stocks every year (in the universe on 200+ days of every year --first to --last), so the universe's drift
to smaller names is out; (3) by the year's dollar-volume rank (top 500, next 1,000, the rest); (4) the share of
stock-days with a quoted spread under 6 bp, over 25 bp, and at one tick (1 cent).
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
import plot_flops_shift as fs

SRC = fs.V2.parent / "wrds_iid"
COLS = ["quoted_c", "quoted_bp", "quoted_vol", "eff_bp", "efq", "efq_ave", "real_bp", "impact_bp", "vol15_bp", "price"]
HEAD = {"quoted_c": "quoted, cents", "quoted_bp": "quoted, bp", "quoted_vol": "quoted / 15-min vol", "eff_bp": "effective, bp",
        "efq": "EFQ", "efq_ave": "EFQ (each trade 1)", "real_bp": "realised, bp", "impact_bp": "price impact, bp",
        "vol15_bp": "15-min vol, bp", "price": "price, $"}


def load(first: int, last: int) -> pd.DataFrame:
    out = []
    for y in range(first, last + 1):
        d = pd.read_parquet(SRC / f"spreads_{y}.parquet")
        n = len(d)
        d = d[(d.quoted_pct > 0) & (d.quoted_pct < 0.5) & (d.eff_pct_dw > 0) & (d.low > 0) & (d.high >= d.low)
              & (d.dollars > 0) & (d.vwap > 0)].copy()
        d["year"] = y
        d["price"] = d.vwap
        d["quoted_c"] = 100 * d.quoted_c
        d["quoted_bp"] = 1e4 * d.quoted_pct
        d["eff_bp"] = 1e4 * d.eff_pct_dw
        d["real_bp"] = 1e4 * d.real_pct_dw
        d["impact_bp"] = 1e4 * d.impact_pct_dw
        d["efq"] = d.eff_pct_dw / d.quoted_pct
        d["efq_ave"] = d.eff_pct_ave / d.quoted_pct
        vol = np.log(d.high / d.low) / math.sqrt(4 * math.log(2)) / math.sqrt(26)
        d["vol15_bp"] = 1e4 * vol
        d["quoted_vol"] = (d.quoted_pct / vol).where(vol > 0)
        d.attrs["kept"] = len(d) / n
        out.append(d[["date", "year", "permno", "dollars", *COLS]])
        print(f"  {y}: {n:,} stock-days of the universe, {len(d) / n:.1%} with a spread from WRDS", flush=True)
    return pd.concat(out, ignore_index=True)


def table(d: pd.DataFrame, title: str, how: str = "median") -> pd.DataFrame:
    g = d.groupby("year")
    if how == "median":
        t = g[COLS].median()
    else:                                                       # dollar-volume weights: the dollar traded, not the name
        w = d[COLS].clip(upper=d[COLS].quantile(0.999), axis=1).mul(d.dollars, axis=0)   # the ratios' wild tails clipped
        t = w.groupby(d.year).sum().div(d.dollars.where(d[COLS].notna().all(axis=1), 0).groupby(d.year).sum(), axis=0)
    t.insert(0, "stock-days", g.size())
    t.insert(1, "stocks", g.permno.nunique())
    print(f"\n{title}")
    print(t.rename(columns=HEAD).to_string(float_format=lambda v: f"{v:.3g}" if abs(v) < 100 else f"{v:,.0f}"))
    return t.assign(table=title)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=2009)
    ap.add_argument("--last", type=int, default=2024)
    ap.add_argument("--csv", default=str(fs.ROOT / "plots/v2/spread_trends.csv"))
    args = ap.parse_args()
    d = load(args.first, args.last)
    out = [table(d, "1a. Every stock-day of the universe: the median stock-day"),
           table(d, "1b. Every stock-day of the universe: dollar-volume-weighted means", "dollar")]
    days = d.groupby(["permno", "year"]).size().unstack()
    same = days.index[(days >= 200).all(axis=1)]
    out.append(table(d[d.permno.isin(same)], f"2. The same {len(same):,} stocks every year (200+ days in each): the median stock-day"))
    rank = d.groupby(["year", "permno"]).dollars.sum().groupby("year").rank(ascending=False).rename("rank")
    d = d.join(rank, on=["year", "permno"])
    for name, lo, hi in (("the year's 500 most traded stocks", 0, 500), ("ranks 501-1,500", 500, 1500), ("the rest", 1500, 10 ** 9)):
        out.append(table(d[(d["rank"] > lo) & (d["rank"] <= hi)], f"3. By dollar volume, {name}: the median stock-day"))
    g = d.groupby("year")
    sh = pd.DataFrame({"quoted < 6 bp": g.quoted_bp.apply(lambda v: (v < 6).mean()),
                       "quoted > 25 bp": g.quoted_bp.apply(lambda v: (v > 25).mean()),
                       "quoted at one tick (<= 1.1 cents)": g.quoted_c.apply(lambda v: (v <= 1.1).mean()),
                       "price > $100": g.price.apply(lambda v: (v > 100).mean()),
                       "EFQ < 0.5": g.efq.apply(lambda v: (v < 0.5).mean())})
    print("\n4. Share of the universe's stock-days")
    print((100 * sh).to_string(float_format=lambda v: f"{v:.1f}%"))
    # the same stock against itself: each stock's yearly median, its log change from the first year
    med = d[d.permno.isin(same)].groupby(["permno", "year"])[["quoted_bp", "quoted_c", "quoted_vol", "efq", "eff_bp"]].median()
    ch = np.log(med / med.xs(args.first, level="year")).groupby("year").median()
    print(f"\n5. The same stocks: the median stock's change from {args.first} (of its own yearly median), %")
    print((100 * (np.exp(ch) - 1)).rename(columns=HEAD).to_string(float_format=lambda v: f"{v:+.0f}%"))
    pd.concat(out).to_csv(args.csv)
    print(f"\n{args.csv}")


if __name__ == "__main__":
    main()
