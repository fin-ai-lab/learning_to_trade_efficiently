"""The share of the quoted spread that each stock-day's trades paid, as a table the policy-head trainer charges by.

    uv run scripts/v2/efq_table.py [--years 2009 2024] [--cap 2]

Reads pull_wrds_spreads.py's files (WRDS Intraday Indicators, one row a stock-day of the universe) and writes
efq_{year}.parquet under paths.EFQ: date, ticker, efq, where

    efq = effective spread (2 |price - mid| at each trade, dollar-weighted over the session's trades)
          / quoted spread (ask - bid, time-weighted over the session), both in % of the mid

clipped to [0, --cap] (default 2: a stock-day's ratio has a wild upper tail -- few trades, a print far from a stale
quote; about 3% of stock-days are over 2, the 99.9th percentile is over 10). A stock-day without both spreads at
WRDS (0.2-0.4%) is left out: train_sharpe_decoder.py --efq-by charges it the day's median over the universe.

train_sharpe_decoder.py --efq-by <dir> multiplies each decision's quoted spread (its own window's, in + out) by its
stock-day's efq: the cost of a round trip is then what that stock's trades paid that day as a share of the quote,
not a fixed 50%.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from causal_fwm import paths

SRC = paths.WRDS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs=2, default=[2009, 2024])
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--out", default=str(SRC / "efq"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for y in range(args.years[0], args.years[1] + 1):
        d = pd.read_parquet(SRC / f"spreads_{y}.parquet", columns=["date", "ticker", "quoted_pct", "eff_pct_dw"])
        n = len(d)
        d = d[(d.quoted_pct > 0) & (d.quoted_pct < 0.5) & (d.eff_pct_dw > 0)]
        raw = d.eff_pct_dw / d.quoted_pct
        d = d.assign(efq=raw.clip(0, args.cap).astype("float32"))[["date", "ticker", "efq"]]
        assert not d.duplicated(["date", "ticker"]).any()
        d.to_parquet(out / f"efq_{y}.parquet", compression="zstd", index=False)
        print(f"{y}: {len(d):,} of {n:,} stock-days ({len(d) / n:.2%}); efq median {raw.median():.3f}, mean after the "
              f"clip {d.efq.mean():.3f}, {(raw > args.cap).mean():.1%} over {args.cap:g}, "
              f"{(raw < 0.5).mean():.1%} under 0.5", flush=True)


if __name__ == "__main__":
    main()
