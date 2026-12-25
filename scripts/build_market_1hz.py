"""The market ETF's 1 Hz log mid-quote on the day store's grid (VTI): what every trade is hedged with.

    uv run scripts/build_market_1hz.py [--ticker VTI] [--workers 12]

The day store holds common stock only, so the ETF is read from the raw 1 Hz snapshots (paths.RAW) and made dense
exactly as the day store makes a ticker dense (build_daystore_direct.day_records: the sparse record,
SessionPreprocessor.transform, the same holiday calendar). Row r of a day is the second open_tod + r, the day store's
own grid. One row for every day of the day store (paths.DAYSTORE); run it after build_daystore_direct.py.

Writes paths.MARKET_1HZ (for VTI; another ticker: market_<ticker>_1hz beside it) as
  <stem>.npz          dates (D,), open_tod (D,), logmid (D, 23400) float32: the log of (bid + ask) / 2 with the day
                      store's forward-filled quotes; NaN before the ETF's first quote of the day, where the book is
                      empty or crossed, and past an early close
  <stem>_logmid.npy   the same array, memory-mappable (what the trade rewards read)
  <stem>_dates.npy    its dates
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_daystore_direct import HOLIDAYS, RAW, day_records
from causal_fwm import paths
from stable_finance.dataset.datasets.market1t import MARKET_SCHEMA
from stable_finance.dataset.datasets.market1t.spec import MarketSchedule, as_timeline
from stable_finance.dataset.datasets.market1t.views import SessionPreprocessor

ROWS = 23400                                                   # the seconds of a full session
BID, ASK = (MARKET_SCHEMA.index(c) for c in ("bid_price", "ask_price"))


def one_day(args):
    date, part, ticker = args
    timeline = as_timeline(MarketSchedule(HOLIDAYS))
    ts_open, ts_close = timeline.bounds(date)
    open_tod = ts_open - timeline.origin(date)
    out = np.full(ROWS, np.nan, np.float32)
    recs, _ = day_records(RAW / date[:4] / date[5:7] / f"{date}.parquet", date, {part: {ticker}},
                          SessionPreprocessor(timeline=timeline, cache_bytes=0))
    if recs:
        r = recs[0]
        f = r["features"]
        lo = r["grid_start"] - ts_open
        b, a = f[:, BID].astype(np.float64), f[:, ASK].astype(np.float64)      # dense record: (rows, 9)
        mid = np.where((b > 0) & (a > b), np.log((a + b) / 2), np.nan)
        hi = min(lo + len(mid), (ts_close - ts_open), ROWS)
        out[lo:hi] = mid[:hi - lo]
    return date, open_tod, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--ticker", default="VTI")
    args = ap.parse_args()
    dates = sorted({p.name for p in paths.DAYSTORE.glob("*/*/*") if (p / "meta.json").exists()})
    # build_universe.py's table of every raw ticker's partition, a file a year
    part = pd.concat([pd.read_parquet(f) for f in sorted((paths.UNIVERSE / "raw_tickers").glob("*.parquet"))])
    part = part[part.ticker == args.ticker].assign(date=lambda d: d.date.astype(str)).set_index("date").partition
    sched = MarketSchedule(HOLIDAYS)
    tl = as_timeline(sched)
    jobs = [(d, int(part[d]), args.ticker) for d in dates if d in part.index and not sched.is_closed(d) and tl.is_open(d)]
    print(f"{len(jobs)} days with {args.ticker} of the day store's {len(dates)}", flush=True)
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, r in enumerate(ex.map(one_day, jobs, chunksize=4)):
            res.append(r)
            if k % 500 == 0:
                print(f"  {k}", flush=True)
    d, o, lm = zip(*res)
    lm = np.stack(lm)
    stem = paths.MARKET_1HZ if args.ticker == "VTI" else paths.MARKET_1HZ.with_name(f"market_{args.ticker.lower()}_1hz")
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f"{stem}.npz", dates=np.array(d), open_tod=np.array(o), logmid=lm)
    np.save(f"{stem}_logmid.npy", lm)
    np.save(f"{stem}_dates.npy", np.array(d))
    print(f"done; quoted share of rows {np.isfinite(lm).mean():.3f}")


if __name__ == "__main__":
    main()
