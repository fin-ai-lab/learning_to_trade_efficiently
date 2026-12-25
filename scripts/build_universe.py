"""The stock universe: every common stock on NYSE/AMEX/Nasdaq at $5 or more.

  * common stock: CRSP v2's equivalent of share code 10/11 (sharetype NS,
    EQTY/COM, US-incorporated, issuer CORP/ACOR) -- no ETFs, ADRs, funds;
  * listed on NYSE, AMEX or Nasdaq (primaryexch N/A/Q) on the day;
  * the PREVIOUS day's close at least $5, so membership on a day is known
    before that day opens and never depends on its own price.

CRSP names map to Polygon tickers point in time. A share class whose CRSP
trading symbol is the ticker plus a letter (BRKB) is ``BRK.B`` on Polygon; a
class whose symbol is the bare ticker (HEI, LEN) is the bare ticker. A name
Polygon has no data for that day (a thin stock with no quotes) is dropped, and
the partition comes from the raw directory it is stored under.

Reads the raw 1 Hz snapshots (paths.RAW) and CRSP (paths.CRSP). Writes
``metadata.parquet`` (date, ticker, partition, permno, primaryexch, prevprc)
under paths.UNIVERSE and per-year coverage to stdout. The raw ticker scan is
cached in ``raw_tickers/YYYY.parquet`` beside it.

    uv run scripts/build_universe.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from causal_fwm import paths

RAW, CRSP, OUT = paths.RAW, paths.CRSP, paths.UNIVERSE
MIN_PRICE = 5.0


def _scan_day(day_dir: str) -> pd.DataFrame:
    rows = []
    for part in sorted(Path(day_dir).glob("partition=*")):
        pid = int(part.name.split("=")[1])
        for f in part.glob("*.parquet"):
            for t in pc.unique(pq.read_table(f, columns=["ticker"]).column("ticker")).to_pylist():
                rows.append((t, pid))
    df = pd.DataFrame(rows, columns=["ticker", "partition"]).drop_duplicates()
    df.insert(0, "date", Path(day_dir).stem)
    return df


def raw_tickers(year: int, workers: int) -> pd.DataFrame:
    """Every (date, ticker, partition) the raw snapshots hold in ``year``."""
    cache = OUT / "raw_tickers" / f"{year}.parquet"
    if cache.is_file():
        return pd.read_parquet(cache)
    days = sorted(str(d) for d in (RAW / str(year)).glob("[0-9][0-9]/*.parquet"))
    with ProcessPoolExecutor(workers) as pool:
        df = pd.concat(pool.map(_scan_day, days), ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def crsp_universe(year: int, hist: pd.DataFrame) -> pd.DataFrame:
    """The CRSP stock-days passing the filter in ``year``, with their Polygon ticker."""
    c = pd.read_parquet(CRSP / f"dsf_v2_{year}.parquet", columns=[
        "permno", "dlycaldt", "ticker", "primaryexch", "sharetype", "securitytype",
        "securitysubtype", "usincflg", "issuertype", "dlyprevprc"])
    keep = ((c.sharetype == "NS") & (c.securitytype == "EQTY") & (c.securitysubtype == "COM")
            & (c.usincflg == "Y") & c.issuertype.isin(["CORP", "ACOR"])
            & c.primaryexch.isin(["N", "A", "Q"]) & (c.dlyprevprc.abs() >= MIN_PRICE))
    c = c[keep].copy()
    c["date"] = pd.to_datetime(c.dlycaldt)
    # The trading symbol in force that day, from the security header history.
    m = c[["permno", "date"]].merge(hist, on="permno")
    m = m[(m.secinfostartdt <= m.date) & (m.date <= m.secinfoenddt)]
    m = m.drop_duplicates(["permno", "date"], keep="last")[["permno", "date", "tradingsymbol"]]
    c = c.merge(m, on=["permno", "date"], how="left")
    tk, ts = c.ticker.astype(str), c.tradingsymbol.fillna("").astype(str)
    cls = [s[len(t):] if s.startswith(t) and len(s) > len(t) else "" for t, s in zip(tk, ts)]
    c["poly"] = [t if not k else f"{t}.{k}" for t, k in zip(tk, cls)]
    c["date"] = c.date.dt.strftime("%Y-%m-%d")
    return c[["date", "poly", "permno", "primaryexch", "dlyprevprc"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2008)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    hist = pd.read_parquet(CRSP / "stksecurityinfohist.parquet",
                           columns=["permno", "secinfostartdt", "secinfoenddt", "tradingsymbol"])
    hist["secinfostartdt"] = pd.to_datetime(hist.secinfostartdt)
    hist["secinfoenddt"] = pd.to_datetime(hist.secinfoenddt)

    out = []
    print(f"{'year':>4} {'crsp':>8} {'matched':>8} {'%':>6} {'dup':>4} {'per day':>8}")
    for y in range(args.start_year, args.end_year + 1):
        u = crsp_universe(y, hist)
        raw = raw_tickers(y, args.workers)
        m = u.merge(raw, left_on=["date", "poly"], right_on=["date", "ticker"])
        # Two permnos landing on one Polygon ticker the same day cannot be told
        # apart in the raw data, so neither is kept.
        dup = m.duplicated(["date", "ticker"], keep=False)
        m = m[~dup]
        out.append(m.rename(columns={"dlyprevprc": "prevprc"})[
            ["date", "ticker", "partition", "permno", "primaryexch", "prevprc"]])
        print(f"{y:>4} {len(u):>8} {len(m):>8} {100 * len(m) / len(u):>6.2f} {int(dup.sum()):>4} "
              f"{len(m) / m.date.nunique():>8.0f}", flush=True)

    df = pd.concat(out, ignore_index=True).sort_values(["date", "ticker"], ignore_index=True)
    df["prevprc"] = df.prevprc.abs()
    df.to_parquet(OUT / "metadata.parquet", index=False)
    print(f"{len(df):,} stock-days, {df.ticker.nunique():,} tickers -> {OUT / 'metadata.parquet'}")


if __name__ == "__main__":
    main()
