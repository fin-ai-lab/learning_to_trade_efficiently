"""Each stock-day's trading activity from Polygon's one-minute bars: dollars traded and minutes with a trade.

    cd scripts/financial && uv run --no-sync python liquidity.py [--years 2014 2024] [--jobs 8]

Polygon's minute file of a day (paths.MINUTE_BARS: <yyyy>/<mm>/<date>.csv.gz) has a row for every ticker
and minute in which the ticker traded. Per ticker, over the regular session (09:30-16:00 New York time):

    minutes   the number of one-minute bars with volume
    dollars   the sum over those bars of volume x the bar's close

and per day ``session``: the number of the session's minutes in which any ticker traded (390; 210 on a half day).
Written per year to <OUT>/liquidity/minutes_<year>.parquet (date, ticker, minutes, dollars, session).

``trailing(years, tickers, days)`` gives what a filter may use on day t without looking ahead: per stock-day the
mean over the ``LOOKBACK`` market days BEFORE t (t itself left out; a day the stock did not trade counts as zero) of
its dollars traded (ADV) and of its share of the session's minutes with a trade.

``liquid(year, days, tickers)`` is the liquid universe of the subset reports: ADV of at least $10M, a trade in at
least 20% of the minutes, and a market value of at least $1B at the previous close (``market_value``).
``semi_liquid`` is the semi-liquid one: ADV from $10M to $30M and a trade in at least 10% of the minutes (no
condition on market value).

A machine without the bars, the WRDS spread files and CRSP: ``--pairs`` writes the liquid universe
itself, <OUT>/liquidity/liquid_<year>.npz -- every market day of the year, the tickers with at least one liquid day and
a bit a stock-day -- and with FIN_LIQUID naming a directory of those files ``liquid`` reads them instead (a ticker
not in the file is never liquid; a day not in it is refused). Only the yes/no leaves this machine.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import portfolio as P

BARS = P.paths.MINUTE_BARS
OUT = P.SHARED / "liquidity"
SPREADS = P.paths.WRDS                        # spreads_<year>.parquet: the permno of every (date, ticker)
CRSP = P.paths.CRSP
LOOKBACK = 20
SESSION = 390
ADV_MIN, MINUTES_MIN, CAP_MIN = 10e6, 0.20, 1e9  # the liquid universe: dollars a day, share of minutes, market value
SEMI_ADV, SEMI_MINUTES = (10e6, 30e6), 0.10      # the semi-liquid universe: ADV from .. to, share of minutes
PAIRS = os.environ.get("FIN_LIQUID")             # a directory of liquid_<year>.npz: liquid() reads them (--pairs)


def one_day(f: Path) -> pd.DataFrame:
    import pyarrow.csv as pc
    date = f.name[:10]
    t = pc.read_csv(f, convert_options=pc.ConvertOptions(include_columns=["ticker", "volume", "close", "window_start"],
                                                         column_types={"ticker": "string"})).to_pandas()
    m0 = pd.Timestamp(f"{date} 09:30", tz="America/New_York").value // 60_000_000_000
    m = t.window_start.to_numpy() // 60_000_000_000 - m0
    t = t[(m >= 0) & (m < SESSION) & (t.volume.to_numpy() > 0)].assign(m=m[(m >= 0) & (m < SESSION) & (t.volume.to_numpy() > 0)])
    if not len(t):
        return pd.DataFrame(columns=["date", "ticker", "minutes", "dollars", "session"])
    t["d"] = t.volume * t.close
    g = t.groupby("ticker", sort=False).agg(minutes=("m", "nunique"), dollars=("d", "sum")).reset_index()
    return g.assign(date=date, session=t.m.nunique())[["date", "ticker", "minutes", "dollars", "session"]]


def build(year: int, jobs: int) -> None:
    files = sorted((BARS / str(year)).glob("*/*.csv.gz"))
    with ProcessPoolExecutor(jobs) as ex:
        d = pd.concat(list(ex.map(one_day, files)), ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d.astype({"minutes": "int16", "session": "int16", "dollars": "float64"}).to_parquet(
        OUT / f"minutes_{year}.parquet", compression="zstd", index=False)
    print(f"{year}: {len(files)} days, {len(d):,} stock-days", flush=True)


def trailing(year: int, days, tickers, lookback: int = LOOKBACK):
    """(len(days), len(tickers)) float32 arrays: the mean dollars traded and the mean share of the session's minutes
    with a trade over the ``lookback`` market days before each of ``days`` (all of ``year``)."""
    d = pd.concat([pd.read_parquet(OUT / f"minutes_{y}.parquet") for y in (year - 1, year)], ignore_index=True)
    cal = np.sort(d.date.unique())
    ti = {t: i for i, t in enumerate(np.asarray(tickers).astype(str))}
    d = d[d.ticker.isin(ti)]
    a, b = np.searchsorted(cal, d.date.to_numpy()), d.ticker.map(ti).to_numpy()
    dol, shr = np.zeros((len(cal), len(ti))), np.zeros((len(cal), len(ti)))
    dol[a, b], shr[a, b] = d.dollars.to_numpy(), (d.minutes / d.session).to_numpy()
    out = []
    for x in (dol, shr):
        c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])                # c[i] = the sum of days < i
        i = np.searchsorted(cal, np.asarray(days).astype(str))
        assert (cal[i] == np.asarray(days).astype(str)).all() and i.min() >= lookback
        out.append(((c[i] - c[i - lookback]) / lookback).astype(np.float32))
    return out[0], out[1]


def market_value(year: int, days, tickers) -> np.ndarray:
    """(len(days), len(tickers)): the market value at the previous close, dollars (CRSP's dlyprevcap, by the permno
    the WRDS spread file gives the ticker that day; nan: no CRSP row for that stock-day)."""
    s = pd.read_parquet(SPREADS / f"spreads_{year}.parquet", columns=["date", "ticker", "permno"])
    c = pd.read_parquet(CRSP / f"dsf_v2_{year}.parquet", columns=["permno", "dlycaldt", "dlyprevcap"])
    c["date"] = c.dlycaldt.dt.strftime("%Y-%m-%d")
    s = s.assign(date=s.date.astype(str)).merge(c[["permno", "date", "dlyprevcap"]], on=["permno", "date"], how="left")
    di = {d: i for i, d in enumerate(np.asarray(days).astype(str))}
    ti = {t: i for i, t in enumerate(np.asarray(tickers).astype(str))}
    s = s[s.date.isin(di) & s.ticker.isin(ti) & s.dlyprevcap.notna()]
    out = np.full((len(di), len(ti)), np.nan)
    out[s.date.map(di).to_numpy(), s.ticker.map(ti).to_numpy()] = 1e3 * s.dlyprevcap.to_numpy(np.float64)
    return out


def conditions(year: int, days, tickers) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(len(days), len(tickers)) bool, one per condition: ADV >= ADV_MIN, minutes with a trade >= MINUTES_MIN,
    market value >= CAP_MIN. A stock-day without a value fails the condition."""
    adv, mins = trailing(year, days, tickers)
    return adv >= ADV_MIN, mins >= MINUTES_MIN, market_value(year, days, tickers) >= CAP_MIN


def liquid(year: int, days, tickers) -> np.ndarray:
    """(len(days), len(tickers)) bool: the stock-days of the liquid universe (all three conditions)."""
    if PAIRS:
        return stored(year, days, tickers)
    a, b, c = conditions(year, days, tickers)
    return a & b & c


def pairs(year: int) -> Path:
    """Writes the year's liquid universe as a file of its own (FIN_LIQUID): every market day of the year in the WRDS
    spread file, the tickers with at least one liquid day, and the days x tickers bits."""
    s = pd.read_parquet(SPREADS / f"spreads_{year}.parquet", columns=["date", "ticker"])
    days, tickers = (np.sort(np.asarray(x.astype(str).unique(), dtype=str)) for x in (s.date, s.ticker))
    m = liquid(year, days, tickers)
    k = m.any(0)
    to = OUT / f"liquid_{year}.npz"
    np.savez_compressed(to, days=days, tickers=tickers[k], bits=np.packbits(m[:, k], axis=1), what=np.array(
        f"ADV >= {ADV_MIN:g}, minutes >= {MINUTES_MIN:g}, market value >= {CAP_MIN:g}, lookback {LOOKBACK}"))
    print(f"{year}: {len(days)} days, {int(k.sum())} of {len(tickers)} tickers with a liquid day, "
          f"{int(m.sum()):,} liquid stock-days -> {to}", flush=True)
    return to


def stored(year: int, days, tickers) -> np.ndarray:
    """liquid() from the year's file under FIN_LIQUID."""
    with np.load(Path(PAIRS) / f"liquid_{year}.npz") as f:
        fd, ft = f["days"].astype(str), f["tickers"].astype(str)
        m = np.unpackbits(f["bits"], axis=1, count=len(ft)).astype(bool)
    days, tickers = np.asarray(days).astype(str), np.asarray(tickers).astype(str)
    i = np.searchsorted(fd, days).clip(max=len(fd) - 1)
    assert (fd[i] == days).all(), f"liquid_{year}.npz lacks {int((fd[i] != days).sum())} of the days asked for"
    j = np.searchsorted(ft, tickers).clip(max=len(ft) - 1)
    return m[i][:, j] & (ft[j] == tickers)[None, :]


def semi_liquid(year: int, days, tickers) -> np.ndarray:
    """(len(days), len(tickers)) bool: the stock-days of the semi-liquid universe (ADV within SEMI_ADV, both ends
    included, and minutes with a trade >= SEMI_MINUTES)."""
    adv, mins = trailing(year, days, tickers)
    return (adv >= SEMI_ADV[0]) & (adv <= SEMI_ADV[1]) & (mins >= SEMI_MINUTES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs=2, default=[2014, 2024])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--pairs", action="store_true", help="write liquid_<year>.npz, the liquid universe itself, from "
                    "the files that are here (for FIN_LIQUID on another machine); the minute files are not built")
    args = ap.parse_args()
    for y in range(args.years[0], args.years[1] + 1):
        pairs(y) if args.pairs else build(y, args.jobs)
