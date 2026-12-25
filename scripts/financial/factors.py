"""Outside data of the report: daily index returns (CRSP), the Fama-French daily factors (Ken French's data library),
and IWM's 1 Hz mid for the intraday pages.

    uv run --no-sync python scripts/financial/factors.py --refresh       # download the factor files again

INDEX RETURNS. VTI, SPY, IWM, QQQ daily total returns (``dlyret``, decimal) from the local CRSP daily stock file
(paths.CRSP: dsf_v2_<year>.parquet), each ETF picked by ticker; ``etf_returns`` checks there is one permno a day
for each. The calendar of trading days is the days on which all four have a return.

FACTORS. Ken French's daily files (percent; divided by 100 here): the three-factor file (Mkt-RF, SMB, HML, RF), the
five-factor 2x3 file (Mkt-RF, SMB, HML, RMW, CMA, RF) and the momentum file (Mom). The downloaded zips are cached under
OUT/factors/ with the date of the download (download.json); they are fetched only when missing or with --refresh.
Factor sets (``FACTOR_SETS``): FF1 = Mkt-RF; FF3 = + SMB, HML; FF4 = FF3 + MOM (Carhart); FF5 = Mkt-RF, SMB, HML, RMW,
CMA; FF6 = FF5 + MOM. FF1, FF3 and FF4 take SMB and HML from the three-factor file, FF5 and FF6 from the five-factor
file, as each model is published (the two files' SMB are built from different sorts; Mkt-RF and RF are the same).

RISK-FREE RATE. The daily files print RF to 0.01% a day, which is coarse next to a strategy earning a few bp a day
(it is 0.00 on every day of 2015 and 0.01-0.02 in 2023). The report's RF is the monthly file's one-month T-bill
rate (0.01% a month) spread over the month's trading days the way the library builds its daily RF: the simple daily
rate that compounds to the month's rate over the month's trading days. ``factors`` keeps the daily file's RF as
RF_daily_file for the check.

IWM 1 Hz. Every day is read from the raw Polygon 1 Hz snapshots and densified exactly as the day store densifies a
ticker (scripts/build_daystore_direct.day_records, as scripts/build_market_1hz.py does for VTI): 23,400 seconds
from 09:30:00 New York time, mid = (bid + ask) / 2 where bid > 0 and ask > bid, forward-filled within the day; only
the days asked for, cached under OUT/iwm_1hz. checks.minute_corr measures that the series is on the session's clock.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import sys
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio import SHARED as OUT       # downloads and caches: one copy for every build

from causal_fwm import paths

CRSP = paths.CRSP
ETFS = ("VTI", "SPY", "IWM", "QQQ")
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {"ff3": "F-F_Research_Data_Factors_daily_CSV.zip", "ff5": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
         "mom": "F-F_Momentum_Factor_daily_CSV.zip", "ff3m": "F-F_Research_Data_Factors_CSV.zip"}
FACTOR_SETS = {"FF1": ["Mkt-RF"], "FF3": ["Mkt-RF", "SMB", "HML"], "FF4": ["Mkt-RF", "SMB", "HML", "MOM"],
               "FF5": ["Mkt-RF", "SMB5", "HML5", "RMW", "CMA"], "FF6": ["Mkt-RF", "SMB5", "HML5", "RMW", "CMA", "MOM"]}
ROW_ORDER = ["Mkt-RF", "SMB", "HML", "MOM", "RMW", "CMA"]          # the coefficient rows after alpha
SECONDS = 23400
REPO = Path(__file__).resolve().parents[2]


def etf_returns(years) -> pd.DataFrame:
    """date x ETFS: daily total returns (decimal) from CRSP; one permno a day per ETF (checked)."""
    out = []
    for y in sorted(set(years)):
        d = pd.read_parquet(CRSP / f"dsf_v2_{y}.parquet", columns=["permno", "ticker", "dlycaldt", "dlyret"],
                            filters=[("ticker", "in", list(ETFS))])
        out.append(d)
    d = pd.concat(out)
    n = d.groupby(["ticker", "dlycaldt"]).permno.nunique()
    assert (n == 1).all(), f"more than one permno a day: {n[n > 1].head()}"
    perm = d.groupby("ticker").permno.unique()
    assert all(len(p) == 1 for p in perm), f"an ETF changes permno: {perm.to_dict()}"
    r = d.pivot(index="dlycaldt", columns="ticker", values="dlyret")[list(ETFS)].sort_index()
    r.index = pd.to_datetime(r.index)
    return r.dropna()


def _download(refresh: bool = False) -> dict:
    """The factor zips under OUT/factors (downloaded when missing or with ``refresh``) -> download.json's record."""
    d = OUT / "factors"
    d.mkdir(parents=True, exist_ok=True)
    rec_f = d / "download.json"
    rec = json.loads(rec_f.read_text()) if rec_f.exists() else {}
    for f in FILES.values():
        if refresh or not (d / f).exists():
            with urllib.request.urlopen(FRENCH + f, timeout=120) as r:
                (d / f).write_bytes(r.read())
            rec[f] = {"url": FRENCH + f, "downloaded": dt.date.today().isoformat()}
            rec_f.write_text(json.dumps(rec, indent=1))
    return rec


def _read_french(path: Path, digits: int = 8) -> pd.DataFrame:
    """The first table of a Ken French CSV inside a zip: the header line starting with ',' and the rows whose first
    field is a ``digits``-digit date (the monthly files' annual table and the copyright line are skipped)."""
    with zipfile.ZipFile(path) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = [ln.strip() for ln in text.splitlines()]
    h = next(i for i, ln in enumerate(lines) if ln.startswith(","))
    cols = [c.strip() for c in lines[h].split(",")[1:]]
    rows = []
    for ln in lines[h + 1:]:
        parts = [p.strip() for p in ln.split(",")]
        if not (parts[0].isdigit() and len(parts[0]) == digits):
            break
        rows.append([parts[0]] + [float(p) for p in parts[1:]])
    df = pd.DataFrame(rows, columns=["date"] + cols)
    fmt = "%Y%m%d" if digits == 8 else "%Y%m"
    df["date"] = pd.to_datetime(df["date"], format=fmt)
    df = df.set_index("date")
    assert not ((df <= -99.99).any().any()), f"{path.name}: missing-value codes in the data"
    return df / 100.0                                              # percent -> decimal


@lru_cache(maxsize=1)
def factors(refresh: bool = False) -> pd.DataFrame:
    """Daily factors (decimal): Mkt-RF, SMB, HML (three-factor file), SMB5, HML5, RMW, CMA (five-factor file), MOM,
    RF (from the monthly T-bill rate; module docstring), RF_daily_file. Days: those of the daily files."""
    _download(refresh)
    d = OUT / "factors"
    f3, f5 = _read_french(d / FILES["ff3"]), _read_french(d / FILES["ff5"])
    mom = _read_french(d / FILES["mom"])
    mom.columns = ["MOM"]
    f3m = _read_french(d / FILES["ff3m"], digits=6)
    both = f3.index.intersection(f5.index)
    assert np.allclose(f3.loc[both, "Mkt-RF"], f5.loc[both, "Mkt-RF"], atol=1e-12), "Mkt-RF differs between files"
    assert np.allclose(f3.loc[both, "RF"], f5.loc[both, "RF"], atol=1e-12), "RF differs between files"
    F = f3[["Mkt-RF", "SMB", "HML", "RF"]].rename(columns={"RF": "RF_daily_file"})
    F = F.join(f5[["SMB", "HML", "RMW", "CMA"]].rename(columns={"SMB": "SMB5", "HML": "HML5"}), how="inner")
    F = F.join(mom, how="inner")
    month = F.index.to_period("M")
    rm = f3m["RF"]
    rm.index = rm.index.to_period("M")
    n = pd.Series(month).groupby(month).transform("size").to_numpy()
    F["RF"] = (1 + rm.reindex(month).to_numpy()) ** (1 / n) - 1     # the month's rate, compounded over its days
    F.attrs["download"] = json.loads((d / "download.json").read_text())
    return F


def iwm_logmid(date: str) -> np.ndarray:
    """IWM's 1 Hz log mid of ``date`` (23,400 seconds from 09:30:00 New York time; NaN before the first quote, then
    forward-filled to the end of the array, also after an early close)."""
    lm = _iwm_raw(date)
    ok = np.isfinite(lm)
    if not ok.any():
        return lm
    src = np.where(ok, np.arange(len(lm)), 0)
    np.maximum.accumulate(src, out=src)
    out = lm[src]
    out[:np.argmax(ok)] = np.nan
    return out


def _iwm_raw(date: str) -> np.ndarray:
    """IWM's 1 Hz log mid of a day from the raw Polygon snapshots, not forward-filled (cached under
    OUT/iwm_1hz/<date>.npy)."""
    cache = OUT / "iwm_1hz" / f"{date}.npy"
    if cache.exists():
        return np.load(cache)
    sys.path.insert(0, str(REPO / "scripts"))
    from build_daystore_direct import HOLIDAYS, RAW, day_records
    from stable_finance.dataset.datasets.market1t import MARKET_SCHEMA
    from stable_finance.dataset.datasets.market1t.spec import MarketSchedule, as_timeline
    from stable_finance.dataset.datasets.market1t.views import SessionPreprocessor
    part = pd.read_parquet((paths.UNIVERSE / "raw_tickers") / f"{date[:4]}.parquet")
    part = part[(part.ticker == "IWM") & (part.date.astype(str) == date)].partition
    out = np.full(SECONDS, np.nan)
    if len(part):
        timeline = as_timeline(MarketSchedule(HOLIDAYS))
        ts_open, ts_close = timeline.bounds(date)
        recs, _ = day_records(RAW / date[:4] / date[5:7] / f"{date}.parquet", date, {int(part.iloc[0]): {"IWM"}},
                              SessionPreprocessor(timeline=timeline, cache_bytes=0))
        if recs:
            f = recs[0]["features"]
            lo = recs[0]["grid_start"] - ts_open
            bi, ai = MARKET_SCHEMA.index("bid_price"), MARKET_SCHEMA.index("ask_price")
            b, a = f[:, bi].astype(np.float64), f[:, ai].astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                mid = np.where((b > 0) & (a > b), np.log((a + b) / 2), np.nan)
            hi = min(lo + len(mid), ts_close - ts_open, SECONDS)
            out[lo:hi] = mid[:hi - lo]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="download the factor files again")
    args = ap.parse_args()
    F = factors(args.refresh)
    print(F.loc["2015":].describe().T)
    print("downloaded:", F.attrs["download"])


if __name__ == "__main__":
    main()
