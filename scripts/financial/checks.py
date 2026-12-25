"""The checks behind the report (its Appendix B), each run from the data on disk.

    uv run --no-sync python scripts/financial/checks.py --year 2015          # print them

1. sharpe     every head's 15-minute Sharpe ratio recomputed here from the positions (portfolio.Year.sharpe_win, the
              definition of train_sharpe_decoder.grade's sharpe_win) against meta.json's (the grade of the sizes as
              dumped, before float16) and its sharpe_win_stored (the grade of the float16 sizes on disk).
2. timing     window v of a day starts 09:30:00 + 900 v + shift seconds; the trade is in 10 s later and out at the
              window's last second (trade_rewards.components: rows e + 10 and e + 899, e = shift + 900 v). For one
              day and a few liquid names the stock's log mid return over those seconds (day store, last two-sided
              quote at or before the second) minus VTI's (paths.MARKET_1HZ, forward-filled) must be
              ret_bp; the same under other timings (no shift, the window before or after, entry at the start,
              exit a second later) must not be.
3. 1 Hz vs CRSP  VTI's and IWM's 1 Hz mid, first to last quote of a day, against CRSP's open-to-close
              (dlyclose / dlyopen): sign agreement and size (the mid is not the traded price, so not to the bp).
4. rf         the daily risk-free rate used (from the monthly T-bill rate) against the daily file's rounded one.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import factors as FC
import portfolio as P

VTI_1HZ = P.paths.MARKET_1HZ
DAYSTORE = P.paths.DAYSTORE
NAMES = ("AAPL", "MSFT", "XOM", "JPM", "GE", "INTC", "BAC", "PFE")


def sharpe_check(heads: pd.DataFrame) -> pd.DataFrame:
    """heads (portfolio.year_portfolio's) -> the largest gaps by year and arm."""
    h = heads.assign(gap_meta=(heads.sharpe_win - heads.sharpe_win_meta).abs(),
                     gap_stored=(heads.sharpe_win - heads.sharpe_win_stored).abs(),
                     gap_trainer=(heads.sharpe_win - heads.sharpe_win_trainer).abs())
    return h.groupby(["year", "arm"], sort=False).agg(heads=("head", "size"), gap_meta=("gap_meta", "max"),
                                                       gap_stored=("gap_stored", "max"),
                                                       gap_trainer=("gap_trainer", "max")).reset_index()


def _ffill_logmid(bid, ask) -> np.ndarray:
    """log mid of the last two-sided uncrossed quote at or before each second (NaN before the first)."""
    ok = (bid > 0) & (ask > bid)
    src = np.where(ok, np.arange(len(bid)), -1)
    np.maximum.accumulate(src, out=src)
    lm = np.where(src >= 0, np.log((ask[np.maximum(src, 0)] + bid[np.maximum(src, 0)]) / 2), np.nan)
    return lm


def vti_logmid(date: str) -> np.ndarray:
    dates = np.load(f"{VTI_1HZ}_dates.npy").astype(str)
    i = int(np.flatnonzero(dates == date)[0])
    x = np.asarray(np.load(f"{VTI_1HZ}_logmid.npy", mmap_mode="r")[i], np.float64)
    ok = np.isfinite(x)
    src = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(src, out=src)
    y = x[src]
    y[:np.argmax(ok)] = np.nan
    return y


def timing_check(year: int, day_index: int | None = None, names=NAMES) -> tuple[pd.DataFrame, dict]:
    """Check 2 on one day of ``year`` (the middle day unless named): per timing hypothesis, the largest and median
    |ret_bp - recomputed| over the names' decisions, in bp."""
    sys.path.insert(0, str(P.Path(__file__).resolve().parents[2]))
    from causal_fwm.views import open_day
    Y = P.Year(year)
    k = len(Y.days) // 2 if day_index is None else day_index
    date = Y.days[k]
    rec = open_day(DAYSTORE / date[:4] / date[5:7] / date)
    cols = list(rec.columns)
    lo, hi = np.searchsorted(Y.day, [k, k + 1])
    tick = Y.tickers[Y.tid[lo:hi]]
    view, ret, ok = Y.view[lo:hi], Y.ret[lo:hi], Y.ok[lo:hi]
    s = int(Y.shift[k])
    m = vti_logmid(date)
    rows = {t: i for i, t in enumerate(rec.tickers)}
    feats = rec.features
    hyp = {"stated: in start+10, out start+899": (s, 10, 899, 0),
           "no shift": (0, 10, 899, 0), "the window before": (s, 10, 899, -1), "the window after": (s, 10, 899, 1),
           "in at the start": (s, 0, 899, 0), "out a second later": (s, 10, 900, 0)}
    err = {h: [] for h in hyp}
    used = []
    for t in names:
        if t not in rows:
            continue
        sel = np.flatnonzero((tick == t) & ok)
        if not len(sel):
            continue
        used.append(t)
        x = np.asarray(feats[rows[t]], np.float64)
        lm = _ffill_logmid(x[cols.index("bid_price")], x[cols.index("ask_price")])
        for h, (sh, a, b, dv) in hyp.items():
            e = sh + P.WINDOW * (view[sel] + dv)
            ia, ib = np.clip(e + a, 0, len(lm) - 1), np.clip(e + b, 0, len(lm) - 1)
            r = ((lm[ib] - lm[ia]) - (m[ib] - m[ia])) * 1e4
            err[h].append(np.abs(r - ret[sel]))
    out = pd.DataFrame([{"timing": h, "max_bp": float(np.nanmax(np.concatenate(v))),
                         "median_bp": float(np.nanmedian(np.concatenate(v))), "n": int(np.concatenate(v).size)}
                        for h, v in err.items()])
    info = {"year": year, "date": date, "shift": s, "names": used, "rows": int(rec.rows),
            "open_tod": int(rec.open_tod), "origin_utc": str(pd.Timestamp(rec.origin, unit="s", tz="UTC")),
            "origin_ny": str(pd.Timestamp(rec.origin, unit="s", tz="UTC").tz_convert("America/New_York"))}
    return out, info


def crsp_open_close(dates, which: str) -> pd.DataFrame:
    """Check 3: on ``dates``, the 1 Hz mid of ``which`` (VTI or IWM) against CRSP: its first-to-last-quote log return
    against log(dlyclose / dlyopen) (bp), and its last mid against dlyclose (bp of the price). CRSP's open is the
    opening trade, which can be far from the 09:30:00 mid on a fast open; the close is the closing price."""
    years = sorted({int(d[:4]) for d in dates})
    c = pd.concat([pd.read_parquet(FC.CRSP / f"dsf_v2_{y}.parquet", columns=["ticker", "dlycaldt", "dlyopen", "dlyclose"],
                                   filters=[("ticker", "==", which)]) for y in years])
    c = c.set_index(pd.to_datetime(c.dlycaldt).dt.strftime("%Y-%m-%d"))
    rows = []
    for d in dates:
        lm = vti_logmid(d) if which == "VTI" else FC.iwm_logmid(d)
        f = lm[np.isfinite(lm)]
        if not len(f) or d not in c.index:
            continue
        rows.append({"date": d, "one_hz_bp": (f[-1] - f[0]) * 1e4,
                     "crsp_bp": float(np.log(c.loc[d, "dlyclose"] / c.loc[d, "dlyopen"]) * 1e4),
                     "close_gap_bp": float((f[-1] - np.log(c.loc[d, "dlyclose"])) * 1e4)})
    return pd.DataFrame(rows).assign(etf=which)


def minute_corr(dates, lags=(0,)) -> pd.DataFrame:
    """Check 3b, the clock of IWM's 1 Hz mid: per day, the correlation of IWM's one-minute log returns with VTI's
    (the 1 Hz VTI mid the trading returns are hedged with, whose clock check 2 confirms) at each lag in seconds
    (IWM at t against VTI at t + lag). Two broad US index funds move together minute by minute (about 0.85 in
    2015), so a correlation near 0 at lag 0 means the IWM array is on another clock."""
    rows = []
    for d in dates:
        v, x = vti_logmid(d), FC.iwm_logmid(d)
        row = {"date": d}
        for lag in lags:
            a, b = (x[:len(x) - lag], v[lag:]) if lag >= 0 else (x[-lag:], v[:len(v) + lag])
            ra, rb = np.diff(a[::60]), np.diff(b[::60])
            ok = np.isfinite(ra) & np.isfinite(rb)
            row[f"lag{lag}"] = float(np.corrcoef(ra[ok], rb[ok])[0, 1]) if ok.sum() > 30 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_crsp(c: pd.DataFrame) -> dict:
    return {"etf": c.etf.iloc[0], "days": len(c), "sign_agree": float((np.sign(c.one_hz_bp) == np.sign(c.crsp_bp)).mean()),
            "corr": float(np.corrcoef(c.one_hz_bp, c.crsp_bp)[0, 1]),
            "median_gap_bp": float((c.one_hz_bp - c.crsp_bp).abs().median()),
            "median_close_gap_bp": float(c.close_gap_bp.abs().median()),
            "max_close_gap_bp": float(c.close_gap_bp.abs().max())}


def rf_check(F: pd.DataFrame, years) -> pd.DataFrame:
    """Check 4: the risk-free rate by year, summed (% a year), from the monthly rate and from the daily file."""
    x = F[F.index.year.isin(list(years))]
    g = x.groupby(x.index.year)
    return pd.DataFrame({"rf_used_pct": g.RF.sum() * 100, "rf_daily_file_pct": g.RF_daily_file.sum() * 100,
                         "max_daily_gap_pct": g.apply(lambda d: (d.RF - d.RF_daily_file).abs().max() * 100)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2015)
    args = ap.parse_args()
    T = P.year_portfolio(args.year)
    print(sharpe_check(T["heads"]).to_string())
    tab, info = timing_check(args.year)
    print(info)
    print(tab.to_string())
    Y = P.Year(args.year)
    days = list(Y.days[::21])
    for e in ("VTI", "IWM"):
        print(summarise_crsp(crsp_open_close(days, e)))
    print(rf_check(FC.factors(), range(2014, 2025)).to_string())


if __name__ == "__main__":
    main()
