"""Every stock-day's quoted and effective spread from WRDS, for the universe the models trade: have spreads widened?

    uv run --with psycopg2-binary scripts/v2/pull_wrds_spreads.py [--years 2009 2024] [--threads 3]

Reads taqmsec.wrds_iid_{year} (WRDS Intraday Indicators, computed by WRDS from the millisecond TAQ; read-only, the
WRDS account from ~/.pgpass, wrds_connect.py): one row a symbol and day, the regular session.
Kept: the stock-days of the universe (build_universe.py's metadata.parquet: NYSE / AMEX / Nasdaq
common stock, previous close >= $5), matched on the day and the ticker (TAQ's root + suffix, written "BRK.B" or, Nasdaq's
classes, "CMCSA").
Writes spreads_{year}.parquet under paths.WRDS with

    quoted_c, quoted_pct      the quoted spread (ask - bid), time-weighted over the session: dollars, % of the mid
    eff_c_dw, eff_pct_dw      the effective spread, 2 |price - mid| at each trade, dollar-weighted (..._ave: each
    eff_pct_ave               trade the same weight): what was paid, in + out, by the trades that happened
    real_pct_dw, impact_pct_dw   its two parts (Lee-Ready signs): what the liquidity provider kept, and the price's
                              move against them afterwards
    high, low, vwap, close    the session's trades
    dollars, trades, odd_trades   dollar volume and trade counts of the session (odd lots: under 100 shares)
    depth_bid, depth_ask      dollars at the best bid and offer, time-weighted

spread_trends.py reads them.
"""
from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from wrds_connect import connect

from causal_fwm import paths

OUT = paths.WRDS
META = paths.UNIVERSE / "metadata.parquet"
COLS = {"quotedspread_dollar_tw": "quoted_c", "quotedspread_percent_tw": "quoted_pct",
        "effectivespread_dollar_dw": "eff_c_dw", "effectivespread_percent_dw": "eff_pct_dw",
        "effectivespread_percent_ave": "eff_pct_ave", "percentrealizedspread_lr_dw": "real_pct_dw",
        "percentpriceimpact_lr_dw": "impact_pct_dw", "price_high_m": "high", "price_low_m": "low",
        "vw_price_m": "vwap", "cprc": "close", "total_dollar_m": "dollars", "total_n_trades_m": "trades",
        "n_oddlot_trade": "odd_trades", "bestbiddepth_dollar_tw": "depth_bid", "bestofrdepth_dollar_tw": "depth_ask"}


def year(job) -> str:
    y, uni = job
    dst = OUT / f"spreads_{y}.parquet"
    if dst.exists():
        return f"{y}: there"
    buf = io.BytesIO()
    q = (f"copy (select date, sym_root, sym_suffix, {', '.join(COLS)} from taqmsec.wrds_iid_{y}) "
         "to stdout with csv header")
    with connect() as con, con.cursor() as cur:
        cur.copy_expert(q, buf)
    buf.seek(0)
    d = pd.read_csv(buf, dtype={"sym_root": str, "sym_suffix": str}, keep_default_na=False, na_values=[""])
    d = d.rename(columns=COLS)
    d["date"] = d["date"].astype(str).str[:10]
    suf, root = d.pop("sym_suffix").fillna(""), d.pop("sym_root")
    d["ticker"] = root + suf.map(lambda s: f".{s}" if s else "")
    n = len(d)
    plain = d[suf != ""].assign(ticker=(root + suf)[suf != ""])   # Nasdaq's classes: root CMCS, suffix A = CMCSA
    d = pd.concat([d, plain]).drop_duplicates(["date", "ticker"])  # (a symbol of its own with that name comes first)
    d = uni.merge(d, on=["date", "ticker"], how="left")
    hit = d["quoted_pct"].notna().mean()
    for c in COLS.values():
        d[c] = d[c].astype("float32")
    tmp = dst.with_name(f"tmp_{dst.name}")
    d.to_parquet(tmp, compression="zstd", index=False)
    tmp.rename(dst)
    return f"{y}: {n:,} symbol-days at WRDS; {len(d):,} stock-days of the universe, {hit:.1%} of them matched"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs=2, default=[2009, 2024])
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(META, columns=["date", "ticker", "permno", "primaryexch", "prevprc"])
    m["date"] = m["date"].astype(str)
    m["ticker"] = m["ticker"].astype(str)
    yr = m["date"].str[:4].astype(int)
    jobs = [(y, m[yr == y].reset_index(drop=True)) for y in range(args.years[0], args.years[1] + 1)]
    with ThreadPoolExecutor(args.threads) as ex:
        for line in ex.map(year, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
