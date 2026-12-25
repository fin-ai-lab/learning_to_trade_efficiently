"""Where the data lives. Every location is an environment variable; the defaults sit under ``data/`` of the
repository.

    CFWM_DATA         everything the pipeline writes (encoders, view-latent sets, models, grades)   data/
    CFWM_UNIVERSE     the stock universe: metadata.parquet, raw_tickers/, 1Hz_daystore/             DATA/universe
    CFWM_DAYSTORE     the 1 Hz day store the models read                                            UNIVERSE/1Hz_daystore
    CFWM_RAW          raw 1 Hz quote-and-trade snapshots, <year>/<month>/<date>.parquet             DATA/raw_1hz
    CFWM_MINUTE_BARS  one-minute trade bars (the liquid sample's filter)                            DATA/minute_bars
    CFWM_CRSP         CRSP daily stock files, dsf_v2_<year>.parquet, stksecurityinfohist.parquet    DATA/crsp
    CFWM_WRDS         WRDS Intraday Indicators pulls, spreads_<year>.parquet                        DATA/wrds_iid
    CFWM_EFQ          the cost table, efq_<year>.parquet (scripts/v2/efq_table.py)                  WRDS/efq
    CFWM_INDUSTRY     a month-level ticker -> Fama-French 49 industry table (only --pairs mix/ind)  UNIVERSE/industry_map.parquet

The raw snapshots, the minute bars, CRSP and the WRDS pulls are licensed data and are not part of this repository.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _at(var: str, default: Path) -> Path:
    return Path(os.environ.get(var, default))


DATA = _at("CFWM_DATA", REPO / "data")
UNIVERSE = _at("CFWM_UNIVERSE", DATA / "universe")
DAYSTORE = _at("CFWM_DAYSTORE", UNIVERSE / "1Hz_daystore")
RAW = _at("CFWM_RAW", DATA / "raw_1hz")
MINUTE_BARS = _at("CFWM_MINUTE_BARS", DATA / "minute_bars")
CRSP = _at("CFWM_CRSP", DATA / "crsp")
WRDS = _at("CFWM_WRDS", DATA / "wrds_iid")
# Each stock-day's measured share of the quoted spread paid. What the policy heads and the supervised model are
# charged by unless --efq-by names another directory or "none" (a flat share).
EFQ = _at("CFWM_EFQ", WRDS / "efq")
INDUSTRY = _at("CFWM_INDUSTRY", UNIVERSE / "industry_map.parquet")
# The market ETF's 1 Hz log mid-quote, one row a day (scripts/build_market_1hz.py): <this>_logmid.npy, _dates.npy
MARKET_1HZ = DATA / "market" / "market_vti_1hz"
