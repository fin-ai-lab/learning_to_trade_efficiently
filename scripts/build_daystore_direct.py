"""Raw Polygon 1 Hz snapshots straight to the day store, one trading day at a time, in memory.

stable-finance builds a day store in three passes, each a full copy on disk:
raw -> sparse records -> dense sessions -> day store. Only the day store is
used here, so this does the same three steps in memory with stable-finance's
own functions:

  1. the sparse record of each (ticker, day), exactly as ``ingest.convert_period``
     builds it (sorted ts in int32 seconds, the nine features in float32);
  2. its dense session, ``SessionPreprocessor.transform`` as ``densify_month`` calls it;
  3. ``build_day`` over the day's dense records, ``verify_day`` on EVERY day,
     and the record written with the features zstd-compressed from memory.

The record is byte-for-byte what ``write_day(compress=True, keep_raw=False)``
writes, but ``write_day`` first puts the raw ``features.npy`` on disk (~2.5 GB
a day at ~3,000 names) and deletes it after compressing; here it never
touches the disk. Same zstd level and the same streaming call, so the .zst
bytes match too.

A month is skipped when its ``index.json`` exists and a day when its
``meta.json`` does, so a re-run resumes. ``--check-against`` compares a built
month with an existing store, array by array (features, first_row, targets,
count, tickers).

Reads build_universe.py's ``metadata.parquet`` and the raw snapshots (paths.RAW);
writes paths.UNIVERSE / 1Hz_daystore.

    uv run scripts/build_daystore_direct.py --start 2024-06 --end 2024-06
    uv run scripts/build_daystore_direct.py --start 2008-01 --end 2024-12 --workers 8
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard

from causal_fwm import paths
from stable_finance.dataset.anchors import DEFAULT_TARGET_HORIZONS
from stable_finance.dataset.datasets.market1t.daystore import (
    FEATURES_ZST,
    FORMAT_VERSION,
    TRANSFORMS,
    DayArrays,
    build_day,
    month_dir,
    verify_day,
    write_month_index,
)
from stable_finance.dataset.datasets.market1t.ingest import FEATURE_COLUMNS, TARGET_COLUMNS, discover_trading_days
from stable_finance.dataset.datasets.market1t.spec import MarketSchedule, as_timeline
from stable_finance.dataset.datasets.market1t.views import SessionPreprocessor
from stable_finance.dataset.objective import Objective

REPO = Path(__file__).resolve().parents[1]
ROOT, RAW = paths.UNIVERSE, paths.RAW
HOLIDAYS = REPO / "data" / "market_holidays.csv"
ZSTD_LEVEL = 3                     # daystore.compress_file's default


def day_records(day_dir: Path, date: str, keep: dict[int, set[str]], pre: SessionPreprocessor):
    """The day's dense records, one per kept ticker with a session, and how many had none."""
    records, empty = [], 0
    for part in sorted(day_dir.iterdir()):
        pid = int(part.name.split("=", 1)[1])
        tickers = keep.get(pid)
        if not tickers:
            continue
        df = pd.read_parquet(part / "0.parquet", columns=TARGET_COLUMNS)
        df = df[df["ticker"].isin(tickers)]
        for ticker, group in df.groupby("ticker", sort=False):
            # ingest.convert_period's sparse record, unchanged
            group = group.sort_values("ts_interval")
            ts_sec = (group["ts_interval"].to_numpy() / 1e9).astype(np.int64)
            assert ts_sec.max() <= np.iinfo(np.int32).max, (ticker, date)
            features = group[FEATURE_COLUMNS].to_numpy().astype(np.float32)
            assert not np.any(np.isinf(features)), (ticker, date)
            sparse = {"ticker": str(ticker), "date": date,
                      "ts_interval": ts_sec.astype(np.int32), "features": features}
            # the dense record, as stable-finance's densify_month builds it
            session = pre.transform(sparse)
            if session is None:
                empty += 1
                continue
            records.append({"ticker": str(session.ticker), "date": str(session.date),
                            "grid_start": int(session.timestamps[0]),
                            "features": session.features.astype(np.float32)})
    return records, empty


def write_day_zst(out_dir: Path, arrays: DayArrays) -> dict:
    """``daystore.write_day(compress=True, keep_raw=False)`` without the raw file on disk."""
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    buf = io.BytesIO()
    np.save(buf, arrays.features)
    features_bytes = buf.tell()
    buf.seek(0)
    with open(partial / FEATURES_ZST, "wb") as fout:
        zstandard.ZstdCompressor(level=ZSTD_LEVEL).copy_stream(buf, fout)
    del buf
    np.save(partial / "first_row.npy", arrays.first_row.astype(np.int32))
    for name, value in arrays.targets.items():
        np.save(partial / f"targets_{name}.npy", value.astype(np.float32))
    np.save(partial / "count.npy", arrays.count.astype(np.int32))
    meta = {
        "version": FORMAT_VERSION,
        "date": arrays.date,
        "tickers": list(arrays.tickers),
        "rows": int(arrays.rows),
        "open_tod": int(arrays.open_tod),
        "columns": list(arrays.schema.columns),
        "schema": arrays.schema.to_dict(),
        "origin": int(arrays.origin),
        "timeline": arrays.timeline.to_dict(),
        "objective": {**arrays.objective.to_dict(), "key": arrays.objective.key},
        "layout": "ticker,channel,row",
        "dtype": "float32",
        "features_bytes": int(features_bytes),
        "anchors": [int(a) for a in arrays.anchors],
        "types": list(arrays.types),
        "horizons": [int(h) for h in arrays.horizons],
        "target_transforms": ["raw", *TRANSFORMS],
    }
    (partial / "meta.json").write_text(json.dumps(meta))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(partial, out_dir)
    return {"date": arrays.date, "n_tickers": len(arrays.tickers),
            "rows": int(arrays.rows), "features_bytes": int(features_bytes)}


def convert_month(ym: str, metadata: str, out: str, raw: str, holidays: str) -> str:
    mdir = month_dir(Path(out), ym)
    if (mdir / "index.json").is_file():
        return f"{ym}: exists, skipped"
    t0 = time.time()
    y, m = map(int, ym.split("-"))
    meta = pd.read_parquet(metadata, columns=["date", "ticker", "partition"],
                           filters=[("date", ">=", f"{ym}-01"), ("date", "<=", f"{ym}-31")])
    keep: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for d, t, p in zip(meta["date"].astype(str), meta["ticker"], meta["partition"]):
        keep[d][int(p)].add(t)

    schedule = MarketSchedule(holidays)
    timeline = as_timeline(schedule)
    pre = SessionPreprocessor(timeline=timeline, cache_bytes=0)
    objective = Objective(horizons=tuple(DEFAULT_TARGET_HORIZONS), price=None, window_seconds=60)
    mdir.mkdir(parents=True, exist_ok=True)
    entries, n_empty, n_closed = [], 0, 0
    for date, day_dir in discover_trading_days(Path(raw), ym, ym):
        if schedule.is_closed(date) or not timeline.is_open(date):
            n_closed += 1
            continue
        if date not in keep:
            continue
        out_dir = mdir / date
        if (out_dir / "meta.json").is_file():           # resumed mid-month
            dm = json.loads((out_dir / "meta.json").read_text())
            entries.append({"date": date, "n_tickers": len(dm["tickers"]),
                            "rows": int(dm["rows"]), "features_bytes": int(dm["features_bytes"])})
            continue
        records, empty = day_records(day_dir, date, keep[date], pre)
        n_empty += empty
        if not records:
            continue
        arrays = build_day(records, date, timeline, objective=objective)
        verify_day(arrays, records)
        entries.append(write_day_zst(out_dir, arrays))
        del records, arrays
    if not entries:
        return f"{ym}: no days"
    write_month_index(mdir, entries)
    return (f"{ym}: {len(entries)} days, {sum(e['n_tickers'] for e in entries)} ticker-days, "
            f"all verified, {n_empty} with no session, {n_closed} closed dropped "
            f"({time.time() - t0:.0f}s)")


def check_against(ym: str, out: Path, ref: Path) -> str:
    """Array-by-array equality of a built month with the same month of another store."""
    import sys
    sys.path.insert(0, str(REPO))
    from causal_fwm.views import open_day

    days = json.loads((month_dir(out, ym) / "index.json").read_text())["days"]
    ref_days = json.loads((month_dir(ref, ym) / "index.json").read_text())["days"]
    if [d["date"] for d in days] != [d["date"] for d in ref_days]:
        return f"{ym}: DAYS DIFFER {len(days)} vs {len(ref_days)}"
    bad = []
    for d in days:
        a, b = open_day(month_dir(out, ym) / d["date"]), open_day(month_dir(ref, ym) / d["date"])
        if list(a.tickers) != list(b.tickers):
            bad.append(f"{d['date']} tickers {len(a.tickers)} vs {len(b.tickers)}")
            continue
        if not np.array_equal(a.features, b.features, equal_nan=True):
            bad.append(f"{d['date']} features")
        for name in ("first_row", "count", *(f"targets_{t}" for t in ("raw", *TRANSFORMS))):
            if not np.array_equal(np.load(a.path / f"{name}.npy"), np.load(b.path / f"{name}.npy"),
                                  equal_nan=True):
                bad.append(f"{d['date']} {name}")
    return f"{ym}: {len(days)} days IDENTICAL" if not bad else f"{ym}: MISMATCH {bad[:10]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="first month, YYYY-MM")
    ap.add_argument("--end", required=True, help="last month, YYYY-MM (inclusive)")
    ap.add_argument("--metadata", default=str(ROOT / "metadata.parquet"))
    ap.add_argument("--out", default=str(ROOT / "1Hz_daystore"))
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--holiday-csv", default=str(HOLIDAYS))
    ap.add_argument("--workers", type=int, default=4, help="months in parallel")
    ap.add_argument("--check-against", default=None, help="an existing store to compare each month with")
    args = ap.parse_args()

    months = [str(p)[:7] for p in pd.period_range(args.start, args.end, freq="M")]
    jobs = (args.metadata, args.out, args.raw, args.holiday_csv)
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(convert_month, ym, *jobs): ym for ym in months}
        for fut in as_completed(futures):
            ym = futures[fut]
            try:
                print(fut.result(), flush=True)
                if args.check_against:
                    print(check_against(ym, Path(args.out), Path(args.check_against)), flush=True)
            except Exception as exc:  # noqa: BLE001 -- report and go on to the next month
                failed.append(ym)
                print(f"{ym}: FAILED: {exc!r}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} month(s) failed: {sorted(failed)}")


if __name__ == "__main__":
    main()
