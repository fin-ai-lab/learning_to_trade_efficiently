"""Do the results hang on the two rules of the measured cost: the fill for stock-days without a usable ratio, and the clip?

    cd scripts/financial && uv run --no-sync python cost_sensitivity.py [--years 2015 2024] [--jobs 3]

Each decision is charged its window's quoted spread (in + out) times its stock-day's ratio of effective to quoted
spread (efq_table.py). Two rules sit in that ratio: a stock-day with no usable ratio at WRDS is charged the day's
median over the other stocks, and a ratio over 2 is charged 2. This regrades the saved sizes of every reported head
(dump_positions.py's files; no model is run or trained) with those rules changed:

    no_fill      no position on a stock-day that was filled with the median
    fill_at_2    such a stock-day charged twice the quoted spread
    no_clipped   no position on a stock-day whose ratio was over 2
    clip_3/5/10  the clip at 3, 5, 10 instead of 2 (a stock-day over 2 charged its own ratio up to there)
    no_clip      no clip at all (the WRDS ratio has entries in the thousands where its quoted spread is near zero)

and writes, per year and head, the 15-minute Sharpe under each, and the share of the head's size and of its profit
that sits on filled and on clipped stock-days: <OUT>/cost_sensitivity/heads.csv, stock_days.csv, and a table by arm.
The heads were trained under the reported rules, so a regrade with dearer costs is harsher than retraining would be.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import portfolio as P

SRC = P.paths.WRDS
CAP = 2.0
RULES = ["reported", "no_fill", "fill_at_2", "no_clipped", "clip_3", "clip_5", "clip_10", "no_clip"]


def ratios(Y: P.Year, year: int):
    """Each decision's own ratio before the clip (nan: no usable ratio that stock-day) and the day's median."""
    di, ti = {d: i for i, d in enumerate(Y.days)}, {t: i for i, t in enumerate(Y.tickers)}
    s = pd.read_parquet(SRC / f"spreads_{year}.parquet", columns=["date", "ticker", "quoted_pct", "eff_pct_dw"])
    s["date"] = s.date.astype(str)
    s = s[s.date.isin(di) & s.ticker.isin(ti)]
    s = s[(s.quoted_pct > 0) & (s.quoted_pct < 0.5) & (s.eff_pct_dw > 0)]          # efq_table.py's rows
    raw = np.full((Y.D, len(Y.tickers)), np.nan)
    raw[s.date.map(di).to_numpy(), s.ticker.map(ti).to_numpy()] = (s.eff_pct_dw / s.quoted_pct).to_numpy()
    return raw[Y.day, Y.tid], np.nanmedian(np.clip(raw, 0, CAP), 1)[Y.day]


def one(year: int):
    Y = P.Year(year)
    quoted = np.asarray(Y.load("quoted_bp"), np.float64)                           # the cost at a ratio of 1
    r, med = ratios(Y, year)
    fill, over = np.isnan(r), r > CAP
    own = np.nan_to_num(r)
    with np.errstate(divide="ignore", invalid="ignore"):                           # the files' cost is this rule's
        gap = np.abs(Y.cost / quoted - np.where(fill, med, np.clip(own, 0, CAP)))[quoted > 0]
    assert np.nanmax(gap) < 0.05, f"{year}: the stored cost is not quoted x ratio ({np.nanmax(gap):.3f})"
    cost = {"fill_at_2": np.where(fill, CAP * quoted, Y.cost), "no_clip": np.where(over, own * quoted, Y.cost),
            **{f"clip_{c}": np.where(over, np.minimum(own, c) * quoted, Y.cost) for c in (3, 5, 10)}}

    def sharpe(w, c):
        x = Y.by_window((w * Y.ret - np.abs(w) * c) / 1e4)
        return float(x.mean() / x.std(ddof=1) * np.sqrt(252 * Y.W / Y.D)) if x.std() > 0 else 0.0   # no position: 0
    rows = []
    for arm in P.ARMS:
        for label in arm.labels:
            for h, w in enumerate(Y.head_sizes(label)):
                g, x = np.abs(w), (w * Y.ret - np.abs(w) * Y.cost) / 1e4
                rows.append({"year": year, "arm": arm.name, "label": label, "head": h, "reported": sharpe(w, Y.cost),
                             "no_fill": sharpe(np.where(fill, 0, w), Y.cost),
                             "no_clipped": sharpe(np.where(over, 0, w), Y.cost),
                             **{k: sharpe(w, c) for k, c in cost.items()},
                             "size_filled": g[fill].sum() / max(g.sum(), 1e-300), "size_clipped": g[over].sum() / max(g.sum(), 1e-300),
                             "profit": x.sum(), "profit_filled": x[fill].sum(), "profit_clipped": x[over].sum()})
    sd = pd.DataFrame({"d": Y.day, "t": Y.tid, "fill": fill, "over": over, "r": r}).drop_duplicates(["d", "t"])
    info = {"year": year, "stock_days": len(sd), "filled": float(sd.fill.mean()), "over_2": float(sd.over.mean()),
            "over_5": float((sd.r > 5).mean()), "over_10": float((sd.r > 10).mean()),
            "over_100": float((sd.r > 100).mean()), "median_ratio": float(sd.r.median()),
            "median_of_those_over_2": float(sd.r[sd.over].median())}
    print(year, {k: round(v, 5) for k, v in info.items()}, flush=True)
    return pd.DataFrame(rows), info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs=2, default=[2015, 2024])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=str(P.OUT / "cost_sensitivity"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(one, range(args.years[0], args.years[1] + 1)))
    h = pd.concat([a for a, _ in res])
    h.to_csv(out / "heads.csv", index=False)
    pd.DataFrame([b for _, b in res]).to_csv(out / "stock_days.csv", index=False)
    g = h.groupby(["arm", "year"], sort=False)
    ya = g[RULES + ["size_filled", "size_clipped"]].mean()                         # a year = the mean of its heads
    for k in ("filled", "clipped"):
        ya[f"profit_{k}"] = g[f"profit_{k}"].sum() / g.profit.sum()
    ya.to_csv(out / "by_arm_year.csv")
    pd.set_option("display.width", 250)
    for a in ya.index.get_level_values(0).unique():
        x = ya.loc[a]
        print(f"\n{a}: 15-minute Sharpe by rule\n{x[RULES].round(2).to_string()}")
        print("mean of the years:", x[RULES].mean().round(2).to_dict())
        print("% of size / of profit on filled stock-days:", f"{100 * x.size_filled.mean():.3f} / {100 * x.profit_filled.mean():.3f}",
              "; on clipped stock-days:", f"{100 * x.size_clipped.mean():.2f} / {100 * x.profit_clipped.mean():.2f}")


if __name__ == "__main__":
    main()
