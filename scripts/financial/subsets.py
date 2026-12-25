"""The report's headline statistics on parts of the arms' portfolios: one side only, liquid names only.

    cd scripts/financial && uv run --no-sync python subsets.py [--years 2015 2024] [--jobs 3]

(Run without FIN_SUBSET. The full report on one of these parts: FIN_SUBSET=liquid|long|liquid_long build_report.py.)

Every version keeps the positions of the reported models (their saved sizes under the minimum-position rule,
portfolio.py) on the decisions it names and holds nothing elsewhere (a regrade: no model is run or trained, so no
version is what a model trained under that restriction would do).

    all                  the reported portfolio
    long / short         the positions bought / sold short only, each still with its VTI hedge
    long, no hedge       the positions bought, VTI's return over the same seconds added back (stocks only)
    liquid (2)           stock-days with ADV of at least $10M and a trade in at least 20% of the minutes
    liquid               the same and a market value of at least $1B
    liquid, long ...     the two together

The three conditions use only what was known before the day (liquidity.trailing: the mean over the 20 market days
before of the regular session's dollars traded and of its share of one-minute bars with a trade, Polygon's minute
bars; CRSP's market value at the previous close, by the stock's permno in the WRDS spread files). A stock-day without
a value for a condition fails it.

Per arm and version: the 15-minute Sharpe as reported (each model's own, mean over the year's models, then over
years), and from the arm's portfolio (portfolio.arm_sizes; capital = the version's own largest window gross
exposure of the year, the report's convention) the daily Sharpe, the return a year, the six-factor alpha and market
beta, the worst month and the share of months above zero. A version's capital is its own, so those returns do not
add up to the whole portfolio's; the last two columns put the version on the whole portfolio's capital, where they do. <OUT>/subsets/{summary,by_year,heads,filter,daily}.csv
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import checks as CK
import factors as FC
import liquidity as LQ
import portfolio as P
import regressions as RG

TRADED = " | traded"            # the share of the version's decisions (the liquid ones for a liquid version) with a position
VERSIONS = ["all", "long", "long, no hedge", "short", "liquid (2)", "liquid", "liquid, long", "liquid, long, no hedge"]


def one(year: int):
    Y = P.Year(year)
    t_in, t_out = Y.window_seconds()
    vti = np.full(Y.W, np.nan)                                  # VTI's return over each window's round trip, bp
    for k, d in enumerate(Y.days):
        m, sel = CK.vti_logmid(d), np.flatnonzero(Y.win_day == k)
        vti[sel] = (m[np.clip(t_out[sel], 0, len(m) - 1)] - m[np.clip(t_in[sel], 0, len(m) - 1)]) * 1e4
    own = Y.ret + np.nan_to_num(vti)[Y.win]                     # the stock's own return
    a, b, c = (x[Y.day, Y.tid] for x in LQ.conditions(year, Y.days, Y.tickers))
    nocap = np.isnan(LQ.market_value(year, Y.days, Y.tickers)[Y.day, Y.tid])
    liq2, liq3 = a & b, a & b & c

    among = {"liquid (2)": liq2, "liquid": liq3, "liquid, long": liq3, "liquid, long, no hedge": liq3}

    def version(w):
        L = w > 0
        return {"all": (w, Y.ret), "long": (np.where(L, w, 0), Y.ret), "long, no hedge": (np.where(L, w, 0), own),
                "short": (np.where(L, 0, w), Y.ret), "liquid (2)": (np.where(liq2, w, 0), Y.ret),
                "liquid": (np.where(liq3, w, 0), Y.ret), "liquid, long": (np.where(liq3 & L, w, 0), Y.ret),
                "liquid, long, no hedge": (np.where(liq3 & L, w, 0), own)}

    def window_profit(w, ret):
        return Y.by_window((w * ret - Y.efq * np.abs(w) * Y.cost) / 1e4)
    heads, days, tab = [], [], []
    for arm in P.ARMS:
        for label in arm.labels:
            for h, w in enumerate(Y.head_sizes(label)):
                row = {"year": year, "arm": arm.name, "label": label, "head": h}
                for v, (wv, ret) in version(w).items():
                    x = window_profit(wv, ret)
                    row[v] = float(x.mean() / x.std(ddof=1) * np.sqrt(252 * Y.W / Y.D)) if x.std() > 0 else 0.0
                    row[v + TRADED] = float((wv[among[v]] != 0).mean()) if v in among else float((wv != 0).mean())
                heads.append(row)
        w, _ = P.arm_sizes(Y, arm)
        g_all, cap_all = np.abs(w).sum(), Y.by_window(np.abs(w)).max()
        for v, (wv, ret) in version(w).items():
            x, gross = window_profit(wv, ret), Y.by_window(np.abs(wv))
            capital = gross.max()
            days.append(pd.DataFrame({"arm": arm.name, "version": v, "date": Y.days,
                                      "r": np.bincount(Y.win_day, weights=x, minlength=Y.D) / capital,
                                      "r_whole": np.bincount(Y.win_day, weights=x, minlength=Y.D) / cap_all}))
            tab.append({"year": year, "arm": arm.name, "version": v, "size_share": np.abs(wv).sum() / g_all,
                        "profit": x.sum(), "gross": np.abs(wv).sum(), "before_cost": (wv * ret).sum() / 1e4,
                        "capital": capital, "mean_gross_over_capital": gross.mean() / capital})
    sd = pd.DataFrame({"d": Y.day, "t": Y.tid, "adv": a, "min": b, "cap": c, "liq2": liq2, "liq3": liq3,
                       "nocap": nocap}).drop_duplicates(["d", "t"])
    info = {"year": year, "stock_days": len(sd), **{k: float(sd[k].mean()) for k in ("adv", "min", "cap", "liq2", "liq3", "nocap")},
            "names_a_day_liquid": float(sd.liq3.sum() / Y.D), "names_a_day": float(len(sd) / Y.D),
            "windows_without_vti": float(np.isnan(vti).mean())}
    print(year, {k: round(v, 4) for k, v in info.items()}, flush=True)
    return pd.DataFrame(heads), pd.concat(days, ignore_index=True), pd.DataFrame(tab), info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs=2, default=[2015, 2024])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=str(P.OUT / "subsets"))
    args = ap.parse_args()
    out, years = Path(args.out), list(range(args.years[0], args.years[1] + 1))
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(one, years))
    heads, days, tab = (pd.concat([r[i] for r in res], ignore_index=True) for i in range(3))
    heads.to_csv(out / "heads.csv", index=False)
    pd.DataFrame([r[3] for r in res]).to_csv(out / "filter.csv", index=False)
    by_year = heads.groupby(["arm", "year"], sort=False)[VERSIONS].mean()
    by_year.to_csv(out / "by_year.csv")
    traded = heads.groupby(["arm", "year"], sort=False)[[v + TRADED for v in VERSIONS]].mean()
    etf, F = FC.etf_returns(years), FC.factors()
    cal = etf.index[etf.index.year.isin(years)]
    days["date"] = pd.to_datetime(days.date)
    days.to_csv(out / "daily.csv", index=False)
    rows = []
    for (arm, v), g in days.groupby(["arm", "version"], sort=False):
        r = g.set_index("date").r.reindex(cal, fill_value=0.0)
        rw = g.set_index("date").r_whole.reindex(cal, fill_value=0.0)
        mw = (1 + rw).groupby(rw.index.to_period("M")).prod() - 1
        fit = RG.fit_all(r, F, "literal")["FF6"]
        m = (1 + r).groupby(r.index.to_period("M")).prod() - 1
        t = tab[(tab.arm == arm) & (tab.version == v)]
        sh = by_year.loc[arm][v]
        rows.append({"Arm": arm, "Version": v, "15-min Sharpe": sh.mean(),
                     "years > 0": int((sh > 0).sum()), "% traded": 100 * traded.loc[arm][v + TRADED].mean(),
                     "% of size": 100 * t.size_share.mean(),
                     "net bp per $ traded": 1e4 * t.profit.sum() / t.gross.sum(),
                     "before costs": 1e4 * t.before_cost.sum() / t.gross.sum(),
                     "Daily Sharpe": P.sharpe(r), "Return a year %": 100 * 252 * r.mean(),
                     "FF6 alpha %": 100 * 252 * fit.params["alpha"], "t": fit.t["alpha"], "Mkt beta": fit.params["Mkt-RF"],
                     "Worst month %": 100 * m.min(), "Months > 0 %": 100 * (m > 0).mean(),
                     "Return a year, whole capital %": 100 * 252 * rw.mean(), "Worst month, whole capital %": 100 * mw.min()})
    s = pd.DataFrame(rows)
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print(s.round(2).to_string(index=False))
    for a in by_year.index.get_level_values(0).unique():
        print(f"\n{a}: 15-minute Sharpe by year\n{by_year.loc[a].round(2).to_string()}")


if __name__ == "__main__":
    main()
