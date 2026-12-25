"""The intraday pages: 16 trading days of a year drawn at random (seed = the year, the same days for every arm), the
arms' cumulative return through the day's 15-minute windows against IWM's over the same instants.

A day's path starts at 100 at the first window's entry (10 s after its start) and has a point at every window's exit
(its last second); the strategy holds nothing between one window's exit and the next one's entry (11 s). Within the
day the window returns are summed, not compounded (the report's convention). IWM's path is its mid at the same
instants, 100 x exp(log mid - log mid at the first entry). The correlation is that of the day's window returns with
IWM's log return over the same windows' [entry, exit].

Scaling: with the report's capital the strategy's path is almost flat next to IWM's, so its window returns are
multiplied by k = sd(IWM's window returns) / sd(the arm's window returns) that day -- one axis, no second y-scale --
and the day's actual (unscaled) return is printed in the panel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import factors as FC
from portfolio import ARMS

N_DAYS = 16


def sample_days(days, year: int, k: int = N_DAYS) -> list[str]:
    days = np.sort(np.asarray(days).astype(str))
    rng = np.random.default_rng(year)
    return sorted(rng.choice(days, size=min(k, len(days)), replace=False).tolist())


def panel(win: pd.DataFrame, caps: pd.Series, date: str) -> dict:
    """win: the windows table (portfolio.year_portfolio); caps: (arm, year) -> capital. -> intraday_page's dict."""
    lm = FC.iwm_logmid(date)
    out = {"date": date, "arms": {}}
    t = None
    for a in ARMS:
        g = win[(win.arm == a.name) & (win.date == date)].sort_values("view")
        if not len(g):
            continue
        r = g.profit.to_numpy() / caps.loc[(a.name, int(g.year.iloc[0]))]
        t_in, t_out = g.t_in.to_numpy(), g.t_out.to_numpy()
        if t is None:
            t = np.r_[t_in[0], t_out]
            iwm_w = lm[t_out] - lm[t_in]
            out["t"] = t
            out["iwm"] = 100 * np.exp(lm[t] - lm[t[0]])
            out["iwm_day"] = 100 * (np.exp(lm[t[-1]] - lm[t[0]]) - 1)
            out["iwm_win"] = iwm_w
        ok = np.isfinite(out["iwm_win"])
        rho = float(np.corrcoef(r[ok], out["iwm_win"][ok])[0, 1]) if ok.sum() > 2 and r[ok].std() > 0 else np.nan
        k = np.nanstd(out["iwm_win"]) / r.std() if r.std() > 0 else 1.0
        out["arms"][a.name] = (100 * (1 + np.r_[0, np.cumsum(k * r)]), rho, 100 * r.sum())
    return out
