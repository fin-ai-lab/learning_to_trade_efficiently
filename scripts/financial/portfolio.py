"""The models' positions (policy heads; the supervised runs) -> the arms' portfolios: window, day and name returns, exposures, positions open.
Nothing is fitted here.

The positions of a test year are DATA/v2/positions/dyn_<year>/ (scripts/v2/dump_positions.py: every decision of
the year with each policy head's size). A decision is one stock in one 15-minute window of one day: in 10 s after
the window starts, out at its last second, hedged with VTI over the same seconds. Its profit after costs, in dollars
of a size w (w < 0: sold short, with -w dollars of VTI against it):

    profit = w x ret_bp / 1e4  -  efq x |w| x cost_bp / 1e4

(ret_bp: the stock's log mid return minus VTI's, used as a simple return -- over 15 minutes the difference is
immaterial; cost_bp: the round trip's charged cost; efq: 1 for the measured-cost runs, read from meta.json.)

THE MINIMUM POSITION (scripts/v2/min_position.py; the paper's rule): a model sizes every decision,
and a size smaller than the model's own root-mean-square size on its training years is no trade -- it is set to 0
before anything else is done (``Year.head_sizes``). Everything below is of the positions that are left;
FIN_MINPOS=0 builds from every size as stored. The check that the positions read
here are the models' (``arm_sizes``: the 15-minute Sharpe against meta.json's) is on the sizes as stored.

CONVENTIONS (stated in the report's methods section, each a choice):

  arm portfolio   an arm is a label and a list of position files (w_<label>.npy: (heads, N), three policy heads each
                  for World Model and Frozen Return, one model each for Supervised (Sharpe)). Each head's positions are
                  divided by the head's mean gross size per window over the year (sum |w| in a window, averaged over
                  the year's windows), and the arm's size is the average of its heads' (nine for World Model and
                  Frozen Return: three first-stage seeds x three head seeds; three for Supervised (Sharpe): three
                  seeds of the transformer that sizes every window itself). A head that holds no position in the
                  year is left out of the average.
  capital         per arm and year: the year's largest gross stock exposure (sum |w|) in any one window ("max"); the
                  sensitivity bases are the 99th percentile of window gross exposure ("p99") and the scale that gives
                  the year's daily returns 10% annualised volatility ("vol10"). A window's return = its profit /
                  capital; a day's = the sum of its windows' (no intraday compounding).
  open position   within a window, the fewest names that carry 99% of the window's gross size, counted only in a
                  window whose gross size is at least 1% of capital (otherwise none). Also: names with |w| above 0.1%
                  of capital, and the effective number of names (sum |w|)^2 / sum w^2.
  windows         the windows that have at least one decision ("windows with no decision do not exist"); a day's
                  windows are 0 .. 24 by ``view``, window v of a day starting 09:30:00 + 900 v + shift seconds.

``year_portfolio`` does one year (all arms); its tables are what every later step reads.

SUBSETS (environment FIN_SUBSET; none by default): the same report on a part of the arms' portfolios. The arm's size
is built from the models' full positions as above and then set to zero outside the part (``Year.part``): nothing is
retrained and no model's scale is renormalised, so the parts add up to the whole.

  liquid          stock-days that pass liquidity.liquid's three conditions, all known before the day (ADV, minutes
                  with a trade, market value); the other stock-days hold nothing and are not counted as decisions
  long            the positions bought (size > 0), each still with its VTI hedge; nothing is sold short
  liquid_long     both
  semi            stock-days of liquidity.semi_liquid (ADV from $10M to $30M, a trade in at least 10% of the minutes;
                  no condition on market value), read the same way
  semi_long       the positions bought on those stock-days

Capital, positions open and every return are then the part's own. A subset's outputs go to <OUT>_<subset>.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v2"))
import min_position as MP  # noqa: E402

from causal_fwm import paths  # noqa: E402

DATA = paths.DATA
MINPOS = os.environ.get("FIN_MINPOS", "1") != "0"               # the minimum-position rule (module docstring)
POSITIONS = Path(os.environ.get("FIN_POSITIONS", DATA / "v2" / "positions"))    # FIN_*: a test run's own copies
SUBSETS = {"": "", "liquid": "Liquid universe", "long": "Long only", "liquid_long": "Liquid universe, long only",
           "semi": "Semi-liquid universe", "semi_long": "Semi-liquid universe, long only"}
SUBSET = os.environ.get("FIN_SUBSET", "")
assert SUBSET in SUBSETS, f"FIN_SUBSET must be one of {list(SUBSETS)}"
SHARED = Path(os.environ.get("FIN_OUT", DATA / "v2" / "financial"))     # inputs every build shares (factors, liquidity)
OUT = SHARED if not SUBSET else SHARED.with_name(f"{SHARED.name}_{SUBSET}")
UNIVERSE = next((u for u in ("liquid", "semi") if SUBSET.startswith(u)), "")    # the subset's universe of stock-days
TAG = "dyn"                                     # the measured-cost ("dynamic EFQ") runs
VALIDATION_YEAR = 2014                          # every setting was chosen on it; never in a full-sample number
WINDOW, ENTRY = 900, 10                         # seconds a window; the trade goes in ENTRY s after its start
VIEWS = 32                                      # > the windows of a day (window id = day x VIEWS + view)
OPEN_SHARE, TRADED_MIN, BIG_MIN = 0.99, 0.01, 0.001


@dataclass(frozen=True)
class Arm:
    """An arm of the report: its name, the position files' labels (w_<label>.npy), its colour and marker."""
    name: str
    labels: tuple[str, ...]
    color: str
    marker: str
    short: str


ARMS = (
    Arm("World Model", ("wm_f0", "wm_f1", "wm_f2"), "tab:red", "o", "wm"),
    Arm("Frozen Return", ("fr_f0", "fr_f1", "fr_f2"), "tab:green", "^", "fr"),
    Arm("Supervised (Sharpe)", ("sup_f0", "sup_f1", "sup_f2"), "tab:blue", "s", "sup"),
)


def years_present(tag: str = TAG) -> list[int]:
    """The years whose positions are complete (meta.json is written last)."""
    out = []
    for p in sorted(POSITIONS.glob(f"{tag}_*")):
        m = re.fullmatch(rf"{tag}_(\d{{4}})", p.name)
        if m and (p / "meta.json").exists():
            out.append(int(m.group(1)))
    return out


def efq_of(meta: dict) -> float:
    """The share of the charged cost a head pays (the grade's ``efq``): '1 x each stock-day's measured share ...'."""
    m = re.match(r"\s*(?:a flat\s+)?([0-9.]+)", meta["cost"])
    assert m, meta["cost"]
    return float(m.group(1))


class Year:
    """One year's decisions, memory-mapped where they are only read (load with ``Year(2015)``)."""

    def __init__(self, year: int, tag: str = TAG, root: Path | None = None):
        self.year, self.dir = year, Path(root or POSITIONS) / f"{tag}_{year}"
        self.meta = json.loads((self.dir / "meta.json").read_text())
        L = self.load
        self.days = np.asarray(L("days")).astype(str)
        self.n = np.asarray(L("n")).astype(np.int64)
        self.shift = np.asarray(L("shift")).astype(np.int64)
        self.view = np.asarray(L("view")).astype(np.int64)
        self.day = np.repeat(np.arange(len(self.days)), self.n)
        self.tickers = np.asarray(L("tickers")).astype(str)
        self.tid = np.asarray(L("ticker_id")).astype(np.int64)
        self.ok = np.asarray(L("ok"))
        self.ret = np.asarray(L("ret_bp"), np.float64)
        self.cost = np.asarray(L("cost_bp"), np.float64)
        self.efq = efq_of(self.meta)
        cell = self.day * VIEWS + self.view
        u, self.win = np.unique(cell, return_inverse=True)
        self.win_day, self.win_view = u // VIEWS, u % VIEWS
        self.W, self.D = len(u), len(self.days)
        assert len(self.ret) == self.n.sum() == self.meta["decisions"]

    def load(self, name: str):
        return np.load(self.dir / f"{name}.npy", mmap_mode="r")

    @property
    def universe(self) -> np.ndarray:
        """(N,) bool: the decisions of the build's universe (all of them unless the subset has a universe)."""
        if not hasattr(self, "_universe"):
            if UNIVERSE:
                import liquidity as LQ
                pick = LQ.liquid if UNIVERSE == "liquid" else LQ.semi_liquid
                self._universe = pick(self.year, self.days, self.tickers)[self.day, self.tid]
            else:
                self._universe = np.ones(len(self.ret), bool)
        return self._universe

    def part(self, w: np.ndarray) -> np.ndarray:
        """The sizes the build's subset keeps (module docstring); the rest zero. No subset: ``w`` itself."""
        if not SUBSET:
            return w
        keep = self.universe & (w > 0) if "long" in SUBSET else self.universe
        return np.where(keep, w, 0.0)

    def min_sizes(self, label: str) -> list[float]:
        """Each head's minimum position: its root-mean-square size on its training years, from its trainer's result
        file (min_position.py); a meta.json that carries ``min_size`` (a test's) is read instead."""
        if "min_size" in self.meta:
            return list(self.meta["min_size"][label])
        r = self.meta["runs"][label]
        return [MP.of_sup(r["run"])] if r.get("model") == "sharpe_transformer" else MP.of_heads(r["run"], r["name"], self.year)

    def head_sizes(self, label: str, stored: bool = False) -> np.ndarray:
        """(heads, N) float64: each head's positions in its own units (meta scale x the stored float16; a size under
        the head's minimum position is 0). ``stored``: every size as stored, the rule not applied."""
        w = np.asarray(self.load(f"w_{label}"), np.float64) * np.asarray(self.meta["scale"][label], np.float64)[:, None]
        if stored or not MINPOS:
            return w
        R = self.min_sizes(label)
        assert len(R) == len(w), (label, len(R), len(w))
        return np.stack([MP.cut(x, r) for x, r in zip(w, R)])

    def profit(self, w: np.ndarray) -> np.ndarray:
        """Each decision's profit after costs, in dollars of size w."""
        return (w * self.ret - self.efq * np.abs(w) * self.cost) / 1e4

    def by_window(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.win, weights=x, minlength=self.W)

    def sharpe_win(self, w: np.ndarray) -> float:
        """train_sharpe_decoder.grade's sharpe_win: the windows' summed profits, mean / std (ddof 1) x
        sqrt(252 x windows / days), over the windows that have a decision; 0 when no position is held (as grade)."""
        P = self.by_window(self.profit(w))
        sd = P.std(ddof=1)
        return float(P.mean() / sd * np.sqrt(252 * self.W / self.D)) if sd > 0 else 0.0

    def window_seconds(self) -> tuple[np.ndarray, np.ndarray]:
        """Each window's entry and exit, in seconds after 09:30:00 of its day."""
        start = self.shift[self.win_day] + WINDOW * self.win_view
        return start + ENTRY, start + WINDOW - 1


def sharpe(x) -> float:
    x = np.asarray(x, np.float64)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252)) if len(x) > 1 and x.std(ddof=1) > 0 else float("nan")


def open_positions(Y: Year, w: np.ndarray, capital: float, gross: np.ndarray) -> dict[str, np.ndarray]:
    """Per window: the positions open under the three definitions (module docstring), longs and shorts apart."""
    a = np.abs(w)
    o = np.lexsort((-a, Y.win))                                 # by window, the largest |w| first
    ws, as_ = Y.win[o], a[o]
    cs = np.cumsum(as_)
    first = np.r_[0, np.flatnonzero(np.diff(ws)) + 1]
    before = cs - as_ - np.repeat((cs - as_)[first], np.diff(np.r_[first, len(ws)]))   # gross before this name
    traded = gross >= TRADED_MIN * capital
    is_open = np.zeros(len(w), bool)
    is_open[o] = (before < OPEN_SHARE * gross[ws]) & traded[ws] & (as_ > 0)
    big = a > BIG_MIN * capital
    cnt = lambda m: np.bincount(Y.win, weights=m, minlength=Y.W)
    sq = np.bincount(Y.win, weights=a * a, minlength=Y.W)
    return {"traded": traded,
            "open": cnt(is_open), "open_long": cnt(is_open & (w > 0)), "open_short": cnt(is_open & (w < 0)),
            "big": cnt(big), "big_long": cnt(big & (w > 0)), "big_short": cnt(big & (w < 0)),
            "eff": np.where(sq > 0, gross ** 2 / np.where(sq > 0, sq, 1), 0.0)}


def arm_sizes(Y: Year, arm: Arm, part: bool = True) -> tuple[np.ndarray, list[dict]]:
    """The arm's size on every decision (each head's positions normalised to a mean gross size of 1 a window, then
    averaged; then the build's subset of it, ``Year.part``, unless ``part`` is off), and each head's own check: the
    15-minute Sharpe of its sizes as stored against meta.json's (``sharpe_win``; ``sharpe_win_part`` is the head's
    own positions in the subset, ``traded_part`` the share of the subset's decisions that hold one)."""
    w_arm, heads = np.zeros(len(Y.ret)), []
    k = 0
    for label in arm.labels:
        for h, (w0, w) in enumerate(zip(Y.head_sizes(label, stored=True), Y.head_sizes(label))):
            g = Y.by_window(np.abs(w)).mean()
            if g > 0:                                           # a head that holds no position in the year adds
                w_arm += w / g                                  # nothing: the arm is the average of the others
                k += 1
            heads.append({"year": Y.year, "arm": arm.name, "label": label, "head": h, "mean_gross": g,
                          "sharpe_win": Y.sharpe_win(w0), "sharpe_win_part": Y.sharpe_win(Y.part(w)),
                          "traded_part": float((Y.part(w)[Y.universe] != 0).mean()),
                          "sharpe_win_meta": Y.meta["sharpe_win"][label][h],
                          "sharpe_win_stored": Y.meta["sharpe_win_stored"][label][h],
                          "sharpe_win_trainer": Y.meta["sharpe_win_trainer"][label][h],
                          "share_traded": Y.meta["share_traded"][label][h]})
    w_arm = w_arm / max(k, 1)
    return (Y.part(w_arm) if part else w_arm), heads


def year_portfolio(year: int, arms=ARMS, root: Path | None = None) -> dict[str, pd.DataFrame]:
    """One year, every arm -> tables: ``windows`` (a row per arm and window), ``names`` (a row per arm and ticker),
    ``heads`` (a row per head: the Sharpe check), ``year`` (a row per arm: capital bases and summaries)."""
    Y = Year(year, root=root)
    t_in, t_out = Y.window_seconds()
    win, names, heads, yr = [], [], [], []
    uni = Y.universe.astype(np.float64)
    for arm in arms:
        w, hd = arm_sizes(Y, arm, part=False)
        full = np.abs(w).sum()                                  # the whole portfolio's size, before the subset
        w = Y.part(w)
        heads += hd
        x = Y.profit(w)
        gross, net, prof = Y.by_window(np.abs(w)), Y.by_window(w), Y.by_window(x)
        cap = {"max": gross.max(), "p99": np.percentile(gross, 99)}
        pos = open_positions(Y, w, cap["max"], gross)
        win.append(pd.DataFrame({
            "arm": arm.name, "year": year, "date": Y.days[Y.win_day], "view": Y.win_view, "t_in": t_in,
            "t_out": t_out, "decisions": np.bincount(Y.win, weights=uni, minlength=Y.W).astype(np.int64), "gross": gross, "net": net,
            "profit": prof, **pos}))
        tg = np.bincount(Y.tid, weights=np.abs(w), minlength=len(Y.tickers))
        names.append(pd.DataFrame({
            "arm": arm.name, "year": year, "ticker": Y.tickers,
            "decisions": np.bincount(Y.tid, weights=uni, minlength=len(Y.tickers)).astype(np.int64), "gross": tg,
            "profit": np.bincount(Y.tid, weights=x, minlength=len(Y.tickers)),
            "gross_profit": np.bincount(Y.tid, weights=w * Y.ret / 1e4, minlength=len(Y.tickers))}))
        yr.append({"arm": arm.name, "year": year, "cap_max": cap["max"], "cap_p99": cap["p99"],
                   "days": Y.D, "windows": Y.W, "decisions": int(uni.sum()), "tickers": len(Y.tickers),
                   "kept_decisions": float(uni.mean()), "kept_size": float(gross.sum() / full),
                   "sharpe_win": Y.sharpe_win(w), "share_traded": float((w[Y.universe] != 0).mean()),
                   "efq": Y.efq})
    return {"windows": pd.concat(win, ignore_index=True), "names": pd.concat(names, ignore_index=True),
            "heads": pd.DataFrame(heads), "year": pd.DataFrame(yr)}


def build_years(years, cache: Path = OUT / "cache", workers: int = 4, fresh: bool = False) -> dict[str, pd.DataFrame]:
    """year_portfolio for every year, cached as parquet under ``cache`` (redone when the positions' meta.json or this
    file is newer than the cache, or with ``fresh``); the years' tables concatenated."""
    from concurrent.futures import ProcessPoolExecutor
    cache.mkdir(parents=True, exist_ok=True)
    kinds = ("windows", "names", "heads", "year")

    def stale(y):
        f = cache / f"{y}_year.parquet"
        return fresh or not all((cache / f"{y}_{k}.parquet").exists() for k in kinds) or \
            f.stat().st_mtime < max((POSITIONS / f"{TAG}_{y}" / "meta.json").stat().st_mtime,
                                    Path(__file__).stat().st_mtime)
    todo = [y for y in years if stale(y)]
    if todo:
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            for y, T in zip(todo, ex.map(year_portfolio, todo)):
                for k in kinds:
                    T[k].to_parquet(cache / f"{y}_{k}.parquet")
                print(f"  portfolio {y}: done", flush=True)
    return {k: pd.concat([pd.read_parquet(cache / f"{y}_{k}.parquet") for y in years], ignore_index=True)
            for k in kinds}


def daily_returns(windows: pd.DataFrame, year_tab: pd.DataFrame, calendar: pd.DatetimeIndex,
                  base: str = "max") -> pd.DataFrame:
    """Daily returns (decimal) of every arm: date x arm. A day's return = its windows' profits / capital; capital
    per arm and year by ``base`` (max, p99, vol10). Trading days of ``calendar`` without a decision: 0."""
    out = {}
    caps = capital_of(year_tab, windows, base)
    for arm, g in windows.groupby("arm", sort=False):
        prof = g.groupby(["year", "date"]).profit.sum()
        r = prof / caps.loc[arm].reindex(prof.index.get_level_values(0)).to_numpy()
        r.index = pd.to_datetime(r.index.get_level_values(1))
        days = calendar[calendar.year.isin(g.year.unique())]
        extra = r.index.difference(days)
        assert len(extra) == 0, f"{arm}: decision days not in the calendar: {list(extra[:5])}"
        out[arm] = r.reindex(days, fill_value=0.0)
    return pd.DataFrame(out)


def capital_of(year_tab: pd.DataFrame, windows: pd.DataFrame, base: str) -> pd.Series:
    """(arm, year) -> capital under ``base`` (for vol10: the profit scale that gives 10% annual volatility)."""
    if base in ("max", "p99"):
        return year_tab.set_index(["arm", "year"])[f"cap_{base}"]
    if base != "vol10":
        raise ValueError(base)
    d = windows.groupby(["arm", "year", "date"]).profit.sum()     # days with a decision (every test day has some)
    return d.groupby(level=[0, 1]).std(ddof=1) * np.sqrt(252) / 0.10


def window_returns(windows: pd.DataFrame, year_tab: pd.DataFrame, base: str = "max") -> pd.Series:
    """Every window's return (its profit / its arm-year's capital), aligned with ``windows``' rows."""
    cap = capital_of(year_tab, windows, base)
    return windows.profit / cap.reindex(pd.MultiIndex.from_frame(windows[["arm", "year"]])).to_numpy()
