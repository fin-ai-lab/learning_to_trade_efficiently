"""Build the portfolio / Fama-French report of the three arms' trades (World Model, Frozen Return, Supervised
(Sharpe)): every table, figure and the PDF, from the positions on disk, for whichever years are complete.

    python scripts/financial/build_report.py [--fresh] [--years 2015 2016 ...]

Reads DATA/v2/positions/dyn_<year>/ (scripts/v2/dump_positions.py; a year counts once its meta.json exists), CRSP
daily files, Ken French's factor files (downloaded once, cached) and IWM's 1 Hz mid. Writes everything under
DATA/v2/financial/ (cache/: the per-year portfolio tables; tables/: a CSV of every table; figures/; report/: the
LaTeX source and its PDF) and copies the PDF to plots/financial/financial_analysis.pdf in the repo.

The same report on a part of the portfolios (portfolio.py, SUBSETS): FIN_SUBSET=liquid | long | liquid_long | semi | semi_long before
the command; everything then goes under DATA/v2/financial_<subset>/ and the PDF to
plots/financial/financial_analysis_<subset>.pdf.

The main sample of every
number is the test years 2015-2024 present; 2014, the validation year, is shown in by-year tables and panels only,
marked as such.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import checks as CK
import factors as FC
import figures as FG
import intraday as ID
import portfolio as P
import regressions as RG
import tables as TB

REPO = Path(__file__).resolve().parents[2]
GITHUB = "https://github.com/fin-ai-lab/learning_to_trade_efficiently/tree/main/scripts/financial"
BASES = {"max": "the year's largest window gross exposure (main)", "p99": "the 99th percentile of window gross exposure",
         "vol10": "the scale that gives each year 10% annualised volatility"}
VAL = r"$^{\dagger}$"
VAL_NOTE = r"$^{\dagger}$2014 is the validation year (every setting was chosen on it); it is in no full-sample number."
# (set to "" by main when the build has no 2014)


class Doc:
    """The LaTeX body, and the CSVs of the tables, as they are made."""

    def __init__(self, out: Path):
        self.parts: list[str] = []
        self.tabdir = out / "tables"
        self.tabdir.mkdir(parents=True, exist_ok=True)

    def add(self, s: str) -> None:
        self.parts.append(s)

    def csv(self, df: pd.DataFrame, name: str) -> None:
        df.to_csv(self.tabdir / f"{name}.csv")


LIQUID_TEX = (r"a stock-day is in the universe only if, with what was known before the day, (i) its dollars traded "
              r"averaged at least \$10 million a day over the 20 market days before, (ii) it traded in at least 20\% of "
              r"the regular session's one-minute bars on average over the same 20 days, and (iii) its market value "
              r"at the previous close was at least \$1 billion (CRSP)")
SEMI_TEX = (r"a stock-day is in the universe only if, with what was known before the day, (i) its dollars traded "
            r"averaged at least \$10 million and at most \$30 million a day over the 20 market days before, and (ii) it "
            r"traded in at least 10\% of the regular session's one-minute bars on average over the same 20 days. "
            r"There is no condition on market value")
SUBSET_TEX = {
    "liquid": r"Of every arm's positions, only those on liquid stock-days are kept: " + LIQUID_TEX + r". The other "
              r"stock-days hold nothing and are not counted as decisions.",
    "long": r"Of every arm's positions, only those bought are kept (size $>0$), each still with its VTI hedge (the same "
            r"dollars of VTI sold over the same seconds). Nothing is sold short.",
    "liquid_long": r"Of every arm's positions, only those bought (size $>0$, each still with its VTI hedge) on liquid "
                   r"stock-days are kept: " + LIQUID_TEX + r". Nothing is sold short, and the other stock-days hold "
                   r"nothing and are not counted as decisions.",
    "semi": r"Of every arm's positions, only those on semi-liquid stock-days are kept: " + SEMI_TEX + r". The other "
            r"stock-days hold nothing and are not counted as decisions.",
    "semi_long": r"Of every arm's positions, only those bought (size $>0$, each still with its VTI hedge) on "
                 r"semi-liquid stock-days are kept: " + SEMI_TEX + r". Nothing is sold short, and the other "
                 r"stock-days hold nothing and are not counted as decisions.",
}


def subset_box(ytab: pd.DataFrame, test: list[int]) -> str:
    """The first page's statement of the build's subset, with the share of each arm's portfolio it keeps."""
    t = ytab[ytab.year.isin(test)].groupby("arm", sort=False)[["kept_size", "kept_decisions"]].mean()
    kept = ", ".join(f"{a.name} {100 * t.kept_size[a.name]:.0f}" + r"\%" for a in P.ARMS)
    return (r"\begin{center}\fcolorbox{black}{white}{\parbox{0.9\linewidth}{\small \textbf{This report: "
            + P.SUBSETS[P.SUBSET].lower() + r".} " + SUBSET_TEX[P.SUBSET] + r" The models are the reported ones and "
            r"nothing is retrained: each arm's portfolio is built from the models' full positions as in the main "
            r"report, and the positions outside the subset are then set to zero (a model trained under the "
            r"restriction could do better or worse). Capital, positions open, returns and regressions are the "
            r"subset's own. Share of the full portfolio's size kept, mean of the test years: " + kept
            + (rf"; {100 * t.kept_decisions.iloc[0]:.0f}\% of the decisions are on "
               + ("semi-liquid" if P.UNIVERSE == "semi" else "liquid") + " stock-days."
               if P.UNIVERSE else ".") + r"}}\end{center}")


INTERIM_GAP = 0.05          # a head's 15-minute Sharpe here against the trainer's: beyond this the arm is interim


def span(years) -> str:
    """'2015--2024' for consecutive years, else the list."""
    ys = sorted(years)
    if len(ys) == 1:
        return str(ys[0])
    return f"{ys[0]}--{ys[-1]}" if ys[-1] - ys[0] == len(ys) - 1 else ", ".join(map(str, ys))


def ylab(y: int) -> str:
    return f"{y}{VAL}" if y == P.VALIDATION_YEAR else str(y)


def pct(x, d=2):
    return TB.num(100 * x, d)


def compound(r: pd.Series, freq: str) -> pd.Series:
    return (1 + r).groupby(r.index.to_period(freq)).prod() - 1


# ----------------------------------------------------------------------------------------------- the sections


def positions_section(doc: Doc, win: pd.DataFrame, test: list[int]) -> None:
    doc.add(r"\section{Positions open}\label{sec:positions}")
    doc.add(r"""Each model holds a position on a small share of the decisions (the minimum position,
Section~\ref{sec:methods}), but an arm's portfolio is the average of up to nine models whose positions differ in
size by orders of magnitude, so ``a position is open'' in the portfolio still needs a threshold.
\textbf{Main definition:} within a 15-minute window, the fewest names that together carry 99\% of the window's
gross size $\sum|w|$ count as open, and only in a window whose gross size is at least 1\% of capital (any other window
has no position open). Two other definitions show how much the count depends on this choice: names with $|w|$ above
0.1\% of capital, and the effective number of names $(\sum|w|)^2/\sum w^2$ (equal sizes on $k$ names give $k$).
A \emph{window} is one of a day's 15-minute windows that has at least one decision (a stock the model could trade
in it): on a full day windows 3 to 24 by the data's numbering, 22 a day; windows without a decision do not exist for
the strategy. ``Unconditional'' is the mean over all windows, the windows with nothing open counting as zero;
``conditional'' is over the windows with at least one position open.""")
    rows, cond, alt = [], [], []
    for a in P.ARMS:
        for y in sorted(win.year.unique()):
            g = win[(win.arm == a.name) & (win.year == y)]
            o = g[g.open > 0]
            rows.append({"Arm": a.name, "Year": ylab(y), "Mean open": g.open.mean(), "Long": g.open_long.mean(),
                         "Short": g.open_short.mean(), "Windows traded (\\%)": 100 * (g.open > 0).mean(),
                         "Days with $\\geq$1 open": int(g[g.open > 0].date.nunique()),
                         "Trading days": int(g.date.nunique())})
            cond.append({"Arm": a.name, "Year": ylab(y), **{k: v for k, v in TB.describe(o.open).items()
                                                             if k in ("P10", "P25", "P50", "P75", "P90", "mean")},
                         "Long (mean)": o.open_long.mean(), "Short (mean)": o.open_short.mean()})
        g = win[(win.arm == a.name) & win.year.isin(test)]
        o = g[g.open > 0]
        rows.append({"Arm": a.name, "Year": "All test years", "Mean open": g.open.mean(), "Long": g.open_long.mean(),
                     "Short": g.open_short.mean(), "Windows traded (\\%)": 100 * (g.open > 0).mean(),
                     "Days with $\\geq$1 open": f"{g[g.open > 0].groupby('year').date.nunique().mean():.1f} a year",
                     "Trading days": f"{g.groupby('year').date.nunique().mean():.1f} a year"})
        cond.append({"Arm": a.name, "Year": "All test years", **{k: v for k, v in TB.describe(o.open).items()
                                                                  if k in ("P10", "P25", "P50", "P75", "P90", "mean")},
                     "Long (mean)": o.open_long.mean(), "Short (mean)": o.open_short.mean()})
        for name, c, lc, sc, cnd in (
                ("Main: 99\\% of gross, window $\\geq$1\\% of capital", "open", "open_long", "open_short", "open"),
                ("$|w| > 0.1\\%$ of capital", "big", "big_long", "big_short", "big"),
                ("Effective number $(\\sum|w|)^2/\\sum w^2$", "eff", None, None, "traded")):
            sel = g[g[cnd] > 0]
            d = TB.describe(sel[c])
            alt.append({"Arm": a.name, "Definition": name, "Mean (all)": g[c].mean(),
                        "Long": g[lc].mean() if lc else np.nan, "Short": g[sc].mean() if sc else np.nan,
                        **{k: d[k] for k in ("P10", "P50", "P90", "mean")},
                        "Days $\\geq$1 a year": sel.groupby("year").date.nunique().mean()})
    for nm, rws, cap, lab, note in (
            ("positions_unconditional", rows, "Positions open in a 15-minute window, unconditional (main definition), "
             "test years pooled",
             "tab:pos_uncond", "Mean over all windows with a decision, nothing open counting as 0. Long: bought "
             "stock (VTI sold against it); short: sold stock. Windows traded: share of windows with a position open. "
             "Days: a year, of the trading days a year."),
            ("positions_conditional", cond, "Positions open in a window with at least one open (main definition), "
             "test years pooled",
             "tab:pos_cond", "Distribution over the windows with at least one position open.")):
        df = pd.DataFrame(rws).set_index(["Arm", "Year"])
        doc.csv(df, nm)                                # the file keeps the rows by year
        df = df.xs("All test years", level="Year")     # the report: one row an arm, the test years pooled
        df.index.name = ""
        fmt = {c: ((lambda v: v if isinstance(v, str) else f"{v:,.0f}") if "days" in c.lower()
                   else (lambda v: TB.num(v, 1))) for c in df.columns}
        doc.add(TB.frame(df, cap, lab, fmt=fmt, note=note, size=r"\footnotesize"))
    df = pd.DataFrame(alt).set_index(["Arm", "Definition"])
    doc.csv(df, "positions_definitions")
    df.index = [f"{a}: {d}" for a, d in df.index]
    df.index.name = ""
    doc.add(TB.frame(df, "Positions open under three definitions, test years pooled", "tab:pos_defs",
                     fmt={"Days $\\geq$1 a year": lambda v: f"{v:.1f}"},
                     note="Conditional statistics (P10, P50, P90, mean) over the windows with at least one position "
                          "open under that definition (for the effective number: the windows whose gross size is at "
                          "least 1\\% of capital). Days: trading days a year with at least one position open.",
                     size=r"\scriptsize", align="p{4.6cm}" + "r" * 8, colsep=4))
    doc.add(r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../figures/positions_hist.pdf}"
            r"\caption{Positions open in a traded window (main definition), test years pooled.}\end{figure}")


def exposure_section(doc: Doc, win: pd.DataFrame, ytab: pd.DataFrame, test: list[int]) -> None:
    doc.add(r"\subsection{Exposure and the VTI hedge}")
    caps = ytab.set_index(["arm", "year"]).cap_max
    rows = []
    for a in P.ARMS:
        for y in sorted(win.year.unique()) + ["all"]:
            g = win[(win.arm == a.name) & (win.year.isin(test) if y == "all" else win.year == y)]
            c = caps.loc[a.name].reindex(g.year).to_numpy()
            x, h = g.gross.to_numpy() / c, np.abs(g.net.to_numpy()) / c
            d = TB.describe(x)
            rows.append({"": f"{a.name} {ylab(y) if y != 'all' else 'All test years'}", "Mean": d["mean"],
                         "P10": d["P10"], "P50": d["P50"], "P90": d["P90"], "Max": d["max"],
                         "P99 / max": np.percentile(g.gross, 99) / g.gross.max() if y != "all" else np.nan,
                         "Hedge mean": h.mean(), "Hedge P90": np.percentile(h, 90)})
    df = pd.DataFrame(rows).set_index("")
    doc.csv(df, "exposure")                            # the file keeps the rows by year
    df = df[df.index.str.endswith("All test years")].drop(columns="P99 / max")
    df.index = [i[:-len(" All test years")] for i in df.index]
    df.index.name = ""
    doc.add(TB.frame(df, "Gross stock exposure and the VTI hedge, as shares of capital, a window, test years pooled",
                     "tab:exposure", fmt={c: (lambda v: TB.num(v, 3)) for c in df.columns},
                     note="Gross exposure: $\\sum|w|$ over the window's names / capital (at most 1 by construction "
                          "of the main capital). Hedge: the VTI overlay $|\\sum w|$ / capital.",
                     size=r"\footnotesize"))
    doc.add(r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../figures/exposure_hist.pdf}"
            r"\caption{Distribution over windows of gross stock exposure and of the VTI hedge, as shares of capital "
            r"(main capital), test years pooled.}\end{figure}")


def intraday_section(doc: Doc, win: pd.DataFrame, ytab: pd.DataFrame, figdir: Path, years: list[int]) -> list[str]:
    doc.add(r"\section{Intraday returns on 16 random days a year}\label{sec:intraday}")
    doc.add(r"""For every year, 16 trading days drawn at random (numpy's default generator seeded with the year; the
same days for every arm). Each panel is one day: the cumulative return through the day's 15-minute windows, indexed to
100 at the first window's entry, with a point at each window's exit, and IWM's mid at the same instants. With the main
capital a day's strategy path moves by hundredths of a percent and would be flat next to IWM's, so \textbf{each arm's
window returns are scaled by the ratio of IWM's to the arm's standard deviation of window returns that day} (one
y-axis, no second scale); the day's actual, unscaled return is printed at the bottom right of each panel. Upper left:
$\rho$, the correlation of the arm's window returns with IWM's log return over the same windows. The strategy holds
nothing overnight and between a window's exit and the next entry (11 seconds); within a day window returns are summed.
""")
    caps = ytab.set_index(["arm", "year"]).cap_max
    notes = []
    for y in years:
        days = sorted(win[win.year == y].date.unique())
        pick = ID.sample_days(days, y)
        panels = [ID.panel(win[win.year == y], caps, d) for d in pick]
        f = figdir / f"intraday_{y}.pdf"
        FG.intraday_page(y, panels, f)
        bad = [p["date"] for p in panels if not np.isfinite(p["iwm"]).all()]
        if bad:
            notes.append(f"{y}: IWM unquoted at some instants on {', '.join(bad)}")
        tag = " (the validation year)" if y == P.VALIDATION_YEAR else ""
        doc.add(r"\begin{figure}[p]\centering\includegraphics[width=\linewidth,height=0.93\textheight,"
                rf"keepaspectratio]{{../figures/intraday_{y}.pdf}}\caption{{{y}{tag}: 16 random days. Strategy "
                rf"paths scaled to IWM's volatility that day (see the text).}}\end{{figure}}")
        doc.add(r"\clearpage")
    return notes


def distribution_section(doc: Doc, win: pd.DataFrame, names: pd.DataFrame, ytab: pd.DataFrame,
                         daily: pd.DataFrame, test: list[int]) -> None:
    doc.add(r"\section{Distribution of returns}\label{sec:dist}")
    doc.add(r"""Test years pooled. Returns in percent of capital (main capital). \emph{By name}: a ticker's
contribution is the profit after costs summed over all its decisions in the test years, each year's profit divided
by that year's capital -- the distribution is across the names the arm ever sized; its net return per dollar traded
is that profit over the summed $|w|$ (in bp of a dollar of size, after costs; it is noisy for names the arm hardly
used, so the table also gives it over the names that carry 99\% of the arm's gross size). \emph{By 15-minute window}:
over the windows with a decision; \emph{by day}: over all trading days (a day without a decision counts as 0);
\emph{month and quarter}: daily returns compounded within the period.""")
    caps = ytab.set_index(["arm", "year"]).cap_max
    for a in P.ARMS:
        g = win[(win.arm == a.name) & win.year.isin(test)]
        rw = g.profit / caps.loc[a.name].reindex(g.year).to_numpy()
        nm = names[(names.arm == a.name) & names.year.isin(test)].copy()
        nm["contrib"] = nm.profit / caps.loc[a.name].reindex(nm.year).to_numpy()
        by = nm.groupby("ticker").agg(contrib=("contrib", "sum"), profit=("profit", "sum"), gross=("gross", "sum"),
                                      decisions=("decisions", "sum"), years=("year", "nunique"))
        by = by[by.gross > 0]
        by["bp"] = 1e4 * by.profit / by.gross
        srt = by.sort_values("gross", ascending=False)
        core = srt[(srt.gross.cumsum() - srt.gross) < 0.99 * srt.gross.sum()]
        r = daily[a.name]
        rows = {"By name: contribution": TB.describe(100 * by.contrib),
                "By name: net bp per \\$ traded": {**TB.describe(by.bp)},
                "\\quad names with 99\\% of gross": TB.describe(core.bp),
                "By 15-minute window": TB.describe(100 * rw), "By day": TB.describe(100 * r),
                "By month": TB.describe(100 * compound(r, "M")), "By quarter": TB.describe(100 * compound(r, "Q"))}
        df = pd.DataFrame(rows).T[TB.STATS + ["n"]]
        df.columns = ["Min", "P10", "P25", "P50", "P75", "P90", "Max", "Mean", "SD", "N"]
        df.index.name = ""
        doc.csv(df, f"distribution_{a.short}")
        f4 = lambda v: TB.num(v, 4)
        doc.add(TB.frame(df, f"{a.name}: distribution of returns (\\% of capital; by-name bp rows in bp)",
                         f"tab:dist_{a.short}", fmt={**{c: f4 for c in df.columns if c != "N"},
                                                     "N": lambda v: f"{int(v):,}"},
                         note="SD: standard deviation (not standard error). Rows in \\% of capital except the two "
                              "bp rows.", size=r"\scriptsize", colsep=3))
        tb = pd.concat([by.sort_values("contrib", ascending=False).head(10).assign(side="Top"),
                        by.sort_values("contrib").head(10).assign(side="Bottom")])
        tb = pd.DataFrame({"": [f"{s} {i + 1 if s == 'Top' else i - 9}" for i, s in enumerate(tb.side)],
                           "Ticker": tb.index, "Contribution (\\%)": 100 * tb.contrib.to_numpy(),
                           "Share of gross (\\%)": 100 * tb.gross.to_numpy() / by.gross.sum(),
                           "Net bp per \\$": tb.bp.to_numpy(), "Decisions": tb.decisions.to_numpy(),
                           "Years": tb.years.to_numpy()}).set_index("")
        doc.csv(tb, f"top_bottom_names_{a.short}")
        doc.add(TB.frame(tb, f"{a.name}: the ten names that added most and least, test years", f"tab:names_{a.short}",
                         fmt={"Contribution (\\%)": lambda v: TB.num(v, 3), "Share of gross (\\%)": lambda v: TB.num(v, 3),
                              "Decisions": lambda v: f"{int(v):,}", "Years": lambda v: f"{int(v)}"},
                         note="Names are tickers; a ticker can change hands between firms across years. Contribution: "
                              "summed profit / capital over the test years. Share of gross: the name's share of all "
                              "$|w|$ the arm put on.", size=r"\scriptsize"))


def series_section(doc: Doc, daily: pd.DataFrame, etf: pd.DataFrame, F: pd.DataFrame, test: list[int],
                   zero_days: dict) -> None:
    doc.add(r"\section{Daily returns since inception}\label{sec:series}")
    doc.add(r"""The daily return series of each arm: a day's return is the sum of its windows' profits over capital;
days are all trading days of the CRSP calendar, and a day on which the arm holds no position counts as 0 (days
without any decision: """ + "; ".join(f"{y}: {n}" for y, n in zero_days.items()) + r""").
Across days returns compound. The index funds' returns are CRSP daily total returns (dividends included).""")
    doc.add(r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../figures/cumulative.pdf}"
            rf"\caption{{Growth of \$1 since {daily.index[0]:%d %B %Y}, test years only (main capital), with the "
            r"index funds' total returns. Years missing from the build leave a gap.}\end{figure}")
    doc.add(r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../figures/by_year.pdf}"
            r"\caption{Cumulative return within each year (\%), the arms (main capital) and the index funds."
            + (" 2014 is the validation year." if P.VALIDATION_YEAR in set(daily.index.year) else "")
            + r"}\end{figure}")


def annual_table(doc: Doc, daily_all: pd.DataFrame, etf: pd.DataFrame, F: pd.DataFrame, test: list[int]) -> None:
    rows = []
    for y in sorted(daily_all.index.year.unique()):
        d = daily_all[daily_all.index.year == y]
        e = etf.reindex(d.index)
        row = {"Year": ylab(y)}
        for a in P.ARMS:
            row[f"{a.short.upper()} return"] = 100 * ((1 + d[a.name]).prod() - 1)
            row[f"{a.short.upper()} Sharpe"] = P.sharpe(d[a.name])
        for t in FC.ETFS:
            row[t] = 100 * ((1 + e[t]).prod() - 1)
        row["T-bill"] = 100 * ((1 + F.RF.reindex(d.index)).prod() - 1)
        rows.append(row)
    d = daily_all[daily_all.index.year.isin(test)]
    row = {"Year": "Test years, a year"}
    for a in P.ARMS:
        row[f"{a.short.upper()} return"] = 100 * ((1 + d[a.name]).prod() ** (252 / len(d)) - 1)
        row[f"{a.short.upper()} Sharpe"] = P.sharpe(d[a.name])
    for t in FC.ETFS:
        row[t] = 100 * ((1 + etf[t].reindex(d.index)).prod() ** (252 / len(d)) - 1)
    row["T-bill"] = 100 * ((1 + F.RF.reindex(d.index)).prod() ** (252 / len(d)) - 1)
    rows.append(row)
    df = pd.DataFrame(rows).set_index("Year")
    doc.csv(df, "annual_returns")
    doc.add(TB.frame(df, "Returns by year (\\%, compounded) and annualised Sharpe ratios of daily returns",
                     "tab:annual", note="WM: World Model; FR: Frozen Return; SUP: Supervised (Sharpe) (main capital). Sharpe: mean / sd of daily "
                     "returns $\\times\\sqrt{252}$, without the risk-free rate. Last row: annualised geometric mean "
                     "over the test years. " + VAL_NOTE, size=r"\scriptsize", colsep=2.5))


def regression_section(doc: Doc, daily: pd.DataFrame, daily_all: pd.DataFrame, F: pd.DataFrame,
                       etf: pd.DataFrame, test: list[int]) -> dict:
    doc.add(r"\section{Fama-French regressions}\label{sec:ff}")
    rf_mean = F.RF.reindex(daily.index).mean()
    rf_y = F.RF.reindex(daily.index).groupby(daily.index.year).sum()
    high_rf = ", ".join(f"{y}: {100 * v:.1f}\\%" for y, v in rf_y.items() if v > 0.01) or "none in this build"
    doc.add(rf"""Daily OLS of the arm's excess return on the factors, $r_t - r_{{f,t}} = \alpha + \beta' F_t +
\varepsilon_t$, with Newey-West standard errors (5 lags). Factor sets: FF1 market (Mkt-RF); FF3 + size (SMB) and
value (HML); FF4 = FF3 + momentum (MOM); FF5 = market, size, value, profitability (RMW), investment (CMA); FF6 = FF5
+ momentum. FF1, FF3 and FF4 take SMB and HML from Ken French's three-factor file, FF5 and FF6 from the five-factor
file (their SMB is built from different sorts). Coefficient rows: $\alpha$ first, then each factor where it first
appears in that order. $\alpha$ is in percent a day, with its annualised value ($\times 252$) beneath.

\paragraph{{The risk-free rate: two readings.}} The main tables follow the specification literally: $r_t$ = trading
profit / capital, and the left-hand side is $r_t - r_{{f,t}}$. That treats the capital as earning nothing but the
trading profit. But every trade is a zero-investment position (long or short the stock, the opposite in VTI): the
capital is not spent on it and could sit in T-bills, in which case $r_t = r_{{f,t}}$ + profit / capital and the
excess return is profit / capital itself. The second reading is reported in a clearly labelled table of its own
(Section~\ref{{sec:tbill}}). The two alphas differ by about the mean daily risk-free
rate, here {100 * rf_mean:.4f}\% a day ({25200 * rf_mean:.2f}\% a year) over the test years; with the main capital
the strategy earns some {100 * daily.mean().mean():.3f}\% a day, so the choice matters in the years of high rates
({high_rf}). The risk-free rate is the one-month T-bill rate of Ken French's monthly file spread over each
month's trading days (Appendix~\ref{{app:checks}}: the daily file rounds it to 0.01\% a day).""")
    out = {}
    for a in P.ARMS:
        r = daily[a.name]
        full = RG.fit_all(r, F, "literal")
        tb = RG.fit_all(r, F, "tbill")
        out[a.name] = {"literal": full, "tbill": tb}
        _csv_fits(doc, full, f"ff_full_{a.short}")
        _csv_fits(doc, tb, f"ff_full_tbill_{a.short}")
        yrs = span(test)
        doc.add(TB.stargazer(full, f"{a.name}: Fama-French regressions, test years {yrs} (dependent variable "
                                   f"$r_t - r_{{f,t}}$, $r_t$ = profit / capital)", f"tab:ff_full_{a.short}"))
    doc.add(r"\subsection{Second reading: the capital sits in T-bills}\label{sec:tbill}")
    for a in P.ARMS:
        doc.add(TB.stargazer(out[a.name]["tbill"], f"{a.name}, \\textbf{{capital in T-bills}}: dependent variable "
                                                   f"profit / capital ($= r_t - r_{{f,t}}$ with $r_t = r_{{f,t}}$ + "
                                                   f"profit / capital)", f"tab:ff_tbill_{a.short}"))
    doc.add(r"""The same regressions year by year are in Appendix~\ref{app:byyear}: a summary table per arm and
factor set (a row a year), then each year's full table.""")
    out["byyear"] = {a.name: RG.by_year(daily_all[a.name], F, "literal") for a in P.ARMS}
    return out


def byyear_appendix(doc: Doc, byyear: dict, ytab: pd.DataFrame, heads: pd.DataFrame, daily_max: pd.DataFrame,
                    monthly: dict) -> None:
    """Everything that is by year or by single model: outside the main body, which has one portfolio an arm."""
    doc.add(r"\section{By year, by month and by single model}\label{app:byyear}")
    doc.add(r"""The main body has one portfolio per arm over the test years. Here: the Fama-French regressions year by
year (the literal reading) -- first the summary tables, a row a year with the standard errors beneath the estimates,
then one full table per arm and year --, the monthly returns month by month, and the single models' Sharpe
ratios beside their arm's. 2014 is the
validation year.""")
    doc.add(r"\subsection{Regressions: summary by year}")
    for a in P.ARMS:
        for fs in FC.FACTOR_SETS:
            doc.add(TB.year_summary(byyear[a.name], fs, f"{a.name}: {fs} by year", f"tab:sum_{fs}_{a.short}",
                                    mark={P.VALIDATION_YEAR: VAL}, note=VAL_NOTE))
            rows = {y: pd.concat([f[fs].params.add_prefix("b_"), f[fs].se.add_prefix("se_")])
                    for y, f in byyear[a.name].items()}
            doc.csv(pd.DataFrame(rows).T, f"ff_summary_{fs}_{a.short}")
        doc.add(r"\clearpage")
    doc.add(r"\subsection{Regressions: each year}")
    for a in P.ARMS:
        for y, fits in byyear[a.name].items():
            _csv_fits(doc, fits, f"ff_{y}_{a.short}")
            tag = " (validation year)" if y == P.VALIDATION_YEAR else ""
            doc.add(TB.stargazer(fits, f"{a.name}: Fama-French regressions, {y}{tag}", f"tab:ff_{y}_{a.short}"))
        doc.add(r"\clearpage")
    monthly_tables(doc, monthly)
    heads_table(doc, ytab, heads, daily_max)


def _csv_fits(doc: Doc, fits: dict, name: str) -> None:
    rows = {}
    for fs, f in fits.items():
        rows[fs] = pd.concat([f.params.add_prefix("b_"), f.se.add_prefix("se_"),
                              pd.Series({"n": f.n, "r2": f.r2, "r2_adj": f.r2_adj})])
    doc.csv(pd.DataFrame(rows).T, name)


def monthly_section(doc: Doc, daily_all: pd.DataFrame, F: pd.DataFrame, etf: pd.DataFrame, regs: dict,
                    test: list[int]) -> dict:
    """The section: a summary of the test months and the raw return as a year x month grid, per arm. Returns each
    arm's month-by-month table of all eight versions (percent) for the appendix (``monthly_tables``)."""
    doc.add(r"\section{Monthly returns}\label{sec:monthly}")
    doc.add(r"""Daily returns compounded within the month, in percent, in eight versions. \emph{Raw}: the arm's
return. \emph{minus IWM}: long the strategy and short IWM, the daily differences (strategy minus IWM's total return)
compounded. \emph{FF1} ... \emph{FF6}: the month's compounded daily $r_t - r_{f,t} - \hat\beta' F_t$, $\hat\beta$
from the full-sample (test years) regression of that set (the literal reading; the alpha is not subtracted, so these
versions are the alpha plus the residual). Table~\ref{tab:monthly_summary} summarises the test months of each
version; the tables after it give the raw return month by month, a row a year. The complete month-by-month tables of
all eight versions, with the returns below $-5\%$ in bold, are in Appendix~\ref{app:monthly}.""")
    full, stats = {}, []
    for a in P.ARMS:
        r = daily_all[a.name]
        cols = {"Raw": compound(r, "M"), "minus IWM": compound(r - etf.IWM.reindex(r.index), "M")}
        for fs in FC.FACTOR_SETS:
            cols[fs] = compound(RG.fitted_alpha_path(r, F, regs[a.name]["literal"][fs], fs), "M")
        df = 100 * pd.DataFrame(cols)
        full[a.name] = df
        t = df[df.index.year.isin(test)]
        for i, c in enumerate(t.columns):
            x = t[c]
            stats.append({"": a.name if i == 0 else "", "Version": c, "Mean": x.mean(), "SD": x.std(ddof=1),
                          "Worst": x.min(), "P10": x.quantile(0.1), "Median": x.median(), "P90": x.quantile(0.9),
                          "Best": x.max(), "Months $<-5\\%$": int((x < -5).sum()),
                          "Months $>0$ (\\%)": 100 * (x > 0).mean()})
    n_months = int(full[P.ARMS[0].name].index.year.isin(test).sum())
    st = pd.DataFrame(stats).set_index("")
    arms = [a.name for a in P.ARMS for _ in range(len(stats) // len(P.ARMS))]
    doc.csv(pd.DataFrame(stats).drop(columns="").assign(Arm=arms).set_index(["Arm", "Version"]), "monthly_summary")
    doc.add(TB.frame(st, f"Monthly returns (\\%): the {n_months} months of the test years, by arm and version",
                     "tab:monthly_summary",
                     fmt={"Months $<-5\\%$": lambda v: f"{int(v)}", "Months $>0$ (\\%)": lambda v: TB.num(v, 1)},
                     note="Main capital. SD: standard deviation over months. minus IWM is the strategy less a long "
                          "position in IWM, so its bad months are IWM's good ones.", size=r"\footnotesize",
                     align="ll" + "r" * (st.shape[1] - 1)))
    mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for a in P.ARMS:
        raw = full[a.name]["Raw"]
        g = raw.groupby([raw.index.year, raw.index.month]).first().unstack()
        g.columns = [mon[m - 1] for m in g.columns]
        g["Year"] = 100 * compound(daily_all[a.name], "Y").to_numpy()
        below = g < -5
        below["Year"] = False
        g.index = [ylab(y) for y in g.index]
        g.index.name = ""
        doc.csv(g, f"monthly_grid_{a.short}")
        doc.add(TB.frame(g, f"{a.name}: raw monthly return (\\%), a row a year", f"tab:monthly_grid_{a.short}",
                         bold=below, size=r"\scriptsize", colsep=4,
                         note="Main capital. Year: the year's daily returns compounded. Bold: a month below $-5\\%$. "
                              + (VAL_NOTE if P.VALIDATION_YEAR in set(raw.index.year) else "")))
    return full


def monthly_tables(doc: Doc, full: dict) -> None:
    """The appendix's month-by-month tables: a row a month, the eight versions as columns, per arm."""
    doc.add(r"\subsection{Monthly returns, month by month}\label{app:monthly}")
    doc.add(r"""A row a month, per arm; the columns are the eight versions of Section~\ref{sec:monthly}. Returns
below $-5\%$ are in bold.""")
    for a in P.ARMS:
        df = full[a.name].copy()
        has_val = P.VALIDATION_YEAR in set(df.index.year)
        df.index = [f"{p}" + (VAL if p.year == P.VALIDATION_YEAR else "") for p in df.index]
        df.index.name = "Month"
        doc.csv(df, f"monthly_{a.short}")
        below = df < -5
        nb = int(below.to_numpy().sum())
        per = ", ".join(f"{c} {int(below[c].sum())}" for c in df.columns)
        doc.add(TB.frame(df, f"{a.name}: monthly returns (\\%). {nb} cell{'s' if nb != 1 else ''} below $-5\\%$ "
                             f"({per}).", f"tab:monthly_{a.short}",
                         fmt={c: (lambda v: TB.num(v, 3)) for c in df.columns}, long=True, bold=below,
                         size=r"\scriptsize",
                         note="Main capital. Bold: below $-5\\%$. Betas from the test years' regressions. "
                              + (VAL_NOTE if has_val else "")))
        doc.add(r"\clearpage")


def robustness_section(doc: Doc, win, ytab, heads, daily_by_base: dict, F: pd.DataFrame, test: list[int]) -> None:
    doc.add(r"\section{Robustness}\label{sec:robust}")
    doc.add(r"""\paragraph{Capital.} Every return above divides profits by a capital chosen after the fact: per arm and
year, the largest gross stock exposure of any one window. Within one year it is a pure scale: it changes no
Sharpe ratio or correlation of that year, but it sets the level of every return, of the alphas and of the $-5\%$
rule. Two things are not exactly scale-free. Pooled over years, each year has its own capital, so the choice of base
re-weights the years in every pooled Sharpe ratio, alpha and $t$-statistic and in the compounded series. And in the
literal reading the risk-free rate is subtracted from profit / capital, so its alpha and $t$ move a little with the
capital (the table's $t$ column). The main base is set by one extreme window a year, known only after the year. The table below repeats the headline
numbers with two other bases: the 99th percentile of window gross exposure (gross exposure then exceeds capital in 1\%
of windows), and each year's profits scaled to 10\% annualised volatility of daily returns.""")
    rows = []
    for base, desc in BASES.items():
        dl = daily_by_base[base]
        d = dl[dl.index.year.isin(test)]
        caps = P.capital_of(ytab, win, base)
        for a in P.ARMS:
            r = d[a.name]
            m = compound(r, "M")
            lit = RG.fit_all(r, F, "literal")["FF6"]
            tbl = RG.fit_all(r, F, "tbill")["FF6"]
            g = win[(win.arm == a.name) & win.year.isin(test)]
            ge = (g.gross / caps.loc[a.name].reindex(g.year).to_numpy()).mean()
            rows.append({"Capital": base, "Arm": a.name, "Return": 25200 * r.mean(),
                         "Vol": 100 * r.std(ddof=1) * np.sqrt(252), "Sharpe": P.sharpe(r),
                         "Worst month": 100 * m.min(), "Months $<-5\\%$": int((m < -0.05).sum()),
                         "$\\alpha$ literal": 25200 * lit.params["alpha"], "$t$": lit.t["alpha"],
                         "$\\alpha$ T-bill": 25200 * tbl.params["alpha"], "$t$ ": tbl.t["alpha"],
                         "Gross / capital": ge})
    df = pd.DataFrame(rows).set_index(["Capital", "Arm"])
    doc.csv(df, "capital_sensitivity")
    df.index = [f"{c}: {a}" for c, a in df.index]
    df.index.name = ""
    doc.add(TB.frame(df, "Sensitivity to the capital base, test years", "tab:capital",
                     fmt={"Months $<-5\\%$": lambda v: f"{int(v)}"},
                     note="max: main capital (the year's largest window gross exposure); p99: its 99th percentile; "
                          "vol10: profits scaled to 10\\% annualised volatility each year. Return: mean daily return "
                          "$\\times 252$, \\% a year; Vol: sd of daily returns $\\times\\sqrt{252}$, \\% a year; "
                          "worst month in \\%. $\\alpha$: FF6 alpha in \\% a year ($\\times 252$) with its Newey-West "
                          "$t$ (5 lags); literal: $r_t - r_{f,t}$; T-bill: capital in T-bills. Gross / capital: mean "
                          "window gross stock exposure over capital.", size=r"\scriptsize", colsep=3.5))


def heads_table(doc: Doc, ytab: pd.DataFrame, heads: pd.DataFrame, daily_max: pd.DataFrame) -> None:
    doc.add(r"""\subsection{Single models against the arm's portfolio}
The paper reports each policy head's (each supervised
model's) 15-minute Sharpe ratio and averages them over heads; the arm portfolio here is the equal-weighted ensemble of
the arm's heads -- nine for World Model and Frozen Return, the three seeds' models for Supervised (Sharpe) -- each
normalised by its mean gross size per window, whose Sharpe ratio is not that average: averaging imperfectly
correlated heads diversifies. Both, by year:""")
    rows = []                                          # a row a year and arm (three arms side by side are too wide)
    for y in sorted(ytab.year.unique()):
        for a in P.ARMS:
            h = heads[(heads.arm == a.name) & (heads.year == y)]
            e = ytab[(ytab.arm == a.name) & (ytab.year == y)].iloc[0]
            rows.append({"Year": ylab(y), "Arm": a.short.upper(), "Heads": len(h), "Mean": h.sharpe_win_part.mean(),
                         "Min": h.sharpe_win_part.min(), "Max": h.sharpe_win_part.max(),
                         "\\% traded": 100 * h.traded_part.mean(), "Ens.": e.sharpe_win,
                         "Ens. daily": P.sharpe(daily_max.loc[str(y), a.name])})
    df = pd.DataFrame(rows).set_index(["Year", "Arm"])
    doc.csv(df, "heads_vs_ensemble")
    df.index = [f"{y} {a}" for y, a in df.index]
    df.index.name = "Year, arm"
    doc.add(TB.frame(df, "Single heads' 15-minute Sharpe ratios and the ensemble's, by year", "tab:heads",
                     note="WM: World Model, FR: Frozen Return, SUP: Supervised (Sharpe). Mean, min, max: of the "
                          "arm's heads' 15-minute Sharpe ratios (nine policy heads for WM and FR; three models, one "
                          "a seed, for SUP) (a window's summed profit, annualised by $\\sqrt{252 \\times \\text{windows a day}}$), as "
                          "graded in the paper. \\% traded: the share of decisions on which a head holds a position, mean over the "
                          "heads. Ens.: the same Sharpe ratio for the arm portfolio; Ens. daily: the Sharpe ratio of "
                          "the portfolio's daily returns ($\\times\\sqrt{252}$). " + VAL_NOTE, size=r"\scriptsize",
                     fmt={"Heads": lambda v: f"{int(v)}", "\\% traded": lambda v: f"{v:.3f}"}, long=True))


# ----------------------------------------------------------------------------------------------- the document


PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{booktabs,longtable,graphicx,caption,float,pdflscape,amsmath,xcolor}
\usepackage{listings}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf}
\lstset{basicstyle=\ttfamily\scriptsize,breaklines=true,columns=fullflexible,keepspaces=true,
  frame=single,rulecolor=\color{black!30},showstringspaces=false,upquote=true,
  literate={–}{{--}}1 {—}{{---}}1 {’}{{'}}1 {‘}{{`}}1 {“}{{``}}1 {”}{{''}}1 {×}{{$\times$}}1 {≥}{{$\geq$}}1
  {≤}{{$\leq$}}1 {…}{{...}}1 {−}{{-}}1 {β}{{$\beta$}}1 {α}{{$\alpha$}}1 {ρ}{{$\rho$}}1 {é}{{\'e}}1}
\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}
\begin{document}
"""


def summary_page(doc: Doc, daily: pd.DataFrame, regs: dict, win: pd.DataFrame, ytab: pd.DataFrame, test: list[int],
                 years: list[int], F: pd.DataFrame, heads: pd.DataFrame | None = None) -> None:
    yrs = span(test)
    missing = [y for y in range(2015, 2025) if y not in test]
    doc.add(r"\begin{center}{\LARGE Portfolio analysis of the models' trades}\\[4pt]"
            rf"{{\large World Model, Frozen Return and Supervised (Sharpe), measured transaction costs}}\\[4pt]"
            + (rf"{{\large\bfseries {P.SUBSETS[P.SUBSET]}}}\\[4pt]" if P.SUBSET else "") +
            rf"{{\small Built {dt.date.today():%d %B %Y} from the positions on disk; test years in this build: "
            rf"{', '.join(map(str, test))}" + (f"; validation year 2014 shown by year" if P.VALIDATION_YEAR in years
                                               else "") + r"}\end{center}")
    if missing:
        doc.add(r"\begin{center}\fcolorbox{red}{white}{\parbox{0.9\linewidth}{\small \textbf{Incomplete build.} "
                rf"Test years not yet in the positions: {', '.join(map(str, missing))}. Every full-sample number "
                r"below covers the years listed above only.}}\end{center}")
    if P.SUBSET:
        doc.add(subset_box(ytab, test))
    if heads is not None:
        # an arm whose positions do not regrade to the trainer's Sharpe ratios is flagged, with the gap by year
        gap = (heads.sharpe_win - heads.sharpe_win_trainer).abs().groupby([heads.arm, heads.year]).max()
        for arm in gap[gap > INTERIM_GAP].index.get_level_values(0).unique():
            g = gap[arm]
            by = ", ".join(f"{y}: {v:.2f}" for y, v in g.items())
            doc.add(r"\begin{center}\fcolorbox{red}{white}{\parbox{0.9\linewidth}{\small \textbf{Interim arm: "
                    rf"{arm}.}} Its positions are the reported models run again on this machine, and their "
                    r"15-minute Sharpe ratios are not the trainer's: the largest gap of any head, by year, is "
                    rf"{by} (Table~\ref{{tab:check_sharpe}}).}}\end{{center}}")
    doc.add(r"""\section*{Summary}
\textbf{What is analysed.} The trades of the paper's three arms at the measured transaction cost, on the test year
each model was graded on (walk-forward: models trained on the five calendar years before). A \emph{decision} is one
stock in one 15-minute window of a day: in 10 seconds after the window opens, out at its last second, the stock bought
(or sold) and the same dollars of VTI sold (or bought), paying the measured share of the quoted spread on the way in
and out. Nothing is carried from one window to the next. \emph{World Model} and \emph{Frozen Return} are nine policy
heads each (three first-stage seeds $\times$ three head seeds); \emph{Supervised (Sharpe)} is three seeds of a
transformer that reads the same view latents and sizes every 15-minute window itself, trained end to end on the same
Sharpe-ratio loss (no separate policy head). Every model of every arm sizes the same decisions (all stock-days of the
test year, every 15-minute window from the fourth of the day on).

\textbf{The minimum position.} A model puts a size on every decision, most of them tiny. As in the paper, a size
smaller than the model's own root-mean-square size on its training years is no trade: it is set to zero before
anything here is computed (Section~\ref{sec:methods}). A model's \emph{share traded} is the share of decisions on
which it holds a position.

\textbf{One portfolio per arm.} Every test year has its own models (trained on the five years before it). Within a
year all of an arm's models are averaged into one portfolio (equal weights, after each model's scale is normalised),
and the ten years' portfolios are joined into one series, 2015--2024. Every table and figure of the main body is
about these three portfolios; results by year and by single model are in Appendix~\ref{app:byyear}.

\textbf{Conventions} (Section~\ref{sec:methods}; each a choice): capital = per arm and year the largest gross stock
exposure of any window (sensitivity: Table~\ref{tab:capital}); a window's return = profit / capital, a day's = the sum
of its windows', compounded across days; risk-free: the specification's $r_t - r_{f,t}$ in the main tables, and the
capital-in-T-bills reading beside it; a position is open if it is among the names that carry 99\% of a traded
window's gross size.""")
    rows = []
    for a in P.ARMS:
        r = daily[a.name]
        lit, tb = regs[a.name]["literal"]["FF6"], regs[a.name]["tbill"]["FF6"]
        g = win[(win.arm == a.name) & win.year.isin(test)]
        rows.append({"": a.name, "Sharpe (daily, a year)": f"{P.sharpe(r):.2f}",
                     "Return / vol (\\% a year)": f"{25200 * r.mean():.2f} / {100 * r.std(ddof=1) * np.sqrt(252):.2f}",
                     "FF6 $\\alpha$, \\% a yr ($t$)": f"{25200 * lit.params['alpha']:.2f} ({lit.t['alpha']:.1f})",
                     "FF6 $\\alpha$ T-bill ($t$)": f"{25200 * tb.params['alpha']:.2f} ({tb.t['alpha']:.1f})",
                     "Positions open (mean)": f"{g.open.mean():.1f}",
                     "Worst month (\\%)": f"{100 * compound(r, 'M').min():.2f}"})
    df = pd.DataFrame(rows).set_index("").T
    df.index.name = ""
    doc.csv(df, "summary")
    doc.add(TB.frame(df, f"The numbers first, test years {yrs} (main capital)", "tab:summary",
                     note="Sharpe: annualised mean / sd of daily returns (no risk-free rate subtracted). Return: mean "
                          "daily return $\\times 252$; vol: sd $\\times\\sqrt{252}$. FF6 $\\alpha$: six-factor alpha, "
                          "\\% a year, Newey-West $t$ (5 lags); literal: $r_t-r_{f,t}$; T-bill: capital in T-bills. "
                          "Positions open: mean over 15-minute windows (main definition).", size=r"\small",
                     align="l" + "c" * len(P.ARMS)))
    doc.add(r"""\textbf{Reading the levels.} The capital is a scale chosen after the fact, one per arm and year. Within a
year it changes no Sharpe ratio or correlation, but it sets every return, alpha and the $-5\%$ monthly rule, and
pooled over years it weights the years (Section~\ref{sec:robust}). With the
main capital the gross stock exposure averages well under capital (Table~\ref{tab:exposure}): the sizes are spread
unevenly over windows, and the largest window sets the base.""")
    doc.add(r"\clearpage\tableofcontents\clearpage")


def methods_section(doc: Doc, years: list[int], test: list[int], ytab: pd.DataFrame, F: pd.DataFrame,
                    cal_note: str) -> None:
    dl = F.attrs["download"]
    dd = sorted({v["downloaded"] for v in dl.values()})
    doc.add(r"\section{Data and methods}\label{sec:methods}")
    if P.SUBSET:
        doc.add(rf"\paragraph{{The subset: {P.SUBSETS[P.SUBSET].lower()}.}} " + SUBSET_TEX[P.SUBSET] + r""" The arm's
size on every decision is built as paragraph 1 below describes, from the models' full positions (each model's scale
normalised on its full positions), and is then set to zero outside the subset; in the single-model table of
Appendix~\ref{app:byyear} each model's own sizes are cut the same way. The parts therefore add up to the main
report's portfolio in dollars. Everything after that -- capital (the largest window gross exposure of what is kept),
positions open, returns, regressions -- is computed on what is kept, exactly as in the main report."""
                + (r""" The liquidity measures come from the one-minute trade bars of the consolidated tape (dollars
traded = the sum over the regular session's bars of volume $\times$ the bar's close; a stock that did not trade on a
day counts as zero for that day), the market value from CRSP by the stock's permno. A stock-day without a value fails
the condition.""" if P.UNIVERSE == "liquid" else r""" The liquidity measures come from the one-minute trade bars of
the consolidated tape (dollars traded = the sum over the regular session's bars of volume $\times$ the bar's close; a
stock that did not trade on a day counts as zero for that day).""" if P.UNIVERSE else ""))
    doc.add(rf"""\paragraph{{Positions.}} For every test year, every decision with the size each of the eighteen
policy heads (World Model, Frozen Return) and each of the three Supervised (Sharpe) models gives it
(\texttt{{scripts/v2/dump\_positions.py}}; years in this build: {', '.join(map(str, years))}). The supervised
models' sizes are their own forward pass over the test year, run as their trainer evaluates them and placed on the same
decisions (checked: the same stocks and windows every day, the same tradable flags, returns and costs).

\paragraph{{The minimum position.}} A model puts a size on every decision: the gate that closes a trade has a floor,
so the decisions a model does not mean to trade still carry a tiny size that pays the spread. A size is a position
only if it is at least the model's usual one: $|w| \geq R$, with $R$ the root mean square of the model's sizes on
its own training years (known before the test year, in the model's own units; read from the trainer's in-sample grade
in the model's result file). Every smaller size is set to zero before anything else is done. The multiple of $R$
(1) was chosen on the validation year 2014 and is the same for every arm, year and sample; it is the paper's rule
(\texttt{{scripts/v2/min\_position.py}}). The share of a model's decisions that hold a position is its share
traded (Table~\ref{{tab:heads}}). \texttt{{FIN\_MINPOS=0}} builds this report from every size as stored.

A size $w$ is dollars in the stock ($w<0$: sold short) with $-w$ dollars of VTI against it. A decision's profit
after costs, in dollars, is
\[ \text{{profit}} = w \cdot \frac{{\text{{ret}}}}{{10^4}} - |w| \cdot \frac{{\text{{cost}}}}{{10^4}}, \]
ret being the stock's log mid-quote return over the round trip minus VTI's over the same seconds (bp), and cost the
round trip's charged cost (the quoted half-spread in and out, times the stock-day's measured share of the spread
paid). Log returns are used as simple returns; over 15 minutes the difference is immaterial. Window $v$ of a day
starts at 09:30:00 + $900v$ + shift seconds (one shift a day, 1--899 s, the same for every stock); the trade is in
10 s after the start and out at the window's last second (Appendix~\ref{{app:checks}} checks this against the 1 Hz
prices).

\paragraph{{1. The arm's portfolio.}} A head's overall scale is arbitrary (its training loss, a Sharpe ratio, does not
see it) and differs between heads and years. Each head's positions are divided by its mean gross size per window over
the year (the sum of $|w|$ in a window, averaged over the year's windows), and the arm's size on a decision is the
average over its heads: nine for World Model and Frozen Return, three for Supervised (Sharpe), whose every seed is one
model that sizes the trades itself and counts as one head. A head that holds no position in a year is left out of
that year's average. Each test year has its own models; the years' portfolios are
joined into one series per arm. Table~\ref{{tab:heads}} (Appendix~\ref{{app:byyear}}) gives the single heads'
Sharpe ratios beside the ensemble's.

\paragraph{{2. Capital.}} The sizes have no capital base. Main convention: per arm and year, capital = the year's
largest gross stock exposure in any one window, so gross exposure never exceeds 1$\times$ capital; the VTI hedge is an
overlay of $|\sum w|$ / capital (Table~\ref{{tab:exposure}}). This scale is chosen after the fact (one extreme
window a year): within a year it changes no Sharpe ratio or correlation, but it sets the level of every return, alpha
and the $-5\%$ rule, and pooled over years it weights the years (Section~\ref{{sec:robust}}).
Table~\ref{{tab:capital}} repeats the headline numbers with capital at the 99th percentile of window gross exposure,
and with each year scaled to 10\% annualised volatility. A window's return = its profit / capital; a day's = the sum
of its windows' (no compounding within the day); across days returns compound.

\paragraph{{3. Risk-free rate.}} The regressions' left-hand side is $r_t - r_{{f,t}}$ with $r_t$ = profit / capital
(the specification as written), and a second version takes the capital to sit in T-bills ($r_t = r_{{f,t}}$ + profit /
capital, so the excess return is profit / capital); Section~\ref{{sec:ff}} explains why both are shown.
$r_{{f,t}}$ is the one-month T-bill rate of Ken French's monthly factor file, as the simple daily rate that compounds to
the month's rate over its trading days (his daily file's own construction, which prints it rounded to 0.01\% a day).

\paragraph{{4. Positions open.}} An arm's sizes are the average of its models' positions and differ by orders of
magnitude; Section~\ref{{sec:positions}} defines a position as open when it
is among the fewest names carrying 99\% of a window's gross size, in a window whose gross size is at least 1\% of
capital, and gives two other definitions beside it. Longs and shorts are counted apart.

\paragraph{{5. Regressions.}} Daily OLS, Newey-West standard errors with 5 lags (Bartlett weights, small-sample factor
$n/(n-k)$); $\alpha$ in \% a day with its annualised value ($\times 252$) beneath; $N$, $R^2$, adjusted $R^2$.

\paragraph{{6. Monthly table.}} Daily returns compounded within the month; minus IWM: daily differences compounded;
FF columns: the month's compounded daily $r_t - r_{{f,t}} - \hat\beta' F_t$ with $\hat\beta$ from the test years'
regression.

\paragraph{{7. Days.}} {cal_note}

\paragraph{{Outside data.}} Index funds (VTI, SPY, IWM, QQQ): CRSP daily total returns (one permno a day each,
checked). Fama-French factors: Ken French's data library (daily three-factor, five-factor 2x3 and momentum files,
monthly three-factor file for the T-bill rate), downloaded {', '.join(dd)}; percent in the files, decimal here; the
library's daily files run to {F.index.max():%d %B %Y}, which covers the sample. IWM intraday: the 1 Hz mid
from the raw Polygon 1 Hz snapshots, densified as the day store densifies a ticker (seconds from 09:30:00 New York
time; Appendix~\ref{{app:checks}} checks its clock against VTI's).

\paragraph{{Years.}} 2014 is the validation year (every setting of the paper was chosen on it); the test years
2015--2024 are the main sample. 2014 appears in by-year tables and panels only, marked $^\dagger$.""")


def checks_appendix(doc: Doc, heads: pd.DataFrame, timing, crsp: list[dict], rf: pd.DataFrame, cal: dict,
                    iwm_notes: list[str], mc: pd.DataFrame) -> None:
    doc.add(r"\section{Checks}\label{app:checks}")
    sc = CK.sharpe_check(heads)
    doc.csv(sc, "check_sharpe")
    sc = sc.set_index(["year", "arm"])
    sc.index = [f"{y} {a}" for y, a in sc.index]
    sc.index.name = ""
    sc.columns = ["Heads", "vs recorded", "vs stored float16", "vs trainer"]
    worst = float(sc["vs recorded"].max())
    sup = heads[heads.arm == "Supervised (Sharpe)"]
    sup_gap = (sup.sharpe_win_meta - sup.sharpe_win_trainer).abs()
    off = sup[sup_gap > 0.01]
    sup_text = "" if sup.empty else (
        rf""" The Supervised (Sharpe) models' sizes are each run's own forward pass over its test year on this machine
(as its trainer evaluates the test year: the backbone in bfloat16, TF32 matrix products, eight whole days at a time),
placed on the decisions above after checking they are the same ones (the same stocks and windows every day, the same
tradable flags, returns and costs). Before the float16 storage they reproduce the trainer's own grade to within 0.01
Sharpe in {len(sup) - len(off)} of {len(sup)} runs, at the trainer's share traded"""
        + ("." if off.empty else "; " + ", ".join(
            f"{r.year} seed {r.label[-1]} is {abs(r.sharpe_win_meta - r.sharpe_win_trainer):.3f} off"
            for r in off.itertuples())
           + r". That is arithmetic, not a different trade set: this model's grade moves by 0.08 Sharpe when TF32 is "
             r"switched off on the same GPU, and the trainer ran on another GPU model."))
    fr = heads[heads.arm == "Frozen Return"]
    fr_gap = float((fr.sharpe_win_meta - fr.sharpe_win_trainer).abs().max()) if len(fr) else float("nan")
    doc.add(rf"""\paragraph{{B.1 The grade.}} For every head, its 15-minute Sharpe ratio recomputed here from its sizes as
stored (every size, before the minimum position is applied: that is what the recorded numbers grade) -- the windows' summed profits, mean / sd (ddof 1) $\times\sqrt{{252 \times \text{{windows}} /
\text{{days}}}}$ over the windows with a decision, the definition of \texttt{{train\_sharpe\_decoder.grade}} -- against
the number recorded with the positions. The largest gap over all heads is {worst:.4f} (required: below 0.01)
against \texttt{{sharpe\_win}}, the grade of the sizes before they were stored in half precision, and below
{sc["vs stored float16"].max():.0e} against \texttt{{sharpe\_win\_stored}}, the grade of the stored sizes this report reads.
\textbf{{{'Passed' if worst < 0.01 else 'FAILED'}.}}
The World Model heads' sizes, before the float16 storage, reproduce the trainer's own grade to $10^{{-4}}$ Sharpe
(meta.json); the stored sizes read here do so to about $10^{{-3}}$ (column ``vs trainer''), the float16 rounding. The
Frozen Return heads are the ones trained on features computed in float32 (file names with an f; the earlier heads
read half-precision features, which did not reproduce from one GPU model to another): their sizes, from the features
recomputed on this machine, reproduce the trainer's grade to within {fr_gap:.4f} Sharpe at the same share traded.""" + sup_text
            + (" This check is on the models' full positions, before the subset is taken." if P.SUBSET else ""))
    doc.add(TB.frame(sc, "Largest gap between the Sharpe ratio recomputed here and the recorded one, by year and arm",
                     "tab:check_sharpe", fmt={"Heads": lambda v: f"{int(v)}", "vs recorded": lambda v: f"{v:.1e}",
                                              "vs stored float16": lambda v: f"{v:.1e}",
                                              "vs trainer": lambda v: f"{v:.3f}"},
                     size=r"\footnotesize",
                     note="vs recorded: against sharpe\\_win in meta.json; vs stored float16: against the grade of "
                          "the stored sizes (sharpe\\_win\\_stored); vs trainer: against the trainer's own grade."))
    tab, info = timing
    t = tab.set_index("timing")
    t.index.name = "Timing hypothesis"
    t.columns = ["Max", "Median", "Decisions"]
    doc.csv(t, "check_timing")
    ok = t.iloc[0].Max < 1e-3 and (t.iloc[1:].Max > 1).all()
    doc.add(rf"""\paragraph{{B.2 Window timing.}} On {info['date']} ({info['year']}, shift {info['shift']} s), for
{', '.join(info['names'])}: the stock's log mid return (the day store's last two-sided quote at or before each second)
minus VTI's (the 1 Hz VTI mid, forward-filled) over [start + 10 s, start + 899 s] of window $v$, start = 09:30:00 +
$900v$ + shift, against ret\_bp; and the same under other timings. The day store's row 0 is stamped {info['origin_ny'][11:19]} New York time: row $r$ is the one-second bar ending at
09:30:01 + $r$ s, so ``second $r$ after 09:30:00'' is the bar [09:30:00 + $r$, 09:30:01 + $r$). The stated timing
reproduces ret\_bp to float32 precision and every other timing misses by bp; \textbf{{{'passed' if ok else 'FAILED'}}}.
The builder (\texttt{{trade\_rewards.components}} called by \texttt{{build\_view\_latents.py}}) defines the decision
row $e$ = shift + $900v$, entry row $e + 10$ and exit row $e + 899$; windows 0--2 of a day carry no decision (the
predictor needs three windows of context).""")
    doc.add(TB.frame(t, "Window timing: $|$ret\\_bp $-$ recomputed$|$ over the names' decisions that day (bp)",
                     "tab:check_timing", fmt={"Max": lambda v: f"{v:.2g}", "Median": lambda v: f"{v:.2g}",
                                              "Decisions": lambda v: f"{int(v)}"}, size=r"\footnotesize"))
    c = pd.DataFrame(crsp).set_index("etf")
    doc.csv(c, "check_1hz_vs_crsp")
    c.index.name = "ETF"
    c.columns = ["Days", "Same sign", "Correlation", "Median gap", "Median close gap", "Max close gap"]
    doc.add(r"""\paragraph{B.3 The 1 Hz index mids against CRSP, and IWM's clock.} The intraday pages read IWM's
1 Hz mid; the trading returns subtract VTI's. On every 21st trading day of each year in the build, the 1 Hz
first-to-last-quote return against CRSP's open-to-close $\log(\text{close}/\text{open})$, and the last mid against
CRSP's closing price. CRSP's open is the opening trade, which on a fast open can be far from the 09:30:00 mid, so
open-to-close agrees in sign and roughly in size only; the last mid should agree with the closing price to a few bp
(the close is an auction price, the mid is the last quote before it). The clock: on the same days, the correlation of
IWM's one-minute returns with VTI's at the same minute has median """ + f"{mc.lag0.median():.2f}" + r""" (lowest day
""" + f"{mc.lag0.min():.2f}, {len(mc)} days" + r"""); an array on another clock gives about 0. The lab's older IWM
1 Hz file is not used: its rows start at 14:26:00 UTC on every day (4 minutes before the open in winter, 56 minutes
after it in summer), which the code review found by this test.""")
    doc.add(TB.frame(c, "1 Hz mid against CRSP", "tab:check_crsp",
                     fmt={"Days": lambda v: f"{int(v)}", "Same sign": lambda v: f"{v:.2f}",
                          "Correlation": lambda v: f"{v:.3f}"}, size=r"\footnotesize",
                     note="Same sign: share of days whose open-to-close returns have the same sign; correlation: of "
                          "the two open-to-close returns; median gap: median $|$difference$|$ of open-to-close (bp); "
                          "close gaps: $|$last mid $-$ CRSP close$|$ in bp of the price. Open-to-close in bp."))
    doc.csv(rf, "check_rf")
    rf2 = rf.copy()
    rf2.index.name = "Year"
    rf2.columns = ["Used here", "Daily file", "Largest daily gap"]
    doc.add(r"""\paragraph{B.4 The risk-free rate.} Ken French's daily file prints RF rounded to 0.01\% a day,
so a year's sum can be far from the T-bill rate (the table: 0 in the years of low rates, too high or too low in
others). The report uses the monthly file's rate spread over the month's trading days instead (the daily file's
own construction, without its rounding).""")
    doc.add(TB.frame(rf2, "Risk-free rate by year (\\%, summed): used here and in the daily file", "tab:check_rf",
                     fmt={c: (lambda v: f"{v:.3f}") for c in rf2.columns}, size=r"\footnotesize"))
    doc.add(r"\paragraph{B.5 Calendar and factor coverage.} " + cal["text"])
    doc.add(r"\paragraph{B.6 Index ETFs in CRSP.} VTI, SPY, IWM and QQQ each have one permno over the whole sample "
            r"and one record a day (checked in \texttt{factors.etf\_returns}).")
    if iwm_notes:
        doc.add(r"\paragraph{B.7 IWM quotes.} " + "; ".join(iwm_notes) + ".")


def code_appendix(doc: Doc) -> None:
    doc.add(r"\section{Code}\label{app:code}")
    doc.add(rf"""The code that assembles the portfolios and runs the regressions, in full; it is at
\url{{{GITHUB}}}. \texttt{{build\_report.py}} rebuilds every table, figure and this PDF from the positions on disk.""")
    here = Path(__file__).resolve().parent
    code = P.OUT / "report" / "code"                  # copies next to the LaTeX source (no absolute paths in it)
    code.mkdir(parents=True, exist_ok=True)
    for f in ("portfolio.py", "liquidity.py", "factors.py", "regressions.py", "intraday.py", "tables.py", "figures.py", "checks.py",
              "build_report.py"):
        shutil.copy(here / f, code / f)
        doc.add(rf"\subsection*{{\texttt{{scripts/financial/{f.replace('_', chr(92) + '_')}}}}}")
        doc.add(rf"\lstinputlisting[language=Python]{{code/{f}}}")


# ----------------------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=None, help="default: every complete year on disk")
    ap.add_argument("--fresh", action="store_true", help="recompute the per-year portfolio tables")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    years = sorted(args.years or P.years_present())
    test = [y for y in years if y != P.VALIDATION_YEAR]
    global VAL_NOTE
    if P.VALIDATION_YEAR not in years:
        VAL_NOTE = ""
    assert test, f"no test year among {years}"
    out = P.OUT
    figdir, texdir = out / "figures", out / "report"
    figdir.mkdir(parents=True, exist_ok=True)
    texdir.mkdir(parents=True, exist_ok=True)
    print(f"years {years}", flush=True)

    T = P.build_years(years, workers=args.workers, fresh=args.fresh)
    win, names, heads, ytab = T["windows"], T["names"], T["heads"], T["year"]
    etf = FC.etf_returns(years)
    F = FC.factors()
    cal = etf.index[etf.index.year.isin(years)]
    nof = cal.difference(F.index)
    assert len(nof) == 0, f"trading days without factors: {list(nof[:10])}"
    daily_by_base = {b: P.daily_returns(win, ytab, cal, b) for b in BASES}
    daily_all = daily_by_base["max"]
    daily = daily_all[daily_all.index.year.isin(test)]
    dec_days = {y: set(pd.to_datetime(win[win.year == y].date.unique())) for y in years}
    zero_days = {y: int(sum(d not in dec_days[y] for d in cal[cal.year == y])) for y in years}
    cal_text = (f"The calendar is CRSP's (the days on which VTI, SPY, IWM and QQQ all have a return): "
                + "; ".join(f"{y}: {int((cal.year == y).sum())} trading days, {len(dec_days[y])} with decisions"
                            for y in years)
                + ". Every day with decisions is a CRSP trading day (checked); a trading day without decisions has "
                  "a return of 0. Every trading day has the six factors (checked).")
    print("portfolios, calendar and factors ready", flush=True)

    # figures that do not depend on the sections' order
    FG.cumulative(daily, etf, figdir / "cumulative.pdf")
    FG.by_year(daily_all, etf, figdir / "by_year.pdf")
    FG.exposure_hist(win[win.year.isin(test)], ytab.set_index(["arm", "year"]).cap_max, figdir / "exposure_hist.pdf")
    FG.positions_hist(win[win.year.isin(test)], figdir / "positions_hist.pdf")

    doc = Doc(out)
    doc.add(PREAMBLE)
    regs = {a.name: {"literal": RG.fit_all(daily[a.name], F, "literal"), "tbill": RG.fit_all(daily[a.name], F, "tbill")}
            for a in P.ARMS}
    summary_page(doc, daily, regs, win, ytab, test, years, F, heads)
    methods_section(doc, years, test, ytab, F, cal_text)
    positions_section(doc, win, test)
    exposure_section(doc, win, ytab, test)
    doc.add(r"\clearpage")
    iwm_notes = intraday_section(doc, win, ytab, figdir, years)
    print("intraday pages done", flush=True)
    distribution_section(doc, win, names, ytab, daily, test)
    doc.add(r"\clearpage")
    series_section(doc, daily, etf, F, test, zero_days)
    annual_table(doc, daily_all, etf, F, test)
    doc.add(r"\clearpage")
    regs = regression_section(doc, daily, daily_all, F, etf, test)
    monthly = monthly_section(doc, daily_all, F, etf, regs, test)
    robustness_section(doc, win, ytab, heads, daily_by_base, F, test)
    print("tables done; checks", flush=True)

    doc.add(r"\clearpage\appendix")
    byyear_appendix(doc, regs["byyear"], ytab, heads, daily_all, monthly)
    doc.add(r"\clearpage")
    code_appendix(doc)
    doc.add(r"\clearpage")
    timing = CK.timing_check(test[0])
    crsp = []
    every21 = [d for y in years for d in sorted(win[win.year == y].date.unique())[::21]]
    for e in ("VTI", "IWM"):
        crsp.append(CK.summarise_crsp(CK.crsp_open_close(every21, e)))
    mc = CK.minute_corr(every21)
    doc.csv(mc.set_index("date"), "check_iwm_clock")
    checks_appendix(doc, heads, timing, crsp, CK.rf_check(F, years), {"text": cal_text}, iwm_notes, mc)
    doc.add(r"\end{document}")
    # appendix order: A = by year and by single model, B = code, C = checks
    tex = texdir / "financial_analysis.tex"
    tex.write_text("\n\n".join(doc.parts))
    print(f"wrote {tex}", flush=True)
    if args.no_pdf:
        return
    for _ in range(3):                                  # table of contents and references settle in the reruns
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=texdir,
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-4000:])
            raise SystemExit("pdflatex failed")
    pdf = texdir / "financial_analysis.pdf"
    name = "financial_analysis" + (f"_{P.SUBSET}" if P.SUBSET else "")
    if P.SHARED != P.DATA / "v2" / "financial":         # a test build (FIN_OUT): the repo's copy is left alone
        print(f"wrote {pdf}", flush=True)
        return
    dest = REPO / "plots" / "financial" / f"{name}.pdf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(pdf, dest)
    print(f"wrote {pdf} and {dest}", flush=True)


if __name__ == "__main__":
    main()
