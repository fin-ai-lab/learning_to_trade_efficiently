"""The paper's exhibits from the financial report: one figure and four tables, from a report build's own outputs.

    uv run --no-sync python scripts/financial/paper_exhibits.py                      # all stock-days
    FIN_SUBSET=liquid uv run --no-sync python scripts/financial/paper_exhibits.py    # the liquid sample (main text)

Nothing is computed again: the arms' portfolios are read from the report build's cache (OUT/cache, written by
build_report.py -- run that first) and the tables from the CSVs the report keeps beside its own tables (OUT/tables),
so every number here is a number of plots/financial/financial_analysis[_liquid].pdf. The daily Sharpe ratios are
checked against the report's headline table.

  plots/paper/fig_growth[_liquid].{pdf,png}        growth of $1 since the first test day: the three arms and the four
                                                   index funds (the report's "Growth of $1" figure, in the paper's
                                                   style: plots/style.py, no title, no grid, legend above)
  plots/paper/tab_portfolio[_liquid].tex           the arms' portfolios over the test years, one column an arm
  plots/paper/tab_return_dist[_liquid].tex         distribution of returns by stock, window, day, month, quarter
  plots/paper/tab_names[_liquid].tex               the ten stocks that added most and least, each arm
  plots/paper/tab_factors[_liquid].tex             Fama-French regressions of the daily returns

The .tex files hold a tabular each (booktabs); the paper's source pastes them into its table floats.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "plots"))
from style import apply_style, save_figure  # noqa: E402

import factors as FC  # noqa: E402
import portfolio as P  # noqa: E402

WIDTH = 5.5                                                     # the paper's figures' width in inches (plot_flops_shift.py)
INDEX = {"VTI": ("0.15", "-"), "SPY": ("0.4", "--"), "IWM": ("0.4", ":"), "QQQ": ("0.6", "-.")}
SETS = {"FF1": "Market", "FF3": "Three factors", "FF4": "Three factors + momentum", "FF5": "Five factors",
        "FF6": "Five factors + momentum"}
assert P.SUBSET in ("", "liquid"), "the paper shows all stock-days and the liquid sample"
SUFFIX = "_liquid" if P.SUBSET else ""
TAB = P.OUT / "tables"
DEST = ROOT / "plots" / "paper"


def num(x: float, d: int = 2) -> str:
    """A number for a LaTeX cell: thousands separators, a real minus sign, no '-0.00'."""
    s = f"{x:,.{d}f}"
    if float(s.replace(",", "")) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$").replace(",", "{,}")


def daily_returns(years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(date x arm daily returns, date x index fund daily returns) of the test years, from the report's cache."""
    cache = P.OUT / "cache"
    win = pd.concat([pd.read_parquet(cache / f"{y}_windows.parquet") for y in years], ignore_index=True)
    ytab = pd.concat([pd.read_parquet(cache / f"{y}_year.parquet") for y in years], ignore_index=True)
    etf = FC.etf_returns(years)
    return P.daily_returns(win, ytab, etf.index[etf.index.year.isin(years)], "max"), etf


def growth(daily: pd.DataFrame, etf: pd.DataFrame, path: Path) -> None:
    apply_style()
    size = plt.rcParams["xtick.labelsize"]                      # every piece of text at the tick labels' size
    fig, ax = plt.subplots(figsize=(WIDTH, 2.0))
    e = etf.reindex(daily.index)
    for t, (col, ls) in INDEX.items():
        ax.plot(daily.index, (1 + e[t]).cumprod(), color=col, ls=ls, lw=0.8, zorder=2)
    for a in P.ARMS:
        ax.plot(daily.index, (1 + daily[a.name]).cumprod(), color=a.color, lw=1.5, zorder=3)
    ax.axhline(1, color="#999999", lw=0.6, zorder=1)
    ax.grid(False)
    y0, y1 = daily.index[0].year, daily.index[-1].year + 1
    ax.set_xlim(pd.Timestamp(y0, 1, 1), pd.Timestamp(y1, 1, 1))
    ax.set_xticks([pd.Timestamp(y, 1, 1) for y in range(y0, y1 + 1, 2)])
    ax.set_xticklabels([str(y) for y in range(y0, y1 + 1, 2)])
    ax.set_xticks([pd.Timestamp(y, 1, 1) for y in range(y0, y1 + 1)], minor=True)
    ax.tick_params(axis="x", which="minor", length=2)
    ax.tick_params(axis="both", labelsize=size)
    ax.set_ylabel("Growth of \\$1", fontsize=size)
    ax.set_ylim(bottom=0.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.legend([Line2D([], [], color=c, ls=ls, lw=0.9) for c, ls in INDEX.values()], list(INDEX), loc="upper left",
              ncol=2, frameon=False, fontsize=size, columnspacing=1.0, handlelength=1.8, borderaxespad=0.3,
              labelspacing=0.25)
    fig.legend([Line2D([], [], color=a.color, lw=1.5) for a in P.ARMS], [a.name for a in P.ARMS], loc="lower center",
               bbox_to_anchor=(0.5, 0.88), ncol=len(P.ARMS), frameon=False, fontsize=size, columnspacing=1.0,
               handlelength=1.8)
    save_figure(fig, path)
    plt.close(fig)


def table(rows: list[str], cols: str, head: list[str]) -> str:
    return "\n".join([f"\\begin{{tabular}}{{{cols}}}", "\\toprule", *head, "\\midrule", *rows, "\\bottomrule",
                      "\\end{tabular}"]) + "\n"


def portfolio_table(daily: pd.DataFrame) -> tuple[str, dict]:
    """The arms' portfolios: one column an arm. Returns the tabular and the numbers (for the text)."""
    monthly = pd.read_csv(TAB / "monthly_summary.csv").query("Version == 'Raw'").set_index("Arm")
    head = pd.read_csv(TAB / "summary.csv", index_col=0)
    facts, cells = {}, {}
    for a in P.ARMS:
        r = daily[a.name]
        ff = pd.read_csv(TAB / f"ff_full_{a.short}.csv", index_col=0).loc["FF6"]
        dist = pd.read_csv(TAB / f"distribution_{a.short}.csv", index_col=0)
        names = pd.read_csv(TAB / f"top_bottom_names_{a.short}.csv", index_col=0)
        total = dist.loc["By name: contribution", "Mean"] * dist.loc["By name: contribution", "N"]
        f = {"ret": r.mean() * 252 * 100, "vol": r.std(ddof=1) * np.sqrt(252) * 100, "sharpe": P.sharpe(r),
             "alpha": ff["b_alpha"] * 252 * 100, "t": ff["b_alpha"] / ff["se_alpha"], "beta": ff["b_Mkt-RF"],
             "beta_se": ff["se_Mkt-RF"], "r2": ff["r2"] * 100, "worst_day": dist.loc["By day", "Min"],
             "best_day": dist.loc["By day", "Max"], "worst_month": monthly.loc[a.name, "Worst"],
             "gain_months": monthly.loc[a.name, r"Months $>0$ (\%)"],
             "stocks": dist.loc["By name: contribution", "N"],
             "top10": names[names.index.str.startswith("Top")][r"Contribution (\%)"].sum() / total * 100,
             "top1": names.loc["Top 1", "Ticker"], "total": total}
        said = float(head.loc["Sharpe (daily, a year)", a.name])
        assert abs(f["sharpe"] - said) < 0.006, f"{a.name}: daily Sharpe {f['sharpe']:.3f}, the report's table {said}"
        assert head.loc[r"Return / vol (\% a year)", a.name] == f"{f['ret']:.2f} / {f['vol']:.2f}", (a.name, f)
        facts[a.name] = f
        cells[a.name] = [num(f["ret"]), num(f["vol"]), num(f["sharpe"]), f"{num(f['alpha'])} ({num(f['t'], 1)})",
                         f"{num(f['beta'], 3)} ({num(f['beta_se'], 3)})", num(f["r2"], 1), num(f["worst_day"]),
                         num(f["worst_month"]), num(f["gain_months"], 1), num(f["stocks"], 0), num(f["top10"], 1)]
    labels = ["Return (\\% a year)", "Volatility (\\% a year)", "Sharpe (daily returns)",
              "Six-factor $\\alpha$, \\% a year ($t$)", "Market $\\beta$ (s.e.)", "Six-factor $R^2$ (\\%)",
              "Worst day (\\%)", "Worst month (\\%)", "Months with a gain (\\%)", "Stocks traded",
              "Ten best stocks (\\% of profit)"]
    rows = [" & ".join([lab] + [cells[a.name][i] for a in P.ARMS]) + r" \\" for i, lab in enumerate(labels)]
    rows.insert(6, "\\addlinespace")
    rows.insert(3, "\\addlinespace")
    rows.insert(11, "\\addlinespace")
    return table(rows, "lccc", [" & ".join(["2015--2024"] + [a.name for a in P.ARMS]) + r" \\"]), facts


DIST_ROWS = (("By name: contribution", "By stock: contribution (bp)", 100, 1),
             ("By name: net bp per \\$ traded", "By stock: net bp per \\$ traded", 1, 1),
             ("\\quad names with 99\\% of gross", "\\quad stocks carrying 99\\% of position size", 1, 1),
             ("By 15-minute window", "By 15-minute window (bp)", 100, 1),
             ("By day", "By day (bp)", 100, 1),
             ("By month", "By month (\\%)", 1, 2),
             ("By quarter", "By quarter (\\%)", 1, 2))


def distribution_table() -> str:
    cols = ["Min", "P10", "P25", "P50", "P75", "P90", "Max", "Mean", "SD"]
    rows = []
    for k, a in enumerate(P.ARMS):
        d = pd.read_csv(TAB / f"distribution_{a.short}.csv", index_col=0)
        rows += (["\\addlinespace"] if k else []) + [f"\\multicolumn{{11}}{{l}}{{\\textit{{{a.name}}}}} \\\\"]
        for key, lab, mult, dec in DIST_ROWS:
            rows.append(" & ".join([lab] + [num(d.loc[key, c] * mult, dec) for c in cols] + [num(d.loc[key, "N"], 0)]) + r" \\")
    return table(rows, "l" + "r" * 10, [" & Min & P10 & P25 & Median & P75 & P90 & Max & Mean & SD & $N$ \\\\"])


def names_table() -> str:
    T = {a.short: pd.read_csv(TAB / f"top_bottom_names_{a.short}.csv", index_col=0) for a in P.ARMS}
    rows = []
    for part in ("Top", "Bottom"):
        rows += ["\\addlinespace"] if part == "Bottom" else []
        for i in range(1, 11):
            cells = [f"{'Best' if part == 'Top' else 'Worst'} {i}"]
            for a in P.ARMS:
                r = T[a.short].loc[f"{part} {i}"]
                cells += [r["Ticker"], num(r[r"Contribution (\%)"]), num(r[r"Net bp per \$"], 1)]
            rows.append(" & ".join(cells) + r" \\")
    head = [" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{a.name}}}" for a in P.ARMS) + r" \\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
            " & " + " & ".join(["Stock & \\% & bp"] * 3) + r" \\"]
    return table(rows, "l" + "lrr" * 3, head)


def factor_table() -> str:
    F = {a.short: pd.read_csv(TAB / f"ff_full_{a.short}.csv", index_col=0) for a in P.ARMS}
    rows = []
    for key, lab in SETS.items():
        cells = [lab]
        for a in P.ARMS:
            r = F[a.short].loc[key]
            cells += [f"{num(r['b_alpha'] * 25200)} ({num(r['b_alpha'] / r['se_alpha'], 1)})",
                      f"{num(r['b_Mkt-RF'], 3)} ({num(r['se_Mkt-RF'], 3)})", num(r["r2"] * 100, 1)]
        rows.append(" & ".join(cells) + r" \\")
    head = [" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{a.name}}}" for a in P.ARMS) + r" \\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
            "Factors & " + " & ".join(["$\\alpha$ ($t$) & Market $\\beta$ (s.e.) & $R^2$"] * 3) + r" \\"]
    return table(rows, "l" + "ccc" * 3, head)


def main() -> None:
    years = [y for y in P.years_present() if y != P.VALIDATION_YEAR]
    assert years == list(range(2015, 2025)), years
    daily, etf = daily_returns(years)
    growth(daily, etf, DEST / f"fig_growth{SUFFIX}")
    port, facts = portfolio_table(daily)
    for name, text in (("portfolio", port), ("return_dist", distribution_table()), ("names", names_table()),
                       ("factors", factor_table())):
        (DEST / f"tab_{name}{SUFFIX}.tex").write_text(text)
        print(f"--- tab_{name}{SUFFIX}.tex\n{text}")
    e = etf.reindex(daily.index)
    print(f"{P.SUBSETS[P.SUBSET] or 'All stock-days'}: {len(daily)} days, {daily.index[0].date()} ... {daily.index[-1].date()}")
    for a in P.ARMS:
        f, r = facts[a.name], daily[a.name]
        best = r.nlargest(3)
        print(f"  {a.name}: $1 -> {(1 + r).prod():.2f}; return {f['ret']:.2f}% vol {f['vol']:.2f}% Sharpe {f['sharpe']:.2f}; "
              f"correlation with VTI {r.corr(e['VTI']):.3f}; total profit {f['total']:.1f}% of capital over {f['stocks']:.0f} "
              f"stocks, ten best {f['top10']:.1f}% of it (first: {f['top1']}); best days "
              + ", ".join(f"{d.date()} {v * 100:+.2f}%" for d, v in best.items())
              + f"; worst day {r.idxmin().date()} {r.min() * 100:+.2f}%; Sharpe without its three best days "
              f"{P.sharpe(r.drop(best.index)):.2f}")
    print("  index funds, $1 -> " + ", ".join(f"{t} {(1 + e[t]).prod():.2f}" for t in INDEX))
    # the growth figure's caption: volatility a year, largest peak-to-trough loss, losing years, correlation with SPY
    for c, r in [(a.name, daily[a.name]) for a in P.ARMS] + [(t, e[t]) for t in INDEX]:
        g = (1 + r).cumprod()
        year = (1 + r).groupby(r.index.year).prod() - 1
        print(f"  {c}: volatility {100 * r.std() * np.sqrt(252):.1f}% a year, largest peak-to-trough loss "
              f"{100 * (1 - g / g.cummax()).max():.1f}%, {int((year < 0).sum())} losing years, correlation with SPY "
              f"{r.corr(e['SPY']):+.3f}")


if __name__ == "__main__":
    main()
