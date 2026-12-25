"""The report's tables as LaTeX (booktabs), from the portfolio's and the regressions' outputs. Every function returns
a string; build_report.py writes them into the document and keeps a CSV of each table's numbers next to it.

Conventions in every table: returns in percent; "P10" etc. are percentiles; Newey-West standard errors (5 lags) in
parentheses under the regression coefficients; stars from the normal distribution (* 10%, ** 5%, *** 1%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from factors import FACTOR_SETS, ROW_ORDER
from regressions import Fit

STATS = ["min", "P10", "P25", "P50", "P75", "P90", "max", "mean", "sd"]


def esc(s) -> str:
    """LaTeX-safe text."""
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def num(x, d: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:,.{d}f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def describe(x) -> dict:
    """The distribution row of the specification (min, P10 ... P90, max, mean, standard deviation)."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    q = np.percentile(x, [0, 10, 25, 50, 75, 90, 100]) if len(x) else [np.nan] * 7
    return dict(zip(STATS, list(q[:-1]) + [q[-1], x.mean() if len(x) else np.nan,
                                           x.std(ddof=1) if len(x) > 1 else np.nan])) | {"n": len(x)}


def frame(df: pd.DataFrame, caption: str, label: str, fmt=None, note: str = "", size: str = r"\small",
          align: str | None = None, long: bool = False, bold=None, colsep: float | None = None) -> str:
    """A DataFrame as a booktabs table (``long``: a longtable over pages). The index and the column names are LaTeX
    as given; string cells are escaped. ``fmt``: column -> formatter (default two decimals for numbers); ``bold``: a
    boolean frame of cells to set in bold."""
    fmt = fmt or {}
    cols = list(df.columns)
    align = align or ("l" + "r" * len(cols))
    head = " & ".join([str(df.index.name or "")] + [str(c) for c in cols]) + r" \\"
    body = []
    for i, (idx, row) in enumerate(df.iterrows()):
        cells = []
        for c in cols:
            v = row[c]
            f = fmt.get(c)
            s = f(v) if f else (num(v) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)
                                else esc(v))
            if bold is not None and bool(bold.iloc[i][c]):
                s = r"\textbf{" + s + "}"
            cells.append(s)
        body.append(" & ".join([str(idx)] + cells) + r" \\")
    nt = f"\n\\par\\smallskip\\begin{{minipage}}{{\\linewidth}}\\footnotesize {note}\\end{{minipage}}" if note else ""
    if colsep is not None:
        size = f"{size}\\setlength{{\\tabcolsep}}{{{colsep}pt}}"
    if long:
        return (f"{{{size}\n\\begin{{longtable}}{{{align}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n"
                f"{head}\n\\midrule\n\\endfirsthead\n\\toprule\n{head}\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n"
                + "\n".join(body) + f"\n\\end{{longtable}}}}\n" + (f"{{\\footnotesize {note}}}\n" if note else ""))
    return (f"\\begin{{table}}[H]\\centering{size}\n\\caption{{{caption}}}\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{head}\n\\midrule\n" + "\n".join(body)
            + f"\n\\bottomrule\n\\end{{tabular}}{nt}\n\\end{{table}}\n")


def stargazer(fits: dict[str, Fit], caption: str, label: str, note: str = "", float_: bool = True) -> str:
    """Five regression columns (FF1, FF3, FF4, FF5, FF6), rows alpha (% a day) then the factors in ROW_ORDER, each
    with its Newey-West standard error beneath; alpha annualised (x 252) beneath; N, R^2, adjusted R^2."""
    sets = [s for s in FACTOR_SETS if s in fits]
    lines = [" & " + " & ".join(f"({i + 1})" for i in range(len(sets))) + r" \\",
             " & " + " & ".join(sets) + r" \\", r"\midrule"]
    for r in ["alpha"] + ROW_ORDER:
        if not any(r in fits[s].params for s in sets):
            continue
        sc = 100.0 if r == "alpha" else 1.0
        dec = 4 if r == "alpha" else 3
        est, se = [], []
        for s in sets:
            f = fits[s]
            if r in f.params:
                est.append(num(sc * f.params[r], dec) + (f"$^{{{stars(f.p[r])}}}$" if stars(f.p[r]) else ""))
                se.append("(" + num(sc * f.se[r], dec) + ")")
            else:
                est.append("")
                se.append("")
        name = r"$\alpha$ (\% a day)" if r == "alpha" else esc(r)
        lines += [name + " & " + " & ".join(est) + r" \\", " & " + " & ".join(se) + r" \\[2pt]"]
    lines += [r"\midrule",
              r"$\alpha$ (\% a year, $\times 252$) & " + " & ".join(num(25200 * fits[s].params["alpha"], 2) for s in sets) + r" \\",
              r"$t(\alpha)$ & " + " & ".join(num(fits[s].t["alpha"], 2) for s in sets) + r" \\",
              "N & " + " & ".join(f"{fits[s].n:,}" for s in sets) + r" \\",
              "$R^2$ & " + " & ".join(num(fits[s].r2, 3) for s in sets) + r" \\",
              r"Adjusted $R^2$ & " + " & ".join(num(fits[s].r2_adj, 3) for s in sets) + r" \\"]
    nt = ("Daily OLS. Newey-West standard errors (5 lags) in parentheses. $^{*}p<0.10$; $^{**}p<0.05$; "
          "$^{***}p<0.01$. " + note)
    body = (f"\\begin{{tabular}}{{l{'c' * len(sets)}}}\n\\toprule\n" + "\n".join(lines)
            + f"\n\\bottomrule\n\\end{{tabular}}\n\\par\\smallskip\\begin{{minipage}}{{0.92\\linewidth}}\\footnotesize "
            f"{nt}\\end{{minipage}}\n")
    if not float_:
        return f"\\begin{{center}}\\small\n\\captionof{{table}}{{{caption}}}\\label{{{label}}}\n{body}\\end{{center}}\n"
    return f"\\begin{{table}}[H]\\centering\\small\n\\caption{{{caption}}}\\label{{{label}}}\n{body}\\end{{table}}\n"


def year_summary(fits_by_year: dict[int, dict[str, Fit]], fset: str, caption: str, label: str, note: str = "",
                 mark: dict[int, str] | None = None) -> str:
    """A row a year (two lines: estimates, standard errors), columns alpha (% a day), the set's factors, R^2, N."""
    rows = ["alpha"] + [r for r in ROW_ORDER if r in next(iter(fits_by_year.values()))[fset].params]
    head = "Year & " + " & ".join(r"$\alpha$ (\% a day)" if r == "alpha" else esc(r) for r in rows) + r" & $R^2$ & N \\"
    body = []
    for y, fits in fits_by_year.items():
        f = fits[fset]
        sc = lambda r: 100.0 if r == "alpha" else 1.0
        dec = lambda r: 4 if r == "alpha" else 3
        est = [num(sc(r) * f.params[r], dec(r)) + (f"$^{{{stars(f.p[r])}}}$" if stars(f.p[r]) else "") for r in rows]
        se = ["(" + num(sc(r) * f.se[r], dec(r)) + ")" for r in rows]
        tag = (mark or {}).get(y, "")
        body += [f"{y}{tag} & " + " & ".join(est) + f" & {num(f.r2, 3)} & {f.n} \\\\",
                 " & " + " & ".join(se) + r" & & \\[1pt]"]
    nt = ("Daily OLS a year. Newey-West standard errors (5 lags) in parentheses. $^{*}p<0.10$; $^{**}p<0.05$; "
          "$^{***}p<0.01$. " + note)
    return (f"\\begin{{table}}[H]\\centering\\footnotesize\n\\caption{{{caption}}}\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{l{'c' * (len(rows) + 2)}}}\n\\toprule\n{head}\n\\midrule\n" + "\n".join(body)
            + f"\n\\bottomrule\n\\end{{tabular}}\n\\par\\smallskip\\begin{{minipage}}{{0.95\\linewidth}}\\footnotesize "
            f"{nt}\\end{{minipage}}\n\\end{{table}}\n")
