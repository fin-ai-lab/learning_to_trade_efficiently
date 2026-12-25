# scripts/financial: portfolio analysis of the trades

A conventional portfolio and Fama-French analysis of the trades behind the paper's grades, for the three arms (World
Model, Frozen Return, Supervised (Sharpe)): capital bases, daily returns, drawdowns, factor regressions, the names
traded, and the checks that the positions read are the graded ones.

```bash
uv run python scripts/financial/build_report.py            # every complete year on disk
uv run python scripts/financial/build_report.py --fresh    # recompute the per-year portfolio tables too
FIN_SUBSET=liquid uv run python scripts/financial/build_report.py     # the liquid sample's report
uv run python scripts/financial/checks.py --year 2015      # the checks, printed
uv run python scripts/financial/paper_exhibits.py          # the paper's growth figure and four tables, from a build
uv run pytest -q tests/test_financial.py
```

The build needs no package beyond the repository's (the Newey-West regressions are written out in numpy;
`statsmodels`, a development dependency, is used only by the test that checks them against it). It needs `pdflatex`
(booktabs, longtable, listings, pdflscape, caption, float) and network access once, to download Ken French's factor
files.

| module | what |
|---|---|
| `portfolio.py` | positions -> the arms' window, day and name returns; capital bases; positions open (the conventions) |
| `factors.py` | CRSP daily index returns (VTI, SPY, IWM, QQQ); Ken French's factors (downloaded once, cached); IWM's 1 Hz mid |
| `regressions.py` | OLS with Newey-West (5 lags) standard errors; the two risk-free readings |
| `intraday.py` | the 16 random days a year and their intraday paths against IWM |
| `liquidity.py` | the liquid sample: which stock-days are in it, from what is known before the day opens |
| `subsets.py`, `name_trades.py`, `cost_sensitivity.py` | the parts of the portfolios side by side; the names traded; other cost rules |
| `tables.py`, `figures.py` | LaTeX tables (Stargazer layout for the regressions) and matplotlib figures |
| `checks.py` | the report's Appendix B: the Sharpe reproduction, the window timing, 1 Hz against CRSP, the risk-free rate |
| `build_report.py` | one command: every table, figure and the PDF |
| `paper_exhibits.py` | the paper's growth-of-$1 figure and four tables, from a build's outputs |

Inputs (`causal_fwm/paths.py` names the locations): `DATA/v2/positions/dyn_<year>/` (`scripts/v2/dump_positions.py`;
a year is used once its `meta.json` exists), the CRSP daily files, the raw 1 Hz snapshots (IWM's intraday mid on the
sampled days), the one-minute bars (the liquid sample), and for the timing checks alone the market ETF's 1 Hz series
(`scripts/build_market_1hz.py`) and the day store.

Outputs under `DATA/v2/financial/` (`DATA/v2/financial_<subset>/` with `FIN_SUBSET`): `cache/` (per-year portfolio
tables, parquet; redone when a year's `meta.json` or `portfolio.py` is newer), `factors/` (the downloaded zips and
`download.json` with the date), `iwm_1hz/` (the days read from the raw snapshots), `tables/` (a CSV of every table),
`figures/`, `report/` (LaTeX source and PDF). The PDF is copied to `plots/financial/`.

`FIN_POSITIONS` / `FIN_OUT` point a build at other positions and another output directory (the PDF under `plots/` is
then left alone).

**The minimum position** (the paper's rule, `scripts/v2/min_position.py`): a model sizes every decision, and a size
under the model's own root-mean-square size on its training years is no trade. `Year.head_sizes` sets those sizes to
0 before anything is built, so every portfolio, table and figure is of the positions that are left; a model's share
traded is the share of decisions on which it holds one (`traded_part` in the heads table). The reproduction check of
Appendix B.1 stays on the sizes as stored. `FIN_MINPOS=0` builds from every size as stored.
