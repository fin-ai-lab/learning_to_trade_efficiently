"""Fama-French regressions of daily strategy returns: OLS with Newey-West standard errors.

    r_t - rf_t = alpha + beta' F_t + e_t          (daily; F: a factor set of factors.FACTOR_SETS)

Standard errors: Newey-West (Bartlett kernel) with 5 lags and the small-sample factor n / (n - k), as statsmodels'
OLS(...).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": True}) computes them (statsmodels' default
leaves the factor out; tests/test_financial.py checks the two agree).
p-values (the stars) from the normal distribution: * 10%, ** 5%, *** 1%.

Two versions of the dependent variable (the report states both):
  literal   r_t = profit_t / capital, so the regression's left side is profit_t / capital - rf_t (the specification
            as written: the capital earns nothing besides the trading profit);
  tbill     the capital sits in T-bills, r_t = rf_t + profit_t / capital, so the left side is profit_t / capital.
            Each trade is a zero-investment long stock / short VTI position, so this is the other defensible reading.
The alphas of the two differ by the mean risk-free rate (to the extent the factors do not absorb it).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import erf, sqrt

import numpy as np
import pandas as pd

from factors import FACTOR_SETS

LAGS = 5


@dataclass
class Fit:
    params: pd.Series
    se: pd.Series
    n: int
    r2: float
    r2_adj: float
    resid: np.ndarray = field(repr=False)

    @property
    def t(self) -> pd.Series:
        return self.params / self.se

    @property
    def p(self) -> pd.Series:
        return self.t.abs().map(lambda z: 2 * (1 - 0.5 * (1 + erf(z / sqrt(2)))))


def ols_nw(y, X: pd.DataFrame, lags: int = LAGS) -> Fit:
    """OLS of y on [1, X]; Newey-West covariance with ``lags`` lags (Bartlett weights 1 - l / (lags + 1)) and the
    n / (n - k) correction."""
    y = np.asarray(y, np.float64)
    Z = np.column_stack([np.ones(len(y)), np.asarray(X, np.float64)])
    n, k = Z.shape
    ZtZi = np.linalg.inv(Z.T @ Z)
    b = ZtZi @ Z.T @ y
    e = y - Z @ b
    u = Z * e[:, None]
    S = u.T @ u
    for lag in range(1, lags + 1):
        G = u[lag:].T @ u[:-lag]
        S += (1 - lag / (lags + 1)) * (G + G.T)
    V = ZtZi @ S @ ZtZi * n / (n - k)
    names = ["alpha"] + list(X.columns)
    tss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (e @ e) / tss if tss > 0 else float("nan")
    return Fit(pd.Series(b, names), pd.Series(np.sqrt(np.diag(V)), names), n, r2,
               1 - (1 - r2) * (n - 1) / (n - k), e)


def design(F: pd.DataFrame, fset: str) -> pd.DataFrame:
    """The factor columns of ``fset`` under the report's row names (SMB5 -> SMB, HML5 -> HML)."""
    X = F[FACTOR_SETS[fset]].copy()
    X.columns = [c.replace("SMB5", "SMB").replace("HML5", "HML") for c in X.columns]
    return X


def excess(r: pd.Series, F: pd.DataFrame, version: str) -> pd.Series:
    """The left-hand side: ``literal`` r - rf, ``tbill`` r (= (rf + r) - rf)."""
    rf = F["RF"].reindex(r.index)
    assert rf.notna().all(), "factor days missing for some return days"
    return r - rf if version == "literal" else r.copy()


def fit_all(r: pd.Series, F: pd.DataFrame, version: str = "literal") -> dict[str, Fit]:
    """Every factor set on the days of ``r`` (which must all have factors)."""
    y = excess(r, F, version)
    Fr = F.reindex(r.index)
    return {fs: ols_nw(y, design(Fr, fs)) for fs in FACTOR_SETS}


def by_year(r: pd.Series, F: pd.DataFrame, version: str = "literal") -> dict[int, dict[str, Fit]]:
    return {int(y): fit_all(g, F, version) for y, g in r.groupby(r.index.year)}


def fitted_alpha_path(r: pd.Series, F: pd.DataFrame, fit: Fit, fset: str, version: str = "literal") -> pd.Series:
    """Daily r_t - rf_t - beta' F_t with beta from ``fit`` (the alpha itself is NOT subtracted)."""
    y = excess(r, F, version)
    X = design(F.reindex(r.index), fset)
    return y - X @ fit.params[X.columns]
