"""The arithmetic of a return readout, shared by the readouts and the trainers' evaluations.

A cell is one (day, 15-minute window): returns are compared between the stocks of a cell only.

    cell_scores   a return's normal score within its cell
    within        a feature less its mean over its cell
    ridge_probe   a ridge of the returns' scores on features standardised on the training rows and demeaned within
                  cells, the penalty chosen on held-out training cells
    ic            the mean within-cell Spearman correlation of a score with the return, and its standard error
                  over days
"""

from __future__ import annotations

import sys

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import norm, rankdata
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).parent))


def within(x, cell, inplace=False, chunk=65536):
    """x minus its cell mean (x (n,) or (n, k); cell = consecutive integer codes). ``inplace`` (float64 x) writes into x,
    a chunk of rows at a time, so that no second copy of a wide x is made."""
    n = np.bincount(cell).astype(np.float64)
    if x.ndim == 1:
        return x - (np.bincount(cell, x) / n)[cell]
    s = np.zeros((len(n), x.shape[1]))
    np.add.at(s, cell, x)
    s /= np.maximum(n, 1)[:, None]
    if not inplace:
        return x - s[cell]
    for i in range(0, len(x), chunk):
        x[i:i + chunk] -= s[cell[i:i + chunk]]
    return x


def ridge_probe(X, s, code, tr, Xapply=None, chunk=65536):
    """Ridge of the within-cell score s on X over the rows ``tr`` -> its prediction for every row (of Xapply,
    standardised as X), within cell. Only the training rows are ever held as float64: a prediction is linear in the
    features, so the cell mean is taken out of it instead of out of them (a segment model's h_ctx is 3,456 wide)."""
    Z = X[tr]
    mu, sd = Z.mean(0, dtype=np.float64), Z.std(0, dtype=np.float64) + 1e-6
    Z = Z.astype(np.float64)
    Z -= mu
    Z /= sd
    np.clip(Z, -10, 10, out=Z)
    f = RidgeCV(alphas=np.logspace(0, 6, 13)).fit(within(Z, code[tr], inplace=True), s[tr])
    del Z
    A = X if Xapply is None else Xapply
    p = np.concatenate([np.clip((A[i:i + chunk].astype(np.float64) - mu) / sd, -10, 10) @ f.coef_
                        for i in range(0, len(A), chunk)])
    return within(p, code) + f.intercept_


def cell_scores(r, cell):
    """The within-cell normal score of r."""
    out = np.empty(len(r))
    o = np.argsort(cell, kind="stable")
    for g in np.split(o, np.flatnonzero(np.diff(cell[o])) + 1):
        out[g] = norm.ppf((rankdata(r[g]) - 0.5) / len(g))
    return out


def ic(p, r, cell, day) -> tuple[float, float]:
    """Mean within-cell Spearman of p with r, and the standard error of the mean over days."""
    o = np.argsort(cell, kind="stable")
    rows = []
    for g in np.split(o, np.flatnonzero(np.diff(cell[o])) + 1):
        a, b = rankdata(p[g]), rankdata(r[g])
        if a.std() > 0:
            rows.append((day[g[0]], np.corrcoef(a, b)[0, 1]))
    d = pd.DataFrame(rows, columns=["day", "ic"]).groupby("day").ic.mean()
    return float(d.mean()), float(d.std() / np.sqrt(len(d)))
