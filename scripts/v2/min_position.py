"""The minimum position: a size smaller than the model's own usual size is no trade.

Every model sizes EVERY decision: the gate that closes a trade has a floor (exp(-12) of the scale), so the 99% of
decisions a model does not mean to trade still carry a tiny size -- "dust" -- that pays the spread. The dust is too
small to matter on all stock-days, but on a subset it can be all that is left of a model (2023, Supervised (Sharpe) at
256 days a step: its few large sizes fall outside the liquid sample and the dust alone grades -39.95 at "32% traded").

THE RULE. A model's reference size R is the root mean square of its sizes on its own TRAINING years -- known before
the test year, in the model's own units (the sizes' scale means nothing; the Sharpe loss does not see it). It is read
from the trainer's in-sample grade in the model's result file: R = train.mean_abs / sqrt(train.eff) (grade(): eff =
mean|w|^2 / mean w^2). A size with |w| < C x R is set to 0 before anything is graded, C = 1: a position is a size at
least the model's usual one. C was chosen on the validation year (2014: of 0.0001 ... 3, C = 1 is the best for each
of the three arms on all stock-days and on the liquid sample) and is applied unchanged to every test year, to both
samples, to a fold's models on other years (R is the model's, not the year's) and to the financial report.

What changes with it:
  the Sharpe ratio   graded on the positions alone (cut)
  % traded           the share of decisions (a stock in a 15-minute window) that hold a position -- a plain count,
                     "traded" in the result files (before: the participation ratio eff = (sum |w|)^2 / (N sum w^2),
                     which the files still carry, of the positions)

The grades without the rule are not replaced: the trainers' own result files (DATA/v2/sharpe_decoder,
sharpe_transformer) and their liquid copies (DATA/v2/liquid) stay as they are. The grades under the rule are written
beside them with the same names and layout (liquid_grades.py, grade_other_years.py):

    DATA/v2/minpos/...            all stock-days
    DATA/v2/minpos/liquid/...     the liquid sample

and the figures read those by default (plot_flops_shift.py: CFWM_MINPOS=0 reads the grades without the rule).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from causal_fwm import paths  # noqa: E402

C = 1.0                                                         # the minimum position, in the model's training-years rms sizes
TREE = "minpos"                                                 # DATA/v2/<TREE>[/liquid]: the result files under the rule
WHAT = ("a size under the model's root-mean-square size on its training years (the trainer's in-sample grade: "
        "mean_abs / sqrt(eff)) is no trade; traded = the share of decisions that hold a position")


def reference(train: dict) -> float:
    """R: the root mean square of a model's sizes on its training years, from the trainer's in-sample grade."""
    return float(train["mean_abs"]) / float(train["eff"]) ** 0.5


def of_heads(run: str, name: str, year: int) -> list[float]:
    """R of each policy head of the result DATA/v2/sharpe_decoder/<run>_<name>.json (fold ``year``)."""
    f = paths.DATA / "v2" / "sharpe_decoder" / f"{run}_{name}.json"
    return [reference(s["train"]) for s in json.loads(f.read_text())["years"][str(year)]["seeds"]]


def of_sup(run: str) -> float:
    """R of the Supervised (Sharpe) run DATA/v2/sharpe_transformer/<run> (its trainer grades 250 training days)."""
    return reference(json.loads((paths.DATA / "v2" / "sharpe_transformer" / run / "result.json").read_text())["train"])


def cut(w, R: float, c: float = C):
    """The sizes with every one under c x R set to 0 (a numpy array or a torch tensor)."""
    return w * (abs(w) >= c * R)


def counts(w) -> dict:
    """What the rule adds to a grade of cut sizes: traded, the share of decisions with a position; positions, their
    number."""
    n = int((w != 0).sum())
    return {"traded": n / max(len(w), 1), "positions": n}
