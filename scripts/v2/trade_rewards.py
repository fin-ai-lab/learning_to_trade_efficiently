"""The reward of a 15-minute round trip, its components from the day store's quotes, and the buy / sell / nothing head.

A decision is taken at row e, the first row of the target view. The trade enters ENTRY seconds later and leaves at
the view's last row, both at the mid plus a share (EFQ, the effective over the quoted spread) of the half-spread
quoted there, hedged with VTI:

    x(buy)  =  ret - EFQ (hs_in + hs_out)          x(sell) = -ret - EFQ (hs_in + hs_out)          x(nothing) = 0
    reward  =  x / max(rv, floor)

    ret      abnormal log mid return over rows [e + ENTRY, e + 899]: the stock's minus VTI's
    hs_in    half the quoted spread over the mid, (ask - bid) / (ask + bid), at row e + ENTRY;  hs_out: at row e + 899
    rv       the realised volatility of the SAME 15 minutes: the root of the mean square of the 15 abnormal mid returns
             between rows e + ENTRY, e + 59, e + 119, ..., e + 899, x sqrt(15) (so |ret| <= sqrt(15) rv)
    hs_pre   the half-spread at row e - 1;  rv_pre: the same volatility over rows e - 901, e - 841, ..., e - 1 --
             what is known before the decision, and what the head is given (side())

Quotes are the last two-sided uncrossed ones (bid > 0, ask > bid) at or before the row; ret and the two spreads are
NaN where that quote is more than STALE seconds old (a halt), a volatility where fewer than 10 of its 15 returns
exist. Everything is in log units.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

ENTRY, VIEW, STALE = 10, 900, 60
NEXT = np.concatenate([[ENTRY], np.arange(59, VIEW, 60)])           # 16 rows after e: 15 returns
PRE = np.arange(-VIEW - 1, 0, 60)                                   # 16 rows before e, the last e - 1
KEYS = ("ret", "hs_in", "hs_out", "rv", "hs_pre", "rv_pre")


def components(bid, ask, e, mkt) -> dict:
    """bid, ask (n, T) of n tickers' day; e (n, m) decision rows (each with e + 899 < T); mkt (T,) VTI's log mid or
    None -> {key: (n, m) float32} of KEYS."""
    n, T = bid.shape
    e = np.asarray(e, np.int64)
    m = e.shape[1]
    if mkt is None:
        return {k: np.full((n, m), np.nan, np.float32) for k in KEYS}
    src = np.where((bid > 0) & (ask > bid), np.arange(T, dtype=np.int32), np.int32(-1))
    np.maximum.accumulate(src, axis=1, out=src)                     # the row of the last valid quote
    rows = np.clip(e[..., None] + np.concatenate([PRE, NEXT]), 0, T - 1)          # (n, m, 32)
    s = np.take_along_axis(src, rows.reshape(n, -1), 1)
    have, s0 = s >= 0, np.maximum(s, 0)
    b = np.take_along_axis(bid, s0, 1).astype(np.float64)
    a = np.take_along_axis(ask, s0, 1).astype(np.float64)
    with np.errstate(all="ignore"):
        lm = (np.where(have, np.log((a + b) / 2), np.nan).reshape(n, m, -1) - mkt[rows])
        hs = np.where(have, (a - b) / (a + b), np.nan).reshape(n, m, -1)
        fresh = (have & (rows.reshape(n, -1) - s <= STALE)).reshape(n, m, -1)
        k = len(PRE)

        def vol(x):
            d = np.diff(x, axis=-1)
            ok = np.isfinite(d)
            return np.where(ok.sum(-1) >= 10, np.sqrt(np.where(ok, d * d, 0).sum(-1) / np.maximum(ok.sum(-1), 1) * 15),
                            np.nan)
        live = fresh[..., k] & fresh[..., -1]
        out = {"ret": np.where(live, lm[..., -1] - lm[..., k], np.nan),
               "hs_in": np.where(live, hs[..., k], np.nan), "hs_out": np.where(live, hs[..., -1], np.nan),
               "rv": vol(lm[..., k:]), "hs_pre": hs[..., k - 1], "rv_pre": vol(lm[..., :k])}
    return {key: v.astype(np.float32) for key, v in out.items()}


def valid(q):
    """(..., 6) components (KEYS' order) -> every one is there."""
    return torch.isfinite(q).all(-1)


def reward(q, efq: float, floor: float):
    """(..., 6) components -> (..., 3): the reward of buy, sell, nothing."""
    cost, vol = efq * (q[..., 1] + q[..., 2]), q[..., 3].clamp_min(floor)
    return torch.stack([(q[..., 0] - cost) / vol, (-q[..., 0] - cost) / vol, torch.zeros_like(cost)], -1)


def side(q, efq: float, floor: float):
    """(..., 6) components -> (..., 3), what is known before the decision: the log half-spread, the log trailing
    volatility, and the round trip's cost at that spread in units of that volatility (at most 10)."""
    hs, rv = q[..., 4].clamp_min(1e-6), q[..., 5].clamp_min(floor)
    return torch.stack([hs.log(), rv.log(), (2 * efq * hs / rv).clamp(max=10)], -1)


class DecisionHead(nn.Module):
    """Features (and the standardised side()) -> the logits of buy, sell, nothing; all zero at the start.

    ``d_text``: it also reads a text embedding (standardised), through a dropout and a linear projection to
    ``text_dim``, beside the rest. ``load_wider``: a head trained without the text, widened -- the text's columns of
    the first layer start at zero, so it starts as the policy it was."""

    def __init__(self, d_in: int, n_side: int = 3, hidden: int = 128, d_text: int = 0, text_dim: int = 64,
                 drop: float = 0.2):
        super().__init__()
        self.text = nn.Sequential(nn.Dropout(drop), nn.Linear(d_text, text_dim)) if d_text else None
        self.net = nn.Sequential(nn.Linear(d_in + n_side + (text_dim if d_text else 0), hidden), nn.GELU(),
                                 nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, s=None, t=None):
        return self.net(torch.cat([v for v in (x, s, None if t is None else self.text(t)) if v is not None], -1))

    def load_wider(self, state: dict) -> None:
        w = state["net.0.weight"]
        with torch.no_grad():
            self.net[0].weight.zero_()
            self.net[0].weight[:, :w.shape[1]] = w
            self.net[0].bias.copy_(state["net.0.bias"])
            self.net[2].load_state_dict({"weight": state["net.2.weight"], "bias": state["net.2.bias"]})


def policy_loss(logits, R, ok, clip: float, entropy: float = 0.0):
    """Minus the expected reward of the softmax policy over the decisions ``ok`` (rewards clipped at +-clip), minus
    ``entropy`` x the policy's entropy.

    Without the entropy term the objective is linear in the probabilities: where an action loses on average (a trade,
    nearly everywhere: it pays the spread) its probability goes to 0, and the gradient of its logit, which is
    proportional to that probability, goes with it -- the policy stops learning WHERE the action is worth taking
    (never trading within 200 steps on the lattice). With it the optimum is softmax(E[reward | x] / entropy): the same
    argmax, logits that are the expected rewards in units of ``entropy``, and a gradient everywhere."""
    lp = logits.log_softmax(-1)
    p = lp.exp()
    return -(((p * R.clamp(-clip, clip)).sum(-1) - entropy * (p * lp).sum(-1)) * ok).sum() / ok.sum().clamp_min(1)


@torch.no_grad()
def policy_stats(logits, q, day, efq: float, floor: float) -> dict:
    """The argmax policy on decisions with every component: logits (n, 3), q (n, 6), day (n,) int ids. No one number
    is the score; the panel is read together.

    how often      n, n_trades, traded (the share of decisions traded), buy (the share of trades that are buys),
                   days_traded (the share of the days in ``day`` with a trade)
    per trade      net_bp / gross_bp: the mean x and signed ret, bp; median_bp: the median x; win / win_gross: the
                   share of trades with x > 0 / signed ret > 0; per_trade: the mean reward
    in total       total_bp: the sum of x (a unit of notional a trade), bp; total: the sum of the reward;
                   reward: the mean reward per DECISION (nothing = 0) = total / n; soft: the softmax policy's
    direction      of buy - sell (the logits' difference) on EVERY decision, traded or not: ic, its rank correlation
                   with ret; dir, the share of decisions (ret != 0) whose sign it has; dir_top, the same of the tenth
                   of decisions where it is largest in size
    by day         sharpe: of the day's summed reward over the days in ``day`` (a day without a trade counts as 0),
                   x sqrt(252); sharpe_bp: the same of the day's summed x"""
    R = reward(q, efq, floor)
    a = logits.argmax(-1)
    got, trade = R.gather(-1, a[:, None])[:, 0], a != 2
    sign = torch.where(a == 0, 1.0, -1.0)
    cost = efq * (q[:, 1] + q[:, 2])
    gross = sign * q[:, 0]
    x = torch.where(trade, gross - cost, 0.0)
    d = torch.unique(day, return_inverse=True)[1]
    nd = int(d.max()) + 1 if len(d) else 0

    def daily(v):
        return torch.zeros(nd, device=v.device, dtype=torch.float64).index_add_(0, d, v.double())

    def sharpe(v):
        s = daily(v)
        return float(s.mean() / s.std() * 252 ** 0.5) if nd > 1 and s.std() > 0 else 0.0
    nt = int(trade.sum())
    diff, mv = (logits[:, 0] - logits[:, 1]).double(), q[:, 0] != 0

    def rank(v):
        return v.argsort().argsort().double()
    ic = float(torch.corrcoef(torch.stack([rank(diff), rank(q[:, 0])]))[0, 1]) if len(a) > 2 and diff.std() > 0 else 0.0
    hit = ((diff > 0) == (q[:, 0] > 0)).float()
    top = mv & (diff.abs() >= diff.abs().sort().values[int(0.9 * (len(a) - 1))])

    def of_trades(v, f=torch.mean):
        return float(f(v[trade])) if nt else 0.0
    return {"n": len(a), "n_trades": nt, "traded": nt / max(len(a), 1), "buy": float((a == 0).sum() / max(nt, 1)),
            "days_traded": float((daily(trade.float()) > 0).double().mean()) if nd else 0.0,
            "net_bp": of_trades(x) * 1e4, "gross_bp": of_trades(gross) * 1e4, "median_bp": of_trades(x, torch.median) * 1e4,
            "win": of_trades((x > 0).float()), "win_gross": of_trades((gross > 0).float()), "per_trade": of_trades(got),
            "total_bp": float(x.sum() * 1e4), "total": float(got.sum()), "reward": float(got.mean()),
            "soft": float((logits.softmax(-1) * R).sum(-1).mean()),
            "ic": ic, "dir": float(hit[mv].mean()), "dir_top": float(hit[top].mean()),
            "sharpe": sharpe(got), "sharpe_bp": sharpe(x)}
