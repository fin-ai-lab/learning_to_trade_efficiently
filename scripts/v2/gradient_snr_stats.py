"""The gradient signal-to-noise estimator of the gradient-SNR probes (gradient_snr_probe.py), on its own: no data, no
GPU, so the unit tests (tests/test_gradient_snr.py) run anywhere.

K gradients G_1 .. G_K of one objective, each on an independent batch drawn by the training sampler, at fixed
weights. Everything here is a function of their Gram matrix Q (K x K, Q_ij = <G_i, G_j>, float64):

    mean      Gbar = sum_k G_k / K                            ||Gbar||^2 = sum(Q) / K^2
    noise     V_hat = sum_k ||G_k - Gbar||^2 / (K - 1)         = (trace(Q) - sum(Q) / K) / (K - 1)
    signal    S_hat = ||Gbar||^2 - V_hat / K                   = (sum(Q) - trace(Q)) / (K (K - 1)),
              the mean dot product over distinct pairs of draws: unbiased for ||E G||^2 (independent draws).

S_hat is NOT clamped: it can be negative, and is then reported as it is ("signal unresolved": its interval reaches
zero or it is <= 0 itself; the ratio is then not identified). SNR = S / V, NSR = V / S, rho_eff = B / SNR (the
effective noise scale, in the batch's units) only where the signal is resolved.

Uncertainty (Monte Carlo over the sampler, the training data fixed): the delete-one jackknife over the K draws, which
the Gram matrix gives exactly (removing draw i: sum(Q) - 2 sum_j Q_ij + Q_ii, trace(Q) - Q_ii), and as a check R
groups of K / R draws each with their own S and V (the group-level standard error). Intervals: estimate +- 1.96
jackknife standard errors; the SNR's from the jackknife of log(S / V) when every leave-one-out S is positive, else
the bounds [S_lo / V_hi, S_hi / V_lo] (S_lo > 0) -- with the signal unresolved the SNR has no lower bound and
rho_eff no upper one (reported as such, never as a finite number made up)."""
from __future__ import annotations

import math

import numpy as np

Z95 = 1.959963984540054


def s_v(Q) -> tuple[float, float]:
    """(S_hat, V_hat) of the Gram matrix Q of K >= 2 draws."""
    Q = np.asarray(Q, dtype=np.float64)
    K = len(Q)
    assert K >= 2 and Q.shape == (K, K)
    tot, tr = float(Q.sum()), float(np.trace(Q))
    return (tot - tr) / (K * (K - 1)), (tr - tot / K) / (K - 1)


def jackknife(Q) -> tuple[np.ndarray, np.ndarray]:
    """The K leave-one-out (S_hat, V_hat), each from the other K - 1 draws (K >= 3)."""
    Q = np.asarray(Q, dtype=np.float64)
    K = len(Q)
    assert K >= 3
    tot, tr, row, dg = float(Q.sum()), float(np.trace(Q)), Q.sum(1), np.diag(Q)
    t, d, k = tot - 2 * row + dg, tr - dg, K - 1
    return (t - d) / (k * (k - 1)), (d - t / k) / (k - 1)


def _jse(x) -> float:
    k = len(x)
    return float(math.sqrt((k - 1) / k * ((x - x.mean()) ** 2).sum()))


def groups(Q, R: int) -> tuple[np.ndarray, np.ndarray]:
    """S_hat and V_hat of R disjoint groups of consecutive draws (K // R each; the rest left out)."""
    Q = np.asarray(Q, dtype=np.float64)
    m = len(Q) // R
    out = [s_v(Q[r * m:(r + 1) * m, r * m:(r + 1) * m]) for r in range(R)] if m >= 2 else []
    return np.array([a for a, _ in out]), np.array([b for _, b in out])


def summarize(Q, B: float, R: int = 8) -> dict:
    """Everything the results table holds for one Gram matrix: the estimates, their jackknife standard errors and
    95% intervals, the group-level ones beside them, and the status (resolved / signal unresolved / ...).
    ``B``: the batch size, in whatever unit the row reports (days, or stock-days for a native sampler)."""
    Q = np.asarray(Q, dtype=np.float64)
    K = len(Q)
    S, V = s_v(Q)
    out = {"K": K, "signal_power": S, "noise_power": V, "mean_sq_norm": float(np.trace(Q)) / K,
           "mean_grad_sq_norm": float(Q.sum()) / K ** 2}
    Sj, Vj = jackknife(Q)
    se_s, se_v = _jse(Sj), _jse(Vj)
    out |= {"signal_se": se_s, "noise_se": se_v, "signal_ci_low": S - Z95 * se_s, "signal_ci_high": S + Z95 * se_s,
            "noise_ci_low": V - Z95 * se_v, "noise_ci_high": V + Z95 * se_v}
    gs, gv = groups(Q, R)
    if len(gs) >= 2:
        out |= {"R": len(gs), "signal_group_se": float(gs.std(ddof=1) / math.sqrt(len(gs))),
                "noise_group_se": float(gv.std(ddof=1) / math.sqrt(len(gv))),
                "signal_groups_positive": int((gs > 0).sum())}
    nan = float("nan")
    snr = nsr = rho = lo = hi = nan
    if V <= 0 and S <= 0:
        status = "undefined (no signal, no variance)"
    elif V <= 0:
        status, snr = "zero variance", float("inf")
    elif S <= 0 or out["signal_ci_low"] <= 0:
        status = "signal unresolved"
        hi = (out["signal_ci_high"] / out["noise_ci_low"] if out["noise_ci_low"] > 0 else float("inf")) \
            if out["signal_ci_high"] > 0 else 0.0              # the noise's interval reaching 0: no upper bound
        if S > 0:
            snr, nsr = S / V, V / S                       # given, but flagged: the interval reaches zero
    else:
        status = "resolved"
        snr, nsr = S / V, V / S
        if (Sj > 0).all() and (Vj > 0).all():
            lj = np.log(Sj / Vj)
            se = _jse(lj)
            lo, hi = snr * math.exp(-Z95 * se), snr * math.exp(Z95 * se)
        else:
            lo = out["signal_ci_low"] / out["noise_ci_high"] if out["noise_ci_high"] > 0 else nan
            hi = out["signal_ci_high"] / out["noise_ci_low"] if out["noise_ci_low"] > 0 else float("inf")
        rho = B / snr
    out |= {"snr": snr, "nsr": nsr, "rho_eff": rho, "snr_ci_low": lo if status == "resolved" else 0.0 if
            status == "signal unresolved" else nan, "snr_ci_high": hi, "status": status,
            "snr_db": 10 * math.log10(snr) if status == "resolved" else nan}
    # rho_eff = B / SNR: its interval is the SNR's turned over; unbounded above with the signal unresolved
    out["rho_eff_ci_low"] = B / hi if hi and hi > 0 and math.isfinite(hi) else nan
    out["rho_eff_ci_high"] = B / lo if status == "resolved" and lo > 0 else float("inf") if status == \
        "signal unresolved" else nan
    return out


class Gram:
    """Streaming Gram matrices of K gradients over named blocks of one flat parameter vector: add(g) with g the
    flat float32 gradient (CPU); every earlier gradient is kept (float32, on the CPU) so that each new one's dot
    products with them are exact (float64). ``blocks``: name -> (start, stop) of the flat vector; 'all' is added."""

    def __init__(self, n: int, kmax: int, blocks: dict | None = None):
        import torch
        self.torch = torch
        self.n, self.kmax, self.k = n, kmax, 0
        self.blocks = {"all": (0, n), **(blocks or {})}
        self.store = torch.empty((kmax, n), dtype=torch.float32)
        self.Q = {b: np.zeros((kmax, kmax)) for b in self.blocks}
        self.sum = torch.zeros(n, dtype=torch.float64)

    def add(self, g) -> None:
        torch = self.torch
        assert self.k < self.kmax and g.shape == (self.n,)
        g = g.detach().to("cpu", torch.float32)
        self.store[self.k] = g
        gd = g.double()
        k = self.k + 1
        sub = [b for b in self.blocks if b != "all"]
        part = sorted(self.blocks[b] for b in sub)          # blocks that tile the vector: 'all' is their sum
        tiled = bool(sub) and part[0][0] == 0 and part[-1][1] == self.n and all(
            x[1] == y[0] for x, y in zip(part, part[1:]))
        for b, (a, z) in self.blocks.items():
            if b == "all" and tiled:
                continue
            d = np.empty(k)
            for s in range(0, k, 16):                          # float64 dot products, 16 stored gradients at a time
                d[s:min(s + 16, k)] = (self.store[s:min(s + 16, k), a:z].double() @ gd[a:z]).numpy()
            self.Q[b][self.k, :k] = d
            self.Q[b][:k, self.k] = d
        if tiled:
            for i in range(k):
                self.Q["all"][self.k, i] = self.Q["all"][i, self.k] = sum(self.Q[b][self.k, i] for b in sub)
        self.sum += gd
        self.k = k

    def gram(self, b: str = "all") -> np.ndarray:
        return self.Q[b][:self.k, :self.k].copy()

    def mean(self):
        return (self.sum / max(self.k, 1)).float()


def streaming(grads):
    """The Welford form (mean, M2) over a list of gradient vectors (float64): (S_hat, V_hat) -- a check that
    the Gram route gives the same numbers."""
    mean, M2 = None, 0.0
    for k, g in enumerate(grads, 1):
        g = np.asarray(g, dtype=np.float64)
        if mean is None:
            mean = np.zeros_like(g)
        delta = g - mean
        mean = mean + delta / k
        M2 += float(delta @ (g - mean))
    K = len(grads)
    V = M2 / (K - 1)
    return float(mean @ mean) - V / K, V
