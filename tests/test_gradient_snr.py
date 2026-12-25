"""Unit tests of the gradient-SNR estimator (scripts/v2/gradient_snr_stats.py) on synthetic gradients: the spec's
section 9, items 1, 2 and the loss-scale part of 5. The tests on real data and the trainers' code (items 3-6) are
scripts/v2/gradient_snr_selftest.py, run on a GPU."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "v2"))
import gradient_snr_stats as G  # noqa: E402


def regression_grads(rng, p: int, sigma: float, s: float, B: int, K: int):
    """K batch gradients of 0.5 (y - x w)^2 at w = 0, B samples a batch: x ~ N(0, I_p), y = x beta + eps,
    ||beta|| = s, eps ~ N(0, sigma^2). A sample's gradient is -y x; the batch's their mean."""
    beta = rng.standard_normal(p)
    beta *= s / np.linalg.norm(beta)
    x = rng.standard_normal((K, B, p))
    y = x @ beta + sigma * rng.standard_normal((K, B))
    return -(y[..., None] * x).mean(1), beta


@pytest.mark.parametrize("p,sigma", [(2, 0.5), (8, 1.0), (16, 2.0)])
def test_gaussian_regression_noise_scale(p, sigma):
    """The theory's zero-initialisation noise scale p (1 + sigma^2 / s^2) + 1, within Monte Carlo error."""
    rng = np.random.default_rng(p * 100 + int(sigma * 10))
    s, B, K = 1.0, 4, 3000
    g, _ = regression_grads(rng, p, sigma, s, B, K)
    r = G.summarize(g @ g.T, B)
    truth = p * (1 + sigma ** 2 / s ** 2) + 1
    assert r["status"] == "resolved"
    assert abs(r["signal_power"] - s ** 2) < 4 * r["signal_se"]
    assert abs(r["noise_power"] - truth * s ** 2 / B) < 4 * r["noise_se"]
    assert r["rho_eff_ci_low"] * 0.8 < truth < r["rho_eff_ci_high"] * 1.25
    assert abs(r["rho_eff"] / truth - 1) < 0.35


def test_snr_grows_linearly_with_batch():
    rng = np.random.default_rng(7)
    snr = {}
    for B in (2, 8, 32):
        g, _ = regression_grads(rng, 8, 1.0, 1.0, B, 3000)
        snr[B] = G.summarize(g @ g.T, B)["snr"]
    assert snr[2] < snr[8] < snr[32]
    slope = np.polyfit(np.log([2, 8, 32]), np.log([snr[2], snr[8], snr[32]]), 1)[0]
    assert abs(slope - 1) < 0.15


def test_gram_streaming_pairs_agree():
    """The Gram formula, the spec's streaming (Welford) form, the explicit K-gradient formula and the mean of the
    distinct-pair dot products give the same S and V."""
    rng = np.random.default_rng(3)
    K, n = 40, 1000
    g = rng.standard_normal((K, n)) * 0.3 + rng.standard_normal(n) * 0.1
    S, V = G.s_v(g @ g.T)
    Sw, Vw = G.streaming(list(g))
    gbar = g.mean(0)
    Ve = ((g - gbar) ** 2).sum() / (K - 1)
    Se = gbar @ gbar - Ve / K
    pairs = np.mean([g[i] @ g[j] for i in range(K) for j in range(K) if i != j])
    for a in (Sw, Se, pairs):
        assert abs(a - S) < 1e-9 * max(1.0, abs(S))
    for a in (Vw, Ve):
        assert abs(a - V) < 1e-9 * V


def test_gram_class_matches_numpy():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    K, n = 20, 777
    g = rng.standard_normal((K, n)).astype(np.float32)
    acc = G.Gram(n, K, {"a": (0, 300), "b": (300, n)})
    for x in g:
        acc.add(torch.from_numpy(x))
    gd = g.astype(np.float64)
    assert np.allclose(acc.gram(), gd @ gd.T, rtol=1e-12, atol=1e-9)
    assert np.allclose(acc.gram("a") + acc.gram("b"), acc.gram(), rtol=1e-12, atol=1e-9)
    assert np.allclose(acc.mean().numpy(), g.mean(0), atol=1e-6)
    # S and V of disjoint blocks add up to the whole vector's
    Sa, Va = G.s_v(acc.gram("a"))
    Sb, Vb = G.s_v(acc.gram("b"))
    S, V = G.s_v(acc.gram())
    assert abs(Sa + Sb - S) < 1e-9 * max(1, abs(S)) and abs(Va + Vb - V) < 1e-9 * V


def test_jackknife_matches_explicit_leave_one_out():
    rng = np.random.default_rng(5)
    g = rng.standard_normal((12, 50)) + 0.2
    Q = g @ g.T
    Sj, Vj = G.jackknife(Q)
    for i in range(12):
        k = np.delete(np.arange(12), i)
        S, V = G.s_v(Q[np.ix_(k, k)])
        assert abs(S - Sj[i]) < 1e-10 and abs(V - Vj[i]) < 1e-10


def test_mean_zero_signal_unresolved():
    """Gradients with no mean: S_hat scatters around zero (negative about half the time), is never clamped, and is
    reported as 'signal unresolved' with no finite SNR lower bound or rho_eff upper bound."""
    rng = np.random.default_rng(11)
    negative = 0
    for rep in range(40):
        g = rng.standard_normal((64, 200))
        r = G.summarize(g @ g.T, 128)
        assert r["status"] == "signal unresolved", r
        assert r["signal_ci_low"] < 0 < r["signal_ci_high"] or r["signal_power"] <= 0
        assert np.isinf(r["rho_eff_ci_high"]) and np.isnan(r["rho_eff"])
        negative += r["signal_power"] < 0
    assert 8 <= negative <= 32                                  # unclamped: about half of them below zero


def test_zero_variance_and_undefined():
    g = np.ones((5, 3))
    assert G.summarize(g @ g.T, 1)["status"] == "zero variance"
    g = np.zeros((5, 3))
    assert G.summarize(g @ g.T, 1)["status"].startswith("undefined")


def test_ratios_invariant_to_loss_scale():
    """Multiplying the whole loss by a nonzero constant c multiplies every gradient by c: S and V by c^2, the
    SNR, the noise scale and the status not at all."""
    rng = np.random.default_rng(9)
    g, _ = regression_grads(rng, 4, 1.0, 1.0, 8, 500)
    a = G.summarize(g @ g.T, 8)
    for c in (-3.0, 1e-4, 250.0):
        b = G.summarize((c * g) @ (c * g).T, 8)
        assert b["status"] == a["status"]
        assert abs(b["snr"] / a["snr"] - 1) < 1e-9 and abs(b["rho_eff"] / a["rho_eff"] - 1) < 1e-9
        assert abs(b["signal_power"] / (c * c * a["signal_power"]) - 1) < 1e-9
