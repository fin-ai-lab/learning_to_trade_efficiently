"""The portfolio arithmetic of scripts/financial on a tiny synthetic year, worked by hand."""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "financial"))

import factors as FC  # noqa: E402
import portfolio as P  # noqa: E402
import regressions as RG  # noqa: E402

# Two days. Day 0: windows 3 and 4 (two names each); day 1: window 3 (three names, one not tradable).
DAYS = ["2015-01-02", "2015-01-05"]
N_DAY = [4, 3]
VIEW = [3, 3, 4, 4, 3, 3, 3]
TID = [0, 1, 0, 1, 0, 1, 2]
OK = [1, 1, 1, 1, 1, 1, 0]
RET = [10.0, -20.0, 5.0, 0.0, -8.0, 12.0, 0.0]          # bp
COST = [2.0, 4.0, 2.0, 4.0, 2.0, 2.0, 0.0]               # bp, in + out
# head sizes (two heads of one label), already in their own units (scale 1 below)
W = np.array([[1.0, -1.0, 0.5, 0.5, -2.0, 1.0, 0.0],
              [0.2, 0.0, 0.0, -0.4, 0.0, 0.2, 0.0]])


@pytest.fixture
def root(tmp_path):
    d = tmp_path / "dyn_2015"
    d.mkdir()
    arrays = {"days": np.array(DAYS), "n": np.array(N_DAY, np.int32), "shift": np.array([100, 500], np.int32),
              "view": np.array(VIEW, np.int8), "tickers": np.array(["AAA", "BBB", "CCC"]),
              "ticker_id": np.array(TID, np.int32), "ok": np.array(OK, bool),
              "ret_bp": np.array(RET, np.float32), "cost_bp": np.array(COST, np.float32),
              "w_x0": W.astype(np.float16)}
    for k, v in arrays.items():
        np.save(d / f"{k}.npy", v)
    wins = np.array([0, 0, 1, 1, 2, 2, 2])
    sh = []
    for w in W:
        x = (w * np.array(RET) - np.abs(w) * np.array(COST)) / 1e4
        Pw = np.bincount(wins, weights=x)
        sh.append(Pw.mean() / Pw.std(ddof=1) * np.sqrt(252 * 3 / 2))
    meta = {"year": 2015, "decisions": 7, "cost": "1 x each stock-day's measured share of the quoted spread",
            "scale": {"x0": [1.0, 1.0]}, "sharpe_win": {"x0": sh}, "sharpe_win_stored": {"x0": sh},
            "sharpe_win_trainer": {"x0": sh}, "share_traded": {"x0": [0.5, 0.5]},
            "min_size": {"x0": [0.0, 0.0]}}                     # no size is under the minimum position
    (d / "meta.json").write_text(json.dumps(meta))
    return tmp_path


ARM = P.Arm("Test", ("x0",), "tab:red", "o", "t")


def test_year_windows_and_profit(root):
    Y = P.Year(2015, root=root)
    assert Y.W == 3 and Y.D == 2
    assert list(Y.win) == [0, 0, 1, 1, 2, 2, 2]
    t_in, t_out = Y.window_seconds()
    assert list(t_in) == [100 + 2700 + 10, 100 + 3600 + 10, 500 + 2700 + 10]
    assert list(t_out) == [100 + 2700 + 899, 100 + 3600 + 899, 500 + 2700 + 899]
    x = Y.profit(W[0])
    assert x[0] == pytest.approx((10 - 2) / 1e4) and x[1] == pytest.approx((20 - 4) / 1e4)
    assert x[4] == pytest.approx((16 - 4) / 1e4)


def test_sharpe_matches_meta(root):
    T = P.year_portfolio(2015, arms=(ARM,), root=root)
    h = T["heads"]
    assert np.allclose(h.sharpe_win, h.sharpe_win_meta, atol=1e-9)


def test_arm_normalisation_and_capital(root):
    T = P.year_portfolio(2015, arms=(ARM,), root=root)
    g0 = (2.0 + 1.0 + 3.0) / 3                               # head 0: window gross 2, 1, 3
    g1 = (0.2 + 0.4 + 0.2) / 3
    w = (W[0] / g0 + W[1] / g1) / 2
    win = T["windows"]
    gross = [abs(w[:2]).sum(), abs(w[2:4]).sum(), abs(w[4:]).sum()]
    assert np.allclose(win.gross, gross)
    assert np.allclose(win.net, [w[:2].sum(), w[2:4].sum(), w[4:].sum()])
    assert T["year"].cap_max.iloc[0] == pytest.approx(max(gross))
    prof = (w * np.array(RET) - np.abs(w) * np.array(COST)) / 1e4
    assert np.allclose(win.profit, [prof[:2].sum(), prof[2:4].sum(), prof[4:].sum()])
    names = T["names"].set_index("ticker")
    assert names.loc["AAA", "profit"] == pytest.approx(prof[[0, 2, 4]].sum())


def test_long_only_subset_is_the_bought_part_of_the_full_portfolio(root, monkeypatch):
    full = P.year_portfolio(2015, arms=(ARM,), root=root)
    monkeypatch.setattr(P, "SUBSET", "long")
    T = P.year_portfolio(2015, arms=(ARM,), root=root)
    g0, g1 = (2.0 + 1.0 + 3.0) / 3, (0.2 + 0.4 + 0.2) / 3    # the heads' scales come from their FULL sizes
    w = np.clip((W[0] / g0 + W[1] / g1) / 2, 0, None)
    win = T["windows"]
    assert np.allclose(win.gross, [w[:2].sum(), w[2:4].sum(), w[4:].sum()]) and np.allclose(win.net, win.gross)
    assert (win.gross <= full["windows"].gross + 1e-12).all() and win.gross.sum() < full["windows"].gross.sum()
    prof = (w * np.array(RET) - w * np.array(COST)) / 1e4
    assert np.allclose(win.profit, [prof[:2].sum(), prof[2:4].sum(), prof[4:].sum()])
    assert T["year"].cap_max.iloc[0] == pytest.approx(win.gross.max())
    assert np.allclose(T["heads"].sharpe_win, full["heads"].sharpe_win)          # the check stays on full positions
    assert T["year"].kept_size.iloc[0] == pytest.approx(win.gross.sum() / full["windows"].gross.sum())
    assert full["year"].kept_size.iloc[0] == pytest.approx(1.0)
    assert (T["windows"].decisions == full["windows"].decisions).all()           # long only keeps every decision


def test_daily_returns_and_zero_days(root):
    T = P.year_portfolio(2015, arms=(ARM,), root=root)
    cal = pd.DatetimeIndex(["2015-01-02", "2015-01-05", "2015-01-06"])
    d = P.daily_returns(T["windows"], T["year"], cal, "max")
    cap = T["year"].cap_max.iloc[0]
    p = T["windows"].profit.to_numpy()
    assert d["Test"].tolist() == pytest.approx([(p[0] + p[1]) / cap, p[2] / cap, 0.0])
    v = P.daily_returns(T["windows"], T["year"], cal[:2], "vol10")["Test"]
    assert v.std(ddof=1) * np.sqrt(252) == pytest.approx(0.10)


def test_open_positions(root):
    T = P.year_portfolio(2015, arms=(ARM,), root=root)
    win = T["windows"]
    # window 0: arm sizes w0, w1 of the two names; both needed for 99% unless one carries >= 99% alone
    assert (win.open <= win.decisions).all()
    assert win.open.iloc[2] == 2                              # day 1: the untradable name (size 0) is never open
    assert win.open_long.iloc[2] + win.open_short.iloc[2] == win.open.iloc[2]


def test_open_positions_threshold():
    """99% rule: sizes 100, 1, 0.5 -> 100 carries 98.5% (< 99%), so the second name is needed: 2 open."""
    class Y:
        win = np.array([0, 0, 0])
        W = 1
    w = np.array([100.0, -1.0, 0.5])
    g = np.array([101.5])
    o = P.open_positions(Y, w, 101.5, g)
    assert o["open"][0] == 2 and o["open_long"][0] == 1 and o["open_short"][0] == 1
    assert o["eff"][0] == pytest.approx(101.5 ** 2 / (100 ** 2 + 1 + 0.25))
    o = P.open_positions(Y, w, 101.5 / 0.009, g)              # window below 1% of capital: nothing open
    assert o["open"][0] == 0 and not o["traded"][0]


def test_newey_west_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(0)
    n = 500
    X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"])
    e = np.convolve(rng.normal(size=n + 3), [1, 0.5, 0.3, 0.2], "valid")
    y = 0.1 + X.a * 0.5 - X.b * 0.2 + e
    f = RG.ols_nw(y, X, lags=5)
    r = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": True})
    assert np.allclose(f.params.to_numpy(), r.params.to_numpy())
    assert np.allclose(f.se.to_numpy(), r.bse.to_numpy())
    assert f.r2 == pytest.approx(r.rsquared) and f.r2_adj == pytest.approx(r.rsquared_adj)


def test_rf_versions_differ_by_rf():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(1)
    F = pd.DataFrame(rng.normal(0, 0.01, (300, 1)), index=idx, columns=["Mkt-RF"])
    F["RF"] = 0.0002
    r = pd.Series(rng.normal(0.001, 0.002, 300), index=idx)
    a = RG.ols_nw(RG.excess(r, F, "literal"), F[["Mkt-RF"]]).params["alpha"]
    b = RG.ols_nw(RG.excess(r, F, "tbill"), F[["Mkt-RF"]]).params["alpha"]
    assert b - a == pytest.approx(0.0002)


def test_french_parser(tmp_path):
    text = ("Header line\nmore text\n\n,Mkt-RF,SMB,RF\n20150102,  -0.12,   0.50,    0.01\n"
            "20150105,   1.00,  -0.25,    0.00\n\nCopyright 2026\n")
    z = tmp_path / "f.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("f.csv", text)
    df = FC._read_french(z)
    assert list(df.columns) == ["Mkt-RF", "SMB", "RF"]
    assert df.loc["2015-01-02", "Mkt-RF"] == pytest.approx(-0.0012)        # percent -> decimal
    assert len(df) == 2


def test_minute_corr_finds_a_shifted_clock(monkeypatch):
    """The clock check of IWM's 1 Hz mid: the same path gives ~1 at lag 0; a path 240 s early gives ~0 at lag 0
    and ~1 at the lag that undoes the shift (the defect of the older IWM file the code review found)."""
    import checks as CK
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 1e-4, FC.SECONDS + 240))
    monkeypatch.setattr(CK, "vti_logmid", lambda d: x[240:].copy())
    monkeypatch.setattr(FC, "iwm_logmid", lambda d: x[240:].copy())
    assert CK.minute_corr(["d"]).lag0.iloc[0] > 0.999
    monkeypatch.setattr(FC, "iwm_logmid", lambda d: x[:FC.SECONDS].copy())     # row j = market second j - 240
    c = CK.minute_corr(["d"], lags=(0, -240))
    assert abs(c.lag0.iloc[0]) < 0.2 and c["lag-240"].iloc[0] > 0.999


@pytest.mark.parametrize("date", ["2015-02-10", "2015-06-08"])                  # standard time, daylight time
def test_iwm_1hz_is_on_the_market_clock(date, tmp_path, monkeypatch):
    """On real days IWM's one-minute returns move with VTI's at the same minute (needs the raw data)."""
    import checks as CK
    from causal_fwm import paths
    raw = paths.RAW / date[:4] / date[5:7] / f"{date}.parquet"
    if not raw.exists() or not Path(f"{CK.VTI_1HZ}_logmid.npy").exists():
        pytest.skip("the raw 1 Hz snapshots or the VTI 1 Hz mid are not on this machine")
    monkeypatch.setattr(FC, "OUT", tmp_path)
    assert CK.minute_corr([date]).lag0.iloc[0] > 0.6


def test_arms_are_the_three_named_arms():
    """The report's arms, in legend order, with the names, colours and markers of the paper's figures."""
    assert [(a.name, a.color, a.marker) for a in P.ARMS] == [
        ("World Model", "tab:red", "o"), ("Frozen Return", "tab:green", "^"), ("Supervised (Sharpe)", "tab:blue", "s")]
    assert P.ARMS[2].labels == ("sup_f0", "sup_f1", "sup_f2")
    assert len({a.short for a in P.ARMS}) == len(P.ARMS)


def test_single_head_labels_make_an_arm(root):
    """An arm of one-head labels (the supervised runs: w_<label>.npy of shape (1, N)) is the same equal-weighted
    average of normalised heads as an arm of a two-head label."""
    d = root / "dyn_2015"
    meta = json.loads((d / "meta.json").read_text())
    for i, lab in enumerate(("s0", "s1")):
        np.save(d / f"w_{lab}.npy", W[i:i + 1].astype(np.float16) / 2)          # stored over a scale of 2
        for k in ("sharpe_win", "sharpe_win_stored", "sharpe_win_trainer", "share_traded"):
            meta[k][lab] = [meta[k]["x0"][i]]
        meta["scale"][lab] = [2.0]
        meta["min_size"][lab] = [0.0]
    (d / "meta.json").write_text(json.dumps(meta))
    one = P.Arm("One", ("s0", "s1"), "tab:blue", "s", "o")
    T = P.year_portfolio(2015, arms=(ARM, one), root=root)
    h = T["heads"]
    assert (h.groupby("arm").size() == 2).all()
    assert np.allclose(h.sharpe_win, h.sharpe_win_meta, atol=1e-9)
    a, b = (T["windows"][T["windows"].arm == n] for n in ("Test", "One"))
    for c in ("gross", "net", "profit", "open"):
        assert np.allclose(a[c].to_numpy(), b[c].to_numpy())


def test_decision_order():
    """dump_positions.decision_order: a model's decisions put in the written order, or refused when they differ."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "v2"))
    pytest.importorskip("torch")
    import dump_positions as DP
    key0 = np.array([7, 3, 11, 5])
    key = np.array([11, 5, 7, 3])
    perm = DP.decision_order(key0, key)
    assert (key[perm] == key0).all()
    for bad in (np.array([11, 5, 7]), np.array([11, 5, 7, 4]), np.array([11, 5, 7, -1]), np.array([11, 5, 7, 3, 3])):
        with pytest.raises(ValueError):
            DP.decision_order(key0, bad)


def test_minimum_position(root):
    """A size under the head's minimum position is no trade: head_sizes sets it to 0 (the stored sizes on request),
    the arm is built from what is left, and the check against meta.json stays on the stored sizes."""
    d = root / "dyn_2015"
    meta = json.loads((d / "meta.json").read_text())
    meta["min_size"]["x0"] = [1.0, 0.3]
    (d / "meta.json").write_text(json.dumps(meta))
    Y = P.Year(2015, root=root)
    S = W.astype(np.float16).astype(np.float64)                 # as stored
    assert np.allclose(Y.head_sizes("x0", stored=True), S)
    cut = Y.head_sizes("x0")
    assert np.allclose(cut[0], np.where(np.abs(S[0]) >= 1.0, S[0], 0)) and np.allclose(cut[1], np.where(np.abs(S[1]) >= 0.3, S[1], 0))
    assert (cut != 0).sum(1).tolist() == [4, 1]
    w, heads = P.arm_sizes(Y, ARM)
    want = sum(c / Y.by_window(np.abs(c)).mean() for c in cut) / 2
    assert np.allclose(w, want)
    assert np.allclose([h["sharpe_win"] for h in heads], meta["sharpe_win"]["x0"], atol=1e-9)
    assert [h["traded_part"] for h in heads] == [pytest.approx((c != 0).mean()) for c in cut]
