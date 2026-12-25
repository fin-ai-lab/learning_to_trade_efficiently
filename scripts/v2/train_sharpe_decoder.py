"""The policy head: a trade-sizing MLP on a frozen model's features, trained on the Sharpe ratio of the 15-minute
windows' profits after costs and graded on the test year.

    uv run scripts/v2/train_sharpe_decoder.py --run RUN --test-years 2014 --copies shift2 shift3 shift4 \
                                              --pool shift5 shift6 ... shift10

THE DEFAULTS ARE THE REPORTED POLICY HEAD (a fold passes its run, its test year and the shifted sets its features
were dumped on): fitted on the 5 calendar years before the test year, 2,000 steps of 128 whole days, Adam at 1e-3 on
a cosine, minus the Sharpe ratio of the batch's 15-minute windows as the loss (--loss sharpe --bucket 1), the cost
each stock-day's trades were measured to pay (the quoted spread times the stock-day's share of it paid, paths.EFQ,
--efq 1; --efq-by none: a flat share --efq of the quoted spread for every decision) that rises from 0 over the
first tenth of the steps (--ramp 0.1), started at the return ridge (--init ridge), 3 seeds, an MLP of two hidden
layers of 256. --save-models keeps the trained heads' weights (<name>_models.pt beside the result).

Every labelled 15-minute window of every stock-day is a decision: one signed SIZE w (its sign the direction, 0 no
trade) of trade_rewards.py's round trip -- in 10 seconds after the window's start, out at its end, hedged with VTI,
a share EFQ of the quoted half-spread paid each way:

    profit of a decision  =  w ret - EFQ (hs_in + hs_out) |w|            (bp x size)
    profit of a window    =  the sum over every stock's decisions in it

The reported grade is the Sharpe ratio of the 15-minute windows' profits on the test year (sharpe_win; the clock
hours' and the days' are in the result beside it), with the share of windows traded. The head is TRAINED on minus
the Sharpe ratio of the profits of the 15-minute windows of a batch of whole days (--bucket 4: of the clock hours;
--loss mv: mean - variance / 2 instead).

WALK FORWARD. For each test year Y everything fitted -- the features' standardisation, the return ridge, the side
inputs' scales, the head -- is fitted on the --train-years calendar years before Y and graded on Y; nothing is
chosen on Y (the head is the one after --steps steps; its trajectory on Y is printed). The encoder and the
predictor are frozen and were trained on the same 5 years, so the test year is after everything. --own-until is
the last year the predictor trained on (read from the run): a test year up to it is marked and pooled apart.

What the head reads, all known before the trade: the features (ridge_wm_latent.py --eval --dump's, standardised,
the mean of the (day, window) cell removed as in the ridge's fit), the log quoted half-spread and log trailing
volatility before the trade, the time of day, and EFQ. Its size:

    w  =  k exp(s) [ridge(x) (1 + u) + sd(ridge) v] / (trailing volatility / its median)       (u, v, s): an MLP of the inputs

--init ridge: ridge = the window's return ridge (the cells' normal scores of the traded return on the features) and
the MLP's last layer starts at zero, so training starts AT "size = the return forecast over the stock's volatility",
at the scale k that is best for it without costs. --ramp F: EFQ rises linearly from 0 to --efq over the first F of
the steps.

--hedge none: no VTI hedge, in training and in the grade (the name gains _nohedge); --alt-grade grades a hedged
run without the hedge too.

Prints per test year the ridge's IC against the traded return, the simple rules' panels (size = the forecast's
sign, the forecast, the forecast over volatility; each at its best scale without costs on the training window) and
the head's; then the years side by side and pooled. Writes DATA/v2/sharpe_decoder/<run>_<name>.json and the
windows' profits (.npz).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import flops as FL
from causal_fwm import paths

COMP = ("ret", "hs_in", "hs_out", "hs_pre", "rv_pre")
HOURS, PER_YEAR, CHUNK = 7, 252 * 7, 4_000_000
RULES = ("the forecast's sign", "the forecast", "the forecast / volatility")


def cost_setting(efq, efq_by, own=None):
    """--efq and --efq-by as given (None: not given) -> (the share charged, the table's directory or None).

    The default is the DYNAMIC EFQ, the cost of every reported result: each decision's quoted spread
    times its stock-day's measured share of the spread paid (paths.EFQ), whole (--efq 1). --efq-by none: a flat share
    of the quoted spread, --efq of it (0.5 unless given). --efq alone is
    refused: it could be a share of the quoted spread or of the measured cost, and a command line must not run at
    another cost unseen. ``own`` -- a finished model's (share, directory) -- stands in when neither is given: a model
    graded again is charged what it was trained on, and its table is paths.EFQ when the directory it names is
    another machine's."""
    if efq is not None and efq_by is None:
        raise SystemExit(f"--efq {efq} without --efq-by: name the cost with it -- --efq-by none (a flat {efq} of the "
                         "quoted spread) or the table's directory (that "
                         f"share of the measured cost; the default table is {paths.EFQ})")
    if efq is None and efq_by is None and own is not None:
        efq, efq_by = own[0], own[1] or "none"
        if efq_by != "none" and not Path(efq_by).is_dir():
            efq_by = None
    by = None if isinstance(efq_by, str) and efq_by.lower() == "none" else str(efq_by or paths.EFQ)
    return (float(efq) if efq is not None else 1.0 if by else 0.5), by


class EfqBy:
    """--efq-by: the share of the quoted spread that each stock-day's trades paid (efq_table.py's files,
    <path>/efq_<year>.parquet: date, ticker, efq -- the day's dollar-weighted effective spread over its time-weighted
    quoted spread, from WRDS Intraday Indicators, clipped). of(day, tickers) -> (efq, found) per ticker: a stock-day
    that is not in the table gets the day's median over the stocks that are (found 0)."""

    def __init__(self, path, years):
        import pandas as pd
        self.t = {}
        for y in sorted({int(v) for v in years}):
            d = pd.read_parquet(Path(path) / f"efq_{y}.parquet")
            for day, g in d.groupby("date", sort=False):
                tk = g.ticker.to_numpy().astype(str)
                o = np.argsort(tk)
                self.t[str(day)] = (tk[o], g.efq.to_numpy(np.float32)[o])

    def of(self, day, tickers):
        tk, e = self.t[str(day)]
        tickers = np.asarray(tickers).astype(str)
        j = np.searchsorted(tk, tickers).clip(max=len(tk) - 1)
        hit = tk[j] == tickers
        return np.where(hit, e[j], np.median(e)).astype(np.float32), hit.astype(np.float32)


def components(c, row, view, by, day) -> np.ndarray:
    """A day file's trade components (COMP) of the decisions (row, view); with ``by`` two more columns, the
    stock-day's measured EFQ and whether the table had it."""
    v = np.stack([c[k][row, view] for k in COMP], 1)
    if by is None:
        return v
    e, hit = by.of(day, c["tickers"])
    return np.concatenate([v, e[row, None], hit[row, None]], 1)


def market_windows(days) -> np.ndarray:
    """VTI's log mid return over each window's round trip (rows 900 v + ENTRY to 900 v + 899: what
    trade_rewards.components takes off the stock's), bp: (days, 32) float32, NaN where VTI has no quote."""
    from trade_rewards import ENTRY, VIEW
    from train_wm_e2e import market_logmid
    out = np.full((len(days), 32), np.nan, np.float32)
    for i, d in enumerate(days):
        lm = market_logmid(str(d))
        if lm is not None:
            v = np.arange(len(lm) // VIEW)
            out[i, :len(v)] = (lm[VIEW * v + VIEW - 1] - lm[VIEW * v + ENTRY]) * 1e4
    return out


class Store:
    """Every dumped sequence (ridge_wm_latent.py --eval --dump, all the periods dumped) and its trade components, on
    the GPU: x (N, k) f16 the ridge's features as dumped (this one in memory, not on the GPU); ret, cost (the whole quoted spread, in + out): bp, 0 where
    a component is missing (ok False: the size is set to 0 there); ls, lv: log half-spread and log volatility before
    the trade; day, view, hour = day x 7 + view // 4; year (per day). ``stats``: also st (N, 8), the normaliser of the
    last view read before the trade (train_wm_latent.stat_feats of the encoder's cache: the price level and scale,
    the book-size, volume and trade-count means and scales that view was normalised by). ``hedge`` none: ret is the
    stock's own return (VTI's over the round trip added back) and ret_alt the hedged one; ``both`` with the hedge:
    ret_alt is the unhedged one (None otherwise).

    A run on shifted windows (its encoder cache is an augmented copy, <encoder>__shift1: build_view_latents.py --aug
    shift): the trade components are the moved windows', read from the cache's own files; view // 4 is then four
    consecutive windows, not a clock hour. ``copies`` (names: shift2 ...): the forecasts dumped on those copies of
    the training days (ridge_wm_latent.py --eval --dump --cache NAME) are more training days, laid out BEFORE the
    cache's own (nc of them; days and year are then increasing within a copy only) -- a Fold trains on all of them.

    ``only`` (a dump's years, "2022-2022"): that dump alone, of all the run's (grade_sharpe_decoder.py: a year after
    the fold's test year).

    Compute (flops.py): fl_pred, the FLOPs of the predictor's training (its last.pt), and fl_day, per dumped day, of
    its forward passes for that day's forecasts (the dump) -- None / NaN for files without a count.

    ``efq_by`` (a directory of efq_table.py's files): cost is each decision's quoted spread TIMES its stock-day's
    measured share of the spread paid (EfqBy), so that --efq 1 charges what that stock's trades paid that day;
    efq_note: the share of decisions whose stock-day was in the table and the mean share charged, by year."""

    def __init__(self, run_dir, ridge: str, dev, stats: bool = False, hedge: str = "vti", both: bool = False,
                 copies=(), only: str | None = None, efq_by=None):
        cache, enc, self.fl_pred = paths.DATA / "v2" / "view_latents", None, None
        if (run_dir / "last.pt").exists():
            ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
            enc, self.fl_pred = ck["enc_name"], ck.get("flops", {}).get("train")       # None: trained before the count
            del ck
        assert not copies or enc, "--copies: the run's last.pt names the cache they are copies of"
        self.enc = enc
        own = cache / enc if enc and "__" in enc else None          # a copy itself: its windows' trades are in it
        assert own is None or (hedge == "vti" and not both), "shifted windows: VTI's returns are the grid's"
        stems, src, self.nc = [], [], 0
        for c in (*copies, None):
            tag = ridge + (f"__{c}" if c else "")
            g = sorted(p.stem for p in run_dir.glob(f"pred_{tag}_*.npz")
                       if re.fullmatch(rf"pred_{re.escape(tag)}_\d{{4}}-\d{{4}}", p.stem)
                       and (only is None or p.stem.endswith(f"_{only}")))
            assert g, f"no forecasts pred_{tag}_<years>.npz in {run_dir}"
            dd = np.concatenate([np.load(run_dir / f"{s}.npz")["day"] for s in g])
            assert (dd[1:] > dd[:-1]).all(), f"the dumps overlap: {g}"
            d = cache / f"{enc.split('__')[0]}__{c}" if c else own
            assert d != own or not c, f"--copies {c}: the run's own cache"
            src += [(d or paths.DATA / "v2" / "view_rewards") / f"{x}.npz" for x in dd]
            stems += g
            self.nc += len(dd) if c else 0
        P = [np.load(run_dir / f"{s}.npz") for s in stems]
        self.days = np.concatenate([p["day"] for p in P])
        self.fl_day = np.concatenate([p["flops"] if "flops" in p.files else np.full(len(p["day"]), np.nan) for p in P])
        n = np.concatenate([p["n"] for p in P])
        row, view = (np.concatenate([p[k] for p in P]).astype(np.int64) for k in ("row", "view"))
        self.off_np = np.concatenate([[0], np.cumsum(n)])
        N, off = len(row), self.off_np
        self.by = by = EfqBy(efq_by, {d[:4] for d in self.days}) if efq_by else None

        def read(i):
            with np.load(src[i]) as c:
                a = slice(off[i], off[i + 1])
                return components(c, row[a], view[a], by, self.days[i])
        with ThreadPoolExecutor(16) as ex:
            q = torch.from_numpy(np.concatenate(list(ex.map(read, range(len(self.days)))))).to(dev)
        xs = [np.load(run_dir / f"{s}_x.npy", mmap_mode="r") for s in stems]
        self.x = torch.empty((N, xs[0].shape[1]), dtype=torch.float16)          # in memory: a fold puts its own years
        o = 0                                                                   # on the GPU (Fold.xd), not all 16
        for x in xs:
            for s in range(0, len(x), CHUNK):
                b = np.array(x[s:s + CHUNK])
                self.x[o:o + len(b)] = torch.from_numpy(b)
                o += len(b)
        assert o == N
        self.dev = dev
        self.n, self.off = torch.from_numpy(n).to(dev), torch.from_numpy(off).to(dev)
        self.day = torch.repeat_interleave(torch.arange(len(n), device=dev), self.n)
        self.view = torch.from_numpy(view).to(dev)
        self.hour = self.day * HOURS + self.view // 4
        self.ok = torch.isfinite(q[:, :5]).all(1) & (q[:, 3] > 0) & (q[:, 4] > 0)
        self.ret = (q[:, 0] * 1e4).nan_to_num(0.0) * self.ok
        self.cost = ((q[:, 1] + q[:, 2]) * 1e4).nan_to_num(0.0) * self.ok
        if by is not None:
            self.cost = self.cost * q[:, 5]
        self.ret_alt = None
        if hedge == "none" or both:
            m = torch.from_numpy(market_windows(self.days)).to(dev)[self.day, self.view]
            assert bool(torch.isfinite(m[self.ok]).all()), "a decision with a hedged return and no VTI return"
            raw = (self.ret + m.nan_to_num(0.0)) * self.ok
            self.ret, self.ret_alt = (raw, self.ret) if hedge == "none" else (self.ret, raw)
        self.ls, self.lv = (q[:, c].nan_to_num(1e-6).clamp_min(1e-6).log() for c in (3, 4))
        self.rv = q[:, 4].nan_to_num(1e-6).clamp_min(1e-6)
        self.st = None
        if stats:
            from train_wm_latent import CACHE, stat_feats
            assert not copies, "--stats: not with --copies"

            def read_stats(i):
                with np.load(CACHE / enc / f"{self.days[i]}.npz") as c:
                    a = slice(off[i], off[i + 1])
                    return c["stats"][row[a], view[a] - 1]
            with ThreadPoolExecutor(16) as ex:
                self.st = stat_feats(torch.from_numpy(np.concatenate(list(ex.map(read_stats, range(len(self.days))))))
                                     ).float().to(dev)
        self.year = np.array([int(d[:4]) for d in self.days])
        self.efq_note = None
        if by is not None:                                      # by year, over the decisions that can be traded
            yr, w = torch.from_numpy(self.year).to(dev)[self.day], (q[:, 1] + q[:, 2]).nan_to_num(0.0) * self.ok
            found = float(q[:, 6][self.ok].mean())
            assert found > 0.98, f"--efq-by: only {found:.1%} of the decisions' stock-days are in the table"
            self.efq_note = f"{found:.2%} of the decisions' stock-days in the table; mean share (spread-weighted) by year: " + ", ".join(
                f"{y} {float(q[:, 5][(yr == y) & self.ok].mean()):.3f} ({float((q[:, 5] * w)[yr == y].sum() / w[yr == y].sum()):.3f})"
                for y in sorted(set(self.year.tolist())))


def ranks(v, cell):
    """Each element's rank (from 0) within its cell, and its cell's size."""
    o = torch.argsort(v)
    o = o[torch.argsort(cell[o], stable=True)]
    cs = cell[o]
    r = torch.empty_like(o)
    r[o] = torch.arange(len(o), device=v.device) - torch.searchsorted(cs, cs)
    return r, torch.bincount(cell)[cell]


def ic(p, y, cell, nd: int):
    """The mean over days, and its standard error, of the day's mean within-cell rank correlation of p and y (cell =
    day x 32 + view, days from 0; cells of 5 or more)."""
    (rp, c), (ry, _) = ranks(p, cell), ranks(y, cell)
    m = (c - 1) / 2
    num = torch.zeros(nd * 32, dtype=torch.float64, device=p.device).index_add_(0, cell, ((rp - m) * (ry - m)).double())
    cnt = torch.bincount(cell, minlength=nd * 32).double()
    good = cnt >= 5
    rho = (num / (cnt * (cnt * cnt - 1) / 12).clamp_min(1))[good]
    d = torch.arange(nd * 32, device=p.device)[good] // 32
    k = torch.bincount(d, minlength=nd).double()
    v = (torch.zeros(nd, dtype=torch.float64, device=p.device).index_add_(0, d, rho) / k.clamp_min(1))[k > 0]
    return float(v.mean()), float(v.std() / len(v) ** 0.5)


def hours(x, hour, nh: int):
    """The sum of x by hour, over the hours that have a decision."""
    P = torch.zeros(nh, device=x.device, dtype=x.dtype).index_add_(0, hour, x)
    return P[torch.bincount(hour, minlength=nh) > 0]


def grade(w, ret, cost, hour, day, nh: int, nd: int, efq: float, ref=None, win=None):
    """Sizes ``w`` (0 where there is no trade) on decisions with return ``ret`` and whole quoted spread ``cost`` (bp),
    in hours ``hour`` (< nh) of days ``day`` (< nd), graded. sharpe / sharpe_day: of the hours' / days' summed profit,
    annualised; gross_bp, cost_bp, net_bp: per unit of size traded; win: the share of size on trades that make money
    after costs; eff: the effective share of decisions traded, (sum |w|)^2 / (N sum w^2) (equal sizes on a share x of
    them: x); big: the share with |w| over a tenth of the sizes' root mean square; size: sum |w| over ``ref`` (the
    reference sizes' sum |w|). ``win``: each decision's 15-minute window (any id) -> sharpe_win too, of the windows'
    summed profit, annualised by the windows a day that have a decision. Also the hours' profits.

    The sides: long, the share of size on buys (sum of w > 0 over sum |w|), and net = sum w / sum |w| = 2 long - 1,
    the mean size over the mean |size| (the sizes' own scale means nothing: the Sharpe loss does not see it; mean_w
    and mean_abs are those two means as they are); long_n: the share of buys among the decisions counted in big;
    net_long, net_short: net_bp of the buys and of the sells alone; with ``win``, net_win: sum over the windows of
    |sum w| over sum |w| -- how one-sided a window's sizes are (1: every window all buys or all sells; a year can
    be balanced, net 0, with every window one-sided)."""
    w = w.double()
    a, ret, cost = w.abs(), ret.double(), cost.double()
    x = w * ret - efq * cost * a
    P, Pd = hours(x, hour, nh), hours(x, day, nd)
    tot = float(a.sum()) or 1.0
    out = {"sharpe": float(P.mean() / P.std() * PER_YEAR ** 0.5) if P.std() > 0 else 0.0,
           "sharpe_day": float(Pd.mean() / Pd.std() * 252 ** 0.5) if Pd.std() > 0 else 0.0,
           "gross_bp": float((w * ret).sum()) / tot, "cost_bp": float(efq * (cost * a).sum()) / tot,
           "net_bp": float(x.sum()) / tot,
           "win": float((a * (torch.sign(w) * ret > efq * cost)).sum()) / tot,
           "eff": float(a.sum() ** 2 / (len(w) * (w * w).sum()).clamp_min(1e-300)),
           "big": float((a > 0.1 * (w * w).mean().sqrt()).float().mean())}
    lg, bm = w > 0, a > 0.1 * (w * w).mean().sqrt()
    pos = float(a[lg].sum())
    out |= {"long": pos / tot, "net": float(w.sum()) / tot, "mean_w": float(w.mean()), "mean_abs": float(a.mean()),
            "long_n": float((lg & bm).sum()) / max(float(bm.sum()), 1.0),
            "net_long": float(x[lg].sum()) / (pos or 1.0), "net_short": float(x[w < 0].sum()) / ((tot - pos) or 1.0)}
    if ref is not None:
        out["size"] = tot / ref
    if win is not None:
        u, inv = torch.unique(win, return_inverse=True)
        out["net_win"] = float(torch.zeros(len(u), device=x.device, dtype=x.dtype).index_add_(0, inv, w).abs().sum()) / tot
        Pw = torch.zeros(len(u), device=x.device, dtype=x.dtype).index_add_(0, inv, x)
        out["sharpe_win"] = float(Pw.mean() / Pw.std() * (252 * len(Pw) / max(len(Pd), 1)) ** 0.5) if Pw.std() > 0 else 0.0
    return out, P.cpu().numpy()


class Fold:
    """A test year and the ``T`` calendar years before it: rows [a0, a1) train, [a1, a2) test. ``frac`` < 1:
    everything fitted is fitted on that share of the training days alone (train_wm_latent.label_days; tdays: their
    indices, trm: their rows among [a0, a1)). xd: the features
    standardised by the training rows, clipped, the cell's mean removed (f16); p: the training rows' return ridge of
    them; side (n, 4); rv: trailing volatility over its training median; scale[r]: rule r's best scale without costs
    on the training rows (the last rule is the decoder's warm start). A Store with copies (S.nc days before the
    cache's own): they are training days too, each a day of its own -- the copies' days must be the fold's training
    days and no others."""

    def __init__(self, S: Store, year: int, T: int, alpha: float, static=None, frac: float = 1.0, frac_seed: int = 0):
        nc = S.nc
        d0, d1, d2 = (nc + int(np.searchsorted(S.year[nc:], y)) for y in (year - T, year, year + 1))
        skip = d1 == d0 or d2 == d1 or S.year[d0] != year - T
        if nc and not skip:
            assert d0 == nc and frac == 1, "--copies: the dumps hold one fold, fitted on all its days"
            own = S.days[d0:d1]
            assert nc % len(own) == 0 and (S.days[:nc].reshape(-1, len(own)) == own).all(), \
                "--copies: a copy's days are not the fold's training days"
            d0 = 0
        a0, a1, a2 = (int(S.off_np[d]) for d in (d0, d1, d2))
        self.S, self.year, self.d, self.a = S, year, (d0, d1, d2), (a0, a1, a2)
        if skip:
            return
        dev, k = S.dev, S.x.shape[1]
        self.tdays = np.arange(d0, d1)
        if frac < 1:
            from train_wm_latent import label_days
            keep = set(label_days([str(d) for d in S.days[d0:d1]], frac, frac_seed))
            self.tdays = np.array([d for d in range(d0, d1) if str(S.days[d]) in keep])
        on = torch.zeros(len(S.days), dtype=torch.bool, device=dev)
        on[torch.from_numpy(self.tdays).to(dev)] = True
        trm = self.trm = on[S.day[a0:a1]]
        n, s1, s2 = int(trm.sum()), torch.zeros(k, dtype=torch.float64, device=dev), torch.zeros(k, dtype=torch.float64, device=dev)
        for s in range(a0, a1, CHUNK):
            x = S.x[s:min(s + CHUNK, a1)].to(dev)[trm[s - a0:min(s + CHUNK, a1) - a0]].double()
            s1, s2 = s1 + x.sum(0), s2 + x.square().sum(0)
        mu = s1 / n
        sd = (s2 / n - mu.square()).clamp_min(0).sqrt() + 1e-6
        mu, sd = self.mu, self.sd = mu.float(), sd.float()
        self.xd = torch.empty((a2 - a0, k), dtype=torch.float16, device=dev)
        self.cm = torch.zeros((d2 - max(d0, nc), 32, k), dtype=torch.float16)    # the cache's own days' cells: the mean
        self.cn = torch.zeros((d2 - max(d0, nc), 32), dtype=torch.int32)         # taken off xd, and how many rows
        G, bv, m = torch.zeros((k, k), dtype=torch.float64, device=dev), torch.zeros(k, dtype=torch.float64, device=dev), 0
        for lo, hi in ((d0, d1), (d1, d2)):
            for s in range(lo, hi, 64):
                e = min(s + 64, hi)
                a, b = int(S.off_np[s]), int(S.off_np[e])
                xs = ((S.x[a:b].to(dev).float() - mu) / sd).clamp(-10, 10)
                cell = (S.day[a:b] - s) * 32 + S.view[a:b]
                c = torch.bincount(cell, minlength=(e - s) * 32).float()
                cm = torch.zeros(((e - s) * 32, k), device=dev).index_add_(0, cell, xs) / c.clamp_min(1)[:, None]
                xs -= cm[cell]
                if e > max(d0, nc):
                    f0 = max(s, d0, nc)
                    self.cm[f0 - max(d0, nc):e - max(d0, nc)] = cm.view(e - s, 32, k)[f0 - s:].half().cpu()
                    self.cn[f0 - max(d0, nc):e - max(d0, nc)] = c.view(e - s, 32)[f0 - s:].int().cpu()
                self.xd[a - a0:b - a0] = xs.half()
                if hi == d1:                                                     # the ridge: the training rows
                    r, cn = ranks(S.ret[a:b], cell)
                    use = (cn >= 5) & S.ok[a:b] & trm[a - a0:b - a0]
                    y = 2 ** 0.5 * torch.erfinv(2 * (r.double() + 0.5) / cn - 1)
                    xo = xs[use].double()
                    G, bv, m = G + xo.T @ xo, bv + xo.T @ y[use], m + len(xo)
        self.coef = torch.linalg.solve(G + alpha * m * torch.eye(k, dtype=torch.float64, device=dev), bv).float()
        self.p = torch.cat([self.xd[s:s + CHUNK].float() @ self.coef for s in range(0, a2 - a0, CHUNK)])
        sl, tr = slice(a0, a2), slice(a0, a1)
        ok = S.ok[tr] & trm
        st = self.lsv = [(float(v[tr][ok].mean()), float(v[tr][ok].std())) for v in (S.ls, S.lv)]
        tod = S.view[sl].float() / 25
        self.side = torch.stack([(S.ls[sl] - st[0][0]) / st[0][1], (S.lv[sl] - st[1][0]) / st[1][1], tod, tod * tod], 1)
        if S.st is not None:                                    # --stats: the last view's normaliser, 8 more
            m, sd = S.st[tr][ok].mean(0), S.st[tr][ok].std(0)
            self.side = torch.cat([self.side, ((S.st[sl] - m) / sd).clamp(-8, 8)], 1)
        self.rv_med = float(S.rv[tr][ok].median())
        self.rv = (S.rv[sl] / self.rv_med).clamp(0.1, 10.0)
        self.scale, self.U0 = [], 0.0
        for r in range(len(RULES)):
            P0 = hours((self.rule(r)[:a1 - a0] * S.ok[tr] * S.ret[tr])[trm], (S.hour[tr] - d0 * HOURS)[trm],
                       (d1 - d0) * HOURS).double()
            self.scale.append(float(P0.mean() / P0.var()))
            self.U0 = float(P0.mean() ** 2 / (2 * P0.var()))
        self.psd = float(self.p[:a1 - a0][trm].std())
        te = slice(a1, a2)
        cell = (S.day[te] - d1) * 32 + S.view[te]
        self.ic = ic(self.p[a1 - a0:], S.ret[te], cell, d2 - d1)
        self.ic_static = None
        if static is not None:
            ps = torch.cat([((S.x[s:min(s + CHUNK, a2)].to(dev).float() - static[0]) / static[1]).clamp(-10, 10) @ static[2]
                            for s in range(a1, a2, CHUNK)])
            self.ic_static = ic(ps, S.ret[te], cell, d2 - d1)

    def rule(self, r: int):
        return (torch.sign(self.p), self.p, self.p / self.rv)[r]

    def panel(self, w, efq: float, ref=None, train: bool = False, alt: bool = False):
        """Sizes ``w`` on the test year's decisions (``train``: on the training years'), graded (grade); ``ref``:
        the reference sizes (the warm start's) on the same decisions. ``alt``: on the Store's other return (hedged
        for a run without the hedge, unhedged for one with it)."""
        S = self.S
        (d1, d2), (a1, a2) = (self.d[:2], self.a[:2]) if train else (self.d[1:], self.a[1:])
        te = slice(a1, a2)
        return grade(w * S.ok[te], (S.ret_alt if alt else S.ret)[te], S.cost[te], S.hour[te] - d1 * HOURS, S.day[te] - d1, (d2 - d1) * HOURS,
                     d2 - d1, efq, None if ref is None else float((ref * S.ok[te]).double().abs().sum()),
                     win=S.day[te] * 32 + S.view[te])


def pool_files(run_dir, ridge: str, c: str):
    """The forecasts dumped on the copy ``c`` of the training days (ridge_wm_latent.py --eval --dump --cache c)."""
    tag = f"{ridge}__{c}"
    g = sorted(p for p in run_dir.glob(f"pred_{tag}_*.npz") if re.fullmatch(rf"pred_{re.escape(tag)}_\d{{4}}-\d{{4}}", p.stem))
    assert g, f"no forecasts pred_{tag}_<years>.npz in {run_dir}"
    return g


class Chunk:
    """--pool: the forecasts dumped on some more copies of the fold's training days (``names``: shift5 ...), on the
    GPU as the Fold holds its own training rows, so that a step is drawn from them as from the fold's: xd standardised
    by the FOLD's training rows (its mu and sd: one scale for every set), the cell's mean removed; side and rv on the
    fold's scales; ret, cost, ok read from the copies' own files (their windows' trades). td: its days (all of them
    training days), n / off: a day's rows; a0 = 0."""

    def __init__(self, S: Store, F: Fold, run_dir, ridge: str, names):
        dev, cache, base = S.dev, paths.DATA / "v2" / "view_latents", S.enc.split("__")[0]
        assert S.nc and S.ret_alt is None and S.st is None, "--pool: with --copies, on the hedged return, without --stats"
        own = S.days[S.nc:F.d[1]]                                # the fold's training days
        P, src, xs = [], [], []
        for c in names:
            for f in pool_files(run_dir, ridge, c):
                P.append(np.load(f))
                src += [cache / f"{base}__{c}" / f"{x}.npz" for x in P[-1]["day"]]
                xs.append(np.load(f.with_name(f"{f.stem}_x.npy"), mmap_mode="r"))
        days = np.concatenate([p["day"] for p in P])
        assert len(days) == len(names) * len(own) and (days.reshape(len(names), -1) == own).all(), \
            f"--pool {' '.join(names)}: a copy's days are not the fold's training days"
        n = np.concatenate([p["n"] for p in P])
        row, view = (np.concatenate([p[k] for p in P]).astype(np.int64) for k in ("row", "view"))
        off = np.concatenate([[0], np.cumsum(n)])

        def read(i):
            with np.load(src[i]) as c:
                a = slice(off[i], off[i + 1])
                return components(c, row[a], view[a], S.by, days[i])
        with ThreadPoolExecutor(16) as ex:
            q = torch.from_numpy(np.concatenate(list(ex.map(read, range(len(n)))))).to(dev)
        self.ok = torch.isfinite(q[:, :5]).all(1) & (q[:, 3] > 0) & (q[:, 4] > 0)      # as the Store's
        self.ret = (q[:, 0] * 1e4).nan_to_num(0.0) * self.ok
        self.cost = ((q[:, 1] + q[:, 2]) * 1e4).nan_to_num(0.0) * self.ok
        if S.by is not None:
            self.cost = self.cost * q[:, 5]
        ls, lv = (q[:, c].nan_to_num(1e-6).clamp_min(1e-6).log() for c in (3, 4))
        self.rv = (q[:, 4].nan_to_num(1e-6).clamp_min(1e-6) / F.rv_med).clamp(0.1, 10.0)
        del q
        self.view = torch.from_numpy(view).to(dev)
        tod = self.view.float() / 25
        self.side = torch.stack([(ls - F.lsv[0][0]) / F.lsv[0][1], (lv - F.lsv[1][0]) / F.lsv[1][1], tod, tod * tod], 1)
        del ls, lv, tod
        self.n, self.off, self.a0 = torch.from_numpy(n).to(dev), torch.from_numpy(off).to(dev), 0
        self.td = torch.arange(len(n), device=dev)
        day, k = torch.repeat_interleave(self.td, self.n), F.xd.shape[1]
        self.xd = torch.empty((len(row), k), dtype=torch.float16, device=dev)
        d_lo = 0
        for p, x in zip(P, xs):                                  # a file: one copy's days, its rows in a row
            d_hi, r0 = d_lo + len(p["day"]), int(off[d_lo])
            assert len(x) == int(off[d_hi]) - r0, "--pool: a dump's features are not its rows"
            for s in range(d_lo, d_hi, 64):
                e = min(s + 64, d_hi)
                a, b = int(off[s]), int(off[e])
                v = ((torch.from_numpy(np.array(x[a - r0:b - r0])).to(dev).float() - F.mu) / F.sd).clamp(-10, 10)
                cell = (day[a:b] - s) * 32 + self.view[a:b]
                c = torch.bincount(cell, minlength=(e - s) * 32).float()
                v -= (torch.zeros(((e - s) * 32, k), device=dev).index_add_(0, cell, v) / c.clamp_min(1)[:, None])[cell]
                self.xd[a:b] = v.half()
            d_lo = d_hi

    def check(self, S: Store, F: Fold) -> str:
        """This chunk, built on the fold's FIRST --copies copy, against the fold's own rows of that copy."""
        m = len(self.ok)
        assert bool((self.ok == S.ok[:m]).all()) and bool((self.view == S.view[:m]).all()), "--pool-check: ok / view"
        gap = {"ret": float((self.ret - S.ret[:m]).abs().max()), "cost": float((self.cost - S.cost[:m]).abs().max()),
               "rv": float((self.rv - F.rv[:m]).abs().max()), "side": float((self.side - F.side[:m]).abs().max()),
               "xd": max(float((self.xd[s:s + CHUNK].float() - F.xd[s:min(s + CHUNK, m)].float()).abs().max())
                         for s in range(0, m, CHUNK))}
        assert gap["ret"] == 0 and gap["cost"] == 0 and gap["rv"] < 1e-5 and gap["side"] < 1e-4 and gap["xd"] < 0.02, gap
        return ", ".join(f"{k} {v:.2g}" for k, v in gap.items())


class Decoder(nn.Module):
    def __init__(self, k: int, coef, hidden: int, warm: bool, scale: float, psd: float, side: int = 4):
        super().__init__()
        self.lin = nn.Linear(k, 1, bias=False)
        self.net = nn.Sequential(nn.Linear(k + side + 1, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 3))
        with torch.no_grad():
            self.lin.weight.copy_(coef[None]) if warm else self.lin.weight.zero_()
            if warm:
                self.net[-1].weight.zero_()
            else:
                self.net[-1].weight[[0, 2]] = 0                                  # only v starts at random
            self.net[-1].bias.zero_()
        self.scale, self.psd = scale, psd

    def forward(self, xd, side, efq: float, rv):
        f = torch.cat([xd, side, torch.full_like(rv, efq)[:, None]], 1)
        u, v, s = self.net(f).unbind(-1)
        return self.scale * s.clamp(-12, 4).exp() * (self.lin(xd)[:, 0] * (1 + u) + self.psd * v) / rv


@torch.no_grad()
def sizes(model, F: Fold, efq: float, train: bool = False):
    """The decoder's sizes on the fold's test year (``train``: on its training years)."""
    lo, hi = (0, F.a[1] - F.a[0]) if train else (F.a[1] - F.a[0], F.a[2] - F.a[0])
    dev = F.side.device                                        # F.xd is off the GPU while --pool's groups are on it
    return torch.cat([model(F.xd[s:min(s + CHUNK, hi)].to(dev).float(), F.side[s:min(s + CHUNK, hi)], efq,
                            F.rv[s:min(s + CHUNK, hi)]) for s in range(lo, hi, CHUNK)])


def windows(F: Fold, w, efq: float, train: bool = False) -> dict:
    """Each 15-minute window's summed profit after costs under the sizes ``w`` on the test year's decisions
    (``train``: on the training years', every set of them the fold holds, each set's day a day of its own): day, the
    window's day counted from the span's first; view, which of the day's windows; profit (gross: the same sizes'
    before costs -- what the cost ramp's first step is trained on). The terms of the Sharpe ratio the decoder is
    trained on (--bucket 1) and graded by (sharpe_win)."""
    S = F.S
    (d1, _), (a1, a2) = (F.d[:2], F.a[:2]) if train else (F.d[1:], F.a[1:])
    te = slice(a1, a2)
    w = (w * S.ok[te]).double()
    x = w * S.ret[te].double() - efq * S.cost[te].double() * w.abs()
    u, inv = torch.unique(S.day[te].long() * 32 + S.view[te].long(), return_inverse=True)
    P = torch.zeros(len(u), device=x.device, dtype=x.dtype).index_add_(0, inv, x)
    G = torch.zeros(len(u), device=x.device, dtype=x.dtype).index_add_(0, inv, w * S.ret[te].double())
    return {"day": (u // 32 - d1).cpu().numpy().astype(np.int32), "view": (u % 32).cpu().numpy().astype(np.int8),
            "profit": P.float().cpu().numpy(), "gross": G.float().cpu().numpy()}


def fmt(d: dict) -> str:
    """A grade on a line. The Sharpe ratio it leads with is the 15-minute windows' (sharpe_win: the reported one);
    the hours' and the days' follow in brackets."""
    lead = (f"15-minute Sharpe {d['sharpe_win']:7.2f} (hours {d['sharpe']:7.2f}, days {d['sharpe_day']:7.2f})"
            if "sharpe_win" in d else f"hours' Sharpe {d['sharpe']:7.2f} (days {d['sharpe_day']:7.2f}; no windows given)")
    return (f"{lead}  gross {d['gross_bp']:6.2f}  cost "
            f"{d['cost_bp']:6.2f}  net {d['net_bp']:6.2f} bp  win {d['win']:.1%}  effective share {d['eff']:.2%}  "
            f"over a tenth of rms {d['big']:.1%}" + (f"  size {d['size']:.3g}" if "size" in d else ""))


def sharpe(P) -> float:
    return float(P.mean() / P.std() * PER_YEAR ** 0.5) if len(P) and P.std() > 0 else float("nan")


def save(to, stem: str, args, res: dict, prof: dict, pooled: dict) -> None:
    np.savez(to / f"{stem}.npz", **prof)
    (to / f"{stem}.json").write_text(json.dumps(
        {"args": vars(args), "years": {str(y): r for y, r in res.items()}, "pooled": pooled}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ridge", default="ridge_last")
    ap.add_argument("--test-years", type=int, nargs="+", default=list(range(2014, 2025)))
    ap.add_argument("--train-years", type=int, default=5)
    ap.add_argument("--efq", type=float, default=None, help="the share charged: of the measured cost (default 1, "
                    "the dynamic EFQ), or with --efq-by none of the quoted spread (default then 0.5)")
    ap.add_argument("--efq-by", "--dynamic-efq", dest="efq_by", default=None, metavar="DIR", help="efq_table.py's files "
                    "(default: paths.EFQ): each decision's quoted spread is first multiplied by its stock-day's "
                    "measured share of the spread paid (WRDS Intraday Indicators), so --efq 1 charges what that "
                    "stock's trades paid that day and --efq scales it; the policy head is not told a stock-day's "
                    "share (it is known after the day). The default; results are named ..._dyn unless "
                    "--name is given. 'none': a flat share --efq of the quoted spread")
    ap.add_argument("--ramp", type=float, default=0.1, help="the cost charged rises linearly from 0 to --efq over "
                    "this share of the steps (0.1: the reported heads'; 0: the full cost from the first step)")
    ap.add_argument("--init", choices=["ridge", "none"], default="ridge")
    ap.add_argument("--loss", choices=["mv", "sharpe"], default="sharpe", help="what a batch's hours are trained on: "
                    "their Sharpe ratio, mean / sd (the default, and what every fold ran with), or "
                    "mean - variance / 2 (at the best overall scale that is Sharpe^2 / 2, and no trade is its optimum "
                    "when nothing clears the cost)")
    ap.add_argument("--sched", choices=["none", "profit-sharpe", "mv-sharpe", "lam-ramp"], default="none",
                    help="profit-sharpe: the hours' mean profit alone for the first --frac of the steps, then their "
                    "Sharpe ratio; mv-sharpe: mean - variance / 2 first, then the Sharpe ratio; lam-ramp: mean - "
                    "lambda variance / 2 with lambda going from 0 to 1 over the first --frac of the steps")
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2000, help="2,000: every fold's policy head on the 10-pass predictor, "
                    "settled on the validation year")
    ap.add_argument("--days", type=int, default=128, help="whole days in a batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=1e-4, help="the ridge's penalty, per training sequence")
    ap.add_argument("--every", type=int, default=250, help="steps between the printed lines of the trajectory")
    ap.add_argument("--own-until", type=int, default=None, help="the last year the encoder and predictor trained "
                    "on (default: the run's own last training year)")
    ap.add_argument("--stats", action="store_true", help="the decoder is also given the normaliser of the last view "
                    "read before the trade (8 features: the price level and scale, the book-size, volume and "
                    "trade-count means and scales the view was normalised by), beside the spread and the volatility")
    ap.add_argument("--train-frac", type=float, default=1.0, help="fit everything -- the standardisation, the "
                    "ridge, the scales, the decoder -- on this share of each fold's training days alone "
                    "(train_wm_latent.label_days: a nested random subset spread over the years): how much is got "
                    "out of fewer labelled days")
    ap.add_argument("--frac-seed", type=int, default=0, help="--train-frac: which days")
    ap.add_argument("--hour-shift", action="store_true", help="training batches: each day's hour lines drawn at a "
                    "random one of the four 15-minute offsets (a day's first and last hours then hold fewer windows), "
                    "a new draw each step; the grade keeps the clock's hours")
    ap.add_argument("--bucket", type=int, default=1, help="training batches: 15-minute windows in one of the periods "
                    "whose Sharpe ratio is the loss (1, the default: each window; 4: the clock's hours, "
                    "what files with no _b in their name ran with; 26: the day); the grade keeps "
                    "the hours")
    ap.add_argument("--hedge", choices=["vti", "none"], default="vti", help="none: profits on the stock's own "
                    "return, VTI's not taken off, in training and in the grade (the docstring)")
    ap.add_argument("--alt-grade", action="store_true", help="a hedged run is also graded without the hedge (a run "
                    "with --hedge none is always graded with it too)")
    ap.add_argument("--save-sizes", action="store_true", help="also write every seed's sizes on the test year's "
                    "decisions (<name>_sizes.npz, float16, in the order of the forecast dump): a later grade of the "
                    "same decoders then needs no training")
    ap.add_argument("--save-windows", action="store_true", help="also write every 15-minute window's summed profit "
                    "after costs (<name>_windows.npz: day_, view_, profit_, gross_ + train / test _ s<seed> / start _ <year>) "
                    "under every seed's sizes and under the warm start's, on the training years (every set the fold "
                    "holds) and on the test year: the population the mini-batches of --days days are drawn from "
                    "(plot_minibatch_sharpe.py)")
    ap.add_argument("--save-models", action=argparse.BooleanOptionalAction, default=True,
                    help="also write every seed's decoder and what it reads "
                    "its inputs with (<name>_models.pt: the weights, the fold's standardisation, ridge, spread / "
                    "volatility scales, and the (day, window) cell means of the cache's own days -- training years "
                    "and test year): the decoder can then be graded on another year (grade_sharpe_decoder.py) or "
                    "size a decision that is in no dump without being "
                    "trained again. On by default (--no-save-models: off); written when there is "
                    "one test year, skipped with a note when there are several")
    ap.add_argument("--copies", nargs="*", default=[], metavar="NAME", help="train on the forecasts dumped on these "
                    "augmented copies of the training days too (ridge_wm_latent.py --eval --dump --cache NAME; a run "
                    "trained with --copies): each is as many more training days, drawn like the cache's own; the "
                    "grade on the training years is over all of them. One test year")
    ap.add_argument("--pool", nargs="*", default=[], metavar="NAME", help="with --copies: the forecasts dumped on "
                    "these copies of the training days are training days too, but not held on the GPU with the "
                    "others: the steps are drawn from the fold's own rows (the cache and --copies) first, then from "
                    "these copies --pool-at-once at a time, in the order given, every set for the same share of the "
                    "steps (38 sets and 2,000 steps: 53 steps a set; a day of a set is drawn 5.4 times). The "
                    "standardisation, the ridge, the rules and the grade on the training years stay the fold's own "
                    "rows'. The seeds go through a group one after another, so a group is read once")
    ap.add_argument("--pool-at-once", type=int, default=4, help="--pool: copies on the GPU at a time, beside the "
                    "fold's own rows (6 GB a copy; 2 on an 80 GB GPU)")
    ap.add_argument("--pool-check", action="store_true", help="--pool: first build the fold's first --copies copy "
                    "the way a --pool group is built and compare it with the fold's own rows of it")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    args.efq, args.efq_by = cost_setting(args.efq, args.efq_by)
    FL.cap_gpu()
    assert not args.pool or (args.copies and len({*args.copies, *args.pool}) == len(args.copies) + len(args.pool)), \
        "--pool: with --copies, no copy twice"
    assert not args.copies or (len(args.test_years) == 1 and args.train_frac == 1 and not args.stats), \
        "--copies: one test year, every training day, without --stats"
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    run_dir = paths.DATA / "v2" / "wm_latent" / args.run
    own_from = 2009
    if args.own_until is None and (run_dir / "last.pt").exists():
        a = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)["args"]
        own_from, args.own_until = int(a["start_date"][:4]), int(a["split_dates"][0][:4])
    elif args.own_until is None:                               # the forecasts alone were copied here: a fold's run
        args.own_until = min(args.test_years) - 1
        own_from = args.own_until - args.train_years + 1
        print(f"{args.run} has no last.pt here: taken as trained on {own_from}-{args.own_until} (--own-until)", flush=True)
    name = args.name or f"wf{args.train_years}_efq{args.efq:g}_{args.init}_ramp{args.ramp:g}_s{args.steps}" + ("" if args.loss == "mv" else f"_{args.loss}") + ("" if args.sched == "none" else f"_{args.sched}{args.frac:g}") + ("_stats" if args.stats else "") + (f"_f{args.train_frac:g}" + (f"s{args.frac_seed}" if args.frac_seed else "") if args.train_frac < 1 else "") + ("_hshift" if args.hour_shift else "") + (f"_b{args.bucket}" if args.bucket != 4 else "") + ("_nohedge" if args.hedge == "none" else "_alt" if args.alt_grade else "")
    t0 = time.time()
    if args.efq_by and not args.name:
        name += "_dyn"
    S = Store(run_dir, args.ridge, dev, args.stats, args.hedge, args.alt_grade, args.copies, efq_by=args.efq_by)
    if S.efq_note:
        print(f"--efq-by {args.efq_by}: {S.efq_note}", flush=True)
    other = "with the VTI hedge" if args.hedge == "none" else "without the VTI hedge"
    R = np.load(run_dir / f"{args.ridge}.npz")
    static = [torch.from_numpy(R[a]).to(dev).float() for a in ("mu", "sd")] + [
        torch.from_numpy(R["coef"][len(R["fracs"]) - 1]).to(dev).float()]
    print(f"{args.run} {name}: {len(S.days)} days ({S.days[S.nc]} to {S.days[-1]}"
          + (f"; {S.nc} of them the training days' copies {' '.join(args.copies)}" if S.nc else "") + f"), {len(S.ret):,} decisions "
          f"({float(S.ok.float().mean()):.1%} complete); loaded in {time.time() - t0:.0f}s", flush=True)
    efqs = sorted({0.0, args.efq})
    ramp_end = int(args.ramp * args.steps)
    res, prof, wsave, wins = {}, {}, {}, {}
    to = paths.DATA / "v2" / "sharpe_decoder"
    to.mkdir(parents=True, exist_ok=True)
    for year in args.test_years:
        F = Fold(S, year, args.train_years, args.alpha, static, args.train_frac, args.frac_seed)
        (d0, d1, d2), (a0, a1, a2) = F.d, F.a
        if not hasattr(F, "xd"):
            print(f"{year}: not {args.train_years} years before it in the dumps; skipped", flush=True)
            continue
        own = year <= args.own_until
        out = res[year] = {"own": own, "ic": F.ic, "ic_static": F.ic_static, "rules": {}, "seeds": [],
                           "train_days": len(F.tdays), "test_days": d2 - d1}
        td = torch.from_numpy(F.tdays).to(dev)
        fl_fc = float(S.fl_day[F.tdays].sum())                 # the forecasts the decoder is fitted on: made once
        for c in args.pool:                                    # --pool's copies' too
            fl_fc += sum(float(np.load(f)["flops"].sum()) for f in pool_files(run_dir, args.ridge, c))
        out["pool"], out["sets"] = list(args.pool), 1 + len(args.copies) + len(args.pool)
        up = out["flops"] = {"predictor": S.fl_pred, "forecasts": None if np.isnan(fl_fc) else fl_fc}
        print(f"{year}" + (" (inside the encoder's and predictor's training years)" if own else "")
              + f": fitted on {S.days[max(d0, S.nc)]} to {S.days[d1 - 1]} ({len(td)} days"
              + (f", {len(args.copies)} copies of each among them" if S.nc else "") + f", {int(F.trm.sum()):,} decisions"
              + (f": --train-frac {args.train_frac:g} of {d1 - d0} days" if args.train_frac < 1 else "") + "), graded on "
              f"{d2 - d1} days, {a2 - a1:,} decisions")
        print(f"  the ridge's IC on {year}: walked forward {F.ic[0]:.4f} (se {F.ic[1]:.4f}), the {own_from}-{args.own_until} "
              f"ridge {F.ic_static[0]:.4f} (se {F.ic_static[1]:.4f})" + (" -- fitted on this year too" if own else ""))
        print(f"  training FLOPs before the decoder: the predictor's {FL.show(up['predictor'])}, its forecasts of the "
              f"{len(td)} training days {FL.show(up['forecasts'])}")
        te = slice(a1 - a0, a2 - a0)
        ref = F.scale[-1] * F.rule(len(RULES) - 1)[te]
        if args.save_windows:
            for part, w0 in (("train", F.scale[-1] * F.rule(len(RULES) - 1)[:a1 - a0]), ("test", ref)):
                wins |= {f"{k_}_{part}_start_{year}": v for k_, v in windows(F, w0, args.efq, part == "train").items()}
        for r, nm in enumerate(RULES):
            for e in efqs:
                d, P = F.panel(F.scale[r] * F.rule(r)[te], e)
                out["rules"][f"{nm}|{e:g}"] = d
                if S.ret_alt is not None:
                    out.setdefault("rules_alt", {})[f"{nm}|{e:g}"] = F.panel(F.scale[r] * F.rule(r)[te], e, alt=True)[0]
                prof[f"rule{r}_efq{e:g}_{year}"] = P
                print(f"  rule: size = {nm:25s} EFQ {e:<4g} {fmt(d)}", flush=True)

        # The sets the steps are drawn from, one after another: the fold's own rows (the cache and --copies), then
        # --pool's copies, --pool-at-once of them on the GPU at a time -- every set for the same share of the steps.
        # The seeds go through a group one after another (without --pool: a seed's whole run, then the next seed's).
        groups = [args.pool[i:i + args.pool_at_once] for i in range(0, len(args.pool), args.pool_at_once)]
        nsets = 1 + len(args.copies) + len(args.pool)
        ends = [int(round(args.steps * c / nsets)) for c in np.cumsum([nsets - len(args.pool)] + [len(g) for g in groups])]
        base = SimpleNamespace(td=td, n=S.n, off=S.off, a0=a0, xd=F.xd, side=F.side, rv=F.rv, ok=S.ok, ret=S.ret,
                               cost=S.cost, view=S.view)
        if args.pool_check:
            t2 = time.time()
            D = Chunk(S, F, run_dir, args.ridge, args.copies[:1])
            print(f"  --pool-check: {args.copies[0]} built as a --pool group is, against the fold's rows of it "
                  f"(largest gap): {D.check(S, F)}; {time.time() - t2:.0f}s", flush=True)
            del D
            torch.cuda.empty_cache()
        keep = None
        if args.save_models and len(args.test_years) > 1:
            print("  --save-models: several test years, the decoders' weights are not written", flush=True)
        elif args.save_models:
            m0 = max(d0, S.nc)
            keep = {"run": args.run, "name": name, "year": year, "args": vars(args), "k": F.xd.shape[1],
                    "hidden": args.hidden, "side": F.side.shape[1], "efq": args.efq, "mu": F.mu.cpu(), "sd": F.sd.cpu(),
                    "coef": F.coef.cpu(), "lsv": F.lsv, "rv_med": F.rv_med, "scale": F.scale[-1], "psd": F.psd,
                    "cell_mean": F.cm, "cell_n": F.cn, "cell_days": np.array([str(x) for x in S.days[m0:d2]]),
                    "train_days": d1 - m0, "models": [], "test": [], "train": []}
        runs = []
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model = Decoder(F.xd.shape[1], F.coef, args.hidden, args.init == "ridge", F.scale[-1], F.psd,
                            F.side.shape[1]).to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            runs.append(SimpleNamespace(
                seed=seed, model=model, opt=opt, sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps),
                gen=torch.Generator(device=dev).manual_seed(seed),
                gen_h=torch.Generator(device=dev).manual_seed(10_000 + seed),   # --hour-shift's own: the days drawn stay the same
                traj=[], curve=[], seen=0, secs=0.0))
        macs = FL.linear_macs(runs[0].model)

        def look(F, q, step: int, efq: float, t1: float):
            """Seed q's grade on the test year before step ``step``, into its trajectory."""
            q.model.eval()
            d, P = F.panel(sizes(q.model, F, efq), efq, ref)
            q.traj.append((step, d["sharpe"]))
            full = d if efq == args.efq else F.panel(sizes(q.model, F, args.efq), args.efq, ref)[0]
            own = 6.0 * macs * q.seen                          # forward and backward, 2 FLOPs a multiply-add
            q.curve.append({"step": step, "days": step * min(args.days, len(td)), "decisions": q.seen,
                            "seconds": q.secs + time.time() - t1, "efq_step": efq, "flops_decoder": own,
                            "flops": FL.total(up["predictor"], up["forecasts"], own)} | full)
            q.model.train()
            return d, P

        lo = 0
        for gi, hi in enumerate(ends):
            D = base
            if gi:
                t2 = time.time()
                D = Chunk(S, F, run_dir, args.ridge, groups[gi - 1])
                print(f"  --pool: steps {lo} to {hi} on {' '.join(groups[gi - 1])} ({len(D.td)} days, {len(D.ok):,} "
                      f"decisions, on the GPU in {time.time() - t2:.0f}s)", flush=True)
            for q in runs:
                model, opt, t1 = q.model, q.opt, time.time()
                for step in range(lo, hi):
                    efq = args.efq * min(1.0, step / ramp_end) if ramp_end else args.efq
                    if step % args.every == 0:
                        look(F, q, step, efq, t1)
                    dd = D.td[torch.randint(len(D.td), (min(args.days, len(D.td)),), device=dev, generator=q.gen)]
                    nn_ = D.n[dd]
                    pos = torch.repeat_interleave(torch.arange(len(dd), device=dev), nn_)
                    idx = D.off[dd][pos] + torch.arange(int(nn_.sum()), device=dev) - (torch.cumsum(nn_, 0) - nn_)[pos]
                    loc = idx - D.a0
                    q.seen += len(idx)
                    w = model(D.xd[loc].float(), D.side[loc], efq, D.rv[loc]) * D.ok[idx]
                    x = w * D.ret[idx] - efq * D.cost[idx] * w.abs()
                    nb = -(-26 // args.bucket) + 1                               # periods in a day (one more: a shifted day's)
                    o = torch.randint(args.bucket, (len(dd),), device=dev, generator=q.gen_h)[pos] if args.hour_shift else 0
                    P_ = hours(x, pos * nb + (D.view[idx] + o) // args.bucket, len(dd) * nb)
                    late, lam = step >= args.frac * args.steps, 1.0
                    if args.sched == "profit-sharpe":
                        lam = 0.0
                    elif args.sched == "lam-ramp":
                        lam = min(1.0, step / max(args.frac * args.steps, 1))
                    if args.loss == "sharpe" or (late and args.sched in ("profit-sharpe", "mv-sharpe")):
                        loss = -P_.mean() / (P_.std() + 1e-12)
                    else:
                        loss = -(P_.mean() - 0.5 * lam * P_.var()) / F.U0
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    q.sched.step()
                q.secs += time.time() - t1
            lo, D, loss, w, x, P_ = hi, None, None, None, None, None
            if gi == 0 and groups:                             # the fold's own inputs leave the GPU for --pool's groups:
                base.xd = None                                 # with both and a step's activations 80 GB is not enough
                F.xd = F.xd.cpu()                              # (a grade of the test year moves its rows over, in pieces)
            torch.cuda.empty_cache()
        if groups:
            F.xd = F.xd.to(dev)
        for q in runs:
            seed, model, opt, traj, curve = q.seed, q.model, q.opt, q.traj, q.curve
            d, P = look(F, q, args.steps, args.efq, time.time())
            model.eval()                                                         # what it does on the years it was fitted on
            dt, _ = F.panel(sizes(model, F, args.efq, True), args.efq, F.scale[-1] * F.rule(len(RULES) - 1)[:a1 - a0], True)
            extra = {}
            if S.ret_alt is not None:                                            # the same sizes on the other return
                rt = F.scale[-1] * F.rule(len(RULES) - 1)[:a1 - a0]
                extra = {"alt": F.panel(sizes(model, F, args.efq), args.efq, ref, alt=True)[0],
                         "train_alt": F.panel(sizes(model, F, args.efq, True), args.efq, rt, True, alt=True)[0]}
                print(f"  seed {seed} {other}: {fmt(extra['alt'])}; 15-minute Sharpe {extra['alt']['sharpe_win']:.2f} "
                      f"against {d['sharpe_win']:.2f}", flush=True)
            out["seeds"].append({"seed": seed, "traj": traj, "curve": curve, "flops": curve[-1]["flops"],
                                 "flops_decoder": curve[-1]["flops_decoder"], "seconds": q.secs,
                                 "train": dt, **d, **extra})
            print(f"  seed {seed} on its training years: 15-minute Sharpe {dt['sharpe_win']:.2f} (hours "
                  f"{dt['sharpe']:.2f}), net {dt['net_bp']:.2f} bp, effective "
                  f"share {dt['eff']:.2%}, size {dt['size']:.3g} of the warm start's"
                  + ("  -- NO TRADE: the sizes have shrunk to nothing" if dt["size"] < 1e-3 else ""), flush=True)
            prof[f"dec_s{seed}_{year}"] = P
            if keep is not None:
                keep["models"].append({k_: v.detach().cpu() for k_, v in model.state_dict().items()})
                keep["test"].append({k_: d[k_] for k_ in ("sharpe_win", "sharpe", "sharpe_day", "eff", "net_bp", "win")})
                keep["train"].append({k_: dt[k_] for k_ in ("sharpe_win", "sharpe", "sharpe_day", "eff", "net_bp", "win")})
            if args.save_windows:
                for part in ("train", "test"):
                    wins |= {f"{k_}_{part}_s{seed}_{year}": v for k_, v in
                             windows(F, sizes(model, F, args.efq, part == "train"), args.efq, part == "train").items()}
            if args.save_sizes:
                wsave[f"w_s{seed}_{year}"] = (sizes(model, F, args.efq) * S.ok[a1:a2]).half().cpu().numpy()
            print(f"  seed {seed} sides: {d['long']:.1%} of size on buys ({d['long_n']:.1%} of the trades over a tenth of "
                  f"rms), net {d['net']:+.3f} of size, one-sided within a window {d['net_win']:.3f}; net bp buys "
                  f"{d['net_long']:.2f}, sells {d['net_short']:.2f}", flush=True)
            fk, what = ("flops", "the predictor's and its forecasts' included") if curve[-1]["flops"] is not None else (
                "flops_decoder", "the decoder's alone: the predictor's were not counted")
            print(f"  seed {seed}, {q.secs:.0f}s: {fmt(d)}\n    the 15-minute Sharpe on {year} at EFQ "
                  f"{args.efq:g} by step (training FLOPs so far, {what}): "
                  + "  ".join(f"{c['step']}: {c['sharpe_win']:.1f} ({c[fk]:.3g})" for c in curve), flush=True)
        if keep is not None:
            torch.save(keep, to / f"{args.run}_{name}_models.pt")
            print(f"  the decoders and their inputs' constants -> {to / f'{args.run}_{name}_models.pt'}", flush=True)
        del F, model, opt, runs, base
        torch.cuda.empty_cache()
        save(to, f"{args.run}_{name}", args, res, prof, {})                      # so far, should a later fold fail

    years = list(res)
    print(f"\n{name}: the years side by side (the decoder: the mean of {args.seeds} seeds, EFQ {args.efq:g})")
    print("  every Sharpe ratio here: of the 15-minute windows")
    print("  year   IC walked / the run's ridge  rules' Sharpe (sign, forecast, forecast / vol)   decoder: Sharpe (sd)"
          "   gross    cost     net bp   effective share   size / warm start's   seeds that stopped trading")
    for y in years:
        o = res[y]
        sd_ = {k: np.array([s[k] for s in o["seeds"]]) for k in ("gross_bp", "cost_bp", "net_bp", "eff")}
        sd_["sharpe"] = np.array([s["sharpe_win"] for s in o["seeds"]])
        print(f"  {y}{'*' if o['own'] else ' '}  {o['ic'][0]:.4f} / {o['ic_static'][0]:.4f}             "
              + "  ".join(f"{o['rules'][f'{nm}|{args.efq:g}']['sharpe_win']:7.1f}" for nm in RULES)
              + f"                  {sd_['sharpe'].mean():7.2f} ({sd_['sharpe'].std():.2f})  {sd_['gross_bp'].mean():6.2f}  "
              f"{sd_['cost_bp'].mean():6.2f}  {sd_['net_bp'].mean():6.2f}   {sd_['eff'].mean():.2%}"
              f"   {np.mean([s['size'] for s in o['seeds']]):.2g}   {sum(s['train']['size'] < 1e-3 for s in o['seeds'])}/{len(o['seeds'])}")
    print("  * inside the encoder's and predictor's training years")
    pooled = {}
    for lab, ys in ((f"up to {args.own_until}", [y for y in years if res[y]["own"]]),
                    (f"{args.own_until + 1} on", [y for y in years if not res[y]["own"]])):
        if not ys:
            continue
        dec = np.array([sharpe(np.concatenate([prof[f"dec_s{s}_{y}"] for y in ys])) for s in range(args.seeds)])
        rule = [sharpe(np.concatenate([prof[f"rule{r}_efq{args.efq:g}_{y}"] for y in ys])) for r in range(len(RULES))]
        mean_y = np.mean([np.mean([s["sharpe"] for s in res[y]["seeds"]]) for y in ys])
        mean_w = np.mean([np.mean([s["sharpe_win"] for s in res[y]["seeds"]]) for y in ys])
        pooled[lab] = {"years": ys, "decoder": dec.tolist(), "rules": rule, "decoder_mean_of_years": float(mean_y),
                       "decoder_mean_of_years_win": float(mean_w)}
        print(f"  test years {lab} ({ys[0]}-{ys[-1]}): the mean of the years' 15-minute Sharpes {mean_w:.2f}; every hour "
              f"in one series, the HOURS' Sharpe: the decoder's {dec.mean():.2f} "
              f"(sd over seeds {dec.std():.2f}; the mean of its years' {mean_y:.2f}); the rules' "
              + ", ".join(f"{v:.1f}" for v in rule), flush=True)
    save(to, f"{args.run}_{name}", args, res, prof, pooled)
    print(f"at most {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB allocated on the GPU", flush=True)
    if args.save_sizes:
        np.savez(to / f"{args.run}_{name}_sizes.npz", **wsave)
    if args.save_windows:
        np.savez(to / f"{args.run}_{name}_windows.npz", **wins)


if __name__ == "__main__":
    main()
