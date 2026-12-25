"""The latent predictor on a FROZEN encoder: only the predictor trains, on the stored latents of 15-minute views. With
--sup the same transformer is trained on the return instead (the Frozen Return arm's return model).

    uv run scripts/v2/train_wm_latent.py --enc ENCODER__shift1 --out RUN --start-date 2009-01-01 \
        --split-dates 2013-12-31 2014-12-31 --copies shift2 shift3 shift4 --pool shift5 shift6 ... shift10

THE DEFAULTS ARE THE REPORTED MODEL (a fold passes only its own dates and the sets it reads): a causal transformer
of 6 layers, width 384, learned positions, reading the 64 whitened principal coordinates of the frozen encoder's
latent and nothing else; its sequence a stock-day's views with the 2 trading days before it (--ctx day
--days-back 2) and an end-of-day token after each earlier day; MSE on the next view's coordinates at every position;
10 passes over the training stock-days in batches of 1,024, AdamW at 5e-4 (2,000 steps of warm-up, then a cosine),
weight decay 0.05. The sets are always named on the command line: --enc is set 1, --copies the sets held on the
GPU with it and --pool the further sets swapped in as training goes, so that each pass reads a set not read before
(ten passes, ten sets).

The predictor works in WHITENED principal coordinates, z = (h - mu) W with W the first --dims principal directions
of a sample of training latents, each scaled to unit variance: the encoder's output is far from isotropic (a
handful of directions hold nearly all of its variance), so an MSE on h itself would be the MSE of those few
numbers. The sets are projected as they load and sit on the GPU as float16 z.

A stock-day is one causal sequence -- its views from the ticker's first one, at most 25, after the 26 view
positions of each of the --days-back earlier trading days (oldest first; a learned vector stands where the ticker
has no view) and the end-of-day token that follows each earlier day. The predictor forecasts the next view at every
position of the day itself, so one forward pass trains every context length. A batch is --batch stock-days.

loss = MSE(zh, z). Every --eval-every steps, on fixed samples of the year after the training years (nothing is
chosen on it): val_r2 = 1 - MSE / Var of the forecast, and val_ic_zh -- a ridge (probe_return_store.ridge_probe) of
the within-cell normal scores of the 15-minute abnormal return on the forecasts zh of --ic-cells training cells,
scored as the mean within-cell Spearman correlation on the later year's cells.

--sup trains the SAME transformer on the return, on the same frozen latents: a linear head on its output scores
every position, RankNet (train_wm_e2e.rank_loss) within (day, target view) cells -- a batch is --batch /
--cell-size days of --cell-size stock-days each. --label traded ranks the return a trade earns (mid 10 seconds
into the window to mid at its end, hedged): the reported return model, 38 passes on 38 sets.

The other options (--ctx 3, --pos sin / rope / clock, --stats, --decide, --roles, --last-only) are variants the
reported models do not use.

Writes DATA/v2/wm_latent/<out>/{last.pt, log.jsonl}; last.pt holds the predictor (and --sup's head), mu, W and the
encoder's name.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import flops as FL  # noqa: E402
import probe_return_store as PR  # noqa: E402
import trade_rewards as TR  # noqa: E402
import train_wm_e2e as T  # noqa: E402
from build_view_latents import OUT as CACHE  # noqa: E402

from causal_fwm import paths  # noqa: E402

VMAX, SEQ = 26, 4
NS = 8                                    # the features of a view's own normaliser (stat_feats)
OUT = paths.DATA / "v2" / "wm_latent"
REW = paths.DATA / "v2" / "view_rewards"


def _read(f, stats: bool = False):
    with np.load(f) as c:
        return (c["h"], c["first"], c["r"]) + ((c["stats"],) if stats else ())


def stat_feats(s, k0=None):
    """A view's own normaliser (.., 4, 2) -- the mean and scale of its prices, and of its book sizes, volume and trade
    count after log1p -- as NS = 8 features (.., 8): the log price, the log of the price scale over the price (how far
    the view's prices range, as a share of the price: times it, the spread the view shows in units of its own scale is
    a spread in basis points again), then each other group's mean and log scale. ``k0`` (N,), with ``s`` a day's
    (N, V, 4, 2) -- the first view each ticker has (--stat-moves): one more, the view's log price less that of the
    view before, in percent (0 at the ticker's first view)."""
    m, sc = s[..., 0].double(), s[..., 1].double().clamp_min(1e-6)
    p = m[..., 0].clamp_min(1e-6)
    f = [p.log(), (sc[..., 0] / p).log(), m[..., 1], sc[..., 1].log(), m[..., 2], sc[..., 2].log(), m[..., 3],
         sc[..., 3].log()]
    if k0 is not None:
        lp, v = f[0], torch.arange(s.shape[1], device=s.device)
        step = torch.zeros_like(lp)
        step[:, 1:] = lp[:, 1:] - lp[:, :-1]
        f += [100 * torch.where(v[None] > k0[:, None], step, 0.0)]
    return torch.stack(f, -1)


def stat_norm(files, moves: bool = False):
    """The mean and sd (8,) float64 of stat_feats over every view of ``files``. ``moves``: (9,), with --stat-moves
    one, whose centre and scale are its median and half its 16th-to-84th percentile range: a view with a stub quote
    in it has a mean price far from the stock's, and the moves into and out of it would be the whole of an sd."""
    def read(f):
        with np.load(f) as c:
            s, first = torch.from_numpy(c["stats"]), c["first"]
        k0 = torch.from_numpy(-(-first.astype(np.int64) // 900))
        return stat_feats(s, k0 if moves else None)[k0[:, None] <= torch.arange(s.shape[1])[None]]
    with ThreadPoolExecutor(8) as ex:
        x = torch.cat(list(ex.map(read, files)))
    mu, sd = x.mean(0).numpy(), x.std(0).numpy()
    if moves:
        lo, mid, hi = np.percentile(x[:, -1].numpy(), [16, 50, 84])
        mu[-1], sd[-1] = mid, (hi - lo) / 2
    return mu, sd


def pca(files, dims: int):
    """mu (d,), W (d, dims) float64 from every view of ``files``: z = (h - mu) @ W is the first ``dims`` principal
    coordinates, each of unit variance. Also the eigenvalues, largest first."""
    n, s1, s2 = 0, 0.0, 0.0
    with ThreadPoolExecutor(8) as ex:
        for h, first, _ in ex.map(_read, files):
            x = h[first[:, None] <= 900 * np.arange(h.shape[1])[None]].astype(np.float64)
            n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + x.T @ x
    mu = s1 / n
    lam, U = np.linalg.eigh(s2 / n - np.outer(mu, mu))
    lam, U = lam[::-1], U[:, ::-1]
    return mu, U[:, :dims] / np.sqrt(lam[:dims]), lam


def _read_roles(f):
    """The day's views in the earlier days' roles (build_view_latents.py's roles/<date>.npz): [h1, h2]."""
    with np.load(f.parent / "roles" / f.name) as c:
        return [c[k] for k in sorted(k for k in c.files if k != "tickers")]


def _ahead(ex, fn, items, n: int = 8):
    """ex.map(fn, items), but no more than ``n`` results ahead of the one being taken (a day's role latents are
    two arrays the size of its own: read all at once, the cache is in memory twice over before it is on the GPU)."""
    futs = deque()
    for x in items:
        futs.append(ex.submit(fn, x))
        if len(futs) >= n:
            yield futs.popleft().result()
    while futs:
        yield futs.popleft().result()


def has_roles(files) -> bool:
    """Whether the cache holds its views in the earlier days' roles too (an encoder of views in their contexts'
    frames): all of ``files`` or none."""
    n = sum((f.parent / "roles" / f.name).exists() for f in files)
    assert n in (0, len(files)), f"{n} of {len(files)} days have their views in the earlier days' roles"
    return n > 0


def _rows(f) -> int:
    with np.load(f) as c:
        return len(c["first"])


def _tickers(f):
    with np.load(f) as c:
        return c["tickers"].astype(str)


def label_days(stems, frac: float, seed: int = 0):
    """The days (date strings) that labels are taken from when only a share ``frac`` of ``stems`` has them: every
    date draws a uniform number from (seed, the date) alone, and the round(frac x days) with the smallest are kept --
    so a smaller share's days are among a larger one's, they are spread over the whole span, and two lists that
    differ by a few dates keep nearly the same ones (the trainers here and train_sharpe_decoder.py each list their
    own). frac >= 1: all of them."""
    stems = sorted(stems)
    if frac >= 1:
        return stems
    u = np.array([np.random.default_rng([seed, int(s.replace("-", ""))]).random() for s in stems])
    keep = np.argsort(u, kind="stable")[:max(round(frac * len(stems)), 1)]
    return [stems[i] for i in sorted(keep)]


def context_files(files, calendar, back: int):
    """The ``back`` days of ``calendar`` (every day of the cache, sorted) before each of ``files`` that are not
    themselves among ``files``: what load_days must bring along (``extra``) for back_views."""
    at, have = {f: i for i, f in enumerate(calendar)}, set(files)
    return sorted({calendar[j] for f in files for j in range(max(at[f] - back, 0), at[f])} - have)


def prev_rows(files, calendar, dev):
    """For the rows of load_days(files[: n], ..., extra=files[n:]) (``files`` in that order): the row of the same
    ticker on the trading day before (the day before it in ``calendar``), -1 where that day is not loaded or the
    ticker is not in it."""
    with ThreadPoolExecutor(8) as ex:
        tick = list(ex.map(_tickers, files))
    off = np.concatenate([[0], np.cumsum([len(t) for t in tick])])
    at, slot = {f: i for i, f in enumerate(calendar)}, {f: i for i, f in enumerate(files)}
    prev = np.full(off[-1], -1, np.int64)
    for i, f in enumerate(files):
        j = slot.get(calendar[at[f] - 1]) if at[f] else None
        if j is None:
            continue
        o = np.argsort(tick[j])
        k = np.searchsorted(tick[j][o], tick[i]).clip(max=len(o) - 1)
        hit = tick[j][o][k] == tick[i]
        prev[off[i]:off[i + 1]][hit] = off[j] + o[k[hit]]
    return torch.from_numpy(prev).to(dev)


def load_days(files, mu, W, dev, extra=(), stats=None, roles: bool = False, into=None):
    """The cache of ``files`` on the GPU, whitened: z (rows, VMAX, dims) f16, r (rows, VMAX) f32, the sequences as
    int32 codes row * 32 + k (k = the first view), each row's day index, the first view the row's ticker has and
    the number of views of its day. z and r are allocated once (a torch.cat of the days would hold the cache twice,
    and the allocator keeps what it once held: 53 GB for a 22 GB cache). ``extra``: days loaded after them as
    context only (context_files) -- rows of z, r, the day index (from len(files) on), the first view and the number
    of views, but no sequences. ``stats`` (mean, sd) (stat_norm; a --stats predictor): z is wider by their length --
    after a view's whitened latent, its normaliser's features (8, or the 9 of --stat-moves), standardised and
    clipped at +- 8. ``roles``: also zb (2, rows, VMAX, .) f16 ON THE CPU, None without -- the same rows' views as
    the day before's and as two days before's (the cache's roles/, whitened as z is; back_views reads an earlier
    day's views from it, a batch's rows at a time). ``into`` (z, r), r may be None: the rows of tensors that exist
    already, of this shape (a --pool refill: a block's slice) -- they are filled in place, day by day, and returned,
    so the copy is never on the GPU beside the block it replaces (13 GB for five years: what an 80 GB card lacks)."""
    mu, W = torch.from_numpy(mu).to(dev).float(), torch.from_numpy(W).to(dev).float()
    d = W.shape[1]
    if stats is not None:
        smu, ssd = (torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev) for v in stats)
    n_own, files = len(files), [*files, *extra]
    with ThreadPoolExecutor(8) as ex:
        n = list(ex.map(_rows, files))
        shape = (sum(n), VMAX, d + (len(smu) if stats is not None else 0))
        if into is None:
            Z = torch.zeros(shape, dtype=torch.float16, device=dev)
            R = torch.full(shape[:2], float("nan"), dtype=torch.float32, device=dev)
        else:
            Z, R = into
            assert not roles and Z.shape == shape and Z.dtype == torch.float16, (tuple(Z.shape), shape)
            Z.zero_()
            if R is None:
                R = torch.full(shape[:2], float("nan"), dtype=torch.float32, device=dev)
            else:
                assert R.shape == shape[:2] and R.dtype == torch.float32, (tuple(R.shape), shape)
                R.fill_(float("nan"))
        ZB = torch.zeros((2, *Z.shape), dtype=torch.float16) if roles else None
        seq, K0, NV, o = [], [], [], 0
        for i, ((h, first, r, *s), hb) in enumerate(zip(ex.map(partial(_read, stats=stats is not None), files),
                                                        _ahead(ex, _read_roles, files) if roles else files)):
            N, V = h.shape[:2]
            Z[o:o + N, :V, :d] = ((torch.from_numpy(h).to(dev) - mu) @ W).half()
            k0 = -(-first.astype(np.int64) // 900)                             # the first view the ticker has
            if s:
                x = stat_feats(torch.from_numpy(s[0]).to(dev), torch.from_numpy(k0).to(dev) if len(smu) > NS else None)
                Z[o:o + N, :V, d:] = ((x - smu) / ssd).clamp(-8, 8).half()
            if roles:
                assert len(hb) == 2 and hb[0].shape == h.shape, files[i]
                for b, x in enumerate(hb):
                    ZB[b, o:o + N, :V, :d] = ((torch.from_numpy(x).to(dev) - mu) @ W).half().cpu()
                ZB[:, o:o + N, :V, d:] = Z[o:o + N, :V, d:].cpu()
            R[o:o + N, :V] = torch.from_numpy(r).to(dev)
            K0.append(k0), NV.append(np.full(N, V, np.int64))
            for k in range(max(V - SEQ + 1, 0) if i < n_own else 0):
                seq.append(((np.flatnonzero(k0 <= k) + o) * 32 + k).astype(np.int32))
            o += N
    day = np.repeat(np.arange(len(files), dtype=np.int32), n)
    return (Z, R, torch.from_numpy(np.concatenate(seq)).to(dev), torch.from_numpy(day).to(dev),
            torch.from_numpy(np.concatenate(K0)).to(dev), torch.from_numpy(np.concatenate(NV)).to(dev), ZB)


class Pool:
    """--pool: more copies than the GPU holds. A copy is a training set of its own (the same stock-days, their windows
    shifted otherwise), and the predictor is to draw each stock-day from any of ``sets`` = 1 + len(names) of them --
    the cache and ``names`` = [*--copies, *--pool] -- as often from one as from another over the run, with the cache
    and ``slots`` = len(--copies) of them on the GPU at a time.

    The run is cut into len(names) segments of as many steps. Copy i is drawn from in segments i - (slots - 2) .. i
    (the first ones, short of segments at the start, again at the end: they are read a second time for it), so
    slots - 1 copies are in use in any segment and the block the last one has left is read anew in a thread, from the
    disk, for the next segment -- copy v goes to block 1 + v % slots. A draw is the cache with probability 1 / sets,
    else one of the segment's slots - 1 copies, uniformly: every set gets a share 1 / sets of the run's draws. A
    segment whose copy is not read yet waits for it (``waited``)."""

    def __init__(self, names, slots: int, steps: int, refill):
        assert slots >= 2 and len(names) > slots, "--pool: at least two --copies, and a copy more than they are"
        self.names, self.S, self.m, self.steps, self.refill = list(names), slots, len(names), steps, refill
        self.ex, self.job, self.seg, self.waited, self.read = ThreadPoolExecutor(1), None, 0, 0.0, []

    def segment(self, step: int) -> int:                       # steps 1 .. steps
        return min((step - 1) * self.m // self.steps, self.m - 1)

    def _load(self, v: int) -> None:
        t = time.time()
        self.refill(1 + v % self.S, self.names[v % self.m])
        self.read.append(time.time() - t)

    def blocks(self, step: int, n: int, gen, dev):
        """The block of each of a step's ``n`` draws."""
        j = self.segment(step)
        if j != self.seg:                                      # a new segment: its newest copy is there, or is waited for
            assert j == self.seg + 1
            if self.job is not None:
                t = time.time()
                self.job.result()
                self.waited += time.time() - t
            self.seg, self.job = j, None
            v = j + self.S - 1                                 # the copy segment j + 1 adds: into the block now left
            if j <= self.m - 2:
                self.job = self.ex.submit(self._load, v)
            print(f"--pool: segment {j + 1}/{self.m} from step {step}, on the copies "
                  f"{' '.join(self.names[(j + t) % self.m] for t in range(self.S - 1))}"
                  + (f"; reading {self.names[v % self.m]} for the next" if self.job else "")
                  + (f" (the last one read in {self.read[-1]:.0f}s; waited {self.waited:.0f}s so far)" if self.read else ""),
                  flush=True)
        own = torch.rand(n, device=dev, generator=gen) * (self.m + 1) < 1
        return torch.where(own, 0, 1 + (j + torch.randint(self.S - 1, (n,), device=dev, generator=gen)) % self.S)


def copy_blocks(copies, enc_name: str, own, extra):
    """--copies: for each augmented copy of the cache (build_view_latents.py --aug: CACHE / <encoder>__<name>), the
    files of its block of rows -- its own files of the days ``own``, then the cache's ``extra`` (context days before
    them) -- with the same tickers, row for row, as [*own, *extra]: loaded after those as load_days' ``extra``, block
    c's rows are the cache's plus c x (the rows of a block). The cache may itself be a copy (--enc <encoder>__shift1:
    a run that shifts always -- its steps, validation and test days are shifted windows too, the cache <encoder> is
    never read); the copies are then the other ones of <encoder>."""
    out = []
    for c in copies:
        d = CACHE / f"{enc_name.split('__')[0]}__{c}"
        assert d != own[0].parent, f"--copies {c}: the cache itself"
        b = [d / f.name for f in own]
        miss = [f.name for f in b if not f.exists()]
        assert not miss, f"--copies {c}: {len(miss)} of the {len(own)} days are not in {d} (the first: {miss[0]})"
        with ThreadPoolExecutor(8) as ex:
            assert all(np.array_equal(x, y) for x, y in zip(ex.map(_tickers, b), ex.map(_tickers, own))), \
                f"--copies {c}: not the cache's tickers"
        out.append([*b, *extra])
    return out


def load_rewards(files, dev):
    """The round trips' components of the cache's days, on load_days' rows: (rows, VMAX, 6) float32 in
    trade_rewards.KEYS' order, NaN where there is none. A copy of the cache with windows of its own
    (build_view_latents.py --aug shift) has them in its files."""
    def read(f):
        with np.load(f) as h:
            if "ret" in h.files:
                return np.stack([h[k] for k in TR.KEYS], -1)
            with np.load(REW / f.name) as c:
                assert np.array_equal(c["tickers"], h["tickers"]), f.name
                return np.stack([c[k] for k in TR.KEYS], -1)
    with ThreadPoolExecutor(8) as ex:
        q = list(ex.map(read, files))
    Q = torch.full((sum(len(x) for x in q), VMAX, len(TR.KEYS)), float("nan"), dtype=torch.float32, device=dev)
    o = 0
    for x in q:
        Q[o:o + len(x), :x.shape[1]] = torch.from_numpy(x).to(dev)
        o += len(x)
    return Q


def gather(z, code):
    """(b,) sequence codes -> their four latents (b, 4, dims) float32."""
    row, k = (code // 32).long(), (code % 32).long()
    return z[row[:, None], k[:, None] + torch.arange(SEQ, device=z.device)].float()


def day_views(z, k0, row, n: int = VMAX - 1):
    """The first ``n`` views of stock-days ``row`` from each ticker's first one: (b, n, dims) float32 (past the day's
    last view: whatever is there -- the predictor is causal, and nothing is read or scored at those positions)."""
    j = (k0[row][:, None] + torch.arange(n, device=z.device)).clamp(max=VMAX - 1)
    return z[row[:, None], j].float()


def back_views(z, k0, nv, prev, row, back: int, zb=None):
    """The 26 views of each of the ``back`` trading days before stock-days ``row``, oldest day first:
    (b, 26 back, dims) float32, and where there is no view (b, 26 back) -- the ticker is not in the cache that day
    (prev_rows), or the view is before its first one or past the day's last. ``zb`` (load_days, roles): the views
    of the day i before are read in that role -- the frame of the context they are in here -- and not as their own
    day's."""
    views, x, miss, p = torch.arange(VMAX, device=z.device), [], [], row
    assert zb is None or back <= len(zb), f"the cache holds its views in {len(zb)} earlier days' roles"
    for i in range(back):
        p = torch.where(p >= 0, prev[p.clamp(min=0)], p)
        q = p.clamp(min=0)
        x.append((z[q] if zb is None else zb[i][q.cpu()].to(z.device)).float())
        miss.append((p < 0)[:, None] | (views[None] < k0[q][:, None]) | (views[None] >= nv[q][:, None]))
    return torch.cat(x[::-1], 1), torch.cat(miss[::-1], 1)


def view_times(first, n: int = VMAX):
    """The time of day of ``n`` whole 15-minute views in a row, the first one starting at ``first`` (a tensor, in
    views since the open: (b,) -> (b, n)): their middles, in views since the open (train_wm_e2e.clock)."""
    return first[..., None] + torch.arange(n, device=first.device) + 0.5


def day_token(flag, out: str, back: int) -> bool:
    """Whether a run's predictor has the end-of-day token. Named (--day-token, --no-day-token): as named. Not
    named: it has, where there are earlier days in the sequence."""
    if flag is not None or not back:
        return bool(flag)
    print("an end-of-day token after every earlier day (--no-day-token: without)", flush=True)
    return True


def with_days(pred, c, miss, x, keep=None, t=None, ct=None, **kw):
    """The predictor's output at the positions of ``x`` (b, n, dims), the views of a day so far, read after ``c``
    (b, 26 back, dims), the 26 views of each of the ``back`` trading days before it, oldest first, and ``miss``
    (b, 26 back), where there is none -- each earlier day followed by the between-days token if the predictor has
    one (--day-token): 27 positions a day, the token the last. ``keep`` (b, 26 back): the earlier days' positions
    that are read (Predictor.forward's keep; the tokens and the day's own are). A predictor told when a token is
    (--pos clock): ``t`` (b, n), the time of day of the positions of ``x`` (view_times); the earlier days' views
    are the lattice's unless ``ct`` (b, 26 back) says otherwise, a between-days token is at the close, and day j
    of the ``back`` is back - j trading days ago."""
    b, n, back, sep = len(x), x.shape[1], c.shape[1] // VMAX, None
    tick = getattr(pred, "pe", None) == "clock"
    if tick:
        if ct is None:
            ct = view_times(x.new_zeros(1)).repeat(1, back).expand(b, -1)
        ct = ct.view(b, back, VMAX)
        cd = torch.arange(back, 0, -1, device=x.device)[None, :, None].expand(b, back, VMAX).float()
        if hasattr(pred, "sep"):
            ct = torch.cat([ct, ct.new_full((b, back, 1), float(VMAX))], 2)
            cd = torch.cat([cd, cd[..., :1]], 2)
        kw["when"] = (torch.cat([ct.flatten(1), t], 1), torch.cat([cd.flatten(1), torch.zeros_like(t)], 1))
    if hasattr(pred, "sep"):
        c = torch.cat([c.view(b, back, VMAX, -1), c.new_zeros(b, back, 1, c.shape[-1])], 2).flatten(1, 2)
        miss = torch.cat([miss.view(b, back, VMAX), miss.new_zeros(b, back, 1)], 2).flatten(1)
        if keep is not None:
            keep = torch.cat([keep.view(b, back, VMAX), keep.new_ones(b, back, 1)], 2).flatten(1)
        at = torch.arange((VMAX + 1) * back + n, device=x.device)
        sep = (at % (VMAX + 1) == VMAX) & (at < (VMAX + 1) * back)
    if keep is not None:
        kw["keep"] = torch.cat([keep, keep.new_ones(b, n)], 1)
    return pred(torch.cat([c, x], 1), miss=torch.cat([miss, miss.new_zeros(b, n)], 1), last=n, sep=sep, **kw)


def run_days(pred, z, k0, nv, prev, row, back: int = 0, n: int = VMAX - 1, zb=None):
    """The predictor's output at the first ``n`` views of stock-days ``row`` (b, n, .): read from the day so far, and
    from the ``back`` trading days before it (back_views, with_days; ``zb``: in their roles)."""
    x = day_views(z, k0, row, n)
    t = view_times(k0[row].float(), n) if getattr(pred, "pe", None) == "clock" else None     # position i: view k0 + i
    if not back:
        return pred(x) if t is None else pred(x, when=(t, torch.zeros_like(t)))
    return with_days(pred, *back_views(z, k0, nv, prev, row, back, zb), x, t=t)


def ic_sample(r, seq, day, n_cells: int, rng):
    """All labelled sequences of ``n_cells`` random (day, target view) cells: codes (on the GPU), raw return, cell id
    (numpy). Worked out on the CPU: on the GPU its temporaries are 5 GB next to the cache."""
    sq, dev = seq.cpu().numpy(), seq.device
    row, k = sq >> 5, sq & 31
    y = r.cpu().numpy()[row, k + SEQ - 1]
    keep = np.isfinite(y)
    sq, y, cell = sq[keep], y[keep], day.cpu().numpy()[row[keep]].astype(np.int64) * 32 + k[keep]
    cells = np.unique(cell)
    m = np.isin(cell, cells[rng.choice(len(cells), min(n_cells, len(cells)), replace=False)])
    return torch.from_numpy(sq[m]).to(dev), y[m].astype(np.float64), cell[m]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True, help="the encoder whose cache to train on (name or lejepa15 checkpoint)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-dates", nargs=2, default=["2013-12-31", "2014-12-31"], metavar=("LAST_TRAIN", "LAST_VAL"),
                    help="the last training day and the last day of the year after (evaluated, never trained on); "
                    "every fold passes its own")
    ap.add_argument("--start-date", default="2009-01-01", help="the first training day (a fold: 5 calendar years)")
    ap.add_argument("--dims", type=int, default=64, help="principal directions of the latent the predictor works in")
    ap.add_argument("--pca-days", type=int, default=60, help="training days the principal directions are taken from")
    ap.add_argument("--epochs", type=float, default=10.0, help="passes over the training sequences")
    ap.add_argument("--batch", type=int, default=1024, help="stock-days a step (--ctx 3: sequences)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--pred-layers", type=int, default=6)
    ap.add_argument("--pred-width", type=int, default=384)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--last-only", action="store_true", help="loss on the forecast of the fourth view only")
    ap.add_argument("--ctx", choices=["3", "day"], default="day", help="the context of a forecast: every view of "
                    "the day before the target (the default; --batch is then stock-days), or the three views before "
                    "it")
    ap.add_argument("--days-back", type=int, default=None, help="--ctx day: the trading days before the stock-day "
                    "that its sequence starts with (26 views each; default 2, and 0 with --ctx 3)")
    ap.add_argument("--day-token", action=argparse.BooleanOptionalAction, default=None, help="--days-back: a learned "
                    "between-days (end-of-day) token after every earlier day (on by default; --no-day-token: without)")
    ap.add_argument("--pos", choices=["learned", "sin", "rope", "clock"], default="learned", help="the predictor's positions: "
                    "a learned vector each, the fixed sinusoidal embedding, rotary embeddings in the attention, or two "
                    "sinusoidal embeddings: of the time of day and of how many days ago (--ctx day)")
    ap.add_argument("--stats", action=argparse.BooleanOptionalAction, default=False, help="the predictor also reads "
                    "each view's own normaliser (the price level and scale, the book-size, volume and trade-count "
                    "means and scales the view was normalised by): 8 features beside the latent of every token it "
                    "reads. Off by default (--no-stats: the latents alone, what every reported model reads; --stats "
                    "measured worse)")
    ap.add_argument("--stat-moves", action="store_true", help="--stats: one more feature, the view's log price less "
                    "that of the view before")
    ap.add_argument("--roles", action=argparse.BooleanOptionalAction, default=None, help="--days-back on the cache "
                    "of an encoder of views in their contexts' frames: the earlier days' views are read in the frame "
                    "of the stock-day's context (the cache's roles/; the default where the cache has them). "
                    "--no-roles: every day's views in its own day's frame (the two days before it)")
    ap.add_argument("--sup", action="store_true", help="train the predictor (+ a linear head) on the return: RankNet "
                    "within (day, target view) cells")
    ap.add_argument("--cell-size", type=int, default=128, help="--sup: sequences drawn from each cell of a batch")
    ap.add_argument("--label", choices=["vwap", "traded"], default="vwap", help="--sup: the return that is ranked. "
                    "vwap: the cache's (the window's first minute to the next window's, at volume-weighted prices); "
                    "traded: the return the trade transformer and the decoder are graded on (view_rewards' ret: the "
                    "quote midpoint 10 s into the window to its end, less the market ETF's), on the decisions they "
                    "grade and no others")
    ap.add_argument("--decide", action="store_true", help="train the predictor (+ a buy / sell / nothing head) on "
                    "the trade's reward (--ctx day)")
    ap.add_argument("--efq", type=float, default=0.5, help="--decide: the share of the quoted half-spread paid each way")
    ap.add_argument("--vol-floor", type=float, default=1e-4, help="--decide: floor on the realised volatility")
    ap.add_argument("--clip", type=float, default=10.0, help="--decide: rewards are clipped at +- this in the loss")
    ap.add_argument("--entropy", type=float, default=1.0, help="--decide: the weight of the policy's entropy in "
                    "the objective (trade_rewards.policy_loss)")
    ap.add_argument("--head-hidden", type=int, default=128)
    ap.add_argument("--val-days", type=int, default=100, help="validation-year days held on the GPU")
    ap.add_argument("--val-seqs", type=int, default=1_000_000)
    ap.add_argument("--ic-cells", type=int, default=600, help="cells of the training years / of the validation years")
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--max-days", type=int, default=0, help="train on this many (evenly spaced) days: a smoke test")
    ap.add_argument("--train-frac", type=float, default=1.0, help="train on this share of the training days alone "
                    "(label_days: a nested random subset, spread over the span) -- how much a model that needs "
                    "labels gets out of fewer of them. The principal directions (and --stats' scales), which need "
                    "no label, are still taken from all the training days")
    ap.add_argument("--frac-seed", type=int, default=0, help="--train-frac: which days")
    ap.add_argument("--min-steps", type=int, default=0, help="at least this many steps, however few the training "
                    "days (--train-frac: --epochs passes over a small share of the days are too few steps to fit)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--copies", nargs="*", default=[], metavar="NAME", help="--ctx day: train on augmented copies "
                    "of the cache too (build_view_latents.py --aug; the cache <encoder>__<NAME>, e.g. warp1 shift2), "
                    "as a predictor on views drawn anew in every step would be: each training stock-day (--sup: "
                    "each day of a batch, all its stocks together) is read from the cache or one of the copies, "
                    "drawn uniformly. The steps, the principal directions and every evaluation are the cache's. "
                    "--enc <encoder>__shift1 --copies shift2 shift3 shift4: every stage on shifted windows (the "
                    "cache is then a copy itself, with its validation and test days), the 15-minute grid never read")
    ap.add_argument("--pool", nargs="*", default=[], metavar="NAME", help="with --copies (--ctx day: the latent "
                    "predictor, or the return model of --sup): further copies of the cache, more than the GPU holds. "
                    "Every training stock-day (--sup: every day of a batch) is drawn from the cache or one of "
                    "[*--copies, *--pool], each of these sets as often as another over the run; len(--copies) of "
                    "them are on the GPU at a time and go through it in segments of the run (Pool). With as many "
                    "sets as --epochs, a stock-day's window is read once on average")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    FL.cap_gpu()
    assert not args.pool or (args.copies and args.ctx == "day"), "--pool: with --copies and --ctx day"
    assert not args.copies or (args.ctx == "day" and not args.decide and not args.stats), \
        "--copies: with --ctx day, of the latents alone, without --decide"
    assert not args.decide or (args.ctx == "day" and not args.sup), "--decide: with --ctx day, without --sup"
    assert args.label == "vwap" or args.sup, "--label traded: with --sup"
    if args.days_back is None:
        args.days_back = 2 if args.ctx == "day" else 0
    assert not args.days_back or args.ctx == "day", "--days-back: with --ctx day"
    assert not args.day_token or args.days_back, "--day-token: with --days-back"
    args.day_token = day_token(args.day_token, args.out, args.days_back)
    dev = "cuda"
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng, gen = np.random.default_rng(args.seed), torch.Generator(device=dev).manual_seed(args.seed)
    enc_name = Path(args.enc).parent.name if Path(args.enc).is_file() else args.enc
    files = sorted((CACHE / enc_name).glob("2*.npz"))
    tr = [f for f in files if args.start_date <= f.stem <= args.split_dates[0]]
    va = [f for f in files if args.split_dates[0] < f.stem <= args.split_dates[1]]

    def spaced(x, n):
        return [x[i] for i in np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int))]

    tr, va = spaced(tr, args.max_days) if args.max_days else tr, spaced(va, args.val_days)
    t0 = time.time()
    mu, W, lam = pca(spaced(tr, args.pca_days), args.dims)
    k = W.shape[1]
    print(f"{enc_name}: eigenvalues of the latent " + ", ".join(
        f"{lam[i]:.1e}" for i in (0, 1, 3, 7, 15, 31, 63, 127) if i < len(lam))
        + f" (1st, 2nd, 4th, 8th, ...); participation ratio {lam.sum() ** 2 / (lam ** 2).sum():.1f}; the first {k} "
        f"hold all but {lam[k:].sum() / lam.sum():.1e} of the variance", flush=True)
    back = args.days_back
    assert args.stats or not args.stat_moves, "--stat-moves: with --stats"
    st = stat_norm(spaced(tr, args.pca_days), args.stat_moves) if args.stats else None
    if args.train_frac < 1:
        keep = set(label_days([f.stem for f in tr], args.train_frac, args.frac_seed))
        print(f"--train-frac {args.train_frac:g}: {len(keep)} of the {len(tr)} training days", flush=True)
        tr = [f for f in tr if f.stem in keep]
    xt, xv = context_files(tr, files, back), context_files(va, files, back)   # earlier days not among the days themselves
    if st:
        print("the views' normalisers, mean (sd) over those days: " + ", ".join(
            f"{a} {m:.2f} ({s:.2f})" for a, m, s in zip(
                ("log price", "log price scale / price", "book size", "log its scale", "volume", "log its scale",
                 "trade count", "log its scale", "% from the view before"), *st)),
              flush=True)
    roles = bool(back) and has_roles([*tr, *xt, *va, *xv]) if args.roles is None else args.roles
    assert not roles or back, "--roles: with --days-back"
    assert not (roles and args.copies), "--copies: of a cache without roles"
    blocks = copy_blocks(args.copies, enc_name, tr, xt)        # --copies: each one's rows after the cache's own
    z, r, seq, day, k0, nv, zb = load_days(tr, mu, W, dev, [*xt, *(f for b in blocks for f in b)], st, roles)
    nb, rb = len(blocks) + 1, len(z) // (len(blocks) + 1)      # nb blocks of rb rows: the cache, then the copies
    assert len(z) == nb * rb
    zv, rv, seqv, dayv, k0v, nvv, zbv = load_days(va, mu, W, dev, xv, st, roles)

    def traded_label(rr, ff, o: int, hi: int):
        """--label traded: rows o..hi of rr (the days ``ff``, then their context days) get the traded return where a
        trade is graded (train_sharpe_transformer.Days' ok) and no label elsewhere -- the context days have none.
        Returns the labels there are now and the ones there were."""
        q = dict(zip(TR.KEYS, load_rewards(ff, dev).unbind(-1)))
        nq = len(q["ret"])
        ok = torch.isfinite(rr[o:o + nq]) & (q["hs_pre"] > 0) & (q["rv_pre"] > 0)
        for kk in ("ret", "hs_in", "hs_out"):
            ok &= torch.isfinite(q[kk])
        was = int(torch.isfinite(rr[o:hi]).sum())
        rr[o:o + nq] = torch.where(ok, q["ret"], torch.nan)
        rr[o + nq:hi] = torch.nan
        return int(ok.sum()), was

    if args.label == "traded":                             # the label: the traded return, where a trade is graded
        for rr, ff, o in ((r, tr, 0), *((r, b[:len(tr)], (c + 1) * rb) for c, b in enumerate(blocks)), (rv, va, 0)):
            now, was = traded_label(rr, ff, o, o + rb if rr is r else len(rr))
            print(f"--label traded: {now:,} labels (the graded decisions) of "
                  + (f"{ff[0].parent.name}'s" if o else "the cache's") + f" {was:,}", flush=True)
    if (CACHE / enc_name / "roles").is_dir():
        print("the earlier days' views are read " + ("in the frame of the stock-day's context (roles/: "
              f"{2 * (zb.numel() + zbv.numel()) / 2 ** 30:.1f} GB in memory, not on the GPU)" if roles
              else "as their own day's (each day in the frame of the two days before it)"), flush=True)
    nt, nva = int((day < len(tr)).sum()), int((dayv < len(va)).sum())          # the rows of the days themselves
    prev, prevv = (prev_rows([*tr, *xt], files, dev), prev_rows([*va, *xv], files, dev)) if back else (None, None)
    if blocks:
        assert bool((day[:rb] == day[rb:2 * rb] - (len(tr) + len(xt))).all())
        if back:                                           # a copy's stock-day: the day before from the same copy
            assert len(prev) == rb
            prev = torch.cat([torch.where(prev >= 0, prev + c * rb, prev) for c in range(nb)])
        print(f"--copies {' '.join(args.copies)}: every training stock-day is read from the cache or one of these "
              f"{len(blocks)} augmented copies of it, drawn uniformly"
              + (" (a day of a batch: all its stocks from the same one)" if args.sup else "") + "; views with a "
              "label, the cache's and theirs: " + ", ".join(
                  f"{int(torch.isfinite(r[c * rb:c * rb + nt]).sum()):,}" for c in range(nb)), flush=True)
    whole = args.ctx == "day"
    print(f"train {len(tr)} days, {nt:,} stock-days, {len(seq):,} sequences; val {len(va)} days, {len(seqv):,} "
          f"sequences; loaded in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB on the GPU",
          flush=True)
    if back:
        print(f"{back} trading days before each stock-day as context ({VMAX * back} + {VMAX - 1} views"
              + (f", a between-days token after each of the {back}" if args.day_token else "") + "): the day before "
              f"is in the cache for {float((prev[:nt] >= 0).float().mean()):.1%} of the training stock-days and "
              f"{float((prevv[:nva] >= 0).float().mean()):.1%} of the validation ones; {len(xt)} + {len(xv)} days "
              f"loaded as context only", flush=True)

    pred_kw = dict(d=k, width=args.pred_width, layers=args.pred_layers, drop=args.drop) \
        | ({"max_len": VMAX} if whole else {}) | ({"max_len": VMAX * (back + 1), "missing": True} if back else {}) \
        | ({"max_len": (VMAX + 1) * back + VMAX, "sep": True} if args.day_token else {}) \
        | ({"pos": args.pos} if args.pos != "learned" else {}) | ({"d_in": k + len(st[0])} if st else {})
    pred = T.Predictor(**pred_kw).to(dev)
    meter = FL.Meter("eval").watch(pred)                     # the FLOPs of every pass of it (flops.py); training's from the loop on
    head = torch.nn.Linear(k, 1).to(dev) if args.sup else None
    if args.decide:
        head = TR.DecisionHead(k, hidden=args.head_hidden).to(dev)
        Q, Qv = load_rewards(tr, dev), load_rewards(va, dev)
        qs = Q[torch.randint(len(Q), (200_000,), device=dev, generator=gen)]
        qs = TR.side(qs[TR.valid(qs)], args.efq, args.vol_floor)
        s_mu, s_sd = qs.mean(0), qs.std(0)
    params = [*pred.parameters(), *(head.parameters() if head else [])]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    n_train = nt if whole else len(seq)
    if whole:                                              # a day's stock-days are consecutive rows
        dcnt = torch.bincount(day[:nt].long())
        dstart, n_cells = torch.cumsum(dcnt, 0) - dcnt, args.batch // args.cell_size
        views = torch.arange(VMAX, device=dev)
        if args.decide:
            n_dec = sum(int(((views[None] >= k0[s:min(s + 2 ** 20, nt), None] + 3)
                             & (views[None] < nv[s:min(s + 2 ** 20, nt), None])
                             & TR.valid(Q[s:s + 2 ** 20])).sum()) for s in range(0, nt, 2 ** 20))
            print(f"decisions: {n_dec:,} (stock-day, target view) of {nt:,} training stock-days; side features "
                  f"mean {[round(float(v), 2) for v in s_mu]} sd {[round(float(v), 2) for v in s_sd]}", flush=True)
        if args.sup:
            print(f"supervised: {int(torch.isfinite(r[:nt]).sum()):,} labelled (stock-day, target view) of {nt:,} "
                  f"training stock-days; a batch is {n_cells} days x {args.cell_size} stock-days", flush=True)
    elif args.sup:                                         # the labelled sequences, grouped by (day, target view) cell
        ok = torch.isfinite(r[(seq // 32).long(), (seq % 32).long() + SEQ - 1])
        lab = seq[ok]
        cid = day[(lab // 32).long()].long() * 32 + lab % 32
        o = torch.argsort(cid)
        lab, cid = lab[o], cid[o]
        cnt = torch.unique_consecutive(cid, return_counts=True)[1]
        start = torch.cumsum(cnt, 0) - cnt
        start, cnt = start[cnt >= 20], cnt[cnt >= 20]
        n_train, n_cells = int(cnt.sum()), args.batch // args.cell_size
        del ok, cid, o
        print(f"supervised: {n_train:,} labelled training sequences in {len(cnt):,} cells; a batch is {n_cells} cells "
              f"x {args.cell_size}", flush=True)
    steps = max(int(args.epochs * n_train / args.batch), args.min_steps)
    steps = min(steps, args.max_steps) if args.max_steps else steps
    warm = min(args.warmup, max(steps // 5, 1))                # a run of few steps: a fifth of them at most
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / max(steps, 1)))))
    print(f"predictor {sum(p.numel() for p in pred.parameters()) / 1e6:.1f}M parameters; {steps:,} steps of "
          f"{args.batch} = {steps * args.batch / n_train:.2f} epochs"
          + (" (stock-days: every view of the day before the target is its context)" if whole else ""), flush=True)

    # fixed evaluation samples
    val_codes = seqv[torch.randint(len(seqv), (min(args.val_seqs, len(seqv)),), device=dev, generator=gen)]
    ic_tr, ic_va = ic_sample(r, seq, day, args.ic_cells, rng), ic_sample(rv, seqv, dayv, args.ic_cells, rng)
    y = np.concatenate([ic_tr[1], ic_va[1]])
    cell = np.concatenate([ic_tr[2], ic_va[2] + (1 << 40)])                    # validation cells after the training ones
    code = np.unique(cell, return_inverse=True)[1]
    part = np.concatenate([np.zeros(len(ic_tr[1]), bool), np.ones(len(ic_va[1]), bool)])
    score, cday = PR.cell_scores(y, code), cell // 32
    print(f"IC samples: {len(ic_tr[1]):,} training-year sequences in {len(np.unique(ic_tr[2])):,} cells, "
          f"{len(ic_va[1]):,} validation-year in {len(np.unique(ic_va[2])):,}", flush=True)

    def forward(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return pred(x[:, :3]).float()

    def days(zz, kk, row, n: int = VMAX - 1):
        """--ctx day: the predictor's output at the first ``n`` views of stock-days ``row`` (position i: of view
        k0 + i + 1), read from the day so far and the --days-back days before it."""
        bs = len(row) if torch.is_grad_enabled() else 400_000 // ((VMAX + args.day_token) * back + n)   # evaluation
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([run_days(pred, zz, kk, *((nv, prev) if zz is z else (nvv, prevv)), row[s:s + bs], back,
                                       n, zb if zz is z else zbv).float() for s in range(0, len(row), bs)])

    def forecast(zz, kk, c):
        """The predictor's output for the target (fourth) view of sequences ``c``, (b, dims): from the three views
        before it, or (--ctx day) from every view of the day before it."""
        if not whole:
            return forward(gather(zz, c))[:, -1]
        row, j = (c // 32).long(), (c % 32).long() + SEQ - 1
        return days(zz, kk, row)[torch.arange(len(c), device=dev), j - 1 - kk[row]]

    def decide(zz, kk, nn, QQ, row):
        """Stock-days ``row`` -> the head's logits (b, 25, 3) at every position (position i decides on view
        k0 + i + 1), that view's components (NaN -> 0) and whether it is a decision: the view exists, three views
        of context before it, every component there."""
        j = kk[row][:, None] + 1 + views[None, :VMAX - 1]
        q = QQ[row[:, None], j.clamp(max=VMAX - 1)]
        ok = (j < nn[row][:, None]) & (views[None, :VMAX - 1] >= 2) & TR.valid(q)
        q = torch.nan_to_num(q)
        return head(days(zz, kk, row), (TR.side(q, args.efq, args.vol_floor) - s_mu) / s_sd), q, ok

    def head_score(zz, kk, c):
        return head(forecast(zz, kk, c)).squeeze(-1)           # the head in fp32, as train_wm_e2e.sup_loss

    @torch.no_grad()
    def feats(fn, bs=16384):
        """fn(the cache, its rows' first views, a batch of sequence codes) -> features, over the IC samples
        (training rows, then validation)."""
        return np.concatenate([fn(zz, kk, cc[s:s + bs]).float().cpu().numpy()
                               for zz, kk, cc in ((z, k0, ic_tr[0]), (zv, k0v, ic_va[0]))
                               for s in range(0, len(cc), bs)])

    def ic_of(X) -> tuple[float, float]:
        p = PR.ridge_probe(X, score, code, ~part)
        return PR.ic(p[part], y[part], cell[part], cday[part])

    x_ctx = feats(lambda zz, kk, c: gather(zz, c)[:, :3, :k].flatten(1))       # [..., :k]: the latent, without --stats
    base = {"ic_h_ctx": ic_of(x_ctx), "ic_h_tgt": ic_of(feats(lambda zz, kk, c: gather(zz, c)[:, 3, :k]))}
    print("frozen latents, validation-year cells: " + ", ".join(f"{a} {v[0]:.4f} (se {v[1]:.4f})" for a, v in base.items()),
          flush=True)
    bands = [(a, min(b, k)) for a, b in ((0, 4), (4, 16), (16, k)) if a < k]

    @torch.no_grad()
    def evaluate_sup() -> dict:
        pred.eval()
        torch.backends.cuda.enable_cudnn_sdp(False)
        p = feats(lambda zz, kk, c: head_score(zz, kk, c)[:, None])[:, 0].astype(np.float64)
        m = {"train_ic": PR.ic(p[~part], y[~part], cell[~part], cday[~part])[0]}
        m["val_ic"], m["val_ic_se"] = PR.ic(p[part], y[part], cell[part], cday[part])
        zh = feats(forecast)
        m["val_ic_zh"], m["val_ic_zh_se"] = ic_of(zh)
        m["val_ic_ctxzh"] = ic_of(np.concatenate([x_ctx, zh], 1))[0]
        torch.backends.cuda.enable_cudnn_sdp(True)
        pred.train()
        return m

    @torch.no_grad()
    def evaluate_decide() -> dict:
        pred.eval()
        torch.backends.cuda.enable_cudnn_sdp(False)
        L, C, D = [], [], []
        for s in range(0, nva, 8192):                           # every decision of the held validation days
            row = torch.arange(s, min(s + 8192, nva), device=dev)
            lg, q, ok = decide(zv, k0v, nvv, Qv, row)
            L.append(lg[ok]), C.append(q[ok]), D.append(dayv[row][:, None].expand_as(ok)[ok])
        m = {f"val_{a}": v for a, v in TR.policy_stats(torch.cat(L), torch.cat(C), torch.cat(D), args.efq,
                                                       args.vol_floor).items()}

        def score(zz, kk, c):                                   # buy - sell, on the IC sample's sequences
            q = torch.nan_to_num((Q if zz is z else Qv)[(c // 32).long(), (c % 32).long() + SEQ - 1])
            lg = head(forecast(zz, kk, c), (TR.side(q, args.efq, args.vol_floor) - s_mu) / s_sd)
            return (lg[:, 0] - lg[:, 1])[:, None]
        p = feats(score)[:, 0].astype(np.float64)
        m["train_ic"] = PR.ic(p[~part], y[~part], cell[~part], cday[~part])[0]
        m["val_ic"], m["val_ic_se"] = PR.ic(p[part], y[part], cell[part], cday[part])
        torch.backends.cuda.enable_cudnn_sdp(True)
        pred.train()
        return m

    @torch.no_grad()
    def evaluate() -> dict:
        if args.decide:
            return evaluate_decide()
        if args.sup:
            return evaluate_sup()
        pred.eval()
        torch.backends.cuda.enable_cudnn_sdp(False)            # its plan for a batch this size is an invalid launch
        se, sp = torch.zeros(3, k, device=dev), torch.zeros(3, k, device=dev)
        s1, s2, n = torch.zeros(3, k, device=dev), torch.zeros(3, k, device=dev), 0
        for s in range(0, len(val_codes), 16384):
            xf = gather(zv, val_codes[s:s + 16384])
            x = xf[..., :k]
            if whole:                                           # the fourth view alone, from the whole day before it
                e = (forecast(zv, k0v, val_codes[s:s + 16384]) - x[:, 3]).square().sum(0)
                se[2], s1[2], s2[2], n = se[2] + e, s1[2] + x[:, 3].sum(0), s2[2] + x[:, 3].square().sum(0), n + len(x)
                continue
            zh = forward(xf)
            se += (zh - x[:, 1:]).square().sum(0)
            sp += (x[:, :3] - x[:, 1:]).square().sum(0)
            s1 += x[:, 1:].sum(0)
            s2 += x[:, 1:].square().sum(0)
            n += len(x)
        var = s2 / n - (s1 / n).square()                                        # (position, coordinate)
        m = {"val_mse": float(se[2].sum() / n / k), "val_r2": float(1 - se[2].sum() / n / var[2].sum()),
             "val_r2_persist": float(1 - sp[2].sum() / n / var[2].sum())}
        m |= {f"val_r2_{a + 1}-{b}": float(1 - se[2, a:b].sum() / n / var[2, a:b].sum()) for a, b in bands}
        if whole:
            del m["val_r2_persist"]
        else:
            m |= {f"val_r2_pos{j + 2}": float(1 - se[j].sum() / n / var[j].sum()) for j in range(2)}
        zh = feats(forecast)
        m["val_ic_zh"], m["val_ic_zh_se"] = ic_of(zh)
        m["val_ic_ctxzh"] = ic_of(np.concatenate([x_ctx, zh], 1))[0]
        torch.backends.cuda.enable_cudnn_sdp(True)
        pred.train()
        return m

    out = OUT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.jsonl").write_text("")
    lo = 2 if args.last_only else 0
    t0, run = time.time(), []
    pool = None
    if args.pool:
        assert whole and len(set([*args.copies, *args.pool])) == len(args.copies) + len(args.pool), "--pool: a copy twice"
        for c in args.pool:                                    # every day of every copy is there before the first step
            d = CACHE / f"{enc_name.split('__')[0]}__{c}"
            miss = [f.name for f in tr if not (d / f.name).exists()]
            assert not miss, f"--pool {c}: {len(miss)} of the {len(tr)} days are not in {d} (the first: {miss[0]})"

        def refill(b: int, name: str) -> None:
            """Block b (>= 1) becomes the copy ``name``: the same stock-days row for row, as load_days read a copy's."""
            (fb,) = copy_blocks([name], enc_name, tr, xt)
            o = slice(b * rb, (b + 1) * rb)                      # in place: no second block on the GPU
            _, _, _, _, kc, nc, _ = load_days(fb[:len(tr)], mu, W, dev, fb[len(tr):], st, into=(z[o], r[o]))
            k0[o], nv[o] = kc, nc
            if args.label == "traded":                           # --sup: the copy's own trades are its labels
                traded_label(r, fb[:len(tr)], b * rb, (b + 1) * rb)
            if os.environ.get("CFWM_CHECK_POOL"):                # a check: is the block now the cache's own, row for row
                print(f"  CFWM_CHECK_POOL block {b} <- {name}: equal to the cache's block "
                      f"{bool(torch.equal(z[o], z[:rb]) and torch.equal(k0[o], k0[:rb]))}", flush=True)

        pool = Pool([*args.copies, *args.pool], len(args.copies), steps, refill)
        print(f"--pool: {pool.m + 1} sets -- the cache and {pool.m} copies, {pool.S} of them on the GPU at a time -- "
              f"each drawn from as often as another: {pool.m} segments of {steps // pool.m:,} steps, "
              f"{steps * args.batch / nt / (pool.m + 1):.2f} passes of the training stock-days from each set", flush=True)
    meter.on = "train"
    for step in range(1, steps + 1):
        if args.decide:
            lg, q, ok = decide(z, k0, nv, Q, torch.randint(nt, (args.batch,), device=dev, generator=gen))
            loss = TR.policy_loss(lg, TR.reward(q, args.efq, args.vol_floor), ok, args.clip, args.entropy)
        elif whole and args.sup:
            c = torch.randint(len(dcnt), (n_cells,), device=dev, generator=gen)
            u = torch.rand((n_cells, args.cell_size), device=dev, generator=gen)
            row = dstart[c][:, None] + (u * dcnt[c][:, None]).long()
            if pool:                                                             # --pool: from the segment's sets
                row = row + rb * pool.blocks(step, n_cells, gen, dev)[:, None]
            elif nb > 1:                                                         # --copies: each day from one of them
                row = row + rb * torch.randint(nb, (n_cells, 1), device=dev, generator=gen)
            row = row.flatten()
            sc = head(days(z, k0, row)).squeeze(-1)                              # (b, 25): position i scores view k0 + i + 1
            pos = views[None] - 1 - k0[row][:, None]                             # the position that scores view j
            p = sc.gather(1, pos.clamp(0, VMAX - 2)).view(n_cells, -1, VMAX).transpose(1, 2)
            yb = torch.where(pos >= 0, r[row], torch.nan).view(n_cells, -1, VMAX).transpose(1, 2)
            pair = (yb[..., :, None] - yb[..., None, :]) > 0                     # (day, view, stock, stock); NaN: no pair
            loss = F.softplus(-(p[..., :, None] - p[..., None, :])[pair]).mean() \
                + 1e-3 * p[torch.isfinite(yb)].mean() ** 2
        elif whole:
            row = torch.randint(nt, (args.batch,), device=dev, generator=gen)
            if pool:                                                             # --pool: from the segment's sets
                row = row + rb * pool.blocks(step, args.batch, gen, dev)
            elif nb > 1:                                                         # --copies: each stock-day from one of them
                row = row + rb * torch.randint(nb, (args.batch,), device=dev, generator=gen)
            x = day_views(z, k0, row, VMAX)
            ok = k0[row][:, None] + views[None, 1:] < nv[row][:, None]           # the view forecast at position i exists
            loss = ((days(z, k0, row) - x[:, 1:, :k]).square().mean(-1) * ok).sum() / ok.sum()
        elif args.sup:
            c = torch.randint(len(cnt), (n_cells,), device=dev, generator=gen)
            u = torch.rand((n_cells, args.cell_size), device=dev, generator=gen)
            sq = lab[start[c][:, None] + (u * cnt[c][:, None]).long()].flatten()
            yb = r[(sq // 32).long(), (sq % 32).long() + SEQ - 1]
            p = head_score(z, k0, sq)
            loss = T.rank_loss(p, yb, torch.arange(n_cells, device=dev).repeat_interleave(args.cell_size)) \
                + 1e-3 * p.mean() ** 2                                          # the penalty pins the score's level
        else:
            x = gather(z, seq[torch.randint(len(seq), (args.batch,), device=dev, generator=gen)])
            loss = F.mse_loss(forward(x)[:, lo:], x[:, 1 + lo:, :k])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        run.append(loss.detach())
        if step % 500 == 0:
            print(f"step {step}/{steps} loss {torch.stack(run).mean().item():.4f} "
                  f"{step * args.batch / (time.time() - t0):,.0f} seq/s; {meter['train']:.3g} training FLOPs so far "
                  f"({time.time() - t0:.0f}s)", flush=True)
            run = []
        if step % args.eval_every == 0 or step == steps:
            meter.on = "eval"                                  # the grading passes: counted apart from training's
            ev = evaluate()
            meter.on = "train"
            m = {"step": step, "seen": step * args.batch, "lr": sched.get_last_lr()[0], "flops": meter["train"],
                 "flops_eval": meter["eval"], "seconds": time.time() - t0} | ev | {a: v[0] for a, v in base.items()}
            with (out / "log.jsonl").open("a") as f:
                f.write(json.dumps(m) + "\n")
            print("eval " + " ".join(f"{a} {v:.4g}" if isinstance(v, float) and abs(v) >= 1e4 else f"{a} {v:.4f}"
                                     if isinstance(v, float) else f"{a} {v}" for a, v in m.items()),
                  flush=True)
            torch.save({"pred": pred.state_dict(), "pred_kw": pred_kw, "mu": torch.from_numpy(mu),
                        "head": head.state_dict() if head else None,
                        "decide": {"efq": args.efq, "entropy": args.entropy, "vol_floor": args.vol_floor, "hidden": args.head_hidden,
                                   "side_mu": s_mu.cpu(), "side_sd": s_sd.cpu()} if args.decide else None,
                        "W": torch.from_numpy(W), "lam": torch.from_numpy(lam.copy()), "enc": args.enc, "stats": st, "roles": roles,
                        "enc_name": enc_name, "args": vars(args), "step": step, "metrics": m,
                        "flops": meter.state(), "seconds": time.time() - t0}, out / "last.pt")
    if pool:
        print(f"--pool: {len(pool.read)} copies read as the steps went, {np.mean(pool.read or [0]):.0f}s each; the steps "
              f"waited {pool.waited:.0f}s for them", flush=True)
    print(f"at most {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB allocated on the GPU", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
