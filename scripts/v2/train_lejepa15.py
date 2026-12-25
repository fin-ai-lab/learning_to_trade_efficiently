"""A LeJEPA encoder of one 15-minute view, trained on pairs of time-warped copies of the same window.

    uv run scripts/v2/train_lejepa15.py --out ENCODER --train-dates 2009-01-01 2013-12-31 \
                                        --val-dates 2014-01-01 2014-12-31 [--workers 22]

THE DEFAULTS ARE THE REPORTED ENCODER (a fold passes only its own --train-dates and --val-dates): 28 patches of 32 s,
8 layers, width 144 (--patch 16 --layers 8 --width 144, 2.0M parameters), time-warp pairs alone (--pairs warp),
250,000 steps of 512 pairs, SIGReg weight 0.05, every view normalised by itself (--norm self), AdamW at 5e-4, weight
decay 0.05, the views built on the GPU with the fused optimiser and the compiled model (--build gpu --open-ahead
--fused --compile). The industry pairing (--pairs mix / ind) and --norm ctx are variants the reported encoders do
not use.

A view is 896 rows of one stock at 2 s per token (448 tokens), normalised by itself, with NO information token --
two views of one window share its normaliser, which would be the cheapest thing for them to agree on. The trained
encoder is frozen: build_view_latents.py stores its latents, and every later stage reads those.

A batch is --batch pairs of views:

    warp      one window of one stock, aggregated twice onto two random monotone time-warps of the 2 s grid
              (--warp-knots 8 segments, interior knots jittered by up to --warp-strength 0.75 of their spacing;
              every bucket at least one row, volume and trade count conserved)
    industry  (--pairs mix / ind) the same wall-clock window of two stocks of one Fama-French 49 industry (a
              month-level table, paths.INDUSTRY), plain 2 s aggregation

loss, per pairing: (1 - lamb) * invariance + lamb * SIGReg, with z = proj(h) the projector's output of the
encoder's pooled h, invariance = mean (z - the pair's mean z)^2 and SIGReg on each of the two views' z. --lamb takes
the warp pairing's weight and the industry pairing's.

Every --eval-every steps, on fixed validation-year batches: the invariance and SIGReg, and the participation ratio
of h and of z (how many directions the latent really has). The losses are not comparable between settings: the
invariance is in the projector's space, whose scale the SIGReg weight sets, and on the run's own warps. So every
evaluation also reads the encoder's OUTPUT on REFERENCE pairs -- the same windows of the validation year under the
same two time-warps (REF_WARP: 8 segments, strength 0.75) in every run, whatever its settings or seed:
    val_ref_warp_h      E|h_a - h_b|^2 / (2 tr Cov h): the share of the output's variance a time warp moves (0: the
                        two warps of a window coincide; 1: they are as far apart as two unrelated views)
    val_ref_warp_pc64   the same on the output's first 64 principal coordinates at unit variance each -- what the
                        predictor reads (train_wm_latent.py --dims 64)
    val_ref_pr_h        the participation ratio of h on these views
Nothing is chosen on the validation year.

THE ENCODER'S SIZE (--patch, --layers, --width; none of them named: 16, 8, 144). It reads 28 patches of 32 s (16
tokens x 9 features = 144 numbers a patch, the width), 3 heads, MLP 4 x the width, output 144 -- 0.12 GFLOPs a view.
The checkpoint carries its architecture, so build_view_latents.py and everything after it follow.

Writes DATA/v2/lejepa15/<out>/{last.pt, step<k>.pt (--keep-every), log.jsonl}.
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from stable_finance.dataset.datasets.market1t.views import (EPS, aggregate_cell, default_schema, ffill_vwap_cell,
                                                            normalize_cell, trade_count_index)
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).parent))
import train_wm_e2e as T  # noqa: E402
from view_encoders import AGG, OLD_ROWS, Frames, to_frame  # noqa: E402

from causal_fwm import paths  # noqa: E402
from causal_fwm.views import assemble  # noqa: E402

OUT = paths.DATA / "v2" / "lejepa15"
INDUSTRY = paths.INDUSTRY
ROWS, L = OLD_ROWS, OLD_ROWS // AGG
REF_WARP = {"knots": 8, "strength": 0.75}    # the reference pairs' warp (val_ref_*): the same in every run
BID, VWAP, HIGH, LOW, ASK, BSZ, ASZ, VOL, CNT = range(9)


def warp_bounds(k: int, rng, knots: int, strength: float, w: int = ROWS, n: int = L) -> np.ndarray:
    """(k, n + 1) bucket boundaries of k random monotone time-warps of a w-row window:
    a piecewise-linear map through ``knots`` + 1 knots, the interior ones moved by up to
    ``strength`` of their spacing; boundaries strictly increasing, so every bucket has at least one row."""
    kx = np.linspace(0.0, w, knots + 1)
    ky = np.tile(kx, (k, 1))
    ky[:, 1:-1] += rng.uniform(-strength, strength, size=(k, knots - 1)) * (w / knots)
    np.maximum.accumulate(ky, axis=1, out=ky)
    x = np.linspace(0.0, w, n + 1)
    seg = np.minimum(np.searchsorted(kx, x, side="right") - 1, knots - 1)       # np.interp(x, kx, y) of every y at once,
    y = ((ky[:, 1:] - ky[:, :-1]) / (kx[1:] - kx[:-1]))[:, seg] * (x - kx[seg]) + ky[:, seg]    # its own arithmetic:
    y[:, x >= kx[-1]] = ky[:, -1:]                                              # the same boundaries, bit for bit
    b = np.round(y).astype(np.int64)
    i = np.arange(n + 1)
    b = np.clip(b, i, w - n + i)
    return np.maximum.accumulate(b - i, axis=1) + i


def warped_aggregate(win: np.ndarray, b: np.ndarray) -> np.ndarray:
    """win (k, 9, w) rows, b (k, n + 1) boundaries -> (k, 9, n) float64 buckets with aggregate_cell's rules: quotes
    and sizes the bucket's last row, high its max, low its min, volume and count its sum, vwap volume-weighted (NaN
    without volume). With uniform boundaries this IS aggregate_cell."""
    k, _, w = win.shape
    flat = (b[:, :-1] + w * np.arange(k)[:, None]).ravel()                      # bucket starts in the raveled rows
    last = b[:, 1:] - 1
    out = np.empty((k, 9, b.shape[1] - 1))
    for c in (BID, ASK, BSZ, ASZ):
        out[:, c] = np.take_along_axis(win[:, c], last, 1)
    out[:, HIGH] = np.maximum.reduceat(win[:, HIGH].ravel(), flat).reshape(k, -1)
    out[:, LOW] = np.minimum.reduceat(win[:, LOW].ravel(), flat).reshape(k, -1)
    vol = win[:, VOL].astype(np.float64)
    out[:, VOL] = np.add.reduceat(vol.ravel(), flat).reshape(k, -1)
    out[:, CNT] = np.add.reduceat(win[:, CNT].astype(np.float64).ravel(), flat).reshape(k, -1)
    prod = np.nan_to_num(win[:, VWAP] * vol, nan=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:, VWAP] = np.where(out[:, VOL] > 0, np.add.reduceat(prod.ravel(), flat).reshape(k, -1) / out[:, VOL],
                                np.nan)
    return out


def finish(v: np.ndarray, prior: np.ndarray, frame: np.ndarray | None = None) -> np.ndarray:
    """Aggregated buckets -> the normalised view (build_cell_views' steps after the aggregation), float16; with
    ``frame`` (k, G, 3), put in its context's frame (view_encoders.to_frame)."""
    ffill_vwap_cell(v, prior)
    st = normalize_cell(v, T._NORM_GROUPS)
    np.nan_to_num(v, copy=False, nan=0.0)
    if frame is not None:
        to_frame(v, st, frame)
    return v.astype(np.float16)


def raw_size(nw: int) -> int:
    """float32 numbers of one raw group of ``nw`` warp pairs (``raw_groups``)."""
    return nw * (9 * ROWS + 1 + 2 * (L + 1))


def raw_groups(day, rng, n_groups: int, nw: int, knots: int, strength: float, row):
    """``day_groups``' warp pairs before they are built (--build gpu): the same draws in the same order -- the window's
    start, its stocks, the first warp, the second -- written as one float32 row into ``row()``:
    [the stocks' one-second rows (nw, 9, ROWS) | their prior VWAPs (nw,) | the two warps' boundaries (2, nw, L + 1)],
    which ``gpu_views`` turns into the views ``day_groups`` would have yielded. Nothing is rounded on the way: the
    day's grid is float32 and a boundary is an integer up to ROWS. Yields once a group written. A worker's work for a
    group is then a copy of the window and the look-back for the prior VWAP: the aggregation, the fill and the
    normalisation (9/10 of its time when it built the views) are the GPU's."""
    feats, first = day.features, np.asarray(day.first_row)
    rows, a = feats.shape[-1], nw * 9 * ROWS
    for _ in range(n_groups):
        s = int(rng.integers(0, rows - ROWS + 1))
        ok = np.flatnonzero(first <= s)
        if len(ok) < 2 * nw:
            continue
        iw = rng.choice(ok, nw, replace=False)
        g = row()
        g[:a].reshape(nw, 9, ROWS)[:] = feats[iw, :, s:s + ROWS]
        g[a:a + nw] = prior_vwaps(feats, iw, s)
        g[a + nw:].reshape(2 * nw, L + 1)[:] = warp_bounds(2 * nw, rng, knots, strength)    # = the first nw, then the second
        yield True


@torch.no_grad()
def build_views(win: torch.Tensor, prior: torch.Tensor, b: torch.Tensor, stats: bool = False):
    """``finish(warped_aggregate(win, b[i]), prior)`` for every i, on the tensors' device: win (k, 9, w) float32 rows,
    prior (k,), b (r, k, n + 1) integer boundaries -> (r, k, 9, n) float16. The same steps in the same precision
    (float64 until the last cast): a bucket's quotes and sizes its last row, high its max, low its min, volume and
    count its sum, vwap volume-weighted (NaN without volume) then filled forward from the prior and by the mid-quote;
    each group of columns normalised by the view's own mean and scale; NaN left zeroed. A bucket's rows are gathered
    padded to the longest bucket (a handful of rows).
    ``stats``: also the (mean, scale) each group of columns was normalised by, (r, k, G, 2) float64 (normalize_cell's)."""
    r, k, n, w, dev = b.shape[0], b.shape[1], b.shape[2] - 1, win.shape[-1], win.device
    lens = b[..., 1:] - b[..., :-1]
    m = int(lens.max())
    ar = torch.arange(m, device=dev)
    pad = ar >= lens[..., None]                                                 # (r, k, n, m): past the bucket's end
    idx = (b[..., :-1, None] + ar).clamp_(max=w - 1).view(r, k, 1, n * m)
    c = torch.gather(win[:, [HIGH, LOW, VOL, CNT, VWAP]].expand(r, -1, -1, -1), 3, idx.expand(-1, -1, 5, -1))
    c = c.view(r, k, 5, n, m)
    out = torch.empty(r, k, 9, n, dtype=torch.float64, device=dev)
    q = [BID, ASK, BSZ, ASZ]
    out[:, :, q] = torch.gather(win[:, q].expand(r, -1, -1, -1), 3,
                                (b[..., 1:] - 1)[:, :, None].expand(-1, -1, 4, -1)).double()
    out[:, :, HIGH] = c[:, :, 0].masked_fill(pad, -torch.inf).amax(-1)
    out[:, :, LOW] = c[:, :, 1].masked_fill(pad, torch.inf).amin(-1)
    vol = c[:, :, 2].double().masked_fill(pad, 0.0)
    out[:, :, VOL] = vs = vol.sum(-1)
    out[:, :, CNT] = c[:, :, 3].double().masked_fill(pad, 0.0).sum(-1)
    v = torch.where(vs > 0, torch.nan_to_num(c[:, :, 4].double() * vol, nan=0.0).sum(-1) / vs, torch.nan)
    p = prior.double().expand(r, k)                                             # ffill_vwap_cell
    v[..., 0] = torch.where(torch.isnan(v[..., 0]) & torch.isfinite(p), p, v[..., 0])
    src = torch.where(torch.isnan(v), 0, torch.arange(n, device=dev)).cummax(-1).values
    v = torch.gather(v, -1, src)
    out[:, :, VWAP] = torch.where(torch.isnan(v), (out[:, :, BID] + out[:, :, ASK]) / 2, v)
    st = []
    for cols, log in T._NORM_GROUPS:                                            # normalize_cell
        x = torch.log1p(out[:, :, cols]) if log else out[:, :, cols]
        mean = x.mean((2, 3), keepdim=True)
        scale = (x.var((2, 3), correction=0, keepdim=True) + EPS).sqrt()
        out[:, :, cols] = (x - mean) / scale
        if stats:
            st.append(torch.stack([mean[..., 0, 0], scale[..., 0, 0]], -1))
    v = torch.nan_to_num(out, nan=0.0).to(torch.float16)
    return (v, torch.stack(st, 2)) if stats else v


def gpu_views(x: torch.Tensor, nw: int) -> torch.Tensor:
    """A batch of raw groups (g, raw_size(nw)) -> its views (2, g * nw, 9, L) float16, the groups in order along the
    pairs: what ``batches`` makes of the same groups' ``day_groups`` views."""
    g, a = x.shape[0], nw * 9 * ROWS
    b = x[:, a + nw:].reshape(g, 2, nw, L + 1).transpose(0, 1).reshape(2, g * nw, L + 1).long()
    return build_views(x[:, :a].reshape(g * nw, 9, ROWS), x[:, a:a + nw].reshape(g * nw), b)


def industry_codes(table: dict, date: str, tickers) -> np.ndarray:
    """The day's tickers' FF49 codes for the month of ``date`` (0: not in the table)."""
    m = table.get(str(date)[:7])
    if m is None:
        return np.zeros(len(tickers), np.int16)
    return np.array([m.get(t, 0) for t in tickers], np.int16)


def load_industry() -> dict:
    import pandas as pd
    df = pd.read_parquet(INDUSTRY)
    df["month"] = df["month"].astype(str).str[:7]
    return {m: dict(zip(g.ticker, g.ff49.astype(int))) for m, g in df.groupby("month")}


def day_groups(day, table, rng, n_groups: int, nw: int, ni: int, knots: int, strength: float, frames=None):
    """``n_groups`` groups of pairs from one day, each one window (a random start second) with ``nw`` warp pairs
    and ``ni`` industry pairs: yields (views (2, nw + ni, 9, L) float16, kind (nw + ni,): 0 warp, 1 industry).
    ``frames`` (roles, N, G, 3), the day's tickers' frame in each role (Frames.roles): each pair draws a role and
    its two views are put in their stocks' frames of that role."""
    feats, first = day.features, np.asarray(day.first_row)
    rows = feats.shape[-1]
    code = industry_codes(table, day.date, np.asarray(day.tickers).astype(str))
    for _ in range(n_groups):
        s = int(rng.integers(0, rows - ROWS + 1))
        ok = np.flatnonzero(first <= s)
        if len(ok) < 2 * (nw + ni):
            continue
        A, B = [], []
        if nw:
            iw = rng.choice(ok, nw, replace=False)
            win = np.asarray(feats[iw, :, s:s + ROWS])
            prior = prior_vwaps(feats, iw, s)
            F = None if frames is None else frames[rng.integers(0, len(frames), nw), iw]
            a, b = (finish(warped_aggregate(win, warp_bounds(nw, rng, knots, strength)), prior, F) for _ in range(2))
            A.append(a), B.append(b)
        if ni:                              # industry pairs: a focal and a uniform peer of its industry in the window
            c = code[ok]
            n_in = np.bincount(c, minlength=50)
            cand = ok[(c > 0) & (n_in[c] > 1)]
            if len(cand) < ni:
                continue
            fo = rng.choice(cand, ni, replace=False)
            order = ok[np.argsort(c, kind="stable")]                            # the window's tickers by industry
            start = np.concatenate([[0], np.cumsum(n_in)])
            rank = {int(t): i for i, t in enumerate(order)}
            pe = np.empty(ni, np.int64)
            for j, f in enumerate(fo):
                lo, n = start[code[f]], n_in[code[f]]
                r = int(rng.integers(0, n - 1))
                pe[j] = order[lo + r + (lo + r >= rank[int(f)])]                # a uniform peer other than the focal
            o = None if frames is None else rng.integers(0, len(frames), ni)
            Ff, Fp = (None, None) if frames is None else (frames[o, fo], frames[o, pe])
            A.append(finish(aggregate_cell(np.asarray(feats[fo, :, s:s + ROWS]), AGG), prior_vwaps(feats, fo, s), Ff))
            B.append(finish(aggregate_cell(np.asarray(feats[pe, :, s:s + ROWS]), AGG), prior_vwaps(feats, pe, s), Fp))
        yield np.stack([np.concatenate(A), np.concatenate(B)]), np.repeat(np.array([0, 1], np.int8), [nw, ni])


def prior_vwaps(grid, idx, start_row: int, lookback: int = 3600):
    """stable-finance's ``views.prior_vwaps`` (per stock, the last traded VWAP before the window; NaN when nothing
    traded before it), the same numbers: that one takes ``grid[idx]`` first, a copy of the stocks' whole day in every
    column (27 MB for 32 stocks) to look at an hour of two columns -- a third of a worker's time on a day held in
    memory, and on a memory-mapped day the reason every window read its stocks' whole day off the disk."""
    schema = default_schema(None)
    vi, ci = schema.optional_index("vwap"), trade_count_index(schema)
    idx = np.asarray(idx)
    out = np.full(len(idx), np.nan, dtype=np.float64)
    if start_row <= 0 or vi is None:
        return out
    ci = vi if ci is None else ci
    lo = max(0, start_row - lookback)
    vw = np.asarray(grid[idx, vi, lo:start_row])
    valid = np.isfinite(vw)
    if ci != vi:
        valid &= np.asarray(grid[idx, ci, lo:start_row]) > 0
    found = valid.any(axis=1)
    last = vw.shape[-1] - 1 - np.argmax(valid[:, ::-1], axis=1)
    out[found] = vw[found, last[found]]
    if lo > 0 and not found.all():
        for k in np.flatnonzero(~found):
            vwaps = np.asarray(grid[idx[k], vi, :lo])
            ok = np.isfinite(vwaps) & ((np.asarray(grid[idx[k], ci, :lo]) > 0) if ci != vi else True)
            if ok.any():
                out[k] = float(vwaps[np.flatnonzero(ok)[-1]])
    return out


_DAY_BUF = []           # a worker's buffer for the day it has open (CFWM_DAY_READ=direct), kept from day to day
_DAY_POOL = []          # ... and, for a worker with several days in memory (``pooled``), the buffers no day is in
_POOL_LOCK = threading.Lock()


def read_direct(path, like, pooled: bool = False):
    """``path`` (a day's features.npy, which ``like`` memory-maps) read whole into this process's buffer, past the page
    cache (O_DIRECT): the array of ``like`` in memory. For ONE day at a time -- the next call overwrites the array --
    unless ``pooled``: then into a buffer of the pool (a new one when none is free), which ``release`` hands back
    when the day is done with; returns (array, buffer).
    A fold's five decompressed years (2.9 TB) are far more than a job's memory, so a memory-mapped day is read off
    the disk at every visit AND its pages, charged to the job, have to be reclaimed to make room: half of a worker's
    time was the kernel's. Read this way a day costs a second
    of waiting and no page cache."""
    size = os.path.getsize(path)
    cap = -(-size // 4096) * 4096
    if pooled:
        with _POOL_LOCK:
            buf = next((x for x in _DAY_POOL if len(x) >= cap), None)
            if buf is not None:
                _DAY_POOL.remove(buf)
            elif _DAY_POOL:
                _DAY_POOL.pop()                                             # too small for this day: let it go
        buf = buf or mmap.mmap(-1, -(-cap // 2 ** 28) * 2 ** 28)
    else:
        if not _DAY_BUF or len(_DAY_BUF[0]) < cap:
            _DAY_BUF[:] = [mmap.mmap(-1, -(-cap // 2 ** 28) * 2 ** 28)]     # page-aligned; grows 256 MB at a time
        buf = _DAY_BUF[0]
    mv = memoryview(buf)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        got = 0
        while got < size:
            n = os.preadv(fd, [mv[got:min(got + 2 ** 26, cap)]], got)
            if n <= 0:
                raise OSError(f"{path}: read stopped at {got} of {size} bytes")
            got += n
    finally:
        os.close(fd)
    arr = np.frombuffer(mv, like.dtype, like.size, like.offset).reshape(like.shape)
    arr.flags.writeable = False
    return (arr, buf) if pooled else arr


def open_day(path, pooled: bool = False):
    """views.open_day; how a day stored decompressed is read is CFWM_DAY_READ: ``map`` (the default) memory-maps it,
    ``direct`` reads it whole past the page cache into the worker's buffer (``read_direct``: for a store far larger
    than the job's memory; the caller holds one day at a time, or with ``pooled`` several, each
    handed back with ``release``), ``file`` reads it whole through the page cache into a new array (measured: worse
    than either). The same array every way."""
    day = T.open_day(Path(path))
    how = os.environ.get("CFWM_DAY_READ", "map")
    if how != "map" and isinstance(day.features, np.memmap):
        f = Path(path) / "features.npy"
        if how == "direct" and pooled:
            day._features, day._cfwm_buf = read_direct(f, day.features, True)
        else:
            day._features = read_direct(f, day.features) if how == "direct" else np.load(f, allow_pickle=False)
    return day


def release(day) -> None:
    """A day no longer read: its array dropped and, read into a pooled buffer, the buffer back in the pool."""
    buf = getattr(day, "_cfwm_buf", None)
    day._features = None
    if buf is not None:
        day._cfwm_buf = None
        with _POOL_LOCK:
            _DAY_POOL.append(buf)


def opened(paths, ahead: bool, pooled: bool):
    """The days of ``paths``, open, in order. ``ahead``: the next one is read by a thread while the caller serves the
    one before (a read past the page cache is a wait, not work: it costs the worker nothing but the day's memory)."""
    if not ahead:
        for p in paths:
            yield open_day(p, pooled)
        return
    with ThreadPoolExecutor(1) as ex:
        nxt = None
        for p in paths:
            fut = ex.submit(open_day, p, pooled)
            if nxt is not None:
                yield nxt.result()
            nxt = fut
        if nxt is not None:
            yield nxt.result()


class Pairs(IterableDataset):
    """Every epoch each day once, in a shared shuffled order dealt round-robin to the workers; a worker opens its
    day and serves --groups-per-day groups of pairs from it, one group a chunk (the loop concatenates chunks of
    different workers, so a batch mixes days and windows). A worker hands its chunks over ``pack`` at a time, one
    shared-memory tensor (pack, 2, n, 9, L): ``chunks`` deals them back out one by one."""

    def __init__(self, days, table, seed, epochs, n_groups, nw, ni, knots, strength, pack: int = 1, frames=None,
                 raw: bool = False, days_open: int = 1, open_ahead: bool = False):
        self.days, self.table, self.seed, self.epochs, self.pack = days, table, seed, epochs, pack
        self.frames = frames                                    # Frames (--norm ctx) or None
        self.kw = dict(n_groups=n_groups, nw=nw, ni=ni, knots=knots, strength=strength)
        self.raw, self.days_open, self.open_ahead = raw, days_open, open_ahead
        assert not raw or (ni == 0 and frames is None), "--build gpu: time-warp pairs, each view normalised by itself"

    def __iter__(self):
        """``days_open`` days at a time, a group from each in turn (1: a day's groups one after the other),
        so that consecutive groups -- a batch's -- are of different days whatever the number
        of workers. The first days of a worker serve a share of their groups, so that its days do not all end at
        once. With ``raw`` the groups are ``raw_groups``' rows, written straight into the pack's shared memory."""
        w = get_worker_info()
        wid, nw = (w.id, w.num_workers) if w else (0, 1)
        rng = np.random.default_rng([self.seed, wid, 11])
        G, m = self.kw["n_groups"], self.days_open
        pack = [None, 0]                                        # the pack being filled, groups in it

        def paths():
            for ep in range(self.epochs):
                order = np.random.default_rng([self.seed, ep]).permutation(len(self.days))
                for di in order[wid::nw]:
                    yield self.days[di]

        def row():                                              # raw: the next group's place
            if pack[0] is None:
                n = raw_size(self.kw["nw"])
                t = torch.empty(0)
                pack[0] = t.new(t._typed_storage()._new_shared(self.pack * n)).resize_(self.pack, n)
                pack[1] = 0
            return pack[0][pack[1]].numpy()

        def groups(day, n):                                     # n groups of a day, then the day handed back
            if self.raw:
                kw = {a: x for a, x in self.kw.items() if a not in ("n_groups", "ni")}
                yield from raw_groups(day, rng, n, row=row, **kw)
            else:
                fr = None if self.frames is None else self.frames.roles(day.date, day.tickers)
                yield from (v for v, _ in day_groups(day, self.table, rng, frames=fr, **(self.kw | {"n_groups": n})))
            release(day)

        days = opened(paths(), self.open_ahead, pooled=m > 1 or self.open_ahead)
        live = [groups(day, G * (j + 1) // m) for j, day in enumerate(islice(days, m))]
        buf, i = [], 0
        while live:
            i %= len(live)
            v = next(live[i], None)
            if v is None:                                       # the day is done: the next one in its place
                live[i] = None
                day = next(days, None)
                if day is None:
                    live.pop(i)
                else:
                    live[i] = groups(day, G)
                continue
            i += 1
            if self.raw:
                pack[1] += 1
                if pack[1] == self.pack:
                    yield pack[0]
                    pack[0] = None
            else:
                buf.append(v)
                if len(buf) == self.pack:
                    yield torch.from_numpy(np.stack(buf))
                    buf = []


def chunks(dl, workers: int, dev=None):
    """The loader's packs as single chunks, in the order a loader of single chunks serves them: worker 0's first,
    worker 1's first, ..., then every worker's second. (The loader takes the workers in turn, so ``workers`` packs
    in a row are one from each.) Taking a chunk off the workers' queue costs the loop ~1.3 ms however small it is --
    16 of them a batch was 20-40 ms, a third of a step; a pack of 16 costs the same as one chunk.
    ``dev``: each pack is moved to the device as it arrives (--build gpu: the chunks are then joined there)."""
    it = iter(dl)
    while True:
        try:
            packs = [next(it) for _ in range(max(workers, 1))]
        except StopIteration:
            return
        if dev is not None:
            packs = [p.to(dev, non_blocking=True) for p in packs]
        for k in range(len(packs[0])):
            for p in packs:
                yield p[k]


def batches(src, n_chunks: int, kind, raw: bool = False):
    """Batches of ``n_chunks`` chunks: views (2, n, 9, L), and each pair's kind (``kind``: one chunk's). ``raw``:
    the chunks are raw groups, stacked for ``gpu_views``."""
    buf = []
    for v in src:
        buf.append(v)
        if len(buf) == n_chunks:
            yield (torch.stack(buf) if raw else torch.cat(buf, 1)), kind.repeat(n_chunks)
            buf = []


def ahead(it, depth: int):
    """``it``, pulled by a thread up to ``depth`` batches ahead of the loop, so that joining a batch's chunks overlaps
    the GPU's step. The same batches in the same order. (On its own, before the packs, it bought nothing: the
    thread's unpickling held the interpreter the loop needed.)"""
    q = queue.Queue(depth)

    def pull():
        try:
            for x in it:
                q.put(x)
            q.put(None)
        except BaseException as e:      # noqa: BLE001 -- handed to the loop, which raises it
            q.put(e)

    threading.Thread(target=pull, daemon=True).start()
    while (x := q.get()) is not None:
        if isinstance(x, BaseException):
            raise x
        yield x


def part_ratio(x) -> float:
    lam = torch.linalg.eigvalsh(torch.cov(x.double().T)).clamp(min=0)
    return float(lam.sum() ** 2 / lam.square().sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=250_000, help="training steps (250,000: the reported encoders)")
    ap.add_argument("--batch", type=int, default=512, help="pairs per step")
    ap.add_argument("--group", type=int, default=32, help="pairs per window")
    ap.add_argument("--groups-per-day", type=int, default=400, help="windows a worker draws from a day it opened")
    ap.add_argument("--pairs", choices=["mix", "warp", "ind"], default="warp",
                    help="warp (the default, the reported encoders) / ind: that pairing alone; mix: half the pairs "
                         "time-warped, half same-industry")
    ap.add_argument("--lamb", type=float, nargs=2, default=[0.05, 0.1], help="SIGReg weight: warp, industry")
    ap.add_argument("--warp-knots", type=int, default=8)
    ap.add_argument("--warp-strength", type=float, default=0.75)
    ap.add_argument("--proj-dims", type=int, nargs="+", default=[2048, 2048, 128], help="projector: hidden ..., out")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--train-dates", nargs=2, default=["2009-01-01", "2013-12-31"],
                    help="a fold's 5 calendar years")
    ap.add_argument("--val-dates", nargs=2, default=["2014-01-01", "2014-12-31"],
                    help="the year after, for the printed evaluations alone (nothing is chosen on it)")
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--pack", type=int, default=16, help="chunks (one window's pairs each) a worker hands over at once")
    ap.add_argument("--prefetch", type=int, default=8, help="packs a worker keeps ready: what covers it opening a day")
    ap.add_argument("--ahead", type=int, default=6, help="batches a thread pulls ahead of the loop (0: the loop pulls)")
    ap.add_argument("--build", choices=["cpu", "gpu"], default=None,
                    help="where a view is built from its window's rows: gpu, the training GPU, from the rows and the "
                         "warps the workers drew (gpu_views: the same views, a worker's work a tenth) -- the default "
                         "with --pairs warp and --norm self; cpu, the loader's workers (the default with other pairs "
                         "or --norm ctx)")
    ap.add_argument("--days-open", type=int, default=1,
                    help="days a worker holds at once, a window from each in turn: workers x this is the number of "
                         "days a batch's 16 windows come from (up to 16)")
    ap.add_argument("--open-ahead", action=argparse.BooleanOptionalAction, default=True,
                    help="a worker reads its next day while it serves the one before (one more day in its memory). "
                         "This, --fused and --compile are on by default: the same training, twice the views a "
                         "second")
    ap.add_argument("--fused", action=argparse.BooleanOptionalAction, default=True, help="AdamW's fused kernel: the "
                    "same update in one GPU call a parameter tensor instead of a dozen (the step of a small encoder is "
                    "mostly such calls)")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                    help="torch.compile the encoder and the projector")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--keep-every", type=int, default=50000)
    ap.add_argument("--norm", choices=["self", "ctx"], default="self",
                    help="self: a view is normalised by itself. ctx: by the frame of the prediction context it is read "
                         "in, each pair in a random role (today's, the day before's, two days before's)")
    ap.add_argument("--frames", default=None, help="--norm ctx: the frame tables' directory (default: "
                                                   "DATA/v2/view_frames/rows896; nothing in this repository builds them)")
    ap.add_argument("--patch", type=int, default=None, help="tokens (of 2 s) a patch (default 16: 28 patches of 32 s. "
                    "The reported size is --patch 16 --layers 8 --width 144, 2.0M parameters)")
    ap.add_argument("--layers", type=int, default=None, help="transformer layers (default 8)")
    ap.add_argument("--width", type=int, default=None, help="the transformer's width and the output's; the MLP is "
                    "4 x it (default 144)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.patch, args.layers, args.width = args.patch or 16, args.layers or 8, args.width or 144
    if args.build is None:
        args.build = "gpu" if args.pairs == "warp" and args.norm == "self" else "cpu"
    assert args.batch % args.group == 0 and args.group % 2 == 0
    dev = "cuda"
    nw, ni = {"mix": (args.group // 2,) * 2, "warp": (args.group, 0), "ind": (0, args.group)}[args.pairs]
    kinds = [(b, name) for b, name in enumerate(("warp", "ind")) if (nw, ni)[b]]
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)        # the loop's CPU work is torch.cat of the workers' chunks: on a busy host the default
                                    # (a thread per core) spins against the workers -- 2.6x fewer batches a second
    table = load_industry() if ni else {}               # same-industry pairs alone read the industry table
    days = [str(d) for d in T.discover_days(T.COMMON5, *args.train_dates)]
    vdays = [str(d) for d in T.discover_days(T.COMMON5, *args.val_dates)]
    per_day = args.groups_per_day * args.group
    epochs = max(1, math.ceil(args.steps * args.batch / (per_day * len(days))) + 1)
    print(f"{len(days)} training days x {per_day:,} pairs = {per_day * len(days) / 1e6:.1f}M pairs a pass; "
          f"{args.steps:,} steps of {args.batch} = {args.steps * args.batch / (per_day * len(days)):.2f} passes",
          flush=True)
    kw = dict(nw=nw, ni=ni, knots=args.warp_knots, strength=args.warp_strength)
    ctx = args.norm == "ctx"
    frames, vframes = ((Frames(args.frames, *dd) for dd in (args.train_dates, args.val_dates)) if ctx else (None, None))
    raw = args.build == "gpu"
    print(f"loader: {args.workers} workers x {args.days_open} days open ({args.groups_per_day} windows a day"
          f"{', the next day read ahead' if args.open_ahead else ''}); views built on the {args.build}", flush=True)
    dl = DataLoader(Pairs(days, table, args.seed, epochs, args.groups_per_day, pack=args.pack, frames=frames, raw=raw,
                          days_open=args.days_open, open_ahead=args.open_ahead, **kw),
                    batch_size=None,
                    num_workers=args.workers, prefetch_factor=args.prefetch if args.workers else None,
                    pin_memory=raw,             # --build gpu: a pack goes to the GPU from pinned memory, without a wait
                    persistent_workers=bool(args.workers))
    vrng = np.random.default_rng(args.seed + 1)
    rrng = np.random.default_rng(20140101)                                  # the reference pairs: no run's own seed
    val, ref = [], []
    framed = []
    for d in [vdays[i] for i in np.linspace(0, len(vdays) - 1, 6).astype(int)]:
        day = T.open_day(Path(d))
        fr = vframes.roles(day.date, day.tickers) if ctx else None
        if ctx:
            framed.append(np.isfinite(fr).all((2, 3)).mean(1))
        val += list(day_groups(day, table, vrng, 32, frames=fr, **kw))
        ref += [v for v, _ in day_groups(day, table, rrng, 32, 32, 0, frames=fr, **REF_WARP)]
    if ctx:
        print("frames from " + str(frames.root) + "; share of a validation day's tickers with a frame as today's, the "
              "day before's, two days before's: " + ", ".join(f"{100 * x:.1f}%" for x in np.mean(framed, 0)), flush=True)
    val = [(torch.from_numpy(np.concatenate([v for v, _ in val[i:i + 16]], 1)),
            torch.from_numpy(np.concatenate([k for _, k in val[i:i + 16]]))) for i in range(0, len(val) - 15, 16)]
    ref = [torch.from_numpy(np.concatenate(ref[i:i + 16], 1)) for i in range(0, len(ref) - 15, 16)]
    print(f"validation: {len(val)} batches of {val[0][0].shape[1]} pairs; reference pairs: {len(ref)} batches of "
          f"{ref[0].shape[1]}", flush=True)

    arch = T.backbone_arch(pool="mean")
    cfg = arch["config"]
    if args.patch:
        cfg["patch_size"] = args.patch
    if args.layers:
        cfg["num_hidden_layers"] = args.layers
    if args.width:
        cfg["hidden_size"], cfg["intermediate_size"], arch["d_embedding"] = args.width, 4 * args.width, args.width
    assert L % cfg["patch_size"] == 0 and cfg["hidden_size"] % (2 * cfg["num_attention_heads"]) == 0
    n_tok = L // cfg["patch_size"] + 1                                      # the patches and the (empty) information token
    print(f"a view: {L // cfg['patch_size']} patches of {cfg['patch_size']} tokens ({AGG * cfg['patch_size']} s), "
          f"{cfg['num_hidden_layers']} layers of width {cfg['hidden_size']}, output {arch['d_embedding']}; "
          f"{2 * cfg['num_hidden_layers'] * n_tok * (12 * cfg['hidden_size'] ** 2 + 2 * n_tok * cfg['hidden_size']) / 1e9:.3f} "
          "GFLOPs a view forward", flush=True)
    backbone = T.build_backbone(arch)
    d = int(arch["d_embedding"])
    proj = T.mlp_bn(d, list(args.proj_dims[:-1]), args.proj_dims[-1])
    backbone, proj, sig = backbone.to(dev), proj.to(dev), T.SIGReg().to(dev)
    params = [*backbone.parameters(), *proj.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd, fused=args.fused)
    fwd_b, fwd_p = (torch.compile(backbone), torch.compile(proj)) if args.compile else (backbone, proj)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / args.steps))))
    lamb = torch.tensor(args.lamb, device=dev)
    print(f"encoder {sum(p.numel() for p in backbone.parameters()) / 1e6:.1f}M, projector "
          f"{sum(p.numel() for p in proj.parameters()) / 1e6:.1f}M parameters; pairs {args.pairs}, lamb warp "
          f"{args.lamb[0]}, industry {args.lamb[1]}", flush=True)

    def forward(v, kind):
        """v (2, n, 9, L), kind (n,) -> loss, {inv, sigreg} per pairing, h (2n, d), z (2, n, dz)."""
        v, kind = v.to(dev, non_blocking=True), kind.to(dev)
        x = v.flatten(0, 1).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = fwd_b(assemble(x, torch.zeros(len(x), 11, device=dev)))
            z = fwd_p(h).float().view(2, len(kind), -1)
        inv = (z - z.mean(0)).square().mean((0, 2))                             # per pair
        m, loss = {}, 0.0
        for b, name in kinds:
            if len(kinds) == 1:                     # every pair is of the one kind: no mask (indexing by one makes
                m[f"inv_{name}"], m[f"sigreg_{name}"] = inv.mean(), sig(z)     # the loop wait for the GPU; same numbers)
            else:
                sel = kind == b
                m[f"inv_{name}"], m[f"sigreg_{name}"] = inv[sel].mean(), sig(z[:, sel])
            loss = loss + ((1 - lamb[b]) * m[f"inv_{name}"] + lamb[b] * m[f"sigreg_{name}"]) / len(kinds)
        return loss, m, h.float(), z

    @torch.no_grad()
    def evaluate() -> dict:
        backbone.eval(), proj.eval()
        acc, H, Z = {}, [], []
        for v, kind in val:
            loss, m, h, z = forward(v, kind)
            for a, x in (m | {"loss": loss}).items():
                acc[a] = acc.get(a, 0.0) + float(x) / len(val)
            H.append(h), Z.append(z.flatten(0, 1))
        with torch.autocast("cuda", dtype=torch.bfloat16):                 # the reference pairs: the output alone
            R = torch.stack([backbone(assemble(x := v.to(dev).flatten(0, 1).float(), torch.zeros(len(x), 11, device=dev)))
                             .float().view(2, v.shape[1], -1) for v in ref], 1).flatten(1, 2).double()    # (2, N, d)
        backbone.train(), proj.train()
        flat = R.flatten(0, 1)
        lam, U = torch.linalg.eigh(torch.cov(flat.T))
        k = min(64, R.shape[-1])
        u = (R - flat.mean(0)) @ (U[:, -k:] / lam[-k:].clamp(min=1e-12).sqrt())
        return {f"val_{a}": x for a, x in acc.items()} | {
            "val_pr_h": part_ratio(torch.cat(H)), "val_pr_z": part_ratio(torch.cat(Z)),
            "val_ref_warp_h": float((R[0] - R[1]).square().sum(-1).mean() / (2 * lam.sum())),
            "val_ref_warp_pc64": float((u[0] - u[1]).square().sum(-1).mean() / (2 * k)),
            "val_ref_pr_h": part_ratio(flat)}

    out = OUT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.jsonl").write_text("")

    def save(path, step, m):
        torch.save({"backbone": backbone.state_dict(), "proj": proj.state_dict(), "arch": arch,
                    "view": {"rows": ROWS, "info": False, "norm": args.norm}, "args": vars(args), "step": step, "metrics": m}, path)

    t0, tw, run, step = time.time(), 0.0, {}, 0
    kind1 = torch.from_numpy(np.repeat(np.array([0, 1], np.int8), [nw, ni]))
    kind_dev = kind1.repeat(args.batch // args.group).to(dev)
    it = batches(chunks(dl, args.workers, dev if raw else None), args.batch // args.group, kind1, raw)
    it = ahead(it, args.ahead) if args.ahead else it
    while step < args.steps:
        t1 = time.time()
        v, kind = next(it)
        tw += time.time() - t1
        if raw:
            v, kind = gpu_views(v, nw), kind_dev
        loss, m, _, _ = forward(v, kind)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        for a, x in (m | {"loss": loss}).items():
            run.setdefault(a, []).append(x.detach())
        if step % 100 == 0:
            el = time.time() - t0
            print(f"step {step}/{args.steps} " + " ".join(f"{a} {torch.stack(x).mean().item():.4f}" for a, x in run.items())
                  + f" {2 * step * args.batch / el:,.0f} views/s, data wait {100 * tw / el:.0f}%", flush=True)
            run = {}
        if step % args.eval_every == 0 or step == args.steps:
            m = {"step": step, "lr": sched.get_last_lr()[0]} | evaluate()
            with (out / "log.jsonl").open("a") as f:
                f.write(json.dumps(m) + "\n")
            print("eval " + " ".join(f"{a} {x:.4f}" if isinstance(x, float) else f"{a} {x}" for a, x in m.items()),
                  flush=True)
            save(out / "last.pt", step, m)
            if args.keep_every and step % args.keep_every == 0:
                save(out / f"step{step // 1000}k.pt", step, m)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
