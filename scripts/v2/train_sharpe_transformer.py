"""Supervised (Sharpe): a transformer that reads a stock-day's view latents and SIZES every window's trade itself,
trained end to end on the Sharpe ratio of the 15-minute windows' profits -- no latent forecast, no ridge, no
separate policy head.

    uv run scripts/v2/train_sharpe_transformer.py --enc ENCODER__shift1 --out NAME --train 2009-01-01 2013-12-31 \
        --test 2014-01-01 2014-12-31 --copies shift2 shift3 shift4 --pool shift5 shift6 ... shift38

THE DEFAULTS ARE THE REPORTED RUN: from scratch, 2,960 steps of 16 whole days -- 37.6 passes over a fold's training
days, each on a shifted set not read before when the 38 sets are named (--copies, --pool: the data is always named
on the command line) -- the backbone at 2.5e-4, the exact gradient (--grad-rows 0), what makes the size trained as
the policy head is (--head-as-decoder, at 1e-3), the loss on 15-minute windows (--bucket 1), the cost each
stock-day's trades were measured to pay (the quoted spread times the stock-day's share of it paid, paths.EFQ,
--efq 1) that rises from 0 over the first half of the steps (--ramp 0.5), the end-of-day token after each earlier
day. That is 3.7 times the training compute of the world model (10-pass predictor, 2,000 policy-head steps over its
ten sets).

The arm beside train_sharpe_decoder.py's (frozen predictor -> ridge -> policy head), on the same sets of the frozen
encoder's latents (build_view_latents.py), the same decisions and the same grade:

    a decision          every labelled 15-minute window of every stock-day: one signed size w, in 10 seconds after
                        the window's start, out at its end, hedged
    its profit          w ret - EFQ (hs_in + hs_out) |w|                                             (bp x size)
    a window's profit   the sum over every stock's decisions in it
    the grade           the Sharpe ratio of the 15-minute windows' profits on the test year, with the share of
                        windows traded (grade())

THE MODEL. The backbone is train_wm_latent.py's predictor as it is (the same transformer, the same whitened
principal coordinates of the latent, --days-back earlier days read first, learned positions): at position i of a
stock-day it has read the views up to k0 + i and its 64 outputs o are what the size of window k0 + i + 1 is made
from --

    w  =  exp(s) [a(o~) (1 + u) + v] / (trailing volatility / its median)        (u, v, s): an MLP of (o~, side, EFQ)

o~: o less its mean over the stocks of the same (day, window), as the ridge's and the policy head's features are;
a: a linear score, in units of its sd over the training decisions at the start; side: the log quoted half-spread
and log trailing volatility before the trade and the time of day -- what the policy head is told. The MLP's last
layer starts at zero: training starts AT size = the score over the stock's volatility.

THE STEP. The loss is minus the Sharpe ratio of the 15-minute windows' profits of --days WHOLE days (every stock: a
window's profit is the market's). Whole days do not fit in one backward pass, so: (1) the backbone runs over every
stock-day of the batch without a gradient; (2) the sizes, the windows' profits and the loss are worked out from
those outputs in one piece and backpropagated as far as the outputs: the gradient of what makes the size (the score
and the MLP) is the whole batch's, and G, the loss's gradient at every output, is kept -- less its mean over the
(day, window) cell, which is what the cell's mean being taken out of every stock's output does to it; (3) the
backbone runs again with a gradient, a chunk of stock-days at a time, and sum(G o) is backpropagated. --grad-rows 0:
(3) over every stock-day of the batch -- the gradient is then the batch's exactly, as if the days had gone through
in one pass (--check-grad compares it with that on two days). --grad-rows N: (3) over N random stock-days, scaled
up -- an unbiased estimate at a fraction of the cost. --gpus N (with --grad-rows 0): the chunks of (1) and (3) go
round N GPUs; the same chunks, so the same gradient as on one. The run as it is -- model, optimiser, the panels so
far -- is saved every --save-every steps (state.pt), and --resume goes on from it: the days of the steps to come
are drawn anew, so a run that was stopped is not, batch for batch, the run that was not.

ALONG THE RUN. The panel on the test span is printed every --every steps: the grade as a function of how far the
run has got (result.json's traj). Nothing is chosen on it: the model graded is the one after the last step.

Other options are variants the reported run does not use: --init-from RUN starts the backbone from a
train_wm_latent.py run's (with --lr 0 the backbone stays frozen), --keep-head, --train-frac / --held-out, --bucket 4.

Writes DATA/v2/sharpe_transformer/<out>/{last.pt, result.json, hours.npy}.

--regrade-of RUN --by-year --test <RUN's test year>-01-01 <a later year>-12-31: no training; RUN's model on its
test year again and on every later year the sets hold, a year at a time (years.json): how fast the model goes
stale (grade_sharpe_decoder.py does the same for the policy heads).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import flops as FL  # noqa: E402
import train_sharpe_decoder as SD  # noqa: E402
import train_wm_latent as L  # noqa: E402

from causal_fwm import paths  # noqa: E402

T, VMAX, HOURS = L.T, L.VMAX, SD.HOURS
OUT = paths.DATA / "v2" / "sharpe_transformer"
CHUNK = 4096                                  # stock-days the backbone reads at once


def load_comp(files, dev):
    """The round trips' components of the cache's days on load_days' rows, in train_sharpe_decoder.COMP's
    order: (rows, VMAX, 5) float32, NaN where there is none."""
    def read(f):
        with np.load(f) as h:
            if "ret" in h.files:                               # a copy of the cache with windows of its own (--aug shift)
                return np.stack([h[k] for k in SD.COMP], -1)
            with np.load(L.REW / f.name) as c:
                assert np.array_equal(c["tickers"], h["tickers"]), f.name
                return np.stack([c[k] for k in SD.COMP], -1)
    with ThreadPoolExecutor(8) as ex:
        q = list(ex.map(read, files))
    Q = torch.full((sum(len(x) for x in q), VMAX, len(SD.COMP)), float("nan"), dtype=torch.float32, device=dev)
    o = 0
    for x in q:
        Q[o:o + len(x), :x.shape[1]] = torch.from_numpy(x).to(dev)
        o += len(x)
    return Q


def efq_rows(files, by):
    """--efq-by: each stock-day's measured share of the quoted spread paid and whether the table had it, on
    load_days' rows of ``files`` (a day's stocks in its file's order)."""
    def read(f):
        with np.load(f) as h:
            return by.of(f.stem, h["tickers"])
    with ThreadPoolExecutor(8) as ex:
        q = list(ex.map(read, files))
    return np.concatenate([e for e, _ in q]), np.concatenate([h for _, h in q])


class Days:
    """Days of the cache on the GPU, with the --days-back days before them as context: z, k0, nv, prev (load_days,
    prev_rows); for the n stock-days of the days themselves (rows [0, n), a day's consecutive: dstart, dcnt) and each
    of their views, as train_sharpe_decoder.Store has them for the dumped sequences -- dec: the window is a decision
    (labelled); ok: and every trade component is there (the size is set to 0 where not); ret, cost (the whole quoted
    spread, in + out): bp; ls, lv: the log half-spread and log volatility before the trade; rv.

    ``copies`` (--copies: names of augmented copies of the cache, build_view_latents.py --aug): nb blocks of rb rows,
    the cache's first and each copy's after it (train_wm_latent.copy_blocks) -- stock-day i of the cache is row
    i + c rb in copy c, and the fields above then cover every row (no decision at a context day's).

    ``efq_by`` (--efq-by: a directory of efq_table.py's files): cost is each window's quoted spread TIMES its
    stock-day's measured share of the spread paid (train_sharpe_decoder.EfqBy; share: per stock-day of the cache,
    hit: whether the table had it -- the day's median where not), in every copy, so that --efq 1 charges what that
    stock's trades paid that day.

    ``keep`` (--keep-blocks, a directory; set after the cache is read): a copy's block as refill leaves it -- FIELDS,
    row for row what the GPU holds -- is written there the first time the copy is read (a directory a copy, named
    by what the block is made of: the days, the whitening, the measured shares) and read from there every time
    after, by this run or another: a quarter of the copy's files, with nothing left to compute. The blocks are
    made on the GPU, by the run that reads the files: the whitening there is a TF32 product, and the same latents
    whitened on the CPU differ from it in 7 entries of 10 (by 0.003 in the median, the latents' rms 11), so a block
    made without a GPU would not be the one every other run reads."""

    FIELDS = ("z", "k0", "nv", "dec", "ok", "ret", "cost", "ls", "lv", "rv")   # what refill writes of a block
    CH = 1 << 18                                               # rows moved at a time between a kept block and the GPU

    def __init__(self, files, calendar, mu, W, dev, back: int, copies=(), efq_by=None):
        self.keep = self.key = None
        extra = L.context_files(files, calendar, back)
        self.src = (mu, W, dev, extra)                         # what refill reads another copy with
        blocks = L.copy_blocks(copies, files[0].parent.name, files, extra)
        self.z, r, _, day, self.k0, self.nv, _ = L.load_days(files, mu, W, dev, [*extra, *(f for b in blocks for f in b)])
        self.nb, self.rb = len(blocks) + 1, len(self.z) // (len(blocks) + 1)
        assert len(self.z) == self.nb * self.rb
        self.prev = L.prev_rows([*files, *extra], calendar, dev) if back else None
        if blocks and back:                                    # a copy's stock-day: the day before from the same copy
            assert len(self.prev) == self.rb
            self.prev = torch.cat([torch.where(self.prev >= 0, self.prev + c * self.rb, self.prev) for c in range(self.nb)])
        self.files, self.nd = files, len(files)
        n = self.n = int((day < self.nd).sum())
        self.share = self.hit = None
        if efq_by:
            e, h = efq_rows(files, SD.EfqBy(efq_by, {f.stem[:4] for f in files}))
            assert len(e) == n, (len(e), n)
            self.share, self.hit = torch.from_numpy(e).to(dev), torch.from_numpy(h).to(dev)
        self.day = day[:n].long()
        self.dcnt = torch.bincount(self.day, minlength=self.nd)
        self.dstart = torch.cumsum(self.dcnt, 0) - self.dcnt
        if blocks:
            q = torch.full((len(self.z), VMAX, len(SD.COMP)), float("nan"), dtype=torch.float32, device=dev)
            for c, b in enumerate([files, *(b[:self.nd] for b in blocks)]):
                x = load_comp(b, dev)
                assert len(x) == n, (len(x), n)
                q[c * self.rb:c * self.rb + n] = x
                r[c * self.rb + n:(c + 1) * self.rb] = torch.nan          # a context day's rows: no decision
            n = len(self.z)                                    # the fields: of every row (self.n: the cache's stock-days)
        else:
            q = load_comp(files, dev)
        assert len(q) == n, (len(q), n)
        self.dec = torch.isfinite(r[:n])
        self.ok = self.dec & torch.isfinite(q).all(-1) & (q[..., 3] > 0) & (q[..., 4] > 0)
        self.ret = (q[..., 0] * 1e4).nan_to_num(0.0) * self.ok
        self.cost = ((q[..., 1] + q[..., 2]) * 1e4).nan_to_num(0.0) * self.ok
        if self.share is not None:                             # the cache's stock-days, and the same ones in each copy
            for c in range(self.nb if blocks else 1):
                self.cost[c * self.rb:c * self.rb + self.n] *= self.share[:, None]
        self.ls, self.lv = (q[..., c].nan_to_num(1e-6).clamp_min(1e-6).log() for c in (3, 4))
        self.rv = q[..., 4].nan_to_num(1e-6).clamp_min(1e-6)
        views = torch.arange(VMAX, device=dev)
        late = views[None] > self.k0[:n, None]                # a view the day's sequence has a position before
        assert bool((late | ~self.dec).all()), "a labelled window with no view before it"

    def refill(self, c: int, name: str) -> None:
        """--pool: the rows of block c (>= 1) become another copy's, ``name`` -- the same stock-days row for row, read
        and filled in as __init__ does a copy's. Never while a step reads block c (Rotation sees to it)."""
        mu, W, dev, extra = self.src
        assert 1 <= c < self.nb
        s = slice(c * self.rb, (c + 1) * self.rb)              # z in place: no second block on the GPU
        d = self.kept(name)
        hit = d is not None and d.is_dir()
        if hit:                                                # --keep-blocks: the block as it was left the first time
            for k in self.FIELDS:
                x, t = np.load(d / f"{k}.npy", mmap_mode="r"), getattr(self, k)[s]
                assert x.shape == tuple(t.shape) and x.dtype == t[:0].cpu().numpy().dtype, (d, k, x.shape, x.dtype)
                for i in range(0, len(x), self.CH):
                    t[i:i + self.CH].copy_(torch.from_numpy(np.ascontiguousarray(x[i:i + self.CH])))
            if not os.environ.get("CFWM_CHECK_BLOCKS"):
                return
            kept = [getattr(self, k)[s].clone() for k in self.FIELDS]   # a check: read from the copy's files again
        (b,) = L.copy_blocks([name], self.files[0].parent.name, self.files, extra)
        _, r, _, _, k0, nv, _ = L.load_days(b[:self.nd], mu, W, dev, b[self.nd:], into=(self.z[s], None))
        q = torch.full((self.rb, VMAX, len(SD.COMP)), float("nan"), dtype=torch.float32, device=dev)
        q[:self.n] = load_comp(b[:self.nd], dev)
        r[self.n:] = torch.nan                                 # a context day's rows: no decision
        dec = torch.isfinite(r)
        ok = dec & torch.isfinite(q).all(-1) & (q[..., 3] > 0) & (q[..., 4] > 0)
        assert bool(((torch.arange(VMAX, device=dev)[None] > k0[:, None]) | ~dec).all()), "a labelled window with no view before it"
        self.k0[s], self.nv[s], self.dec[s], self.ok[s] = k0, nv, dec, ok
        self.ret[s] = (q[..., 0] * 1e4).nan_to_num(0.0) * ok
        self.cost[s] = ((q[..., 1] + q[..., 2]) * 1e4).nan_to_num(0.0) * ok
        if self.share is not None:
            self.cost[c * self.rb:c * self.rb + self.n] *= self.share[:, None]
        self.ls[s], self.lv[s] = (q[..., i].nan_to_num(1e-6).clamp_min(1e-6).log() for i in (3, 4))
        self.rv[s] = q[..., 4].nan_to_num(1e-6).clamp_min(1e-6)
        if d is None:
            return
        if hit:                                                # CFWM_CHECK_BLOCKS
            eq = [bool(torch.equal(a, getattr(self, k)[s])) for a, k in zip(kept, self.FIELDS)]
            far = {k: f"{float((a.float() - getattr(self, k)[s].float()).abs().nan_to_num(0.0).max()):.2g} at most, "
                      f"{float((a != getattr(self, k)[s]).float().mean()):.2g} of the entries"
                   for a, k, e in zip(kept, self.FIELDS, eq) if not e}
            print(f"  CFWM_CHECK_BLOCKS block {c}, copy {name}: the kept block equal to the one read from the files "
                  f"{eq}" + (f"; apart by {far}" if far else ""), flush=True)
            return
        tmp = d.with_name(f"{d.name}.tmp{os.getpid()}")        # written whole, then named: never read half written
        tmp.mkdir(parents=True, exist_ok=True)
        for k in self.FIELDS:
            t = getattr(self, k)[s]
            x = np.lib.format.open_memmap(tmp / f"{k}.npy", mode="w+", dtype=t[:0].cpu().numpy().dtype, shape=tuple(t.shape))
            for i in range(0, len(t), self.CH):
                x[i:i + self.CH] = t[i:i + self.CH].cpu().numpy()
            x.flush()
            del x
        try:
            os.rename(tmp, d)
        except OSError:                                        # another run wrote it meanwhile
            shutil.rmtree(tmp, ignore_errors=True)

    def kept(self, name: str):
        """--keep-blocks: the directory of copy ``name``'s block, None without. Its name ends in a hash of all a block
        is made of besides the copy's own files: the cache and its days, the context days, the whitening, the rows of
        a block and the measured shares of the spread (cost is multiplied by them)."""
        if self.keep is None:
            return None
        if self.key is None:
            mu, W, _, extra = self.src
            h = hashlib.sha1(repr((self.files[0].parent.name, [f.name for f in self.files], [f.name for f in extra],
                                   self.rb, VMAX, tuple(SD.COMP))).encode())
            for x in (mu, W, *(() if self.share is None else (self.share.cpu().numpy(),))):
                h.update(np.ascontiguousarray(x).tobytes())
            self.key = h.hexdigest()[:16]
        return self.keep / f"{self.files[0].parent.name.split('__')[0]}__{name}_{self.key}"

    def efq_note(self) -> str:
        """--efq-by: the share of this cache's tradable decisions whose stock-day the table had, and the mean share
        charged (in brackets: weighted by the quoted spread), by year."""
        n, ok = self.n, self.ok[:self.n]
        per, w = ok.sum(1).double(), (self.cost[:n] / self.share[:, None].clamp_min(1e-9)).sum(1).double()
        yr = torch.tensor([int(f.stem[:4]) for f in self.files], device=ok.device)[self.day]
        found = float((per * self.hit).sum() / per.sum())
        assert found > 0.98, f"--efq-by: only {found:.1%} of the decisions' stock-days are in the table"
        return f"{found:.2%} of the decisions' stock-days in the table; mean share (spread-weighted) by year: " + ", ".join(
            f"{y} {float((per * self.share)[yr == y].sum() / per[yr == y].sum()):.3f} "
            f"({float((w * self.share)[yr == y].sum() / w[yr == y].sum()):.3f})" for y in sorted(set(yr.tolist())))

    def rows_of(self, days):
        """The stock-days of ``days`` (indices, on the GPU), a day's together, and each one's place in ``days``."""
        c = self.dcnt[days]
        pos = torch.repeat_interleave(torch.arange(len(days), device=days.device), c)
        return self.dstart[days][pos] + torch.arange(int(c.sum()), device=days.device) - (torch.cumsum(c, 0) - c)[pos], pos


def kept_pca(keep, files, dims: int):
    """L.pca's mu and W of ``files``. With --keep-blocks (``keep``, its directory): the ones the first run to fit them
    wrote there -- a kept block is found by its whitening to the bit (Days.kept), and two machines' fits of the same
    days differ in the last one."""
    if not keep:
        return L.pca(files, dims)[:2]
    h = hashlib.sha1(repr((files[0].parent.name, [f.name for f in files], dims)).encode()).hexdigest()[:16]
    f = Path(keep) / f"{files[0].parent.name}_whitening_{h}.npz"
    if not f.exists():
        mu, W, _ = L.pca(files, dims)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.stem}.tmp{os.getpid()}.npz")
        np.savez(tmp, mu=mu, W=W)
        try:
            os.link(tmp, f)                                    # the first one stays: never replaced
        except FileExistsError:
            pass
        os.unlink(tmp)
    with np.load(f) as c:
        return c["mu"], c["W"]


class Rotation:
    """--pool: which days a step reads, and from which copy, when every read of a training day is to be a copy not
    read before. The steps go through the training days in passes -- pass p a permutation of them (its own, set by
    the seed and p), a step the next ``nday`` of the stream -- and pass p is read from copy p of [the cache, *names]
    (round again from the cache if the run has more passes than there are copies). The cache is block 0; the copies
    go through the other ``slots`` blocks of the GPU: once the steps have left a copy, a thread reads the next one of
    that block into its place (Days.refill) while the steps go on, and a step whose copy is still being read waits
    for it. A step straddles at most two passes, so two blocks are in use at once and ``slots`` >= 2 never waits on
    a copy unless reading one takes longer than a pass.

    ``once`` (--pool-once): a run of more passes than copies goes through the copies ONCE -- pass p of P is read from
    copy p C // P of the C, so each copy serves P / C passes in a row, is read from disk once and never again (a
    policy head's 2,000 steps of 128 days are some 200 passes: on 10 or 38 copies, 20 or 5 passes a copy)."""

    def __init__(self, A, td, nday: int, steps: int, names, slots: int, seed: int, once: bool = False):
        self.A, self.td, self.nday, self.names, self.S, self.seed = A, td, nday, list(names), slots, seed
        self.C = 1 + len(self.names)
        self.last = max(steps * nday - 1, 0) // len(td)        # the last pass a step reads
        self.once = once
        assert not once or self.last + 1 >= self.C, f"--pool-once: {self.last + 1} passes, {self.C} copies"
        self.held = {s: s for s in range(1, slots + 1)}        # block -> the copy in it (copy j >= 1: names[j - 1])
        self.jobs, self.perms, self.ex = {}, {}, ThreadPoolExecutor(1)

    def copy(self, p: int) -> int:
        """The copy pass p is read from: 0 the cache, j >= 1 names[j - 1]."""
        return p * self.C // (self.last + 1) if self.once else p % self.C

    def slot(self, p: int) -> int:
        j = self.copy(p)
        return 0 if j == 0 else 1 + (j - 1) % self.S

    def perm(self, p: int):
        if p not in self.perms:
            self.perms = {k: v for k, v in self.perms.items() if k >= p - 1}
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + p)
            self.perms[p] = self.td[torch.randperm(len(self.td), generator=g).to(self.td.device)]
        return self.perms[p]

    def _load(self, s: int, j: int) -> float:
        t = time.time()
        if os.environ.get("CFWM_CHECK_REFILL"):                # a check: a copy read again is the block it was
            A, o = self.A, slice(s * self.A.rb, (s + 1) * self.A.rb)
            was = [x[o].clone() for x in (A.z, A.k0, A.nv, A.dec, A.ok, A.ret, A.cost, A.ls, A.lv, A.rv)]
            A.refill(s, self.names[j - 1])
            print(f"  CFWM_CHECK_REFILL block {s}, copy {self.names[j - 1]}: equal to what the block held "
                  f"{[bool(torch.equal(a, x[o])) for a, x in zip(was, (A.z, A.k0, A.nv, A.dec, A.ok, A.ret, A.cost, A.ls, A.lv, A.rv))]}",
                  flush=True)
        else:
            self.A.refill(s, self.names[j - 1])
        return time.time() - t

    def step(self, step: int):
        """The days of ``step`` (indices on the GPU) and each one's block."""
        n, x = len(self.td), step * self.nday
        p0, p1 = x // n, (x + self.nday - 1) // n
        for s in range(1, self.S + 1):
            w = next((p for p in range(p0, self.last + 1) if self.slot(p) == s), None)   # the next pass read from block s
            if w is None:
                continue
            j = self.copy(w)
            if self.held[s] != j and s not in self.jobs:
                self.held[s] = None
                self.jobs[s] = (j, self.ex.submit(self._load, s, j))
            if s in self.jobs and (w <= p1 or self.jobs[s][1].done()):
                k, f = self.jobs.pop(s)
                t = time.time()
                sec = f.result()
                self.held[s] = k
                print(f"  block {s}: copy {self.names[k - 1]} (pass {w}) read in {sec:.0f}s"
                      + (f"; step {step} waited {time.time() - t:.0f}s for it" if time.time() - t > 1 else ""), flush=True)
            assert w > p1 or self.held[s] == j, (step, s, w, j, self.held)
        a = min(n - x % n, self.nday)
        days = torch.cat([self.perm(p0)[x % n:x % n + a], self.perm(p1)[:self.nday - a]])
        blk = torch.cat([torch.full((a,), self.slot(p0)), torch.full((self.nday - a,), self.slot(p1))]).to(days.device)
        return days, blk


class History(nn.Module):
    """In the backbone's place, no model of the dynamics and no transformer: the frozen encoder's latents as they are
    (--backbone last | mean | pool | same | recent | weighted | lag | shared | concat). Called as train_wm_latent.run_days calls a train_wm_e2e.Predictor -- x
    (b, 26 back + n, d): the 26 views of each of the ``back`` earlier days, oldest day first (miss: where there is
    none), then the day's own views from the ticker's first -- and causal as it is: the output at position i of the
    day, (b, n, k), is made of the views up to that one alone (the earlier days' and the day's first i + 1).

        last    the view's own latent (k = d): the 15 minutes before the trade and nothing else
        mean    that latent and the mean of every latent before it -- the day's earlier ones and the earlier days'
                (zeros when there is none): k = 2 d
        pool    that latent, the mean of the day's latents so far, and each earlier day's mean latent (zeros for a
                day with no view): k = (2 + back) d
        same    that latent and, of each earlier day (oldest first), the latent of the same time of day and the one
                of the 15 minutes after it (zeros where there is no view): k = (1 + 2 back) d. It is told each
                position's time of day as a predictor with clock positions is (pe = "clock": run_days passes ``when``)
        recent  the last ``recent`` latents in a row, the view's own first -- the day's, and before its first view
                the day before's last ones as they are in the sequence (zeros where there is none): k = recent d
        concat  every latent of the sequence so far at its own place -- (26 back + n) d inputs, zero where there is
                no view or the view is still to come -- through one hidden layer of ``width`` units to k = d outputs.
                The first layer has a weight matrix for every place, so it is a running sum over the day's places
                (and one term for the earlier days): the wide input is never laid out decision by decision. A bias
                for every position of the day.

    Between the fixed averages and concat's weight matrix for every place, three with ONE NUMBER for a place -- the
    view's own latent and ``pools`` learned weighted averages of the latents before it (k = (1 + pools) d); a weight
    is positive, exp(start + theta) with theta trained from 0, and an average is over the places that hold a view:
        weighted  a weight for every place of the sequence (26 back + n numbers a pool). One pool starts as mean's
                  average; 1 + back pools start as pool's (the day so far, each earlier day: the other places at
                  e^-4 of a day's own)
        lag       a weight for every distance back in views, the same at every position (a learned decay; the
                  sequence as it is: the day before's last view is one back from the day's first). Pool r starts
                  as a decay with a time constant of 2 x 4^r views; one pool starts flat
        shared    weighted's averages, taken of ONE hidden layer applied to every latent -- the same weight matrix
                  (d x width, GELU) at every place, where concat has one for each -- then width -> d for each pool

    last, mean, pool, same and recent have no parameters. Float32 throughout (no autocast: the running sum)."""

    KINDS = ("last", "mean", "pool", "same", "recent", "weighted", "lag", "shared", "concat")
    MIXED = ("weighted", "lag", "shared")

    def __init__(self, history: str, d: int, back: int, width: int = 1024, n: int = VMAX - 1, recent: int = 4,
                 pools: int = 1):
        super().__init__()
        self.kind, self.d, self.ctx, self.n, self.width, self.recent = history, d, VMAX * back, n, width, recent
        self.pools = pools
        self.k = {"last": d, "mean": 2 * d, "pool": (2 + back) * d, "same": (1 + 2 * back) * d, "recent": recent * d,
                  "concat": d}.get(history, (1 + pools) * d)
        if history in self.MIXED:
            t = self.ctx + n
            if history == "lag":                               # entry j: the view j + 1 back
                start = -torch.arange(t).float()[None] / (2.0 * 4.0 ** torch.arange(pools).float()[:, None])
                start = start * (pools > 1)
            else:
                start = torch.zeros(pools, t)
                if pools > 1:
                    assert pools == 1 + back, f"--hist-pools: 1, or one for the day and each earlier day ({1 + back})"
                    start.fill_(-4.0)
                    start[0, self.ctx:] = 0.0
                    for i in range(back):
                        start[1 + i, i * VMAX:(i + 1) * VMAX] = 0.0
            self.register_buffer("start", start)
            self.theta = nn.Parameter(torch.zeros(pools, t))
            if history == "shared":
                self.feat = nn.Sequential(nn.Linear(d, width), nn.GELU())
                self.out = nn.Linear(pools * width, pools * d)
        if history == "same":
            assert back, "--backbone same: the earlier days' latents (--days-back)"
            self.pe = "clock"
        if history == "concat":
            t = self.ctx + n
            self.w = nn.Parameter(torch.empty(t, d, width).uniform_(-1.0, 1.0) / math.sqrt(t * d))   # as nn.Linear(t d, width)
            self.b = nn.Parameter(torch.zeros(n, width))
            self.out = nn.Sequential(nn.GELU(), nn.Linear(width, d))

    def macs(self, rows: int) -> float:
        """Multiply-adds of a pass over ``rows`` stock-days."""
        t, n, d, w, r = self.ctx + self.n, self.n, self.d, self.width, self.pools
        return float(rows) * {"concat": t * d * w + n * w * d, "weighted": r * n * t * d, "lag": r * n * t * d,
                              "shared": t * d * w + r * n * t * w + n * r * w * r * d}.get(self.kind, 0.0)

    def mix(self, n: int):
        """(pools, n, 26 back + n): the weight of each place of the sequence in each pool at each of the day's first n
        positions -- 0 at the position's own place and the ones after it."""
        a, c = (self.start + self.theta).exp(), self.ctx
        i = torch.arange(n, device=a.device)[:, None] + c      # a position's own place
        p = torch.arange(c + n, device=a.device)[None]
        a = a[:, (i - p - 1).clamp_min(0)] if self.kind == "lag" else a[:, None, :c + n].expand(-1, n, -1)
        return a * (p < i)

    def forward(self, x, miss=None, last=None, sep=None, when=None):
        with torch.autocast("cuda", enabled=False):
            x, c = x.float(), self.ctx
            day = x[:, c:]
            n = day.shape[1]
            assert last in (None, n) and sep is None and n <= self.n
            if self.kind == "last":
                return day
            if c:
                m = (~miss[:, :c]).float()[..., None]
                ctx = x[:, :c] * m
            if self.kind == "mean":
                tot, cnt = day.cumsum(1) - day, torch.arange(n, device=x.device)[None, :, None].float()
                if c:
                    tot, cnt = tot + ctx.sum(1, keepdim=True), cnt + m.sum(1, keepdim=True)
                return torch.cat([day, tot / cnt.clamp_min(1.0)], -1)
            if self.kind == "same":
                v, parts = when[0][:, c:].long(), [day]        # position i's view of the day: its time, in views
                for i in range(c // VMAX):
                    one = ctx[:, i * VMAX:(i + 1) * VMAX]
                    for after in (0, 1):
                        at = v + after
                        parts.append(one.gather(1, at.clamp(max=VMAX - 1)[..., None].expand(-1, -1, self.d))
                                     * (at < VMAX)[..., None])
                return torch.cat(parts, -1)
            if self.kind == "recent":
                seq = torch.cat([ctx, day], 1) if c else day
                pad = max(self.recent - 1 - c, 0)
                if pad:
                    seq = torch.cat([seq.new_zeros(len(seq), pad, self.d), seq], 1)
                at = c + pad
                return torch.cat([seq[:, at - j:at - j + n] for j in range(self.recent)], -1)
            if self.kind in self.MIXED:
                seq = (torch.cat([ctx, day], 1) if c else day).nan_to_num(0.0)   # past a day's last view: whatever is there
                here = torch.cat([m[..., 0], m.new_ones(len(day), n)], 1) if c else day.new_ones(len(day), n)
                a = self.mix(n)
                den = torch.einsum("rit,bt->bir", a, here).clamp_min(1e-8)[..., None]
                f = self.feat(seq) * here[..., None] if self.kind == "shared" else seq
                avg = (torch.einsum("rit,btw->birw", a, f) / den).flatten(2)
                return torch.cat([day, self.out(avg) if self.kind == "shared" else avg], -1)
            if self.kind == "pool":
                parts = [day, day.cumsum(1) / torch.arange(1, n + 1, device=x.device)[None, :, None]]
                for i in range(c // VMAX):
                    at = slice(i * VMAX, (i + 1) * VMAX)
                    parts.append((ctx[:, at].sum(1) / m[:, at].sum(1).clamp_min(1.0))[:, None].expand(-1, n, -1))
                return torch.cat(parts, -1)
            h = torch.einsum("btd,tdw->btw", day, self.w[c:c + n]).cumsum(1) + self.b[:n]
            if c:
                h = h + torch.einsum("btd,tdw->bw", ctx, self.w[:c])[:, None]
            return self.out(h)


def make_backbone(pred_kw: dict) -> nn.Module:
    """A run's backbone from the pred_kw its last.pt keeps: the predictor's transformer, or a History."""
    return History(**pred_kw) if "history" in pred_kw else T.Predictor(**pred_kw)


def out_dim(pred_kw: dict) -> int:
    """How many outputs the backbone of ``pred_kw`` has at a position (what the policy head reads)."""
    return History(**(pred_kw | {"width": 1})).k if "history" in pred_kw else pred_kw["d"]


class Sizer(nn.Module):
    """The backbone (a train_wm_e2e.Predictor, or a History) and what makes a size of its output (the module's
    docstring)."""

    def __init__(self, pred, k: int, hidden: int, side: int = 4):
        super().__init__()
        self.pred = pred
        self.lin = nn.Linear(k, 1, bias=False)
        self.bn = nn.BatchNorm1d(k, affine=False)              # the MLP reads the outputs at unit scale
        self.net = nn.Sequential(nn.Linear(k + side + 1, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("psd", torch.ones(()))

    def head(self, o, side, efq: float, rv):
        """o (m, k): the backbone's outputs at m decisions, their cell's mean removed -> the sizes and the scores."""
        sc = self.lin(o)[:, 0] / self.psd
        u, v, s = self.net(torch.cat([self.bn(o), side, torch.full_like(rv, efq)[:, None]], 1)).unbind(-1)
        return s.clamp(-12, 4).exp() * (sc * (1 + u) + v) / rv, sc

    def head_in_pieces(self, o, side, efq: float, rv, ok, loss, rows: int) -> float:
        """--head-rows: loss(sizes * ok) of the whole batch and, added to the .grad of what makes the size, its
        gradient -- as head() and one backward pass give them, with the MLP's activations of only ``rows`` decisions
        held at once (a 128-day batch's are some 20 GB): the sizes of every decision with no gradient, the loss's
        gradient at the sizes, then piece by piece the sizes again with one (the chain rule). The batch norm's
        statistics are the whole batch's, taken once. ``o`` carries no gradient: nothing is trained before the head."""
        assert not o.requires_grad
        with torch.no_grad():
            y = self.bn(o)
        e = torch.full_like(rv, efq)[:, None]

        def sizes(at):
            sc = self.lin(o[at])[:, 0] / self.psd
            u, v, s = self.net(torch.cat([y[at], side[at], e[at]], 1)).unbind(-1)
            return s.clamp(-12, 4).exp() * (sc * (1 + u) + v) / rv[at] * ok[at]

        cuts = [slice(i, i + rows) for i in range(0, len(o), rows)]
        with torch.no_grad():
            w = torch.cat([sizes(at) for at in cuts])
        w.requires_grad_(True)
        out = loss(w)
        (g,) = torch.autograd.grad(out, w)
        for at in cuts:
            (g[at] * sizes(at)).sum().backward()
        return float(out.detach())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True, help="the encoder whose cache of view latents to train on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", nargs=2, required=True, metavar=("FIRST", "LAST"), help="the training days")
    ap.add_argument("--test", nargs=2, required=True, metavar=("FIRST", "LAST"), help="the days graded")
    ap.add_argument("--init-from", default=None, help="a train_wm_latent.py run on the same cache: the backbone "
                    "starts as its predictor; what makes the size of its output is new")
    ap.add_argument("--keep-head", action="store_true", help="--init-from a --sup run: the score starts as its head")
    ap.add_argument("--init-ckpt", default="last.pt")
    ap.add_argument("--dims", type=int, default=64)
    ap.add_argument("--pca-days", type=int, default=60)
    ap.add_argument("--days-back", type=int, default=2)
    ap.add_argument("--day-token", action=argparse.BooleanOptionalAction, default=None, help="from scratch: the "
                    "end-of-day token after every earlier day (on by default); with --init-from the backbone has its own")
    ap.add_argument("--pred-layers", type=int, default=6)
    ap.add_argument("--pred-width", type=int, default=384)
    ap.add_argument("--hidden", type=int, default=256, help="the width of the MLP that makes the size")
    ap.add_argument("--backbone", choices=["transformer", *History.KINDS], default="transformer",
                    help="what the size is made from. transformer (the default, the reported supervised model): the "
                    "predictor's transformer over the day so far and the --days-back days before. The others "
                    "(History): no transformer -- the frozen encoder's latents themselves. last: the last 15 minutes' "
                    "alone; mean: with the mean of every latent before it; pool: with the means of the day so far and "
                    "of each earlier day; same: with each earlier day's latents of the same time of day and of the 15 "
                    "minutes after; recent: the last --hist-last latents in a row; weighted: with --hist-pools learned "
                    "weighted averages of the latents before it, one weight a place; lag: the same with one weight for "
                    "every distance back; shared: weighted's averages of one hidden layer (--hist-width) applied to "
                    "every latent; concat: every latent of the same history at its own place through one hidden layer "
                    "of --hist-width (a weight matrix for every place)")
    ap.add_argument("--hist-last", type=int, default=4, help="--backbone recent: how many latents in a row")
    ap.add_argument("--hist-width", type=int, default=1024, help="--backbone concat, shared: the hidden layer's width")
    ap.add_argument("--hist-pools", type=int, default=1, help="--backbone weighted, lag, shared: how many learned "
                    "weighted averages (weighted, shared: 1, or 1 + --days-back -- the day so far and each earlier day)")
    ap.add_argument("--efq", type=float, default=None, help="the share charged: of the measured cost (default 1, "
                    "the dynamic EFQ), or with --efq-by none of the quoted half-spread each way (default then 0.5). "
                    "With --regrade-of the default is the run's own cost")
    ap.add_argument("--efq-by", "--dynamic-efq", dest="efq_by", default=None, metavar="DIR", help="efq_table.py's "
                    "files (default: paths.EFQ): each window's quoted spread is charged TIMES its stock-day's measured "
                    "share of the spread paid (WRDS: the day's dollar-weighted effective spread over its time-weighted "
                    "quoted spread), on the training days and on the test days alike; with --efq 1 the cost is that "
                    "measured one (the dynamic EFQ, the default). The model is not told a stock-day's "
                    "share. 'none': a flat share --efq of the quoted spread")
    ap.add_argument("--ramp", type=float, default=0.5, help="EFQ rises linearly from 0 to --efq over this share of "
                    "the steps (the model is told the EFQ it is charged). 0.5, settled on the validation year: "
                    "23,680 days seen inside the ramp, as many as the policy heads' (0.1 of 2,000 steps of 128 "
                    "days); at 0.1 the model stopped trading under the measured cost. 0: the full cost from the "
                    "first step")
    ap.add_argument("--days", type=int, default=16, help="whole days in a batch: the windows whose Sharpe ratio is "
                    "the loss (16: the reported run, settled on the validation year)")
    ap.add_argument("--grad-rows", type=int, default=0, help="stock-days of the batch the gradient is taken on "
                    "(0, the default: all of them, the exact gradient)")
    ap.add_argument("--epochs", type=float, default=10.0, help="passes of the gradient's stock-days over the "
                    "training stock-days")
    ap.add_argument("--min-steps", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2960, help="this many steps (2,960 of 16 days: 47,360 days, 37.6 "
                    "passes over a fold's training days, each on a shifted set not read before with --copies shift2 "
                    "shift3 shift4 --pool shift5 .. shift38 -- the reported run; 0: as "
                    "many as --epochs, --min-steps and --max-steps make)")
    ap.add_argument("--head-as-decoder", action=argparse.BooleanOptionalAction, default=True, help="what makes the "
                    "size trained as train_sharpe_decoder.py trains its own: no warm-up, its gradient not clipped "
                    "(--no-head-as-decoder: warmed up and clipped with the backbone)")
    ap.add_argument("--bucket", type=int, default=1, help="15-minute windows in one of the periods whose Sharpe ratio is "
                    "the loss (train_sharpe_decoder.py's --bucket; 1, the default: each window; 4: the clock's hours); "
                    "the grade keeps the hours")
    ap.add_argument("--gpus", type=int, default=1, help="GPUs a batch's stock-days are spread over (--grad-rows 0)")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="stock-days the backbone reads at once")
    ap.add_argument("--head-rows", type=int, default=0, help="nothing trained before the head (--backbone last, mean, "
                    "pool, same, recent; --lr 0): what makes the size reads this many decisions at a time, in two "
                    "passes -- the same gradient with some 20 GB less on the GPU (0: the batch at once)")
    ap.add_argument("--timing", action="store_true", help="where a step's seconds go (the GPUs waited for at each mark)")
    ap.add_argument("--save-every", type=int, default=50, help="steps between saves of the run as it is (state.pt)")
    ap.add_argument("--resume", action="store_true", help="go on from the run's state.pt, when there is one")
    ap.add_argument("--regrade-of", default=None, metavar="RUN", help="no training: the finished run RUN's model (its "
                    "last.pt; give RUN's own arguments) graded on the test span again, into --out's result.json -- for a "
                    "statistic the grade did not have when RUN ended. The constants are RUN's own (its last.pt: the "
                    "projection of the latents, the side inputs' scales), not fitted again")
    ap.add_argument("--by-year", action="store_true", help="--regrade-of: --test may run on into LATER years (the "
                    "encoder's set of them is in the cache); each calendar year is graded on its own, into --out's "
                    "years.json -- how the finished model does as it ages. The first year is RUN's test year and must "
                    "grade as RUN's result.json has it")
    ap.add_argument("--check-grad", action="store_true", help="the step's gradient on two days beside one backward "
                    "pass over them, and stop")
    ap.add_argument("--save-windows", nargs="*", default=None, metavar="COPY", help="also write <out>/windows.npz: every "
                    "15-minute window's summed profit after costs (--efq; gross_: before costs) on every training day -- read from the cache "
                    "and from each COPY (shift2 shift3 shift4: a copy's day a day of its own; needs --copies, a copy "
                    "not on the GPU takes the last block's place while it is graded) -- and on the test span, under "
                    "the model before its first step (start) and at the end (s<seed>): the population of "
                    "plot_minibatch_sharpe.py, the keys train_sharpe_decoder.py --save-windows writes")
    ap.add_argument("--lr", type=float, default=None, help="the backbone's: 2.5e-4 from scratch (settled on 2014 at 16 "
                    "days a step), 2e-5 with --init-from; 0: the "
                    "backbone as it starts, what makes the size alone trained (no third pass)")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05, help="on the backbone")
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--train-frac", type=float, default=1.0, help="train on this share of the training days alone")
    ap.add_argument("--frac-seed", type=int, default=0)
    ap.add_argument("--held-out", action="store_true", help="--train-frac < 1: the training years' other days are "
                    "graded at every panel too -- days the model was not trained on, of the years it was")
    ap.add_argument("--every", type=int, default=250, help="steps between the test span's panels (the trajectory)")
    ap.add_argument("--max-days", type=int, default=0, help="this many (evenly spaced) training and test days: a smoke test")
    ap.add_argument("--copies", nargs="*", default=[], metavar="NAME", help="train on augmented copies of the cache "
                    "too (build_view_latents.py --aug; the cache <encoder>__<NAME>, e.g. warp1 shift2): each day of a "
                    "step, all its stocks together, is read from the cache or one of the copies, drawn uniformly. "
                    "The test days, the side inputs' scales and the count of passes are the cache's. --enc "
                    "<encoder>__shift1 --copies shift2 shift3 shift4: the cache is a shifted copy itself, so the "
                    "test days are shifted windows too and the 15-minute grid is never read")
    ap.add_argument("--pool", nargs="*", default=[], metavar="NAME", help="with --copies: further copies of the cache, "
                    "more than the GPU holds. The steps then go through the training days in passes and pass p is "
                    "read from copy p of [the cache, *--copies, *--pool] -- every read of a day a copy not read "
                    "before, as long as there are as many copies as passes (round again otherwise). The --copies are "
                    "the blocks on the GPU; a block the steps have left is read again from the pool's next copy "
                    "while they go on (Rotation)")
    ap.add_argument("--pool-once", action="store_true", help="with --pool, a run of more passes than copies: each "
                    "copy for as many passes in a row as makes the run go through the copies once (a copy is read "
                    "from disk once), not pass p from copy p round and round")
    ap.add_argument("--keep-blocks", help="with --pool, a directory of this machine: a copy's block is written there "
                    "as the GPU holds it the first time it is read from the copy's files, and read from there "
                    "afterwards (by this run and by every other of the same days, whitening and costs) -- a quarter "
                    "of the files, nothing to compute")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    own = None
    if args.regrade_of:                                        # graded again: at the cost it was trained on
        a = json.loads((OUT / args.regrade_of / "result.json").read_text())["args"]
        own = (a["efq"], a.get("efq_by"))
    args.efq, args.efq_by = SD.cost_setting(args.efq, args.efq_by, own)
    FL.cap_gpu()
    assert not args.pool or len(args.copies) >= 2, "--pool: with at least two --copies (the blocks the pool goes through)"
    assert args.pool or not args.pool_once, "--pool-once: with --pool"
    dev, CH, ngpu = "cuda:0", args.chunk, torch.cuda.device_count()
    assert args.gpus == 1 or not args.grad_rows, "--gpus: with the exact gradient (--grad-rows 0)"
    assert args.gpus == 1 or not args.pool, ("--gpus: the other GPUs' copies of the training latents are made once and "
                                            "would not follow --pool's sets")
    devs = [f"cuda:{g % ngpu}" for g in range(args.gpus)]
    if args.gpus > ngpu:                                       # allowed: the logic's test on a host with one GPU
        print(f"--gpus {args.gpus} on {ngpu}: copies of the backbone share a GPU (nothing gained)", flush=True)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_cudnn_sdp(False)                # as train_wm_latent.py's evaluations: its plan for big batches fails
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    files = sorted((L.CACHE / args.enc).glob("2*.npz"))
    tr_all = [f for f in files if args.train[0] <= f.stem <= args.train[1]]
    te = [f for f in files if args.test[0] <= f.stem <= args.test[1]]
    assert tr_all and te and tr_all[-1].stem < te[0].stem, "the test days come after the training days"

    def spaced(x, n):
        return [x[i] for i in np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int))]

    t0 = time.time()
    ck = rk = None
    assert not args.by_year or args.regrade_of, "--by-year: with --regrade-of"
    if args.regrade_of and not args.init_from:                 # the finished run's own constants
        rk = torch.load(OUT / args.regrade_of / "last.pt", map_location="cpu", weights_only=False)
    if args.init_from:
        ck = torch.load(L.OUT / args.init_from / args.init_ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        assert ck["enc_name"] == args.enc and a.get("ctx") == "day", "--init-from: a --ctx day run on the same cache"
        assert not ck.get("stats") and not ck.get("roles"), "--init-from: a predictor of the latents alone"
        sup = bool(ck.get("head")) and bool(a.get("sup"))
        assert a["split_dates"][0] < te[0].stem, "--init-from: trained on the test days"
        if sup:                                    # its labels: no day this run's labels are not taken from
            assert a["start_date"] >= args.train[0] and a["split_dates"][0] <= args.train[1] and (
                a.get("train_frac", 1.0), a.get("frac_seed", 0)) == (args.train_frac, args.frac_seed), \
                "--init-from: the supervised run's labelled days are not this run's"
        mu, W, pred_kw, back = ck["mu"].numpy(), ck["W"].numpy(), ck["pred_kw"], a.get("days_back", 0)
        assert args.day_token in (None, bool(pred_kw.get("sep"))), "--init-from: the backbone's own end-of-day token"
        print(f"the backbone starts as {args.init_from} (step {ck['step']}; " + (
            "supervised, RankNet on the denoised return" + (": its head is the score" if args.keep_head else
                                                            "; its head dropped, a new one") if sup
            else "a world model's predictor: no labels")
            + f"; trained on {a['start_date']} to {a['split_dates'][0]}"
            + (f", --train-frac {a['train_frac']:g}" if a.get("train_frac", 1.0) < 1 else "") + ")", flush=True)
    else:
        back = args.days_back
        if rk is not None and "mu" in rk:
            mu, W, pred_kw = rk["mu"].numpy(), rk["W"].numpy(), rk["pred_kw"]
            assert rk["args"]["days_back"] == back and rk["args"]["hidden"] == args.hidden, "--regrade-of: RUN's own arguments"
        elif args.backbone != "transformer":                   # the latents themselves: no transformer (History)
            mu, W = kept_pca(args.keep_blocks, spaced(tr_all, args.pca_days), args.dims)
            pred_kw = {"history": args.backbone, "d": W.shape[1], "back": back, "width": args.hist_width} \
                | ({"recent": args.hist_last} if args.backbone == "recent" else {}) \
                | ({"pools": args.hist_pools} if args.backbone in History.MIXED else {})
        else:
            mu, W, _ = L.pca(spaced(tr_all, args.pca_days), args.dims)
            tok = L.day_token(args.day_token, args.out, back)
            pred_kw = {"d": W.shape[1], "width": args.pred_width, "layers": args.pred_layers, "drop": 0.0,
                       "max_len": (VMAX + tok) * back + VMAX} | ({"missing": True} if back else {}) \
                | ({"sep": True} if tok else {})
    assert args.backbone == "transformer" or not args.init_from, "--backbone: a History starts from nothing"
    assert args.regrade_of or ("history" in pred_kw) == (args.backbone != "transformer")
    k = out_dim(pred_kw)                                       # what the policy head reads at a decision
    keep = set(L.label_days([f.stem for f in tr_all], args.train_frac, args.frac_seed))
    tr = [f for f in tr_all if f.stem in keep]
    if args.max_days:
        tr, te = spaced(tr, args.max_days), spaced(te, args.max_days)
    A, B = Days(tr, files, mu, W, dev, back, args.copies, args.efq_by), Days(te, files, mu, W, dev, back, efq_by=args.efq_by)
    if args.keep_blocks:
        assert args.pool, "--keep-blocks: the blocks --pool reads"
        A.keep = Path(args.keep_blocks)
    if args.efq_by:
        print(f"--efq-by {args.efq_by}: train {A.efq_note()}; test {B.efq_note()}", flush=True)
    ho = [f for f in tr_all if f.stem not in keep] if args.held_out else []
    assert ho or not args.held_out, "--held-out: with --train-frac < 1"
    H = Days(spaced(ho, args.max_days) if args.max_days else ho, files, mu, W, dev, back, efq_by=args.efq_by) if ho else None
    views = torch.arange(VMAX, device=dev)
    NB = -(-VMAX // args.bucket)                               # the loss's periods in a day

    # the side inputs' scales: the training decisions'
    m = A.ok[:A.n]                                             # (--copies: the cache's own decisions')
    norm = SimpleNamespace(ls=(float(A.ls[:A.n][m].mean()), float(A.ls[:A.n][m].std())),
                           lv=(float(A.lv[:A.n][m].mean()), float(A.lv[:A.n][m].std())),
                           rv=float(A.rv[:A.n][m][torch.randint(int(m.sum()), (5_000_000,), device=dev, generator=gen)].median()))
    if rk is not None and "norm" in rk:                        # as the run was trained and graded with
        own = SimpleNamespace(**rk["norm"])
        print(f"--regrade-of: the side inputs' scales are {args.regrade_of}'s own (fitted here again, they differ by at "
              f"most {max(abs(a - b) for x, y in ((norm.ls, own.ls), (norm.lv, own.lv), ((norm.rv,), (own.rv,))) for a, b in zip(x, y)):.2g})",
              flush=True)
        norm = own
    print(f"{args.enc}: train {len(tr)} days" + (f" (--train-frac {args.train_frac:g} of {len(tr_all)})"
                                                 if args.train_frac < 1 else "")
          + f", {A.n:,} stock-days, {int(A.dec[:A.n].sum()):,} decisions ({float(A.ok[:A.n].sum() / A.dec[:A.n].sum()):.1%} complete); "
          f"test {len(te)} days, {B.n:,} stock-days, {int(B.dec.sum()):,} decisions; "
          + (f"held out of the training years {H.nd} days, {H.n:,} stock-days; " if H else "") + f"{back} days back; loaded in "
          f"{time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB on the GPU", flush=True)

    model = Sizer(make_backbone(pred_kw), k, args.hidden).to(dev)
    hist = isinstance(model.pred, History)
    if ck:
        model.pred.load_state_dict(ck["pred"])
        if args.keep_head:
            assert ck.get("head") and ck["args"].get("sup"), "--keep-head: --init-from a --sup run"
            with torch.no_grad():
                model.lin.weight.copy_(ck["head"]["weight"])

    def decisions(D: Days, rows, dpos):
        """The decisions of stock-days ``rows`` (dpos: each one's day, from 0), flat, rows ascending: ri, pi -- the
        stock-day (its place in ``rows``) and the position of its sequence that sizes it -- and their fields."""
        j = D.k0[rows][:, None] + 1 + views[None, :VMAX - 1]                    # position i sizes window k0 + i + 1
        jc = j.clamp(max=VMAX - 1)
        ri, pi = torch.nonzero(D.dec[rows[:, None], jc] & (j < VMAX), as_tuple=True)
        r, v = rows[ri], jc[ri, pi]
        tod = v.float() / 25
        side = torch.stack([(D.ls[r, v] - norm.ls[0]) / norm.ls[1], (D.lv[r, v] - norm.lv[0]) / norm.lv[1], tod, tod * tod], 1)
        d = dpos[ri]
        return SimpleNamespace(ri=ri, pi=pi, ok=D.ok[r, v], ret=D.ret[r, v], cost=D.cost[r, v], side=side,
                               rv=(D.rv[r, v] / norm.rv).clamp(0.1, 10.0), cell=d * 32 + v, hour=d * HOURS + v // 4, day=d,
                               per=d * NB + v // args.bucket)

    def backbone(D, rows, pred=None):
        if hist and model.pred.kind == "last":                 # the view's own latent: the earlier days are not read
            return L.day_views(D.z, D.k0, rows)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.check_grad):
            return L.run_days(pred or model.pred, D.z, D.k0, D.nv, D.prev, rows, back).float()

    # --gpus: the training latents and the backbone once more on every other GPU (a replica; the first is the model's own)
    reps = [SimpleNamespace(pred=model.pred, z=A.z, k0=A.k0, nv=A.nv, prev=A.prev, dev=dev)]
    for g in devs[1:]:
        reps.append(SimpleNamespace(pred=copy.deepcopy(model.pred).to(g), dev=g, **{
            f: None if getattr(A, f) is None else getattr(A, f).to(g) for f in ("z", "k0", "nv", "prev")}))
    pool = ThreadPoolExecutor(len(reps)) if len(reps) > 1 else None
    meter = FL.Meter("eval")                                   # FLOPs (flops.py): training's from the loop on; before
    for R in reps:                                             # it and in the grading passes, "eval"
        if hist:                                               # a History's own count: 2 a multiply-add, x 3 with a gradient
            R.pred.register_forward_pre_hook(lambda m, a: meter.add(
                2.0 * m.macs(len(a[0])) * (3 if torch.is_grad_enabled() else 1)))
        else:
            meter.watch(R.pred)
    head_macs = FL.linear_macs(model.lin) + FL.linear_macs(model.net)
    fl_init = ck.get("flops", {}).get("train") if ck else 0.0  # the backbone's own training (None: not counted then)
    seen = {"stock_days": 0, "decisions": 0}

    def spread(fn, n: int) -> list:
        """fn(replica, i) for chunks i < n, chunk i on replica i mod their number, a thread a replica; in chunk order."""
        def work(j):
            return [fn(reps[j], i) for i in range(j, n, len(reps))]

        parts = [work(0)] if pool is None else list(pool.map(work, range(len(reps))))
        return [parts[i % len(reps)][i // len(reps)] for i in range(n)]

    @torch.no_grad()
    def outputs(D: Days, rows, b):
        """The backbone's outputs at the decisions ``b`` of ``rows`` (m, k), and their cells' means (cells, k)."""
        O = torch.empty((len(b.ri), k), device=dev)
        for s in range(0, len(rows), CH):
            lo, hi = (int(torch.searchsorted(b.ri, x)) for x in (s, s + CH))
            O[lo:hi] = backbone(D, rows[s:s + CH])[b.ri[lo:hi] - s, b.pi[lo:hi]]
        nc = int(b.cell.max()) + 1
        M = torch.zeros((nc, k), device=dev).index_add_(0, b.cell, O) / torch.bincount(b.cell, minlength=nc).clamp_min(1)[:, None]
        return O, M

    @torch.no_grad()
    def evaluate(D: Days, efq: float, days=None, ref=None):
        """The model as it is on ``days`` of D (indices; None: all), graded: the panel (with the rank correlation of
        its sizes and of its score with the traded return, within (day, window) cells), the hours' profits, sum |w|."""
        model.eval()
        was, meter.on = meter.on, "eval"
        days = torch.arange(D.nd, device=dev) if days is None else days
        acc = []
        for s in range(0, len(days), 8):                       # whole days: a cell's mean is over all its stocks
            rows, pos = D.rows_of(days[s:s + 8])
            b = decisions(D, rows, pos + s)
            O, M = outputs(D, rows, b)
            w, sc = model.head(O - M[b.cell], b.side, efq, b.rv)
            acc.append((w * b.ok, sc, b.ret, b.cost, b.hour, b.day, b.cell))
        w, sc, ret, cost, hour, day, cell = (torch.cat(x) for x in zip(*acc))
        nd = len(days)
        tot = float(w.double().abs().sum())
        d, P = SD.grade(w, ret, cost, hour, day, nd * HOURS, nd, efq, ref, win=cell)
        d["ic_size"], d["ic_score"] = SD.ic(w, ret, cell, nd)[0], SD.ic(sc, ret, cell, nd)[0]
        model.train()
        meter.on = was
        return d, P, tot

    @torch.no_grad()
    def windows(D: Days, efq: float, block: int = 0) -> dict:
        """Each (day, 15-minute window) of D with a decision: its day, its window and the summed profit after costs
        of the model as it is (gross: of the same sizes before costs -- what the cost ramp's first step is trained
        on), every day read from ``block`` (as train_sharpe_decoder.windows)."""
        model.eval()
        was, meter.on = meter.on, "eval"
        P = torch.zeros(D.nd * 32, device=dev, dtype=torch.float64)
        G = torch.zeros(D.nd * 32, device=dev, dtype=torch.float64)
        N = torch.zeros(D.nd * 32, device=dev)
        for s in range(0, D.nd, 8):                            # whole days, as evaluate
            rows, pos = D.rows_of(torch.arange(s, min(s + 8, D.nd), device=dev))
            if not len(rows):
                continue
            rows = rows + D.rb * block
            b = decisions(D, rows, pos + s)
            O, M = outputs(D, rows, b)
            w = (model.head(O - M[b.cell], b.side, efq, b.rv)[0] * b.ok).double()
            P.index_add_(0, b.cell, w * b.ret.double() - efq * b.cost.double() * w.abs())
            G.index_add_(0, b.cell, w * b.ret.double())
            N.index_add_(0, b.cell, torch.ones_like(b.rv))
        model.train()
        meter.on = was
        u = torch.nonzero(N > 0, as_tuple=True)[0]
        return {"day": (u // 32).cpu().numpy().astype(np.int32), "view": (u % 32).cpu().numpy().astype(np.int8),
                "profit": P[u].float().cpu().numpy(), "gross": G[u].float().cpu().numpy()}

    def population(tag: str, hold: dict, restore: bool) -> dict:
        """--save-windows: the windows of the training days -- the cache's, then each named copy's (its days numbered
        after the ones before: a copy's day is a day of its own) -- and of the test span, under the model as it is.
        hold: block -> the copy in it; restore: the blocks hold the same copies again afterwards."""
        hold, parts = dict(hold), [windows(A, args.efq)]
        was = dict(hold)
        for i, nm in enumerate(args.save_windows, 1):
            c = next((s for s, h in hold.items() if h == nm), None)
            if c is None:
                c = A.nb - 1
                A.refill(c, nm)
                hold[c] = nm
            x = windows(A, args.efq, c)
            parts.append(x | {"day": x["day"] + i * A.nd})
        for c, nm in was.items() if restore else ():
            if hold[c] != nm:
                A.refill(c, nm)
        year = args.test[0][:4]
        tr, te = {k_: np.concatenate([x[k_] for x in parts]) for k_ in parts[0]}, windows(B, args.efq)
        for part, x, nd_ in (("train", tr, A.nd * len(parts)), ("test", te, B.nd)):
            p = x["profit"].astype(np.float64)
            print(f"  --save-windows {tag}, {part}: {len(p):,} windows of {len(np.unique(x['day'])):,} days ({1 + len(args.save_windows) if part == 'train' else 1} "
                  f"sets); their 15-minute Sharpe {p.mean() / max(p.std(ddof=1), 1e-12) * (252 * len(p) / max(len(np.unique(x['day'])), 1)) ** 0.5:.2f}", flush=True)
        return {f"{k_}_{part}_{tag}_{year}": v for part, x in (("train", tr), ("test", te)) for k_, v in x.items()}

    with torch.no_grad():                                      # the score's scale: its sd over training decisions
        rows, pos = A.rows_of(torch.linspace(0, A.nd - 1, min(8, A.nd), device=dev).long().unique())
        b = decisions(A, rows, pos)
        O, M = outputs(A, rows, b)                             # in training mode: a new backbone's running statistics
        model.psd.fill_(float(model.lin(O - M[b.cell]).std().clamp_min(1e-8)))     # are not its outputs' yet
        del O, M, b, rows

    lr = (2e-5 if ck else 2.5e-4) if args.lr is None else args.lr
    if not any(True for _ in model.pred.parameters()):         # --backbone last, pool: nothing before the policy head
        lr = 0.0
    opt = torch.optim.AdamW([{"params": list(model.pred.parameters()), "lr": lr, "weight_decay": args.wd},
                             {"params": [*model.lin.parameters(), *model.net.parameters()], "lr": args.head_lr,
                              "weight_decay": 0.0}])
    params = [p for g in opt.param_groups for p in g["params"]]
    clipped = opt.param_groups[0]["params"] if args.head_as_decoder else params
    td = torch.nonzero(A.dcnt > 0, as_tuple=True)[0]
    nday = min(args.days, len(td))
    per_step = args.grad_rows or A.n * nday / len(td)
    steps = max(int(args.epochs * A.n / per_step), args.min_steps)
    steps = min(steps, args.max_steps) if args.max_steps else steps
    steps = args.steps or steps
    warm = max(min(args.warmup, steps // 5), 1)

    def cosine(s):
        return 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(steps, 1))))

    def warmed(s):
        return min(1.0, (s + 1) / warm) * cosine(s)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, [warmed, cosine if args.head_as_decoder else warmed])
    ramp_end = int(args.ramp * steps)
    print(f"backbone {sum(p.numel() for p in model.pred.parameters()) / 1e6:.1f}M parameters (learning rate {lr:g}), "
          f"{'from ' + args.init_from if ck else 'from scratch'}; {steps:,} steps of {nday} whole days, the gradient on "
          + (f"{args.grad_rows:,} of their stock-days" if args.grad_rows else "all their stock-days")
          + (f" (spread over {args.gpus} GPUs)" if args.gpus > 1 else "")
          + f" = {steps * per_step / A.n:.1f} passes; EFQ {args.efq:g}"
          + (f", from 0 over the first {ramp_end} steps" if ramp_end else "")
          + f"; the backbone warmed up over {warm} steps, "
          + ("what makes the size as the decoder's (no warm-up, not clipped)" if args.head_as_decoder
             else "what makes the size with it"), flush=True)

    def hours_loss(w, b, efq: float, days: int):
        P_ = SD.hours((w * b.ret - efq * b.cost * w.abs()).double(), b.per, days * NB)
        return -P_.mean() / (P_.std() + 1e-12)

    def gradients(rows, pos, efq: float, days: int) -> float:
        """The loss of the whole days ``rows`` (stock-days; pos: each one's day, from 0) and, in the parameters'
        .grad, its gradient (the module's docstring: THE STEP)."""
        tick("days")
        b = decisions(A, rows, pos)
        seen["stock_days"] += len(rows)
        seen["decisions"] += len(b.ri)
        meter.add((8.0 if args.head_rows and not lr else 6.0) * head_macs * len(b.ri))   # what makes the size: forward
                                                               # and backward (--head-rows: and the pass with no gradient)
        nc, nch = int(b.cell.max()) + 1, -(-len(rows) // CH)
        cnt = torch.bincount(b.cell, minlength=nc).clamp_min(1)[:, None]
        cut = torch.searchsorted(b.ri, torch.arange(0, (nch + 1) * CH, CH, device=dev)).tolist()
        for R in reps[1:]:                                     # the replicas: the model's backbone as it is now
            R.pred.train(model.pred.training)
            with torch.no_grad():
                for src, dst in ((model.pred.parameters(), R.pred.parameters()), (model.pred.buffers(), R.pred.buffers())):
                    for x, y in zip(src, dst):
                        y.copy_(x)

        def chunk(R, i):                                       # the backbone's outputs at chunk i's decisions, on R's GPU
            at = slice(cut[i], cut[i + 1])
            return backbone(R, rows[i * CH:(i + 1) * CH].to(R.dev), R.pred)[
                (b.ri[at] - i * CH).to(R.dev), b.pi[at].to(R.dev)], at

        def first(R, i):
            with torch.no_grad():                              # a thread's own switch: it does not take the caller's
                return chunk(R, i)[0].to(dev)

        tick("copies")
        O = torch.cat(spread(first, nch))                      # (1) every stock-day of the batch, no gradient
        tick("pass 1")
        M = torch.zeros((nc, k), device=dev).index_add_(0, b.cell, O) / cnt
        for s in range(0, len(O), 1 << 20):                    # in place and in pieces: no second (m, k) block beside O
            O[s:s + (1 << 20)] -= M[b.cell[s:s + (1 << 20)]]
        Ot = O.requires_grad_(bool(lr))                        # nothing trained before the head: no gradient at the
        del O, M                                               # outputs -- the backward pass keeps no (m, k) block
        opt.zero_grad(set_to_none=True)
        if args.head_rows and not lr:                          # (2) in pieces: the same gradient
            loss = model.head_in_pieces(Ot, b.side, efq, b.rv, b.ok, lambda w: hours_loss(w, b, efq, days), args.head_rows)
            tick("pass 2")
            tick("freed")
            return loss
        loss = hours_loss(model.head(Ot, b.side, efq, b.rv)[0] * b.ok, b, efq, days)
        loss.backward()                                        # (2) the gradient of what makes the size, and G
        if not lr:                                             # --lr 0: the backbone is not trained
            tick("pass 2")
            tick("freed")
            return float(loss.detach())
        G = Ot.grad
        G -= (torch.zeros((nc, k), device=dev).index_add_(0, b.cell, G) / cnt)[b.cell]
        del Ot
        tick("pass 2")
        if lr and len(rows) > 100_000:                         # (2)'s blocks, a 128-day batch's tens of GB, before (3)'s
            torch.cuda.empty_cache()                           # (a small batch's fit beside them: 0.4 s a step saved;
                                                               # no (3) when nothing is trained before the head)
        tick("freed")
        if not (args.grad_rows and args.grad_rows < len(rows)):

            def second(R, i):                                  # (3) the backbone again, with a gradient
                o, at = chunk(R, i)
                (G[at].to(R.dev) * o).sum().backward()

            spread(second, nch)
            for R in reps[1:]:                                 # the replicas' gradients: added to the model's
                for x, y in zip(R.pred.parameters(), model.pred.parameters()):
                    if x.grad is not None:
                        y.grad = x.grad.to(dev) if y.grad is None else y.grad.add_(x.grad.to(dev))
                        x.grad = None
            tick("pass 3")
            return float(loss.detach())
        sub = torch.randperm(len(rows), device=dev, generator=gen)[:args.grad_rows].sort().values
        inv = torch.full((len(rows),), -1, dtype=torch.long, device=dev)
        for s in range(0, len(sub), CH):                    # (3) the backbone again, with a gradient
            c = sub[s:s + CH]
            inv[c] = torch.arange(len(c), device=dev)
            at = torch.nonzero(inv[b.ri] >= 0, as_tuple=True)[0]
            o = backbone(A, rows[c])[inv[b.ri[at]], b.pi[at]]
            ((G[at] * o).sum() * (len(rows) / len(sub))).backward()
            inv[c] = -1
        return float(loss.detach())

    spent, mark, held = {}, [time.time()], {}                  # held: the most GB allocated on the first GPU up to each mark

    def tick(what):                                            # --timing: the seconds since the last mark are ``what``'s
        if args.timing:
            for g in set(devs):
                torch.cuda.synchronize(g)
            spent[what] = spent.get(what, 0.0) + time.time() - mark[0]
            held[what] = max(held.get(what, 0.0), torch.cuda.max_memory_allocated(dev) / 2 ** 30)
            held["all"] = max(held.get("all", 0.0), held[what])
            torch.cuda.reset_peak_memory_stats(dev)            # the next mark's own peak (the reports take held["all"])
            mark[0] = time.time()

    if args.check_grad:                                        # two days: more than one chunk, and one pass still fits
        model.pred.eval()                                      # in float32 and with the backbone's batch norm (its last
        rows, pos = A.rows_of(td[:min(nday, 2)])               # MLP's) on its running statistics: a chunk's own
                                                               # statistics, which training uses, are not the two days'
        groups = [g["params"] for g in opt.param_groups]

        def flat():
            return [torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten().double() for p in g])
                    for g in groups]

        l2 = gradients(rows, pos, args.efq, min(nday, 2))
        two = flat()
        if len(reps) > 1:                                      # --gpus: beside the step on the first GPU alone (the
            del reps[1:]                                       # same chunks), itself checked against one pass
            l1 = gradients(rows, pos, args.efq, min(nday, 2))
            print(f"{len(rows):,} stock-days ({-(-len(rows) // CH)} chunks): the loss {l2:.6f} over {args.gpus} copies of "
                  f"the backbone ({len(set(devs))} GPUs), {l1:.6f} on one")
            for nm, x, y in zip(("the backbone", "what makes the size"), two, flat()):
                print(f"  {nm}: the gradient over the copies against one's -- cosine "
                      f"{float(x @ y / (x.norm() * y.norm())):.6f}, norms {float(x.norm()):.4g} and {float(y.norm()):.4g}, "
                      f"the difference's {float((x - y).norm()):.4g}")
            return
        opt.zero_grad(set_to_none=True)
        b = decisions(A, rows, pos)
        o = backbone(A, rows)[b.ri, b.pi]
        nc = int(b.cell.max()) + 1
        M = torch.zeros((nc, k), device=dev).index_add_(0, b.cell, o) / torch.bincount(b.cell, minlength=nc).clamp_min(1)[:, None]
        loss = hours_loss(model.head(o - M[b.cell], b.side, args.efq, b.rv)[0] * b.ok, b, args.efq, min(nday, 2))
        loss.backward()
        print(f"{min(nday, 2)} days (--days: one, where two do not fit in one pass), {len(rows):,} stock-days ({-(-len(rows) // CH)} chunks), {len(b.ri):,} decisions: the loss "
              f"{l2:.6f} in the step, {float(loss):.6f} in one pass")
        for nm, x, y in zip(("the backbone", "what makes the size"), two, flat()):
            print(f"  {nm}: the step's gradient against one pass's -- cosine {float(x @ y / (x.norm() * y.norm())):.6f}, "
                  f"norms {float(x.norm()):.4g} and {float(y.norm()):.4g}, the difference's {float((x - y).norm()):.4g}")
        return

    out = OUT / args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.regrade_of:
        model.load_state_dict(torch.load(OUT / args.regrade_of / "last.pt", map_location=dev, weights_only=False)["model"])
        was = json.loads((OUT / args.regrade_of / "result.json").read_text())["test"]
        if args.by_year:
            fold, years = int(B.files[0].stem[:4]), {}
            print(f"{args.regrade_of} (the {fold} fold's; costs {args.efq:g} of the quoted spread), each year on its own:", flush=True)
            for y in sorted({f.stem[:4] for f in B.files}):
                idx = torch.tensor([i for i, f in enumerate(B.files) if f.stem[:4] == y], device=dev)
                d = evaluate(B, args.efq, idx)[0]
                years[y] = {"age": int(y) - fold, "days": len(idx), "panel": d}
                print(f"  {y} ({int(y) - fold:+d} years after the fold's test year; {len(idx)} days): {SD.fmt(d)}", flush=True)
                if int(y) == fold:
                    gap = abs(d["sharpe_win"] - was["sharpe_win"])
                    print(f"    --check: against the run's own grade of {y}, the gap in the 15-minute Sharpe {gap:.2g}", flush=True)
                    assert gap < 0.01, "the grade here is not the run's own"
            (out / "years.json").write_text(json.dumps({"args": vars(args), "regrade_of": args.regrade_of, "fold": fold,
                                                        "efq": args.efq, "years": years, "was": was}, indent=1))
            print(f"done in {time.time() - t0:.0f}s", flush=True)
            return
        d = evaluate(B, args.efq)[0]
        print(f"{args.regrade_of} graded again: {SD.fmt(d)}  Sharpe of the hours {d['sharpe']:.3f} (the run's own "
              f"{was['sharpe']:.3f}), of the days {d['sharpe_day']:.3f} ({was['sharpe_day']:.3f}), of the 15-minute windows "
              f"{d['sharpe_win']:.3f}")
        (out / "result.json").write_text(json.dumps({"args": vars(args), "regrade_of": args.regrade_of, "test": d,
                                                     "was": was}, indent=1))
        print(f"done in {time.time() - t0:.0f}s", flush=True)
        return
    rota = None
    if args.pool:
        names = [*args.copies, *args.pool]
        assert len(set(names)) == len(names) or os.environ.get("CFWM_CHECK_REFILL"), "--pool: a copy twice"
        for c in args.pool:                                    # every day of every copy is there before the first step
            d = L.CACHE / f"{args.enc.split('__')[0]}__{c}"
            miss = [f.name for f in A.files if not (d / f.name).exists()]
            assert not miss, f"--pool {c}: {len(miss)} of the {A.nd} days are not in {d} (the first: {miss[0]})"
        rota = Rotation(A, td, nday, steps, names, len(args.copies), args.seed, args.pool_once)
        print(f"--pool: the steps go through the training days in passes, pass p read from copy p of the cache and "
              f"its {len(names)} copies ({len(args.copies)} at a time on the GPU); {rota.last + 1} passes"
              + (f", each copy for {(rota.last + 1) / rota.C:.1f} passes in a row and read once (--pool-once)" if rota.once
                 else "" if rota.last < rota.C else f", so {rota.last + 1 - rota.C} of them read a copy again"), flush=True)
    traj, run, ref, t1, start = [], [], None, time.time(), 0
    secs0, counted = 0.0, True                                 # counted: the FLOPs of every step so far are known
    if args.resume and (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location=dev, weights_only=False)
        assert st["steps"] == steps and st["days"] == nday, "--resume: the run's own length and batch"
        assert st.get("bucket", 4) == args.bucket, "--resume: the run's own loss periods"
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        traj, run, ref, start = st["traj"], st["run"], st["ref"], st["step"]
        counted, secs0 = "flops" in st, st.get("seconds", 0.0)
        if counted:
            meter.load(st["flops"])
            seen.update(st["seen"])
        else:                                                  # a state without the count: its steps were not
            run = [x * (252 * NB / SD.PER_YEAR) ** 0.5 for x in run]             # counted, its batches' Sharpe the hours'
            print("the state has no count of its steps' FLOPs: this run's are written as not counted", flush=True)
        gen.manual_seed(args.seed + start)                     # the days of the steps to come: not the first steps' again
        print(f"goes on from step {start} (state.pt)", flush=True)
    early = {args.every // 8, args.every // 4, args.every // 2}
    wins = {}
    if args.save_windows is not None:                          # before the first step: kept beside the state, for --resume
        assert not args.save_windows or A.nb > 1, "--save-windows COPY: with --copies (a block for the copy)"
        if start == 0:
            wins = population("start", {i + 1: c for i, c in enumerate(args.copies)}, True)
            np.savez(out / "windows_start.npz", **wins)
        elif (out / "windows_start.npz").exists():
            wins = dict(np.load(out / "windows_start.npz"))
    meter.on = "train"

    def so_far() -> dict:
        """The run so far: its days, stock-days and decisions read, seconds, and training FLOPs -- flops_own this
        run's steps, flops_init the training of the backbone it started from (0 from scratch), flops their sum."""
        own = meter["train"] if counted else None
        return {"days": step * nday, "stock_days": seen["stock_days"] if counted else None,
                "decisions": seen["decisions"] if counted else None, "seconds": secs0 + time.time() - t1,
                "efq_step": args.efq * min(1.0, step / ramp_end) if ramp_end else args.efq,
                "flops_own": own, "flops_init": fl_init, "flops": FL.total(own, fl_init), "flops_eval": meter["eval"]}

    for step in range(start, steps + 1):
        if (step % args.every == 0 or step == steps or step in early) and not (traj and traj[-1]["step"] == step):
            d, P, tot = evaluate(B, args.efq, ref=ref)
            ref = ref or tot or 1.0                            # sizes are reported over the first step's (from scratch:
                                                               # an untrained backbone's -- no yardstick)
            d["size"] = tot / ref
            dh = evaluate(H, args.efq)[0] if H else None
            traj.append({"step": step, "passes": step * nday / len(td),
                         "batch_sharpe": float(np.mean(run)) if run else None} | so_far() | d | ({"held": dh} if H else {}))
            fl = traj[-1]
            print(f"step {step}/{steps} ({fl['seconds']:.0f}s; training FLOPs so far "
                  + (f"{FL.show(fl['flops'])}" + (f", {FL.show(fl['flops_own'])} of them this run's" if ck else "")
                     if fl["flops"] is not None else "not counted: the state gone on from has no count"
                     if fl["flops_own"] is None else f"{FL.show(fl['flops_own'])} here, the backbone's own training "
                     "not counted") + ")"
                  + (f" batches' Sharpe, on the loss's periods, {np.mean(run):.2f}" if run else "")
                  + f"; the test span: {SD.fmt(d)}  IC of the sizes {d['ic_size']:.4f}, of the score {d['ic_score']:.4f}"
                  + (f"\n    the training years' held-out days: {SD.fmt(dh)}  IC of the sizes {dh['ic_size']:.4f}, of the "
                     f"score {dh['ic_score']:.4f}" if H else ""), flush=True)
            run = []
        if step == steps:
            break
        efq = args.efq * min(1.0, step / ramp_end) if ramp_end else args.efq
        if rota:                                               # --pool: the stream's next days, each pass from its copy
            dsel, blk = rota.step(step)
            rows, pos = A.rows_of(dsel)
            rows = rows + A.rb * blk[pos]
        else:
            rows, pos = A.rows_of(td[torch.randperm(len(td), device=dev, generator=gen)[:nday]])
            if A.nb > 1:                                       # --copies: each of the step's days from one of them
                rows = rows + A.rb * torch.randint(A.nb, (nday,), device=dev, generator=gen)[pos]
        run.append(-gradients(rows, pos, efq, nday) * (252 * NB) ** 0.5)    # annualised by the loss's own periods
        torch.nn.utils.clip_grad_norm_(clipped, 1.0)
        opt.step()
        sched.step()
        tick("optimiser")
        if args.timing and (step + 1) % 10 == 0:
            print("  seconds a step: " + ", ".join(f"{a} {v / 10:.2f}" for a, v in spent.items())
                  + "; most GB allocated up to each mark: " + ", ".join(f"{a} {v:.1f}" for a, v in held.items())
                  + f"; now {torch.cuda.memory_allocated(dev) / 2 ** 30:.1f}", flush=True)
            spent.clear()
        if (step + 1) % 50 == 0:
            print(f"  step {step + 1}: the last 50 batches' Sharpe {np.mean(run[-50:]):.2f}, "
                  f"{(step + 1 - start) / (time.time() - t1):.2f} steps/s, {meter['train']:.3g} training FLOPs"
                  + ("" if counted else " since the state") + ", at most "
                  f"{max([held.get('all', 0.0), *(torch.cuda.max_memory_allocated(g) / 2 ** 30 for g in set(devs))]):.0f} "
                  "GB allocated on a GPU", flush=True)
        if (step + 1) % args.save_every == 0 and step + 1 < steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "traj": traj,
                        "run": run, "ref": ref, "step": step + 1, "steps": steps, "days": nday,
                        "bucket": args.bucket, "seconds": secs0 + time.time() - t1,
                        **({"flops": meter.state(), "seen": seen} if counted else {})}, out / "state.tmp")
            (out / "state.tmp").replace(out / "state.pt")

    dt, _, _ = evaluate(A, args.efq, torch.linspace(0, A.nd - 1, min(250, A.nd), device=dev).long().unique())
    print(f"on its training days: {SD.fmt(dt)}  IC of the sizes {dt['ic_size']:.4f}, of the score {dt['ic_score']:.4f}")
    print(f"{args.out}: {SD.fmt(d)}  IC of the sizes {d['ic_size']:.4f}, of the score {d['ic_score']:.4f}")
    np.save(out / "hours.npy", P)
    if args.save_windows is not None:
        if rota:
            rota.ex.shutdown(wait=True)                        # no copy is being read into a block
        hold = ({s: rota.names[j - 1] for s, j in rota.held.items() if j} if rota
                else {i + 1: c for i, c in enumerate(args.copies)})
        wins |= population(f"s{args.seed}", hold, False)
        np.savez(out / "windows.npz", **wins)
        (out / "windows_start.npz").unlink(missing_ok=True)
        print(f"-> {out / 'windows.npz'}: {len(wins) // 4} populations", flush=True)
    (out / "result.json").write_text(json.dumps({"args": vars(args), "steps": steps, "train_days": len(tr),
                                                 "test": d, "train": dt, "traj": traj, "spent": so_far()}
                                                | ({"held": traj[-1]["held"]} if H else {}), indent=1))
    torch.save({"model": model.state_dict(), "pred_kw": pred_kw, "mu": torch.from_numpy(mu), "W": torch.from_numpy(W),
                "norm": vars(norm), "args": vars(args), "step": steps}, out / "last.pt")
    (out / "state.pt").unlink(missing_ok=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
