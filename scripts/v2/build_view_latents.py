"""A frozen encoder's latent of every 15-minute view of every stock-day, in shifted sets: what the predictor, the
policy heads and the supervised model train on and are graded on.

    uv run scripts/v2/build_view_latents.py --enc ENCODER --aug shift --copies 1 2 3 4 \
                                            --start 2009-01-01 --end 2013-12-31 --workers 6

A SHIFTED SET (--aug shift; set I is --copy I, or one of --copies I J ...): the day's 15-minute windows all moved
later by the same s seconds, s uniform on 1..899 -- one draw a day, a function of (the set's number, the date)
alone and the same for every stock, since the stocks of one window are compared and summed over. View j is the 896
rows before row s + 900 (j + 1): 25 views on a full day (neither the first s seconds nor the last 900 - s are in
one). The reported runs read shifted sets alone: sets 1-38 of a fold's five training years (the world model its
first ten), and set 1 of its test year.

Writes OUT / <encoder>__shift<I> / <date>.npz (OUT = DATA/v2/view_latents):
    h       (N, V, d) float32   the encoder's pooled output of view j (zeros where the ticker has no view), computed
                                in float32: train_wm_latent.py whitens it, and the trailing principal directions
                                are below half precision's rounding
    first   (N,) int32          the ticker's first row less s (floored at 0): view j exists iff first <= 900 j
    r       (N, V) float32      the denoised 15-min abnormal return of the sequence whose TARGET is view j
                                (train_wm_e2e.sup_targets, raw; NaN for j < 3 and wherever that target is undefined)
    stats   (N, V, 4, 2) float32  each view's own normaliser (mean, scale of the price / book-size / volume / count
                                groups): what the normalisation removed
    tickers (N,)
    shift   s
    and the components of the moved windows' round trips (trade_rewards.KEYS, at decision rows s + 900 j): the
    traded return, the quoted half-spreads in and out, the volatilities
Days already written are skipped; --shard i n takes every n-th day (one process per GPU).

--build gpu (what --aug shift does unless --build cpu is named): the windows are built on the GPU
(train_lejepa15.build_views) and a day is read ONCE for all of --copies: a worker opens the day and makes each
set's labels and round-trip components; its rows go to the GPU, which aggregates, fills and normalises every set's
25 windows and encodes them.

Without --aug the windows are on the fixed grid from the open (26 a full day, written to OUT / <encoder>), and
--aug warp redraws every view on a random time-warp: neither is read by the reported runs. --views-only and --roles
serve those and the --norm ctx encoders.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
import train_wm_e2e as T  # noqa: E402
from stable_finance.dataset.datasets.market1t.views import ffill_vwap_cell, normalize_cell  # noqa: E402
from trade_rewards import KEYS as REWARD_KEYS  # noqa: E402
from trade_rewards import components  # noqa: E402
from view_encoders import AGG, OLD_ROWS, ROLES, VIEW, Frames, ViewEncoder  # noqa: E402

from causal_fwm import paths  # noqa: E402

OUT = paths.DATA / "v2" / "view_latents"
VIEWS = paths.DATA / "v2" / "lattice_views"
KEYS = ("market", "info", "stats", "tick", "view", "first", "r", "tickers")


def views_dir(rows: int, info: bool) -> Path:
    return VIEWS / f"rows{rows}{'_info' if info else ''}"


def warped_views(feats, idx, start: int, rows: int, rng, knots: int, strength: float):
    """build_cell_views' views of rows [start, start + rows) of tickers ``idx`` and their normalisers, each view
    aggregated on a random monotone time-warp of its own instead of in equal buckets (strength 0: the same views)."""
    import train_lejepa15 as J                                 # here: it imports the trainer's whole stack

    win = np.asarray(feats[idx, :, start:start + rows])
    v = J.warped_aggregate(win, J.warp_bounds(len(idx), rng, knots, strength, w=rows, n=rows // AGG))
    ffill_vwap_cell(v, J.prior_vwaps(feats, idx, start))
    st = normalize_cell(v, T._NORM_GROUPS)
    np.nan_to_num(v, copy=False, nan=0.0)
    return v, st


def shift_of(copy: int, date, max_shift: int) -> int:
    """--aug shift: the seconds copy ``copy`` moves the windows of ``date`` by (Days.build's draw)."""
    return int(np.random.default_rng([copy, int(str(date).replace("-", ""))]).integers(1, max_shift + 1)) if max_shift else 0


class RawDays(Dataset):
    """--build gpu: a day's rows, and for each copy that has no file of the day what the CPU makes of its moved
    windows -- the label r and the trade rewards, as Days.build's. The windows are the GPU's (gpu_day)."""

    def __init__(self, days, outs: dict, max_shift: int, have: dict | None = None):
        self.days, self.outs, self.max_shift, self.have = days, outs, max_shift, have or {}

    def __len__(self):
        return len(self.days)

    def __getitem__(self, i):
        d = T.open_day(Path(self.days[i]))
        feats = np.asarray(d.features)
        first = np.asarray(d.first_row, np.int32)
        mkt, N, per = T.market_logmid(d.date), d.n_tickers, {}
        for c, out in self.outs.items():
            if (out / f"{d.date}.npz").exists() or str(d.date) in self.have.get(c, ()):
                continue
            s = shift_of(c, d.date, self.max_shift)
            V = (feats.shape[-1] - s) // VIEW
            r = np.full((N, V), np.nan, np.float32)
            for j in range(3, V):
                ctx = np.flatnonzero(first <= s + VIEW * (j - 3))
                if len(ctx):
                    y, rr = T.sup_targets(feats, ctx, s + VIEW * j, 3, mkt, raw=True)
                    r[ctx, j] = np.where(np.isfinite(y), rr, np.nan)
            comp = components(feats[:, T.BID], feats[:, T.ASK], np.broadcast_to(s + VIEW * np.arange(1, V), (N, V - 1)), mkt)
            per[c] = {"s": s, "r": r,
                      "rewards": {k: np.concatenate([np.full((N, 1), np.nan, np.float32), comp[k]], 1) for k in REWARD_KEYS}}
        # the rows in shared memory, copied here and now: a worker's day buffer is reused for its next day, and the
        # loader pickles a result in a thread of its own
        rows = torch.from_numpy(np.ascontiguousarray(feats, np.float32)).share_memory_() if per else None
        return {"feats": rows, "first": first, "tickers": np.asarray(d.tickers).astype(str), "date": str(d.date),
                "open_tod": int(d.open_tod), "copies": per}


def as_is(x):
    """The loader's collate for RawDays: a day as its worker made it. The default turns every array into a tensor in
    shared memory, a file descriptor each -- with 31 copies of a day some 300 a day, and the loader dies of the limit
    on open files ("received 0 items of ancdata"). So the arrays are pickled and the day's rows alone are shared."""
    return x


@torch.no_grad()
def gpu_day(b: dict, enc, dev: str = "cuda"):
    """A RawDays day -> for each of its copies the file's arrays (h, first, r, stats, tickers, rewards, shift):
    Days.build and the loop's ``embed`` for a moved day, the windows built on ``dev``. Yields (copy, arrays, views)."""
    import train_lejepa15 as L15
    G = b["feats"].to(dev)                                          # (N, 9, the day's seconds) float32
    N, R = G.shape[0], G.shape[-1]
    first, rows = b["first"], enc.rows
    vw = G[:, L15.VWAP]                                             # prior_vwaps: the last traded VWAP before a row
    ok = torch.isfinite(vw) & (G[:, L15.CNT] > 0)
    last = torch.where(ok, torch.arange(R, device=dev), -1).cummax(1).values
    bounds = torch.arange(0, rows + 1, AGG, device=dev)
    for c, pc in b["copies"].items():
        s = pc["s"]
        V = (R - s) // VIEW
        M, I, S, tick, view = [], [], [], [], []
        for j in range(V):
            idx = np.flatnonzero(first <= s + VIEW * j)
            if not len(idx):
                continue
            end = s + VIEW * (j + 1)
            ii = torch.from_numpy(idx).to(dev)
            prior = torch.full((len(idx),), torch.nan, dtype=torch.float64, device=dev)
            if end - rows > 0:
                li = last[ii, end - rows - 1]
                prior = torch.where(li >= 0, vw[ii, li.clamp(min=0)].double(), prior)
            m, st = L15.build_views(G[ii, :, end - rows:end], prior, bounds.expand(1, len(idx), -1), stats=True)
            st = st[0].cpu().numpy()
            tok = T._info_token(st, b["open_tod"] + end - rows, AGG, rows // AGG)
            M.append(m[0]), I.append(tok if enc.info else np.zeros_like(tok))
            S.append(st.astype(np.float32)), tick.append(idx), view.append(np.full(len(idx), j))
        tick, view, S = np.concatenate(tick), np.concatenate(view), np.concatenate(S)
        h = np.zeros((N, V, enc.d), np.float32)
        h[tick, view] = enc.embed(torch.cat(M), np.concatenate(I), dev=dev, bs=2048)
        stats = np.zeros((N, V) + S.shape[1:], np.float32)
        stats[tick, view] = S
        yield c, {"h": h, "first": np.maximum(first - s, 0), "r": pc["r"], "stats": stats, "tickers": b["tickers"],
                  **pc["rewards"], "shift": s}, len(tick)


class Days(Dataset):
    """A day's lattice views: read from --views-only's file when there is one, built from the day store otherwise;
    ``write``: build them and write that file (nothing comes back but the date)."""

    def __init__(self, days, rows: int, info: bool, write: bool = False, aug=None, copy: int = 0, knots: int = 8,
                 strength: float = 0.75, max_shift: int = VIEW - 1):
        self.days, self.rows, self.info, self.write = days, rows, info, write
        self.dir = views_dir(rows, info)
        self.aug, self.copy, self.knots, self.strength, self.max_shift = aug, copy, knots, strength, max_shift

    def __len__(self):
        return len(self.days)

    def __getitem__(self, i):
        f = self.dir / f"{Path(self.days[i]).name}.npz"
        if not self.write and not self.aug and f.exists():
            with np.load(f) as c:
                b = {k: c[k] for k in KEYS}
            return {**b, "market": torch.from_numpy(b["market"]), "info": torch.from_numpy(b["info"]),
                    "date": f.stem, "V": b["r"].shape[1]}
        b = self.build(i)
        if not self.write:
            return b
        tmp = f.with_name(f".{f.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **{k: np.asarray(b[k]) for k in KEYS})
        tmp.rename(f)
        return f.stem, len(b["tick"])

    def build(self, i):
        d = T.open_day(Path(self.days[i]))
        feats = np.asarray(d.features)
        first = np.asarray(d.first_row, np.int32)
        # --aug: the day's own draws, a function of (--copy, the date) alone; s: the seconds its windows are moved by
        rng = np.random.default_rng([self.copy, int(str(d.date).replace("-", ""))]) if self.aug else None
        s = int(rng.integers(1, self.max_shift + 1)) if self.aug == "shift" and self.max_shift else 0
        N, V = d.n_tickers, (feats.shape[-1] - s) // VIEW
        mkt = T.market_logmid(d.date)
        M, I, S, tick, view = [], [], [], [], []
        r = np.full((N, V), np.nan, np.float32)
        for j in range(V):
            idx = np.flatnonzero(first <= s + VIEW * j)
            if not len(idx):
                continue
            end = s + VIEW * (j + 1)
            if self.aug == "warp":
                m, st = warped_views(feats, idx, end - self.rows, self.rows, rng, self.knots, self.strength)
            else:
                draw = T.CellDraw(anchor_tod=d.open_tod + end - 1, aggregation=AGG, window=self.rows,
                                  start_row=end - self.rows)
                m, st = T.build_cell_views(feats, idx, draw, groups=T._NORM_GROUPS)
            tok = T._info_token(st, d.open_tod + end - self.rows, AGG, self.rows // AGG)
            M.append(m.astype(np.float16)), I.append(tok if self.info else np.zeros_like(tok))
            S.append(st.astype(np.float32)), tick.append(idx), view.append(np.full(len(idx), j))
            if j >= 3:
                ctx = np.flatnonzero(first <= s + VIEW * (j - 3))
                if len(ctx):
                    y, rr = T.sup_targets(feats, ctx, s + VIEW * j, 3, mkt, raw=True)
                    r[ctx, j] = np.where(np.isfinite(y), rr, np.nan)
        more = {}
        if self.aug == "shift":                                # the moved windows' round trips
            c = components(feats[:, T.BID], feats[:, T.ASK], np.broadcast_to(s + VIEW * np.arange(1, V), (N, V - 1)), mkt)
            more = {"rewards": {k: np.concatenate([np.full((N, 1), np.nan, np.float32), c[k]], 1) for k in REWARD_KEYS},
                    "shift": s}
            first = np.maximum(first - s, 0)
        return {"market": torch.from_numpy(np.concatenate(M)), "info": torch.from_numpy(np.concatenate(I)),
                "stats": np.concatenate(S), "tick": np.concatenate(tick), "view": np.concatenate(view), "first": first,
                "r": r, "tickers": np.asarray(d.tickers).astype(str), "date": str(d.date), "V": V, **more}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", default=None, help="a train_lejepa15.py checkpoint, or that run's name")
    ap.add_argument("--views-only", action="store_true", help="build the days' views and write them; no encoder, no GPU")
    ap.add_argument("--need-views", action="store_true",
                    help="stop unless every day's views are on disk (a GPU job that must not build them)")
    ap.add_argument("--rows", type=int, default=OLD_ROWS, help="--views-only: rows of a view (a lejepa15 encoder reads 896)")
    ap.add_argument("--info", action="store_true", help="--views-only: with the information token")
    ap.add_argument("--start", default="2009-01-01")
    ap.add_argument("--end", default="2014-12-31", help="the last day (a fold: the end of its test year)")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--roles", type=int, default=ROLES, help="an encoder of views in their contexts' frames: the "
                    "roles to embed each view in (1: today's alone)")
    ap.add_argument("--aug", choices=["warp", "shift"], default=None, help="an augmented copy of the cache (the "
                    "module's docstring), written to <encoder>__<aug><copy>")
    ap.add_argument("--copy", type=int, default=1, help="--aug: which copy (its draws' seed)")
    ap.add_argument("--copies", type=int, nargs="+", default=[], help="--build gpu: the copies to make of each day "
                    "as it is read (instead of --copy)")
    ap.add_argument("--have", default=None, help="--build gpu: a second directory of sets (<enc>__shift<i>/<date>.npz), "
                    "listed once at the start; a day of a copy that is there is not made again")
    ap.add_argument("--build", choices=["cpu", "gpu"], default=None, help="--aug shift: where the windows are built "
                    "-- gpu (its default), the encoder's GPU, a day read once for all of --copies (a "
                    "worker's day: opening it, the labels and the rewards); cpu, the loader's workers (everything "
                    "that is not --aug shift)")
    ap.add_argument("--warp-knots", type=int, default=8, help="--aug warp: segments of a warp (the encoder's training: 8)")
    ap.add_argument("--warp-strength", type=float, default=0.75, help="--aug warp: how far a knot moves, as a share of "
                    "the segment (the encoder's training: 0.75; 0: the cache's own views)")
    ap.add_argument("--max-shift", type=int, default=VIEW - 1, help="--aug shift: the largest move in seconds (0: none, "
                    "the cache's own windows -- a check)")
    args = ap.parse_args()
    if args.build is None:
        args.build = "gpu" if args.aug == "shift" and args.max_shift else "cpu"
    assert not (args.aug and args.views_only), "--aug: with an encoder"
    if args.views_only:
        out = views_dir(args.rows, args.info)
        out.mkdir(parents=True, exist_ok=True)
        days = [str(d) for d in T.discover_days(T.COMMON5, args.start, args.end)][args.shard[0]::args.shard[1]]
        days = [d for d in days if not (out / f"{Path(d).name}.npz").exists()]
        print(f"{len(days)} days' views to write to {out}; {args.rows} rows, info {args.info}", flush=True)
        dl = DataLoader(Days(days, args.rows, args.info, write=True), batch_size=None, shuffle=False,
                        num_workers=args.workers)
        t0, n = time.time(), 0
        for k, (date, m) in enumerate(dl):
            n += m
            if k % 50 == 0:
                print(f"  {date}: day {k + 1}/{len(days)}, {n:,} views, {n / (time.time() - t0):,.0f} views/s",
                      flush=True)
        print(f"done: {n:,} views in {time.time() - t0:.0f}s", flush=True)
        return
    assert args.enc, "--enc or --views-only"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False    # float32 proper: see embed
    enc = ViewEncoder(args.enc)
    assert not args.aug or enc.norm != "ctx", "--aug: an encoder of views normalised by themselves"
    if args.build == "gpu":
        assert args.aug == "shift" and args.max_shift, "--build gpu: for --aug shift"
        outs = {c: OUT / f"{enc.name}__shift{c}" for c in (args.copies or [args.copy])}
        for o in outs.values():
            o.mkdir(parents=True, exist_ok=True)
        days = [str(d) for d in T.discover_days(T.COMMON5, args.start, args.end)][args.shard[0]::args.shard[1]]
        have = {}
        if args.have:
            for c, o in outs.items():
                there = Path(args.have) / o.name
                have[c] = frozenset(f[:-4] for f in os.listdir(there) if f[0] == "2" and f.endswith(".npz")) if there.is_dir() else frozenset()
            print(f"already in {args.have}: " + " ".join(f"{c}:{len(v)}" for c, v in have.items()), flush=True)
        days = [d for d in days if not all((o / f"{Path(d).name}.npz").exists() or Path(d).name in have.get(c, ())
                                           for c, o in outs.items())]
        if args.max_days:
            days = days[:args.max_days]
        print(f"{enc.name}: shifted copies {' '.join(map(str, outs))} (each day's windows moved by 1..{args.max_shift} "
              f"seconds), the windows built on the GPU: {len(days)} days to read, each once", flush=True)
        dl = DataLoader(RawDays(days, outs, args.max_shift, have), batch_size=None, shuffle=False, num_workers=args.workers,
                        prefetch_factor=1 if args.workers else None, collate_fn=as_is)
        t0, n, files, tg = time.time(), 0, 0, 0.0
        for k, b in enumerate(dl):
            t = time.time()
            for c, arrays, views in gpu_day(b, enc) if b["copies"] else ():
                tmp = outs[c] / f".{b['date']}.tmp.npz"
                np.savez(tmp, **arrays)
                tmp.rename(outs[c] / f"{b['date']}.npz")
                n, files = n + views, files + 1
            tg += time.time() - t
            if k % 10 == 0:
                e = time.time() - t0
                print(f"  {b['date']}: day {k + 1}/{len(days)}, {files} files, {n:,} views, {n / e:,.0f} views/s "
                      f"({e / (k + 1):.1f} s a day, {tg / (k + 1):.1f} of them the GPU and the writes)", flush=True)
        print(f"done: {n:,} views, {files} files in {time.time() - t0:.0f}s", flush=True)
        return
    out = OUT / (f"{enc.name}__{args.aug}{args.copy}" if args.aug else enc.name)
    out.mkdir(parents=True, exist_ok=True)
    days = [str(d) for d in T.discover_days(T.COMMON5, args.start, args.end)][args.shard[0]::args.shard[1]]
    frames, roles = (Frames(), args.roles) if enc.norm == "ctx" else (None, 1)
    if roles > 1:
        (out / "roles").mkdir(exist_ok=True)
    days = [d for d in days if not (out / f"{Path(d).name}.npz").exists()
            or (roles > 1 and not (out / "roles" / f"{Path(d).name}.npz").exists())]
    if args.max_days:
        days = days[:args.max_days]
    if frames is not None:
        print(f"views in their contexts' frames ({frames.root}), {roles} role(s): today's in <date>.npz"
              + (", the day before's and two days before's (h1, h2) in roles/<date>.npz" if roles > 1 else ""),
              flush=True)
    have = 0 if args.aug else sum((views_dir(enc.rows, enc.info) / f"{Path(d).name}.npz").exists() for d in days)
    if args.aug:
        print(f"an augmented copy, --aug {args.aug} --copy {args.copy}: " + (
            f"every view on a time-warp of its own ({args.warp_knots} segments, strength {args.warp_strength:g})"
            if args.aug == "warp" else f"each day's windows moved by 1..{args.max_shift} seconds"), flush=True)
    print(f"{enc.name}: {len(days)} days to write to {out}; views of {enc.rows} rows, info {enc.info}; {have} days' "
          f"views are on disk, the rest built here", flush=True)
    assert have == len(days) or not args.need_views, f"--need-views: {len(days) - have} days have no views on disk"
    dl = DataLoader(Days(days, enc.rows, enc.info, aug=args.aug, copy=args.copy, knots=args.warp_knots,
                         strength=args.warp_strength, max_shift=args.max_shift), batch_size=None, shuffle=False,
                    num_workers=args.workers, prefetch_factor=2 if args.workers else None)
    t0, n = time.time(), 0
    for k, b in enumerate(dl):
        N, V = len(b["tickers"]), b["V"]
        F = None if frames is None else frames.roles(b["date"], b["tickers"])[:, np.asarray(b["tick"])]   # (ROLES, n, G, 3)

        def embed(o, b=b, F=F, N=N, V=V):
            """The day's (N, V, d): the views' latents in role ``o``'s frame, zeros where there is no view."""
            h = np.zeros((N, V, enc.d), np.float32)
            h[b["tick"], b["view"]] = enc.embed(b["market"], b["info"], bs=2048,
                                                frame=None if F is None else (np.asarray(b["stats"]), F[o]))
            return h

        if not (out / f"{b['date']}.npz").exists():
            stats = np.zeros((N, V) + b["stats"].shape[1:], np.float32)
            stats[b["tick"], b["view"]] = b["stats"]
            tmp = out / f".{b['date']}.tmp.npz"
            np.savez(tmp, h=embed(0), first=b["first"], r=b["r"], stats=stats, tickers=b["tickers"],
                     **b.get("rewards", {}), **({"shift": b["shift"]} if "shift" in b else {}))
            tmp.rename(out / f"{b['date']}.npz")
        if roles > 1 and not (out / "roles" / f"{b['date']}.npz").exists():
            tmp = out / "roles" / f".{b['date']}.tmp.npz"
            np.savez(tmp, tickers=b["tickers"], **{f"h{o}": embed(o) for o in range(1, roles)})
            tmp.rename(out / "roles" / f"{b['date']}.npz")
        n += len(b["tick"])
        if k % 20 == 0:
            print(f"  {b['date']}: day {k + 1}/{len(days)}, {n:,} views, {n / (time.time() - t0):,.0f} views/s", flush=True)
    print(f"done: {n:,} views in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
