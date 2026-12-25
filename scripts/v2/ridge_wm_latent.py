"""The return read off a train_wm_latent.py predictor's forecast by a ridge fitted on EVERY labelled training sequence.

probe_return_store.py fits its ridge (row ``zh``) on the sequences it samples from the training years -- 200 days x 2
anchors x <= 1,500 tickers, under 1% of the 69M labelled sequences of 2009-17. Here the predictor runs over the whole
cache of its frozen encoder (build_view_latents.py) and the same ridge -- features standardised and clipped at +-10,
the cell mean taken out, the target the within-cell normal score of the return, a cell = (day, target view) -- is
fitted from the per-day Gram matrices of nested random subsets of the training days (--fracs), the penalty chosen by
5-fold cross-validation over the subset's days. So the IC is a curve in the number of sequences the ridge saw.

--feats: what the ridge reads. ``zh`` the forecast (64 principal coordinates); ``ctx+zh`` the three views before the
target and the forecast (256); ``hid`` the predictor's hidden state at the forecasting position, after its last
LayerNorm, of which the forecast is a function (384); ``hidpc`` that hidden state's first --pcs principal coordinates
(64: as many numbers as the forecast, so that a decoder reads it at the forecast's cost and memory; the directions
are those of the hidden states at the labelled sequences of the run's own cache's training days, found in one more
pass before the fit and kept in the ridge's file, which is then ridge_<ckpt>_hidpc<pcs>.npz). For a --sup run (the
return model: the same transformer with a linear head on its 64 outputs) ``zh`` is the embedding its head reads and
``hid`` / ``hidpc`` the layer before it. --precision full (the default with ``hid`` / ``hidpc``;
--precision half: bfloat16, names without the f): the predictor's pass in float32, not bfloat16, and the file names end in f
(ridge_<ckpt>_hidpc<pcs>f.npz). The hidden state's later principal coordinates are small next to
bfloat16's rounding of the pass (the 2015 fold's return model: after the policy head's standardisation the later
coordinates of a half-precision and a float32 pass correlate 0.7-0.8; a predictor's forecast, 1.0000), so the
Frozen Return's policy heads read the float32 ones. ``last`` the last view before the target (its whitened latent,
64: the encoder alone, no predictor); ``diff`` the forecast minus that view -- the predicted change (64); ``last+zh``
the two side by side (128), of which ``zh``, ``last`` and ``diff`` are each a special case.

    ridge_wm_latent.py --run NAME [--ckpt last.pt]         # on the machine that holds the cache (one GPU)
        every fraction's IC on all labelled sequences of the validation years (mean within-cell Spearman, se over days;
        a --sup run: also its head's score as it is), and DATA/v2/wm_latent/NAME/ridge_<ckpt>[_<feats>].npz (mu, sd,
        coef, and each validation day's IC: runs are paired by day)
    ridge_wm_latent.py --run NAME [--ckpt last.pt] --eval 2020-01-01 2024-12-31
        the ridges of the first form (and the head) as they are, on every labelled sequence of the cache's days in
        that span -- the test years, once build_view_latents.py has written them: the same IC as the validation
        years'. Writes ridge_<ckpt>[_<feats>]_<years>.npz (each day's IC).
    ridge_wm_latent.py --run NAME [--ckpt last.pt] --apply PROBE.npz
        those ridges applied to the forecasts probe_return_store.py cached (--cache) for the same checkpoint:
        validation- and test-year IC on the store probe's cells, next to its own ridge

AUGMENTED COPIES (a predictor trained with --copies; build_view_latents.py --aug). --copies NAME ...: the ridge is
fitted on the training days of the run's cache AND of these copies of it -- a day's Gram matrix is the sum over them,
so a fraction of the days and a fold of the penalty's cross-validation hold a day with all its copies. --eval ...
--cache NAME: the days scored (and dumped) are that copy's, the files ridge_<ckpt>__<NAME>_<years>.npz and
pred_ridge_<ckpt>__<NAME>_<years>.npz (train_sharpe_decoder.py --copies trains on them). A run whose own cache is a
copy (<encoder>__shift1) is read from it throughout: its validation and test days are shifted windows.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Days differ in size, so without this the allocator's cache grows to ~30 GB a run (6 GB with it): several runs
# share a GPU (the forecasts on the shifted sets). Must be set before torch starts CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import flops as FL  # noqa: E402
import probe_return_store as PR  # noqa: E402
import train_wm_latent as L  # noqa: E402

T, VMAX, SEQ = L.T, L.VMAX, L.SEQ
ALPHAS = np.logspace(0, 8, 17)


def normal_score(y):
    """The normal score of y (n,) within its cell (float64, on the GPU)."""
    rank = torch.empty_like(y, dtype=torch.float64)
    rank[torch.argsort(y)] = torch.arange(1, len(y) + 1, device=y.device, dtype=torch.float64)
    return torch.special.ndtri((rank - 0.5) / len(y))


def spearman(p, y) -> float:
    a, b = torch.argsort(torch.argsort(p)).double(), torch.argsort(torch.argsort(y)).double()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))


def solve(G, b, alpha):
    return np.linalg.solve(G + alpha * np.eye(len(G)), b)


def fit(G, b, ss, days):
    """Ridge on the days ``days`` from their Gram matrices: the penalty with the lowest squared error over 5 folds of
    the days, then the coefficients on all of them."""
    fold = np.arange(len(days)) % 5
    err = np.zeros(len(ALPHAS))
    for f in range(5):
        tr, te = days[fold != f], days[fold == f]
        if not len(tr) or not len(te):
            continue
        Gt, bt, Ge, be = G[tr].sum(0), b[tr].sum(0), G[te].sum(0), b[te].sum(0)
        for i, a in enumerate(ALPHAS):
            w = solve(Gt, bt, a)
            err[i] += ss[te].sum() - 2 * w @ be + w @ Ge @ w
    a = ALPHAS[int(np.argmin(err))]
    return solve(G[days].sum(0), b[days].sum(0), a), a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a train_wm_latent.py run (DATA/v2/wm_latent/<run>)")
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
                    help="fractions of the training days the ridge is fitted on (nested random subsets)")
    ap.add_argument("--feats", choices=["zh", "ctx+zh", "hid", "hidpc", "last", "diff", "last+zh"], default="zh")
    ap.add_argument("--pcs", type=int, default=64, help="--feats hidpc: how many principal coordinates")
    ap.add_argument("--precision", choices=["half", "full"], default=None, help="the predictor's pass: bfloat16 "
                    "autocast, or float32 (--feats hid / hidpc; the names end in f; half as many views at once). "
                    "Default: full with --feats hid / hidpc (the Frozen Return's reported features), else half")
    ap.add_argument("--apply", default=None, help="a probe_return_store.py --cache npz of the same checkpoint")
    ap.add_argument("--index", type=int, default=0, help="--apply: the checkpoint's position in that probe's --ckpt")
    ap.add_argument("--eval", nargs=2, default=None, metavar=("FIRST", "LAST"),
                    help="score the saved ridges on the cache's days in this span (no fit)")
    ap.add_argument("--dump", action="store_true", help="--eval: also write the full-sample ridge's forecast of every "
                    "sequence scored (pred_<ridge>_<years>.npz: per day, the stock's row in the cache, the target "
                    "view, the forecast; pred_<ridge>_<years>_x.npy: what the ridge read, float16) -- what "
                    "train_sharpe_decoder.py reads")
    ap.add_argument("--copies", nargs="*", default=[], metavar="NAME", help="the fit: on these augmented copies of "
                    "the cache's training days too (the module's docstring)")
    ap.add_argument("--cache", nargs="+", default=[None], metavar="NAME", help="--eval: score (and --dump) the days "
                    "of this augmented copy of the cache instead of the cache's own; several names: one after "
                    "another, the predictor loaded once")
    ap.add_argument("--no-ic", action="store_true", help="--eval --dump: the forecasts alone -- no IC (a set's "
                    "Spearman correlations take longer than its forecasts) and no ridge_<...>.npz of it")
    ap.add_argument("--views", type=int, default=400_000, help="views the predictor reads at once (GPU memory)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    FL.cap_gpu()
    assert args.cache == [None] or args.eval, "--cache: with --eval"
    assert not args.no_ic or (args.eval and args.dump), "--no-ic: with --eval --dump"
    assert not args.copies or not (args.eval or args.apply), "--copies: the fit"
    path = L.OUT / args.run / args.ckpt
    assert args.feats != "hidpc" or not args.apply, "--feats hidpc: not with --apply"
    if args.precision is None:                                  # the reported setting of each feature
        args.precision = "full" if args.feats in ("hid", "hidpc") and not args.apply else "half"
    full = args.precision == "full"
    assert not full or (args.feats in ("hid", "hidpc") and not args.apply), "--precision full: with --feats hid / hidpc"
    out = path.with_name(f"ridge_{path.stem}" + ("" if args.feats == "zh" else f"_{args.feats}")
                         + (str(args.pcs) if args.feats == "hidpc" else "") + ("f" if full else "") + ".npz")

    if args.apply:
        f, c = np.load(out), np.load(args.apply, allow_pickle=True)
        r, cell, part, zh = c["r"].astype(np.float64), c["cell"], c["part"], c[f"{args.index}|zh"]
        if args.feats == "ctx+zh":
            zh = np.concatenate([c[f"{args.index}|z_ctx"], zh], 1)
        elif args.feats == "hid":
            zh = c[f"{args.index}|hid"]
        code, day = np.unique(cell, return_inverse=True)[1], cell // 100
        x = np.clip((zh.astype(np.float64) - f["mu"]) / f["sd"], -10, 10)
        print(f"{c['names'][args.index]}: {args.feats} read by a ridge, on the store probe's cells (val / test IC)")
        own = PR.ridge_probe(zh, PR.cell_scores(r, code), code, part == 0)
        rows = [(f"the probe's own {int((part == 0).sum()):,}", own)] + [
            (f"{fr:g} of the training days, {int(n):,}", x @ w) for fr, n, w in zip(f["fracs"], f["n"], f["coef"])]
        if f"{args.index}|head" in c.files:
            rows.append(("the head's score", c[f"{args.index}|head"].astype(np.float64)))
        for nm, p in rows:
            v = [PR.ic(p[part == q], r[part == q], cell[part == q], day[part == q]) for q in (1, 2)]
            nm = nm if "head" in nm else f"ridge fitted on {nm} sequences"
            print(f"  {nm:70s} " + " / ".join(f"{m:.4f} (t {m / se:.1f})" for m, se in v), flush=True)
        return

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = not full          # --precision full: no TF32 either
    torch.set_grad_enabled(False)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    whole, back = a.get("ctx") == "day", a.get("days_back", 0)
    pred = T.Predictor(**ck["pred_kw"]).to(dev).eval()
    pred.load_state_dict(ck["pred"])
    meter = FL.Meter("forward").watch(pred)                  # the FLOPs of its forward passes here (flops.py)
    kd = ck["pred_kw"]["d"]              # the latent's coordinates in the cache's rows (a --stats predictor: 8 more)
    head = None
    if ck.get("head"):
        head = torch.nn.Linear(ck["pred_kw"]["d"], 1).to(dev)
        head.load_state_dict(ck["head"])
    base = ck["enc_name"].split("__")[0]                         # the run's cache may itself be a copy of base's

    def cache_files(c):
        g = sorted((L.CACHE / (f"{base}__{c}" if c else ck["enc_name"])).glob("2*.npz"))
        assert g, "no days in the cache" + (f" {base}__{c}" if c else "")
        return g
    files = cache = cache_files(args.cache[0])
    tr = [f for f in files if a["start_date"] <= f.stem <= a["split_dates"][0]]
    va = [f for f in files if a["split_dates"][0] < f.stem <= a["split_dates"][1]]
    ev = [f for f in files if args.eval[0] <= f.stem <= args.eval[1]] if args.eval else []
    t0 = time.time()
    print(f"{args.run} step {ck['step']} ({ck['enc_name']}" + (", whole-day context" if whole else "")
          + (f" and the {back} trading days before" if back else "")
          + (", supervised" if head else "") + f"): {len(tr)} training days, {len(va)} validation days"
          + (f", {len(ev)} days to score" if args.eval else "") + (f" of the copy {args.cache[0]}" if args.cache[0] else "")
          + (f"; fitted on the copies {' '.join(args.copies)} too" if args.copies else ""), flush=True)

    hid, proj = [], []                                           # proj: hidpc's (mean, directions) once known
    if args.feats in ("hid", "hidpc"):
        pred.norm.register_forward_hook(lambda m, i, o: hid.append(o))

    def days_of(files, cache=cache):
        """Per day of ``files``, for every labelled sequence: what the ridge reads (n, k) and the predictor's output
        (n, 64), float32, the return (n,) and the target view (n,) -- a cell is a target view of the day. A
        --days-back run: the days before ``files`` that it reads are loaded with them, as context only. ``cache``:
        every day of the cache ``files`` are of (a copy's own days: its context days are its own)."""
        extra = L.context_files(files, cache, back)
        z, r, _, day, k0, nv, zb = L.load_days(files, ck["mu"].numpy(), ck["W"].numpy(), dev, extra, ck.get("stats"),
                                               bool(ck.get("roles")))
        prev = L.prev_rows([*files, *extra], cache, dev) if back else None
        cnt = torch.bincount(day.long(), minlength=len(files)).tolist()[:len(files)]
        bs = min(4096, args.views // (2 if full else 1) // (VMAX * (back + 1)))  # stock-days at once
        o = 0
        for n in cnt:
            row, j = torch.nonzero(torch.isfinite(r[o:o + n]), as_tuple=True)                # row-major: rows ascending
            row = row + o
            if not len(row):
                o += n
                yield None
                continue
            ctx = (j - SEQ + 1)[:, None] + torch.arange(SEQ - 1, device=dev)
            zh, h = [], []
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not full):
                if whole:
                    for s in range(o, o + n, bs):
                        out = L.run_days(pred, z, k0, nv, prev, torch.arange(s, min(s + bs, o + n), device=dev), back,
                                         zb=zb)
                        m = (row >= s) & (row < s + bs)
                        at = row[m] - s, (j - 1 - k0[row])[m]
                        zh.append(out[at].float())
                        h += [hid.pop()[at].float()] if hid else []
                else:
                    for s in range(0, len(row), 32768):
                        zh.append(pred(z[row[s:s + 32768, None], ctx[s:s + 32768]].float())[:, -1].float())
                        h += [hid.pop()[:, -1].float()] if hid else []
            zh = torch.cat(zh)
            zl = z[row, j - 1, :kd].float() if args.feats in ("last", "diff", "last+zh") else None   # the last view read
            x = (zh if args.feats == "zh" else torch.cat(h) if args.feats in ("hid", "hidpc") else zl if args.feats == "last"
                 else zh - zl if args.feats == "diff" else torch.cat([zl, zh], 1) if args.feats == "last+zh"
                 else torch.cat([z[row[:, None], ctx, :kd].float().flatten(1), zh], 1))
            if proj:
                x = (x - proj[0]) @ proj[1]
            o += n
            yield x, zh, r[row, j].double(), j, row - (o - n)
        del z, r

    def cells(j):
        return [g for g in (torch.nonzero(j == v, as_tuple=True)[0] for v in torch.unique(j)) if len(g) >= 5]

    dumped = []                                                  # --dump: (day, rows, views, forecasts) per day scored

    def score(files, mu, sd, Wf, chunk: int, cache=cache):
        """Each day's IC (the mean within-cell Spearman over its cells) of every ridge (mu, sd; Wf (k, ridges)) and,
        last, of the head's score if there is one, on all its labelled sequences; ``chunk`` days on the GPU at once."""
        ics, stems = [], []
        dumped.clear()
        for s in range(0, len(files), chunk):
            mark = meter["forward"]
            for f, d in zip(files[s:s + chunk], days_of(files[s:s + chunk], cache)):
                fl, mark = meter["forward"] - mark, meter["forward"]      # the predictor's passes over this day
                if d is None:
                    continue
                x, zh, y, j, rr = d
                p = ((x.double() - mu) / sd).clamp(-10, 10) @ Wf
                if args.dump:
                    dumped.append((f.stem, rr.short().cpu().numpy(), j.to(torch.int8).cpu().numpy(),
                                   p[:, Wf.shape[1] - 1].float().cpu().numpy(), x.half().cpu().numpy(), fl))
                if head is not None:
                    p = torch.cat([p, head(zh).double()], 1)
                gs = [] if args.no_ic else cells(j)
                if gs:
                    ics.append(np.mean([[spearman(p[g, c], y[g]) for c in range(p.shape[1])] for g in gs], 0))
                    stems.append(f.stem)
        return np.array(ics), np.array(stems)

    if args.feats == "hidpc" and args.eval:
        f = np.load(out)
        proj[:] = [torch.from_numpy(f[a]).to(dev).float() for a in ("pc_mean", "pc")]
    elif args.feats == "hidpc":                                  # the directions: one pass over the cache's training days
        n, s1, s2 = 0, 0.0, 0.0
        for d in days_of(tr):
            if d is not None:
                x = d[0].double()
                n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + x.T @ x
        m = s1 / n
        lam, V = torch.linalg.eigh(s2 / n - torch.outer(m, m))   # ascending
        proj[:] = [m.float(), V[:, -args.pcs:].flip(1).float()]
        print(f"  hidpc: the first {args.pcs} principal directions of the hidden state ({len(m)}) hold "
              f"{float(lam[-args.pcs:].sum() / lam.sum()):.1%} of its variance over {n:,} labelled training sequences "
              f"(the first 4: {float(lam[-4:].sum() / lam.sum()):.1%}); {time.time() - t0:.0f}s", flush=True)

    if args.eval:
        f = np.load(out)
        mu_, sd_ = (torch.from_numpy(f[a]).to(dev) for a in ("mu", "sd"))
        Wf_ = torch.from_numpy(f["coef"].T.copy()).to(dev)
        for c in args.cache:                                     # the cache's own days, or a copy's after another's
            t1 = time.time()
            cal = cache if c == args.cache[0] else cache_files(c)
            evc = ev if c == args.cache[0] else [x for x in cal if args.eval[0] <= x.stem <= args.eval[1]]
            ics, stems = score(evc, mu_, sd_, Wf_, 250, cal)
            to = out.with_name(f"{out.stem}" + (f"__{c}" if c else "") + f"_{args.eval[0][:4]}-{args.eval[1][:4]}.npz")
            if not args.no_ic:
                m, se = ics.mean(0), ics.std(0, ddof=1) / np.sqrt(len(ics))
                print(f"  {args.eval[0]} to {args.eval[1]}, every labelled sequence of {len(ics)} days ({args.feats}):")
                for i, (fr, n_seq) in enumerate(zip(f["fracs"], f["n"])):
                    print(f"    ridge on {fr:g} of the training days ({int(n_seq):,} sequences): IC {m[i]:.4f} "
                          f"(se {se[i]:.4f}, t {m[i] / se[i]:.1f})", flush=True)
                if head is not None:
                    print(f"    the head's score: IC {m[-1]:.4f} (se {se[-1]:.4f}, t {m[-1] / se[-1]:.1f})", flush=True)
                np.savez(to, fracs=f["fracs"], ic=m, se=se, day_ic=ics, days=stems, step=ck["step"])
            if args.dump:
                tmp = to.with_name(f"tmp_pred_{to.name}")        # whole or not there: a decoder waits for the .npz
                np.save(to.with_name(f"pred_{to.stem}_x.npy"), np.concatenate([d[4] for d in dumped]))
                np.savez(tmp, day=np.array([d[0] for d in dumped]),
                         n=np.array([len(d[1]) for d in dumped]), flops=np.array([d[5] for d in dumped]),
                         **{k: np.concatenate([d[i] for d in dumped]) for i, k in enumerate(("row", "view", "p"), 1)})
                tmp.rename(to.with_name(f"pred_{to.name}"))
            print(f"  wrote {'the forecasts of ' if args.no_ic else ''}{to}; {time.time() - t1:.0f}s "
                  f"({time.time() - t0:.0f}s in all)", flush=True)
        return

    # pass 1: the features' mean and sd over the training sequences, and each day's forecasts kept on the CPU
    # (--copies: the cache's days, then each copy's -- entry i of keep is day i % len(tr))
    n, s1, s2, keep = 0, 0.0, 0.0, []
    srcs = [(tr, cache)]
    for c in args.copies:
        cal = sorted((L.CACHE / f"{base}__{c}").glob("2*.npz"))
        assert L.CACHE / f"{base}__{c}" != tr[0].parent, f"--copies {c}: the run's own cache"
        have = {f.name: f for f in cal}
        miss = [f.name for f in tr if f.name not in have]
        assert not miss, f"--copies {c}: {len(miss)} of the {len(tr)} training days are not in {base}__{c}"
        srcs.append(([have[f.name] for f in tr], cal))
    for fs, cal in srcs:
        for d in days_of(fs, cal):
            if d is None:
                keep.append(None)
                continue
            x = d[0].double()
            n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + x.square().sum(0)
            keep.append((d[0].half().cpu(), d[2].cpu(), d[3].cpu()))
    assert len(keep) == len(srcs) * len(tr)
    mu = s1 / n
    sd = (s2 / n - mu.square()).clamp_min(0).sqrt() + 1e-6
    print(f"  {n:,} labelled training sequences, {len(mu)} features ({args.feats}); forecasts in "
          f"{time.time() - t0:.0f}s", flush=True)

    def design(x, y, j):
        """Standardised, clipped features with the cell mean taken out (float64), and the cells' normal scores."""
        x = ((x.double() - mu) / sd).clamp(-10, 10)
        s = torch.zeros(len(y), dtype=torch.float64, device=dev)
        ok = torch.zeros(len(y), dtype=torch.bool, device=dev)
        for g in cells(j):
            x[g] -= x[g].mean(0)
            s[g], ok[g] = normal_score(y[g]), True
        return x[ok], s[ok]

    k = len(mu)
    G, b, ss, nd = np.zeros((len(tr), k, k)), np.zeros((len(tr), k)), np.zeros(len(tr)), np.zeros(len(tr), np.int64)
    for i, d in enumerate(keep):
        if d is None:
            continue
        x, s = design(*(t.to(dev) for t in d))
        i %= len(tr)                                             # a day's copies: one day of the fit
        G[i] += (x.T @ x).cpu().numpy()
        b[i] += (x.T @ s).cpu().numpy()
        ss[i] += float(s @ s)
        nd[i] += len(s)
    del keep
    order = np.random.default_rng(args.seed).permutation(len(tr))
    fits = []
    for fr in args.fracs:
        days = np.sort(order[:max(int(round(fr * len(tr))), 5)])
        w, alpha = fit(G, b, ss, days)
        fits.append((fr, len(days), int(nd[days].sum()), alpha, w))
    Wf = torch.from_numpy(np.stack([f[4] for f in fits], 1)).to(dev)             # (k, fractions)
    print(f"  ridges fitted in {time.time() - t0:.0f}s", flush=True)

    ics, stems = score(va, mu, sd, Wf, len(va))                                  # per validation day
    m, se = ics.mean(0), ics.std(0, ddof=1) / np.sqrt(len(ics))
    print(f"  validation years, every labelled sequence of {len(ics)} days:")
    for i, (fr, n_days, n_seq, alpha, _) in enumerate(fits):
        print(f"    ridge on {fr:g} of the training days ({n_days:,} days, {n_seq:,} sequences, penalty {alpha:.0e}): "
              f"IC {m[i]:.4f} (se {se[i]:.4f}, t {m[i] / se[i]:.1f})", flush=True)
    if head is not None:
        print(f"    the head's score: IC {m[-1]:.4f} (se {se[-1]:.4f}, t {m[-1] / se[-1]:.1f})", flush=True)
    np.savez(out, fracs=np.array([f[0] for f in fits]), days=np.array([f[1] for f in fits]),
             n=np.array([f[2] for f in fits]), alpha=np.array([f[3] for f in fits]),
             coef=np.stack([f[4] for f in fits]), mu=mu.cpu().numpy(), sd=sd.cpu().numpy(),
             val_ic=m, val_se=se, val_day_ic=ics, val_days=np.array(stems), step=ck["step"],
             copies=np.array(args.copies, dtype=str), flops=meter["forward"],
             **({"pc_mean": proj[0].cpu().numpy(), "pc": proj[1].cpu().numpy()} if proj else {}))
    print(f"  wrote {out}; {time.time() - t0:.0f}s; the predictor's forward passes here (the training days' forecasts "
          f"and the validation days'): {meter['forward']:.3g} FLOPs", flush=True)


if __name__ == "__main__":
    main()
