"""Gradient signal-to-noise probes at fixed checkpoints: the world model's latent MSE against the net-Sharpe objective
of the supervised transformer and of the policy head (the estimator:
gradient_snr_stats.py). Forward and backward passes only -- no optimiser, the weights never change (every buffer a
training-mode pass would update is put back after each draw).

    uv run scripts/v2/gradient_snr_probe.py --fold 2024 --probe A:w0 B:s0 C:w0d0 E:w0d0 --B 128 --K 64 --base 1000

CONDITIONS (--probe COND:CKPT[:OPT,...]):
    A:wS        the world model's predictor (seed S: <RUN>_sh10n10[_seedS]), its training loss -- MSE of the next view's
                64 whitened principal coordinates at every position (train_wm_latent.py) -- differentiated in the
                predictor. Training mode (the output MLP's batch norm on the batch's statistics).
    B:sS        the supervised transformer from scratch (<RUN>_fl_scratchshr10_p38_d16_lr2p5e-4_s2960[_sS]), its loss --
                minus the Sharpe ratio of the batch's 15-minute windows' profits (train_sharpe_transformer.py) -- in
                the backbone and in what makes the size (head) separately; the trainer's three-pass exact gradient,
                training mode, chunks of 4,096 stock-days.
    C:wSdD      the policy head ("decoder", train_sharpe_decoder.py; its saved weights ..._p10_flat_models.pt, seed D)
                on the frozen world model S's dumped forecasts (ridge_wm_latent.py --dump: what the head was trained
                on), its Sharpe loss in its own parameters.
    C0:wSdD     the same head as train_sharpe_decoder.py builds it before its first step (seed D; the score at the
                return ridge, the MLP's last layer at zero, the same scale constants), on the same dumped forecasts.
    E:wSdD      the same head on the same world model, but the forecasts recomputed with a gradient: the Sharpe loss
                in the predictor (diagnostic unfreeze: differentiated, never stepped) and in the head. Evaluation mode,
                as the dump that the head was trained on was made.
    P:sS        the paired probe at the common initialisation: the predictor as train_sharpe_transformer.py and
                train_wm_latent.py both start it (seed S; gradient_snr_selftest.py init rebuilds it with the trainer's own code)
                with the supervised arm's freshly initialised head -- the MSE and the Sharpe loss on the SAME days,
                the same forward pass, the same parameters. Rows P_mse and P_sharpe.
    F:wS        the same paired probe at the world model's final predictor (seed S) under a FRESH supervised head
                (fresh_head_on_wm): rows F_mse and F_sharpe, beside E's trained head.
    Options: efq=X (the cost: under the measured table X times the stock-day's own share, default 1, the full
    cost; with --efq-by none a flat share X of the quoted half-spread each way, default 0.5), sampler=whole
    (B whole days without replacement, the default, the same days for every condition at the same --base),
    sampler=replace (B days with replacement: the decoder's own draw), sampler=native (A: --native-rows random
    stock-days, the predictor's own batch), mode=train|eval (the backbone's batch norm).

THE COST (--efq-by). By default the measured one, as the reported models were trained: each
stock-day's own share of the quoted spread (the table at paths.EFQ, or --efq-by DIR for another copy; the head is
told 1, as in training), and the models probed are the ones trained at it -- B the supervised run ..._s2960_dyn_r50,
C / C0 / E the policy head ..._p10_dyn, H / H0 the head ..._hidpc64_p10_dyn. Files of these probes carry "efqdyn" in
their name where the flat ones carry "efq0.5" (a multiple X of the measured cost: "efqdynxX"), and "efq_by" in their
.json. --efq-by none: the flat half of the quoted spread and the models trained at it (..._s2960, ..._p10_flat,
..._hidpc64_p10_snr) -- what a script that imports this module gets. A, R and R0
have no cost in their loss: one file whatever the cost, named efq0.5 as it always was.

THE DATA. The fold's training days of shifted set 1 (<encoder>__shift1, the cache every stage's set 1 is) and the
2 trading days before each as context, as train_sharpe_transformer.Days loads them. The training stages drew their
days from 10 (world model, policy head) or 38 (supervised) shifted sets; a probe draws from set 1 alone (the same
stock-days, one placement of the 15-minute windows), so the sampling noise measured is over days and stocks, not over
the sets. Only training-fold days are read.

THE EXACT SHARPE GRADIENT. The loss is not a sum over days: the mean and sd of the window profits are the whole
batch's. (1) the backbone's outputs at every decision of the batch, no gradient (chunks of --chunk stock-days, in the
batch's order: in training mode the batch norm sees the same chunks as in (3)); (2) the profits of every window and
the loss, its gradient in each window's profit, then each chunk of whole days replayed with a gradient (the head's
batch norm's batch mean and variance -- over ALL the batch's decisions -- as leaves, their gradient added back
after): the head's gradient and G, the loss's gradient at every output; (3) the backbone again with a gradient, a
chunk at a time, sum(G o) backpropagated. The selftest (gradient_snr_selftest.py) checks it against the trainer's
own one-pass gradient.

Writes DATA/v2/gradient_snr/<fold>/<name>.npz (each group's and block's Gram matrix of the K gradients, the losses,
the days of every draw) and <name>.json (the configuration, provenance, per-draw norms, timings); the mean gradient
of each group at B >= 128 in <name>_mean.pt (for the bias checks across batch sizes)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import flops as FL  # noqa: E402
import gradient_snr_stats as GS  # noqa: E402
import train_sharpe_decoder as SD  # noqa: E402
import train_sharpe_transformer as ST  # noqa: E402
import train_wm_latent as L  # noqa: E402

from causal_fwm import paths  # noqa: E402

T, VMAX = L.T, L.VMAX
NB = VMAX                     # --bucket 1: the loss's periods are the 15-minute windows, 26 a day
OUTD = paths.DATA / "v2" / "gradient_snr"
WMD, STD, DECD = L.OUT, ST.OUT, paths.DATA / "v2" / "sharpe_decoder"
# the cost of the Sharpe-loss probes: the directory of the measured table (each stock-day's own share of the quoted
# spread; main() sets it from --efq-by, the default), or None: a flat share of the quoted spread (what
# an importing script gets). It picks the cost Days charges AND the models that were trained at it
EFQ_BY: str | None = None
DEC_NAME = "wf5_efq0.5_ridge_ramp0.1_s2000_sharpe_b1_p10_flat"
DEC_DYN = "wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1_p10_dyn"            # the reported head at the measured cost
# the frozen return model's: the layer before its head as 64 principal coordinates (ridge_wm_latent.py --feats hidpc),
# and the policy head on it trained again with --save-models (that head kept no weights)
FR_TAG, FR_RIDGE = "supt_sh38n38", "ridge_last_hidpc64"
FR_DEC = "wf5_efq0.5_ridge_ramp0.1_s2000_sharpe_b1_hidpc64_p10_snr"
FR_DEC_DYN = "wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1_hidpc64_p10_dyn"  # the reported head at the measured cost (kept its weights)
SUP_DYN = "_dyn_r50"                                                 # the supervised run at the measured cost (ramp 0.5)


def tag_of(fold: int) -> str:
    return f"{(fold - 5) % 100:02d}{(fold - 1) % 100:02d}"


def run_of(fold: int) -> str:
    return f"wml_l15warp{tag_of(fold)}_p16l8w144_s250k_day_b2t"


def wm_name(fold: int, s: int) -> str:
    return f"{run_of(fold)}_sh10n10" + (f"_seed{s}" if s else "")


def fr_name(fold: int, s: int) -> str:
    """The fold's frozen return model (train_wm_latent.py --sup --label traded, 38 passes on 38 sets): the third arm."""
    return f"{run_of(fold)}_{FR_TAG}" + (f"_seed{s}" if s else "")


def sup_name(fold: int, s: int) -> str:
    return f"{run_of(fold)}_fl_scratchshr10_p38_d16_lr2p5e-4_s2960" + (SUP_DYN if EFQ_BY else "") + (f"_s{s}" if s else "")


def dec_name(frozen_return: bool = False) -> str:
    """The policy head's result name (on the world model's forecasts; on the frozen return model's features) at the cost."""
    return (FR_DEC_DYN if EFQ_BY else FR_DEC) if frozen_return else (DEC_DYN if EFQ_BY else DEC_NAME)


def cost_token(efq: float, free: bool = False) -> str:
    """The cost in a probe's file name. ``free``: a loss with no cost in it."""
    if free or not EFQ_BY:
        return f"efq{efq:g}"
    return "efqdyn" if efq == 1 else f"efqdynx{efq:g}"


# ---------------------------------------------------------------------------------------------------------------
# the trainers' closures, as they are in train_sharpe_transformer.main (decisions, backbone, the norm of the side
# inputs) -- copied because they are local to main(); the selftest compares the result with the trainer's own gradient

def decisions(D, rows, dpos):
    """train_sharpe_transformer.main's decisions(), the side inputs left raw (each head scales them its own way)."""
    views = torch.arange(VMAX, device=rows.device)
    j = D.k0[rows][:, None] + 1 + views[None, :VMAX - 1]                    # position i sizes window k0 + i + 1
    jc = j.clamp(max=VMAX - 1)
    ri, pi = torch.nonzero(D.dec[rows[:, None], jc] & (j < VMAX), as_tuple=True)
    r, v = rows[ri], jc[ri, pi]
    d = dpos[ri]
    return SimpleNamespace(ri=ri, pi=pi, r=r, v=v, ok=D.ok[r, v], ret=D.ret[r, v], cost=D.cost[r, v], ls=D.ls[r, v],
                           lv=D.lv[r, v], rv=D.rv[r, v], tod=v.float() / 25, cell=d * 32 + v, per=d * NB + v, day=d)


def side_sizer(b, norm):
    s = torch.stack([(b.ls - norm.ls[0]) / norm.ls[1], (b.lv - norm.lv[0]) / norm.lv[1], b.tod, b.tod * b.tod], 1)
    return s, (b.rv / norm.rv).clamp(0.1, 10.0)


def side_decoder(b, keep):
    (m0, s0), (m1, s1) = keep["lsv"]
    s = torch.stack([(b.ls - m0) / s0, (b.lv - m1) / s1, b.tod, b.tod * b.tod], 1)
    return s, (b.rv / keep["rv_med"]).clamp(0.1, 10.0)


def make_norm(A, seed: int, dev):
    """train_sharpe_transformer.main's ``norm``: the side inputs' scales over the training decisions (the rv median
    from 5,000,000 of them drawn by the run's generator -- its first use in the trainer)."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    m = A.ok[:A.n]
    return SimpleNamespace(ls=(float(A.ls[:A.n][m].mean()), float(A.ls[:A.n][m].std())),
                           lv=(float(A.lv[:A.n][m].mean()), float(A.lv[:A.n][m].std())),
                           rv=float(A.rv[:A.n][m][torch.randint(int(m.sum()), (5_000_000,), device=dev,
                                                                generator=gen)].median()))


def cell_mean(X, cell):
    u, inv = torch.unique(cell, return_inverse=True)
    M = torch.zeros((len(u), X.shape[1]), device=X.device, dtype=X.dtype).index_add_(0, inv, X)
    return (M / torch.bincount(inv, minlength=len(u)).clamp_min(1)[:, None].to(X.dtype))[inv]


def st16(x):
    """Rounded to float16 as the dump / the decoder's stored inputs are, the gradient passed straight through."""
    return x + (x.half().float() - x).detach()


# ---------------------------------------------------------------------------------------------------------------
# heads: per decision chunk, o (the backbone's outputs there, or the dumped forecasts) -> sizes w (0 where not ok)

class SizerHead:
    """train_sharpe_transformer.Sizer.head on o less its cell's mean, the batch norm in training mode written out:
    (o - mean) / sqrt(var + eps) with the batch's mean and biased variance over ALL its decisions (``stats``)."""
    bn_stats = True

    def __init__(self, model, norm, efq: float):
        self.m, self.norm, self.efq = model, norm, efq

    def params(self):
        return {"head": [*self.m.lin.parameters(), *self.m.net.parameters()]}

    def prep(self, O, b):                                      # no gradient: what the leaves of a chunk are made of
        return O - cell_mean(O, b.cell)

    def __call__(self, Ot, b, stats):
        m = self.m
        mean, var = stats
        side, rv = side_sizer(b, self.norm)
        sc = m.lin(Ot)[:, 0] / m.psd
        u, v, s = m.net(torch.cat([(Ot - mean) / torch.sqrt(var + m.bn.eps), side,
                                   torch.full_like(rv, self.efq)[:, None]], 1)).unbind(-1)
        return s.clamp(-12, 4).exp() * (sc * (1 + u) + v) / rv * b.ok


class DecoderHead:
    """train_sharpe_decoder.Decoder on the forecast as the Fold makes its input: float16 as dumped, standardised by
    the fold's training rows (mu, sd), clipped at +-10, its (day, window) cell's mean taken off, float16 again."""
    bn_stats = False

    def __init__(self, keep, seed: int, efq: float, dev, init: bool = False):
        """``init``: the head as train_sharpe_decoder.main builds seed ``seed`` before its first step (torch seeded
        with the seed, then Decoder(..., warm=True): the score at the return ridge, the MLP's last layer at zero) --
        not the saved trained weights."""
        self.keep, self.efq = keep, efq
        if init:
            torch.manual_seed(seed)
        self.m = SD.Decoder(keep["k"], keep["coef"], keep["hidden"], True, keep["scale"], keep["psd"],
                            keep["side"]).to(dev)
        if not init:
            self.m.load_state_dict(keep["models"][seed])
        self.mu, self.sd = keep["mu"].to(dev).float(), keep["sd"].to(dev).float()

    def params(self):
        return {"head": list(self.m.parameters())}

    def prep(self, O, b):
        return O

    def __call__(self, O, b, stats=None):
        X = ((st16(O) - self.mu) / self.sd).clamp(-10, 10)
        X = st16(X - cell_mean(X, b.cell))
        side, rv = side_decoder(b, self.keep)
        return self.m(X, side, self.efq, rv) * b.ok


def sub(b, a: slice):
    return SimpleNamespace(**{k: (v[a] if torch.is_tensor(v) else v) for k, v in vars(b).items()})


def sharpe_of(P):
    return -P.mean() / (P.std() + 1e-12)


def head_pass(O, b, nd: int, efq: float, head, profit_dtype, want_G: bool, day_chunk: int = 16):
    """Pass (2): the loss of the batch's decisions b (O: their backbone outputs, (m, k), no gradient), and in the
    head's parameters' .grad its gradient; with ``want_G`` also G (m, k), the loss's gradient at each output (the
    cell mean's and the batch norm's part included). Chunks of ``day_chunk`` whole days, replayed exactly."""
    X = head.prep(O, b)
    m = len(X)
    stats = None
    if head.bn_stats:                                          # the head's batch norm: its batch statistics as leaves
        mean = X.mean(0)
        var = X.var(0, unbiased=False)
        stats = (mean.clone().requires_grad_(True), var.clone().requires_grad_(True))
    cuts = torch.searchsorted(b.day, torch.arange(0, nd + day_chunk, day_chunk, device=b.day.device)).tolist()
    cuts = sorted(set([0, *[min(c, m) for c in cuts], m]))
    nper = nd * NB
    with torch.no_grad():                                      # (a) every window's profit
        P = torch.zeros(nper, dtype=profit_dtype, device=X.device)
        for lo, hi in zip(cuts, cuts[1:]):
            bc = sub(b, slice(lo, hi))
            w = head(X[lo:hi], bc, stats)
            P.index_add_(0, bc.per, (w * bc.ret - efq * bc.cost * w.abs()).to(profit_dtype))
    has = torch.bincount(b.per, minlength=nper) > 0
    Pl = P[has].clone().requires_grad_(True)                   # (b) the loss and its gradient in each window's profit
    loss = sharpe_of(Pl)
    loss.backward()
    dP = torch.zeros(nper, dtype=profit_dtype, device=X.device)
    dP[has] = Pl.grad
    G = torch.empty_like(X) if want_G else None
    for lo, hi in zip(cuts, cuts[1:]):                         # (c) each chunk again, with a gradient
        bc = sub(b, slice(lo, hi))
        xc = X[lo:hi].detach().clone().requires_grad_(want_G)
        w = head(xc, bc, stats)
        x = (w * bc.ret - efq * bc.cost * w.abs()).to(profit_dtype)
        (dP[bc.per] * x).sum().backward()
        if want_G:
            G[lo:hi] = xc.grad
    if want_G and head.bn_stats:                               # (d) through the batch mean and variance, then the cell mean
        G += stats[0].grad / m + stats[1].grad * 2 * (X - stats[0].detach()) / m
        G -= cell_mean(G, b.cell)
    return float(loss.detach()), G


# ---------------------------------------------------------------------------------------------------------------

class Probe:
    def __init__(self, fold: int, dev: str, chunk: int, need_dump: bool = False, wm_seed_dump: int = 0,
                 run: str | None = None, frozen_return: bool = False):
        """``run``: the train_wm_latent.py run whose set, training days and whitening are the probe's (default: the
        fold's world model, seed 0; the frozen return model's are the same set and whitening). ``frozen_return``: the
        dump is the frozen return model's features (FR_RIDGE), not the world model's forecasts."""
        t0 = time.time()
        self.fold, self.dev, self.CH = fold, dev, chunk
        ck = torch.load(WMD / (run or wm_name(fold, 0)) / "last.pt", map_location="cpu", weights_only=False)
        a = ck["args"]
        self.enc, self.back = ck["enc_name"], a["days_back"]
        self.train = (a["start_date"], a["split_dates"][0])
        self.mu, self.W = ck["mu"].numpy(), ck["W"].numpy()
        self.pred_kw = ck["pred_kw"]
        files = sorted((L.CACHE / self.enc).glob("2*.npz"))
        tr = [f for f in files if self.train[0] <= f.stem <= self.train[1]]
        self.A = ST.Days(tr, files, self.mu, self.W, dev, self.back, efq_by=EFQ_BY)   # the cost: the stock-day's own share
        if EFQ_BY:
            print(f"    the cost: {EFQ_BY}; " + (self.A.efq_note() if hasattr(self.A, "efq_note") else ""), flush=True)
        self.td = torch.nonzero(self.A.dcnt > 0, as_tuple=True)[0]
        self.stems = [f.stem for f in tr]
        self.k = self.W.shape[1]
        self.views = torch.arange(VMAX, device=dev)
        print(f"fold {fold}: {self.enc}, training days {self.train[0]} to {self.train[1]}: {self.A.nd} days, "
              f"{self.A.n:,} stock-days, {int(self.A.dec[:self.A.n].sum()):,} decisions; loaded in {time.time() - t0:.0f}s, "
              f"{torch.cuda.memory_allocated() / 2 ** 30:.1f} GB on the GPU", flush=True)
        self.dump = None
        if need_dump:
            self.load_dump(wm_seed_dump, frozen_return)

    # -- the policy head's inputs, as dumped
    def load_dump(self, s: int, frozen_return: bool = False):
        t0 = time.time()
        rd = WMD / (fr_name(self.fold, s) if frozen_return else wm_name(self.fold, s))
        stem = f"pred_{FR_RIDGE if frozen_return else 'ridge_last'}_{int(self.train[0][:4])}-{int(self.train[1][:4])}"
        P = np.load(rd / f"{stem}.npz")
        days = [str(x) for x in P["day"]]
        assert days == [self.stems[i] for i in self.td.tolist()], "the dump's days are not the fold's training days"
        n = P["n"].astype(np.int64)
        x = np.load(rd / f"{stem}_x.npy", mmap_mode="r")
        X = torch.empty(x.shape, dtype=torch.float16)
        for s0 in range(0, len(x), 4_000_000):
            X[s0:s0 + 4_000_000] = torch.from_numpy(np.array(x[s0:s0 + 4_000_000]))
        off = np.concatenate([[0], np.cumsum(n)])
        di = np.full(self.A.nd, -1)
        di[self.td.cpu().numpy()] = np.arange(len(days))
        self.dump = SimpleNamespace(X=X, off=off, di=di, row=P["row"].astype(np.int64), view=P["view"].astype(np.int64),
                                    wm_seed=s, n=n, frozen_return=frozen_return)
        print(f"  the {'features dumped for frozen return model' if frozen_return else 'forecasts dumped for world model'} "
              f"seed {s}: {len(X):,} rows, in memory in {time.time() - t0:.0f}s", flush=True)

    def dump_rows(self, days, b, rows):
        """The dumped forecasts of the decisions b of ``days`` (in the batch's order), on the GPU; checked against b."""
        D = self.dump
        idx = [np.arange(D.off[D.di[d]], D.off[D.di[d] + 1]) for d in days.tolist()]
        ii = np.concatenate(idx)
        assert len(ii) == len(b.ri), (len(ii), len(b.ri))
        rr = (rows[b.ri] - self.A.dstart[days[b.day]]).cpu().numpy()
        assert (D.row[ii] == rr).all() and (D.view[ii] == b.v.cpu().numpy()).all(), "dump rows are not the decisions"
        return D.X[torch.from_numpy(ii)].to(self.dev).float()

    # -- days and rows
    def draw_days(self, seed: int, B: int, replace: bool = False):
        g = torch.Generator().manual_seed(seed)
        n = len(self.td)
        i = torch.randint(n, (B,), generator=g) if replace else torch.randperm(n, generator=g)[:B]
        return self.td[i.to(self.dev)]

    def backbone(self, pred, rows, autocast: bool = True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            A = self.A
            return L.run_days(pred, A.z, A.k0, A.nv, A.prev, rows, self.back).float()

    def mse_terms(self, out, rows):
        """train_wm_latent.py's loss on stock-days ``rows`` (out: their (b, 25, k) outputs): the sum of the
        per-position mean squared errors over the positions whose view exists, and how many there are."""
        A = self.A
        x = L.day_views(A.z, A.k0, rows, VMAX)
        ok = A.k0[rows][:, None] + self.views[None, 1:] < A.nv[rows][:, None]
        return ((out - x[:, 1:, :self.k]).square().mean(-1) * ok).sum(), ok.sum()

    # -- the probes' gradients
    def sharpe_grad(self, pred, head, days, efq: float, mode: str, want_pred: bool, profit_dtype=torch.float64,
                    O=None, mse=False, autocast=True):
        """One draw: the exact Sharpe gradient of ``days`` (head's params' .grad, and the predictor's if
        ``want_pred``). ``O``: the head's inputs given (C: the dump) -- no backbone at all. ``mse``: also the MSE of
        the same days in the same pass (3) (the paired probe; train mode): returned as a list of the predictor's
        gradients. Returns (loss, mse_loss or None, mse_grads or None)."""
        A, CH = self.A, self.CH
        rows, pos = A.rows_of(days)
        b = decisions(A, rows, pos)
        if pred is not None:
            pred.train(mode == "train")
        if O is None:
            O = torch.empty((len(b.ri), self.k), device=self.dev)
            nch = -(-len(rows) // CH)
            cut = torch.searchsorted(b.ri, torch.arange(0, (nch + 1) * CH, CH, device=self.dev)).tolist()
            with torch.no_grad():                              # (1)
                for i in range(nch):
                    O[cut[i]:cut[i + 1]] = self.backbone(pred, rows[i * CH:(i + 1) * CH], autocast)[
                        b.ri[cut[i]:cut[i + 1]] - i * CH, b.pi[cut[i]:cut[i + 1]]]
        loss, G = head_pass(O, b, len(days), efq, head, profit_dtype, want_pred)    # (2)
        del O
        if not want_pred:
            return loss, None, None
        params = list(pred.parameters())
        mse_g = [torch.zeros_like(p) for p in params] if mse else None
        mse_sum, mse_n = 0.0, 0
        if mse:                                                # the MSE's normaliser: every position with a view
            ok = A.k0[rows][:, None] + self.views[None, 1:] < A.nv[rows][:, None]
            mse_n = int(ok.sum())
        nch = -(-len(rows) // CH)
        cut = torch.searchsorted(b.ri, torch.arange(0, (nch + 1) * CH, CH, device=self.dev)).tolist()
        for i in range(nch):                                   # (3)
            rc = rows[i * CH:(i + 1) * CH]
            out = self.backbone(pred, rc, autocast)
            at = slice(cut[i], cut[i + 1])
            s1 = (G[at] * out[b.ri[at] - i * CH, b.pi[at]]).sum()
            if mse:
                sse, _ = self.mse_terms(out, rc)
                s2 = sse / mse_n
                g2 = torch.autograd.grad(s2, params, retain_graph=True, allow_unused=True)
                for acc, g in zip(mse_g, g2):
                    if g is not None:
                        acc += g
                mse_sum += float(sse.detach())
            s1.backward()
        return loss, (mse_sum / mse_n if mse else None), mse_g

    def rank_grad(self, pred, lin, days, chunk: int | None = None):
        """One draw of the return model's training loss (train_wm_latent.py --sup --label traded: the pairwise
        logistic loss of the score ``lin`` of the predictor's output, over every pair of labelled stocks of the same
        day and window whose traded returns differ, plus the penalty on the mean score) on the WHOLE days ``days``,
        and its exact gradient in the predictor's and ``lin``'s .grad. Three passes, as sharpe_grad: (1) every
        labelled decision's output, no gradient; (2) the loss and its gradient at each score (rank_loss_grad), from
        it ``lin``'s gradient and the gradient at each output; (3) the backbone again chunk by chunk, with a gradient.
        Training mode, as the trainer's step. Returns the loss."""
        A, CH = self.A, chunk or self.CH
        rows, pos = A.rows_of(days)
        b = decisions(A, rows, pos)
        m = torch.nonzero(b.ok, as_tuple=True)[0]              # the labelled: a graded trade (traded_label's ok)
        ri, pi = b.ri[m], b.pi[m]
        pred.train(True)
        nch = -(-len(rows) // CH)
        cut = torch.searchsorted(ri, torch.arange(0, (nch + 1) * CH, CH, device=self.dev)).tolist()
        O = torch.empty((len(m), self.k), device=self.dev)
        with torch.no_grad():                                  # (1)
            for i in range(nch):
                at = slice(cut[i], cut[i + 1])
                O[at] = self.backbone(pred, rows[i * CH:(i + 1) * CH])[ri[at] - i * CH, pi[at]]
            p = lin(O)[:, 0]
        loss, gp = rank_loss_grad(p, b.ret[m], b.cell[m])      # (2)
        O.requires_grad_(True)
        (gp * lin(O)[:, 0]).sum().backward()
        G = O.grad
        for i in range(nch):                                   # (3)
            at = slice(cut[i], cut[i + 1])
            out = self.backbone(pred, rows[i * CH:(i + 1) * CH])
            (G[at] * out[ri[at] - i * CH, pi[at]]).sum().backward()
        return loss

    def rank_direct(self, pred, lin, days, chunk: int | None = None):
        """The same loss in ONE backward pass, written as the trainer writes it (a check of rank_grad on a few days).
        ``chunk``: the backbone reads the stock-days in rank_grad's chunks -- in training mode its output MLP's batch
        norm takes its statistics from the chunk, so only then is this the function rank_grad differentiates; None:
        the days as one batch (the batch norm on the whole batch's statistics: another function)."""
        A = self.A
        rows, pos = A.rows_of(days)
        b = decisions(A, rows, pos)
        m = torch.nonzero(b.ok, as_tuple=True)[0]
        pred.train(True)
        out = torch.cat([self.backbone(pred, rows[s:s + (chunk or len(rows))]) for s in range(0, len(rows), chunk or len(rows))])
        p = lin(out[b.ri[m], b.pi[m]])[:, 0]
        y, cell = b.ret[m], b.cell[m]
        tot, n = 0.0, 0
        for c in torch.unique(cell).tolist():
            ix = torch.nonzero(cell == c, as_tuple=True)[0]
            pair = (y[ix][:, None] - y[ix][None, :]) > 0
            tot = tot + torch.nn.functional.softplus(-(p[ix][:, None] - p[ix][None, :]))[pair].sum()
            n += int(pair.sum())
        loss = tot / n + 1e-3 * p.mean() ** 2
        loss.backward()
        return float(loss.detach())

    def mse_grad(self, pred, rows, chunk: int, autocast=True):
        """The world model's training loss on stock-days ``rows`` and its gradient in .grad: one pass if they fit in
        ``chunk``, else the sum over chunks of chunk stock-days over the batch's count of positions (train mode:
        each chunk's batch norm on its own statistics)."""
        pred.train(True)
        A = self.A
        ok = A.k0[rows][:, None] + self.views[None, 1:] < A.nv[rows][:, None]
        n = int(ok.sum())
        tot = 0.0
        for s in range(0, len(rows), chunk):
            rc = rows[s:s + chunk]
            sse, _ = self.mse_terms(self.backbone(pred, rc, autocast), rc)
            (sse / n).backward()
            tot += float(sse.detach())
        return tot / n


def rank_loss_grad(p, y, cell):
    """train_wm_latent.py --sup's loss of scores ``p`` (m,) with labels ``y`` in cells ``cell`` (a day and a window):
    the mean over every pair (i, j) of the same cell with y_i > y_j of softplus(-(p_i - p_j)), plus 1e-3 times the
    squared mean score; and its gradient at each score (m,), float32. Written out, no autograd: the pairs cell by
    cell (each term in float32, as the scores are; the sums over pairs in float64)."""
    order = torch.argsort(cell, stable=True)
    cnt = torch.unique_consecutive(cell[order], return_counts=True)[1].tolist()
    g = torch.zeros(len(p), dtype=torch.float64, device=p.device)
    tot = torch.zeros((), dtype=torch.float64, device=p.device)
    n = torch.zeros((), dtype=torch.int64, device=p.device)
    o = 0
    with torch.no_grad():
        for c in cnt:
            ix = order[o:o + c]
            o += c
            if c < 2:
                continue
            yc, pc = y[ix], p[ix].float()
            pair = yc[:, None] > yc[None, :]                   # (i, j): i's label above j's
            d = pc[None, :] - pc[:, None]                      # -(p_i - p_j)
            tot += torch.where(pair, torch.nn.functional.softplus(d), 0.0).sum(dtype=torch.float64)
            sg = torch.where(pair, torch.sigmoid(d), 0.0)      # the pair's term: -sg at p_i, +sg at p_j
            g[ix] += sg.sum(0, dtype=torch.float64) - sg.sum(1, dtype=torch.float64)
            n += pair.sum()
        n = int(n)
        assert n > 0, "no pair of labelled stocks in the batch"
        mean = p.double().mean()
        return float(tot) / n + 1e-3 * float(mean) ** 2, (g / n + 2e-3 * mean / len(p)).float()


def flat(params):
    return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten() for p in params])


def blocks_of(named, prefix_map):
    """Contiguous blocks of the flat vector of ``named`` parameters, by the first matching prefix rule."""
    out, o = {}, 0
    for n, p in named:
        key = prefix_map(n)
        a, z = out.get(key, (o, o))
        assert z == o, f"block {key} is not contiguous at {n}"
        out[key] = (a, o + p.numel())
        o += p.numel()
    return out, o


def pred_block(n: str) -> str:
    if n.startswith("tr.layers."):
        return f"layer{int(n.split('.')[2])}"
    if n.startswith("out."):
        return "out_mlp"
    if n.startswith("norm."):
        return "final_norm"
    return "embed"


def snapshot(mods):
    return [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in mods]


def same(mods, snap) -> bool:
    return all(torch.equal(v, s[k]) for m, s in zip(mods, snap) for k, v in m.state_dict().items())


def restore_buffers(mods, snap):
    with torch.no_grad():
        for m, s in zip(mods, snap):
            for k, v in m.named_buffers():
                v.copy_(s[k])


# ---------------------------------------------------------------------------------------------------------------

def load_sup(fold: int, s: int, dev):
    ck = torch.load(STD / sup_name(fold, s) / "last.pt", map_location="cpu", weights_only=False)
    model = ST.Sizer(T.Predictor(**ck["pred_kw"]), ck["W"].shape[1], ck["args"]["hidden"]).to(dev)
    model.load_state_dict(ck["model"])
    res = json.loads((STD / sup_name(fold, s) / "result.json").read_text())
    return model, SimpleNamespace(**ck["norm"]), ck, res


def load_init(fold: int, s: int, dev):
    f = OUTD / "init" / f"{fold}_s{s}.pt"
    ck = torch.load(f, map_location="cpu", weights_only=False)
    model = ST.Sizer(T.Predictor(**ck["pred_kw"]), ck["k"], ck["hidden"]).to(dev)
    model.load_state_dict(ck["model"])
    return model, SimpleNamespace(**ck["norm"]), ck


def fresh_head_on_wm(pr, fold: int, s: int, dev):
    """The world model's trained predictor (seed s) under a FRESH supervised head, made as train_sharpe_transformer.main
    makes one (ST.Sizer: a random linear score, the MLP's last layer at zero; torch seeded with s first) and the
    score's scale psd set as main sets it: the sd of the score over the decisions of 8 evenly spaced training days,
    the backbone in training mode (its running statistics put back after). The side inputs' scales: main's (make_norm)."""
    pred, ck = load_wm(fold, s, dev)
    torch.manual_seed(s)
    model = ST.Sizer(pred, pr.k, 256).to(dev)
    snap = snapshot([model])
    A = pr.A
    with torch.no_grad():
        rows, pos = A.rows_of(torch.linspace(0, A.nd - 1, min(8, A.nd), device=dev).long().unique())
        b = decisions(A, rows, pos)
        pred.train()
        O = torch.cat([pr.backbone(pred, rows[i:i + pr.CH])[b.ri[(b.ri >= i) & (b.ri < i + pr.CH)] - i,
                                                             b.pi[(b.ri >= i) & (b.ri < i + pr.CH)]]
                       for i in range(0, len(rows), pr.CH)])
        model.psd.fill_(float(model.lin(O - cell_mean(O, b.cell)).std().clamp_min(1e-8)))
    restore_buffers([model.pred], snap[:1] and [{k[5:]: v for k, v in snap[0].items() if k.startswith("pred.")}])
    return model, make_norm(A, 0, dev), ck


def load_wm(fold: int, s: int, dev):
    ck = torch.load(WMD / wm_name(fold, s) / "last.pt", map_location="cpu", weights_only=False)
    pred = T.Predictor(**ck["pred_kw"]).to(dev)
    pred.load_state_dict(ck["pred"])
    return pred, ck


def load_dec(fold: int, s: int, frozen_return: bool = False):
    stem = f"{fr_name(fold, s) if frozen_return else wm_name(fold, s)}_{dec_name(frozen_return)}"
    keep = torch.load(DECD / f"{stem}_models.pt", map_location="cpu", weights_only=False)
    res = json.loads((DECD / f"{stem}.json").read_text())
    return keep, res


def load_ret(fold: int, s: int, dev, init: bool = False):
    """The fold's frozen return model, seed s: its predictor and the linear head that scores the predictor's output.
    ``init``: before its training -- the common untrained transformer of the paired probes (v2/gradient_snr/init, the
    one P_mse and P_sharpe start from) under a fresh linear head (torch seeded with s, torch.nn.Linear's own start)."""
    ck = torch.load(WMD / fr_name(fold, s) / "last.pt", map_location="cpu", weights_only=False)
    assert ck["args"]["sup"] and ck["args"]["label"] == "traded", "not a return model on the traded return"
    k = ck["W"].shape[1]
    pred, lin = T.Predictor(**ck["pred_kw"]), torch.nn.Linear(k, 1)
    if init:
        ini = torch.load(OUTD / "init" / f"{fold}_s{s}.pt", map_location="cpu", weights_only=False)
        assert ini["pred_kw"] == ck["pred_kw"], "the common initialisation is of another transformer"
        pred.load_state_dict({n[5:]: v for n, v in ini["model"].items() if n.startswith("pred.")})
        torch.manual_seed(s)
        lin = torch.nn.Linear(k, 1)
    else:
        pred.load_state_dict(ck["pred"])
        lin.load_state_dict(ck["head"])
    return pred.to(dev), lin.to(dev), ck


def parse(spec: str):
    cond, ck, *opt = spec.split(":")
    o = dict(x.split("=") for x in (opt[0].split(",") if opt else []))
    return cond, ck, o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="the test year of the fold (its training years are probed)")
    ap.add_argument("--probe", nargs="+", required=True, help="COND:CKPT[:opt=v,...] (the module's docstring)")
    ap.add_argument("--B", type=int, nargs="+", default=[128], help="whole days a batch (each B: a probe of its own)")
    ap.add_argument("--K", type=int, default=64, help="independent batches a probe")
    ap.add_argument("--base", type=int, required=True, help="draw k's seed is base + k (the same days for every "
                    "condition at the same base and B; pilot and confirmatory probes: disjoint bases)")
    ap.add_argument("--native-rows", type=int, default=1024, help="A with sampler=native: stock-days a batch")
    ap.add_argument("--chunk", type=int, default=ST.CHUNK, help="stock-days the backbone reads at once (the trainer's)")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--check-rank", action="store_true", help="first compare R's three-pass gradient with the loss "
                    "written as the trainer writes it, in one pass, on one day (both in chunks of 1,024 stock-days)")
    ap.add_argument("--save-mean-from", type=int, default=128, help="save the mean gradient for B at least this")
    ap.add_argument("--efq-by", default=None, help="the cost of the Sharpe-loss probes: a directory of the measured table "
                    "(default: paths.EFQ), or 'none' for the flat half of the quoted spread and the models trained at it")
    args = ap.parse_args()
    global EFQ_BY
    EFQ_BY = None if args.efq_by == "none" else str(args.efq_by or paths.EFQ)
    FL.cap_gpu()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_cudnn_sdp(False)                # as the trainer
    specs = [parse(s) for s in args.probe]
    need_dump = [(c in ("H", "H0"), int(ck[1:ck.index("d")])) for c, ck, _ in specs if c in ("C", "C0", "H", "H0")]
    assert len(set(need_dump)) <= 1, "C / H: one frozen model's dump a process"
    fr = any(c in ("R", "R0", "H", "H0") for c, _, _ in specs)   # the frozen return model's conditions
    pr = Probe(args.fold, dev, args.chunk, bool(need_dump), need_dump[0][1] if need_dump else 0,
               run=fr_name(args.fold, 0) if fr else None, frozen_return=bool(need_dump) and need_dump[0][0])
    if args.check_rank:
        check_rank(pr, args.fold, dev)
    out = OUTD / str(args.fold)
    out.mkdir(parents=True, exist_ok=True)
    for cond, ckname, opt in specs:
        for B in args.B:
            run_one(pr, cond, ckname, opt, B, args, out, dev)


def check_rank(pr: Probe, fold: int, dev: str, chunk: int = 1024) -> None:
    """R's three-pass gradient (rank_grad) against the loss written out and differentiated in one backward pass
    (rank_direct), on one training day at the reported return model, the backbone in the SAME chunks of stock-days
    in both: asserted. Also printed, not asserted: the one-pass gradient with the day as a single batch. That is
    another function -- in training mode the batch norm of the predictor's output MLP takes its statistics from
    the chunk -- and how far it lies from the chunked one says how much the chunking itself moves the gradient."""
    pred, lin, _ = load_ret(fold, 0, dev)
    ps = [*pred.parameters(), *lin.parameters()]
    days = pr.td[len(pr.td) // 2:len(pr.td) // 2 + 1]

    got = []
    for fn, ch in ((pr.rank_grad, chunk), (pr.rank_direct, chunk), (pr.rank_direct, None)):
        loss = fn(pred, lin, days, chunk=ch)
        got.append((loss, flat(ps).double()))
        for p in ps:
            p.grad = None
    (l1, g1), (l2, g2), (l3, g3) = got
    cos = float(g1 @ g2 / (g1.norm() * g2.norm()))
    cos3 = float(g1 @ g3 / (g1.norm() * g3.norm()))
    print(f"--check-rank (one day, {int(pr.A.dcnt[days].sum()):,} stock-days, chunks of {chunk:,}): loss {l1:.6f} in three "
          f"passes, {l2:.6f} in one; the gradients' cosine {cos:.6f}, lengths {float(g1.norm()):.5g} and {float(g2.norm()):.5g}", flush=True)
    print(f"    for information, the day as one batch (the batch norm on the whole day's statistics): loss {l3:.6f}, "
          f"cosine with the chunked gradient {cos3:.6f}, length {float(g3.norm()):.5g}", flush=True)
    assert abs(l1 - l2) < 1e-3 * abs(l2) and cos > 0.999 and abs(float(g1.norm() / g2.norm()) - 1) < 0.02, "R's gradient"
    del pred, lin
    torch.cuda.empty_cache()


def run_one(pr: Probe, cond: str, ckname: str, opt: dict, B: int, args, out: Path, dev: str) -> None:
    fold = pr.fold
    free = cond in ("A", "R", "R0")                            # no cost in the loss
    efq = 0.5 if free else float(opt.get("efq", 1.0 if EFQ_BY else 0.5))   # free: named as the flat probes are
    sampler = opt.get("sampler", "whole")
    K = int(opt.get("K", args.K))
    meta = {"fold": fold, "cond": cond, "ckpt": ckname, "efq": efq, "efq_by": None if free else EFQ_BY,
            "sampler": sampler, "B": B, "K": K,
            "base": args.base, "chunk": pr.CH, "train_days": pr.A.nd, "eligible_days": len(pr.td),
            "train_span": pr.train, "set": pr.enc, "tag": args.tag}
    meter = FL.Meter("probe")
    groups, mods, fn = {}, [], None
    if cond == "A":
        s = int(ckname[1:])
        pred, ck = load_wm(fold, s, dev)
        meter.watch(pred)
        mods = [pred]
        meta |= {"model": wm_name(fold, s), "seed": s, "stage": "world model (predictor)", "objective": "latent MSE",
                 "checkpoint_step": ck["step"], "cumulative_flops": ck["flops"]["train"], "stage_fraction": 1.0,
                 "mode": "train", "precision": "bf16 autocast forward, fp32 parameter gradients, fp64 Gram"}
        params = list(pred.parameters())
        groups["transformer"] = (params, blocks_of(pred.named_parameters(), pred_block)[0])
        nrow = args.native_rows

        def fn(seed):
            if sampler == "native":                            # the predictor's own batch: random stock-days
                g = torch.Generator().manual_seed(seed)
                rows = torch.randint(pr.A.n, (nrow,), generator=g).to(dev)
                days = None
            else:
                days = pr.draw_days(seed, B, sampler == "replace")
                rows, _ = pr.A.rows_of(days)
            for p in params:
                p.grad = None
            loss = pr.mse_grad(pred, rows, nrow if sampler == "native" else pr.CH)
            return {"A": (loss, {"transformer": flat(params)})}, days, len(rows)
        meta["batch_size_native"] = nrow if sampler == "native" else None
        meta["mse_chunk"] = nrow if sampler == "native" else pr.CH
    elif cond in ("B", "P", "F"):
        s = int(ckname[1:])
        if cond == "F":
            model, norm, ck = fresh_head_on_wm(pr, fold, s, dev)
            meta |= {"model": f"{wm_name(fold, s)} + a fresh supervised head (seed {s})", "stage": "world model (final), "
                     "fresh head", "checkpoint_step": ck["step"], "cumulative_flops": ck["flops"]["train"],
                     "stage_fraction": 1.0}
        elif cond == "B":
            model, norm, ck, res = load_sup(fold, s, dev)
            meta |= {"model": sup_name(fold, s), "stage": "supervised (final)", "checkpoint_step": ck["step"],
                     "cumulative_flops": res["spent"]["flops"], "stage_fraction": 1.0}
        else:
            model, norm, ck = load_init(fold, s, dev)
            meta |= {"model": f"init seed {s} (train_sharpe_transformer.py / train_wm_latent.py)", "stage": "init",
                     "checkpoint_step": 0, "cumulative_flops": 0.0, "stage_fraction": 0.0}
        meta |= {"seed": s, "mode": opt.get("mode", "train"), "objective": "net Sharpe (15-minute windows)",
                 "precision": "bf16 autocast backbone, fp32 head, fp64 window profits, fp64 Gram"}
        meter.watch(model.pred)
        mods = [model]
        hp = [*model.lin.parameters(), *model.net.parameters()]
        pp = list(model.pred.parameters())
        groups["transformer"] = (pp, blocks_of(model.pred.named_parameters(), pred_block)[0])
        groups["head"] = (hp, blocks_of([(f"lin.{n}", p) for n, p in model.lin.named_parameters()]
                                        + [(f"net.{n}", p) for n, p in model.net.named_parameters()],
                                        lambda n: "lin" if n.startswith("lin") else f"net{n.split('.')[1]}")[0])
        head = SizerHead(model, norm, efq)
        mode = meta["mode"]

        nrow = args.native_rows
        if sampler == "native":                                # P / F on the predictor's own batch: the MSE alone
            assert cond != "B", "sampler=native: the latent MSE's own batch (P or F)"
            meta |= {"batch_size_native": nrow, "mse_chunk": nrow, "objective": "latent MSE"}

        def fn(seed):
            if sampler == "native":                            # nrow random stock-days, one pass (train_wm_latent.py's)
                g = torch.Generator().manual_seed(seed)
                rows = torch.randint(pr.A.n, (nrow,), generator=g).to(dev)
                for p in pp:
                    p.grad = None
                loss = pr.mse_grad(model.pred, rows, nrow)
                return {f"{cond}_mse": (loss, {"transformer": flat(pp)})}, None, len(rows)
            days = pr.draw_days(seed, B, sampler == "replace")
            for p in [*pp, *hp]:
                p.grad = None
            loss, ml, mg = pr.sharpe_grad(model.pred, head, days, efq, mode, True, mse=cond != "B")
            r = {cond if cond == "B" else f"{cond}_sharpe": (loss, {"transformer": flat(pp), "head": flat(hp)})}
            if cond != "B":
                r[f"{cond}_mse"] = (ml, {"transformer": torch.cat([g.flatten() for g in mg])})
            return r, days, None
    elif cond in ("R", "R0"):
        s = int(ckname[1:])
        pred, lin, ck = load_ret(fold, s, dev, init=cond == "R0")
        meter.watch(pred)
        mods = [pred, lin]
        pp, hp = list(pred.parameters()), list(lin.parameters())
        groups["transformer"] = (pp, blocks_of(pred.named_parameters(), pred_block)[0])
        groups["head"] = (hp, blocks_of([(f"lin.{n}", p) for n, p in lin.named_parameters()], lambda n: "lin")[0])
        meta |= {"model": fr_name(fold, s), "seed": s, "stage": "frozen return model (final)",
                 "objective": "pairwise rank loss of the traded return", "checkpoint_step": ck["step"],
                 "cumulative_flops": ck["flops"]["train"], "stage_fraction": 1.0, "mode": "train",
                 "precision": "bf16 autocast backbone, fp32 head, fp64 pairwise loss, fp64 Gram"}
        if cond == "R0":
            meta |= {"model": f"init seed {s} (the paired probes' untrained transformer) + a fresh linear head",
                     "stage": "frozen return model (init)", "checkpoint_step": 0, "cumulative_flops": 0.0,
                     "stage_fraction": 0.0}

        def fn(seed):
            days = pr.draw_days(seed, B, sampler == "replace")
            for p in [*pp, *hp]:
                p.grad = None
            loss = pr.rank_grad(pred, lin, days)
            return {cond: (loss, {"transformer": flat(pp), "head": flat(hp)})}, days, None
    elif cond in ("C", "C0", "E", "H", "H0"):
        w, d = (int(x) for x in ckname[1:].split("d"))
        fr = cond in ("H", "H0")                               # the policy head on the frozen return model's features
        frozen, dname = (fr_name(fold, w) if fr else wm_name(fold, w)), dec_name(fr)
        keep, res = load_dec(fold, w, fr)
        head = DecoderHead(keep, d, efq, dev, init=cond in ("C0", "H0"))
        hp = head.params()["head"]
        groups["head"] = (hp, blocks_of(head.m.named_parameters(),
                                        lambda n: "lin" if n.startswith("lin") else f"net{n.split('.')[1]}")[0])
        sd_ = res["years"][str(fold)]["seeds"][d]
        meta |= {"model": f"{frozen} + policy head seed {d} ({dname})", "seed": w, "head_seed": d,
                 "stage": "policy head (final)", "checkpoint_step": 2000, "cumulative_flops": sd_.get("flops"),
                 "flops_decoder": sd_.get("flops_decoder"), "stage_fraction": 1.0,
                 "objective": "net Sharpe (15-minute windows)",
                 "precision": "dumped float16 forecasts, fp32 head and window profits (as the decoder trainer), fp64 Gram"}
        if cond in ("C0", "H0"):
            meta |= {"model": f"{frozen} + policy head seed {d} BEFORE its first step (ridge warm start, "
                     "last layer zero)", "stage": "policy head (init)", "checkpoint_step": 0,
                     "cumulative_flops": (sd_.get("flops") or 0) - (sd_.get("flops_decoder") or 0) or None,
                     "flops_decoder": 0.0, "stage_fraction": 0.0}
        mods = [head.m]
        if cond == "E":
            pred, ck = load_wm(fold, w, dev)
            meter.watch(pred)
            mods.append(pred)
            pp = list(pred.parameters())
            groups["transformer"] = (pp, blocks_of(pred.named_parameters(), pred_block)[0])
            meta |= {"mode": "eval", "precision": "bf16 autocast predictor (eval mode, as the dump), fp32 head and "
                     "window profits, fp64 Gram"}
        else:
            assert pr.dump is not None and pr.dump.wm_seed == w and pr.dump.frozen_return == fr
            pp = []
            meta["mode"] = "n/a (no backbone)"

        def fn(seed):
            days = pr.draw_days(seed, B, sampler == "replace")
            for p in [*pp, *hp]:
                p.grad = None
            if cond in ("C", "C0", "H", "H0"):
                rows, pos = pr.A.rows_of(days)
                b = decisions(pr.A, rows, pos)
                X = pr.dump_rows(days, b, rows)
                loss, _ = head_pass(X, b, len(days), efq, head, torch.float32, False)
                return {cond: (loss, {"head": flat(hp)})}, days, None
            loss, _, _ = pr.sharpe_grad(pred, head, days, efq, "eval", True, profit_dtype=torch.float32)
            return {"E": (loss, {"transformer": flat(pp), "head": flat(hp)})}, days, None
    else:
        raise SystemExit(f"unknown condition {cond}")

    name = f"{args.tag}_{cond}_{ckname}_{sampler}_B{B}_{cost_token(efq, free)}_K{K}_base{args.base}"
    if (out / f"{name}.npz").exists():
        print(f"{name}: there already", flush=True)
        return
    snap = snapshot(mods)
    accs = {}
    losses, dayss, secs, fl, nrows = {}, [], [], [], []
    t0 = time.time()
    print(f"{name}: {meta['model']}; groups " + ", ".join(f"{g} {sum(p.numel() for p in ps):,}" for g, (ps, _) in
                                                           groups.items()), flush=True)
    for k in range(K):
        t1, f0 = time.time(), meter["probe"]
        res_, days, nr = fn(args.base + k)
        restore_buffers(mods, snap)                            # a training-mode pass updates running statistics
        for c, (loss, gs) in res_.items():
            if c not in accs:
                accs[c] = {g: GS.Gram(v.numel(), K, groups[g][1])
                           for g, v in gs.items()}
            for g, v in gs.items():
                accs[c][g].add(v)
            losses.setdefault(c, []).append(loss)
        dayss.append(days.cpu().numpy() if days is not None else np.zeros(0, int))
        nrows.append(nr)
        secs.append(time.time() - t1)
        fl.append(meter["probe"] - f0)
        if k < 3 or (k + 1) % 8 == 0:
            msg = "; ".join(f"{c} loss {np.mean(v):.5g}" for c, v in losses.items())
            print(f"  draw {k + 1}/{K}: {secs[-1]:.1f}s, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB peak; {msg}",
                  flush=True)
    assert same([m for m in mods], snap), "a probe changed the weights or buffers"
    for c, acc in accs.items():
        save = {}
        summ = {}
        for g, a in acc.items():
            for blk in a.blocks:
                save[f"gram|{g}|{blk}"] = a.gram(blk)
            summ[g] = GS.summarize(a.gram(), B if sampler != "native" else nrows[0])
            summ[g]["n_params"] = a.n
            summ[g]["zero_blocks"] = [blk for blk in a.blocks if np.trace(a.gram(blk)) == 0]
            print(f"  {c} {g}: S {summ[g]['signal_power']:.4g} (se {summ[g]['signal_se']:.2g}), V "
                  f"{summ[g]['noise_power']:.4g} (se {summ[g]['noise_se']:.2g}), SNR {summ[g]['snr']:.4g} "
                  f"[{summ[g]['snr_ci_low']:.3g}, {summ[g]['snr_ci_high']:.3g}], rho_eff {summ[g]['rho_eff']:.4g}; "
                  f"{summ[g]['status']}" + (f"; exactly zero: {summ[g]['zero_blocks']}" if summ[g]["zero_blocks"] else ""),
                  flush=True)
        nm = name.replace(f"_{cond}_", f"_{c}_") if c != cond else name
        np.savez(out / f"{nm}.npz", loss=np.array(losses[c], dtype=np.float64), days=np.array(dayss),
                 seeds=np.arange(args.base, args.base + K), seconds=np.array(secs), flops=np.array(fl), **save)
        m = dict(meta) | {"cond": c, "name": nm, "summary": summ, "seconds": float(time.time() - t0),
                          "probe_flops": float(sum(fl)), "objective": "latent MSE" if c in ("A", "P_mse") else
                          meta["objective"], "groups": {g: {"n": a.n, "blocks": a.blocks} for g, a in acc.items()},
                          "day_stems": pr.stems}
        if c == "P_mse":
            m["groups"] = {"transformer": m["groups"]["transformer"]}
        (out / f"{nm}.json").write_text(json.dumps(m, indent=1, default=str))
        if B >= args.save_mean_from:
            torch.save({g: a.mean() for g, a in acc.items()}, out / f"{nm}_mean.pt")
        print(f"  -> {out / nm}.npz ({time.time() - t0:.0f}s)", flush=True)
    del accs
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
