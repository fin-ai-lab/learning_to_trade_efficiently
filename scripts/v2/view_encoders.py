"""A frozen encoder of one 15-minute view, and the view it reads.

A view is normalised by itself (stable-finance's build_cell_views over four groups: prices including bid and ask,
book sizes, volume, trade count), so its latent does not depend on the sequence it is read in and is computed once
(build_view_latents.py). Tokens are 2 s.

    ViewEncoder(".../ENCODER/last.pt")    a train_lejepa15.py checkpoint; it carries its architecture and its view
    ViewEncoder("ENCODER")                that run by its name (the name its latents are stored under):
                                          DATA/v2/lejepa15/ENCODER/last.pt

``Frames`` and ``to_frame`` belong to a variant the reported models do not use (train_lejepa15.py --norm ctx: a
view normalised by the constants of the prediction context it is read in). Its frame tables are not built by
anything in this repository.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train_wm_e2e as T  # noqa: E402

from causal_fwm.views import assemble  # noqa: E402

VIEW, AGG = 900, 2                                    # rows of a lattice view; seconds per token
OLD_ROWS = 896                                        # rows of the view an encoder reads: 448 tokens of 2 s
FRAMES = T.paths.DATA / "v2" / "view_frames"          # --norm ctx alone: rows<rows>/<date>.npz
ROLES = 3                                             # a view is read as today's, the day before's, two days before's
MINV, RMAX, SQ = 8, 8.0, 3.0                          # a frame's fewest views; the scale ratio's bound; the asinh's knee
XMAX = 50.0                                           # a framed view's values' bound (a view normalised by itself: ~47)


def to_frame(v: np.ndarray, st: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Views normalised by themselves -> the views in their contexts' frames, in place: v (K, 9, L) float, st
    (K, G, 2) each view's own (mean, scale), F (K, G, 3) its frame (M, S_w, S_l). A view whose frame is NaN is
    left as it is. Returns which views were moved (K,)."""
    ok = np.isfinite(F).all((1, 2))
    if ok.any():
        for g, (cols, _) in enumerate(T._NORM_GROUPS):
            ratio = np.clip(st[ok, g, 1] / F[ok, g, 1], 1 / RMAX, RMAX)
            off = SQ * np.arcsinh((st[ok, g, 0] - F[ok, g, 0]) / (SQ * F[ok, g, 2]))
            v[np.ix_(ok, cols)] = np.clip(v[np.ix_(ok, cols)] * ratio[:, None, None] + off[:, None, None], -XMAX, XMAX)
    return ok


class Frames:
    """The frame tables of a store (nothing in this repository builds them): ``roles(date, tickers)`` gives a day's tickers their
    frame in each role. ``start`` / ``end``: no table of a day outside them is read (a training range's last day
    has no two-days-before role: its frame would hold the day after the range)."""

    def __init__(self, root=None, start: str | None = None, end: str | None = None):
        self.root = Path(root) if root else FRAMES / f"rows{OLD_ROWS}"
        self.dates = sorted(p.stem for p in self.root.glob("*.npz"))
        assert self.dates, f"no frame tables in {self.root}"
        self.pos = {d: i for i, d in enumerate(self.dates)}
        self.start, self.end = (str(start)[:10] if start else None), (str(end)[:10] if end else None)

    def roles(self, date: str, tickers) -> np.ndarray:
        """(ROLES, n, G, 3) float64: role o's frame is the table of the store's day o - 1 after ``date`` (the days
        it pools are that one and the one before it); NaN where there is none."""
        tickers = np.asarray(tickers).astype(str)
        out = np.full((ROLES, len(tickers), len(T._NORM_GROUPS), 3), np.nan)
        i = self.pos.get(str(date)[:10])
        if i is None:
            return out
        for o in range(ROLES):
            j = i + o - 1
            if not 0 <= j < len(self.dates):
                continue
            d = self.dates[j]
            if (self.start and d < self.start) or (self.end and d > self.end):
                continue
            with np.load(self.root / f"{d}.npz") as z:
                tk, fr = z["tickers"].astype(str), z["frame"]
            at = np.searchsorted(tk, tickers).clip(0, len(tk) - 1)
            hit = tk[at] == tickers
            out[o, hit] = fr[at[hit]]
        return out


def view_of(feats, idx, open_tod: int, end: int, rows: int, info: bool = True):
    """The view of rows [end - rows, end) of tickers ``idx``: market (K, 9, rows / 2) float16 and the information
    token (K, 11) float32 (zeros without ``info``)."""
    draw = T.CellDraw(anchor_tod=open_tod + end - 1, aggregation=AGG, window=rows, start_row=end - rows)
    m, st = T.build_cell_views(feats, idx, draw, groups=T._NORM_GROUPS)
    tok = T._info_token(st, open_tod + end - rows, AGG, rows // AGG)
    return m.astype(np.float16), tok if info else np.zeros_like(tok)


def to_frame_t(x, st, F):
    """to_frame on the GPU, not in place: x (n, 9, L) float32, st (n, G, 2) and F (n, G, 3) float64 -> the views in
    their frames, rounded to half precision as the trainer's are (train_lejepa15.finish)."""
    ok = torch.isfinite(F).all(-1).all(-1)
    F = torch.where(ok[:, None, None], F, torch.ones_like(F))
    ratio = (st[..., 1] / F[..., 1]).clamp(1 / RMAX, RMAX)
    off = SQ * torch.asinh((st[..., 0] - F[..., 0]) / (SQ * F[..., 2]))
    g = torch.empty(x.shape[1], dtype=torch.long, device=x.device)
    for i, (cols, _) in enumerate(T._NORM_GROUPS):
        g[cols] = i
    y = (x * ratio[:, g, None].float() + off[:, g, None].float()).clamp(-XMAX, XMAX)
    return torch.where(ok[:, None, None], y, x).half().float()


class ViewEncoder:
    def __init__(self, spec: str):
        run = T.paths.DATA / "v2" / "lejepa15" / spec / "last.pt"
        if not Path(spec).is_file() and run.is_file():
            spec = str(run)
        if Path(spec).is_file():
            ck = torch.load(spec, map_location="cpu", weights_only=False)
            arch, sd, self.name = ck["arch"], ck["backbone"], Path(spec).parent.name
            self.rows, self.info = int(ck["view"]["rows"]), bool(ck["view"]["info"])
            self.norm = ck["view"].get("norm", "self")              # "ctx": its views are in a context's frame
        else:
            raise FileNotFoundError(f"{spec}: not a train_lejepa15.py checkpoint, and no run of that name under "
                                    f"{run.parents[1]}")
        self.spec, self.d = spec, int(arch["d_embedding"])
        self.model = T.build_backbone(arch)
        self.model.load_state_dict(sd, strict=True)
        self.model.eval().requires_grad_(False)

    def to(self, dev):
        self.model.to(dev)
        return self

    def view(self, feats, idx, open_tod: int, end: int):
        """The encoder's view of the lattice view ending at row ``end``."""
        return view_of(feats, idx, open_tod, end, self.rows, self.info)

    @torch.no_grad()
    def embed(self, market, info, dev="cuda", bs: int = 4096, amp: bool = False, frame=None) -> np.ndarray:
        """(n, 9, L) float16, (n, 11) -> the pooled embeddings (n, d) float32. An encoder of views in their contexts'
        frames (norm "ctx") must be told them: ``frame`` = (st (n, G, 2), F (n, G, 3)), each view's own normaliser
        and the frame it is read in (Frames.roles; NaN: none, the view stays as it is) -- ``market`` is the views
        normalised by themselves either way. ``amp`` runs the encoder in bf16 and
        returns float16: enough for the latent's leading directions only -- these encoders' outputs have ~4 directions
        of order-one variance and a spectrum that falls by a factor of 1e6 within the next 30-60, and bf16's rounding
        is more than a tenth of the variance of all but the first 22 (warp), 55 (k2ind), 118 (multihead)."""
        assert (frame is not None) == (self.norm == "ctx"), (
            f"{self.name} reads views normalised '{self.norm}': " + ("it must be given their frames" if frame is None
                                                                   else "it takes no frame"))
        self.model.to(dev)
        out = []
        for s in range(0, len(market), bs):
            m = torch.as_tensor(market[s:s + bs]).to(dev).float()
            if frame is not None:
                m = to_frame_t(m, *(torch.as_tensor(np.asarray(a[s:s + bs]), dtype=torch.float64, device=dev)
                                    for a in frame))
            x = assemble(m, torch.as_tensor(info[s:s + bs]).to(dev))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out.append(self.model(x).float().cpu().numpy().astype(np.float16 if amp else np.float32))
        return np.concatenate(out) if out else np.zeros((0, self.d), np.float32)
