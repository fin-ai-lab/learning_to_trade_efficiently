"""What the trainers share: the model pieces and the return label.

    SIGReg         the Epps-Pulley statistic of random 1-D projections against N(0, 1): the encoder's regulariser
    mlp_bn         an MLP with batch norm (the encoder's projector, the predictor's output)
    Predictor      the causal transformer over a sequence of view latents: the latent predictor, the return model
                   and the supervised model's backbone
    backbone_arch  the encoder's transformer before a trainer's own options
    market_logmid  the market ETF's 1 Hz log mid-quote of a day (scripts/build_market_1hz.py)
    sup_targets    the 15-minute abnormal return of the window after a decision row, per stock
    rank_loss      RankNet on the returns of one (day, window) cell
"""

from __future__ import annotations

import json

import os
import sys

from pathlib import Path

# numpy asks for transparent huge pages for every large array; with tens of loader workers each allocating blocks
# the kernel then spends its time compacting memory (measured with 44 workers: 84% system time, 21,000 compaction
# stalls in 10 s; a third of the views a second it reaches with this set)
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

import wm15_views as W15  # noqa: E402

from causal_fwm import paths  # noqa: E402

from causal_fwm.encoders.market_jepa import build as build_backbone  # noqa: E402
from causal_fwm.views import _NORM_GROUPS, MARKET_SCHEMA, _info_token, open_day  # noqa: E402
from stable_finance.dataset.datasets.market1t.daystore import discover_days  # noqa: E402
from stable_finance.dataset.datasets.market1t.views import CellDraw, build_cell_views  # noqa: E402

COMMON5 = paths.DAYSTORE                  # the 1 Hz day store: every common stock on NYSE/AMEX/Nasdaq at $5 or more
MARKET_1HZ = paths.MARKET_1HZ
BID, ASK = MARKET_SCHEMA.index("bid_price"), MARKET_SCHEMA.index("ask_price")


# ---------------------------------------------------------------- SIGReg
class SIGReg(nn.Module):
    """Epps-Pulley statistic of random 1-D projections against N(0, 1); input (n_views, batch, dim)."""

    def __init__(self, knots: int = 17, t_max: float = 3.0, n_projections: int = 1024):
        super().__init__()
        self.n_projections = n_projections
        t = torch.linspace(0, t_max, knots)
        dt = t_max / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[[0, -1]] = dt
        phi = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), self.n_projections, device=proj.device)
        A = A / A.norm(dim=0)
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        return ((err @ self.weights) * proj.size(-2)).mean()


# ---------------------------------------------------------------- model
class PerSegment(nn.Sequential):
    """A Sequential on rows of ``segments`` concatenated vectors, applied to each one: (n, k * d_in) -> (n, k * d_out)
    (segments 1: a plain Sequential)."""
    segments = 1

    def forward(self, x):
        return super().forward(x.reshape(len(x) * self.segments, -1)).reshape(len(x), -1)


def mlp_bn(d_in, d_hid, d_out, segments: int = 1):
    """``d_hid``: the hidden width, or a list of them (a Linear, BatchNorm and GELU each)."""
    dims = [d_in, *([d_hid] if isinstance(d_hid, int) else d_hid)]
    m = PerSegment(*(x for a, b in zip(dims, dims[1:]) for x in (nn.Linear(a, b), nn.BatchNorm1d(b), nn.GELU())),
                   nn.Linear(dims[-1], d_out))
    m.segments = segments
    return m


def _angles(pos, half: int):
    """Positions (..., T) -> their angles at ``half`` frequencies (..., T, half), wavelengths 2 pi to 2 pi 10000."""
    return pos[..., None].float() * 10000.0 ** (-torch.arange(half, device=pos.device) / half)


def sinusoid(pos, width: int):
    """The sinusoidal position embedding of ``pos`` (T,): (T, width)."""
    f = _angles(pos, width // 2)
    return torch.cat([f.sin(), f.cos()], -1)


def clock(t, d, width: int):
    """Two sinusoidal embeddings side by side, (..., width): of ``t``, the time of day (in 15-minute views since
    the open: view k's middle is k + 0.5), in the first half of the dimensions, and of ``d``, how many trading days
    ago, in the second."""
    return torch.cat([sinusoid(t, width // 2), sinusoid(d, width // 2)], -1)


def rope_attn(att: nn.MultiheadAttention, h, pos):
    """Causal self-attention of ``att`` over h (b, T, width) with ROTARY position embeddings: every head's queries
    and keys are rotated by their position's angles (pos (T,)), so a score depends on the two positions through their
    difference alone. Nothing is added to the tokens."""
    b, T, w = h.shape
    q, k, v = F.linear(h, att.in_proj_weight, att.in_proj_bias).view(b, T, 3, att.num_heads, -1).permute(2, 0, 3, 1, 4)
    half = q.shape[-1] // 2
    f = _angles(pos, half)
    cos, sin = f.cos().to(q.dtype), f.sin().to(q.dtype)
    q, k = (torch.cat([x[..., :half] * cos - x[..., half:] * sin, x[..., :half] * sin + x[..., half:] * cos], -1)
            for x in (q, k))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=att.dropout if att.training else 0.0)
    return att.out_proj(o.transpose(1, 2).reshape(b, T, w))


class Predictor(nn.Module):
    """Causal transformer over a latent history -> the next latent at every position.

    ``pos``: how a token's position is told -- "learned": a learned vector per position, added to the token (at most
    ``max_len`` positions); "sin": the fixed sinusoidal embedding of its place in the sequence, added; "rope": rotary
    embeddings in every attention (rope_attn) -- relative, nothing added. The last two have no table and no longest
    sequence, and with them a token's position is its place in the sequence as it is read (after forward's ``ins``
    and ``keep``). "clock": not its place in the sequence at all but WHEN it is -- two fixed sinusoidal embeddings,
    added: of its time of day and of how many trading days ago its day is (clock; forward's ``when``), so a view on
    a shifted grid and a day with a view missing are each where the clock says.

    ``segments`` k > 1 (--local): a view's latent is k segment latents, (b, T, k * d). Every segment is a token;
    after view t the forecast of view t + 1 is read at k query tokens (a learned vector per segment plus the
    position of the segment it stands for), which see the segments of views <= t and each other -- never a later
    view, and no segment token sees a query -- so the k segments of the next view are forecast together, each at
    its own horizon, without teacher forcing inside the view."""

    def __init__(self, d=192, width=384, layers=6, heads=6, max_len=16, drop=0.1, segments=1, d_in=None,
                 missing=False, sep=False, pos="learned"):
        super().__init__()
        assert pos in ("learned", "sin", "rope", "clock") and (pos == "learned" or segments == 1)
        self.segments, self.pe = segments, pos
        self.inp = nn.Linear(d_in or d, width)                                   # d_in: what it reads, if not d wide
        if missing:                             # what stands at a position whose view does not exist (forward's miss)
            self.miss = nn.Parameter(torch.zeros(width))
        if sep:                                 # a token of its own between two stretches of views (forward's sep)
            self.sep = nn.Parameter(torch.randn(width) * 0.02)
        if pos == "learned":
            self.pos = nn.Parameter(torch.randn(max_len * segments + (segments if segments > 1 else 0), width) * 0.02)
        if segments > 1:
            self.query = nn.Parameter(torch.randn(segments, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, drop, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = mlp_bn(width, 2048, d)
        self.plain = False                      # strip_layernorms("none"): run the layers here, not nn.Transformer's

    def forward(self, z, mod=None, miss=None, last=0, sep=None, ins=None, keep=None, ins_out=False, when=None):
        """(b, T, d) -> (b, T, d). ``mod`` (b, layers, 6, width), from an ActionHead: AdaLN-zero shift / scale / gate
        of each block's attention and MLP sub-blocks; all zeros reproduces the unconditioned predictor exactly.
        ``miss`` (b, T) bool (a predictor built with ``missing``): positions with no view -- a learned vector is read
        there, not z. ``sep`` (T,) bool (built with ``sep``): positions that hold no view but the separator token, a
        learned vector (random at the start) read there in place of z -- a position of the sequence like any other.
        ``ins`` (tok (b, m, width), at (b, m) long, ok (b, m) bool): tokens that are no view, each
        read just BEFORE position ``at`` of z (several at one position: in their order; at = T: after the last);
        every later position sees it. Not ok: left out. ``keep`` (b, T) bool: the positions of z that are read; the
        others are left out (the sequence closes up over them). The output is that of the T positions of z (of a
        position left out: meaningless), and with ``ins_out`` also that of the m tokens, (b, m, d).
        ``when`` (pos = "clock"): (t, d), each (b, T) or (T,) -- every position's time of day, in 15-minute views
        since the open (a view: its middle), and how many trading days ago its day is; ``ins`` is then
        (tok, at, ok, t, d), with the tokens' own (b, m): ``at`` still says where in the order each is read.
        ``last`` n: the output at the last n positions alone, (b, n, d) -- the positions before them are context,
        and the output head (its BatchNorm's statistics) never sees them."""
        b, T, _ = z.shape
        k = self.segments
        n = T * k
        m, went, rot = 0, None, None
        if k > 1:
            h = self.inp(z.reshape(b, n, -1)) + self.pos[:n]
            q = self.query.repeat(T, 1) + self.pos[k:n + k]                      # the segments of the next view
            h = torch.cat([h, q.expand(b, -1, -1)], 1)
            v = torch.arange(n, device=z.device) // k                            # each token's view
            see = v[:, None] >= v[None, :]                                       # its own view's segments and earlier
            ok = torch.cat([torch.cat([see, torch.zeros_like(see)], 1),          # segments see no query
                            torch.cat([see, v[:, None] == v[None, :]], 1)])      # queries: those of their own view
            mask = torch.zeros(ok.shape, device=z.device).masked_fill(~ok, float("-inf"))
        else:
            h = self.inp(z)
            if miss is not None:
                h = torch.where(miss[..., None], self.miss.to(h.dtype), h)
            if sep is not None:
                h = torch.where(sep[:, None], self.sep.to(h.dtype), h)
            if self.pe == "learned":
                h = h + self.pos[:T]
            if self.pe == "clock":
                h = h + clock(*when, h.shape[-1]).to(h.dtype)
            if ins is not None or keep is not None:                              # sorted into the order they are read
                key = 2 * torch.arange(T, device=z.device).expand(b, T) + 1      # in; what is left out goes last,
                if keep is not None:                                             # where nothing read attends to it
                    key = torch.where(keep, key, 2 * T + 3)
                if ins is not None:
                    tok, at, ok, *w = ins
                    m = tok.shape[1]
                    if self.pe == "learned":
                        tok = tok + self.pos[at]
                    if self.pe == "clock":
                        tok = tok + clock(*w, tok.shape[-1]).to(tok.dtype)
                    key = torch.cat([key, torch.where(ok, 2 * at, 2 * T + 3)], 1)
                    h = torch.cat([h, tok.to(h.dtype)], 1)
                order = key.argsort(dim=1, stable=True)
                h = h.gather(1, order[..., None].expand(-1, -1, h.shape[-1]))
                went = order.argsort(1)[..., None].expand(-1, -1, h.shape[-1])   # where each token is now
            place = torch.arange(T + m, device=z.device)
            if self.pe == "sin":
                h = h + sinusoid(place, h.shape[-1]).to(h.dtype)
            rot = place if self.pe == "rope" else None
            mask = torch.triu(torch.full((T + m, T + m), float("-inf"), device=z.device), 1)
        if mod is None and self.plain:
            mod = h.new_zeros(b, len(self.tr.layers), 6, 1)                      # zeros: the unconditioned block
        if mod is None and rot is None:
            h = self.tr(h, mask=mask, is_causal=k == 1)
        else:
            for i, layer in enumerate(self.tr.layers):
                h = adaln_block(layer, h, None if mod is None else mod[:, i], mask, rot)
        hi = None
        if went is not None:
            hi = h.gather(1, went[:, T:]) if ins_out else None
            h = h.gather(1, went[:, :T])
        if last:
            h, T, n = h[:, -last:], last, last
        h = self.norm(h)[:, -n:]                                                 # k > 1: the queries
        o = self.out(h.reshape(b * n, -1)).reshape(b, T, -1)
        return o if hi is None else (o, self.out(self.norm(hi).reshape(b * m, -1)).reshape(b, m, -1))


def adaln_block(layer: nn.TransformerEncoderLayer, x, m, mask, rot=None):
    """A pre-norm TransformerEncoderLayer with its two sub-blocks modulated: m (b, 6, width) (None: not modulated).
    ``rot``: the positions, for rotary embeddings in a causal attention (rope_attn)."""
    sh1, sc1, g1, sh2, sc2, g2 = (0.0,) * 6 if m is None else (m[:, j, None] for j in range(6))
    h = layer.norm1(x) * (1 + sc1) + sh1
    a = (layer.self_attn(h, h, h, attn_mask=mask, need_weights=False)[0] if rot is None
         else rope_attn(layer.self_attn, h, rot))
    x = x + (1 + g1) * layer.dropout1(a)
    h = layer.norm2(x) * (1 + sc2) + sh2
    return x + (1 + g2) * layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(h)))))


# The transformer encoder before a trainer's own options (train_lejepa15.py sets the patch, the depth and the width):
# 9 market channels and the 11 constants of the information token in, sinusoidal positions.
_BASE_ARCH = """
{"config": {"cls_pos": "own", "drop_path_rate": 0.1, "hidden_size": 192, "intermediate_size": 768,
            "layer_norm_eps": 1e-12, "num_attention_heads": 3, "num_hidden_layers": 12, "patch_embed_identity": false,
            "patch_size": 8, "pos_embed": "sinusoidal", "pos_init_std": 0.02, "rescale_residual_init": false},
 "n_features": 20, "n_info_channels": 11, "state_token": false, "diff_channels": false, "d_embedding": 192,
 "pool": "last", "max_seq_len": 2048, "causal": false}
"""


def backbone_arch(patch_size=None, pool=None, embed_dim=None) -> dict:
    arch = json.loads(_BASE_ARCH)
    if patch_size:
        arch["config"]["patch_size"] = patch_size
    if pool:
        arch["pool"] = pool
    if embed_dim:
        arch["d_embedding"] = embed_dim
    return arch


OPTS = {"sup": False, "rank": False, "target": "vwap", "book": False}   # --objective sup, --sup-loss, --sup-target, --book
_MKT = {}


def market_logmid(date: str):
    """VTI's 1 Hz log mid for ``date`` on the day-store grid (forward-filled), or None."""
    if not _MKT:
        _MKT["dates"] = {d: i for i, d in enumerate(np.load(f"{MARKET_1HZ}_dates.npy"))}
        _MKT["lm"] = np.load(f"{MARKET_1HZ}_logmid.npy", mmap_mode="r")
    i = _MKT["dates"].get(date)
    if i is None:
        return None
    x = np.asarray(_MKT["lm"][i], np.float64)
    ok = np.isfinite(x)
    if not ok.any():
        return None
    src = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(src, out=src)
    x = x[src]
    x[:np.argmax(ok)] = np.nan
    return x


VWAP_C, VOL_C = MARKET_SCHEMA.index("vwap_all"), MARKET_SCHEMA.index("volume")
W_MEAS = 60                                                         # the VWAP measurement window (s)


def _window_vwap(feats, idx, lo: int, hi: int) -> np.ndarray:
    """Volume-weighted vwap_all over rows [lo, hi) per ticker (build_event_views.vwap); NaN without trades."""
    p = np.asarray(feats[idx, VWAP_C, lo:hi], np.float64)
    v = np.nan_to_num(np.asarray(feats[idx, VOL_C, lo:hi], np.float64))
    ok = np.isfinite(p) & (v > 0)
    w = np.where(ok, v, 0.0)
    with np.errstate(all="ignore"):
        return np.where(w.sum(-1) > 0, (np.where(ok, p, 0.0) * w).sum(-1) / w.sum(-1), np.nan)


def sup_targets(feats, idx, t: int, n_ctx: int, mkt, raw: bool = False):
    """The supervised target for anchor row t, in units of the context's 15-min volatility, clipped at +-5.

    OPTS["target"] == "vwap" (default): the denoised 15-min abnormal return of the multihead's return_900 --
    log VWAP over rows [t + 900, t + 960) minus log VWAP over [t, t + 60) (volume-weighted vwap_all), minus VTI's
    over the same two windows (mean 1 Hz log mid); volatility: std of the context's 1-min VWAP log returns
    (45 minutes) x sqrt(15). NaN without trades in either window, past the close, or with < 10 minute returns.
    "mid": the 1 Hz mid log return over rows [t - 1, t + 899] minus VTI's, over the std of 1-s mid returns x
    sqrt(900) (the first ctx15 runs). Floor 1 bp on the volatility. ``raw``: also return the unscaled return."""
    idx = np.asarray(idx)
    n = len(idx)
    with np.errstate(all="ignore"):
        if OPTS.get("target", "vwap") == "vwap":
            H = W15.VIEW
            if t + H + W_MEAS > feats.shape[-1] or mkt is None:
                r = np.full(n, np.nan)
            else:
                r = np.log(_window_vwap(feats, idx, t + H, t + H + W_MEAS) / _window_vwap(feats, idx, t, t + W_MEAS))
                r = r - (np.mean(mkt[t + H:t + H + W_MEAS]) - np.mean(mkt[t:t + W_MEAS]))
            lo = t - n_ctx * W15.VIEW
            m = np.stack([_window_vwap(feats, idx, lo + 60 * k, lo + 60 * (k + 1)) for k in range(n_ctx * 15)], 1)
            d = np.diff(np.log(m), axis=1)
            vol = np.where(np.isfinite(d).sum(1) >= 10, np.nanstd(d, axis=1), np.nan) * np.sqrt(15)
        else:
            lo = max(t - n_ctx * W15.VIEW - 1, 0)                  # row -1 does not exist at the first anchor
            b = np.asarray(feats[idx, BID, lo:t + W15.VIEW], np.float64)
            a = np.asarray(feats[idx, ASK, lo:t + W15.VIEW], np.float64)
            lm = np.where((b > 0) & (a > b), np.log((a + b) / 2), np.nan)
            c = t - 1 - lo                                         # column of row t - 1
            r = lm[:, -1] - lm[:, c]
            r = r - (mkt[t + W15.VIEW - 1] - mkt[t - 1]) if mkt is not None else np.full(n, np.nan)
            vol = np.nanstd(np.diff(lm[:, :c + 1], axis=1), axis=1) * np.sqrt(W15.VIEW)
        y = np.clip(r / np.maximum(vol, 1e-4), -5, 5).astype(np.float32)
    return (y, r) if raw else y


def rank_loss(p, y, cells=None):
    """RankNet: softplus(-(p_i - p_j)) over the
    pairs with y_i > y_j -- within a (date, anchor) cell when ``cells`` is given, else every pair of the batch."""
    dt = y[:, None] - y[None, :]
    mask = dt > 0
    if cells is not None:
        mask = mask & (cells[:, None] == cells[None, :])
    if not mask.any():
        return p.sum() * 0.0
    return F.softplus(-(p[:, None] - p[None, :])[mask]).mean()
