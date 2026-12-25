"""Reading a day of the 1 Hz day store, and the pieces an encoder's input is assembled from.

    open_day      a day's record, its features read from the zstd-compressed copy when there is one
    _info_token   the information token of a view: its normalisers and its place in the session, 11 numbers
    assemble      (n, 9, L) market channels + (n, 11) information token -> the (n, 20, L) input the backbone reads
"""

from __future__ import annotations

import io

from pathlib import Path

import numpy as np

from stable_finance.dataset.datasets.market1t import MARKET_SCHEMA
from stable_finance.dataset.datasets.market1t.views import build_norm_groups

from stable_finance.dataset.datasets.market1t.daystore import DayRecord

N_MARKET = len(MARKET_SCHEMA.columns)   # 9
N_INFO = 11                             # 2 x 4 norm groups + 3 window

# market_jepa.augmentations: the information token's constants.
_INFO_EPS = 1e-8
_INFO_SESSION = 6.5 * 3600
_NORM_GROUPS = build_norm_groups(MARKET_SCHEMA.columns)


def open_day(path) -> DayRecord:
    """A DayRecord whose features come from ``features.npy.zst`` when present.

    The compressed copy is ~1/8 the bytes, and reading the raw 550 MB
    ``features.npy`` per day is what bounds a pass over the store on a slow
    disk (workers sat in IO wait at ~80 s a month). Decompressing in memory
    costs CPU, which the pass has to spare. Byte-for-byte the same array:
    the .zst is a zstd of the .npy file (stable_finance daystore.compress_file),
    and the size is checked against the record's own meta.
    """
    import zstandard

    day = DayRecord(path)
    zst = Path(path) / "features.npy.zst"
    if zst.is_file():
        raw = zstandard.ZstdDecompressor().decompress(
            zst.read_bytes(), max_output_size=int(day.meta["features_bytes"]))
        if len(raw) != int(day.meta["features_bytes"]):
            raise ValueError(f"{path}: decompressed {len(raw)} bytes, meta says {day.meta['features_bytes']}")
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        if arr.shape != (day.n_tickers, len(day.columns), day.rows):
            raise ValueError(f"{path}: features shape {arr.shape}")
        day._features = arr
    return day


def _info_token(stats: np.ndarray, tod_start: int, agg: int, n_tokens: int) -> np.ndarray:
    K = stats.shape[0]
    mean, scale = stats[:, :, 0], stats[:, :, 1]
    norm = np.empty((K, 2 * stats.shape[1]), dtype=np.float64)
    norm[:, 0::2] = np.sign(mean) * np.log1p(np.abs(mean))
    norm[:, 1::2] = np.log(scale + _INFO_EPS)
    end = tod_start + n_tokens * agg
    win = np.array([tod_start / _INFO_SESSION, end / _INFO_SESSION,
                    np.log(max(float(agg), _INFO_EPS))])
    return np.concatenate([norm, np.broadcast_to(win, (K, 3))], axis=1).astype(np.float32)


def assemble(market, info):
    """``(n, 9, L)`` + ``(n, 11)`` -> the ``(n, 20, L)`` backbone input (numpy or torch)."""
    if isinstance(market, np.ndarray):
        x = np.zeros((market.shape[0], N_MARKET + N_INFO, market.shape[-1]), np.float32)
    else:
        import torch
        x = torch.zeros((market.shape[0], N_MARKET + N_INFO, market.shape[-1]),
                        dtype=torch.float32, device=market.device)
    x[:, :N_MARKET] = market
    x[:, N_MARKET:, -1] = info
    return x
