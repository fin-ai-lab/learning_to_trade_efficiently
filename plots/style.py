"""The figures' shared style (fonts and sizes) and how a figure is saved (png and pdf, tight, 300 dpi).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import matplotlib.pyplot as plt  # noqa: F401  (type-only)
    import pandas as pd

RC_PARAMS = {
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
}


def apply_style(extra: dict | None = None) -> None:
    """Apply the shared rcParams. Pass `extra` to override/add keys."""
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC_PARAMS)
    if extra:
        plt.rcParams.update(extra)


def save_figure(
    fig,
    path: str | Path,
    *,
    dpi: int = 300,
    formats: tuple[str, ...] = ("png", "pdf"),
    bbox_inches: str = "tight",
    pad_inches: float = 0.05,
) -> list[Path]:
    """Save `fig` to `path` in each of `formats` at a consistent high DPI.

    ``pad_inches=0.05`` (default) leaves a thin margin around the outermost
    artist on every side. Override per-call if a figure needs more or less
    breathing room outside the artists.

    The suffix on `path` is ignored; one file is written per entry in `formats`.
    Returns the list of written paths.
    """
    base = Path(path).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    out_paths = []
    for fmt in formats:
        out = base.with_suffix(f".{fmt}")
        fig.savefig(out, dpi=dpi, bbox_inches=bbox_inches, pad_inches=pad_inches)
        out_paths.append(out)
    return out_paths
