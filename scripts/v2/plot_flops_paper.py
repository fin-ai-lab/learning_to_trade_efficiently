"""What the paper's figure scripts share: the repository's root and the text width of the paper's template.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "plots")]

WIDTH = 5.5                                                    # the paper's text width in inches (its template)
