"""Renders LaTeX equations (matplotlib mathtext subset) to PNG images for the PDF and Word papers.
Equations that matplotlib cannot parse are rejected, so a broken formula never reaches a paper."""
from __future__ import annotations

import hashlib
from pathlib import Path

from core.config import OUTPUT_DIR

EQ_DIR = OUTPUT_DIR / "equations"


def _mt():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import mathtext, rcParams
    rcParams["mathtext.fontset"] = "stix"     # Times-like, matches the IEEE body font
    return mathtext


def render(latex: str, dpi: int = 300) -> str | None:
    """PNG path for the equation, or None if it cannot be parsed."""
    EQ_DIR.mkdir(parents=True, exist_ok=True)
    f = EQ_DIR / (hashlib.sha1(f"{latex}|{dpi}".encode()).hexdigest()[:16] + ".png")
    if f.exists():
        return str(f)
    try:
        _mt().math_to_image(f"${latex}$", str(f), dpi=dpi, format="png")
    except Exception:
        if f.exists():
            f.unlink()
        return None
    return str(f)


def valid(latex: str) -> bool:
    return bool(latex and latex.strip()) and render(latex, dpi=72) is not None


def size_pt(path: str, dpi: int = 300) -> tuple[float, float]:
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    return w * 72 / dpi, h * 72 / dpi
