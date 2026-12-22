"""When the Ø texts of a sheet cannot be read: measure the section itself.

The outline gives every diameter and length.  Numbers found anywhere on the sheet that agree with a measured
size are offered as its printed value.  Every size is marked unclear, so the user confirms or corrects it.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from core.analysis.dim_parse import DimCandidate, DimKind, ParsedDim, normalise
from core.choices import MEASURED
from core.models.drawing import Page, TextSpan

log = logging.getLogger(__name__)


@dataclass
class Number:
    value: float
    tol: float | None  # ± printed behind it
    weight: float  # how much it looks like a size


def printed_numbers(page: Page) -> list[Number]:
    """Numbers on the sheet, also those whose Ø sign or tolerance could not be read."""
    out: dict[float, Number] = {}
    for t in page.texts:
        s = normalise(t.text).replace("O", "0")
        for m in re.finditer(r"(?<![\d.\-])(\d{1,3}(?:\.\d{1,3})?)(?!\d|\.\d)(?:\s*±\s*(\d?\.\d+))?", s):
            v = float(m.group(1))
            if v < 1 or len(s) > 24:
                continue
            exact = "." in m.group(1)
            w = 1.5 if m.group(2) else 1.0 if exact else 0.25
            tol = float(m.group(2)) if m.group(2) else None
            if v not in out or out[v].weight < w:
                out[v] = Number(v, tol, w)
    return list(out.values())


def agreeing(size: float, numbers: list[Number], reach: float) -> Number | None:
    """The printed number a measured size stands for."""
    near = [n for n in numbers if abs(n.value - size) <= reach and n.weight >= 1 or abs(n.value - size) <= reach / 3]
    return min(near, key=lambda n: abs(n.value - size) / n.weight) if near else None


def agreement(diameters, lengths, numbers: list[Number], reach=lambda v: 0.08 + 0.004 * v) -> float:
    """How well a view at some scale explains the numbers on the sheet."""
    score = 0.0
    for sizes, factor in ((diameters, 3), (lengths, 1)):
        hit = {n.value: n.weight for v in sizes if v > 3 and (n := agreeing(v, numbers, reach(v)))}
        score += factor * sum(hit.values())
    return score


def odd_scales(diameters, lengths, numbers: list[Number]) -> list[float]:
    """Scales at which a diameter and a length both agree closely with printed sizes."""
    sure = [n.value for n in numbers if n.weight >= 1 and n.value > 5]
    of_d = {d / v for d in diameters if d > 5 for v in sure}
    of_l = np.array([x / v for x in lengths if x > 3 for v in sure])
    return [k for k in of_d if len(of_l) and np.min(np.abs(of_l / k - 1)) < 0.004]


def measured_dimension(kind: DimKind, size: float, numbers: list[Number], coarse: bool) -> DimCandidate:
    """A size taken from the outline, worded for the table in which the user confirms it."""
    n = agreeing(size, numbers, (0.25 if coarse else 0.12) + 0.006 * size)
    value = n.value if n else round(size, 1 if coarse else 2)
    sign = "Ø" if kind == DimKind.DIAMETER else ""
    raw = f"{sign}{value:g}" + (f"±{n.tol:g}" if n and n.tol else "")
    seen = f"{n.value:g} is printed on the sheet" if n else "no printed number was recognised for it"
    pd = ParsedDim(kind=kind, value=value)
    if n and n.tol:
        pd.lower, pd.upper = value - n.tol, value + n.tol
    doubt = f"{MEASURED} as {size:.2f}; {seen}"
    span = TextSpan(text=raw, bbox=(0, 0, 0, 0), origin=(0, 0), doubt=doubt)
    return DimCandidate(raw=raw, bbox=(0, 0, 0, 0), parsed=pd, confidence=0.5, spans=[span])


def levels(poly) -> tuple[np.ndarray, np.ndarray]:
    """Radii and axial positions of the straight sides of a half profile (drawing units)."""
    pts = np.array(poly.exterior.coords)
    step = np.abs(np.diff(pts, axis=0))
    along, across = (step[:, 1] < 0.05) & (step[:, 0] > 0.8), (step[:, 0] < 0.05) & (step[:, 1] > 0.8)
    return _merge(pts[:-1][along, 1]), _merge(pts[:-1][across, 0])


def _merge(v: np.ndarray, tol: float = 0.3) -> np.ndarray:
    out: list[list[float]] = []
    for x in sorted(v):
        if out and x - out[-1][-1] < tol:
            out[-1].append(x)
        else:
            out.append([x])
    return np.array([np.mean(g) for g in out])
