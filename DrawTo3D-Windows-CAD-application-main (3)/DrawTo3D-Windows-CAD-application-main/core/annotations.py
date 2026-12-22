"""Dimension annotations for the 3D view, laid out like a dimensioned CAD sketch.

Everything lies in the plane of the half profile and is expressed as (z, r): z along the axis,
r up from it.  Widths go above the part, diameters to its right, radii / chamfers / angles to
its left with a leader.  Pure geometry: no Qt, no VTK.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

Pt = tuple[float, float]


@dataclass
class Placed:
    """A drawing dimension tied to the geometry it belongs to (solved model coordinates)."""

    kind: str  # diameter | linear | radius | chamfer | angle
    raw: str  # text on the drawing
    a: float = 0.0  # diameter: r;  linear: first z
    b: float = 0.0  # linear: second z
    value: float = 0.0  # radius / chamfer leg / angle as built
    points: list[Pt] = field(default_factory=list)  # radius / chamfer / angle: places on the profile
    angle_deg: float = 45.0  # chamfer
    reference: bool = False  # only checked, did not drive the model (shown grey)
    index: int = -1  # position in the drawing's dimension list
    text: str = ""  # shown on the model; empty = the model's own value


@dataclass
class Label:
    text: str
    at: Pt  # middle of the base line
    vertical: bool = False  # reads upwards (diameters)


@dataclass
class DimShape:
    raw: str
    reference: bool
    lines: list[tuple[Pt, Pt]]
    arrows: list[tuple[Pt, Pt]]  # (tip, unit direction the arrow points in)
    label: Label


@dataclass
class Layout:
    shapes: list[DimShape]
    text_height: float
    centre_lines: list[tuple[Pt, Pt]]
    profile: list[list[Pt]]


def fmt(v: float) -> str:
    """Two decimals like a CAD sketch; a third only when the value needs it (39.965)."""
    return f"{v:.2f}" if abs(v - round(v, 2)) < 5e-4 else f"{v:.3f}"


def printed_text(raw: str, kind: str, value: float, limit_pair: bool, angle_deg: float | None = None) -> str:
    """The dimension as the sheet prints it, digit for digit.  Where the sheet prints only two
    limits, the value that was built comes first: "Ø54.97 (54.98/54.96)"."""
    raw = re.sub(r"[\x00-\x08]", "", raw.replace("\x01#", "±"))  # symbol-font codes
    raw = re.sub(r"\s+", " ", raw).strip()
    if not limit_pair:
        return raw if kind != "diameter" or re.search(r"[Ø⌀øΦφ]|\bDIA", raw) else f"Ø{raw}"
    nums = re.search(r"(\d*[.,]?\d+)\D*?/\D*?(\d*[.,]?\d+)", raw)
    if not nums:
        return raw
    nd = max(len(re.split(r"[.,]", n)[1]) if re.search(r"[.,]", n) else 0 for n in nums.groups())
    while nd < 6 and abs(value - round(value, nd)) > 1e-7:
        nd += 1
    v = f"{value:.{nd}f}"
    if "," in nums.group(1):
        v = v.replace(".", ",")
    count = re.match(r"\d+\s*[xX]\s", raw)
    sign = {"diameter": "Ø", "radius": "R"}.get(kind, "")
    tail = {"angle": "°", "chamfer": f" × {angle_deg or 45:g}°"}.get(kind, "")
    return f"{count.group(0) if count else ''}{sign}{v}{tail} ({nums.group(1)}/{nums.group(2)})"


def text_width(text: str, h: float) -> float:
    return 0.72 * h * len(text)


def _arc_points(start, mid, end, centre, n=16) -> list[Pt]:
    cz, cr = centre
    r = math.dist(start, centre)
    a0, am, a1 = (math.atan2(p[1] - cr, p[0] - cz) for p in (start, mid, end))
    sweep = (a1 - a0) % (2 * math.pi)
    if (am - a0) % (2 * math.pi) > sweep:
        sweep -= 2 * math.pi
    return [(cz + r * math.cos(a0 + sweep * i / n), cr + r * math.sin(a0 + sweep * i / n)) for i in range(n + 1)]


def layout(segments, placed: list[Placed]) -> Layout:
    profile = [
        _arc_points(s.start, s.mid, s.end, s.center) if s.kind == "arc" and s.mid and s.center else [s.start, s.end]
        for s in segments
    ]
    pts = [p for line in profile for p in line]
    z0, z1 = min(p[0] for p in pts), max(p[0] for p in pts)
    top = max(p[1] for p in pts)
    h = 0.036 * max(2 * top, z1 - z0)  # text height
    gap = 0.4 * h  # extension line starts this far from the part
    arrow = 1.1 * h
    shapes: list[DimShape] = []

    def top_at(z):
        """Highest profile point at this axial position."""
        r = [p[1] for p in pts if abs(p[0] - z) < 1e-3]
        return max(r) if r else top

    def right_at(r):
        z = [p[0] for p in pts if abs(p[1] - r) < 1e-3]
        return max(z) if z else z1

    # ---- widths: stacked above, the shortest nearest to the part
    rows: list[list[tuple[float, float]]] = []
    seen: set = set()
    for p in sorted((p for p in placed if p.kind == "linear"), key=lambda p: (abs(p.b - p.a), p.reference)):
        a, b = sorted((p.a, p.b))
        key = (round(a, 3), round(b, 3))
        if b - a < 1e-6 or key in seen:
            continue
        seen.add(key)
        text = p.text or fmt(b - a)
        w = text_width(text, h)
        inside = b - a >= max(2.6 * arrow, 1.1 * w)
        mid = (a + b) / 2
        lo, hi = (a, b) if inside else (min(a - 2.2 * arrow, mid - w / 2), max(b + 2.2 * arrow, mid + w / 2))
        row = next(
            (i for i, used in enumerate(rows) if all(hi + 0.5 * h < u0 or lo - 0.5 * h > u1 for u0, u1 in used)), len(rows)
        )
        if row == len(rows):
            rows.append([])
        rows[row].append((lo, hi))
        y = top + 2.2 * h + 2.1 * h * row
        lines = [((z, top_at(z) + gap), (z, y + 0.5 * h)) for z in (a, b)]
        if inside:
            lines.append(((a, y), (b, y)))
            arrows = [((a, y), (-1.0, 0.0)), ((b, y), (1.0, 0.0))]
        else:
            lines += [((a - 2.2 * arrow, y), (a, y)), ((a, y), (b, y)), ((b, y), (b + 2.2 * arrow, y))]
            arrows = [((a, y), (1.0, 0.0)), ((b, y), (-1.0, 0.0))]
        shapes.append(DimShape(p.raw, p.reference, lines, arrows, Label(text, (mid, y + 0.3 * h))))

    # ---- diameters: to the right, the smallest nearest to the part
    col = 0
    seen = set()
    for p in sorted((p for p in placed if p.kind == "diameter"), key=lambda p: (p.a, p.reference)):
        if p.a < 1e-6 or round(p.a, 3) in seen:
            continue
        seen.add(round(p.a, 3))
        r = p.a
        text = p.text or "Ø" + fmt(2 * r)
        x = z1 + 3.2 * h + 2.4 * h * col
        col += 1
        zr = right_at(r) + gap
        lines = [((zr, r), (x + 0.5 * h, r)), ((zr, -r), (x + 0.5 * h, -r))]
        if 2 * r >= 2.6 * arrow:
            lines.append(((x, -r), (x, r)))
            arrows = [((x, r), (0.0, 1.0)), ((x, -r), (0.0, -1.0))]
        else:
            lines.append(((x, -r - 2.2 * arrow), (x, r + 2.2 * arrow)))
            arrows = [((x, r), (0.0, -1.0)), ((x, -r), (0.0, 1.0))]
        shapes.append(DimShape(p.raw, p.reference, lines, arrows, Label(text, (x - 0.3 * h, 0.0), vertical=True)))

    # ---- radii, chamfers, angles: labels in a column on the left, leaders to the profile
    notes = []
    seen = set()
    for p in placed:
        if p.kind not in ("radius", "chamfer", "angle") or not p.points:
            continue
        tip = min(p.points, key=lambda q: (round(q[0], 3), -q[1]))  # the leftmost place: shortest leader
        text = (
            p.text
            or {"radius": f"R{fmt(p.value)}", "chamfer": f"{fmt(p.value)} × {p.angle_deg:g}°", "angle": f"{fmt(p.value)}°"}[
                p.kind
            ]
        )
        if (text, tip) not in seen:
            seen.add((text, tip))
            notes.append((tip, text, p))
    y = math.inf
    for tip, text, p in sorted(notes, key=lambda n: (-n[0][1], n[0][0])):
        y = min(y - 2.0 * h, tip[1] + 0.3 * h)
        w = text_width(text, h)
        x1 = z0 - 2.6 * h  # the shelf under the text ends here
        d = math.dist((x1, y), tip)
        u = ((tip[0] - x1) / d, (tip[1] - y) / d)
        lines = [((x1 - w, y), (x1, y)), ((x1, y), tip)]
        shapes.append(DimShape(p.raw, p.reference, lines, [(tip, u)], Label(text, (x1 - w / 2, y + 0.3 * h))))

    span_z, reach = z1 - z0, top + 2.2 * h + 2.1 * h * len(rows) + h
    mid = (z0 + z1) / 2
    centre = [((z0 - 0.5 * span_z - 4 * h, 0.0), (z1 + 4 * h + 2.4 * h * col, 0.0)), ((mid, -top - 3 * h), (mid, reach))]
    return Layout(shapes, h, centre, profile)
