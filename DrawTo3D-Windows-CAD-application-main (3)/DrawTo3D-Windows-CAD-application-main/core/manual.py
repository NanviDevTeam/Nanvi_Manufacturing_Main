"""A part entered by hand: steps outside and inside, and holes beside the axis.

The way to a model when a sheet cannot be read.  Nothing here is compared with the drawing, and the result says so.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from core.models.recipe import Cut, PartFamily, PartRecipe, ProfileSegment, RevolvedPart

NOT_COMPARED = "The part was entered by hand. It was not compared with the drawing."


class InputError(ValueError):
    """The entered sizes do not describe a part; the text says what to change."""


@dataclass
class PartInput:
    outside: list[tuple[float, float]]  # (Ø, length) from the left end
    inside: list[tuple[float, float]] = field(default_factory=list)  # the same; Ø 0 = solid there
    bore_offset: float = 0.0
    cuts: list[Cut] = field(default_factory=list)
    edges: dict[str, tuple[str, float]] = field(default_factory=dict)  # "left"/"right": ("round" or "chamfer", size)

    @property
    def length(self) -> float:
        return sum(n for _, n in self.outside)


def check(p: PartInput) -> None:
    if not p.outside:
        raise InputError("Enter at least one outside step: its Ø and its length.")
    for d, n in p.outside:
        if not (d > 0 and n > 0):
            raise InputError("Every outside step needs a Ø and a length greater than 0.")
    if any(d < 0 or n <= 0 for d, n in p.inside):
        raise InputError("Every inside step needs a length greater than 0 (Ø 0 means solid).")
    if sum(n for _, n in p.inside) > p.length + 1e-6:
        raise InputError(f"The inside steps are longer than the part ({p.length:g} mm).")
    ends = _ends(p.outside)
    for (a, b), (d, _) in zip(_ends(p.inside), p.inside, strict=True):
        for (u, v), (big, _) in zip(ends, p.outside, strict=True):
            if d and min(b, v) - max(a, u) > 1e-6 and abs(p.bore_offset) + d / 2 >= big / 2 - 1e-6:
                raise InputError(f"The bore Ø{d:g} does not fit inside the step Ø{big:g}.")
    for end, (_, size) in p.edges.items():
        d, n = p.outside[0 if end == "left" else -1]
        both = sum(s for _, s in p.edges.values()) if len(p.outside) == 1 else size
        if size < 0 or both >= n or size >= d / 2:
            raise InputError(f"The edge of {size:g} mm at the {end} end does not fit the step Ø{d:g} x {n:g}.")
    for c in p.cuts:
        if c.size <= 0 or c.depth < 0:
            raise InputError("Every hole needs a size greater than 0; depth 0 means through.")
        if math.hypot(c.x, c.y) - c.size / 2 > max(d for d, _ in p.outside) / 2:
            raise InputError(f"The hole at X {c.x:g}, Y {c.y:g} lies outside the part.")


def _ends(steps) -> list[tuple[float, float]]:
    out, z = [], 0.0
    for _, n in steps:
        out.append((z, z + n))
        z += n
    return out


def _face(s, e) -> str:
    return "cylinder" if s[1] == e[1] else "plane" if s[0] == e[0] else "cone"


def _with_edges(outline, edges):
    """The outline with its two outer corners rounded or bevelled, and the middle of each arc by its start."""
    middle = {}
    for end, (kind, r) in edges.items():
        if r <= 0:
            continue
        i = 1 if end == "left" else len(outline) - 2
        (z, y), side = outline[i], 1 if end == "left" else -1
        flat, rim = (z, y - r), (z + side * r, y)
        a, b = (flat, rim) if end == "left" else (rim, flat)
        outline[i : i + 1] = [a, b]
        if kind == "round":
            k = r * (1 - math.sqrt(0.5))
            middle[a] = (z + side * k, y - k)
    return outline, middle


def to_part(p: PartInput) -> RevolvedPart:
    check(p)
    outline = [(0.0, 0.0)]
    for (a, b), (d, _) in zip(_ends(p.outside), p.outside, strict=True):
        if abs(outline[-1][1] - d / 2) > 1e-9:
            outline.append((a, d / 2))
            outline.append((b, d / 2))
        else:
            outline[-1] = (b, d / 2)
    outline.append((p.length, 0.0))
    outline, middle = _with_edges(outline, p.edges)
    segments = [
        (
            ProfileSegment(kind="arc", start=s, end=e, mid=middle[s], face="torus")
            if s in middle
            else ProfileSegment(kind="line", start=s, end=e, face=_face(s, e))
        )
        for s, e in zip(outline, outline[1:] + outline[:1], strict=True)
    ]
    bore: list[Cut] = []
    for (a, b), (d, _) in zip(_ends(p.inside), p.inside, strict=True):
        if d and bore and bore[-1].size == d and abs(bore[-1].start + bore[-1].depth - a) < 1e-9:
            bore[-1].depth += b - a
        elif d:
            bore.append(Cut(size=d, x=p.bore_offset, start=a, depth=b - a))
    return RevolvedPart(segments=segments, cuts=[*bore, *p.cuts], source="entered by hand", notes=[NOT_COMPARED])


def steps_of(part: RevolvedPart, most: int = 10) -> PartInput | None:
    """Steps that describe a profile read from a sheet: a start for correcting it by hand."""
    from shapely.geometry import LineString, Polygon

    ring = Polygon([q for s in part.segments for q in ((s.start, s.mid) if s.mid else (s.start,))]).buffer(0)
    levels = sorted({round(s.start[0], 3) for s in part.segments})
    if ring.is_empty or not 2 <= len(levels) <= most + 1:
        return None
    outside, inside = [], []
    for a, b in zip(levels, levels[1:], strict=False):
        hit = ring.intersection(LineString([((a + b) / 2, -1), ((a + b) / 2, 1e4)]))
        if hit.is_empty:
            return None
        _, r0, _, r1 = hit.bounds
        for steps, r in ((outside, r1), (inside, r0)):
            d, n = round(2 * max(r, 0), 3), round(b - a, 3)
            if steps and abs(steps[-1][0] - d) < 0.02:
                steps[-1] = (steps[-1][0], round(steps[-1][1] + n, 3))
            else:
                steps.append((d, n))
    if len(inside) == 1 and inside[0][0] == 0:
        inside = []
    return PartInput(outside=outside, inside=inside, bore_offset=part.bore_offset)


def build_by_hand(doc, given: PartInput, step_path=None, look=None, progress=lambda p: None, cancelled=lambda: False):
    """ConversionResult of an entered part."""
    from core.builders.revolved import BuildError, build_revolved
    from core.pipeline import ConversionResult
    from core.validate.drawing_check import stated_mass_kg
    from core.validate.remeasure import mass_kg, measure_faces

    t0 = time.perf_counter()
    part = to_part(given)
    try:
        solid = build_revolved(part)
    except BuildError as exc:
        raise InputError(f"These sizes do not give one solid part. {exc}") from exc
    progress(50)
    tb = doc.title_block
    recipe = PartRecipe(
        family=PartFamily.REVOLVED,
        source_drawing=doc.source_path,
        title_block=tb,
        revolved=part,
        material=tb.material if tb else None,
    )
    faces = measure_faces(solid)
    checks = {
        "valid": True,
        "volume_mm3": round(solid.Volume(), 4),
        "faces": {k: sum(1 for f in faces if f.kind == k) for k in sorted({f.kind for f in faces})},
        "diameters": sorted({round(2 * f.radius, 4) for f in faces if f.kind == "cylinder"}),
    }
    reason = NOT_COMPARED
    m, stated = mass_kg(solid, recipe.material or ""), stated_mass_kg(doc.pages[0]) if doc.pages else None
    if m is not None:
        checks["mass_kg"] = round(m, 4)
    if stated:
        steel = m if m is not None else solid.Volume() * 7.85e-6
        what = "" if m is not None else " if it is steel"
        reason += f" Weight: model {steel:.4g} kg{what}, drawing {stated:g} kg ({100 * (steel / stated - 1):+.1f}%)."
    elif solid.Volume() > 0:
        grams = 1000 * m if m is not None else solid.Volume() * 7.85e-3
        reason += f" Weight{'' if m is not None else ' if it is steel'}: {grams:.4g} g. Compare it with the sheet."
    res = ConversionResult(recipe=recipe, solid=solid, timings={}, checks=checks, dimension_use=[], section=None)
    name = " ".join(x for x in ((tb.drawing_number if tb else None), (tb.title if tb else None)) if x)
    res.product_name = name or Path(doc.source_path).stem
    res.verification = {"verdict": "NOT CHECKED", "reason": reason}
    if step_path:
        res.save_step(step_path, look)
    res.timings["total"] = time.perf_counter() - t0
    progress(100)
    return res
