"""Sleeves whose bore lies beside the axis of the outside: the two hatched walls are not mirror images."""

from __future__ import annotations

from dataclasses import dataclass

from shapely.affinity import scale as stretch
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

Box = tuple[float, float, float, float]


@dataclass
class Eccentric:
    horizontal: bool  # direction of the axes on the sheet
    body: Polygon  # outside shape, bore filled (sheet mm)
    bore: Polygon
    body_axis: float  # y (horizontal) or x of the axis on the sheet
    bore_axis: float

    @property
    def offset(self) -> float:
        return self.bore_axis - self.body_axis


def _likeness(poly, horizontal: bool, at: float) -> float:
    other = stretch(poly, 1, -1, origin=(0, at)) if horizontal else stretch(poly, -1, 1, origin=(at, 0))
    return poly.intersection(other).area / max(poly.union(other).area, 1e-9)


def find_eccentric(polys: list, least: float = 0.3) -> list[Eccentric]:
    """Pairs of hatched walls around an off-centre bore, best first.  Body and bore each have to be
    symmetrical about an axis of their own; ``least`` is the distance of the axes in sheet mm."""
    out = []
    polys = [p for p in polys if p.geom_type == "Polygon" and p.area > 20]
    for i, a in enumerate(polys):
        for b in polys[i + 1 :]:
            for horiz in (True, False):
                lo, hi = (0, 2) if horiz else (1, 3)  # along the axis
                r0, r1 = (1, 3) if horiz else (0, 2)
                A, B = a.bounds, b.bounds
                if max(abs(A[lo] - B[lo]), abs(A[hi] - B[hi])) > 0.4:
                    continue
                p, q = (A, B) if A[r0] < B[r0] else (B, A)
                if q[r0] - p[r1] < 1:
                    continue
                both = unary_union([a, b])
                rest = box(*both.bounds).difference(both.buffer(0.005))
                voids = [g for g in getattr(rest, "geoms", [rest]) if g.distance(a) < 0.05 and g.distance(b) < 0.05]
                if len(voids) != 1:
                    continue
                bore = voids[0].buffer(0.005, join_style=2)
                body = unary_union([both, bore]).buffer(0.01, join_style=2).buffer(-0.01, join_style=2)
                if body.geom_type != "Polygon" or bore.geom_type != "Polygon":
                    continue
                body = Polygon(body.exterior)
                O, I = ((g.bounds[r0] + g.bounds[r1]) / 2 for g in (body, bore))  # noqa: E741
                like = min(_likeness(body, horiz, O), _likeness(bore, horiz, I))
                if abs(O - I) >= least and like > 0.97:
                    out.append((like * body.area, Eccentric(horiz, body, bore, O, I)))
    return [e for _, e in sorted(out, key=lambda t: -t[0])]


def halves(poly, horizontal: bool, at: float) -> list:
    """A filled shape cut at its axis: what the reader of hatched sections expects."""
    x0, y0, x1, y1 = poly.bounds
    parts = (box(x0, y0, x1, at), box(x0, at, x1, y1)) if horizontal else (box(x0, y0, at, y1), box(at, y0, x1, y1))
    cut = [poly.intersection(p) for p in parts]
    return [g for c in cut for g in getattr(c, "geoms", [c]) if g.geom_type == "Polygon"]
