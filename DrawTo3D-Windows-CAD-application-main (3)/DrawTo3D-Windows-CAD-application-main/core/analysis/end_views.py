"""Suggested sizes for the form: the round views of a part give every hole (Ø and place), the section beside
them gives the depths.

Both views show the same part side by side, so a circle at some height in the end view is a pair of lines at the
same height in the section.  Nothing here is a reading: the sizes are measured and rounded, and the user checks them.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from core.analysis import measured as ms
from core.manual import InputError, PartInput, check
from core.models.drawing import Page
from core.models.recipe import Cut

log = logging.getLogger(__name__)
SCALES = (1.0, 2.0, 0.5, 5.0, 4.0, 3.0, 2.5, 1.5, 0.4, 0.2, 0.25, 10.0)


@dataclass
class Ring:
    x: float
    y: float
    r: float
    hexagon: bool = False  # r is then half the width across flats


@dataclass
class Suggestion:
    part: PartInput
    outside: list[str] = field(default_factory=list)  # where each row comes from
    inside: list[str] = field(default_factory=list)
    holes: list[str] = field(default_factory=list)
    score: float = 0.0


def suggest(page: Page, sheet_scale: float = 1.0, first_angle: bool = False) -> Suggestion | None:
    """The part as the end views and their section show it, or None when the sheet has no such pair."""
    numbers = ms.printed_numbers(page)
    page = _round(page)
    best = None
    for turned in (False, True):  # the section stands beside the round view, or above / below it
        pts, width = _lines(page, turned)
        rings = _rings(page, turned)
        for view in _views(rings, pts):
            for sec in _sections(view[0], pts, width):
                got = _read(page, view, sec, pts, width, rings, numbers, sheet_scale, turned, first_angle)
                if got and (best is None or got.score > best.score):
                    best = got
    if best:
        log.debug("Suggested part (%.1f): %s", best.score, best.part)
    return best


def _round(page: Page) -> Page:
    """The page with a centre and a radius for every curve that is part of a circle (a PDF stores only points)."""
    segs = []
    for s in page.segments:
        if s.radius is None and len(s.points) >= 5:
            p = np.asarray(s.points, float)
            a = np.c_[2 * p, np.ones(len(p))]
            (x, y, c), _, rank, _ = np.linalg.lstsq(a, (p**2).sum(axis=1), rcond=None)
            r = math.sqrt(max(c + x * x + y * y, 0.0))
            off = abs(np.hypot(p[:, 0] - x, p[:, 1] - y) - r).max()
            if rank == 3 and 0.1 < r < 2000 and off < 0.01 + 0.002 * r:
                s = s.model_copy(update={"center": (float(x), float(y)), "radius": float(r)})
        segs.append(s)
    return page.model_copy(update={"segments": segs})


def _outline_width(page: Page) -> float:
    """Lines from this width on are outlines; 0 when all lines are equally wide."""
    by: dict[float, float] = {}
    for s in page.segments:
        a = np.asarray(s.points)
        by[round(s.width, 2)] = by.get(round(s.width, 2), 0) + float(np.hypot(*np.diff(a, axis=0).T).sum())
    total = sum(by.values())
    wide = [w for w, n in by.items() if n > 0.02 * total]
    return (min(wide) + max(wide)) / 2 if wide and max(wide) > 1.25 * min(wide) else 0.0


def _lines(page: Page, turned: bool) -> tuple[np.ndarray, float]:
    """(n, 5): x0 y0 x1 y1 width of every straight piece."""
    out = []
    for s in page.segments:
        if s.dashed or s.radius:
            continue
        p = np.asarray(s.points, float)
        p = p[:, ::-1] if turned else p
        out += [(*a, *b, s.width) for a, b in zip(p[:-1], p[1:], strict=True)]
    return np.array(out, float).reshape(-1, 5), _outline_width(page)


def _rings(page: Page, turned: bool) -> list[Ring]:
    """Full circles, also those that a scan broke into arcs."""
    wide = _outline_width(page)
    arcs = []
    for s in page.segments:
        if s.center and s.radius and s.radius > 0.4 and not s.dashed and s.width >= wide:
            c = s.center[::-1] if turned else s.center
            p = np.asarray(s.points, float)
            p = p[:, ::-1] if turned else p
            dense = np.vstack([np.linspace(a, b, 6) for a, b in zip(p[:-1], p[1:], strict=True)])
            ang = np.degrees(np.arctan2(dense[:, 1] - c[1], dense[:, 0] - c[0])) % 360
            arcs.append((c[0], c[1], s.radius, set((ang // 10).astype(int))))
    out: list[Ring] = []
    left = sorted(arcs, key=lambda a: -len(a[3]))
    while left:
        x, y, r, seen = left.pop(0)
        tol = 0.12 + 0.02 * min(r, 10)
        same = [a for a in left if math.hypot(a[0] - x, a[1] - y) < tol and abs(a[2] - r) < tol]
        left = [a for a in left if a not in same]
        if len(seen.union(*(a[3] for a in same))) >= 20:
            out.append(Ring(x, y, r))
    return out


def _views(rings: list[Ring], pts: np.ndarray) -> list[tuple[Ring, list[Ring]]]:
    """[(outline, what lies inside)]"""
    out = []
    for big in rings:
        if big.r < 3 or any(o.r > big.r + 0.3 and math.hypot(o.x - big.x, o.y - big.y) + big.r < o.r + 0.5 for o in rings):
            continue
        inner = [o for o in rings if o is not big and math.hypot(o.x - big.x, o.y - big.y) + o.r < big.r + 0.2]
        hexes = _hexagons(big, pts)
        inner = [o for o in inner if not any(_near(o, h, 0.4) and o.r > 0.6 * h.r for h in hexes)]  # its thread or countersink
        out.append((big, inner + hexes))
    return out


def _near(a: Ring, b: Ring, tol: float) -> bool:
    return math.hypot(a.x - b.x, a.y - b.y) < tol


def _hexagons(big: Ring, pts: np.ndarray) -> list[Ring]:
    mid = (pts[:, :2] + pts[:, 2:4]) / 2
    d = pts[:, 2:4] - pts[:, :2]
    n = np.hypot(d[:, 0], d[:, 1])
    inside = np.hypot(mid[:, 0] - big.x, mid[:, 1] - big.y) < big.r
    near, d, n, mid = pts[inside & (n > 0.5)], d[inside & (n > 0.5)], n[inside & (n > 0.5)], mid[inside & (n > 0.5)]
    if len(near) > 400:
        return []
    ang = np.arctan2(d[:, 1], d[:, 0]) % math.pi
    found = []
    for i in range(len(near)):
        for j in range(i + 1, len(near)):
            turn = abs(ang[i] - ang[j])
            if min(turn, math.pi - turn) > 0.04:
                continue
            u = d[i] / n[i]
            v = np.array([-u[1], u[0]])
            gap, shift = (mid[j] - mid[i]) @ v, abs((mid[j] - mid[i]) @ u)
            flats = abs(gap)
            side = flats / math.sqrt(3)
            if (
                not 2 < flats < 0.95 * big.r
                or shift > 0.6 * side
                or not 0.4 * side < min(n[i], n[j])
                or max(n[i], n[j]) > 1.25 * side
            ):
                continue
            base = (mid[i] + mid[j]) / 2
            for c in (base, base + u * shift / 2, base - u * shift / 2):
                cover = [_side_cover(c, u, v, k, flats, near, ang) for k in range(6)]
                if sum(q > 0.35 for q in cover) >= 5 and sum(cover) > 3.6:
                    found.append((sum(cover), Ring(float(c[0]), float(c[1]), float(flats / 2), hexagon=True)))
    out: list[Ring] = []
    for _, h in sorted(found, key=lambda f: -f[0]):
        if not any(_near(h, o, o.r) for o in out):
            out.append(h)
    return out


def _side_cover(c, u, v, k: int, flats: float, near: np.ndarray, ang: np.ndarray) -> float:
    """Share of side k of a hexagon that is drawn."""
    t = k * math.pi / 3
    out = math.cos(t) * v + math.sin(t) * u
    along = np.array([-out[1], out[0]])
    half = flats / math.sqrt(3) / 2
    a, b = near[:, :2] - c, near[:, 2:4] - c
    tol = 0.12 + 0.02 * flats
    ok = (abs(a @ out - flats / 2) < tol) & (abs(b @ out - flats / 2) < tol)
    return _length(np.sort(np.c_[a[ok] @ along, b[ok] @ along], axis=1), -half, half) / (2 * half)


def _length(spans: np.ndarray, lo: float, hi: float) -> float:
    total, at = 0.0, lo
    for a, b in sorted(map(tuple, np.clip(spans, lo, hi))):
        if b > at:
            total += b - max(a, at)
            at = b
    return total


def _along(pts: np.ndarray, y: float, tol: float, lo=-1e9, hi=1e9) -> np.ndarray:
    """Pieces of lines that run along the axis at height y: (n, 2)"""
    if not len(pts):
        return np.empty((0, 2))
    flat = (abs(pts[:, 1] - pts[:, 3]) < 0.02 + 0.04 * abs(pts[:, 0] - pts[:, 2])) & (abs((pts[:, 1] + pts[:, 3]) / 2 - y) < tol)
    s = np.sort(pts[flat][:, [0, 2]], axis=1)
    s = s[(s[:, 1] > lo) & (s[:, 0] < hi)]
    return np.clip(s, lo, hi)


def _faces(pts: np.ndarray, y0: float, y1: float, wide: float) -> list[tuple[float, np.ndarray]]:
    """[(x, its drawn pieces)] of the lines across the axis."""
    d = abs(pts[:, :2] - pts[:, 2:4])
    low, high = np.minimum(pts[:, 1], pts[:, 3]), np.maximum(pts[:, 1], pts[:, 3])
    within = np.minimum(high, y1) - np.maximum(low, y0)
    # a dimension line often runs on from a face and makes one long thin line with it
    ok = (d[:, 0] < 0.02 + 0.04 * d[:, 1]) & (within > 0.4) & ((pts[:, 4] >= wide) | (within > 0.6 * (y1 - y0)))
    rows = sorted(((a[0] + a[2]) / 2, *np.clip(sorted((a[1], a[3])), y0, y1)) for a in pts[ok])
    groups: list[list] = []
    for r in rows:
        if groups and r[0] - groups[-1][-1][0] < 0.25:
            groups[-1].append(r)
        else:
            groups.append([r])
    out = []
    for g in groups:
        g = np.array(g)
        w = g[:, 2] - g[:, 1]
        out.append((float(np.average(g[:, 0], weights=w)), g[:, 1:]))
    return out


def _sections(big: Ring, pts: np.ndarray, wide: float) -> list[tuple[float, float, list]]:
    """[(x of the left end, x of the right end, all faces)] of views level with the round one, as high as it is."""
    out = []
    strong = pts[pts[:, 4] >= wide]
    for reach in (0.15, 0.35):
        up, down = (_along(strong, big.y + s * big.r, reach) for s in (-1, 1))
        spots = sorted(
            (max(a, c), min(b, d))
            for a, b in up
            for c, d in down
            if min(b, d) - max(a, c) > 0.4 and (min(b, d) < big.x - big.r or max(a, c) > big.x + big.r)
        )
        faces = _faces(pts, big.y - big.r, big.y + big.r, wide)
        for a, b in spots:
            if any(x0 - 0.5 <= a and b <= x1 + 0.5 for x0, x1, _ in out):
                continue
            x0, x1, seen = a, b, []
            grown = True
            while grown:  # take in the faces next to the lines, then the steps beyond them
                grown = False
                for x, pieces in faces:
                    if x in seen or _length(pieces, big.y - big.r, big.y + big.r) < 0.12 * big.r:
                        continue
                    linked = x0 - 0.3 <= x <= x1 + 0.3 or _joined(strong, big, x, x0, x1)
                    if linked:
                        seen.append(x)
                        x0, x1, grown = min(x0, x), max(x1, x), True
            if len(seen) >= 2 and x1 - x0 < 12 * big.r and not x0 < big.x < x1:
                out.append((min(seen), max(seen), [f for f in faces if f[0] in seen]))
        if out:
            break
    return out


def _joined(pts: np.ndarray, big: Ring, x: float, x0: float, x1: float) -> bool:
    """Do lines along the axis, above and below it, lead from the view to this face?"""
    lo, hi = (x, x0) if x < x0 else (x1, x)
    ok = (abs(pts[:, 1] - pts[:, 3]) < 0.02 + 0.04 * abs(pts[:, 0] - pts[:, 2])) & (
        abs((pts[:, 1] + pts[:, 3]) / 2 - big.y) < big.r + 0.4
    )
    side = np.sign((pts[:, 1] + pts[:, 3]) / 2 - big.y)
    a, b = np.minimum(pts[:, 0], pts[:, 2]), np.maximum(pts[:, 0], pts[:, 2])
    over = ok & (a < lo + 0.3) & (b > hi - 0.3)
    small = ok & (a >= lo - 0.3) & (b <= hi + 0.3) & (b - a > 0.5 * (hi - lo))
    hit = over | small
    return bool((hit & (side < 0)).any() and (hit & (side > 0)).any())


def _tidy(v: float, numbers, coarse: bool) -> tuple[float, str]:
    """(size to suggest, where it comes from)"""
    n = ms.agreeing(v, [q for q in numbers if q.weight >= 1], 0.06 + 0.003 * v)
    if n is None:  # a whole number is often printed without a point: near enough counts
        n = ms.agreeing(v, [q for q in numbers if q.weight < 1 and q.value >= 3], 3 * (0.03 + 0.002 * v))
    half = round(2 * v) / 2
    step = 0.05 if coarse else 0.01
    value = n.value if n else half if abs(half - v) < 0.035 + 0.0005 * v else round(round(v / step) * step, 2)
    return float(value), f"measured {v:.2f}" + (f", {n.value:g} is on the sheet" if n else "")


def _read(page, view, sec, pts, wide, rings, numbers, sheet_scale, turned, first_angle) -> Suggestion | None:
    coarse = page.scanned
    big, inner = view
    x0, x1, drawn = sec
    faces = [x for x, _ in drawn]
    # the same part may be drawn from both ends
    both = [(big, inner)]
    both += [v for v in _views(rings, pts) if v[0] is not big and abs(v[0].y - big.y) < 0.4 and abs(v[0].r - big.r) < 0.3]
    sizes = [2 * big.r, *(2 * o.r for o in inner)]
    sure = [n for n in numbers if n.weight >= 1 and n.value > 3]
    lengths = [b - a for i, a in enumerate(faces) for b in faces[i + 1 :]]
    ranked = sorted(
        (-(ms.agreement(np.array(sizes) / k, np.array(lengths) / k, sure) + 3.5 * (k == sheet_scale)), i, k)
        for i, k in enumerate(dict.fromkeys((sheet_scale, *SCALES)))
    )
    k, fit = ranked[0][2], -ranked[0][0]

    def size(v):
        return _tidy(v / k, numbers, coarse)

    def run(y: float, r: float) -> tuple[float, float, float] | None:
        """(from, to, true radius) of a hole: its two lines in the section"""
        # thin dimension lines run on from the edges of a hole: they count only where no outline is drawn
        return _run(pts[pts[:, 4] >= wide], y, r) or (_run(pts, y, r) if wide else None)

    def _run(pts: np.ndarray, y: float, r: float) -> tuple[float, float, float] | None:
        best = None
        step = np.arange(0.0, 0.75, 0.05)
        for q in np.concatenate([r - step, r + step[1:6]]):
            if q < 0.2:
                continue
            a, b = (_along(pts, y + s * q, 0.06 if not coarse else 0.12, x0 - 0.2, x1 + 0.2) for s in (-1, 1))
            for c in (a, b):
                c.sort(axis=0)
            if not len(a) or not len(b):
                continue
            (a0, a1), (b0, b1) = ((c[:, 0].min(), c[:, 1].max()) for c in (a, b))
            lo, hi = max(a0, b0), min(a1, b1)
            if hi - lo < 0.35:
                continue
            full = min(_length(a, lo, hi), _length(b, lo, hi)) / (hi - lo)
            rank = full * (hi - lo) - 1.2 * abs(q - r)
            if full > 0.5 and (best is None or rank > best[0]):
                best = (rank, (min(a0, b0), lo), (max(a1, b1), hi), _true_radius(pts, y, q, lo, hi))
        if best is None:
            return None
        # it ends at a face that is drawn at its own height
        own = [x for x, p in drawn if _length(p, y - best[3], y + best[3]) > 0.5 * best[3] or x in (x0, x1)]
        ends = []
        for far, sure in best[1:3]:  # where a scan broke one of the lines, the other one shows the end
            hit = [min(own, key=lambda f, e=e: abs(f - e)) for e in (far, sure)]
            ends.append(next((f for f, e in zip(hit, (far, sure), strict=True) if abs(f - e) < 0.9), sure))
        lo, hi = ends
        return (lo, hi, best[3]) if hi - lo > 0.2 else None

    # outside: the outermost pair of lines between two neighbouring faces
    levels = [f for f in faces if x0 - 1e-6 <= f <= x1 + 1e-6]
    steps: list[list[float]] = []
    for a, b in zip(levels, levels[1:], strict=False):
        circles = [o.r for o in (big, *inner) if _near(o, big, 0.15)]
        r = _outer(pts[pts[:, 4] >= wide], big, a, b, circles)  # thin dimension lines are no outline
        if r is None:
            if b - a > 0.1 * (x1 - x0) + 0.5:
                return None  # no outline there: these faces belong to different views
            r = steps[-1][1] if steps else big.r
        if steps and abs(steps[-1][1] - r) < 0.12:
            steps[-1][0] += b - a
            steps[-1][1] = max(steps[-1][1], r)
        else:
            steps.append([b - a, r])
    if not steps or max(s[1] for s in steps) < big.r - 0.5:
        return None

    outside, why_out = [], []
    for n, r in steps:
        (d, wd), (length, wl) = size(2 * r), size(n)
        outside.append((d, length))
        why_out.append(f"Ø {wd}; length {wl}")
    total, _ = size(x1 - x0)
    if len(outside) == 1:
        outside[0] = (outside[0][0], total)

    bore: list[tuple[float, float, float, str]] = []
    cuts: list[tuple[Cut, str]] = []
    for outline, holes in both:
        from_left = (outline.x < x0) != first_angle  # third angle: the left view looks at the left end
        for h in sorted(holes, key=lambda o: -o.r):
            up, side = -(h.y - outline.y), (h.x - outline.x) * (-1 if from_left else 1) * (-1 if turned else 1)
            off = math.hypot(up, side)
            in_plane = abs(side) < 0.4
            got = run(h.y, h.r) if in_plane else None
            r = got[2] if got else h.r
            d, wd = size(2 * r)
            if off < 0.15 and not h.hexagon:
                if any(abs(q - r) < 0.15 for _, q in steps):
                    continue  # the rim of an outside step
                if got:
                    bore.append((got[0] - x0, got[1] - x0, d, f"Ø {wd}"))
                continue
            x, y = (0.0 if abs(q) < 0.12 else size(abs(q))[0] * (1 if q > 0 else -1) for q in (up, side))
            where = f"{'across flats' if h.hexagon else 'Ø'} {wd}"
            end, depth = "left", 0.0
            if got:
                lo, hi = got[0] - x0, x1 - got[1]
                if lo < 0.35 <= hi:
                    depth, wz = size(got[1] - x0)
                    where += f"; depth {wz}"
                elif hi < 0.35 <= lo:
                    end = "right"
                    depth, wz = size(x1 - got[0])
                    where += f"; depth {wz}"
                else:
                    where += "; through"
            else:
                where += "; its depth is not shown in the section, through is assumed"
            same = next(
                (c for c, _ in cuts if c.shape == ("hexagon" if h.hexagon else "round") and abs(c.size - d) < 0.15
                 and math.hypot(c.x - x, c.y - y) < 0.35), None)  # fmt: skip
            if same is None:
                cuts.append((Cut(shape="hexagon" if h.hexagon else "round", size=d, x=x, y=y, end=end, depth=depth), where))
    inside, why_in = _bore_steps(bore, x1 - x0, total, size)
    part = PartInput(
        outside=outside, inside=inside, cuts=[c for c, _ in cuts], edges=_edges(page, turned, big, x0, x1, steps, size)
    )
    if not cuts and not inside:
        return None  # a plain disc says nothing: any circle beside any rectangle looks like one
    try:
        check(part)
    except InputError as exc:
        log.debug("Not suggested: %s", exc)
        return None
    score = fit + 2 * len(cuts) + 2 * len(inside) + len(outside)
    return Suggestion(part, why_out, why_in, [w for _, w in cuts], score)


def _true_radius(pts: np.ndarray, y: float, r: float, lo: float, hi: float) -> float:
    """Half the distance of the two lines, weighted by their length."""
    at = []
    for s in (-1, 1):
        m = (pts[:, 1] + pts[:, 3]) / 2
        n = np.minimum(np.maximum(pts[:, 0], pts[:, 2]), hi) - np.maximum(np.minimum(pts[:, 0], pts[:, 2]), lo)
        ok = (abs(pts[:, 1] - pts[:, 3]) < 0.02 + 0.04 * abs(pts[:, 0] - pts[:, 2])) & (abs(m - y - s * r) < 0.13) & (n > 0.1)
        at.append(float(np.average(m[ok], weights=n[ok])) if ok.any() else y + s * r)
    return (at[1] - at[0]) / 2


def _outer(pts: np.ndarray, big: Ring, a: float, b: float, circles: list[float]) -> float | None:
    """Radius of the outermost lines on both sides between two faces."""
    mid = (pts[:, 1] + pts[:, 3]) / 2 - big.y
    n = np.minimum(np.maximum(pts[:, 0], pts[:, 2]), b) - np.maximum(np.minimum(pts[:, 0], pts[:, 2]), a)
    ok = (abs(pts[:, 1] - pts[:, 3]) < 0.02 + 0.04 * abs(pts[:, 0] - pts[:, 2])) & (n > 0.1) & (abs(mid) < big.r + 0.3)

    def levels(side: int) -> list[float]:
        """Heights drawn over a good part of the way, outermost first (a rounded rim leaves a gap)"""
        at = sorted(zip(side * mid[ok], n[ok], strict=True), reverse=True)
        at = [(m, q) for m, q in at if m > 0.2]
        return [m for m, _ in at if sum(q for o, q in at if abs(o - m) < 0.15) > 0.3 * (b - a)]

    up, down = levels(-1), levels(1)
    # a line that a scan broke on one side still counts when the round view has a circle of that size
    for r in circles:
        near = [any(abs(m - r) < 0.15 for m in side) for side in (up, down)]
        if near[0] != near[1]:
            (down if near[0] else up).append(r)
    up.sort(reverse=True)
    return next(
        ((u + min(down, key=lambda q, u=u: abs(q - u))) / 2 for u in up if down and min(abs(q - u) for q in down) < 0.3), None
    )


def _edges(page: Page, turned: bool, big: Ring, x0: float, x1: float, steps, size) -> dict[str, tuple[str, float]]:
    """A rounded or bevelled rim, seen as an arc or a slanted line at a corner of the section."""
    out: dict[str, tuple[str, float]] = {}
    wide = _outline_width(page)
    for s in page.segments:
        p = np.asarray(s.points, float)
        p = p[:, ::-1] if turned else p
        for end, x, into, radius, n in (("left", x0, 1, steps[0][1], steps[0][0]), ("right", x1, -1, steps[-1][1], steps[-1][0])):
            a, b = sorted((p[0], p[-1]), key=lambda q, into=into: into * q[0])  # a at the end face, b on the rim
            c = (into * (b[0] - a[0]) + abs(b[1] - big.y) - abs(a[1] - big.y)) / 2
            tol = 0.12 + 0.08 * c
            if not 0.35 < c < min(0.8 * n, radius / 2) or (end in out and out[end][0] == "round"):
                continue
            corner = abs(a[0] - x) < tol and abs(abs(b[1] - big.y) - radius) < tol
            if corner and abs(into * (b[0] - a[0]) - c) < tol and (b[1] - big.y) * (a[1] - big.y) > 0:
                if s.radius and abs(s.radius - c) < 2 * tol:
                    out[end] = ("round", size((s.radius + c) / 2)[0])
                elif not s.radius and len(p) == 2 and s.width >= wide:
                    out[end] = ("chamfer", size(c)[0])
    return out


def _bore_steps(bore, length: float, total: float, size) -> tuple[list[tuple[float, float]], list[str]]:
    if not bore:
        return [], []
    marks = sorted({0.0, length, *(q for a, b, *_ in bore for q in (a, b))})
    marks = [m for i, m in enumerate(marks) if i == 0 or m - marks[i - 1] > 0.15]
    rows: list[list] = []
    for a, b in zip(marks, marks[1:], strict=False):
        m = (a + b) / 2
        d, why = max(((d, w) for lo, hi, d, w in bore if lo < m < hi), default=(0.0, "solid"))
        if rows and rows[-1][0] == d:
            rows[-1][1] += b - a
        else:
            rows.append([d, b - a, why])
    if len(rows) == 1 and rows[0][0] == 0:
        return [], []
    out, notes, rest = [], [], total
    for i, (d, n, why) in enumerate(rows):
        if i < len(rows) - 1:
            v, wl = size(n)
        else:  # the last step takes what is left, so that the lengths add up
            v, wl = round(rest, 3), "the rest of the length"
        rest -= v
        out.append((d, v))
        notes.append(f"{why}; length {wl}")
    return (out, notes) if all(n > 0 for _, n in out) else ([], [])
