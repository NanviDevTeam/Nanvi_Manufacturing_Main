"""Scanned linework -> exact lines and arcs.

1. Thin every stroke to its centre line (Zhang-Suen) and split it at junctions.
2. Move each centre point to the middle of the stroke, measured on the original picture.
3. Join branches that run on through a junction, sort strokes into thin and outline weight.
4. Fit lines and arcs, make nearly level / upright lines exact, and compute the corners as intersections
   and tangent points, so the pieces of an outline really meet.

Coordinates are pixels (x right, y down) until ``trace`` returns sheet millimetres.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from core.models.drawing import Segment, SegmentKind

log = logging.getLogger(__name__)
NB = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]  # (dy, dx), clockwise from north
MAX_HALF = 48  # px, longest half stroke that is measured
ARC_STEP = math.radians(7.5)


def _luts():
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    cross = ((bits == 0) & (np.roll(bits, -1, axis=1) == 1)).sum(1)
    n = bits.sum(1)
    base = (n >= 2) & (n <= 6) & (cross == 1)
    p2, p4, p6, p8 = (bits[:, k] for k in (0, 2, 4, 6))
    return base & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0), base & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0), cross, n


def _codes(a, idx, off):
    c = np.zeros(len(idx), np.uint8)
    for k, o in enumerate(off):
        c |= a[idx + o] << k
    return c


def skeleton(ink: np.ndarray, rounds: int = 16) -> np.ndarray:
    """Centre lines of the strokes.  What is still thick after ``rounds`` (filled areas) is dropped."""
    h, w = ink.shape
    a = np.zeros((h + 2, w + 2), np.uint8)
    a[1:-1, 1:-1] = ink
    f = a.ravel()
    off = [dy * (w + 2) + dx for dy, dx in NB]
    lut1, lut2, _, _ = _luts()
    idx = np.flatnonzero(f)
    for _ in range(rounds):
        changed = 0
        for lut in (lut1, lut2):
            kill = lut[_codes(f, idx, off)]
            f[idx[kill]] = 0
            idx = idx[~kill]
            changed += int(kill.sum())
        if not changed:
            break
    thick = idx[_codes(f, idx, off) == 255]
    for o in (0, *off):
        f[thick + o] = 0
    return a[1:-1, 1:-1].astype(bool)


# ----------------------------------------------------------------------------- strokes
@dataclass
class Branch:
    pts: np.ndarray  # refined centre points (x, y)
    w: np.ndarray  # stroke width at each point
    ends: list[int]  # node at each end, -1 = free
    width: float = 0.0
    heavy: bool = False


@dataclass
class Prim:
    kind: str  # line | arc
    pts: np.ndarray
    p: np.ndarray | None = None  # point on the line / centre
    u: np.ndarray | None = None  # unit direction of the line
    r: float = 0.0
    fixed: bool = False  # exactly level or upright
    a: np.ndarray | None = None  # final ends
    b: np.ndarray | None = None
    length: float = 0.0


@dataclass
class Path:
    pts: np.ndarray
    w: np.ndarray
    ends: list[int]
    heavy: bool
    width: float
    closed: bool = False
    prims: list[Prim] = field(default_factory=list)


def _runs(ink, ys, xs):
    """Distance from each point to the edge of the ink, north / south / west / east."""
    h, w = ink.shape
    out = []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        run = np.zeros(len(ys), np.int32)
        live = np.arange(len(ys))
        for k in range(1, MAX_HALF + 1):
            yy, xx = ys[live] + dy * k, xs[live] + dx * k
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            ok[ok] = ink[yy[ok], xx[ok]]
            live = live[ok]
            if not len(live):
                break
            run[live] = k
        out.append(run)
    return out


def _order(ys, xs):
    """Pixels of one branch in walking order."""
    for major, minor in ((xs, ys), (ys, xs)):
        o = np.argsort(major, kind="stable")
        if np.all(np.diff(major[o]) == 1) and np.all(np.abs(np.diff(minor[o])) <= 1):
            return o
    left = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(ys, xs, strict=True))}

    def around(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in (NB[0], NB[2], NB[4], NB[6], NB[1], NB[3], NB[5], NB[7])]

    start = next((p for p in left if sum(q in left for q in around(p)) == 1), next(iter(left)))
    out = [left.pop(start)]
    p = start
    while True:
        p = next((q for q in around(p) if q in left), None)
        if p is None:
            return np.array(out)
        out.append(left.pop(p))


def _components(n, pairs):
    if not len(pairs):
        return np.arange(n)
    m = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(m, directed=False)[1]


def _around(sk, ys, xs, r: int = 3) -> np.ndarray:
    """Number of separate strokes that cross a small square round each point."""
    side = range(-r, r)
    ring = [(-r, k) for k in side] + [(k, r) for k in side] + [(r, -k) for k in side] + [(-k, -r) for k in side]
    p = np.pad(sk, r)
    on = np.array([p[ys + r + dy, xs + r + dx] for dy, dx in ring]).reshape(len(ring), -1)
    return (on & ~np.roll(on, 1, axis=0)).sum(0)


def branches(ink: np.ndarray) -> tuple[list[Branch], np.ndarray, set[tuple[int, int]]]:
    """(strokes between junctions, junctions, pairs of junctions with next to nothing between them)"""
    sk = skeleton(ink)
    ys, xs = np.nonzero(sk)
    if not len(ys):
        return [], np.zeros((0, 2)), set()
    h, w = sk.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = sk
    codes = _codes(pad.ravel(), (ys + 1) * (w + 2) + xs + 1, [dy * (w + 2) + dx for dy, dx in NB])
    cross = _luts()[2][codes]
    n, s, we, e = _runs(ink, ys, xs)
    v, hz = (n + s + 1).astype(float), (we + e + 1).astype(float)
    width = 1 / np.sqrt(1 / v**2 + 1 / hz**2)
    cx = np.where(v <= hz, xs, xs + (e - we) / 2) + 0.5
    cy = np.where(v <= hz, ys + (s - n) / 2, ys) + 0.5
    typical = _two_weights(width)[1]

    # junctions: neighbouring branch points closer than a stroke width are one node
    P = np.c_[xs, ys].astype(float)
    clump = np.flatnonzero((cross < 3) & (_luts()[3][codes] >= 4))  # strokes meeting in a clump hide the junction:
    cross[clump[_around(sk, ys[clump], xs[clump]) >= 3]] = 3  # count how many lead away from it
    j = np.flatnonzero(cross >= 3)
    nodes = np.zeros((0, 2))
    near = np.zeros(len(P), bool)
    node_of = np.full(len(P), -1)
    if len(j):
        tree = cKDTree(P[j])
        grp = _components(len(j), tree.query_pairs(1.1 * typical, output_type="ndarray"))
        nodes = np.array([P[j][grp == g].mean(0) + 0.5 for g in range(grp.max() + 1)])
        d, k = tree.query(P, distance_upper_bound=2.3)  # far enough that strokes leaving side by side come apart
        near = np.isfinite(d)
        node_of[near] = grp[k[near]]

    keep = np.flatnonzero(~near)
    # 8-neighbours among the remaining points
    lookup = np.full(h * w, -1, np.int32)
    flat = ys * w + xs
    lookup[flat[keep]] = np.arange(len(keep))
    pairs = []
    for dy, dx in NB[1:5]:
        yy, xx = ys[keep] + dy, xs[keep] + dx
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        q = np.full(len(keep), -1)
        q[ok] = lookup[yy[ok] * w + xx[ok]]
        i = np.flatnonzero(q >= 0)
        pairs.append(np.c_[i, q[i]])
    comp = _components(len(keep), np.vstack(pairs))
    lookup[:] = -1
    lookup[flat[near]] = node_of[near]

    touching: set[tuple[int, int]] = set()
    for dy, dx in NB[1:5]:
        yy, xx = ys[near] + dy, xs[near] + dx
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        a, b = node_of[near][ok], lookup[yy[ok] * w + xx[ok]]
        diff = (b >= 0) & (a != b)
        touching |= {(min(p), max(p)) for p in zip(a[diff].tolist(), b[diff].tolist(), strict=True)}

    order = np.argsort(comp, kind="stable")
    cuts = np.flatnonzero(np.diff(comp[order])) + 1
    out = []
    todo = np.split(keep[order], cuts)
    while todo:
        g = todo.pop()
        if len(g) > 2:
            o = _order(ys[g], xs[g])
            if len(o) < len(g) - 2:  # the walk took a side step: the rest is a stroke (or more) of its own
                rest = np.delete(g, o)
                part = _components(len(rest), cKDTree(np.c_[xs[rest], ys[rest]]).query_pairs(1.5, output_type="ndarray"))
                todo += [rest[part == q] for q in range(part.max() + 1)]
            g = g[o]
        ends = []
        for i in (g[0], g[-1]):
            y0, x0 = max(ys[i] - 2, 0), max(xs[i] - 2, 0)
            hit = [
                ((y - ys[i]) ** 2 + (x - xs[i]) ** 2, int(lookup[y * w + x]))
                for y in range(y0, min(ys[i] + 3, h))
                for x in range(x0, min(xs[i] + 3, w))
                if lookup[y * w + x] >= 0
            ]
            other = [t for t in hit if ends and t[1] != ends[0]] if len(g) < 5 else []  # a few pixels between two junctions
            ends.append(min(other or hit)[1] if hit else -1)
        if len(g) < 1.2 * typical and (ends[0] < 0 or ends[1] < 0 or ends[0] == ends[1]) and ends != [-1, -1]:
            continue  # spur
        if len(g) < 3 and min(ends) >= 0 and ends[0] != ends[1]:
            touching.add((min(ends), max(ends)))
        free = np.ones(len(g), bool)  # the stroke looks wider next to a junction
        for e in ends:
            if e >= 0:
                free &= np.hypot(xs[g] + 0.5 - nodes[e][0], ys[g] + 0.5 - nodes[e][1]) > 1.2 * typical
        own = float(np.median(width[g][free]) if free.sum() >= 4 else np.quantile(width[g], 0.2))
        pts = np.c_[cx[g], cy[g]]
        blot = width[g] > 1.35 * own  # the middle of the ink says nothing there: keep the thinned line
        pts[blot] = np.c_[xs[g], ys[g]][blot] + 0.5
        out.append(Branch(pts, width[g], ends, own))
    return out, nodes, touching


def classify(brs: list[Branch]) -> tuple[float, float]:
    """(thin, outline) stroke width in px; both the same when the sheet has only one weight."""
    rest = brs
    while True:
        thin, outline = _two_weights(np.concatenate([np.full(len(b.pts), b.width) for b in rest]))
        if outline <= thin:
            return thin, outline
        split = math.sqrt(thin * outline)
        top = [b for b in rest if b.width > split]
        # Outlines have corners.  Two close lines (a ring with a small chamfer) that have flowed into one
        # thick stroke run on without any.
        if _corners(top) >= 4:
            return thin, outline
        gone = {id(b) for b in top}
        rest = [b for b in rest if id(b) not in gone]


def _corners(brs: list[Branch]) -> int:
    """Number of places where these strokes turn sharply."""
    n, at = 0, {}
    for b in brs:
        p = b.pts
        if len(p) > 40:
            d = p[12:] - p[:-12]
            d = d / (np.hypot(*d.T)[:, None] + 1e-9)
            n += int(ndi.label((d[:-13] * d[13:]).sum(1) < 0.6)[1])
        for e in (0, 1):
            if b.ends[e] >= 0 and len(p) > 10:
                d = _leave(b, e)
                if d is not None:
                    at.setdefault(b.ends[e], []).append(d)
    return n + sum(any(abs(float(v @ w)) < 0.6 for i, v in enumerate(vs) for w in vs[:i]) for vs in at.values())


def _two_weights(w: np.ndarray) -> tuple[float, float]:
    """(next lighter weight, outline weight).  A sheet often has three: thin lines, lettering, outlines."""
    w = w[(w > 0.8) & (w < 4.5 * np.median(w))]
    if not len(w):
        return 1.0, 1.0
    grid = np.arange(math.log(0.7), math.log(max(w.max(), 2.0)) + 0.1, 0.01)
    hist = np.histogram(np.log(w), bins=np.append(grid, grid[-1] + 0.01) - 0.005)[0].astype(float)
    k = np.exp(-0.5 * (np.arange(-20, 21) / 6.0) ** 2)
    d = np.convolve(hist, k / k.sum(), mode="same")
    peaks = [i for i in range(1, len(d) - 1) if d[i] >= d[i - 1] and d[i] > d[i + 1]]
    kept: list[int] = []
    for i in sorted(peaks, key=lambda i: -d[i]):
        share = hist[max(i - 10, 0) : i + 11].sum() / len(w)
        if share > 0.025 and all(abs(i - m) > 18 and d[min(i, m) : max(i, m)].min() < 0.6 * d[i] for m in kept):
            kept.append(i)
    if not kept:
        m = float(np.median(w))
        return m, m
    top = sorted(float(math.exp(grid[i])) for i in kept)

    def centre(c):
        return float(np.median(w[np.abs(np.log(w / c)) < 0.12]))

    if (
        len(top) == 1 or top[-1] < 1.3 * top[-2] or top[-1] < min(1.45 * top[-2], top[-2] + 1.25)
    ):  # one weight (a pixel more or less is not another one)
        main = max(top[-2:], key=lambda c: np.count_nonzero(np.abs(np.log(w / c)) < 0.12))
        return centre(main), centre(main)
    return centre(top[-2]), centre(top[-1])


def _tapered(b: Branch, thin: float, outline: float) -> bool:
    """An arrow head: the stroke grows steadily from a point."""
    n = len(b.w)
    cut = max(n // 8, int(outline))  # every stroke swells where it meets another
    w = b.w[cut : n - cut]
    if len(w) < 6:
        return False
    t = np.linspace(-1, 1, len(w))
    slope = float(t @ (w - w.mean()) / (t @ t))
    return abs(slope) * 2 > 0.9 * thin and float(np.std(w - w.mean() - slope * t)) < 0.6 * abs(slope)


def _leave(b: Branch, end: int) -> np.ndarray | None:
    """Direction in which a branch leaves the node at one of its ends."""
    p = b.pts if end == 0 else b.pts[::-1]
    n = len(p)
    if n < 2:
        return None
    i, k = (4, 16) if n > 18 else (min(1, n - 2), n - 1)
    d = p[k] - p[i]
    L = np.hypot(*d)
    return d / L if L > 0 else None


def join(brs: list[Branch], nodes: np.ndarray, weights: bool = True) -> list[Path]:
    """Follow strokes through junctions."""
    at: dict[int, list[tuple[int, int]]] = {}
    for i, b in enumerate(brs):
        for e in (0, 1):
            if b.ends[e] >= 0:
                at.setdefault(b.ends[e], []).append((i, e))
    link: dict[tuple[int, int], tuple[int, int]] = {}
    for inc in at.values():
        for heavy in (True, False):
            here = [q for q in inc if brs[q[0]].heavy == heavy]
            if weights and len(here) == 2 and heavy and here[0][0] != here[1][0]:
                link[here[0]], link[here[1]] = here[1], here[0]
                continue
            dirs = {q: _leave(brs[q[0]], q[1]) for q in here}
            opts = sorted(
                (float(dirs[a] @ dirs[b]), a, b)
                for k, a in enumerate(here)
                for b in here[k + 1 :]
                if dirs[a] is not None and dirs[b] is not None
            )
            for c, a, b in opts:
                if c > -0.94:  # more than 20 degrees
                    break
                if a not in link and b not in link:
                    link[a], link[b] = b, a
    out, seen = [], set()

    def walk(i, e):
        """Branches from end ``e`` of branch ``i`` onwards: [(branch, reversed)]."""
        run, cur = [], (i, e)
        while cur and cur[0] not in seen:
            seen.add(cur[0])
            run.append((cur[0], cur[1] == 1))
            cur = link.get((cur[0], 1 - cur[1]))
        return run, cur

    starts = [(i, e) for i in range(len(brs)) for e in (0, 1) if (i, e) not in link]
    for i, e in starts + [(i, 0) for i in range(len(brs))]:
        if i in seen:
            continue
        run, back = walk(i, e)
        pts = np.vstack([brs[k].pts[::-1] if r else brs[k].pts for k, r in run])
        ws = np.concatenate([brs[k].w[::-1] if r else brs[k].w for k, r in run])
        first, last = run[0], run[-1]
        ends = [brs[first[0]].ends[1 if first[1] else 0], brs[last[0]].ends[0 if last[1] else 1]]
        closed = back is not None and back[0] == run[0][0]
        if ends == [-1, -1] and len(pts) > 8 and np.hypot(*(pts[0] - pts[-1])) < 2.5:
            closed = True
        out.append(Path(pts, ws, [-1, -1] if closed else ends, brs[i].heavy, float(np.median(ws)), closed))
    return out


# ----------------------------------------------------------------------------- fitting
def _fit_line(p):
    c = p.mean(0)
    q = p - c
    a = 0.5 * math.atan2(2 * (q[:, 0] @ q[:, 1]), q[:, 0] @ q[:, 0] - q[:, 1] @ q[:, 1])
    u = np.array([math.cos(a), math.sin(a)])
    if (p[-1] - p[0]) @ u < 0:
        u = -u
    return c, u, np.abs(q[:, 0] * u[1] - q[:, 1] * u[0])


def _fit_arc(p):
    m = p.mean(0)
    q = p - m
    A = np.c_[2 * q, np.ones(len(q))]
    sol, *_ = np.linalg.lstsq(A, (q**2).sum(1), rcond=None)
    r2 = sol[2] + sol[:2] @ sol[:2]
    if r2 <= 0:
        return m, 0.0, np.full(len(p), np.inf)
    r = math.sqrt(r2)
    return m + sol[:2], r, np.abs(np.hypot(*(q - sol[:2]).T) - r)


def _longest(p, fit, tol, lo):
    """Number of leading points one primitive explains."""
    n = len(p)
    if n < lo or not fit(p[:lo], tol):
        return 0
    good, step = lo, lo
    while good < n:
        k = min(n, good + step)
        if not fit(p[:k], tol):
            break
        good, step = k, step * 2
    else:
        return n
    bad = k
    while bad - good > 1:
        mid = (good + bad) // 2
        if fit(p[:mid], tol):
            good = mid
        else:
            bad = mid
    return good


def _line_ok(p, tol):
    return float(_fit_line(p)[2].max()) <= tol


def _arc_ok(p, tol):
    c, r, err = _fit_arc(p)
    return 1.5 < r < 2e4 and float(err.max()) <= tol


def _sweep(p, c):
    a = np.unwrap(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))
    return float(a[-1] - a[0])


def segment(p: np.ndarray, tol: float) -> list[Prim]:
    """Cut an ordered run of points into lines and arcs, longest pieces first."""
    if len(p) < 2:
        return []
    if len(p) < 5:
        return [Prim("line", p)]
    nl = _longest(p, _line_ok, tol, 4)
    na = _longest(p, _arc_ok, tol, 8) if nl < len(p) else 0
    # grow from the straightest stretch, not from the start: look for the longest line anywhere
    if nl < len(p):
        best = (nl, 0)
        step = max(3, len(p) // 60)
        for s in range(step, len(p) - 4, step):
            if len(p) - s <= best[0]:
                break
            k = _longest(p[s:], _line_ok, tol, 4)
            if k > best[0]:
                best = (k, s)
        k, s = best
        chord = np.hypot(*(p[s + k - 1] - p[s])) if k else 0
        c, r, _ = _fit_arc(p[:na]) if na else (None, 0, None)
        if na == len(p) and abs(_sweep(p, c)) > 0.15 and chord < 0.6 * len(p):
            return [Prim("arc", p)]
        if k >= 4 and chord >= 12 and (na < 1.3 * k or chord > 40) and not _curved(p, s, k, tol):
            cut = max(1, min(int(0.1 * k), 3))  # the tolerance lets a line creep into a neighbouring arc
            a, b = (s + cut if s else 0), (s + k - cut if s + k < len(p) else len(p))
            return segment(p[:a], tol) + [Prim("line", p[a:b])] + segment(p[b:], tol)
        if na >= 8 and na >= 1.2 * nl and abs(_sweep(p[:na], c)) > 0.15:
            return [Prim("arc", p[:na]), *segment(p[na:], tol)]
    k = max(nl, 2)
    return [Prim("line", p[:k]), *segment(p[k:], tol)]


def _curved(p, s, k, tol) -> bool:
    """Is this 'line' only a piece of a large arc?"""
    a, b = max(0, s - k), min(len(p), s + 2 * k)
    if b - a < 1.5 * k or b - a < 16:
        return False
    q = p[a:b]
    if not _arc_ok(q, tol):
        return False
    return not _line_ok(q, tol)


def _solve(pr: Prim, w: float):
    p = pr.pts
    if pr.kind == "arc":
        pr.p, pr.r, _ = _fit_arc(p)
        pr.length = abs(_sweep(p, pr.p)) * pr.r
        return
    cut = min(int(w), len(p) // 6)
    q = p[cut : len(p) - cut] if len(p) - 2 * cut >= 4 else p
    pr.p, pr.u, _ = _fit_line(q)
    pr.length = float(np.hypot(*(p[-1] - p[0])))


def _cross(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _meet(A: Prim, B: Prim):
    """Intersection of two lines, or None when they are nearly parallel."""
    d = _cross(A.u, B.u)
    if abs(d) < 0.06:
        return None
    return A.p + A.u * (_cross(B.p - A.p, B.u) / d)


def _joint(A: Prim, B: Prim, w: float) -> np.ndarray:
    gap = (A.pts[-1] + B.pts[0]) / 2
    if A.kind == B.kind == "line":
        x = _meet(A, B)
        return x if x is not None and np.hypot(*(x - gap)) < 6 * w else gap
    if A.kind != B.kind:
        ln, arc = (A, B) if A.kind == "line" else (B, A)
        foot = ln.p + ln.u * ((arc.p - ln.p) @ ln.u)
        d = np.hypot(*(foot - arc.p))
        if abs(d - arc.r) < 2.0 and np.hypot(*(foot - gap)) < 6 * w:
            return foot
        if d < arc.r:
            t = math.sqrt(arc.r**2 - d**2)
            x = min((foot + ln.u * t, foot - ln.u * t), key=lambda q: np.hypot(*(q - gap)))
            if np.hypot(*(x - gap)) < 4 * w:
                return x
    return gap


def _fillet(A: Prim, F: Prim, B: Prim, tol: float) -> bool:
    """Make an arc between two lines exactly tangent to both; False when it is not a fillet."""
    x = _meet(A, B)
    if x is None:
        return False
    a, b = -A.u, B.u  # from the corner back along A, and on along B
    half = math.acos(max(-1.0, min(1.0, float(a @ b)))) / 2
    if not 0.15 < half < 1.5:
        return False
    bis = (a + b) / np.hypot(*(a + b))
    k = 1 / math.sin(half)
    # the points lie on the circle of radius r round x + bis*k*r: least squares in r
    q = F.pts - x
    s, n2 = q @ bis, (q**2).sum(1)
    # |q|^2 - 2 k r s + (k^2 - 1) r^2 = 0, the root on the corner's side
    disc = np.maximum((k * s) ** 2 - (k * k - 1) * n2, 0)
    r = float(np.median((k * s + np.sqrt(disc)) / (k * k - 1)))
    if r <= 0:
        return False
    c = x + bis * k * r
    if np.quantile(np.abs(np.hypot(*(F.pts - c).T) - r), 0.8) > 1.6 * tol:
        return False
    t = r / math.tan(half)
    F.p, F.r, F.a, F.b = c, r, x + a * t, x + b * t
    A.b, B.a = F.a, F.b
    return True


def fit_path(path: Path, stroke: float, tol: float) -> None:
    """Points of a path -> primitives that meet each other."""
    ok = path.w < 1.35 * stroke  # junctions, corners and arrow heads widen the stroke
    p = path.pts[ok] if ok.sum() >= max(5, 0.3 * len(ok)) else path.pts
    if path.closed and len(p) > 12:
        c, r, err = _fit_arc(p)
        if np.quantile(err, 0.95) <= 1.5 * tol and r > 1.5:
            path.prims = [Prim("arc", p, p=c, r=r, length=2 * math.pi * r)]
            return
        first = segment(p, tol)
        longest = max(range(len(first)), key=lambda i: (first[i].kind == "line", len(first[i].pts)))
        at = sum(len(q.pts) for q in first[:longest]) + len(first[longest].pts) // 2
        p = np.roll(p, -at, axis=0)  # start in the middle of the longest side
    prims = [q for q in segment(p, tol) if len(q.pts) >= 2]
    # crumbs left at corners are not sides
    prims = [q for q in prims if len(q.pts) >= 4 or len(prims) == 1]
    for q in prims:
        _solve(q, stroke)
    out: list[Prim] = []
    for q in prims:  # one side cut in two
        last = out[-1] if out else None
        if last and last.kind == q.kind == "line" and abs(_cross(last.u, q.u)) < 0.06:
            both = np.vstack([last.pts, q.pts])
            if _line_ok(both, 1.6 * tol):
                last.pts = both
                _solve(last, stroke)
                continue
        out.append(q)
    out = _round_corners(out, stroke, tol, path.closed)
    if not path.closed:  # a stroke that ends on another one bends a little just before it
        while len(out) > 1 and path.ends[0] >= 0 and _hook(out[0], out[1], stroke):
            out.pop(0)
        while len(out) > 1 and path.ends[1] >= 0 and _hook(out[-1], out[-2], stroke):
            out.pop()
    path.prims = out


def _hook(end: Prim, before: Prim, stroke: float) -> bool:
    return end.length < 2 * stroke and before.kind == "line" and before.length > 3 * end.length


def _round_corners(prims: list[Prim], stroke: float, tol: float, ring: bool) -> list[Prim]:
    """Small fillets and chamfers come out as a few crumbs between two sides: replace them by the one
    arc or cut that explains their points best."""

    def side(q):
        return q.kind == "line" and q.length > max(3 * stroke, 16)

    if sum(side(q) for q in prims) < 2:
        return prims
    if ring:
        k = max(range(len(prims)), key=lambda i: (side(prims[i]), prims[i].length))
        prims = prims[k:] + prims[:k] + [prims[k]]
    out: list[Prim] = []
    i = 0
    while i < len(prims):
        out.append(prims[i])
        j = next((m for m in range(i + 1, len(prims)) if side(prims[m])), None)
        if not side(prims[i]) or j is None:
            i += 1
            continue
        mid = prims[i + 1 : j]
        blunt = float(prims[i].u @ prims[j].u) > 0.5  # the direction changes by less than 60 degrees
        if mid and blunt and sum(q.length for q in mid) < 1.6 * stroke:
            mid = []  # the line is only blotted there; the two sides meet in a corner
        if mid:
            out += _one_corner(prims[i], mid, prims[j], tol)
        i = j
    return out[:-1] if ring else out


def _one_corner(A: Prim, mid: list[Prim], B: Prim, tol: float) -> list[Prim]:
    pts = np.vstack([q.pts for q in mid])
    if len(pts) < 4 or len(mid) == 1 and mid[0].kind == "line" and mid[0].length > 30:
        return mid
    x = _meet(A, B)
    if x is None:
        return mid
    reach = max(np.hypot(*(pts[0] - x)), np.hypot(*(pts[-1] - x)))
    along = float(np.abs(np.diff(pts, axis=0)).sum())
    if along > 2.6 * reach:
        return mid
    arc, cut = Prim("arc", pts), Prim("line", pts)
    _solve(cut, 0)
    a, b = Prim("line", A.pts, A.p, A.u), Prim("line", B.pts, B.p, B.u)
    round_err = np.inf
    if _fillet(a, arc, b, 1.5 * tol):
        arc.length = arc.r * (math.pi / 2)
        round_err = float(np.quantile(np.abs(np.hypot(*(pts - arc.p).T) - arc.r), 0.8))
    cut_err = float(np.quantile(_fit_line(pts)[2], 0.8))
    if min(round_err, cut_err) > 1.2 * tol:
        return mid
    if round_err <= cut_err:
        return [arc]
    return [cut]


def square_up(paths: list[Path], max_tilt: float = 0.006) -> None:
    """Nearly level / upright lines become exact; lines on one level get the same coordinate."""
    rows: dict[int, list[Prim]] = {0: [], 1: []}
    for path in paths:
        for q in path.prims:
            if q.kind != "line":
                continue
            tilt = max_tilt + 0.8 / max(q.length, 1)
            for axis in (0, 1):  # 0: level, u = (±1, 0);  1: upright
                if abs(q.u[1 - axis]) < tilt and q.length >= 6:
                    q.fixed = True
                    s = math.copysign(1.0, q.u[axis])
                    q.u = np.array([s, 0.0] if axis == 0 else [0.0, s])
                    rows[axis].append(q)
    for axis, qs in rows.items():
        k = 1 - axis
        qs.sort(key=lambda q: q.p[k])
        group: list[Prim] = []
        for q in [*qs, None]:
            if group and (q is None or q.p[k] - group[-1].p[k] > 0.35 or q.p[k] - group[0].p[k] > 1.0):
                m = sum(g.p[k] * g.length for g in group) / sum(g.length for g in group)
                for g in group:
                    g.p = g.p.copy()
                    g.p[k] = m
                group = []
            if q is not None:
                group.append(q)


def connect(paths: list[Path], nodes: np.ndarray, stroke: float, tol: float) -> None:
    for path in paths:
        P = path.prims
        n = len(P)
        if not n or (path.closed and n == 1):
            continue
        for q in P:
            q.a = q.b = None
        ring = path.closed
        for i in range(n):
            if P[i].kind == "arc" and (ring or 0 < i < n - 1):
                A, B = P[i - 1], P[(i + 1) % n]
                if A.kind == B.kind == "line" and A is not B:
                    _fillet(A, P[i], B, tol)
        for i in range(n if ring else n - 1):
            A, B = P[i], P[(i + 1) % n]
            if A.b is None or B.a is None:
                A.b = B.a = _joint(A, B, stroke)
        if not ring:
            for q, side in ((P[0], "a"), (P[-1], "b")):
                end = q.pts[0] if side == "a" else q.pts[-1]
                setattr(q, side, q.p + q.u * ((end - q.p) @ q.u) if q.kind == "line" else end)

    # ends at junctions
    at: dict[int, list[tuple[Path, int]]] = {}
    for path in paths:
        for e in (0, 1):
            if path.prims and path.ends[e] >= 0:
                at.setdefault(path.ends[e], []).append((path, e))
    strokes = [(path, q) for path in paths for q in path.prims if q.a is not None]
    if not strokes:
        return
    lo = np.array([np.minimum(q.a, q.b) - (q.r if q.kind == "arc" else 0) for _, q in strokes]) - 2 * stroke
    hi = np.array([np.maximum(q.a, q.b) + (q.r if q.kind == "arc" else 0) for _, q in strokes]) + 2 * stroke
    for node, ends in at.items():
        x = nodes[node]
        mine = {id(path.prims[0 if e == 0 else -1]) for path, e in ends}
        near = [strokes[i] for i in np.flatnonzero(np.all((lo <= x) & (x <= hi), axis=1))]
        near = [(p, q) for p, q in near if id(q) not in mine and _distance(q, x) < 1.2 * stroke]
        for heavy in (True, False):
            group = [(path, e) for path, e in ends if path.heavy == heavy]
            if not group:
                continue
            hosts = [q for p, q in near if p.heavy == heavy] or ([q for _, q in near] if not heavy else [])
            prims = [path.prims[0 if e == 0 else -1] for path, e in group]
            common = None if hosts else _common([q for q in prims if q.kind == "line"], x, stroke)
            for (_, e), q in zip(group, prims, strict=True):
                target = common
                for host in hosts:
                    target = _hit(q, host, x, stroke)
                    if target is not None:
                        break
                if target is not None:
                    setattr(q, "a" if e == 0 else "b", target)


def _distance(q: Prim, x) -> float:
    if q.kind == "arc":
        return abs(float(np.hypot(*(x - q.p))) - q.r)
    t = (x - q.p) @ q.u
    t0, t1 = sorted(((q.a - q.p) @ q.u, (q.b - q.p) @ q.u))
    return float(np.hypot(*(q.p + q.u * min(max(t, t0), t1) - x)))


def _hit(q: Prim, host: Prim, x, w: float):
    if q.kind == host.kind == "line":
        p = _meet(q, host)
        if p is None or np.hypot(*(p - x)) > 3 * w:
            return None
        if host.fixed:  # exactly on the host
            k = 1 if host.u[0] else 0
            p = p.copy()
            p[k] = host.p[k]
        return p + _past(q, p)
    ln, arc = (q, host) if q.kind == "line" else (host, q)
    if ln.kind != "line":
        return None
    foot = ln.p + ln.u * ((arc.p - ln.p) @ ln.u)
    d = float(np.hypot(*(foot - arc.p)))
    t = math.sqrt(max(arc.r**2 - d * d, 0))
    p = min((foot + ln.u * t, foot - ln.u * t), key=lambda s: np.hypot(*(s - x)))
    return p + _past(q, p) if np.hypot(*(p - x)) < 2 * w else None


def _past(q: Prim, p) -> np.ndarray:
    """A hair (0.03 px) beyond the host, so that the two really cross whatever the rounding."""
    d = p - q.pts.mean(0)
    if q.kind == "line":
        d = q.u * (d @ q.u)
    return 0.03 * d / max(float(np.hypot(*d)), 1e-9)


def _common(lines: list[Prim], x, w: float):
    """One point for all strokes that end at a junction."""
    if len(lines) < 2:
        return None
    level = next((q for q in lines if q.fixed and q.u[0]), None)
    upright = next((q for q in lines if q.fixed and q.u[1]), None)
    if level and upright:
        p = np.array([upright.p[0], level.p[1]])
    else:
        N = np.array([[-q.u[1], q.u[0]] for q in lines])
        wgt = np.array([1e3 if q.fixed else math.sqrt(max(q.length, 1)) for q in lines])
        sol, _, rank, _ = np.linalg.lstsq(
            N * wgt[:, None], wgt * np.array([m @ q.p for m, q in zip(N, lines, strict=True)]), rcond=1e-3
        )
        if rank < 2:
            return None
        p = sol
    return p if np.hypot(*(p - x)) < 3 * w else None


# ----------------------------------------------------------------------------- output
def _arc_points(q: Prim):
    a0 = math.atan2(*(q.a - q.p)[::-1])
    sweep = _sweep(q.pts, q.p)
    a1 = math.atan2(*(q.b - q.p)[::-1])
    turn = (a1 - a0) % (2 * math.pi)
    if sweep < 0:
        turn -= 2 * math.pi
    n = max(2, int(math.ceil(abs(turn) / ARC_STEP)))
    mid = [q.p + q.r * np.array([math.cos(a0 + turn * k / n), math.sin(a0 + turn * k / n)]) for k in range(1, n)]
    return [q.a, *mid, q.b]


def _skew(paths) -> float:
    """Rotation of the sheet on the scanner, radians."""
    ang, wgt = [], []
    for path in paths:
        for q in path.prims:
            if q.kind == "line" and q.length > 200:
                a = math.atan2(q.u[1], q.u[0])
                a -= round(a / (math.pi / 2)) * (math.pi / 2)
                if abs(a) < 0.06:
                    ang.append(a)
                    wgt.append(q.length)
    if len(ang) < 4:
        return 0.0
    o = np.argsort(ang)
    c = np.cumsum(np.array(wgt)[o])
    return float(np.array(ang)[o][np.searchsorted(c, c[-1] / 2)])


def trace(ink: np.ndarray, mm: float, cancelled=lambda: False) -> tuple[list[Segment], float]:
    """(segments in sheet mm, skew in radians).  ``mm`` is the size of a pixel."""
    brs, nodes, touching = branches(ink)
    if not brs:
        return [], 0.0
    thin, outline = classify(brs)
    split = math.sqrt(thin * outline) if outline > thin else 0.0
    for b in brs:
        short = len(b.pts) < 4 * outline and min(b.ends) >= 0  # a small cut between two close lines looks blotted
        b.heavy = not split or split < b.width < (6 if short else 2.2) * outline and not _tapered(b, thin, outline)
    paths = join(brs, nodes, outline > thin)
    log.info("Scan: %d strokes, line widths %.2f and %.2f mm", len(paths), thin * mm, outline * mm)
    tol = max(0.75, 0.11 * outline)
    if outline <= thin:  # a stub between two junctions is too short to have a direction of its own
        stubs = [p for p in paths if len(p.pts) < 2.5 * outline and min(p.ends) >= 0 and p.ends[0] != p.ends[1]]
        touching |= {(min(p.ends), max(p.ends)) for p in stubs}
        gone = {id(p) for p in stubs}
        paths = [p for p in paths if id(p) not in gone]

    def fit():
        for path in paths:
            if cancelled():
                raise RuntimeError("Cancelled")
            path.prims = []
            if len(path.pts) >= 3:
                fit_path(path, outline if path.heavy else thin, tol)

    fit()
    skew = _skew(paths)
    if abs(skew) * max(ink.shape) > 1.0:  # more than a pixel over the sheet
        c, s = math.cos(-skew), math.sin(-skew)
        R = np.array([[c, s], [-s, c]])
        mid = np.array(ink.shape[::-1]) / 2
        for path in paths:
            path.pts = (path.pts - mid) @ R + mid
        if len(nodes):
            nodes = (nodes - mid) @ R + mid
        fit()
    else:
        skew = 0.0
    square_up(paths)
    connect(paths, nodes, outline, tol)

    out = []
    for path in paths:
        width = round((outline if path.heavy else thin) * mm, 3)
        for q in path.prims:
            if path.closed and len(path.prims) == 1 and q.kind == "arc":
                a = np.linspace(0, 2 * math.pi, 49)
                ring = np.c_[q.p[0] + q.r * np.cos(a), q.p[1] + q.r * np.sin(a)] * mm
                ring[-1] = ring[0]
                out.append(_seg(SegmentKind.CIRCLE, ring, width, tuple(q.p * mm), q.r * mm))
            elif q.a is None or np.hypot(*(q.a - q.b)) < 0.5:
                continue
            elif q.kind == "arc":
                out.append(_seg(SegmentKind.ARC, np.array(_arc_points(q)) * mm, width, tuple(q.p * mm), q.r * mm))
            else:
                ends = []
                for e in (q.a, q.b):  # a line is never bent to reach its neighbour: a short link does that
                    foot = q.p + q.u * ((e - q.p) @ q.u)
                    if np.hypot(*(foot - e)) > max(1.5, 0.5 * outline):
                        out.append(_seg(SegmentKind.LINE, np.array([foot, e]) * mm, width))
                        e = foot
                    ends.append(e)
                out.append(_seg(SegmentKind.LINE, np.array(ends) * mm, width))
    if outline <= thin:
        out += [
            _seg(SegmentKind.LINE, np.array(ab) * mm, round(outline * mm, 3)) for ab in _links(paths, nodes, touching, outline)
        ]
    if outline > thin:
        heavy = [g for g in out if g.width == round(outline * mm, 3)]
        out += _bridges(heavy, 1.4 * outline * mm)
    else:
        out += _bridges(out, max(1.4 * outline, 10) * mm)
    return out, skew


def _links(paths: list[Path], nodes: np.ndarray, touching, stroke: float) -> list[tuple]:
    """Short lines between junctions so close together that the stroke between them was lost in them."""
    ends: dict[int, list[np.ndarray]] = {}
    for path in paths:
        for e, q in ((0, path.prims[0]), (1, path.prims[-1])) if path.prims else ():
            if path.ends[e] >= 0 and q.a is not None:
                ends.setdefault(path.ends[e], []).append(q.a if e == 0 else q.b)
    out = []
    for a, b in touching:
        pairs = [
            (float(np.hypot(*(p - q))), tuple(p), tuple(q)) for p in ends.get(a, [nodes[a]]) for q in ends.get(b, [nodes[b]])
        ]
        out += [(p, q) for d, p, q in {(round(d, 2), p, q) for d, p, q in pairs} if 1e-3 < d < 6 * stroke]
    return out


def _bridges(segs: list[Segment], reach: float) -> list[Segment]:
    """Where strokes run into each other (two lines closer than a stroke width), ends can miss their
    neighbour by less than the line is wide.  Close those gaps with a short line."""
    from shapely import STRtree
    from shapely.geometry import LineString, Point

    if len(segs) < 2:
        return []
    lines = [LineString(g.points) for g in segs]
    tree = STRtree(lines)
    ends = [(i, Point(g.points[k])) for i, g in enumerate(segs) if g.kind != SegmentKind.CIRCLE for k in (0, -1)]
    loose = []
    for i, e in ends:
        near = [j for j in tree.query(e.buffer(reach)) if j != i]
        if not any(lines[j].distance(e) < 1e-6 for j in near):
            loose.append((i, e, near))
    out, done = [], set()
    for a, (i, e, near) in enumerate(loose):
        if a in done:
            continue
        mates = [
            (e.distance(q), b)
            for b, (j, q, _) in enumerate(loose)
            if b != a and j != i and b not in done and e.distance(q) < reach
        ]
        if mates:
            _, b = min(mates)
            done.add(b)
            q = loose[b][1]
        else:
            hits = [(lines[j].distance(e), j) for j in near if lines[j].distance(e) < reach]
            if not hits:
                continue
            j = min(hits)[1]
            q = min((Point(p) for p in segs[j].points), key=lambda p: p.distance(e))
            if q.distance(e) > reach:
                q = lines[j].interpolate(lines[j].project(e))
                far = max(q.distance(e), 1e-9)  # a hair beyond the line, whatever the rounding
                q = Point(q.x + 0.002 * (q.x - e.x) / far, q.y + 0.002 * (q.y - e.y) / far)
        done.add(a)
        if q.distance(e) > 1e-9:
            out.append(_seg(SegmentKind.LINE, [(e.x, e.y), (q.x, q.y)], segs[i].width))
    return out


def _seg(kind, pts, width, center=None, radius=None) -> Segment:
    return Segment(
        kind=kind,
        points=[(round(float(x), 5), round(float(y), 5)) for x, y in pts],  # ends that meet are equal
        width=width,
        center=tuple(float(v) for v in center) if center is not None else None,
        radius=radius,
    )
