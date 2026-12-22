"""Reconstruct a revolved part from an orthographic wireframe view (e.g. an isometric
PDF export of a 3D model that shows every edge, hidden ones included).

Method (exact for orthographic projections of solids of revolution):

1. Every curve is fitted with a conic. Circular edges of the part all appear as
   ellipses with the same orientation and axis ratio k = minor/major (k = 1/sqrt(3)
   for a true isometric view). Their major semi-axis is the circle radius (to scale).
2. The ellipse centres lie on the projected part axis; the position along it,
   divided by sqrt(1 - k^2), is the axial coordinate t.
   Each circle therefore gives one vertex (t, r) of the half-profile.
3. The other curves are face boundaries along a meridian: straight seam lines of
   cylinders/cones and meridian arcs of fillets (tori). Their end points lie on two
   circles, which tells which profile vertices are joined, and by what (line or arc).
   Interior points of a meridian arc are mapped back to (t, r) exactly, so a fillet's
   centre and radius are measured, not assumed.
4. Vertices still missing a neighbour are joined by planar faces (same t).
5. The profile is walked as one closed loop and checked.

Everything is in drawing units (PDF points) until a scale is applied: a wireframe
picture has no dimensions, so absolute size must come from one known dimension.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from core.models.drawing import Page

log = logging.getLogger(__name__)


class ReconstructionError(RuntimeError):
    pass


# --------------------------------------------------------------------------- curves
@dataclass(eq=False)
class Curve:
    pts: np.ndarray  # (n, 2) sheet coordinates
    kind: str = "unknown"  # "line" | "ellipse" | "unknown"
    cx: float = 0.0
    cy: float = 0.0
    a: float = 0.0  # semi-major
    b: float = 0.0  # semi-minor
    angle: float = 0.0  # major-axis direction, degrees in [0, 180)
    residual: float = 0.0


def fit_conic_ellipse(P: np.ndarray) -> Curve | None:
    """Algebraic conic fit (normalised SVD). Returns an ellipse Curve or None."""
    x, y = P[:, 0], P[:, 1]
    mx, my = x.mean(), y.mean()
    sc = max(x.std(), y.std(), 1e-12)
    xs, ys = (x - mx) / sc, (y - my) / sc
    D = np.column_stack([xs * xs, xs * ys, ys * ys, xs, ys, np.ones_like(xs)])
    _, _, vt = np.linalg.svd(D, full_matrices=False)
    A, B, C, Dd, E, F = vt[-1]
    if B * B - 4 * A * C >= 0:
        return None
    cx, cy = np.linalg.solve(np.array([[2 * A, B], [B, 2 * C]]), [-Dd, -E])
    F0 = A * cx * cx + B * cx * cy + C * cy * cy + Dd * cx + E * cy + F
    w, v = np.linalg.eigh(np.array([[A, B / 2], [B / 2, C]]))
    if np.any(-F0 / w <= 0):
        return None
    axes = np.sqrt(-F0 / w)
    i = int(np.argmax(axes))
    ang = math.degrees(math.atan2(v[1, i], v[0, i])) % 180.0
    c = Curve(P, "ellipse", cx * sc + mx, cy * sc + my, axes.max() * sc, axes.min() * sc, ang)
    c.residual = float(_ellipse_distance(c, P).max())
    return c


def _ellipse_distance(c: Curve, P: np.ndarray) -> np.ndarray:
    """Approximate distance of points from the ellipse (exact enough for checks)."""
    th = math.radians(c.angle)
    M = np.array([math.cos(th), math.sin(th)])
    N = np.array([-math.sin(th), math.cos(th)])
    d = P - [c.cx, c.cy]
    u, w = d @ M / c.a, d @ N / c.b
    rho = np.sqrt(u * u + w * w)
    return np.abs(rho - 1.0) * np.minimum(c.a, np.maximum(c.b, rho * c.b))


def extract_polylines(page: Page) -> list[np.ndarray]:
    """Join each segment's points; consecutive pieces are chained when they touch."""
    out = []
    for s in page.segments:
        P = np.array(s.points, dtype=float)
        if len(P) >= 2 and np.ptp(P, axis=0).max() > 1e-6:
            out.append(P)
    return out


def coordinate_quantum(polys: list[np.ndarray]) -> float:
    """Grid step of the file's coordinates (exporters often round, e.g. to 0.25 pt)."""
    vals = np.unique(np.round(np.concatenate([P.ravel() for P in polys]), 9))
    d = np.diff(vals)
    d = d[d > 1e-7]
    return float(d.min()) if len(d) else 0.0


def classify(polys: list[np.ndarray], line_tol: float, ell_tol: float = 0.0) -> list[Curve]:
    curves = []
    for P in polys:
        # straight?
        d = P[-1] - P[0]
        L = float(np.hypot(*d))
        if L > 0:
            n = np.array([-d[1], d[0]]) / L
            if np.abs((P - P[0]) @ n).max() <= line_tol:
                curves.append(Curve(P, "line"))
                continue
        if len(P) >= 5:
            c = fit_conic_ellipse(P)
            if c is not None and c.residual <= max(ell_tol, line_tol, 1.5e-3 * c.a):
                curves.append(c)
                continue
        curves.append(Curve(P, "unknown"))
    return curves


# ------------------------------------------------------------------- reconstruction
@dataclass
class ProfileVertex:
    t: float
    r: float
    sources: int = 1


@dataclass
class ProfileEdge:
    i: int
    j: int
    kind: str  # "line" | "arc" | "plane"
    arc_center: tuple[float, float] | None = None  # (t, r)
    arc_radius: float | None = None
    arc_mid: tuple[float, float] | None = None
    fit_residual: float = 0.0
    samples: list = field(default_factory=list, repr=False)  # (t, r) points of all meridians


@dataclass
class WireframeProfile:
    """Closed half-profile in drawing units (t = axial, r = radius)."""

    vertices: list[ProfileVertex]
    loop: list[int]  # vertex indices in order around the profile
    edges: list[ProfileEdge]  # edges[k] joins loop[k] -> loop[k+1]
    k_ratio: float
    view_angle_deg: float
    axis_offset_rms: float
    warnings: list[str] = field(default_factory=list)

    @property
    def max_radius(self) -> float:
        return max(v.r for v in self.vertices)

    @property
    def length(self) -> float:
        ts = [v.t for v in self.vertices]
        return max(ts) - min(ts)


def _dominant_family(ells: list[Curve]) -> tuple[float, float]:
    """Most common (angle, ratio) among ellipses, weighted by size."""
    votes: dict[tuple[int, int], float] = defaultdict(float)
    for e in ells:
        votes[(round(e.angle) % 180, round(100 * e.b / e.a))] += e.a
    (ang, ratio), _ = max(votes.items(), key=lambda kv: kv[1])
    fam = [e for e in ells if _angdiff(e.angle, ang) < 1.5 and abs(100 * e.b / e.a - ratio) < 1.5]
    w = np.array([e.a for e in fam])
    # circular mean of the angle (period 180)
    z = np.sum(w * np.exp(2j * np.radians([e.angle for e in fam])))
    mean_ang = (math.degrees(np.angle(z)) / 2) % 180
    k = float(np.sum(w * np.array([e.b / e.a for e in fam])) / w.sum())
    return mean_ang, k


def _angdiff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def reconstruct(page: Page, merge_tol: float | None = None) -> WireframeProfile:
    polys = extract_polylines(page)
    if not polys:
        raise ReconstructionError("The page has no vector curves.")
    size = max(page.width_mm, page.height_mm)
    q = coordinate_quantum(polys)
    curves = classify(polys, line_tol=max(1e-4 * size, 2 * q), ell_tol=4 * q)
    ells = [c for c in curves if c.kind == "ellipse"]
    if len(ells) < 3:
        raise ReconstructionError("Too few elliptical edges: this does not look like a view of a revolved part.")

    ang, k = _dominant_family(ells)
    if not 0.05 < k < 0.995:
        raise ReconstructionError(
            f"The circular edges are seen almost {'edge-on' if k <= 0.05 else 'face-on'} (minor/major = {k:.3f}); "
            "axial positions cannot be recovered from this view."
        )
    th = math.radians(ang)
    M = np.array([math.cos(th), math.sin(th)])  # ellipse major direction (image of a radial direction)
    N = np.array([-math.sin(th), math.cos(th)])  # minor direction = projected axis direction
    s_ax = math.sqrt(1 - k * k)  # projected length of a unit axial step

    circles = [e for e in ells if _angdiff(e.angle, ang) < 1.0 and abs(e.b / e.a - k) < 0.01]
    others = [c for c in curves if c not in circles and c.kind != "unknown"]
    unknown = [c for c in curves if c.kind == "unknown"]

    centres = np.array([[c.cx, c.cy] for c in circles])
    # Axis line through the centres, along N.
    O = centres.mean(axis=0)
    perp = (centres - O) @ M
    axis_rms = float(np.sqrt(np.mean(perp**2)))
    O = O + M * float(np.median(perp))
    perp = (centres - O) @ M
    ts = (centres - O) @ N / s_ax
    rs = np.array([c.a for c in circles])

    size_ref = float(rs.max())
    tol = merge_tol if merge_tol is not None else max(2e-4 * size_ref, 3 * q)
    if np.abs(perp).max() > 20 * tol:
        raise ReconstructionError(
            f"Circle centres are not on one axis (max offset {np.abs(perp).max():.3g}): not a single revolved part."
        )

    # Merge arcs that belong to the same circle.
    vertices: list[ProfileVertex] = []
    owner: list[int] = []
    for t, r in zip(ts, rs, strict=True):
        for vi, v in enumerate(vertices):
            if abs(v.t - t) <= tol and abs(v.r - r) <= tol:
                n = v.sources
                v.t, v.r, v.sources = (v.t * n + t) / (n + 1), (v.r * n + r) / (n + 1), n + 1
                owner.append(vi)
                break
        else:
            vertices.append(ProfileVertex(float(t), float(r)))
            owner.append(len(vertices) - 1)

    # Joint refinement: all circles share the view (axis line, orientation, ratio k);
    # each circle only adds its own (t, r). Fitting every point together removes the
    # bias of fitting short arcs one by one.
    O, th, k, ts_r, rs_r, rms = _refine_view(
        [c.pts for c in circles], owner, O, th, k, np.array([v.t for v in vertices]), np.array([v.r for v in vertices])
    )
    # With the view known, each arc alone gives a precise (t, r): regroup arcs into
    # circles with a tight tolerance (isolines on a small chamfer are close together),
    # then refine jointly once more.
    for _ in range(2):
        vertices, owner = _group_arcs([c.pts for c in circles], O, th, k, loose=3 * q)
        O, th, k, ts_r, rs_r, rms = _refine_view(
            [c.pts for c in circles], owner, O, th, k, np.array([v.t for v in vertices]), np.array([v.r for v in vertices])
        )
        for vi, v in enumerate(vertices):
            v.t, v.r = float(ts_r[vi]), float(rs_r[vi])
    M = np.array([math.cos(th), math.sin(th)])
    N = np.array([-math.sin(th), math.cos(th)])
    s_ax = math.sqrt(1 - k * k)
    log.info("View refinement: k=%.6f (isometric 0.577350), %d circles, fit rms %.4f drawing units", k, len(vertices), rms)

    A_img = N * s_ax  # image of the unit axial vector

    def centre_img(v: ProfileVertex) -> np.ndarray:
        return O + A_img * v.t

    def on_circle(p: np.ndarray) -> tuple[int, np.ndarray] | None:
        best = None
        for vi, v in enumerate(vertices):
            d = p - centre_img(v)
            u, w = d @ M / v.r, d @ N / (k * v.r)
            err = abs(math.hypot(u, w) - 1.0) * v.r
            if best is None or err < best[0]:
                best = (err, vi, d / v.r)
        if best and best[0] <= 5 * tol:
            return best[1], best[2]
        return None

    warnings: list[str] = []
    match_tol = max(4 * q, 0.5 * tol)

    def circle_candidates(p: np.ndarray) -> list[tuple[float, int, np.ndarray]]:
        out = []
        for vi, v in enumerate(vertices):
            d = p - centre_img(v)
            u, w = d @ M / v.r, d @ N / (k * v.r)
            err = abs(math.hypot(u, w) - 1.0) * v.r
            if err <= match_tol:
                out.append((err, vi, d / v.r))
        return out

    def match_ends(c: Curve):
        """Best (circle, circle) pair for both ends that lies on one meridian."""
        best = None
        for e0, i, W0 in circle_candidates(c.pts[0]):
            for e1, j, W1 in circle_candidates(c.pts[-1]):
                if i == j:
                    continue
                dw = float(np.linalg.norm(W0 - W1))
                if dw > 0.02:
                    continue
                score = e0 + e1 + dw * vertices[i].r
                if best is None or score < best[0]:
                    best = (score, i, W0, j, W1)
        return best

    # 1. Map every meridian curve (seam line, fillet arc, radial line on a plane) into
    #    profile space (t, r). Its end points sit on two circles at the same meridian angle.
    pieces: dict[tuple[int, int], ProfileEdge] = {}
    used_curves = 0
    for c in others:
        m = match_ends(c)
        if m is None:
            continue  # not a meridian curve between two circles
        _, i, W0, j, W1 = m
        used_curves += 1
        W = (W0 + W1) / 2
        key = (min(i, j), max(i, j))
        vi, vj = vertices[key[0]], vertices[key[1]]
        chord = math.hypot(vj.t - vi.t, vj.r - vi.r)
        Mat = np.column_stack([A_img, W])
        cond_ok = abs(np.linalg.det(Mat)) > 0.1 * s_ax
        edge = ProfileEdge(key[0], key[1], "line")
        if cond_ok and len(c.pts) >= 5:
            tr = np.linalg.solve(Mat, (c.pts - O).T).T
            ctr, rad, res = _fit_circle(tr)
            line_res = _line_residual(tr)
            sag = rad - math.sqrt(max(rad * rad - chord * chord / 4, 0.0)) if rad > chord / 2 else rad
            if rad < 50 * chord and sag > 3 * q / s_ax and res < line_res:
                mid = _arc_midpoint(tr, ctr, rad)
                edge = ProfileEdge(key[0], key[1], "arc", (ctr[0], ctr[1]), rad, (mid[0], mid[1]), res, [tr])
            else:
                edge.fit_residual = line_res
        prev = pieces.get(key)
        if prev is not None and prev.kind == "arc" and edge.kind == "arc":
            edge.samples = prev.samples + edge.samples
        if prev is None or (edge.kind == "arc" and (prev.kind != "arc" or edge.fit_residual < prev.fit_residual)):
            if prev is not None and prev.kind != edge.kind and prev.kind == "arc":
                continue
            pieces[key] = edge

    # 2. One face can produce several near-duplicate straight pieces whose ends snapped
    #    to neighbouring isoline circles (they nearly coincide in the image at the seam's
    #    angle). Group such pieces per face and keep the end pair whose line passes
    #    through the most circles: the face's own isolines lie on its true line.
    def tr(x: int) -> np.ndarray:
        return np.array([vertices[x].t, vertices[x].r])

    all_tr = np.array([[v.t, v.r] for v in vertices])
    on_tol = 0.4 * q

    def support(i: int, j: int) -> tuple[int, float]:
        a, b = tr(i), tr(j)
        d = b - a
        L = float(np.linalg.norm(d))
        if L == 0:
            return 0, 0.0
        u = ((all_tr - a) @ d) / (L * L)
        off = np.abs((all_tr - a) @ np.array([-d[1], d[0]])) / L
        mask = (u >= -1e-6) & (u <= 1 + 1e-6) & (off <= on_tol)
        return int(mask.sum()), float(off[mask].sum())

    line_keys = [key for key, e in pieces.items() if e.kind == "line"]
    parent = {key: key for key in line_keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    dup_tol = 4 * q
    for m, k1 in enumerate(line_keys):
        a1, b1 = tr(k1[0]), tr(k1[1])
        for k2 in line_keys[m + 1 :]:
            a2, b2 = tr(k2[0]), tr(k2[1])
            if (np.linalg.norm(a1 - a2) <= dup_tol and np.linalg.norm(b1 - b2) <= dup_tol) or (
                np.linalg.norm(a1 - b2) <= dup_tol and np.linalg.norm(b1 - a2) <= dup_tol
            ):
                parent[find(k1)] = find(k2)
    faces: dict = defaultdict(list)
    for key in line_keys:
        faces[find(key)].append(key)
    chosen: dict[tuple[int, int], ProfileEdge] = {key: e for key, e in pieces.items() if e.kind != "line"}
    for members in faces.values():
        ends = sorted({x for key in members for x in key})
        best = None
        for m, i in enumerate(ends):
            for j in ends[m + 1 :]:
                cnt, off = support(i, j)
                length = float(np.linalg.norm(tr(i) - tr(j)))
                score = (cnt, -off)
                if length > 0 and (best is None or score > best[0]):
                    best = (score, (min(i, j), max(i, j)))
        if best is not None:
            chosen[best[1]] = ProfileEdge(best[1][0], best[1][1], "line")

    # Pieces that merely run along another piece (a partial isoline) are dropped.
    def covered(key: tuple[int, int], by: ProfileEdge) -> bool:
        pts = [tr(x) for x in key]
        a, b = tr(by.i), tr(by.j)
        if by.kind == "arc" and by.arc_center is not None:
            c = np.array(by.arc_center)
            return all(abs(np.linalg.norm(pt - c) - by.arc_radius) <= cover_tol for pt in pts)
        d = b - a
        L2 = float(d @ d)
        if L2 == 0:
            return False
        for pt in pts:
            u = float((pt - a) @ d) / L2
            if not -1e-6 <= u <= 1 + 1e-6 or np.linalg.norm(a + u * d - pt) > cover_tol:
                return False
        return True

    cover_tol = on_tol
    edges = {}
    for key, e in chosen.items():
        if any(other != key and covered(key, pe) for other, pe in chosen.items()):
            continue
        edges[key] = e
    deg = defaultdict(int)
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1

    # 3. Planar faces without radial isolines: open vertices at the same t.
    short = [vi for vi in deg if deg[vi] < 2]
    groups: list[list[int]] = []
    for vi in sorted(short, key=lambda x: vertices[x].t):
        if groups and abs(vertices[groups[-1][0]].t - vertices[vi].t) <= 2 * tol:
            groups[-1].append(vi)
        else:
            groups.append([vi])
    for g in groups:
        seq = sorted(g, key=lambda x: vertices[x].r)
        if len(seq) % 2:
            continue  # reported below as an open vertex
        for m in range(0, len(seq), 2):
            i, j = seq[m], seq[m + 1]
            key = (min(i, j), max(i, j))
            if key not in edges:
                edges[key] = ProfileEdge(key[0], key[1], "plane")
                deg[i] += 1
                deg[j] += 1

    bad = [vi for vi in deg if deg[vi] != 2]
    if bad:
        raise ReconstructionError(
            "Profile topology is ambiguous at "
            + "; ".join(
                f"t={vertices[b].t:.3f}, r={vertices[b].r:.3f} ({deg[b]} faces)" for b in sorted(bad, key=lambda b: vertices[b].t)
            )
        )

    # 4. Walk the loop.
    adj = defaultdict(list)
    for key, e in edges.items():
        adj[key[0]].append((key[1], e))
        adj[key[1]].append((key[0], e))
    nodes = list(deg)
    start = min(nodes, key=lambda x: (vertices[x].t, -vertices[x].r))
    loop, loop_edges = [start], []
    prev_e, cur = None, start
    while True:
        n, e = next((n, e) for n, e in adj[cur] if e is not prev_e)
        loop_edges.append(e)
        if n == start:
            break
        loop.append(n)
        prev_e, cur = e, n
        if len(loop) > len(nodes):
            raise ReconstructionError("Profile does not close.")
    if len(loop) != len(nodes):
        raise ReconstructionError(f"{len(nodes) - len(loop)} profile vertices are outside the main loop (several bodies?).")

    # Keep only the loop's vertices, re-indexed.
    remap = {old: new for new, old in enumerate(loop)}
    verts = [vertices[o] for o in loop]
    out_edges = []
    for a, e in enumerate(loop_edges):
        b = (a + 1) % len(loop)
        out_edges.append(ProfileEdge(a, b, e.kind, e.arc_center, e.arc_radius, e.arc_mid, e.fit_residual, e.samples))
    del remap

    # Arcs: the end vertices are known precisely, so refit each arc through them
    # (one unknown: the centre's position along the chord's bisector) using every
    # sampled meridian of that fillet.
    for e in out_edges:
        if e.kind == "arc" and e.samples:
            a = np.array([verts[e.i].t, verts[e.i].r])
            b = np.array([verts[e.j].t, verts[e.j].r])
            pts = np.concatenate(e.samples)
            ctr, rad, res = _fit_arc_through(a, b, pts)
            # Tangent fillet? Centre = intersection of the neighbours' normals at a and b.
            idx = out_edges.index(e)
            prev_e, next_e = out_edges[idx - 1], out_edges[(idx + 1) % len(out_edges)]
            if prev_e.kind != "arc" and next_e.kind != "arc":
                ua = a - np.array([verts[prev_e.i].t, verts[prev_e.i].r])
                ub = np.array([verts[next_e.j].t, verts[next_e.j].r]) - b
                ct = _normals_intersection(a, ua, b, ub)
                if ct is not None:
                    ra, rb = float(np.linalg.norm(a - ct)), float(np.linalg.norm(b - ct))
                    rt = (ra + rb) / 2
                    res_t = float(np.abs(np.hypot(*(pts - ct).T) - rt).max())
                    if abs(ra - rb) <= 0.5 * q and res_t <= 1.5 * res + q:
                        ctr, rad, res = ct, rt, res_t
                        warnings.append(f"Fillet at t={a[0]:.3f} treated as tangent to its neighbours (sampled points agree).")
            mid = _arc_midpoint(np.vstack([a, pts, b]), ctr, rad)
            e.arc_center, e.arc_radius, e.arc_mid, e.fit_residual = (ctr[0], ctr[1]), rad, (mid[0], mid[1]), res

    if unknown:
        warnings.append(f"{len(unknown)} curves could not be classified and were ignored.")
    view_angle = math.degrees(math.acos(k))
    log.info(
        "Wireframe: %d ellipse arcs -> %d circles; %d meridian curves -> profile of %d vertices "
        "(%d arcs, %d planes); view %.2f° from axis (k=%.4f)",
        len(circles),
        len(vertices),
        used_curves,
        len(verts),
        sum(e.kind == "arc" for e in out_edges),
        sum(e.kind == "plane" for e in out_edges),
        view_angle,
        k,
    )
    return WireframeProfile(verts, list(range(len(verts))), out_edges, k, view_angle, axis_rms, warnings)


def _arc_fit(P: np.ndarray, O: np.ndarray, th: float, k: float) -> tuple[float, float, float]:
    """(t, r, rms) of points on one circle for a known view."""
    t, r = _arc_tr(P, O, th, k)
    M = np.array([math.cos(th), math.sin(th)])
    N = np.array([-math.sin(th), math.cos(th)])
    s = math.sqrt(1 - k * k)
    d = P - O
    e = np.hypot(d @ M, (d @ N - s * t) / k) - r
    return t, r, float(np.sqrt(np.mean(e * e)))


def _group_arcs(arcs: list[np.ndarray], O, th, k, loose: float) -> tuple[list[ProfileVertex], list[int]]:
    """Group arcs that are pieces of the same circle.

    Candidates within ``loose`` are merged only if one circle fits the combined points
    about as well as each arc alone (an F-test-like criterion). This separates
    isoparametric circles a fraction of a pixel apart, while keeping long arcs of one
    circle together even when their individual estimates scatter.
    """
    fits = [_arc_fit(P, O, th, k) for P in arcs]
    order = sorted(range(len(arcs)), key=lambda i: (fits[i][0], fits[i][1]))
    groups: list[list[int]] = []
    gfit: list[tuple[float, float, float]] = []
    for i in order:
        t, r, rms = fits[i]
        best = None
        for g, (gt, gr, grms) in enumerate(gfit):
            if abs(gt - t) > loose or abs(gr - r) > loose:
                continue
            jt, jr, jrms = _arc_fit(np.concatenate([arcs[x] for x in groups[g]] + [arcs[i]]), O, th, k)
            limit = 1.25 * max(rms, grms) + 1e-9
            if jrms <= limit and (best is None or jrms < best[0]):
                best = (jrms, g, (jt, jr, jrms))
        if best is None:
            groups.append([i])
            gfit.append((t, r, rms))
        else:
            groups[best[1]].append(i)
            gfit[best[1]] = best[2]
    owner = [0] * len(arcs)
    vertices = []
    for g, members in enumerate(groups):
        for x in members:
            owner[x] = g
        vertices.append(ProfileVertex(gfit[g][0], gfit[g][1], len(members)))
    return vertices, owner


def _arc_tr(P: np.ndarray, O: np.ndarray, th: float, k: float) -> tuple[float, float]:
    """(t, r) of one circular arc for a known view: linear least squares.

    On the circle: k^2 x^2 + (y - s t)^2 = k^2 r^2, i.e.
    y^2 + k^2 x^2 = 2 s t y + w with w = k^2 r^2 - s^2 t^2.
    """
    M = np.array([math.cos(th), math.sin(th)])
    N = np.array([-math.sin(th), math.cos(th)])
    s = math.sqrt(1 - k * k)
    d = P - O
    x, y = d @ M, d @ N
    A = np.column_stack([2 * s * y, np.ones_like(y)])
    (t, w), *_ = np.linalg.lstsq(A, y * y + k * k * x * x, rcond=None)
    return float(t), math.sqrt(max(w + s * s * t * t, 0.0)) / k


def _refine_view(arcs, owner, O, th, k, ts, rs, iters: int = 8):
    """Gauss-Newton over (Ox, Oy, theta, k, t_i, r_i) with residual e = D - r, where
    D is the point's distance from the circle centre after undoing the projection."""
    pts = np.concatenate(arcs)
    idx = np.concatenate([np.full(len(a), owner[n]) for n, a in enumerate(arcs)])
    n = len(ts)

    def resid(g, ts, rs):
        ox, oy, th, k = g
        M = np.array([math.cos(th), math.sin(th)])
        N = np.array([-math.sin(th), math.cos(th)])
        s = math.sqrt(1 - k * k)
        d = pts - [ox, oy]
        x, y = d @ M, d @ N
        yy = (y - s * ts[idx]) / k
        D = np.hypot(x, yy)
        return D - rs[idx], yy, D, s

    g = np.array([O[0], O[1], th, k], dtype=float)
    ts, rs = ts.astype(float).copy(), rs.astype(float).copy()
    for _ in range(iters):
        e, yy, D, s = resid(g, ts, rs)
        J = np.zeros((len(e), 4 + 2 * n))
        for c in range(4):
            h = 1e-7 * max(1.0, abs(g[c]))
            g2 = g.copy()
            g2[c] += h
            J[:, c] = (resid(g2, ts, rs)[0] - e) / h
        rows = np.arange(len(e))
        J[rows, 4 + idx] = -(yy / g[3]) * s / np.maximum(D, 1e-12)  # d e / d t_i
        J[rows, 4 + n + idx] = -1.0  # d e / d r_i
        step, *_ = np.linalg.lstsq(J, -e, rcond=None)
        g += step[:4]
        ts += step[4 : 4 + n]
        rs += step[4 + n :]
        if np.abs(step).max() < 1e-10 * max(1.0, rs.max()):
            break
    e = resid(g, ts, rs)[0]
    return np.array(g[:2]), float(g[2]), float(g[3]), ts, rs, float(np.sqrt(np.mean(e**2)))


def _line_residual(P: np.ndarray) -> float:
    d = P[-1] - P[0]
    L = float(np.hypot(*d))
    if L == 0:
        return float(np.hypot(*(P - P[0]).T).max())
    n = np.array([-d[1], d[0]]) / L
    return float(np.abs((P - P[0]) @ n).max())


def _normals_intersection(a, ua, b, ub):
    """Intersection of the line through a normal to ua and the line through b normal to ub."""
    na = np.array([-ua[1], ua[0]])
    nb = np.array([-ub[1], ub[0]])
    A = np.column_stack([na, -nb])
    if abs(np.linalg.det(A)) < 1e-9 * (np.linalg.norm(na) * np.linalg.norm(nb)):
        return None
    s_, _ = np.linalg.solve(A, b - a)
    return a + s_ * na


def _fit_arc_through(a: np.ndarray, b: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Circle through a and b that best fits P (centre on the chord's bisector)."""
    m = (a + b) / 2
    d = b - a
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    half = np.linalg.norm(d) / 2

    def cost(lam: float) -> float:
        c = m + lam * n
        return float(np.sum((np.hypot(*(P - c).T) - math.hypot(half, lam)) ** 2))

    # start from the free fit, then golden-section search around it
    c0, _, _ = _fit_circle(P)
    lam0 = float((c0 - m) @ n)
    lo, hi = lam0 - 2 * half - 1e-9, lam0 + 2 * half + 1e-9
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = cost(x1), cost(x2)
    for _ in range(200):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = cost(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = cost(x2)
        if hi - lo < 1e-12 * max(1.0, half):
            break
    lam = (lo + hi) / 2
    c = m + lam * n
    r = math.hypot(half, lam)
    return c, r, float(np.abs(np.hypot(*(P - c).T) - r).max())


def _fit_circle(P: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Kasa least-squares circle fit; returns centre, radius, max residual."""
    x, y = P[:, 0], P[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    (c0, c1, c2), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = c0 / 2, c1 / 2
    r = math.sqrt(c2 + cx * cx + cy * cy)
    res = float(np.abs(np.hypot(x - cx, y - cy) - r).max())
    return np.array([cx, cy]), r, res


def _arc_midpoint(P: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    a0 = math.atan2(*(P[0] - c)[::-1])
    a1 = math.atan2(*(P[-1] - c)[::-1])
    am = math.atan2(*(P[len(P) // 2] - c)[::-1])
    # choose the bisector on the side where the sampled middle point lies
    d = (a1 - a0) % (2 * math.pi)
    mid = a0 + d / 2
    if math.cos(mid - am) < 0:
        mid += math.pi
    return c + r * np.array([math.cos(mid), math.sin(mid)])
