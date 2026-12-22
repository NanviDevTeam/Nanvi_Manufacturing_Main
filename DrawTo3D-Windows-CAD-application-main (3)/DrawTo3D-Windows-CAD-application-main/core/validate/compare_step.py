"""Compare a generated solid with a reference STEP (spec section 6.5).

Alignment: for revolved parts the axes are matched exactly (rotational faces) and
the centres of mass are put on top of each other; both axial orientations are tried
and the better one kept. Otherwise principal axes of inertia are used.
Deviation: points sampled on each surface, distance to the other surface (both ways).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cadquery as cq
import numpy as np
import trimesh

from core.validate.remeasure import find_axis


@dataclass
class Comparison:
    volume_generated: float
    volume_reference: float
    volume_diff_pct: float
    bbox_generated: tuple[float, float, float]
    bbox_reference: tuple[float, float, float]
    max_deviation: float
    mean_deviation: float
    p95_deviation: float
    samples: int
    flipped: bool
    deviations: np.ndarray = field(repr=False, default=None)  # per sample on the generated part
    sample_points: np.ndarray = field(repr=False, default=None)
    aligned_generated: cq.Shape | None = field(repr=False, default=None)


def load_step(path: str) -> cq.Shape:
    shape = cq.importers.importStep(str(path)).val()
    return shape


def _mesh(shape: cq.Shape, tol: float) -> trimesh.Trimesh:
    v, t = shape.tessellate(tol, 0.05)
    return trimesh.Trimesh(np.array([p.toTuple() for p in v]), np.array(t), process=True)


def _rotation_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        perp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        v = np.cross(a, perp)
        v /= np.linalg.norm(v)
        return 2 * np.outer(v, v) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def _transform(shape: cq.Shape, R: np.ndarray, t: np.ndarray) -> cq.Shape:
    from OCP.gp import gp_Trsf

    tr = gp_Trsf()
    tr.SetValues(R[0, 0], R[0, 1], R[0, 2], t[0], R[1, 0], R[1, 1], R[1, 2], t[1], R[2, 0], R[2, 1], R[2, 2], t[2])
    return shape._apply_transform(tr)


def compare(
    generated: cq.Shape, reference: cq.Shape, samples: int = 20_000, mesh_tol: float = 0.005, seed: int = 0
) -> Comparison:
    """Deviation resolution is about ``mesh_tol`` (chord error of the tessellation)."""
    pg, dg = find_axis(generated)
    pr, dr = find_axis(reference)
    cg = np.array(generated.Center().toTuple())
    cr = np.array(reference.Center().toTuple())
    ref_mesh = _mesh(reference, mesh_tol)
    rng = np.random.default_rng(seed)
    probe = None
    for flip in (False, True):
        target = -dr if flip else dr
        R = _rotation_to(dg, target)
        t = cr - R @ cg
        moved = _transform(generated, R, t)
        gen_mesh = _mesh(moved, mesh_tol)
        pts, _ = trimesh.sample.sample_surface(gen_mesh, 1500, seed=int(rng.integers(1 << 31)))
        _, dp, _ = trimesh.proximity.closest_point(ref_mesh, pts)
        score = float(np.mean(dp))
        if probe is None or score < probe[0]:
            probe = (score, flip, moved, gen_mesh)
    _, flip, moved, gen_mesh = probe
    pts, _ = trimesh.sample.sample_surface(gen_mesh, samples // 2, seed=int(rng.integers(1 << 31)))
    _, d1, _ = trimesh.proximity.closest_point(ref_mesh, pts)
    pts2, _ = trimesh.sample.sample_surface(ref_mesh, samples // 2, seed=int(rng.integers(1 << 31)))
    _, d2, _ = trimesh.proximity.closest_point(gen_mesh, pts2)
    d = np.concatenate([d1, d2])
    from core.validate.remeasure import extents

    (gx0, gy0, gz0, gx1, gy1, gz1), (rx0, ry0, rz0, rx1, ry1, rz1) = extents(moved), extents(reference)
    vg, vr = generated.Volume(), reference.Volume()
    return Comparison(
        volume_generated=vg,
        volume_reference=vr,
        volume_diff_pct=100 * (vg - vr) / vr,
        bbox_generated=(gx1 - gx0, gy1 - gy0, gz1 - gz0),
        bbox_reference=(rx1 - rx0, ry1 - ry0, rz1 - rz0),
        max_deviation=float(d.max()),
        mean_deviation=float(d.mean()),
        p95_deviation=float(np.percentile(d, 95)),
        samples=len(d),
        flipped=flip,
        deviations=d1,
        sample_points=pts,
        aligned_generated=moved,
    )
