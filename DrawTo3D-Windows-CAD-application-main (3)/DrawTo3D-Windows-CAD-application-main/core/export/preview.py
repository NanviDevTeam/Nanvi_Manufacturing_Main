"""Static shaded picture of a solid (PNG), optionally with a quarter cut-away.

Rendered off-screen with VTK (real depth buffer), the same engine as the 3D view.
Call from the main thread.
"""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import numpy as np

BODY = (0.66, 0.71, 0.78)
CUT = (0.93, 0.55, 0.25)


def align_to_z(shape: cq.Shape) -> cq.Shape:
    """Move a revolved solid so its axis is the Z axis through the origin (shape unchanged)."""
    from core.validate.compare_step import _rotation_to, _transform
    from core.validate.remeasure import find_axis

    p0, d = find_axis(shape)
    d = np.asarray(d, float)
    p0 = np.asarray(p0, float)
    on_z = abs(abs(d[2]) - 1) < 1e-9 and abs(p0[0]) < 1e-6 and abs(p0[1]) < 1e-6
    if on_z and d[2] > 0:
        return shape  # already in the drawing's frame (z = 0 is the drawing's datum): keep its coordinates
    R = _rotation_to(d, np.array([0.0, 0.0, 1.0]))
    moved = _transform(shape, R, -R @ p0)
    bb = moved.BoundingBox()
    return _transform(moved, np.eye(3), np.array([0.0, 0.0, -(bb.zmin + bb.zmax) / 2]))  # mid-length at z = 0


def cutaway_box(shape: cq.Shape, side: int = -1) -> cq.Solid:
    """For a Z-axis solid: box removing the quarter x>0 on one side of y = 0 (the side facing the camera)."""
    bb = shape.BoundingBox()
    big = 4 * max(bb.xlen, bb.ylen, bb.zlen)
    return cq.Solid.makeBox(big, big, big, cq.Vector(0, -big if side < 0 else 0, -big / 2))


def _mesh(shape: cq.Shape, axis_dir, tol=0.005, angular=0.08):
    import pyvista as pv

    pts, tris, cut = [], [], []
    off = 0
    for face in shape.Faces():
        v, t = face.tessellate(tol, angular)
        if not t:
            continue
        is_cut = face.geomType() == "PLANE" and abs(float(np.array(face.normalAt().toTuple()) @ axis_dir)) < 1e-6
        pts.extend(p.toTuple() for p in v)
        tris.extend((3, a + off, b + off, c + off) for a, b, c in t)
        cut.extend([is_cut] * len(t))
        off += len(v)
    mesh = pv.PolyData(np.array(pts, dtype=float), np.array(tris, dtype=np.int64).ravel())
    mesh.cell_data["rgb"] = (np.array([CUT if c else BODY for c in cut]) * 255).astype(np.uint8)
    return mesh.compute_normals(cell_normals=False, split_vertices=True, feature_angle=30)


def _edges(shape: cq.Shape):
    import pyvista as pv

    lines, lpts = [], []
    for e in shape.Edges():
        n = 2 if e.geomType() == "LINE" else 48
        lines.append([n] + list(range(len(lpts), len(lpts) + n)))
        lpts.extend(e.positionAt(u).toTuple() for u in np.linspace(0, 1, n))
    return pv.PolyData(np.array(lpts, dtype=float), lines=np.hstack(lines)) if lpts else None


def render_png(
    shape: cq.Shape,
    path: str | Path,
    cutaway: bool = True,
    title: str = "",
    size_px: tuple[int, int] = (1200, 900),
    edges: bool = True,
) -> Path:
    import pyvista as pv

    shape = align_to_z(shape)
    d = np.array([0.0, 0.0, 1.0])
    if cutaway:
        shape = shape.cut(cutaway_box(shape))
    pl = pv.Plotter(off_screen=True, window_size=list(size_px))
    pl.set_background("white")
    pl.enable_anti_aliasing("ssaa")
    pl.add_mesh(_mesh(shape, d), scalars="rgb", rgb=True, smooth_shading=True, specular=0.25)
    if edges:
        e = _edges(shape)
        if e is not None:
            pl.add_mesh(e, color="#2b3440", line_width=1.6)
    if title:
        pl.add_text(title, position="upper_edge", font_size=12, color="black")
    pl.view_vector((1.0, -1.0, 0.75), viewup=(0, 0, 1))
    pl.reset_camera()
    pl.camera.zoom(1.2)
    path = Path(path)
    pl.screenshot(str(path))
    pl.close()
    return path
