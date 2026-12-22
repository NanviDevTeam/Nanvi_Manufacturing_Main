"""Draws a dimension layout (core.annotations) into a pyvista plotter.

Text is real geometry lying in the plane of the profile, as in a CAD sketch.  When the view
turns, each text is flipped so that it never reads backwards or upside down.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QFont, QPainterPath

from core.annotations import Layout

INK, REFERENCE, SKETCH, CENTRE = "#101418", "#7d8590", "#3d9bff", "#6fa8dc"


def _to3d(p) -> tuple[float, float, float]:
    return (p[1], 0.0, p[0])  # (z, r) -> profile plane y = 0, r along +X, axis along Z


def _line_mesh(polylines):
    import pyvista as pv

    pts, cells = [], []
    for line in polylines:
        cells.append([len(line), *range(len(pts), len(pts) + len(line))])
        pts.extend(_to3d(p) for p in line)
    return pv.PolyData(np.array(pts, float), lines=np.hstack(cells))


def _arrow_mesh(arrows, h):
    import pyvista as pv

    pts, faces = [], []
    for (z, r), (dz, dr) in arrows:
        base = (z - 1.1 * h * dz, r - 1.1 * h * dr)
        side = (-dr * 0.2 * h, dz * 0.2 * h)
        k = len(pts)
        pts += [
            _to3d((z, r)),
            _to3d((base[0] + side[0], base[1] + side[1])),
            _to3d((base[0] - side[0], base[1] - side[1])),
        ]
        faces += [3, k, k + 1, k + 2]
    return pv.PolyData(np.array(pts, float), np.array(faces))


def text_mesh(text: str, height: float):
    """Filled text in the XY plane, centred on x = 0, base line at y = 0, capitals ``height`` high."""
    import pyvista as pv
    import vtk

    font = QFont("Segoe UI")
    font.setPixelSize(100)
    path = QPainterPath()
    path.addText(0, 0, font, text)
    cap = QPainterPath()
    cap.addText(0, 0, font, "0")
    k = height / cap.boundingRect().height()
    box = path.boundingRect()
    pts, cells = [], []
    for poly in path.simplified().toSubpathPolygons():
        ring = [((q.x() - box.center().x()) * k, -q.y() * k, 0.0) for q in poly]
        if ring and ring[0] == ring[-1]:
            ring.pop()
        if len(ring) < 3:
            continue
        n = len(pts)
        pts.extend(ring)
        cells += [len(ring) + 1, *range(n, n + len(ring)), n]
    outline = pv.PolyData(np.array(pts, float), lines=np.array(cells))
    tri = vtk.vtkContourTriangulator()
    tri.SetInputData(outline)
    tri.Update()
    return pv.wrap(tri.GetOutput())


def _on_top(actor) -> None:
    """Draw over the body (as a CAD sketch does), but keep normal clipping and bounds."""
    m = actor.GetMapper()
    m.SetResolveCoincidentTopologyToPolygonOffset()
    m.SetRelativeCoincidentTopologyLineOffsetParameters(0, -66000)
    m.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -66000)


class DimensionActors:
    def __init__(self, plotter, layout: Layout, z_shift: float = 0.0) -> None:
        self.plotter = plotter
        self._texts: list[tuple[object, np.ndarray, bool, float]] = []
        self._actors = []
        h = layout.text_height
        shift = (0.0, 0.0, z_shift)

        def add(mesh, **kw):
            a = plotter.add_mesh(mesh, lighting=False, pickable=False, reset_camera=False, render=False, **kw)
            a.SetPosition(*shift)
            _on_top(a)
            self._actors.append(a)

        dash, skip = 0.9 * h, 0.5 * h
        dashes = []
        for a, b in layout.centre_lines:
            a, b = np.array(a), np.array(b)
            n = float(np.linalg.norm(b - a))
            for t in np.arange(0, n, dash + skip):
                dashes.append([a + (b - a) * t / n, a + (b - a) * min(t + dash, n) / n])
        add(_line_mesh(dashes), color=CENTRE, line_width=1.2)
        add(_line_mesh(layout.profile), color=SKETCH, line_width=2.6)
        for ref in (True, False):
            group = [s for s in layout.shapes if s.reference == ref]
            if not group:
                continue
            color = REFERENCE if ref else INK
            add(_line_mesh([ln for s in group for ln in s.lines]), color=color, line_width=1.3)
            add(_arrow_mesh([a for s in group for a in s.arrows], h), color=color)
            for s in group:
                a = plotter.add_mesh(
                    text_mesh(s.label.text, h), color=color, lighting=False, pickable=False, reset_camera=False, render=False
                )
                _on_top(a)
                self._actors.append(a)
                self._texts.append((a, np.array(_to3d(s.label.at)) + shift, s.label.vertical, h))
        # corners of everything drawn, so the view can be fitted to it
        ends = [p for s in layout.shapes for ln in s.lines for p in ln] + [p for ln in layout.centre_lines for p in ln]
        ends += [(s.label.at[0], s.label.at[1] + 1.2 * h) for s in layout.shapes]
        self.extent = [np.array(_to3d(p)) + shift for p in ends]
        self.face_camera()

    def face_camera(self) -> None:
        """Turn every text in its plane so it reads left to right (or upwards) from where the camera is."""
        import vtk

        cam = self.plotter.camera
        back = np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())  # towards the viewer
        up = np.array(cam.GetViewUp())
        right = np.cross(up, back)
        normal = np.array([0.0, 1.0, 0.0]) * (1 if back[1] >= 0 else -1)
        axis, radial = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
        for actor, at, vertical, h in self._texts:
            u = radial if vertical else axis
            lean = u @ (up if vertical else right)
            if abs(lean) < 1e-6:
                lean = u @ (right if vertical else up)
            u = u if lean >= 0 else -u
            v = np.cross(normal, u)
            # the text keeps its place beside the line: compensate when its "up" now points to the line
            home = -axis if vertical else radial
            origin = at if v @ home >= 0 else at + home * h
            m = vtk.vtkMatrix4x4()
            for i in range(3):
                for j, w in enumerate((u, v, normal, origin)):
                    m.SetElement(i, j, float(w[i]))
            actor.SetUserMatrix(m)

    def remove(self) -> None:
        for a in self._actors:
            self.plotter.remove_actor(a, render=False)
        self._actors.clear()
        self._texts.clear()
