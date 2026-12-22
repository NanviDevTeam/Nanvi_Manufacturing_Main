"""3D Model tab: interactive VTK view of the built solid with face picking.

- Left-click a surface (or a row in the feature list) to see its values: diameter,
  radius, position, chamfer legs, fillet radius, area, and the drawing dimension(s)
  that produced it, with their tolerance limits.
- "Dimensions" draws the drawing's dimensions on the model like a CAD sketch (widths above,
  diameters to the right, radii / chamfers / angles to the left, profile in blue).
- "Material" gives the part a look (metal, wood, glass, plastic); "Save STEP" puts it into the file.
- "Section cut" shows a quarter cut-away; "Edges" toggles the B-rep edges.
Rendering uses a real depth buffer (VTK), so what you see is the true shape.
"""

from __future__ import annotations

import logging
import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from app.widgets import materials

log = logging.getLogger(__name__)

CUT = (0.93, 0.55, 0.25)
PICK = (0.10, 0.55, 0.95)


def _vtk_available() -> bool:
    if os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal"):
        return False  # no OpenGL context for an embedded VTK window
    try:
        import pyvistaqt  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


class _Model:
    """Tessellated solid + per-triangle face ids + face descriptions."""

    def __init__(self, solid, infos, tol=0.005, angular=0.08):
        import pyvista as pv

        pts, tris, fid = [], [], []
        off = 0
        for i, face in enumerate(solid.Faces()):
            v, t = face.tessellate(tol, angular)
            if not t:
                continue
            pts.extend(p.toTuple() for p in v)
            tris.extend((3, a + off, b + off, c + off) for a, b, c in t)
            fid.extend([i] * len(t))
            off += len(v)
        self.mesh = pv.PolyData(np.array(pts, dtype=float), np.array(tris, dtype=np.int64).ravel())
        self.mesh.cell_data["face_id"] = np.array(fid, dtype=np.int32)
        self.mesh = self.mesh.compute_normals(cell_normals=False, split_vertices=True, feature_angle=30)
        lines, lpts = [], []
        for e in solid.Edges():
            n = 2 if e.geomType() == "LINE" else 48
            seg = [e.positionAt(u).toTuple() for u in np.linspace(0, 1, n)]
            lines.append([n] + list(range(len(lpts), len(lpts) + n)))
            lpts.extend(seg)
        self.edges = pv.PolyData(np.array(lpts, dtype=float), lines=np.hstack(lines)) if lpts else None
        self.infos = infos

    def face_mesh(self, i):
        return self.mesh.extract_cells(np.where(self.mesh.cell_data["face_id"] == i)[0])


class ModelView(QWidget):
    faceSelected = Signal(int)
    materialChanged = Signal(str)
    saveRequested = Signal()
    pictureRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.solid = None
        self._full: _Model | None = None
        self._cut: _Model | None = None
        self._infos_full = []
        self._infos_cut = []
        self._selected: int | None = None
        self._actors = {}
        self.plotter = None
        self._dims = None  # DimensionActors
        self._layout = None
        self._z_shift = 0.0
        self._studio = None  # what shiny materials reflect

        bar = QHBoxLayout()
        self.reset_btn = QPushButton("3D view")
        self.side_btn = QPushButton("Side view")
        self.side_btn.setToolTip("Look straight at the dimensions")
        self.dims_box = QCheckBox("Dimensions")
        self.dims_box.setChecked(True)
        self.cut_box = QCheckBox("Section cut")
        self.edges_box = QCheckBox("Edges")
        self.edges_box.setChecked(True)
        self.clear_btn = QPushButton("Clear selection")
        self.material_box = QComboBox()
        self.material_box.setToolTip(
            "Look of the part. Save STEP puts its colour and transparency into the STEP file.\nShape and weight do not change."
        )
        group = ""
        for m in materials.MATERIALS.values():
            if m.group != group:
                group = m.group
                self.material_box.insertSeparator(self.material_box.count())
            self.material_box.addItem(f"{m.group}: {m.name}" if m.group else m.name, m.name)
        self.save_btn = QPushButton("Save STEP…")
        self.save_btn.setToolTip("Save the STEP file with the material chosen here")
        self.save_btn.clicked.connect(lambda: self.saveRequested.emit())
        bar.addWidget(QLabel("Material"))
        bar.addWidget(self.material_box)
        bar.addWidget(self.save_btn)
        self.picture_btn = QPushButton("Realistic picture…")
        self.picture_btn.setToolTip(
            "A photo-like picture from this side, in this material.\n"
            "Made by Blender on this computer; takes from some seconds to a few minutes."
        )
        self.picture_btn.clicked.connect(lambda: self.pictureRequested.emit())
        bar.addWidget(self.picture_btn)
        for w in (self.reset_btn, self.side_btn, self.dims_box, self.cut_box, self.edges_box, self.clear_btn):
            bar.addWidget(w)
        self.hint = QLabel("Click a surface to see its values.  Drag: rotate · Wheel: zoom · Shift+drag: pan")
        self.hint.setToolTip(self.hint.text())
        self.hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # never makes the window wider
        bar.addWidget(self.hint, 1)

        self.view_holder = QWidget()
        vh = QVBoxLayout(self.view_holder)
        vh.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QLabel("Convert the drawing (File → Convert to STEP…) to see the 3D model here.")
        self.placeholder.setAlignment(Qt.AlignCenter)
        vh.addWidget(self.placeholder)

        self.features = QListWidget()
        self.features.setFocusPolicy(Qt.ClickFocus)  # a list that is merely tabbed into selects its first row
        self.features.currentRowChanged.connect(self._on_list_row)
        self.info = QTextBrowser()
        self.info.setOpenExternalLinks(False)
        side = QSplitter(Qt.Vertical)
        side.addWidget(self.features)
        side.addWidget(self.info)
        side.setSizes([260, 340])

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view_holder)
        split.addWidget(side)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([900, 330])

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(bar)
        lay.addWidget(split, 1)

        self.reset_btn.clicked.connect(lambda: self.reset_camera())
        self.side_btn.clicked.connect(self.side_view)
        self.dims_box.toggled.connect(lambda _: self._rebuild_scene(keep_camera=True))
        self.cut_box.toggled.connect(lambda _: self._rebuild_scene(keep_camera=True))
        self.edges_box.toggled.connect(lambda _: self._rebuild_scene(keep_camera=True))
        self.material_box.currentIndexChanged.connect(self._on_material)
        self.clear_btn.clicked.connect(lambda: self.select_face(None))
        self._set_enabled(False)

    # ------------------------------------------------------------------ public
    def clear(self) -> None:
        self.solid = None
        self._full = self._cut = None
        self.features.clear()
        self.info.clear()
        if self.plotter is not None:
            self.plotter.clear()
        self._set_enabled(False)

    def set_model(self, solid, dimension_use: list[dict] | None = None, title: str = "", section=None) -> None:
        from core.export.preview import align_to_z
        from core.validate.face_info import describe_faces
        from core.validate.remeasure import extents, find_axis

        self.solid = align_to_z(solid)  # display frame: axis = Z (values are unchanged)
        self.dimension_use = dimension_use or []
        self.axis = find_axis(self.solid)
        self._infos_full = describe_faces(self.solid, self.dimension_use)
        self._layout = None
        if section is not None and section.part.segments:
            from core.annotations import layout

            self._layout = layout(section.part.segments, section.annotations)
            # the model may sit at another height than the profile it was made from
            lowest = min(p[0] for line in self._layout.profile for p in line)
            self._z_shift = extents(self.solid)[2] - lowest
            if abs(self._z_shift) < 1e-3:
                self._z_shift = 0.0
        self._cut_solid = None
        self._full = self._cut = None
        self._title = title
        self._selected = None
        self._fill_list()
        self._set_enabled(True)
        if _vtk_available():
            self._ensure_plotter()
            self._rebuild_scene(keep_camera=False)
        else:
            self.placeholder.setText(
                "3D view needs OpenGL (not available on this display). Feature values are listed on the right."
            )
        self.select_face(None)

    def material(self) -> materials.Material:
        return materials.get(self.material_box.currentData())

    def set_material(self, name: str | None) -> None:
        """Choose a look by name; an unknown name gives the standard one."""
        self.material_box.setCurrentIndex(self.material_box.findData(materials.get(name).name))

    def picture_input(self) -> tuple[tuple, tuple]:
        """What the realistic picture shows: ((points, triangles, normals), (direction, up)), as in the view now."""
        mesh = self._model().mesh
        shape = (
            np.array(mesh.points, float),
            np.array(mesh.faces).reshape(-1, 4)[:, 1:],
            np.array(mesh.point_data["Normals"], float),
        )
        if self.plotter is None:
            return shape, ((0.28, 0.75, 0.6), (1.0, 0.0, 0.0))
        cam = self.plotter.camera
        direction = np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())
        return shape, (tuple(direction / np.linalg.norm(direction)), tuple(cam.GetViewUp()))

    def _on_material(self, _row: int) -> None:
        self._rebuild_scene(keep_camera=True)
        self.materialChanged.emit(self.material().name)

    def select_face(self, index: int | None) -> None:
        """Select a face of the shown model (full or cut) by index; None clears."""
        self._selected = index
        infos = self._infos()
        if index is None or index >= len(infos):
            self.info.setHtml(self._summary_html())
            self.features.blockSignals(True)
            self.features.setCurrentRow(-1)
            self.features.blockSignals(False)
        else:
            fi = infos[index]
            self.info.setHtml(_face_html(fi))
            self.features.blockSignals(True)
            for r in range(self.features.count()):
                if self.features.item(r).data(Qt.UserRole) == index:
                    self.features.setCurrentRow(r)
                    break
            self.features.blockSignals(False)
            self.faceSelected.emit(index)
        self._update_highlight()

    def current_info(self):
        infos = self._infos()
        return infos[self._selected] if self._selected is not None and self._selected < len(infos) else None

    def reset_camera(self) -> None:
        """Three-quarter view with the axis lying across the screen, as the part is drawn."""
        self._look((0.28, 0.75, 0.6))

    def side_view(self) -> None:
        """Straight at the profile plane: the dimensions read as on a drawing."""
        self._look((0.0, 1.0, 0.0))

    def _look(self, direction) -> None:
        if self.plotter is None:
            return
        self.plotter.enable_parallel_projection()
        self.plotter.view_vector(direction, viewup=(1, 0, 0))
        self.plotter.reset_camera()
        self._fit_view()
        self._face_dimensions()
        self.plotter.render()

    def _fit_view(self) -> None:
        """Fill the window with what is shown (reset_camera leaves room for a whole sphere around it)."""
        cam = self.plotter.camera
        back = np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())
        back /= np.linalg.norm(back)
        right = np.cross(np.array(cam.GetViewUp()), back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        corners = list(self._model().mesh.points)
        if self._dims is not None:
            corners += self._dims.extent
        uv = np.array(corners) @ np.c_[right, up]
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        focal = np.array(cam.GetFocalPoint())
        move = right * (mid[0] - focal @ right) + up * (mid[1] - focal @ up)
        cam.SetFocalPoint(*(focal + move))
        cam.SetPosition(*(np.array(cam.GetPosition()) + move))
        w, h = self.plotter.window_size
        cam.SetParallelScale(1.06 * max(half[1], half[0] * h / max(w, 1)))
        self.plotter.renderer.ResetCameraClippingRange()

    def _face_dimensions(self, *_):
        if self._dims is not None:
            self._dims.face_camera()

    # ------------------------------------------------------------------ internals
    def _set_enabled(self, on: bool) -> None:
        for w in (
            self.material_box,
            self.save_btn,
            self.picture_btn,
            self.reset_btn,
            self.side_btn,
            self.dims_box,
            self.cut_box,
            self.edges_box,
            self.clear_btn,
        ):
            w.setEnabled(on)

    def _infos(self):
        return self._infos_cut if self.cut_box.isChecked() and self._infos_cut else self._infos_full

    def _fill_list(self) -> None:
        self.features.blockSignals(True)
        self.features.clear()
        groups: dict[str, list[int]] = {}
        for fi in self._infos():
            groups.setdefault(fi.title, []).append(fi.index)
        order = {"cylinder": 0, "plane": 1, "torus": 2, "cone": 3, "section": 5}
        for title, idx in sorted(groups.items(), key=lambda kv: (order.get(self._infos()[kv[1][0]].kind, 4), kv[0])):
            label = title + (f"   ×{len(idx)}" if len(idx) > 1 else "")
            it = QListWidgetItem(label)
            it.setData(Qt.UserRole, idx[0])
            it.setToolTip("Click to highlight; the values appear below")
            self.features.addItem(it)
        self.features.blockSignals(False)

    def _on_list_row(self, row: int) -> None:
        if row >= 0:
            self.select_face(self.features.item(row).data(Qt.UserRole))

    def _ensure_plotter(self) -> None:
        if self.plotter is not None:
            return
        from pyvistaqt import QtInteractor

        self.placeholder.hide()
        self.plotter = QtInteractor(self.view_holder)
        self.view_holder.layout().addWidget(self.plotter.interactor)
        self.plotter.set_background("#f4f6f9", top="#d9dee6")
        self.plotter.enable_anti_aliasing("ssaa")
        self.plotter.add_axes(line_width=2, labels_off=False)
        self._press = None
        iren = self.plotter.iren
        iren.add_observer("LeftButtonPressEvent", self._on_press)
        iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        self.plotter.camera.AddObserver("ModifiedEvent", self._face_dimensions)

    def _model(self) -> _Model:
        if self.cut_box.isChecked():
            if self._cut is None:
                self._cut = _Model(self._cut_solid_get(), self._infos_cut)
            return self._cut
        if self._full is None:
            self._full = _Model(self.solid, self._infos_full)
        return self._full

    def _cut_solid_get(self):
        from core.validate.face_info import describe_faces

        if self._cut_solid is None:
            from core.export.preview import cutaway_box

            self._cut_solid = self.solid.cut(cutaway_box(self.solid, side=1))
            self._infos_cut = describe_faces(self._cut_solid, self.dimension_use, axis=self.axis)
        return self._cut_solid

    def _rebuild_scene(self, keep_camera: bool) -> None:
        if self.solid is None:
            return
        prev_cut = getattr(self, "_shown_cut", None)
        if prev_cut is not None and prev_cut != self.cut_box.isChecked():
            self._selected = None
        self._shown_cut = self.cut_box.isChecked()
        model = self._model()
        self._fill_list()
        if self.plotter is None:
            self.select_face(self._selected)
            return
        cam = self.plotter.camera_position if keep_camera else None
        self.plotter.clear_actors()
        self._dims = None
        look = self.material()
        if self._studio is None and not look.plain:
            self._studio = materials.studio_texture()
        materials.light_scene(self.plotter, look, self._studio)
        colors = np.array([materials.shown_color(look, CUT if fi.kind == "section" else look.color) for fi in model.infos])
        rgb = colors[model.mesh.cell_data["face_id"]]
        model.mesh.cell_data["rgb"] = rgb
        self._actors["body"] = self.plotter.add_mesh(
            model.mesh,
            scalars="rgb",
            rgb=True,
            smooth_shading=True,
            pickable=True,
            name="body",
            **materials.mesh_options(look),
        )
        x0, x1, y0, y1, *_ = model.mesh.bounds
        materials.add_grain(self._actors["body"], model.mesh, look, max(x1 - x0, y1 - y0) / 2)
        if self.edges_box.isChecked() and model.edges is not None:
            self._actors["edges"] = self.plotter.add_mesh(
                model.edges, color="#2b3440", line_width=1.6, pickable=False, name="edges"
            )
        if self.dims_box.isChecked() and self._layout is not None:
            from app.widgets.dim_actors import DimensionActors

            self._dims = DimensionActors(self.plotter, self._layout, self._z_shift)
        if keep_camera and cam is not None:
            self.plotter.camera_position = cam
        else:
            self.reset_camera()
        self.select_face(self._selected)

    def _update_highlight(self) -> None:
        if self.plotter is None or self.solid is None:
            return
        self.plotter.remove_actor("pick", render=False)
        if self._selected is not None:
            fm = self._model().face_mesh(self._selected)
            if fm.n_cells:
                glow = {} if self.material().plain else dict(ambient=0.45, diffuse=1.0)  # the lamps are dimmed then
                shown = self.plotter.add_mesh(
                    fm, color=PICK, smooth_shading=True, pickable=False, name="pick", opacity=0.95, **glow
                )
                m = shown.GetMapper()  # it lies exactly on the body: draw it a touch nearer, or the two mix in streaks
                m.SetResolveCoincidentTopologyToPolygonOffset()
                m.SetRelativeCoincidentTopologyPolygonOffsetParameters(-4.0, -4.0)
        self.plotter.render()

    def _on_press(self, obj, _event) -> None:
        self._press = obj.GetEventPosition()

    def _on_release(self, obj, _event) -> None:
        import vtk

        pos = obj.GetEventPosition()
        if self._press is None or abs(pos[0] - self._press[0]) + abs(pos[1] - self._press[1]) > 4:
            return  # it was a drag (rotate), not a click
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.PickFromListOn()
        picker.AddPickList(self._actors["body"])
        if picker.Pick(pos[0], pos[1], 0, self.plotter.renderer):
            cid = picker.GetCellId()
            if cid >= 0:
                self.select_face(int(self._model().mesh.cell_data["face_id"][cid]))
                return
        self.select_face(None)

    def _summary_html(self) -> str:
        if self.solid is None:
            return ""
        from core.validate.remeasure import extents

        x0, y0, z0, x1, y1, z1 = extents(self.solid)
        n = {}
        for fi in self._infos_full:
            n[fi.kind] = n.get(fi.kind, 0) + 1
        rows = [
            ("Volume", f"{self.solid.Volume():.3f} mm³"),
            ("Bounding box", f"{x1 - x0:.3f} × {y1 - y0:.3f} × {z1 - z0:.3f} mm"),
            ("Faces", ", ".join(f"{v} {k}" for k, v in sorted(n.items()))),
            ("Valid B-rep", "yes" if self.solid.isValid() else "NO"),
        ]
        body = "".join(f"<tr><td style='color:#666;padding-right:10px'>{k}</td><td><b>{v}</b></td></tr>" for k, v in rows)
        hint = "<p style='color:#666'>Click a surface or a row above to see its values.</p>"
        return f"<h3>{self._title or 'Model'}</h3><table>{body}</table>{hint}"


def _face_html(fi) -> str:
    body = "".join(f"<tr><td style='color:#666;padding-right:10px'>{k}</td><td><b>{v}</b></td></tr>" for k, v in fi.rows)
    dims = (
        "<p><b>From drawing:</b><br>" + "<br>".join(f"• {d}" for d in fi.dims) + "</p>"
        if fi.dims
        else (
            "<p style='color:#c06000'>No drawing dimension matched this face; it comes from the drawn geometry.</p>"
            if fi.kind not in ("section",)
            else ""
        )
    )
    return f"<h3>{fi.title}</h3><table>{body}</table>{dims}"
