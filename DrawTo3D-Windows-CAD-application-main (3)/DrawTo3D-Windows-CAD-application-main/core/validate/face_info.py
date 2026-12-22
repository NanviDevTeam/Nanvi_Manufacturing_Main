"""Human-readable values for each face of a built solid, linked to the drawing dimensions.

Used by the 3D viewer: clicking a face (or its row in the feature list) shows these values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cadquery as cq
import numpy as np

from core.validate.remeasure import FaceMeasure, find_axis, measure_faces

EPS = 1e-4


@dataclass
class FaceInfo:
    index: int
    kind: str  # cylinder | plane | cone | torus | section | other
    title: str  # e.g. "Cylinder Ø70.000"
    rows: list[tuple[str, str]] = field(default_factory=list)
    dims: list[str] = field(default_factory=list)  # drawing dimensions that produced this face
    group: str = ""  # same title for faces that are the same feature (symmetry)


def _f(v: float, nd: int = 3) -> str:
    s = f"{v:.{nd}f}"
    return "0.000" if s in ("-0.000",) else s


def _dim_label(d: dict) -> str:
    lim = d.get("limits")
    tail = ""
    if lim and lim[0] is not None:
        tail = f"  (limits {lim[0]:g} – {lim[1]:g}, built at {d['build_value']:g})"
    elif d.get("limit"):
        tail = f"  ({d['limit']}, built at {d['build_value']:g})"
    if d.get("reference"):
        tail += "  [reference]"
    if d.get("basic"):
        tail += "  [basic]"
    return f"{d['text']}{tail}"


def describe_faces(solid: cq.Shape, dimension_use: list[dict] | None = None, axis=None) -> list[FaceInfo]:
    """One FaceInfo per ``solid.Faces()`` entry, in the same order."""
    dimension_use = dimension_use or []
    p0, d = axis if axis is not None else find_axis(solid)
    measures = measure_faces(solid) if axis is None else _measure_with_axis(solid, p0, d)
    faces = solid.Faces()
    plane_z = sorted({round(m.z, 6) for m, f in zip(measures, faces, strict=True) if m.kind == "plane" and not _is_section(f, d)})
    out: list[FaceInfo] = []
    for i, (m, f) in enumerate(zip(measures, faces, strict=True)):
        if m.kind == "plane" and _is_section(f, d):
            out.append(FaceInfo(i, "section", "Section cut face", [("Area", f"{f.Area():.2f} mm²")], group="Section cut face"))
            continue
        out.append(_describe(i, m, plane_z, dimension_use))
    return out


def _measure_with_axis(solid, p0, d) -> list[FaceMeasure]:
    # measure_faces finds the axis itself; for a cut-away solid the axis of the full part is passed in
    import core.validate.remeasure as rm

    orig = rm.find_axis
    rm.find_axis = lambda shape: (p0, d)
    try:
        return rm.measure_faces(solid)
    finally:
        rm.find_axis = orig


def _is_section(face: cq.Face, axis_dir: np.ndarray) -> bool:
    if face.geomType() != "PLANE":
        return False
    n = np.array(face.normalAt().toTuple())
    return abs(float(n @ axis_dir)) < 1e-6  # a plane containing the axis direction


def _match(dimension_use, kinds, value) -> list[str]:
    return [
        _dim_label(x)
        for x in dimension_use
        if x["kind"] in kinds and x.get("build_value") is not None and abs(x["build_value"] - value) < EPS
    ]


def _describe(i: int, m: FaceMeasure, plane_z: list[float], dimension_use) -> FaceInfo:
    zr = f"{_f(m.z_min)} … {_f(m.z_max)} mm"
    rr = f"Ø{_f(2 * m.r_min)} … Ø{_f(2 * m.r_max)}"
    if m.kind == "cylinder":
        dia = 2 * m.radius
        title = f"Cylinder Ø{_f(dia)}"
        rows = [
            ("Diameter", f"Ø{_f(dia, 4)} mm"),
            ("Radius", f"{_f(m.radius, 4)} mm"),
            ("Length along axis", f"{_f(m.z_max - m.z_min)} mm"),
            ("Axial extent", zr),
        ]
        dims = _match(dimension_use, ("diameter",), dia)
    elif m.kind == "plane":
        title = f"Plane at z = {m.z:+.3f}"
        rows = [("Axial position", f"z = {m.z:+.4f} mm"), ("Radial extent", rr)]
        dims = []
        for z2 in plane_z:
            if abs(z2 - m.z) > EPS:
                dist = abs(z2 - m.z)
                for lab in _match(dimension_use, ("linear",), dist):
                    rows.append(("Distance to z = " + f"{z2:+.3f}", f"{_f(dist, 4)} mm"))
                    if lab not in dims:
                        dims.append(lab)
        if abs(m.z) > EPS:
            rows.append(("Distance to mid-plane", f"{_f(abs(m.z), 4)} mm"))
            for lab in _match(dimension_use, ("linear",), abs(m.z)):
                if lab not in dims:
                    dims.append(lab)
    elif m.kind == "cone":
        leg_r = m.r_max - m.r_min
        leg_z = m.z_max - m.z_min
        ang = 90 - m.angle_deg if m.angle_deg is not None else float("nan")
        is_chamfer = max(leg_r, leg_z) < 3.0
        title = f"Chamfer {_f(leg_z, 2)} × {_f(leg_r, 2)}" if is_chamfer else f"Cone {_f(m.angle_deg, 2)}°"
        rows = [
            ("Axial leg", f"{_f(leg_z, 4)} mm"),
            ("Radial leg", f"{_f(leg_r, 4)} mm"),
            ("Angle to axis", f"{_f(m.angle_deg, 2)}°"),
            ("Angle to end face", f"{_f(ang, 2)}°"),
            ("Diameters", rr),
            ("Axial extent", zr),
        ]
        dims = _match(dimension_use, ("chamfer",), round(leg_r, 6)) if is_chamfer else []
    elif m.kind == "torus":
        title = f"Fillet R{_f(m.radius)}"
        rows = [
            ("Fillet radius", f"R{_f(m.radius, 4)} mm"),
            ("Centre diameter", f"Ø{_f(2 * m.major, 4)} mm"),
            ("Centre position", f"z = {m.z:+.4f} mm"),
            ("Diameters", rr),
        ]
        dims = _match(dimension_use, ("radius",), m.radius)
    else:
        title = "Surface"
        rows = [("Axial extent", zr), ("Diameters", rr)]
        dims = []
    rows.append(("Area", f"{m.area:.2f} mm²"))
    return FaceInfo(i, m.kind, title, rows, dims, group=title.split(" at z")[0] if m.kind == "plane" else title)
