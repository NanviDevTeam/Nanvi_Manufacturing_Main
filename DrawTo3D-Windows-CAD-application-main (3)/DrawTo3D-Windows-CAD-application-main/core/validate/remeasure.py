"""Re-measure a B-rep solid from its analytic faces (spec section 6.2).

Works in the part's own frame. For a revolved part the axis is found from the
cylindrical/conical/toroidal faces; axial positions are measured along it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cadquery as cq
import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Torus

DENSITY_G_CM3 = {
    "steel": 7.85,
    "stainless steel": 8.0,
    "aluminium": 2.70,
    "aluminum": 2.70,
    "brass": 8.5,
    "copper": 8.96,
    "cast iron": 7.2,
    "titanium": 4.43,
    "nylon": 1.14,
    "pom": 1.41,
    "abs": 1.05,
}


def extents(shape: cq.Shape) -> tuple[float, float, float, float, float, float]:
    """Exact (xmin, ymin, zmin, xmax, ymax, zmax).  ``Shape.BoundingBox`` includes the display mesh and
    its tolerance once the shape has been drawn, which is off in the second decimal."""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    return box.Get()


@dataclass
class FaceMeasure:
    kind: str  # cylinder | plane | cone | torus | other
    radius: float | None = None  # cylinder radius, cone reference radius, torus minor radius
    major: float | None = None  # torus major radius
    angle_deg: float | None = None  # cone half angle
    z: float | None = None  # plane position / torus centre along the axis
    z_min: float | None = None
    z_max: float | None = None
    r_min: float | None = None
    r_max: float | None = None
    area: float = 0.0


def find_axis(shape: cq.Shape) -> tuple[np.ndarray, np.ndarray]:
    """Common axis (point, unit direction) of the rotational faces."""
    dirs, locs, w = [], [], []
    for f in shape.Faces():
        a = BRepAdaptor_Surface(f.wrapped)
        t = a.GetType()
        if t == GeomAbs_Cylinder:
            ax = a.Cylinder().Axis()
        elif t == GeomAbs_Cone:
            ax = a.Cone().Axis()
        elif t == GeomAbs_Torus:
            ax = a.Torus().Axis()
        else:
            continue
        d, p = ax.Direction(), ax.Location()
        dirs.append([d.X(), d.Y(), d.Z()])
        locs.append([p.X(), p.Y(), p.Z()])
        w.append(f.Area())
    if not dirs:
        raise ValueError("No rotational faces: not a revolved part.")
    D = np.array(dirs)
    ref = D[int(np.argmax(w))]
    D *= np.sign(D @ ref)[:, None]
    d = (D * np.array(w)[:, None]).sum(axis=0)
    d /= np.linalg.norm(d)
    if d[int(np.argmax(np.abs(d)))] < 0:
        d = -d  # deterministic sense: the dominant component points +, so +z stays +z
    P = np.array(locs)
    p = P.mean(axis=0)
    p = p - d * (p @ d)  # axis point nearest the model origin: z is measured from the model's own datum
    return p, d


def measure_faces(shape: cq.Shape) -> list[FaceMeasure]:
    p0, d = find_axis(shape)
    out = []
    for f in shape.Faces():
        a = BRepAdaptor_Surface(f.wrapped)
        t = a.GetType()
        verts = np.array([v.toTuple() for v in f.Vertices()] or [f.Center().toTuple()])
        # sample the face bounds through its edges for z / r extents
        pts = np.array([e.positionAt(u).toTuple() for e in f.Edges() for u in (0.0, 0.25, 0.5, 0.75, 1.0)] or verts)
        rel = pts - p0
        zz = rel @ d
        rr = np.linalg.norm(rel - np.outer(zz, d), axis=1)
        m = FaceMeasure(
            "other", z_min=float(zz.min()), z_max=float(zz.max()), r_min=float(rr.min()), r_max=float(rr.max()), area=f.Area()
        )
        if t == GeomAbs_Cylinder:
            m.kind, m.radius = "cylinder", a.Cylinder().Radius()
        elif t == GeomAbs_Plane:
            loc = a.Plane().Location()
            m.kind, m.z = "plane", float((np.array([loc.X(), loc.Y(), loc.Z()]) - p0) @ d)
        elif t == GeomAbs_Cone:
            c = a.Cone()
            m.kind, m.radius, m.angle_deg = "cone", c.RefRadius(), float(np.degrees(c.SemiAngle()))
        elif t == GeomAbs_Torus:
            tor = a.Torus()
            loc = tor.Location()
            m.kind, m.radius, m.major = "torus", tor.MinorRadius(), tor.MajorRadius()
            m.z = float((np.array([loc.X(), loc.Y(), loc.Z()]) - p0) @ d)
        out.append(m)
    return out


# Keyword -> density, most specific first (matched against the title-block material text).
_DENSITY_KEYS = [
    (r"stainless|\b30[34]\b|\b316\b|\b17-4", 8.0),
    (r"\b10[0-9]{2}\b|\b11[0-9]{2}\b|\b12L14\b|\b4140\b|\b4340\b|\bC45\b|\bS355\b|GB/T-699|\bsteel\b", 7.87),
    (r"\bS20C\b|\bSUM2\d|\bSAE J403\b", 7.87),
    (r"cast iron|\bGG\d|\bGJL|\bGJS", 7.2),
    (r"alumin|\b6061\b|\b6082\b|\b7075\b|\b2024\b", 2.70),
    (r"brass|\bCuZn", 8.5),
    (r"bronze", 8.8),
    (r"copper", 8.96),
    (r"titanium|Ti-6Al", 4.43),
    (r"nylon|\bPA6", 1.14),
    (r"\bPOM\b|acetal|delrin", 1.41),
    (r"\bABS\b", 1.05),
]


def density_for(material: str) -> float | None:
    import re

    if not material:
        return None
    exact = DENSITY_G_CM3.get(material.strip().lower())
    if exact is not None:
        return exact
    for pat, rho in _DENSITY_KEYS:
        if re.search(pat, material, re.I):
            return rho
    return None


def mass_kg(shape: cq.Shape, material: str) -> float | None:
    rho = density_for(material)
    if rho is None:
        return None
    return shape.Volume() * rho / 1e6  # mm³ × g/cm³ → kg
