"""Strict verification of a converted model against its own drawing (no reference CAD needed).

Checks, each reported separately:

1. Solid:     one valid, closed solid.
2. Profile:   the model is sliced through its axis and the cut outline is compared point by
              point with the section outline drawn on the sheet (both directions).  The only
              allowed differences are those the dimensions demand (limit pairs built at their middle,
              radius/chamfer callouts that differ from the drawn size).
3. Dimensions: every dimension on the drawing is re-measured on the model: Ø on cylinders,
              lengths between planes, radii on fillets, chamfer legs, angles on cones.
              Ø and lengths are measured at the very place the dimension points to.
              PASS = the model has the printed value, or the one the user chose (to 0.001 mm; a
              limit pair: its middle);
              CHECK = inside the limits but not the printed value; FAIL = outside the limits;
              UNVERIFIED = tied to nothing (inspection points that are not edges of the part).
              A Ø over gauge balls is computed from the grooves of the model.
4. Mass:      model mass (material density) against a mass/weight stated on the drawing.
"""

from __future__ import annotations

import math
import re

import numpy as np
from scipy.spatial import cKDTree

from core.models.dimension import DimKind

VALUE_TOL = 0.001  # mm: the printed value must be in the model to the third decimal
ANGLE_TOL = 0.005  # degrees
PROFILE_TOL_MM = 0.10  # spec acceptance: max deviation 0.1 mm
MASS_TOL_PCT = 3.0

VERDICT_TEXT = {
    "PASS": "PASSED: the model matches the drawing",
    "PASS WITH CHECKS": "PASSED, please check the points below",
    "FAIL": "FAILED: the model does not match the drawing",
    "NOT CHECKED": "NOT CHECKED: compare the model with the drawing yourself",
}
STATUS_TEXT = {"PASS": "OK", "CHECK": "Check", "FAIL": "Wrong", "UNVERIFIED": "Not checked"}


def reasons(v: dict) -> list[str]:
    """The result in plain sentences (dialog, Check tab, log, command line)."""
    if v["verdict"] == "NOT CHECKED":
        return [v.get("reason", "Unknown reason.")]
    out = []
    if v["solid"]["status"] == "FAIL":
        out.append(f"The model is not one valid solid ({v['solid']['solids']} solids).")
    p = v["profile"]
    if p["status"] == "UNVERIFIED":
        out.append("Outline: not compared.")
    else:
        why = {
            "PASS": "",
            "CHECK": "; the dimensions and notes on the drawing ask for this difference",
            "FAIL": "; nothing on the drawing explains this",
        }[p["status"]]
        out.append(f"Outline: largest difference from the drawn section {p['max_mm']:.3f} mm{why}.")
    if v.get("doubt"):
        out.append(v["doubt"])
    if v.get("measured"):
        out.append(
            f"{v['measured']} sizes were measured on the drawing and confirmed by you, not read from it. This check cannot "
            "tell whether they are the printed ones: compare the shape and every size with the sheet."
        )
    n = v["dimension_summary"]
    text = f"Dimensions: {n['PASS']} are in the model exactly as printed or chosen, {n['FAIL']} outside their limits"
    if n.get("CHECK"):
        text += f", {n['CHECK']} inside their limits but not at the intended value"
    if n["UNVERIFIED"]:
        text += f", {n['UNVERIFIED']} not checked (not tied to a feature of the model)"
    out.append(text + ".")
    m = v["mass"]
    if m["drawing_kg"] is None:
        out.append("Weight: none stated on the drawing.")
    elif m["model_kg"] is None:
        out.append(f"Weight: the drawing says {m['drawing_kg']:g} kg, but the material is unknown.")
    else:
        tail = "" if m["status"] == "PASS" else "; check the material and the stated weight"
        out.append(f"Weight: model {m['model_kg']:.3f} kg, drawing {m['drawing_kg']:g} kg ({m['diff_pct']:+.1f}%){tail}.")
    return out


def public(v: dict | None) -> dict | None:
    """The result without plot arrays and with open limits as None: safe to write as JSON."""

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(y) for k, y in x.items() if not str(k).startswith("_")}
        if isinstance(x, list):
            return [clean(y) for y in x]
        return None if isinstance(x, float) and not math.isfinite(x) else x

    return clean(v) if v else None


# ----------------------------------------------------------------------------- slicing
def model_section(solid) -> list[np.ndarray]:
    """Outline of the solid cut by the plane through its (Z) axis, as (z, r) polylines, r >= 0."""
    import cadquery as cq
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    sec = BRepAlgoAPI_Section(solid.wrapped, gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)))
    sec.Build()
    edges = cq.Shape.cast(sec.Shape()).Edges()
    out = []
    for e in edges:
        n = max(8, int(e.Length() / 0.02))
        pts = np.array([e.positionAt(i / n).toTuple() for i in range(n + 1)])
        pts = pts[pts[:, 0] >= -1e-9]  # the end face of a solid part crosses the axis
        if len(pts) < 2 or pts[:, 0].mean() <= 1e-9:
            continue  # the mirrored half
        out.append(np.c_[pts[:, 2], np.hypot(pts[:, 0], pts[:, 1])])
    return out


def _sample_ring(poly, step=0.02) -> np.ndarray:
    ring = poly.exterior
    n = max(50, int(ring.length / step))
    return np.array([ring.interpolate(i / n, normalized=True).coords[0] for i in range(n)])


def profile_deviation(drawn_poly, solid, intended: float = 0.0) -> dict:
    """PASS: within 0.1 mm of the drawn outline.  CHECK: further off, but no more than the dimensions
    and callouts asked for (``intended``).  FAIL: a difference nothing on the drawing explains."""
    lines = model_section(solid)
    if not lines or drawn_poly is None:
        return {"status": "UNVERIFIED", "reason": "no section to compare"}
    model_pts = np.vstack(lines)
    drawn_pts = _sample_ring(drawn_poly)
    drawn_pts = drawn_pts[drawn_pts[:, 1] > 0.03]  # the axis line of a solid part is not an outline
    # the drawn view may sit at another z origin: align on the axial extents
    dz = (model_pts[:, 0].min() + model_pts[:, 0].max()) / 2 - (drawn_pts[:, 0].min() + drawn_pts[:, 0].max()) / 2
    drawn_pts = drawn_pts + np.array([dz, 0.0])
    d1, _ = cKDTree(model_pts).query(drawn_pts)  # drawn -> model
    d2, _ = cKDTree(drawn_pts).query(model_pts)  # model -> drawn
    worst = drawn_pts[int(np.argmax(d1))]
    worst2 = model_pts[int(np.argmax(d2))]
    dmax = float(max(d1.max(), d2.max()))
    return {
        "status": "PASS" if dmax <= PROFILE_TOL_MM else "CHECK" if dmax <= intended + PROFILE_TOL_MM else "FAIL",
        "explained_by_callouts_mm": round(float(intended), 4),
        "max_mm": round(dmax, 4),
        "p95_mm": round(float(np.percentile(np.r_[d1, d2], 95)), 4),
        "mean_mm": round(float(np.r_[d1, d2].mean()), 4),
        "worst_at_zr": [round(float(v), 3) for v in (worst if d1.max() >= d2.max() else worst2)],
        "share_within_0.01mm": round(float(np.mean(np.r_[d1, d2] <= 0.01)), 4),
        "z_shift_mm": round(float(dz), 4),
        "_drawn": drawn_pts,
        "_model": lines,
    }


# ----------------------------------------------------------------------------- dimensions
def _model_features(solid):
    from core.validate.remeasure import measure_faces

    faces = measure_faces(solid)
    dia = sorted({round(2 * f.radius, 5) for f in faces if f.kind == "cylinder" and f.radius})
    planes = sorted({round(f.z, 5) for f in faces if f.kind == "plane" and f.z is not None})
    # every axial position a face starts or ends at (planes, cylinder ends, cones, fillets)
    zs = sorted({round(v, 5) for f in faces for v in (f.z_min, f.z_max) if v is not None} | set(planes))
    mid = (zs[0] + zs[-1]) / 2 if zs else 0.0
    pairs = {round(abs(a - b), 5) for i, a in enumerate(zs) for b in zs[i + 1 :]}
    lengths = sorted(pairs | {round(abs(a - mid), 5) for a in zs})  # some are measured from the centre line
    radii = sorted({round(f.radius, 5) for f in faces if f.kind == "torus" and f.radius})
    cones = [f for f in faces if f.kind == "cone"]
    legs, angles = set(), set()
    for f in cones:
        if f.z_min is None or f.r_min is None:
            continue
        a, b = abs(f.z_max - f.z_min), abs(f.r_max - f.r_min)
        legs.update({round(a, 5), round(b, 5)})
        if a > 1e-9 or b > 1e-9:
            t = math.degrees(math.atan2(a, b))  # from radial
            angles.update({round(t, 4), round(90 - t, 4), round(2 * t, 4), round(180 - 2 * t, 4)})
    return {
        DimKind.DIAMETER: dia,
        DimKind.LINEAR: lengths,
        DimKind.RADIUS: radii,
        DimKind.CHAMFER: sorted(legs),
        DimKind.ANGLE: sorted(angles),
    }


def _measure_at(a, feats, zs) -> float | None:
    """Measure the model at the place an annotated Ø or length points to."""

    def nearest(values, v):
        near = min(values, key=lambda x: abs(x - v), default=None)
        return near if near is not None and abs(near - v) < 0.002 else None

    if a.kind == "diameter":
        return nearest(feats[DimKind.DIAMETER], 2 * a.a)
    ends = [nearest(zs, a.a), nearest(zs, a.b)]
    return None if None in ends else abs(ends[1] - ends[0])


def over_balls(segments, ball: float) -> float | None:
    """Ø over gauge balls lying in the V grooves of the profile (the largest, None without grooves)."""
    flanks = [s for s in segments if s.kind == "line" and s.face == "cone" and s.note != "chamfer"]
    found = []
    for s, t in zip(flanks, flanks[1:] + flanks[:1], strict=True):
        (z1, r1), (z2, r2), (z3, r3), (z4, r4) = s.start, s.end, t.start, t.end
        if not (r2 < r1 and r3 < r4 and abs(r2 - r3) < 0.05 and abs(z3 - z2) < 2 * ball):
            continue  # not down one flank and up the next
        m1, m2 = (z2 - z1) / (r2 - r1), (z4 - z3) / (r4 - r3)  # dz per dr
        half = abs(math.atan(m1) - math.atan(m2)) / 2
        if half < math.radians(5) or abs(m1 - m2) < 1e-9 or abs(m1 + m2) > 0.02:
            continue
        apex = (z3 - z2 + m1 * r2 - m2 * r3) / (m1 - m2)
        found.append(2 * (apex + ball / 2 / math.sin(half) + ball / 2))
    return max(found) if found else None


def _face_ends(solid) -> list[float]:
    from core.validate.remeasure import measure_faces

    return sorted({round(v, 5) for f in measure_faces(solid) for v in (f.z_min, f.z_max, f.z) if v is not None})


def check_dimensions(dims, used: dict, solid, general_tol: float = 0.1, section=None) -> list[dict]:
    feats = _model_features(solid)
    placed = {a.index: a for a in getattr(section, "annotations", []) if a.index >= 0}
    ends = {z for s in section.part.segments for z in (s.start[0], s.end[0])} if section else set()
    z_centre = (min(ends) + max(ends)) / 2 if ends else 0.0
    faces_z = _face_ends(solid)
    balls = [d.parsed.value for d in dims if re.search(r"G[AU]+GE\s+BALL", d.raw, re.I) and d.parsed.value]
    over = over_balls(section.part.segments, balls[0]) if section and balls else None
    rows = []
    for k, d in enumerate(dims):
        pd = d.parsed
        if pd.value is None or pd.kind not in feats:
            continue
        vals = np.array(feats[pd.kind])
        if pd.lower is not None and pd.upper is not None:
            lo, hi, how = pd.lower, pd.upper, "limits"
        elif pd.limit_kind == "MIN":
            lo, hi, how = pd.value, math.inf, "MIN"
        elif pd.limit_kind == "MAX":
            lo, hi, how = -math.inf, pd.value, "MAX"
        else:
            g = 1.0 if pd.kind == DimKind.ANGLE else general_tol
            lo, hi, how = pd.build - g, pd.build + g, f"±{g:g} (no tolerance on the callout)"
        row = {"text": d.raw, "kind": pd.kind.value, "lower": lo, "upper": hi, "basis": how, "drove": used.get(k, "")}
        linked = row["drove"] not in ("", "not used")
        a = placed.get(k)
        goal, tol = pd.build, ANGLE_TOL if pd.kind == DimKind.ANGLE else VALUE_TOL
        if not linked and over is not None and pd.kind == DimKind.DIAMETER and pd.upper is not None and lo <= over <= hi:
            row.update(drove=f"check: Ø over gauge balls {balls[0]:g}", measured=round(over, 4))
            row["status"] = "PASS" if abs(over - goal) <= 0.01 else "CHECK"  # rests on undimensioned groove geometry
        elif not linked:
            # A model length that happens to equal the number proves nothing: do not call it verified.
            row.update(status="UNVERIFIED", measured=None, why="not tied to a feature of the model")
        elif not len(vals):
            row.update(status="UNVERIFIED", measured=None, why="no model feature of this kind")
        elif a is not None and a.kind in ("diameter", "linear"):
            m = _measure_at(a, feats, faces_z + [z_centre])
            if m is None:
                row.update(status="FAIL", measured=None, why="the model has no edge where this dimension points")
            else:
                inside = lo - 1e-6 <= m <= hi + 1e-6
                row.update(status="FAIL" if not inside else "PASS" if abs(m - goal) <= tol else "CHECK", measured=round(m, 4))
        else:
            inside = vals[(vals >= lo - 1e-6) & (vals <= hi + 1e-6)]
            near = float(vals[np.argmin(np.abs(vals - goal))])
            if len(inside):
                m = float(inside[np.argmin(np.abs(inside - goal))])
                row.update(status="PASS" if abs(m - goal) <= tol else "CHECK", measured=round(m, 4))
            else:
                row.update(status="FAIL", measured=round(near, 4), why="nearest model feature is outside the limits")
        row["printed"], row["target"] = pd.is_limit_pair is False, round(goal, 6)
        row["confirmed_by_user"] = pd.chosen is not None
        if row["status"] == "FAIL" and row["measured"] is not None and (pd.is_reference or (a is not None and a.reference)):
            row["status"] = "CHECK"  # a cross-check carries no limits of its own: it follows the other sizes
        if row["status"] == "CHECK":
            row["why"] = f"drawing {goal:.10g}, model {row['measured']:.10g}"
        if pd.is_reference:
            row["basis"] += ", reference"
        if pd.is_basic:
            row["basis"] += ", basic"
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- mass
def stated_mass_kg(page) -> float | None:
    from core.analysis.titleblock import group_rows, parse_mass_kg

    return parse_mass_kg([r.text for r in group_rows(page.texts)])


# ----------------------------------------------------------------------------- all
def _check_sleeve(sec, solid) -> tuple[dict, list[dict]]:
    """A body and its off-centre bore are each turned shapes: both are checked, and how they lie to each other."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    from core.builders.revolved import build_revolved

    body = build_revolved(sec.part.model_copy(update={"bore": None}))
    bore = build_revolved(sec.part.bore)
    profiles = [profile_deviation(s.drawn_profile, b, s.intended_shift) for s, b in ((sec, body), (sec.bore, bore))]
    worst = max(profiles, key=lambda p: (("PASS", "CHECK", "UNVERIFIED", "FAIL").index(p["status"]), p.get("max_mm") or 0))
    of_bore = {k: u for k, u in sec.used.items() if u.startswith("bore: ")}
    used = {k: u for k, u in sec.used.items() if k not in of_bore and k != sec.offset_dim}
    rows = check_dimensions(sec.dims, used, body, section=sec)
    inner = check_dimensions(sec.dims, of_bore, bore, section=sec.bore)
    rows = [b if b["drove"] else a for a, b in zip(rows, inner, strict=True)]
    # the distance of the axes is measured on the finished solid
    pd = sec.dims[sec.offset_dim].parsed
    places = [BRepAdaptor_Surface(f.wrapped).Cylinder().Axis().Location() for f in solid.Faces() if f.geomType() == "CYLINDER"]
    got = max((math.hypot(p.X(), p.Y()) for p in places), default=0.0)
    ok = abs(got - pd.build) <= VALUE_TOL
    rows = [r for r in rows if r["text"] != sec.dims[sec.offset_dim].raw or r["drove"]]
    rows.append(
        {
            "text": sec.dims[sec.offset_dim].raw,
            "kind": "linear",
            "lower": pd.lower,
            "upper": pd.upper,
            "basis": "distance of the axes",
            "drove": sec.used[sec.offset_dim],
            "status": "PASS" if ok else "FAIL",
            "measured": round(got, 4),
            "printed": not pd.is_limit_pair,
            "target": round(pd.build, 6),
            "confirmed_by_user": pd.chosen is not None,
        }
    )
    return worst, rows


def verify(res, page=None) -> dict:
    """Strict check of a ConversionResult against its drawing.  Returns a JSON-able dict
    (plus private '_' keys holding arrays for plotting)."""
    solid = res.solid
    out: dict = {}
    solids = solid.Solids() if hasattr(solid, "Solids") else [solid]
    out["solid"] = {
        "status": "PASS" if solid.isValid() and len(solids) == 1 else "FAIL",
        "valid": bool(solid.isValid()),
        "solids": len(solids),
        "volume_mm3": round(solid.Volume(), 3),
    }
    sec = res.section
    if getattr(sec, "bore", None):
        out["profile"], dims = _check_sleeve(sec, solid)
    else:
        out["profile"] = profile_deviation(getattr(sec, "drawn_profile", None), solid, getattr(sec, "intended_shift", 0.0))
        dims = check_dimensions(sec.dims if sec else [], sec.used if sec else {}, solid, section=sec)
    out["dimensions"] = dims
    n = {s: sum(1 for r in dims if r["status"] == s) for s in ("PASS", "CHECK", "FAIL", "UNVERIFIED")}
    out["dimension_summary"] = n
    mass_model = res.checks.get("mass_kg")
    stated = stated_mass_kg(page) if page is not None else res.checks.get("title_block_mass_kg")
    if mass_model and stated:
        diff = 100 * (mass_model - stated) / stated
        out["mass"] = {
            "status": "PASS" if abs(diff) <= MASS_TOL_PCT else "CHECK",
            "model_kg": round(mass_model, 4),
            "drawing_kg": stated,
            "diff_pct": round(diff, 2),
        }
    else:
        out["mass"] = {"status": "UNVERIFIED", "model_kg": mass_model, "drawing_kg": stated}
    # Few printed diameters in the model: only a matching weight shows that the right view was read.
    doubt = getattr(sec, "doubt", "")
    if doubt and not (out["mass"]["status"] == "PASS" and out["profile"]["status"] != "FAIL"):
        out["doubt"] = doubt
    fails = "doubt" in out or out["solid"]["status"] == "FAIL" or out["profile"]["status"] == "FAIL" or n["FAIL"] > 0
    checks = [out["profile"]["status"]]
    if stated is not None:  # a sheet that states no weight is not a doubt about the model
        checks.append(out["mass"]["status"])
    if not n["PASS"] or n["CHECK"]:
        checks.append("CHECK")
    if getattr(sec, "measured", 0):  # the model was built from the outline, so agreeing with it proves little
        out["measured"] = sec.measured
        checks.append("CHECK")
    out["verdict"] = "FAIL" if fails else ("PASS" if all(c == "PASS" for c in checks) else "PASS WITH CHECKS")
    return out
