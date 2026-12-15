"""CAD validation: solid validity, dimensions, hole count, mesh watertightness."""
import math

from langsmith_monitor import trace_stage


class _LazyCQ:
    _mod = None

    def __getattr__(self, name):
        if self._mod is None:
            from inspection.build3d import load_cadquery
            self._mod = load_cadquery()
        return getattr(self._mod, name)


cq = _LazyCQ()


def count_cylindrical_holes(wp, outer_cyl_expected=0):
    n = 0
    for f in wp.faces().vals():
        if f.geomType() == "CYLINDER":
            n += 1
    return max(0, n - outer_cyl_expected)


@trace_stage("cad_model_validation", tags=["cad", "validation"])
def validate_solid(wp, part_type, params, tol=1e-3):
    checks, warnings = [], []
    solid = wp.val()

    def add(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    valid = solid.isValid()
    add("Solid is valid (OpenCascade BRepCheck, no self-intersection)", valid)
    nsol = len(wp.solids().vals())
    add("Exactly one solid body", nsol == 1, f"found {nsol}")
    vol = solid.Volume()
    add("Positive volume", vol > 0, f"{vol:.2f} mm3")
    bb = solid.BoundingBox()
    size = (bb.xlen, bb.ylen, bb.zlen)

    expect = None
    if part_type == "plate":
        bosses = params.get("bosses") or []
        max_z = float(params["thickness"])
        if bosses:
            max_z = max(max_z, max(float(b.get("z0", params["thickness"])) + float(b["height"]) for b in bosses))
        expect = (params["length"], params["width"], max_z)
    elif part_type == "cylinder":
        expect = (params["diameter"], params["diameter"], params["height"])
    elif part_type == "pipe":
        expect = (params["outer_diameter"], params["outer_diameter"], params["length"])
    elif part_type == "shaft":
        tot_len = sum(float(s["length"]) for s in params["segments"])
        max_d = max(float(s["diameter"]) for s in params["segments"])
        if str(params.get("axis") or "x").lower() == "z":
            expect = (max_d, max_d, tot_len)
        else:
            expect = (tot_len, max_d, max_d)
    elif part_type == "bracket":
        expect = (params["base_length"], params["width"], params["height"])
    elif part_type == "profile_block":
        expect = (params["length"], max(a for a, _ in params["profile"]), max(b for _, b in params["profile"]))
    elif part_type == "hex_nut":
        expect = (params["across_flats"] / math.cos(math.radians(30)), params["across_flats"], params["thickness"])
    elif part_type == "diamond_flange":
        span = float(params["hole_spacing"])
        end_r = float(params.get("end_radius") or 25.0)
        mid_r = float(params.get("center_radius") or 60.0)
        ft = float(params["flange_thickness"])
        bot_ext = float(params.get("bottom_extension") or 0.0)
        th = max(float(params.get("total_height") or ft), ft + bot_ext)
        expect = (span + 2 * end_r, 2 * max(mid_r, float(params["hub_outer_diameter"]) / 2), th)
    elif part_type == "slotted_flange":
        od = float(params["outer_diameter"])
        th = max(float(params.get("total_height") or params["disc_thickness"]), float(params["disc_thickness"]))
        expect = (od, od, th)
    elif part_type == "conical_ring":
        od = float(params["outer_diameter"])
        expect = (od, od, float(params["height"]))
    elif part_type == "pin":
        d_head = float(params["head_diameter"])
        expect = (d_head, d_head, float(params["length"]))
    if expect:
        rel_tol = 2e-2 if part_type in ("diamond_flange", "slotted_flange", "conical_ring", "pin") else 0.0
        ok = all(abs(a - float(b)) <= max(tol, rel_tol * float(b)) for a, b in zip(size, expect))
        add("Bounding box matches requested dimensions", ok,
            f"model {tuple(round(s, 3) for s in size)} vs requested {tuple(round(float(e), 3) for e in expect)}")

    if part_type in ("plate", "bracket") and not (
        params.get("bosses") or params.get("bore_diameter") or params.get("corner_radius")
        or params.get("side_drills") or any(h.get("cbore_diameter") for h in (params.get("holes") or []))
    ):
        want = len(params.get("holes") or [])
        cyl = sum(1 for f in wp.faces().vals() if f.geomType() == "CYLINDER")
        add("Hole count matches request", cyl == want, f"{cyl} cylindrical hole faces vs {want} requested")
    if part_type == "gear":
        warnings.append("Gear uses analytical ISO 53 involute tooth flanks; verify profile shift and root fillet radius before gear hobbing.")

    passed = all(c["passed"] for c in checks)
    if not passed:
        warnings.append("One or more geometry checks failed - manual review required.")
    return {"geometry_valid": passed, "checks": checks, "warnings": warnings,
            "bbox_mm": [round(s, 4) for s in size], "volume_mm3": round(vol, 3)}


def validate_mesh(path):
    import trimesh
    m = trimesh.load(path, force="mesh")
    return {"watertight": bool(m.is_watertight), "volume_mm3": round(float(m.volume), 3) if m.is_watertight else None,
            "faces": int(len(m.faces))}
