"""Optional build123d implementation for the inspection feature-spec schema.

Follows the exact same ordered CAD stages as the CadQuery backend:
- Base solid (2D XZ half-profile revolve for TURNED parts, analytical involute
  extrusion for SPUR_GEAR parts, or 3-view orthographic CSG intersection / box
  extrusion for PRISMATIC parts)
- Parametric additive features (bosses, ribs, polygon extrusions)
- Subtractive features (holes, hole patterns, ISO 68-1 / Unified tapped holes,
  counterbores, countersinks, slots, pockets, pulley V-groove patterns,
  DIN 471/472 rectangular grooves, tapers, DIN 6885 keyways, hex sockets,
  wrench flats, radial cross-holes)
- Edge finishing last (chamfers including unequal angles, fillets).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Sequence

from .geometry2d import clean_polygon_points, validate_hole_positions_in_profile
from .mechanical_standards import (
    compute_iso68_thread_geometry,
    involute_gear_profile_points,
    lookup_din6885_keyway,
    lookup_iso_coarse_pitch,
    lookup_retaining_ring_groove,
)
from .patterns import hole_pattern_positions


def _plane(b3d: Any, name: str, offset: float, direction: float = 1.0):
    axes = {
        "XY": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        "XZ": ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
        "YZ": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    }
    u, v, n = axes.get(name, axes["XY"])
    d = 1.0 if direction >= 0 else -1.0
    normal = (d * n[0], d * n[1], d * n[2])
    origin = tuple(offset * x for x in n)
    y_axis = (
        normal[1] * u[2] - normal[2] * u[1],
        normal[2] * u[0] - normal[0] * u[2],
        normal[0] * u[1] - normal[1] * u[0],
    )
    handed = 1.0 if sum(y_axis[i] * v[i] for i in range(3)) >= 0 else -1.0
    return b3d.Plane(origin=origin, x_dir=u, z_dir=normal), handed


def _face(b3d: Any, points: Sequence[Sequence[float]]):
    pts = clean_polygon_points(points, min_area=1e-6, ccw=True)
    if len(pts) < 3:
        raise ValueError("A profile needs at least three distinct valid points")
    vertices = [b3d.Vector(x, y, 0) for x, y in pts]
    vertices.append(vertices[0])
    return b3d.Face(b3d.Wire.make_polygon(vertices))


def _revolve_xz_polygon(b3d: Any, points_rz: Sequence[tuple[float, float]]):
    """Revolve a closed (r, z) polygon in Plane.XZ 360 degrees around Axis.Z."""
    clean: list[tuple[float, float]] = []
    for r, z in points_rz:
        if not clean or math.hypot(r - clean[-1][0], z - clean[-1][1]) > 1e-5:
            clean.append((float(r), float(z)))
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1e-5:
        clean.pop()
    if len(clean) < 3:
        raise ValueError("XZ revolve profile requires at least three points")
    verts = [b3d.Plane.XZ.from_local_coords((r, z)) for r, z in clean]
    verts.append(verts[0])
    face = b3d.Face(b3d.Wire.make_polygon(verts))
    return b3d.revolve(face, axis=b3d.Axis.Z, revolution_arc=360.0)


def _prism(b3d: Any, plane_name: str, offset: float, points: Sequence[Sequence[float]], depth: float, direction: float = 1.0):
    plane, handed = _plane(b3d, plane_name, offset, direction)
    profile = _face(b3d, [(p[0], handed * p[1]) for p in points])
    return b3d.extrude(profile, amount=max(0.05, float(depth))).moved(plane.location)


def _cylinder(b3d: Any, plane_name: str, offset: float, direction: float, x: float, y: float, radius: float, depth: float):
    plane, handed = _plane(b3d, plane_name, offset, direction)
    cyl = b3d.Cylinder(max(0.05, radius), max(0.05, depth), align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    return cyl.moved(b3d.Pos(x, handed * y, 0)).moved(plane.location)


def _tapped_hole_cutters_b3d(
    b3d: Any,
    feature: dict[str, Any],
    x_mm: float,
    y_mm: float,
    scale: float,
    total_z_mm: float,
    side: str = "top",
) -> list[Any]:
    maj_raw = feature.get("major_diameter") if feature.get("major_diameter") is not None else feature.get("diameter")
    if not maj_raw or float(maj_raw) <= 0:
        raise ValueError("Tapped hole requires a positive major_diameter.")
    t_scale = 1.0 if str(feature.get("thread_unit") or "").lower() == "mm" else scale
    maj_mm = float(maj_raw) * t_scale
    raw_p = feature.get("pitch")
    pitch_mm = float(raw_p) * t_scale if raw_p else lookup_iso_coarse_pitch(maj_mm)
    tgeom = compute_iso68_thread_geometry(maj_mm, pitch_mm)
    minor_override = feature.get("tap_drill_diameter") or feature.get("minor_diameter")
    minor_mm = float(minor_override) * t_scale if minor_override else tgeom["internal_minor_diameter_mm"]

    is_thru = feature.get("through", True) is not False and str(feature.get("through", True)).strip().lower() not in {"false", "no", "0"}
    if feature.get("depth") is not None and feature.get("through") is not True:
        is_thru = False
    if is_thru:
        depth_mm = total_z_mm
        z_start = -1.0
        cut_h = total_z_mm + 2.0
    else:
        raw_d = float(feature.get("depth") or 0.0) * scale
        if raw_d <= 0:
            raise ValueError("Blind tapped hole requires a positive depth.")
        depth_mm = min(total_z_mm, raw_d)
        z_start = -1.0 if side == "bottom" else (total_z_mm - depth_mm)
        cut_h = depth_mm + 1.0

    tools = [_cylinder(b3d, "XY", z_start, 1.0, x_mm, y_mm, minor_mm / 2.0, cut_h)]
    sink_r_top = maj_mm / 2.0 + 0.12 * pitch_mm
    sink_depth = min(depth_mm * 0.35, max(0.2, (sink_r_top - minor_mm / 2.0) / math.tan(math.radians(60.0))))
    if sink_depth > 1e-3:
        if side == "bottom":
            cone = b3d.Cone(sink_r_top, minor_mm / 2.0, sink_depth, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Pos(x_mm, y_mm, 0.0))
        else:
            cone = b3d.Cone(minor_mm / 2.0, sink_r_top, sink_depth, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Pos(x_mm, y_mm, total_z_mm - sink_depth))
        tools.append(cone)
    return tools


def _hole_pattern_cutters(
    b3d: Any,
    feature: dict[str, Any],
    positions: Sequence[tuple[float, float]],
    scale: float,
    length: float,
    side: str,
) -> list[Any]:
    diameter = float(feature.get("diameter") or feature.get("major_diameter") or 0.0) * scale
    if not math.isfinite(diameter) or diameter <= 0:
        raise ValueError("Hole pattern needs a positive diameter.")
    is_through = feature.get("through", True) is not False and str(feature.get("through", True)).strip().lower() not in {"false", "no", "0"}
    if is_through:
        depth = length
        z_start = -1.0
        cut_height = length + 2.0
    else:
        if feature.get("depth") is None:
            raise ValueError("Blind hole pattern needs a depth.")
        raw_depth = float(feature["depth"]) * scale
        if not math.isfinite(raw_depth) or raw_depth <= 0:
            raise ValueError("Blind hole pattern depth must be positive.")
        depth = min(length, raw_depth)
        z_start = -1.0 if side == "bottom" else length - depth
        cut_height = depth + 1.0

    shape = str(feature.get("shape") or feature.get("hole_shape") or "round").strip().lower()
    cutters: list[Any] = []
    for x, y in positions:
        x_mm, y_mm = x * scale, y * scale
        if shape in {"tapped", "thread", "threaded"}:
            cutters.extend(_tapped_hole_cutters_b3d(b3d, feature, x_mm, y_mm, scale, length, side=side))
            continue
        if shape in {"round", "counterbore", "countersink"}:
            cutters.append(_cylinder(b3d, "XY", z_start, 1.0, x_mm, y_mm, diameter / 2.0, cut_height))
        elif shape == "square":
            tool = b3d.Box(
                diameter, diameter, cut_height,
                align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN),
            )
            cutters.append(tool.moved(b3d.Pos(x_mm, y_mm, z_start)))
        elif shape == "slot":
            slot_length = float(feature.get("slot_length", feature.get("slot_len")) or 0.0) * scale
            angle = float(feature.get("angle") or 0.0)
            if not math.isfinite(slot_length) or slot_length < diameter or not math.isfinite(angle):
                raise ValueError("Slot pattern needs a finite length at least as large as its width.")
            slot = b3d.extrude(
                b3d.SlotOverall(slot_length, diameter, rotation=angle),
                amount=cut_height,
            )
            cutters.append(slot.moved(b3d.Pos(x_mm, y_mm, z_start)))
        else:
            raise ValueError(f"Unsupported hole-pattern shape: {shape}.")

        if shape == "counterbore":
            cb_diameter = float(feature.get("counterbore_diameter", feature.get("cb_diameter")) or 0.0) * scale
            cb_depth = float(feature.get("counterbore_depth", feature.get("cb_depth")) or 0.0) * scale
            if not math.isfinite(cb_diameter) or not math.isfinite(cb_depth) or cb_diameter <= diameter or cb_depth <= 0:
                raise ValueError("Counterbore pattern needs a larger counterbore diameter and positive depth.")
            cb_depth = min(depth, cb_depth)
            cb_start = -1.0 if side == "bottom" else length - cb_depth
            cutters.append(_cylinder(b3d, "XY", cb_start, 1.0, x_mm, y_mm, cb_diameter / 2.0, cb_depth + 1.0))
        elif shape == "countersink":
            sink_diameter = float(
                feature.get("countersink_diameter", feature.get("outer_diameter")) or 0.0
            ) * scale
            angle = float(feature.get("countersink_angle", feature.get("angle")) or 0.0)
            if not math.isfinite(sink_diameter) or not math.isfinite(angle) or sink_diameter <= diameter or not 0.0 < angle < 180.0:
                raise ValueError("Countersink pattern needs a larger outer diameter and a valid angle.")
            sink_depth = ((sink_diameter - diameter) / 2.0) / math.tan(math.radians(angle / 2.0))
            if sink_depth >= depth:
                raise ValueError("Countersink depth does not fit the hole-pattern depth.")
            if side == "bottom":
                cone = b3d.Cone(
                    sink_diameter / 2.0, diameter / 2.0, sink_depth,
                    align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN),
                ).moved(b3d.Pos(x_mm, y_mm, 0))
            else:
                cone = b3d.Cone(
                    diameter / 2.0, sink_diameter / 2.0, sink_depth,
                    align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN),
                ).moved(b3d.Pos(x_mm, y_mm, length - sink_depth))
            cutters.append(cone)
    return cutters


def _valid(shape: Any) -> bool:
    try:
        return bool(shape.is_valid) and float(shape.volume) > 1e-8 and len(shape.solids()) >= 1
    except Exception:
        return False


def _boolean(body: Any, tool: Any, operation: str, warnings: list[str], label: str):
    try:
        candidate = (body + tool) if operation == "add" else ((body & tool) if operation == "intersect" else (body - tool))
        if not _valid(candidate):
            warnings.append(f"{label}: build123d boolean produced an invalid solid; skipped.")
            return body, False
        before, after = float(body.volume), float(candidate.volume)
        if operation == "cut" and after >= before - 1e-6:
            warnings.append(f"{label}: cut removed no material; check feature position and dimensions.")
            return body, False
        if operation == "add" and after <= before + 1e-6:
            warnings.append(f"{label}: addition added no volume; check feature position and dimensions.")
            return body, False
        return candidate, True
    except Exception as exc:
        warnings.append(f"{label}: build123d boolean failed and was skipped ({exc}).")
        return body, False


def _build_turned_b3d(
    b3d: Any,
    features: Sequence[dict[str, Any]],
    scale: float,
    warnings: list[str],
) -> tuple[Optional[Any], list[dict[str, Any]], float, float]:
    """Full 2D XZ half-profile revolve + mechanical cuts for TURNED and GEAR parts in build123d."""
    applied: list[dict[str, Any]] = []
    gear_feat = next((f for f in features if f.get("type") == "spur_gear"), None)
    outer = next((f for f in features if f.get("type") == "outer_cylinder"), None)

    if gear_feat and not outer:
        mod_val, teeth_val = gear_feat.get("module"), gear_feat.get("teeth")
        thk_val = gear_feat.get("thickness") if gear_feat.get("thickness") is not None else gear_feat.get("length")
        if not mod_val or float(mod_val) <= 0 or not teeth_val or int(teeth_val) < 6 or not thk_val or float(thk_val) <= 0:
            warnings.append("Missing or invalid module, teeth (>=6), or thickness for build123d spur_gear.")
            return None, applied, 0.0, 0.0
        m_mm = float(mod_val) * (1.0 if str(gear_feat.get("module_unit") or "mm").lower() == "mm" else scale)
        z_teeth = int(teeth_val)
        T_mm = float(thk_val) * scale
        pa_deg = float(gear_feat.get("pressure_angle") or 20.0)
        p_shift = float(gear_feat["profile_shift"]) if gear_feat.get("profile_shift") is not None else None
        g_pts = involute_gear_profile_points(m_mm, z_teeth, pressure_angle_deg=pa_deg, profile_shift=p_shift)
        body = b3d.extrude(_face(b3d, g_pts), amount=T_mm)
        L_mm = T_mm
        if gear_feat.get("hub_diameter") and gear_feat.get("hub_height"):
            hd_mm = float(gear_feat["hub_diameter"]) * scale
            hh_mm = float(gear_feat["hub_height"]) * scale
            if hd_mm > 0 and hh_mm > 0:
                body, _ = _boolean(body, _cylinder(b3d, "XY", T_mm, 1.0, 0.0, 0.0, hd_mm / 2.0, hh_mm), "add", warnings, "Gear hub")
                L_mm = T_mm + hh_mm
        r_out = max(math.hypot(px, py) for px, py in g_pts)
        applied.append(gear_feat)

        r_bore = 0.0
        thru_feats = [f for f in features if f.get("type") == "through_hole" and f.get("diameter")]
        if thru_feats:
            min_thru = min(thru_feats, key=lambda f: float(f["diameter"]))
            d_mm = float(min_thru["diameter"]) * scale
            if 0 < d_mm < (m_mm * z_teeth - 2.5 * m_mm):
                r_bore = d_mm / 2.0
                body, chg = _boolean(body, _cylinder(b3d, "XY", -1.0, 1.0, 0.0, 0.0, r_bore, L_mm + 2.0), "cut", warnings, "Gear bore")
                if chg:
                    applied.append(min_thru)
        elif gear_feat.get("bore_diameter"):
            d_mm = float(gear_feat["bore_diameter"]) * scale
            if 0 < d_mm < (m_mm * z_teeth - 2.5 * m_mm):
                r_bore = d_mm / 2.0
                body, _ = _boolean(body, _cylinder(b3d, "XY", -1.0, 1.0, 0.0, 0.0, r_bore, L_mm + 2.0), "cut", warnings, "Gear bore")
    else:
        if not outer or not outer.get("diameter") or not outer.get("length"):
            warnings.append("No usable outer-cylinder dimensions for build123d.")
            return None, applied, 0.0, 0.0
        od_mm = float(outer["diameter"]) * scale
        L_mm = float(outer["length"]) * scale
        if od_mm <= 0 or L_mm <= 0:
            warnings.append("Outer-cylinder diameter and length must be positive for build123d.")
            return None, applied, 0.0, 0.0
        r_out = od_mm / 2.0
        applied.append(outer)

        thru_feats = [f for f in features if f.get("type") == "through_hole" and f.get("diameter")]
        r_bore = 0.0
        if thru_feats:
            min_thru = min(thru_feats, key=lambda f: float(f["diameter"]))
            d_thru = float(min_thru["diameter"]) * scale
            if 0.0 < d_thru < od_mm - 1e-4:
                r_bore = d_thru / 2.0
                applied.append(min_thru)

        cb_bottom: Optional[tuple[float, float]] = None
        cb_top: Optional[tuple[float, float]] = None
        for f in features:
            if f.get("type") != "counterbore":
                continue
            d_cb, dep_cb = f.get("diameter"), f.get("depth")
            if not d_cb or not dep_cb or float(d_cb) <= 0 or float(dep_cb) <= 0:
                continue
            r_cb = float(d_cb) * scale / 2.0
            dep_mm = float(dep_cb) * scale
            if not (r_bore + 1e-3 < r_cb < r_out - 1e-3):
                continue
            at = str(f.get("at") or ("both_ends" if int(f.get("qty", 1)) >= 2 else "top")).lower()
            if dep_mm * 2.0 >= L_mm - 1e-3 and at == "both_ends":
                dep_mm = max(0.5, L_mm * 0.4)
            if at in ("both_ends", "bottom", "z0"):
                cb_bottom = (r_cb, dep_mm)
            if at in ("both_ends", "top", "one_end", "z_top"):
                cb_top = (r_cb, dep_mm)
            applied.append(f)

        pts: list[tuple[float, float]] = []
        if cb_bottom is not None:
            pts.extend([(cb_bottom[0], 0.0), (cb_bottom[0], cb_bottom[1]), (r_bore, cb_bottom[1])])
        else:
            pts.append((r_bore, 0.0))

        if cb_top is not None:
            z_step = L_mm - cb_top[1]
            if cb_bottom is None or z_step > cb_bottom[1] + 1e-4:
                pts.extend([(r_bore, z_step), (cb_top[0], z_step), (cb_top[0], L_mm)])
            else:
                pts.append((cb_top[0], L_mm))
        else:
            pts.append((r_bore, L_mm))

        step_feats = [f for f in features if f.get("type") == "step" and f.get("diameter") and f.get("length")]
        valid_steps = sorted(
            [
                (float(s["diameter"]) * scale / 2.0, float(s["length"]) * scale, max(1, int(s.get("qty", 1) or 1)), s)
                for s in step_feats
                if 0.0 < float(s["diameter"]) * scale / 2.0 < r_out and 0.0 < float(s["length"]) * scale < L_mm
            ],
            key=lambda item: item[0],
        )
        center_steps = [st for st in valid_steps if str(st[3].get("at") or "").lower() == "center"]
        center_done = False
        if len(center_steps) == 1 and len(valid_steps) == 1:
            r_s, len_s, _, s_f = center_steps[0]
            z_lo = (L_mm - len_s) / 2.0
            z_hi = z_lo + len_s
            pts.extend([(r_out, L_mm), (r_out, z_hi), (r_s, z_hi), (r_s, z_lo), (r_out, z_lo), (r_out, 0.0)])
            applied.append(s_f)
            center_done = True
        elif center_steps:
            valid_steps = [st for st in valid_steps if st not in center_steps]

        if valid_steps and not center_done:
            bottom_steps = [st for st in valid_steps if st[2] >= 2]
            bottom_total = sum(st[1] for st in bottom_steps)
            cur_z = L_mm
            for r_s, len_s, _, s_f in valid_steps:
                next_z = max(0.1, cur_z - len_s)
                if next_z < cur_z - 1e-4:
                    pts.extend([(r_s, cur_z), (r_s, next_z)])
                    cur_z = next_z
                    if s_f not in applied:
                        applied.append(s_f)
            has_bot = bool(bottom_steps and bottom_total < cur_z - 1e-3)
            if has_bot:
                if cur_z > bottom_total + 1e-4:
                    pts.append((r_out, cur_z))
                pts.append((r_out, bottom_total))
                cur_z = bottom_total
                for r_s, len_s, _, s_f in reversed(bottom_steps):
                    next_z = max(0.0, cur_z - len_s)
                    pts.extend([(r_s, cur_z), (r_s, next_z)])
                    cur_z = next_z
                    if s_f not in applied:
                        applied.append(s_f)
                if cur_z > 1e-4:
                    pts.append((r_out, cur_z))
            else:
                if cur_z > 1e-4:
                    pts.append((r_out, cur_z))
                pts.append((r_out, 0.0))
        elif not center_done:
            pts.extend([(r_out, L_mm), (r_out, 0.0)])

        body = _revolve_xz_polygon(b3d, pts)

    # Multi-rib V-groove patterns (e.g. 4PK/6PK automotive pulleys)
    for groove in features:
        if groove.get("type") != "groove_pattern":
            continue
        count = int(groove.get("count") or 0)
        pitch, depth, angle, start = groove.get("pitch"), groove.get("depth"), groove.get("angle"), groove.get("axial_start")
        if count < 1 or not pitch or not depth or not angle or start is None:
            continue
        dep_mm = float(depth) * scale
        half_w = dep_mm * math.tan(math.radians(float(angle) / 2.0))
        pitch_mm = float(pitch) * scale
        start_mm = float(start) * scale
        if dep_mm <= 0 or half_w <= 0 or half_w >= pitch_mm / 2.0:
            continue
        did_groove = False
        for idx in range(count):
            cz = start_mm + idx * pitch_mm
            if cz - half_w < -1e-3 or cz + half_w > L_mm + 1e-3:
                continue
            cutter = _revolve_xz_polygon(
                b3d,
                [(r_out + 1.0, cz - half_w), (r_out - dep_mm, cz), (r_out + 1.0, cz + half_w)],
            )
            body, chg = _boolean(body, cutter, "cut", warnings, f"Pulley groove {idx + 1}")
            did_groove = did_groove or chg
        if did_groove:
            applied.append(groove)

    # Conical tapers
    for tap in features:
        if tap.get("type") != "taper":
            continue
        d0, d1, tlen = tap.get("start_diameter"), tap.get("end_diameter"), tap.get("length")
        if not d0 or not d1 or not tlen:
            continue
        r0, r1, t_len = float(d0) * scale / 2.0, float(d1) * scale / 2.0, float(tlen) * scale
        if min(r0, r1, t_len) <= 0 or t_len > L_mm + 1e-3 or abs(r0 - r1) <= 1e-4:
            continue
        at = str(tap.get("at") or "top").lower()
        z0 = float(tap["z_offset"]) * scale if tap.get("z_offset") is not None else (0.0 if at in {"bottom", "z0"} else L_mm - t_len)
        z1 = z0 + t_len
        cutter = _revolve_xz_polygon(b3d, [(r0, z0), (r_out + 2.0, z0), (r_out + 2.0, z1), (r1, z1)])
        body, chg = _boolean(body, cutter, "cut", warnings, "Turned taper")
        if chg:
            applied.append(tap)

    # Rectangular DIN 471 / DIN 472 / relief grooves
    for grv in features:
        if grv.get("type") != "groove":
            continue
        loc = str(grv.get("location") or "outer").strip().lower()
        std_name = str(grv.get("standard") or "").strip()
        w_raw, dep_raw, gdia_raw = grv.get("width"), grv.get("depth"), grv.get("groove_diameter")
        ref_dia_mm = float(grv.get("reference_diameter") or 0.0) * scale or ((2.0 * r_bore) if loc in {"inner", "bore", "id"} else (2.0 * r_out))
        if std_name and (w_raw is None or (dep_raw is None and gdia_raw is None)):
            info = lookup_retaining_ring_groove(std_name, ref_dia_mm)
            if not info:
                continue
            w_mm = float(w_raw) * scale if w_raw else float(info["width_mm"])
            dep_mm = float(dep_raw) * scale if dep_raw else float(info["depth_mm"])
            loc = str(info["location"])
        else:
            if not w_raw or float(w_raw) <= 0:
                continue
            w_mm = float(w_raw) * scale
            if dep_raw is not None and float(dep_raw) > 0:
                dep_mm = float(dep_raw) * scale
            elif gdia_raw is not None and float(gdia_raw) > 0:
                dep_mm = abs(float(gdia_raw) * scale - ref_dia_mm) / 2.0
            else:
                continue
        zc = float(grv["z_center"]) * scale if grv.get("z_center") is not None else (L_mm / 2.0)
        z_lo, z_hi = zc - w_mm / 2.0, zc + w_mm / 2.0
        r_ref = ref_dia_mm / 2.0
        if loc in {"inner", "bore", "id"}:
            if r_ref <= 0 or r_ref + dep_mm >= r_out - 0.1:
                continue
            g_pts = [(max(0.05, r_ref - 0.2), z_lo), (r_ref + dep_mm, z_lo), (r_ref + dep_mm, z_hi), (max(0.05, r_ref - 0.2), z_hi)]
        else:
            if r_ref - dep_mm <= r_bore + 0.1:
                continue
            g_pts = [(r_ref - dep_mm, z_lo), (r_ref + 0.5, z_lo), (r_ref + 0.5, z_hi), (r_ref - dep_mm, z_hi)]
        body, chg = _boolean(body, _revolve_xz_polygon(b3d, g_pts), "cut", warnings, "Turned groove")
        if chg:
            applied.append(grv)

    # Hole patterns, tapped holes, keyways, hex sockets, wrench flats, cross holes
    for f in features:
        ftype = f.get("type")
        if ftype == "hole_pattern":
            try:
                positions = hole_pattern_positions(f)
                at = str(f.get("at") or "top").strip().lower()
                side = "bottom" if at in {"bottom", "z0", "lower"} else "top"
                cutters = _hole_pattern_cutters(b3d, f, positions, scale, L_mm, side)
                changed = False
                for cutter in cutters:
                    body, did_change = _boolean(body, cutter, "cut", warnings, "Turned hole pattern")
                    changed = changed or did_change
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Skipped turned hole pattern: {exc}")
        elif ftype == "tapped_hole":
            try:
                pos = f.get("position") or [0.0, 0.0]
                hx = float(pos[0]) * scale if len(pos) >= 2 else 0.0
                hy = float(pos[1]) * scale if len(pos) >= 2 else 0.0
                side = "bottom" if str(f.get("at") or "top").lower() in {"bottom", "z0"} else "top"
                changed = False
                for tool in _tapped_hole_cutters_b3d(b3d, f, hx, hy, scale, L_mm, side=side):
                    body, did_c = _boolean(body, tool, "cut", warnings, "Turned tapped hole")
                    changed = changed or did_c
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Skipped turned tapped hole: {exc}")
        elif ftype == "keyway":
            try:
                loc = str(f.get("location") or ("bore" if r_bore > 0 else "shaft")).strip().lower()
                w_raw, dep_raw = f.get("width"), f.get("depth")
                ref_r = r_bore if loc in {"bore", "hub", "inner"} else (float(f.get("reference_diameter") or 0.0) * scale / 2.0 or r_out)
                if (w_raw is None or dep_raw is None) and ref_r > 0:
                    din = lookup_din6885_keyway(2.0 * ref_r)
                    if not din:
                        raise ValueError("outside DIN 6885 table")
                    w_mm = float(w_raw) * scale if w_raw else float(din["width_mm"])
                    dep_mm = float(dep_raw) * scale if dep_raw else float(din["hub_depth_t2_mm"] if loc in {"bore", "hub", "inner"} else din["shaft_depth_t1_mm"])
                else:
                    w_mm, dep_mm = float(w_raw or 0.0) * scale, float(dep_raw or 0.0) * scale
                if loc in {"bore", "hub", "inner"}:
                    y_bot = max(0.0, ref_r * 0.5)
                    y_top = ref_r + dep_mm
                    box_h = y_top - y_bot
                    k_len = float(f["length"]) * scale if f.get("length") else (L_mm + 2.0)
                    z0 = float(f.get("axial_offset") or 0.0) * scale if f.get("length") else -1.0
                    tool = b3d.Box(w_mm, box_h, k_len, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Pos(0.0, y_bot + box_h / 2.0, z0))
                else:
                    k_len = min(L_mm, float(f.get("length") or (L_mm * 0.6 / scale)) * scale)
                    z0 = float(f.get("axial_offset") or ((L_mm - k_len) / (2.0 * scale))) * scale
                    tool = b3d.Box(w_mm, dep_mm + 2.0, k_len, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Pos(0.0, ref_r - dep_mm / 2.0 + 1.0, z0))
                body, chg = _boolean(body, tool, "cut", warnings, "Keyway")
                if chg:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Skipped keyway: {exc}")
        elif ftype == "hex_socket" and f.get("across_flats") and f.get("depth"):
            try:
                af_mm = float(f["across_flats"]) * scale
                dep_mm = min(L_mm, float(f["depth"]) * scale)
                cr = (af_mm / math.cos(math.radians(30.0))) / 2.0
                h_pts = [(cr * math.cos(math.radians(60.0 * k)), cr * math.sin(math.radians(60.0 * k))) for k in range(6)]
                z_start = -0.5 if str(f.get("at") or "top").lower() in {"bottom", "z0"} else (L_mm - dep_mm)
                tool = b3d.extrude(_face(b3d, h_pts), amount=dep_mm + 0.5).moved(b3d.Pos(0, 0, z_start))
                body, chg = _boolean(body, tool, "cut", warnings, "Hex socket")
                if chg:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Skipped hex socket: {exc}")
        elif ftype == "wrench_flats" and f.get("across_flats") and f.get("depth"):
            try:
                af_mm = float(f["across_flats"]) * scale
                dep_mm = min(L_mm, float(f["depth"]) * scale)
                z_start = 0.0 if str(f.get("at") or "top").lower() in {"bottom", "z0"} else (L_mm - dep_mm)
                cut_w = 2.0 * r_out + 4.0
                changed = False
                for sign in (-1.0, 1.0):
                    tool = b3d.Box(cut_w, cut_w, dep_mm + 0.4, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(
                        b3d.Pos(0.0, sign * (af_mm / 2.0 + cut_w / 2.0), z_start - 0.2)
                    )
                    body, did_w = _boolean(body, tool, "cut", warnings, "Wrench flat")
                    changed = changed or did_w
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Skipped wrench flats: {exc}")
        elif ftype == "cross_hole" and f.get("diameter"):
            try:
                d_mm = float(f["diameter"]) * scale
                z_pos = float(f["z_offset"]) * scale if f.get("z_offset") is not None else (L_mm / 2.0)
                is_thru_xh = f.get("through", True) is not False and str(f.get("through", True)).strip().lower() not in {"false", "no", "0"}
                ang_deg = float(f.get("angle") or 0.0)
                if is_thru_xh or f.get("depth") is None:
                    tool = (
                        b3d.Cylinder(d_mm / 2.0, 2.0 * r_out + 4.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER))
                        .rotate(b3d.Axis.Y, 90.0)
                        .rotate(b3d.Axis.Z, ang_deg)
                        .moved(b3d.Pos(0, 0, z_pos))
                    )
                else:
                    dep_mm = float(f["depth"]) * scale
                    tool = (
                        b3d.Cylinder(d_mm / 2.0, dep_mm + 2.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
                        .moved(b3d.Pos(0, 0, r_out - dep_mm))
                        .rotate(b3d.Axis.Y, 90.0)
                        .rotate(b3d.Axis.Z, ang_deg)
                        .moved(b3d.Pos(0, 0, z_pos))
                    )
                body, chg = _boolean(body, tool, "cut", warnings, "Radial cross hole")
                if chg:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Skipped cross hole: {exc}")

    return body, applied, r_out, L_mm


def build123d_solid_from_features(
    feature_spec: dict[str, Any],
    *,
    scale: float,
    out_dir: str | Path | None,
    stem: str,
) -> dict[str, Any]:
    """Build a solid from the app's shared, JSON-safe feature list."""
    import build123d as b3d

    features = list(feature_spec.get("features") or [])
    warnings = list(feature_spec.get("build_warnings") or [])
    applied: list[dict[str, Any]] = []
    part_class = str(feature_spec.get("part_class") or "PRISMATIC").upper()
    step_path = stl_path = None
    is_rotational = part_class in {"TURNED", "GEAR"} or any(f.get("type") == "spur_gear" for f in features)

    if is_rotational:
        body, applied, r_out, L_mm = _build_turned_b3d(b3d, features, scale, warnings)
        if body is None:
            return {"ok": False, "backend": "build123d", "build_warnings": warnings, "features_applied": applied, "step_path": None, "stl_path": None}
    else:
        base = next((f for f in features if f.get("type") == "base_block"), None)
        if not base:
            warnings.append("No base_block feature present for build123d.")
            return {"ok": False, "backend": "build123d", "build_warnings": warnings, "features_applied": applied, "step_path": None, "stl_path": None}
        length = float(base.get("length") or 0) * scale
        width = float(base.get("width") or 0) * scale
        thickness = float(base.get("thickness") or 0) * scale
        if min(length, width, thickness) <= 0:
            warnings.append("Base length, width, and thickness must be positive for build123d.")
            return {"ok": False, "backend": "build123d", "build_warnings": warnings, "features_applied": applied, "step_path": None, "stl_path": None}

        outline = base.get("outline")
        front_profile = base.get("front_profile")
        side_profile = base.get("side_profile")
        has_top = isinstance(outline, (list, tuple)) and len(outline) >= 3
        has_front = isinstance(front_profile, (list, tuple)) and len(front_profile) >= 3
        has_side = isinstance(side_profile, (list, tuple)) and len(side_profile) >= 3

        if has_top or has_front or has_side:
            try:
                prisms: list[Any] = []
                top_outline_clean: list[tuple[float, float]] = []
                if has_top:
                    tpts = clean_polygon_points(
                        [(float(p[0]) * scale, float(p[1]) * scale) for p in outline if len(p) >= 2],
                        min_area=1e-4,
                        ccw=True,
                    )
                    top_outline_clean = tpts
                    prisms.append(b3d.extrude(_face(b3d, tpts), amount=thickness))
                if has_front:
                    fpts = clean_polygon_points(
                        [(float(p[0]) * scale, float(p[1]) * scale) for p in front_profile if len(p) >= 2],
                        min_area=1e-4,
                        ccw=True,
                    )
                    prisms.append(_prism(b3d, "XZ", 0.0, fpts, width, direction=1.0))
                if has_side:
                    spts = clean_polygon_points(
                        [(float(p[0]) * scale, float(p[1]) * scale) for p in side_profile if len(p) >= 2],
                        min_area=1e-4,
                        ccw=True,
                    )
                    prisms.append(_prism(b3d, "YZ", 0.0, spts, length, direction=1.0))
                csg = prisms[0]
                for extra in prisms[1:]:
                    csg = csg & extra
                if not _valid(csg):
                    raise ValueError("CSG intersection yielded an invalid solid")
                csg_bb = csg.bounding_box()
                if float(csg_bb.size.X) < 0.85 * length or float(csg_bb.size.Y) < 0.85 * width or float(csg_bb.size.Z) < 0.85 * thickness:
                    raise ValueError("CSG intersection shrank envelope below confirmed drawing dimensions")
                body = csg
                if top_outline_clean:
                    _hole_checks: list[dict[str, Any]] = []
                    for hf in features:
                        ht = str(hf.get("type") or "").lower()
                        if ht == "hole_pattern":
                            hdia = float(hf.get("major_diameter") or hf.get("diameter") or 0.0) * scale
                            for hx_u, hy_u in hole_pattern_positions(hf, default_center=(length / (2.0 * scale), width / (2.0 * scale))):
                                _hole_checks.append({"position": (hx_u * scale, hy_u * scale), "radius": hdia / 2.0, "label": "hole_pattern"})
                        elif ht in {"hole", "through_hole", "blind_hole", "tapped_hole", "counterbore", "countersink"} and isinstance(hf.get("position"), (list, tuple)) and len(hf["position"]) >= 2:
                            hdia = float(hf.get("major_diameter") or hf.get("diameter") or 0.0) * scale
                            _hole_checks.append({"position": (float(hf["position"][0]) * scale, float(hf["position"][1]) * scale), "radius": hdia / 2.0, "label": ht})
                    for diag in validate_hole_positions_in_profile(top_outline_clean, _hole_checks):
                        warnings.append(f"2D geometry check: {diag['message']}")
            except Exception as exc:
                warnings.append(f"build123d orthographic CSG intersection fell back to box ({exc}).")
                points = [(0, 0), (length, 0), (length, width), (0, width)]
                body = b3d.extrude(_face(b3d, points), amount=thickness)
        else:
            points = [(0, 0), (length, 0), (length, width), (0, width)]
            body = b3d.extrude(_face(b3d, points), amount=thickness)
        applied.append(base)
        r_out, L_mm = 0.0, thickness

        # Additive operations precede every cut, matching the feature-tree contract.
        for f in features:
            ftype = str(f.get("type") or "").lower()
            if ftype not in {"boss", "extrude_circle", "extrude_rect", "extrude_polygon", "rib", "step_add"}:
                continue
            try:
                pos = f.get("position") or [0, 0]
                x, y = float(pos[0]) * scale, float(pos[1]) * scale
                height = float(f.get("height", f.get("depth")) or 0) * scale
                z0 = float(f.get("z_offset", base.get("thickness")) or 0) * scale
                if height <= 0:
                    raise ValueError("missing positive height")
                if ftype in {"boss", "extrude_circle"}:
                    radius = float(f.get("radius") or float(f.get("diameter") or 0) / 2.0) * scale
                    tool = _cylinder(b3d, "XY", z0, 1.0, x, y, radius, height)
                else:
                    poly = f.get("profile_points") or f.get("points")
                    if poly:
                        points = [(float(p[0]) * scale + x, float(p[1]) * scale + y) for p in poly]
                    else:
                        lx, wy = float(f.get("length") or 0) * scale, float(f.get("width") or 0) * scale
                        points = [(x - lx / 2, y - wy / 2), (x + lx / 2, y - wy / 2), (x + lx / 2, y + wy / 2), (x - lx / 2, y + wy / 2)]
                    tool = b3d.extrude(_face(b3d, points), amount=height).moved(b3d.Pos(0, 0, z0))
                body, changed = _boolean(body, tool, "add", warnings, f"Addition {ftype}")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Skipped additive feature {ftype}: {exc}")

        for f in features:
            ftype = str(f.get("type") or "").lower()
            cutters = []
            try:
                if ftype == "hole_pattern":
                    positions = hole_pattern_positions(
                        f,
                        default_center=(length / (2.0 * scale), width / (2.0 * scale)),
                    )
                    at = str(f.get("at") or "top").strip().lower()
                    side = "bottom" if at in {"bottom", "z0", "lower"} else "top"
                    cutters.extend(_hole_pattern_cutters(b3d, f, positions, scale, thickness, side))
                elif ftype == "tapped_hole":
                    pos = f.get("position")
                    if not pos or len(pos) < 2:
                        warnings.append("Skipped tapped hole missing XY position.")
                        continue
                    side = "bottom" if str(f.get("at") or "top").lower() in {"bottom", "z0"} else "top"
                    cutters.extend(_tapped_hole_cutters_b3d(b3d, f, float(pos[0]) * scale, float(pos[1]) * scale, scale, thickness, side=side))
                elif ftype in ("hole", "through_hole") and f.get("position") and f.get("diameter"):
                    pos = f["position"]
                    dep = float(f.get("depth") or thickness) * scale
                    cutters.append(_cylinder(b3d, "XY", max(-1.0, thickness - dep), 1.0, float(pos[0]) * scale, float(pos[1]) * scale, float(f["diameter"]) * scale / 2.0, dep + 1.0))
                elif ftype == "countersink":
                    pos = f.get("position") or []
                    hole_dia = float(f.get("diameter") or 0) * scale
                    sink_dia = float(f.get("outer_diameter") or 0) * scale
                    angle = float(f.get("angle") or 0)
                    if len(pos) < 2 or hole_dia <= 0 or sink_dia <= hole_dia or not 0 < angle < 180:
                        warnings.append("Skipped countersink with missing or invalid dimensions/position.")
                        continue
                    sink_depth = ((sink_dia - hole_dia) / 2.0) / math.tan(math.radians(angle / 2.0))
                    if sink_depth <= 0 or sink_depth >= thickness:
                        warnings.append(f"Skipped countersink: calculated depth {sink_depth:g} mm does not fit plate thickness {thickness:g} mm.")
                        continue
                    cone = b3d.Cone(
                        hole_dia / 2.0,
                        sink_dia / 2.0,
                        sink_depth,
                        align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN),
                    )
                    cutters.append(cone.moved(b3d.Pos(float(pos[0]) * scale, float(pos[1]) * scale, thickness - sink_depth)))
                elif ftype == "counterbore" and f.get("position") and f.get("diameter") and f.get("depth"):
                    pos = f["position"]
                    dep = min(thickness, float(f["depth"]) * scale)
                    cutters.append(_cylinder(b3d, "XY", thickness - dep, 1.0, float(pos[0]) * scale, float(pos[1]) * scale, float(f["diameter"]) * scale / 2.0, dep + 0.1))
                elif ftype in ("cut_polygon", "pocket_polygon"):
                    pts = f.get("profile_points") or f.get("points") or []
                    pos = f.get("position") or [0, 0]
                    dep = float(f.get("depth") or 0) * scale
                    if len(pts) >= 3 and dep > 0:
                        poly = [(float(p[0]) * scale + float(pos[0]) * scale, float(p[1]) * scale + float(pos[1]) * scale) for p in pts]
                        cutters.append(b3d.extrude(_face(b3d, poly), amount=dep + 1.0).moved(b3d.Pos(0, 0, thickness - dep)))
                elif ftype == "slot" and f.get("position") and f.get("length") and f.get("width"):
                    pos = f["position"]
                    plane, handed = _plane(b3d, "XY", -1.0, 1.0)
                    slot = b3d.extrude(b3d.SlotOverall(float(f["length"]) * scale, float(f["width"]) * scale, rotation=handed * float(f.get("angle") or 0)), amount=thickness + 2.0)
                    cutters.append(slot.moved(b3d.Pos(float(pos[0]) * scale, handed * float(pos[1]) * scale, 0)).moved(plane.location))
                elif ftype in ("pocket", "step") and f.get("position") and f.get("depth") and f.get("width") and f.get("length"):
                    pos = f["position"]
                    dep = min(thickness, float(f["depth"]) * scale)
                    x, y = float(pos[0]) * scale, float(pos[1]) * scale
                    lx, wy = float(f["length"]) * scale, float(f["width"]) * scale
                    poly = [(x - lx / 2, y - wy / 2), (x + lx / 2, y - wy / 2), (x + lx / 2, y + wy / 2), (x - lx / 2, y + wy / 2)]
                    cutters.append(b3d.extrude(_face(b3d, poly), amount=dep + 1.0).moved(b3d.Pos(0, 0, thickness - dep)))
            except Exception as exc:
                warnings.append(f"Skipped cut {ftype}: {exc}")
            changed = False
            for cutter in cutters:
                body, did_change = _boolean(body, cutter, "cut", warnings, f"Cut {ftype}")
                changed = changed or did_change
            if changed:
                applied.append(f)

    if not _valid(body):
        warnings.append("build123d produced no valid solid.")
        return {"ok": False, "backend": "build123d", "build_warnings": warnings, "features_applied": applied, "step_path": None, "stl_path": None}

    # Apply edge finishing after all booleans.
    for f in features:
        kind = str(f.get("type") or "").lower()
        if kind not in {"chamfer", "fillet"}:
            continue
        size = float(f.get("size") or f.get("radius") or 0) * scale
        if size <= 0:
            continue
        ch_ang = float(f.get("angle") or 45.0)
        size2 = size * math.tan(math.radians(ch_ang)) if (kind == "chamfer" and 5.0 <= ch_ang <= 85.0 and abs(ch_ang - 45.0) > 0.5) else None
        try:
            if is_rotational and r_out > 0:
                qty = int(f.get("qty", 1) or 1)
                at = str(f.get("at") or ("both_ends" if qty >= 2 else "top")).lower()
                both = at == "both_ends" or qty >= 2
                edges = [
                    edge for edge in body.edges()
                    if getattr(edge, "geom_type", None) == b3d.GeomType.CIRCLE
                    and abs(float(edge.radius) - r_out) < 0.25
                    and (
                        both
                        or (at == "bottom" and float(edge.center().Z) <= 1e-2)
                        or (at != "bottom" and float(edge.center().Z) >= L_mm - 1e-2)
                    )
                ]
            else:
                edges = [
                    edge for edge in body.edges()
                    if getattr(edge, "geom_type", None) == b3d.GeomType.LINE
                    and abs(float(edge.tangent_at(0.5).Z)) > 0.99
                ]
            if not edges:
                warnings.append(f"build123d {kind} skipped: no matching edges.")
                continue
            candidate = body.chamfer(size, size2, edges) if kind == "chamfer" else body.fillet(size, edges)
            if _valid(candidate):
                body = candidate
                applied.append(f)
            else:
                warnings.append(f"build123d {kind} skipped: operation produced an invalid solid.")
        except Exception as exc:
            warnings.append(f"build123d {kind} could not be applied ({exc}).")

    bbox = body.bounding_box()
    volume = float(body.volume)
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        b3d.export_step(body, str(out_p / f"{stem}.step"))
        b3d.export_stl(body, str(out_p / f"{stem}.stl"), tolerance=0.01, angular_tolerance=0.1)
        step_path, stl_path = out_p / f"{stem}.step", out_p / f"{stem}.stl"
    return {
        "ok": True,
        "backend": "build123d",
        "part_class": part_class,
        "unit_source": feature_spec.get("unit", "mm"),
        "cad_unit": "mm",
        "inch_to_mm_factor": scale,
        "volume_mm3": round(volume, 3),
        "solid_valid": _valid(body),
        "solid_count": len(body.solids()),
        "bounding_box_mm": {"xlen": round(float(bbox.size.X), 3), "ylen": round(float(bbox.size.Y), 3), "zlen": round(float(bbox.size.Z), 3)},
        "features_applied": applied,
        "build_warnings": warnings,
        "step_path": str(step_path) if step_path else None,
        "stl_path": str(stl_path) if stl_path else None,
    }
