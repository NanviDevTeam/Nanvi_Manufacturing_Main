"""Stage 7 generic feature-driven 3D CAD builder (CadQuery primary, trimesh fallback).

Builds 3D geometry strictly from an extracted feature list (`inspection/features.py`):
- TURNED parts: constructs the 2D half-profile in XZ (outer boundary + internal bore
  and counterbore recesses from section views) and REVOLVES 360° around the Z axis.
- PRISMATIC parts: extrudes main rectangular outline (L x W x T), subtracts positioned
  holes, counterbores, slots, pockets, and steps.
- Applies chamfers and fillets LAST.
- Enforces consistent title-block units (mm or inch converted uniformly to CAD mm).
- Never invents missing dimensions silently: skips unclear features (or warns loudly if
  only partial geometry can be constructed) and returns every issue in `build_warnings`.
- Exports standard STEP (.step) and STL (.stl).
"""

from __future__ import annotations

import logging
import math
import os
import sys
import types
from pathlib import Path
from typing import Any, Optional, Sequence

from .geometry2d import clean_polygon_points, validate_hole_positions_in_profile
from .reconstruction import build_feature_tree, build_review_questions
from .patterns import hole_pattern_positions
from .model_patterns import build_pattern_workplane
from .mechanical_standards import (
    compute_iso68_thread_geometry,
    involute_gear_profile_points,
    lookup_din6885_keyway,
    lookup_iso_coarse_pitch,
    lookup_retaining_ring_groove,
)

logger = logging.getLogger(__name__)


def load_cadquery():
    """Import cadquery without triggering full 160-module VTK GUI/Chemistry load."""
    if "vtk" not in sys.modules:
        try:
            from vtkmodules import (  # type: ignore
                vtkCommonCore,
                vtkCommonDataModel,
                vtkCommonExecutionModel,
                vtkFiltersCore,
                vtkRenderingCore,
            )
            _ = (vtkCommonCore, vtkCommonDataModel, vtkCommonExecutionModel, vtkFiltersCore, vtkRenderingCore)
            sys.modules["vtk"] = types.ModuleType("vtk")
        except Exception:
            pass
    import cadquery as _cq  # type: ignore
    return _cq


def _unit_scale_to_mm(unit: str | None) -> tuple[float, str]:
    u = str(unit or "mm").strip().lower()
    if u in ("in", "inch", "inches", '"'):
        return 25.4, "in"
    if u == "cm":
        return 10.0, "cm"
    return 1.0, "mm"


def _pattern_is_through(feature: dict[str, Any]) -> bool:
    value = feature.get("through", True)
    return value is not False and str(value).strip().lower() not in {"false", "no", "0"}


def _pattern_end_side(
    solid: Any,
    feature: dict[str, Any],
    positions: Sequence[tuple[float, float]],
    hole_diameter_mm: float,
    scale: float,
    length_mm: float,
    default_side: str,
) -> Optional[str]:
    at = str(feature.get("at") or default_side).strip().lower()
    if at in {"bottom", "z0", "lower"}:
        side = "bottom"
    elif at in {"top", "z_top", "upper"}:
        side = "top"
    elif default_side != "auto":
        side = default_side
    else:
        shape = str(feature.get("shape") or feature.get("hole_shape") or "round").lower()
        extent = hole_diameter_mm / 2.0
        if shape == "square":
            extent *= math.sqrt(2.0)
        elif shape == "slot":
            slot_length = feature.get("slot_length", feature.get("slot_len"))
            if slot_length is not None:
                extent = float(slot_length) * scale / 2.0 + hole_diameter_mm / 2.0
        elif shape == "counterbore":
            cb_diameter = feature.get("counterbore_diameter", feature.get("cb_diameter"))
            if cb_diameter is not None:
                extent = max(extent, float(cb_diameter) * scale / 2.0)
        elif shape == "countersink":
            sink_diameter = feature.get("countersink_diameter", feature.get("outer_diameter"))
            if sink_diameter is not None:
                extent = max(extent, float(sink_diameter) * scale / 2.0)
        elif shape in {"tapped", "thread", "threaded"}:
            maj_d = feature.get("major_diameter", feature.get("diameter"))
            if maj_d is not None:
                extent = max(extent, float(maj_d) * scale / 2.0)
        required_radius = max(math.hypot(x * scale, y * scale) + extent for x, y in positions)
        radii: dict[str, float] = {}
        shape_value = solid.val()
        for side_name, z in (("bottom", 0.0), ("top", length_mm)):
            end_radii = []
            for face in shape_value.Faces():
                bbox = face.BoundingBox()
                if bbox.zlen <= 1e-3 and abs(bbox.zmin - z) <= 0.05:
                    end_radii.append(max(abs(bbox.xmin), abs(bbox.xmax), abs(bbox.ymin), abs(bbox.ymax)))
            radii[side_name] = max(end_radii, default=0.0)
        fits = [
            side_name for side_name, radius in radii.items()
            if radius > 0 and required_radius <= radius + 0.1
        ]
        if not fits:
            return None
        side = "top" if "top" in fits else fits[0]

    shape_value = solid.val()
    end_z = 0.0 if side == "bottom" else length_mm
    end_radii = []
    for face in shape_value.Faces():
        bbox = face.BoundingBox()
        if bbox.zlen <= 1e-3 and abs(bbox.zmin - end_z) <= 0.05:
            end_radii.append(max(abs(bbox.xmin), abs(bbox.xmax), abs(bbox.ymin), abs(bbox.ymax)))
    if not end_radii:
        return None

    shape = str(feature.get("shape") or feature.get("hole_shape") or "round").lower()
    extent = hole_diameter_mm / 2.0
    if shape == "square":
        extent *= math.sqrt(2.0)
    elif shape == "slot":
        slot_length = feature.get("slot_length", feature.get("slot_len"))
        if slot_length is not None:
            extent = float(slot_length) * scale / 2.0 + hole_diameter_mm / 2.0
    elif shape == "counterbore":
        cb_diameter = feature.get("counterbore_diameter", feature.get("cb_diameter"))
        if cb_diameter is not None:
            extent = max(extent, float(cb_diameter) * scale / 2.0)
    elif shape == "countersink":
        sink_diameter = feature.get("countersink_diameter", feature.get("outer_diameter"))
        if sink_diameter is not None:
            extent = max(extent, float(sink_diameter) * scale / 2.0)
    required_radius = max(math.hypot(x * scale, y * scale) + extent for x, y in positions)
    if required_radius > max(end_radii) + 0.1:
        return None
    return side


def _pattern_hole_cutters(
    cq: Any,
    feature: dict[str, Any],
    positions: Sequence[tuple[float, float]],
    scale: float,
    length_mm: float,
    side: str,
) -> list[Any]:
    diameter = float(feature.get("diameter") or 0.0) * scale
    if not math.isfinite(diameter) or diameter <= 0:
        raise ValueError("Hole pattern needs a positive diameter.")
    is_through = _pattern_is_through(feature)
    depth_value = feature.get("depth")
    if is_through:
        depth_mm = length_mm
        z_start = -1.0
        cut_height = length_mm + 2.0
    else:
        if depth_value is None:
            raise ValueError("Blind hole pattern needs a depth.")
        raw_depth = float(depth_value) * scale
        if not math.isfinite(raw_depth) or raw_depth <= 0:
            raise ValueError("Blind hole pattern depth must be positive.")
        depth_mm = min(length_mm, raw_depth)
        if not math.isfinite(depth_mm) or depth_mm <= 0:
            raise ValueError("Blind hole pattern depth must be positive.")
        z_start = -1.0 if side == "bottom" else length_mm - depth_mm
        cut_height = depth_mm + 1.0

    shape = str(feature.get("shape") or feature.get("hole_shape") or "round").strip().lower()
    cutters: list[Any] = []
    for x, y in positions:
        x_mm, y_mm = x * scale, y * scale
        base = cq.Workplane("XY").workplane(offset=z_start).center(x_mm, y_mm)
        if shape in {"round", "counterbore", "countersink"}:
            cutter = base.circle(diameter / 2.0).extrude(cut_height)
        elif shape in {"tapped", "thread", "threaded"}:
            maj_mm = float(feature.get("major_diameter") or feature.get("diameter") or 0.0) * scale
            raw_pitch = feature.get("pitch")
            pitch_mm = float(raw_pitch) * (scale if str(feature.get("pitch_unit", "mm")).lower() == "in" else 1.0) if raw_pitch else lookup_iso_coarse_pitch(maj_mm)
            tgeom = compute_iso68_thread_geometry(maj_mm, pitch_mm)
            minor_mm = float(feature.get("tap_drill_diameter") or 0.0) * scale or tgeom["internal_minor_diameter_mm"]
            cutter = base.circle(minor_mm / 2.0).extrude(cut_height)
        elif shape == "square":
            cutter = base.rect(diameter, diameter).extrude(cut_height)
        elif shape == "slot":
            slot_length = feature.get("slot_length", feature.get("slot_len"))
            slot_length_mm = float(slot_length or 0.0) * scale
            if not math.isfinite(slot_length_mm) or slot_length_mm < diameter:
                raise ValueError("Slot pattern length must be at least its width.")
            angle = float(feature.get("angle") or 0.0)
            if not math.isfinite(angle):
                raise ValueError("Slot pattern angle must be finite.")
            cutter = base.slot2D(slot_length_mm, diameter, angle).extrude(cut_height)
        else:
            raise ValueError(f"Unsupported hole-pattern shape: {shape}.")
        cutters.append(cutter)

        if shape in {"tapped", "thread", "threaded"}:
            maj_mm = float(feature.get("major_diameter") or feature.get("diameter") or 0.0) * scale
            raw_pitch = feature.get("pitch")
            pitch_mm = float(raw_pitch) * (scale if str(feature.get("pitch_unit", "mm")).lower() == "in" else 1.0) if raw_pitch else lookup_iso_coarse_pitch(maj_mm)
            tgeom = compute_iso68_thread_geometry(maj_mm, pitch_mm)
            minor_mm = float(feature.get("tap_drill_diameter") or 0.0) * scale or tgeom["internal_minor_diameter_mm"]
            sink_r_top = maj_mm / 2.0 + 0.15 * pitch_mm
            sink_depth = min(depth_mm * 0.35, max(0.2, (sink_r_top - minor_mm / 2.0) / math.tan(math.radians(60.0))))
            if sink_depth > 1e-3:
                if side == "bottom":
                    cutters.append(cq.Workplane("XY").add(cq.Solid.makeCone(minor_mm / 2.0, sink_r_top, sink_depth, cq.Vector(x_mm, y_mm, sink_depth), cq.Vector(0, 0, -1))))
                else:
                    cutters.append(cq.Workplane("XY").add(cq.Solid.makeCone(minor_mm / 2.0, sink_r_top, sink_depth, cq.Vector(x_mm, y_mm, length_mm - sink_depth), cq.Vector(0, 0, 1))))
            if not is_through:
                tip_h = (minor_mm / 2.0) / math.tan(math.radians(59.0))
                if side != "bottom" and (length_mm - depth_mm - tip_h) > 0.4:
                    cutters.append(cq.Workplane("XY").add(cq.Solid.makeCone(minor_mm / 2.0, 0.02, tip_h, cq.Vector(x_mm, y_mm, length_mm - depth_mm), cq.Vector(0, 0, -1))))
        elif shape == "counterbore":
            cb_diameter = float(feature.get("counterbore_diameter", feature.get("cb_diameter")) or 0.0) * scale
            cb_depth = float(feature.get("counterbore_depth", feature.get("cb_depth")) or 0.0) * scale
            if not math.isfinite(cb_diameter) or not math.isfinite(cb_depth) or cb_diameter <= diameter or cb_depth <= 0:
                raise ValueError("Counterbore pattern needs a larger counterbore diameter and positive depth.")
            cb_depth = min(depth_mm, cb_depth)
            cb_start = -1.0 if side == "bottom" else length_mm - cb_depth
            cutters.append(
                cq.Workplane("XY").workplane(offset=cb_start).center(x_mm, y_mm)
                .circle(cb_diameter / 2.0).extrude(cb_depth + 1.0)
            )
        elif shape == "countersink":
            sink_diameter = float(
                feature.get("countersink_diameter", feature.get("outer_diameter")) or 0.0
            ) * scale
            angle = float(feature.get("countersink_angle", feature.get("angle")) or 0.0)
            if not math.isfinite(sink_diameter) or not math.isfinite(angle) or sink_diameter <= diameter or not 0.0 < angle < 180.0:
                raise ValueError("Countersink pattern needs a larger outer diameter and angle between 0 and 180 degrees.")
            sink_depth = ((sink_diameter - diameter) / 2.0) / math.tan(math.radians(angle / 2.0))
            if sink_depth >= depth_mm:
                raise ValueError("Countersink depth does not fit the hole-pattern depth.")
            if side == "bottom":
                point = cq.Vector(x_mm, y_mm, sink_depth)
                direction = cq.Vector(0, 0, -1)
            else:
                point = cq.Vector(x_mm, y_mm, length_mm - sink_depth)
                direction = cq.Vector(0, 0, 1)
            cutters.append(cq.Solid.makeCone(diameter / 2.0, sink_diameter / 2.0, sink_depth, point, direction))
    return cutters


def _apply_hole_pattern_cadquery(
    cq: Any,
    solid: Any,
    feature: dict[str, Any],
    scale: float,
    length_mm: float,
    warnings: list[str],
    *,
    default_side: str,
    default_center: tuple[float, float] = (0.0, 0.0),
) -> tuple[Any, bool]:
    positions = hole_pattern_positions(feature, default_center=default_center)
    if not positions:
        raise ValueError("Hole pattern contains no positions.")
    diameter_mm = float(feature.get("diameter") or 0.0) * scale
    side = _pattern_end_side(solid, feature, positions, diameter_mm, scale, length_mm, default_side)
    if side is None:
        warnings.append("Skipped hole pattern because its holes do not fit either end face.")
        return solid, False
    changed_count = 0
    for x, y in positions:
        before = float(solid.val().Volume())
        hole_cutters = _pattern_hole_cutters(cq, feature, [(x, y)], scale, length_mm, side)
        candidate = solid
        for cutter in hole_cutters:
            candidate = candidate.cut(cutter)
        shape = candidate.val()
        if not shape.isValid():
            raise ValueError("CAD kernel returned an invalid solid after a hole-pattern cut.")
        after = float(shape.Volume())
        if before - after > max(1e-6, before * 1e-10):
            solid = candidate
            changed_count += 1
    if changed_count < len(positions):
        warnings.append(f"Hole pattern cut {changed_count}/{len(positions)} positions; check its layout and face.")
    return solid, changed_count > 0


def _turned_pattern_side(
    solid: Any,
    feature: dict[str, Any],
    positions: Sequence[tuple[float, float]],
    scale: float,
    length_mm: float,
) -> Optional[str]:
    at = str(feature.get("at") or "auto").strip().lower()
    if at in {"bottom", "z0", "lower"}:
        side = "bottom"
    elif at in {"top", "z_top", "upper"}:
        side = "top"
    else:
        side = "auto"
    return _pattern_end_side(
        solid, feature, positions, float(feature.get("diameter") or 0.0) * scale,
        scale, length_mm, side,
    )


def _make_tapped_hole_cutters_cadquery(
    cq: Any,
    feature: dict[str, Any],
    hx_mm: float,
    hy_mm: float,
    scale: float,
    total_z_mm: float,
    *,
    side: str = "top",
) -> list[Any]:
    """Build ISO 68-1 / ASME B1.1 tapped-hole cutters (minor/tap-drill bore + 120° lead-in chamfer + 118° blind drill tip + optional cosmetic rings)."""
    maj_raw = feature.get("major_diameter") if feature.get("major_diameter") is not None else feature.get("diameter")
    if not maj_raw or float(maj_raw) <= 0:
        raise ValueError("Tapped hole requires a positive major_diameter.")
    # If major_diameter_mm is already stored in mm by parser, respect thread_unit; otherwise scale from sheet unit
    t_scale = 1.0 if str(feature.get("thread_unit") or "").lower() == "mm" else scale
    maj_mm = float(maj_raw) * t_scale
    raw_pitch = feature.get("pitch")
    pitch_mm = float(raw_pitch) * t_scale if raw_pitch else lookup_iso_coarse_pitch(maj_mm)
    tgeom = compute_iso68_thread_geometry(maj_mm, pitch_mm)
    minor_override = feature.get("tap_drill_diameter") or feature.get("minor_diameter")
    minor_mm = float(minor_override) * t_scale if minor_override else tgeom["internal_minor_diameter_mm"]

    is_thru = _pattern_is_through(feature) and feature.get("depth") is None
    if bool(feature.get("through")) is True:
        is_thru = True
    elif feature.get("through") is False:
        is_thru = False

    if is_thru:
        depth_mm = total_z_mm
        z_start = -1.0
        cut_h = total_z_mm + 2.0
    else:
        dep_raw = feature.get("depth")
        if dep_raw is None or float(dep_raw) <= 0:
            raise ValueError("Blind tapped hole requires a positive depth.")
        depth_mm = min(total_z_mm, float(dep_raw) * scale)
        z_start = -1.0 if side == "bottom" else (total_z_mm - depth_mm)
        cut_h = depth_mm + 1.0

    tools: list[Any] = [
        cq.Workplane("XY").workplane(offset=z_start).center(hx_mm, hy_mm).circle(minor_mm / 2.0).extrude(cut_h)
    ]

    # 120-degree entry countersink chamfer to major thread diameter
    sink_r_top = maj_mm / 2.0 + 0.12 * pitch_mm
    sink_depth = min(depth_mm * 0.35, max(0.2, (sink_r_top - minor_mm / 2.0) / math.tan(math.radians(60.0))))
    if sink_depth > 1e-3:
        if side == "bottom":
            cone_in = cq.Solid.makeCone(
                minor_mm / 2.0, sink_r_top, sink_depth,
                cq.Vector(hx_mm, hy_mm, sink_depth), cq.Vector(0, 0, -1),
            )
        else:
            cone_in = cq.Solid.makeCone(
                minor_mm / 2.0, sink_r_top, sink_depth,
                cq.Vector(hx_mm, hy_mm, total_z_mm - sink_depth), cq.Vector(0, 0, 1),
            )
        tools.append(cq.Workplane("XY").add(cone_in))

    # 118-degree conical drill-point tip for blind tapped holes
    if not is_thru:
        tip_h = (minor_mm / 2.0) / math.tan(math.radians(59.0))
        if side == "bottom":
            if depth_mm + tip_h < total_z_mm - 0.4:
                tip_cone = cq.Solid.makeCone(
                    minor_mm / 2.0, 0.02, tip_h,
                    cq.Vector(hx_mm, hy_mm, depth_mm), cq.Vector(0, 0, 1),
                )
                tools.append(cq.Workplane("XY").add(tip_cone))
        else:
            if total_z_mm - depth_mm - tip_h > 0.4:
                tip_cone = cq.Solid.makeCone(
                    minor_mm / 2.0, 0.02, tip_h,
                    cq.Vector(hx_mm, hy_mm, total_z_mm - depth_mm), cq.Vector(0, 0, -1),
                )
                tools.append(cq.Workplane("XY").add(tip_cone))

    # Optional cosmetic 60-degree annular V-thread rings (fast, exact cross-section visual)
    if feature.get("cosmetic_rings") and abs(hx_mm) < 1e-6 and abs(hy_mm) < 1e-6:
        r_in = minor_mm / 2.0
        r_maj = maj_mm / 2.0
        half_v = min(pitch_mm * 0.42, (r_maj - r_in) * math.tan(math.radians(30.0)))
        z_lo = (0.0 if side == "bottom" else (total_z_mm - depth_mm)) + pitch_mm
        z_hi = (depth_mm if side == "bottom" else total_z_mm) - pitch_mm
        max_rings = 28
        zc = z_lo
        ring_idx = 0
        while zc <= z_hi and ring_idx < max_rings:
            v_pts = [
                (max(0.05, r_in - 0.05), zc - half_v),
                (r_maj, zc),
                (max(0.05, r_in - 0.05), zc + half_v),
            ]
            tools.append(cq.Workplane("XZ").polyline(v_pts).close().revolve(360, (0, 0, 0), (0, 1, 0)))
            zc += pitch_mm
            ring_idx += 1

    return tools


def _build_revolved_from_segments_cadquery(
    cq: Any,
    segments: Sequence[dict[str, Any]],
    scale: float,
) -> Any:
    """Revolve an exact closed half-profile with analytic line & ``threePointArc`` segments.

    Inspired by DrawTo3D's ``core/builders/revolved.py``: each segment has
    ``kind`` (``"line"`` or ``"arc"``), ``start: [z, r]``, ``end: [z, r]``, and
    optional ``mid: [z, r]`` for exact torus/fillet arc geometry.
    """
    if len(segments) < 3:
        raise ValueError("A revolved profile needs at least three segments.")
    norm_segs: list[dict[str, Any]] = []
    for k, s in enumerate(segments):
        kind = str(s.get("kind") or "line").lower()
        st = (float(s["start"][0]) * scale, float(s["start"][1]) * scale)
        en = (float(s["end"][0]) * scale, float(s["end"][1]) * scale)
        mid_raw = s.get("mid")
        mid = (float(mid_raw[0]) * scale, float(mid_raw[1]) * scale) if mid_raw is not None and len(mid_raw) >= 2 else None
        if min(st[1], en[1]) < -1e-6:
            raise ValueError(f"Profile segment {k + 1} crosses the revolve axis (negative radius).")
        norm_segs.append({"kind": kind, "start": st, "end": en, "mid": mid})

    for k, s in enumerate(norm_segs):
        nxt = norm_segs[(k + 1) % len(norm_segs)]
        if abs(s["end"][0] - nxt["start"][0]) > 1e-3 or abs(s["end"][1] - nxt["start"][1]) > 1e-3:
            raise ValueError(f"Profile is not closed between segment {k + 1} and {k + 2}.")

    # Sketch on XZ: local x = radius r, local y = axial z; revolve 360 deg around global Z (local Y).
    wp = cq.Workplane("XZ").moveTo(norm_segs[0]["start"][1], norm_segs[0]["start"][0])
    for k, s in enumerate(norm_segs):
        end = (s["end"][1], s["end"][0]) if k < len(norm_segs) - 1 else (norm_segs[0]["start"][1], norm_segs[0]["start"][0])
        if s["kind"] == "arc":
            if s["mid"] is None:
                raise ValueError(f"Arc segment {k + 1} is missing its midpoint.")
            wp = wp.threePointArc((s["mid"][1], s["mid"][0]), end)
        else:
            wp = wp.lineTo(*end)
    solid = wp.close().revolve(360, (0, 0, 0), (0, 1, 0))
    val = solid.val()
    if not val.isValid() or float(val.Volume()) <= 1e-6:
        raise ValueError("Analytic revolved solid failed B-Rep validity check.")
    return solid


def _build_turned_revolve_cadquery(
    cq: Any,
    features: Sequence[dict[str, Any]],
    scale: float,
    warnings: list[str],
) -> tuple[Optional[Any], list[dict[str, Any]]]:
    """Generic revolved 3D builder for TURNED & GEAR parts from a 2D half-profile."""
    applied: list[dict[str, Any]] = []

    gear_feat = next((f for f in features if f.get("type") == "spur_gear"), None)
    outer = next((f for f in features if f.get("type") == "outer_cylinder"), None)
    seg_feat = next(
        (f for f in features if f.get("type") in ("revolved_profile", "outer_cylinder") and f.get("profile_segments")),
        None,
    )

    if seg_feat and not gear_feat:
        try:
            solid = _build_revolved_from_segments_cadquery(cq, seg_feat["profile_segments"], scale)
            bb = solid.val().BoundingBox()
            r_out = max(abs(bb.xmin), abs(bb.xmax), abs(bb.ymin), abs(bb.ymax))
            L_mm = float(bb.zlen)
            od_mm = 2.0 * r_out
            od = od_mm / scale
            r_bore = 0.0
            cb_bottom = None
            cb_top = None
            applied.append(seg_feat)
            return solid, applied
        except Exception as exc:
            warnings.append(f"Analytic revolved profile segments fell back to standard builder ({exc}).")

    if gear_feat and not outer:
        mod_val = gear_feat.get("module")
        teeth_val = gear_feat.get("teeth")
        thk_val = gear_feat.get("thickness") if gear_feat.get("thickness") is not None else gear_feat.get("length")
        if not mod_val or float(mod_val) <= 0 or not teeth_val or int(teeth_val) < 6 or not thk_val or float(thk_val) <= 0:
            warnings.append("Missing or invalid module, teeth (>=6), or thickness for spur_gear.")
            return None, applied
        m_mm = float(mod_val) * (1.0 if str(gear_feat.get("module_unit") or "mm").lower() == "mm" else scale)
        z_teeth = int(teeth_val)
        T_mm = float(thk_val) * scale
        pa_deg = float(gear_feat.get("pressure_angle") or 20.0)
        p_shift = float(gear_feat["profile_shift"]) if gear_feat.get("profile_shift") is not None else None
        g_pts = involute_gear_profile_points(m_mm, z_teeth, pressure_angle_deg=pa_deg, profile_shift=p_shift)
        solid = cq.Workplane("XY").polyline(g_pts).close().extrude(T_mm)
        L_mm = T_mm
        if gear_feat.get("hub_diameter") and gear_feat.get("hub_height"):
            hd_mm = float(gear_feat["hub_diameter"]) * scale
            hh_mm = float(gear_feat["hub_height"]) * scale
            if hd_mm > 0 and hh_mm > 0:
                solid = solid.union(cq.Workplane("XY").workplane(offset=T_mm).circle(hd_mm / 2.0).extrude(hh_mm))
                L_mm = T_mm + hh_mm
        r_out = max(math.hypot(px, py) for px, py in g_pts)
        od_mm = 2.0 * r_out
        od = od_mm / scale
        applied.append(gear_feat)

        thru_feats = [f for f in features if f.get("type") == "through_hole" and f.get("diameter")]
        r_bore = 0.0
        bore_d_raw = gear_feat.get("bore_diameter")
        if thru_feats:
            min_thru = min(thru_feats, key=lambda f: float(f["diameter"]))
            d_thru_mm = float(min_thru["diameter"]) * scale
            if 0.0 < d_thru_mm < (m_mm * z_teeth - 2.5 * m_mm):
                r_bore = d_thru_mm / 2.0
                solid = solid.cut(cq.Workplane("XY").workplane(offset=-1.0).circle(r_bore).extrude(L_mm + 2.0))
                applied.append(min_thru)
        elif bore_d_raw and float(bore_d_raw) > 0:
            d_thru_mm = float(bore_d_raw) * scale
            if 0.0 < d_thru_mm < (m_mm * z_teeth - 2.5 * m_mm):
                r_bore = d_thru_mm / 2.0
                solid = solid.cut(cq.Workplane("XY").workplane(offset=-1.0).circle(r_bore).extrude(L_mm + 2.0))
        cb_bottom = None
        cb_top = None
    else:
        if not outer:
            warnings.append("No outer_cylinder feature present; cannot build turned solid.")
            return None, applied

        od = outer.get("diameter")
        L = outer.get("length")
        if not od or float(od) <= 0:
            warnings.append("Missing outer_cylinder diameter; cannot build turned solid.")
            return None, applied
        if not L or float(L) <= 0:
            warnings.append("Missing outer_cylinder length; cannot revolve without axial length.")
            return None, applied

        od_mm = float(od) * scale
        r_out = od_mm / 2.0
        L_mm = float(L) * scale
        applied.append(outer)

        # Determine straight through bore radius (smallest internal through bore)
        thru_feats = [f for f in features if f.get("type") == "through_hole" and f.get("diameter")]
        r_bore = 0.0
        if thru_feats:
            min_thru = min(thru_feats, key=lambda f: float(f["diameter"]))
            d_thru_mm = float(min_thru["diameter"]) * scale
            if 0.0 < d_thru_mm < od_mm - 1e-4:
                r_bore = d_thru_mm / 2.0
                applied.append(min_thru)
            else:
                warnings.append(f"Ignored invalid through_hole diameter {min_thru['diameter']} >= outer diameter {od}.")

        # Collect valid counterbores at bottom (z=0), top (z=L), or both_ends
        cb_bottom: Optional[tuple[float, float]] = None
        cb_top: Optional[tuple[float, float]] = None
        for f in features:
            if f.get("type") != "counterbore":
                continue
            d_cb = f.get("diameter")
            dep_cb = f.get("depth")
            if not d_cb or float(d_cb) <= 0:
                warnings.append("Skipped counterbore with missing diameter.")
                continue
            if dep_cb is None or float(dep_cb) <= 0:
                warnings.append(f"Skipped counterbore Ø{d_cb}: missing depth dimension.")
                continue
            r_cb_mm = (float(d_cb) * scale) / 2.0
            dep_mm = float(dep_cb) * scale
            if r_cb_mm >= r_out - 1e-3:
                warnings.append(f"Counterbore Ø{d_cb} >= outer diameter Ø{od}; skipped.")
                continue
            if r_cb_mm <= r_bore + 1e-3:
                warnings.append(f"Counterbore Ø{d_cb} <= through bore; skipped.")
                continue
            if dep_mm * 2.0 >= L_mm - 1e-3 and str(f.get("at", "")).lower() == "both_ends":
                warnings.append(f"Both-ends counterbore depth {dep_cb} exceeds half length; clipped.")
                dep_mm = max(0.5, L_mm * 0.4)

            at = str(f.get("at") or ("both_ends" if int(f.get("qty", 1)) >= 2 else "top")).lower()
            if at in ("both_ends", "bottom", "z0"):
                cb_bottom = (r_cb_mm, dep_mm)
            if at in ("both_ends", "top", "one_end", "z_top"):
                cb_top = (r_cb_mm, dep_mm)
            applied.append(f)

        # Construct half-profile polygon in XZ plane (local x = radius r >= 0, local y = axial z in [0, L_mm])
        pts: list[tuple[float, float]] = []

        # 1. Inner wall going upward from z=0 to z=L_mm
        if cb_bottom is not None:
            r_cb, d_cb = cb_bottom
            pts.append((r_cb, 0.0))
            pts.append((r_cb, d_cb))
            if r_bore > 0:
                pts.append((r_bore, d_cb))
            else:
                pts.append((0.0, d_cb))
        else:
            pts.append((r_bore, 0.0))

        if cb_top is not None:
            r_cb, d_cb = cb_top
            z_step = L_mm - d_cb
            if cb_bottom is None or z_step > cb_bottom[1] + 1e-4:
                if r_bore > 0:
                    pts.append((r_bore, z_step))
                else:
                    pts.append((0.0, z_step))
                pts.append((r_cb, z_step))
                pts.append((r_cb, L_mm))
            else:
                pts.append((r_cb, L_mm))
        else:
            pts.append((r_bore, L_mm))

        # 2. Outer profile coming downward from z=L_mm to z=0 (supports multi-step OD shoulders cleanly)
        step_feats = [f for f in features if f.get("type") == "step" and f.get("diameter") and f.get("length")]
        valid_steps = sorted(
            [
                (float(s["diameter"]) * scale / 2.0, float(s["length"]) * scale, max(1, int(s.get("qty", 1) or 1)), s)
                for s in step_feats
                if 0.0 < float(s["diameter"]) * scale / 2.0 < r_out and 0.0 < float(s["length"]) * scale < L_mm
            ],
            key=lambda item: item[0],
        )
        center_steps = [step for step in valid_steps if str(step[3].get("at") or "").lower() == "center"]
        center_step_applied = False
        if len(center_steps) == 1 and len(valid_steps) == 1:
            r_step, len_step, _, s_feat = center_steps[0]
            z_low = (L_mm - len_step) / 2.0
            z_high = z_low + len_step
            pts.extend([
                (r_out, L_mm),
                (r_out, z_high),
                (r_step, z_high),
                (r_step, z_low),
                (r_out, z_low),
                (r_out, 0.0),
            ])
            applied.append(s_feat)
            center_step_applied = True
        elif center_steps:
            warnings.append("Centered turned steps were not combined with other shoulder steps; review their placement.")
            valid_steps = [step for step in valid_steps if step not in center_steps]

        if valid_steps and not center_step_applied:
            bottom_steps = [
                step for step in valid_steps
                if step[2] >= 2 or str(step[3].get("at") or "").lower() == "bottom"
            ]
            top_steps = [
                step for step in valid_steps
                if step[2] >= 2 or str(step[3].get("at") or "").lower() != "bottom"
            ]
            bottom_total = sum(step[1] for step in bottom_steps)
            cur_z = L_mm
            for r_step, len_step, _, s_feat in top_steps:
                next_z = max(0.1, cur_z - len_step)
                if next_z < cur_z - 1e-4:
                    pts.append((r_step, cur_z))
                    pts.append((r_step, next_z))
                    cur_z = next_z
                    if s_feat not in applied:
                        applied.append(s_feat)
            has_bottom_profile = bool(bottom_steps and bottom_total < cur_z - 1e-3)
            if has_bottom_profile:
                if cur_z > bottom_total + 1e-4:
                    pts.append((r_out, cur_z))
                pts.append((r_out, bottom_total))
                cur_z = bottom_total
                for r_step, len_step, _, s_feat in reversed(bottom_steps):
                    next_z = max(0.0, cur_z - len_step)
                    pts.append((r_step, cur_z))
                    pts.append((r_step, next_z))
                    cur_z = next_z
                    if s_feat not in applied:
                        applied.append(s_feat)
            elif bottom_steps:
                warnings.append("Turned end steps overlap; only the top-side step profile was applied.")
            if has_bottom_profile:
                if cur_z > 1e-4:
                    pts.append((r_out, cur_z))
            else:
                if cur_z > 1e-4:
                    pts.append((r_out, cur_z))
                pts.append((r_out, 0.0))
        elif not center_step_applied:
            pts.append((r_out, L_mm))
            pts.append((r_out, 0.0))

        # Deduplicate consecutive identical points
        clean_pts: list[tuple[float, float]] = []
        for pt in pts:
            if not clean_pts or math.hypot(pt[0] - clean_pts[-1][0], pt[1] - clean_pts[-1][1]) > 1e-5:
                clean_pts.append(pt)

        solid = cq.Workplane("XZ").polyline(clean_pts).close().revolve(360, (0, 0, 0), (0, 1, 0))

    # Cut repeated axial V-grooves into the turned profile (e.g. multi-rib
    # automotive pulleys). The extractor may mark depth as estimated when the
    # drawing only gives pitch and flank angle.
    for groove in features:
        if groove.get("type") != "groove_pattern":
            continue
        count = int(groove.get("count") or 0)
        pitch = groove.get("pitch")
        depth = groove.get("depth")
        angle = groove.get("angle")
        start = groove.get("axial_start")
        if count < 1 or not pitch or not depth or not angle or start is None:
            warnings.append("Skipped pulley groove pattern with missing count, pitch, depth, angle, or axial start.")
            continue
        depth_mm = float(depth) * scale
        half_width = depth_mm * math.tan(math.radians(float(angle) / 2.0))
        pitch_mm = float(pitch) * scale
        start_mm = float(start) * scale
        if depth_mm <= 0 or half_width <= 0 or half_width >= pitch_mm / 2.0:
            warnings.append("Skipped pulley groove pattern with invalid depth/angle relative to pitch.")
            continue
        applied_grooves = False
        for index in range(count):
            center_z = start_mm + index * pitch_mm
            if center_z - half_width < -1e-3 or center_z + half_width > L_mm + 1e-3:
                warnings.append(f"Skipped pulley groove {index + 1}/{count}: it falls outside the turned-part axial envelope.")
                continue
            cutter_points = [
                (r_out + max(1.0, 0.1 * scale), center_z - half_width),
                (r_out - depth_mm, center_z),
                (r_out + max(1.0, 0.1 * scale), center_z + half_width),
            ]
            try:
                cutter = cq.Workplane("XZ").polyline(cutter_points).close().revolve(360, (0, 0, 0), (0, 1, 0))
                candidate = solid.cut(cutter)
                before_volume = float(solid.val().Volume())
                after_volume = float(candidate.val().Volume())
                if candidate.val().isValid() and after_volume < before_volume - 1e-5:
                    solid = candidate
                    applied_grooves = True
                elif candidate.val().isValid():
                    warnings.append(f"Pulley groove {index + 1}/{count} did not intersect the current outer profile; review groove and shoulder dimensions.")
                else:
                    warnings.append(f"Could not apply pulley groove {index + 1}/{count}: the cut produced invalid geometry.")
            except Exception as exc:
                warnings.append(f"Could not apply pulley groove {index + 1}/{count}: {exc}")
        if applied_grooves:
            applied.append(groove)

    def _turned_checked_cut(current: Any, cutter: Any, label: str) -> tuple[Any, bool]:
        try:
            before_v = float(current.val().Volume())
            cand = current.cut(cutter)
            shp = cand.val()
            if shp.isValid() and float(shp.Volume()) < before_v - 1e-5:
                return cand, True
            warnings.append(f"{label} did not remove material cleanly; check placement and dimensions.")
            return current, False
        except Exception as exc:
            warnings.append(f"{label} failed ({exc}).")
            return current, False

    # Conical frustum tapers on turned OD
    for tap in features:
        if tap.get("type") != "taper":
            continue
        d0_raw, d1_raw, len_raw = tap.get("start_diameter"), tap.get("end_diameter"), tap.get("length")
        if not d0_raw or not d1_raw or not len_raw:
            warnings.append("Skipped taper missing start_diameter, end_diameter, or length.")
            continue
        r0 = float(d0_raw) * scale / 2.0
        r1 = float(d1_raw) * scale / 2.0
        t_len = float(len_raw) * scale
        if min(r0, r1, t_len) <= 0 or t_len > L_mm + 1e-3 or abs(r0 - r1) <= 1e-4:
            warnings.append("Skipped taper with non-positive or out-of-envelope dimensions.")
            continue
        at = str(tap.get("at") or "top").lower()
        if tap.get("z_offset") is not None:
            z0 = float(tap["z_offset"]) * scale
        elif at in {"bottom", "z0"}:
            z0 = 0.0
        else:
            z0 = L_mm - t_len
        z1 = z0 + t_len
        r_far = r_out + max(2.0, 0.2 * scale)
        t_pts = [(r0, z0), (r_far, z0), (r_far, z1), (r1, z1)]
        solid, changed = _turned_checked_cut(
            solid,
            cq.Workplane("XZ").polyline(t_pts).close().revolve(360, (0, 0, 0), (0, 1, 0)),
            "Turned conical taper",
        )
        if changed:
            applied.append(tap)

    # Rectangular circlip / retaining-ring (DIN 471 / DIN 472), O-ring, and DIN 509 relief grooves
    for grv in features:
        if grv.get("type") != "groove":
            continue
        loc = str(grv.get("location") or "outer").strip().lower()
        std_name = str(grv.get("standard") or "").strip()
        w_raw = grv.get("width")
        dep_raw = grv.get("depth")
        gdia_raw = grv.get("groove_diameter")
        ref_dia_mm = float(grv.get("reference_diameter") or 0.0) * scale
        if ref_dia_mm <= 0:
            ref_dia_mm = (2.0 * r_bore) if loc in {"inner", "bore", "id"} else (2.0 * r_out)
        if std_name and (w_raw is None or (dep_raw is None and gdia_raw is None)):
            std_info = lookup_retaining_ring_groove(std_name, ref_dia_mm)
            if std_info:
                w_mm = float(w_raw) * scale if w_raw else float(std_info["width_mm"])
                dep_mm = float(dep_raw) * scale if dep_raw else float(std_info["depth_mm"])
                loc = str(std_info["location"])
            else:
                warnings.append(f"Groove standard {std_name!r} had no table match for Ø{ref_dia_mm:g} mm.")
                continue
        else:
            if not w_raw or float(w_raw) <= 0:
                warnings.append("Skipped groove with missing positive width.")
                continue
            w_mm = float(w_raw) * scale
            if dep_raw is not None and float(dep_raw) > 0:
                dep_mm = float(dep_raw) * scale
            elif gdia_raw is not None and float(gdia_raw) > 0:
                gd_mm = float(gdia_raw) * scale
                dep_mm = abs(gd_mm - ref_dia_mm) / 2.0
            else:
                warnings.append("Skipped groove with missing depth or groove_diameter.")
                continue

        if grv.get("z_center") is not None:
            zc = float(grv["z_center"]) * scale
        elif grv.get("axial_offset") is not None:
            off = float(grv["axial_offset"]) * scale
            at_g = str(grv.get("at") or "top").lower()
            zc = (off + w_mm / 2.0) if at_g in {"bottom", "z0"} else (L_mm - off - w_mm / 2.0)
        else:
            zc = L_mm / 2.0
        z_lo = zc - w_mm / 2.0
        z_hi = zc + w_mm / 2.0
        if z_lo < -1e-3 or z_hi > L_mm + 1e-3:
            warnings.append("Skipped groove outside axial length envelope.")
            continue
        r_ref = ref_dia_mm / 2.0
        if loc in {"inner", "bore", "id"}:
            if r_ref <= 0 or r_ref + dep_mm >= r_out - 0.1:
                warnings.append("Skipped inner bore groove: no bore or depth breaks through outer wall.")
                continue
            g_pts = [(max(0.05, r_ref - 0.2), z_lo), (r_ref + dep_mm, z_lo), (r_ref + dep_mm, z_hi), (max(0.05, r_ref - 0.2), z_hi)]
        else:
            if r_ref - dep_mm <= r_bore + 0.1:
                warnings.append("Skipped outer groove: depth breaks into internal bore.")
                continue
            g_pts = [(r_ref - dep_mm, z_lo), (r_ref + 0.5, z_lo), (r_ref + 0.5, z_hi), (r_ref - dep_mm, z_hi)]
        solid, changed = _turned_checked_cut(
            solid,
            cq.Workplane("XZ").polyline(g_pts).close().revolve(360, (0, 0, 0), (0, 1, 0)),
            "Turned rectangular groove",
        )
        if changed:
            applied.append(grv)

    for pattern in features:
        if pattern.get("type") != "hole_pattern":
            continue
        try:
            positions = hole_pattern_positions(pattern)
            side = _turned_pattern_side(solid, pattern, positions, scale, L_mm)
            if side is None:
                warnings.append("Skipped turned hole pattern because it does not fit either end face.")
                continue
            solid, changed = _apply_hole_pattern_cadquery(
                cq, solid, pattern, scale, L_mm, warnings, default_side=side,
            )
            if changed:
                applied.append(pattern)
        except Exception as exc:
            warnings.append(f"Failed cutting turned hole pattern: {exc}")

    # Internal ISO 68-1 / Unified tapped holes on turned parts (coaxial or end-face offset)
    for th in features:
        if th.get("type") != "tapped_hole":
            continue
        try:
            pos = th.get("position") or [0.0, 0.0]
            hx_mm = float(pos[0]) * scale if len(pos) >= 2 else 0.0
            hy_mm = float(pos[1]) * scale if len(pos) >= 2 else 0.0
            side = "bottom" if str(th.get("at") or "top").lower() in {"bottom", "z0"} else "top"
            cutters = _make_tapped_hole_cutters_cadquery(cq, th, hx_mm, hy_mm, scale, L_mm, side=side)
            changed_any = False
            for tool in cutters:
                solid, did_cut = _turned_checked_cut(solid, tool, f"Tapped hole {th.get('designation') or ''}".strip())
                changed_any = changed_any or did_cut
            if changed_any:
                if abs(hx_mm) < 1e-6 and abs(hy_mm) < 1e-6:
                    maj_r = float(th.get("major_diameter") or th.get("diameter") or 0.0) * (1.0 if str(th.get("thread_unit") or "").lower() == "mm" else scale) / 2.0
                    r_bore = max(r_bore, maj_r * 0.85)
                applied.append(th)
        except Exception as exc:
            warnings.append(f"Skipped turned tapped hole: {exc}")

    # External ISO 68-1 shaft thread (lead-in chamfer + optional cosmetic 60-degree V-thread rings)
    for ext_th in features:
        if ext_th.get("type") != "external_thread":
            continue
        try:
            t_scale = 1.0 if str(ext_th.get("thread_unit") or "").lower() == "mm" else scale
            maj_mm = float(ext_th.get("major_diameter") or ext_th.get("diameter") or 0.0) * t_scale
            raw_p = ext_th.get("pitch")
            pitch_mm = float(raw_p) * t_scale if raw_p else lookup_iso_coarse_pitch(maj_mm)
            t_len_mm = min(L_mm, float(ext_th.get("length") or (L_mm / scale)) * scale)
            if maj_mm <= 0 or t_len_mm <= 0:
                raise ValueError("missing positive major_diameter or length")
            tgeom = compute_iso68_thread_geometry(maj_mm, pitch_mm)
            r_maj = maj_mm / 2.0
            r_root = tgeom["external_minor_diameter_mm"] / 2.0
            lead = tgeom["lead_chamfer_mm"]
            at_e = str(ext_th.get("at") or "top").lower()
            changed_ext = False
            if lead > 0.05 and r_maj - lead > r_bore + 0.1:
                if at_e in {"bottom", "z0"}:
                    c_pts = [(r_maj - lead, -0.05), (r_maj + 0.5, -0.05), (r_maj + 0.5, lead), (r_maj, lead)]
                else:
                    c_pts = [(r_maj, L_mm - lead), (r_maj + 0.5, L_mm - lead), (r_maj + 0.5, L_mm + 0.05), (r_maj - lead, L_mm + 0.05)]
                solid, did_c = _turned_checked_cut(
                    solid,
                    cq.Workplane("XZ").polyline(c_pts).close().revolve(360, (0, 0, 0), (0, 1, 0)),
                    "External thread lead chamfer",
                )
                changed_ext = changed_ext or did_c
            if ext_th.get("cosmetic_rings", True):
                half_v = min(pitch_mm * 0.40, (r_maj - r_root) * math.tan(math.radians(30.0)))
                z_lo = (lead + pitch_mm * 0.6) if at_e in {"bottom", "z0"} else max(0.5, L_mm - t_len_mm + pitch_mm * 0.6)
                z_hi = min(L_mm - 0.5, t_len_mm - pitch_mm * 0.5) if at_e in {"bottom", "z0"} else (L_mm - lead - pitch_mm * 0.6)
                zc = z_lo
                rings = 0
                while zc <= z_hi and rings < 32:
                    v_pts = [(r_root, zc), (r_maj + 0.25, zc - half_v), (r_maj + 0.25, zc + half_v)]
                    solid, did_r = _turned_checked_cut(
                        solid,
                        cq.Workplane("XZ").polyline(v_pts).close().revolve(360, (0, 0, 0), (0, 1, 0)),
                        "External thread V-groove",
                    )
                    changed_ext = changed_ext or did_r
                    zc += pitch_mm
                    rings += 1
            if changed_ext:
                applied.append(ext_th)
        except Exception as exc:
            warnings.append(f"Skipped external thread: {exc}")

    # DIN 6885-1 / ISO R773 Keyways (internal broached bore keyseat or external Form-A/B shaft keyway)
    for kw in features:
        if kw.get("type") != "keyway":
            continue
        try:
            loc = str(kw.get("location") or ("bore" if r_bore > 0 else "shaft")).strip().lower()
            w_raw = kw.get("width")
            dep_raw = kw.get("depth")
            ref_r = r_bore if loc in {"bore", "hub", "inner"} else (float(kw.get("reference_diameter") or 0.0) * scale / 2.0 or r_out)
            if (w_raw is None or dep_raw is None) and ref_r > 0:
                din = lookup_din6885_keyway(2.0 * ref_r)
                if din:
                    w_mm = float(w_raw) * scale if w_raw else float(din["width_mm"])
                    dep_mm = float(dep_raw) * scale if dep_raw else float(din["hub_depth_t2_mm"] if loc in {"bore", "hub", "inner"} else din["shaft_depth_t1_mm"])
                else:
                    raise ValueError("missing width/depth and diameter outside DIN 6885 range")
            else:
                w_mm = float(w_raw or 0.0) * scale
                dep_mm = float(dep_raw or 0.0) * scale
            if w_mm <= 0 or dep_mm <= 0:
                raise ValueError("keyway width and depth must be positive")
            ang_deg = float(kw.get("angle") or 90.0)
            if loc in {"bore", "hub", "inner"}:
                if ref_r <= 0 or ref_r + dep_mm >= r_out - 0.15:
                    raise ValueError("bore keyseat requires a valid bore and wall margin")
                z0 = float(kw.get("axial_offset") or 0.0) * scale
                k_len = min(L_mm - z0, float(kw["length"]) * scale) if kw.get("length") else (L_mm + 2.0)
                z_start = -1.0 if not kw.get("length") else z0
                y_bot = max(0.0, ref_r * 0.5)
                y_top = ref_r + dep_mm
                box_h = y_top - y_bot
                cutter = (
                    cq.Workplane("XY")
                    .workplane(offset=z_start)
                    .transformed(rotate=cq.Vector(0, 0, ang_deg - 90.0))
                    .center(0.0, y_bot + box_h / 2.0)
                    .box(w_mm, box_h, k_len, centered=(True, True, False))
                )
            else:
                k_len = min(L_mm, float(kw.get("length") or (L_mm * 0.6 / scale)) * scale)
                z0 = float(kw.get("axial_offset") or ((L_mm - k_len) / (2.0 * scale))) * scale
                form = str(kw.get("form") or "A").strip().upper()
                if form == "A" and k_len > w_mm:
                    # End-milled rounded Form-A shaft keyway along Z on top (+Y) of shaft
                    cutter = (
                        cq.Workplane("XZ")
                        .workplane(offset=-(ref_r - dep_mm))
                        .center(0.0, z0 + k_len / 2.0)
                        .slot2D(k_len, w_mm, 90.0)
                        .extrude(-(dep_mm + 2.0))
                    )
                else:
                    cutter = (
                        cq.Workplane("XY")
                        .workplane(offset=z0)
                        .center(0.0, ref_r - dep_mm / 2.0 + 1.0)
                        .box(w_mm, dep_mm + 2.0, k_len, centered=(True, True, False))
                    )
            solid, changed = _turned_checked_cut(solid, cutter, "Keyway")
            if changed:
                applied.append(kw)
        except Exception as exc:
            warnings.append(f"Skipped turned keyway: {exc}")

    # Internal hex Allen/broach socket (`hex_socket`)
    for hx_f in features:
        if hx_f.get("type") != "hex_socket":
            continue
        try:
            af_mm = float(hx_f.get("across_flats") or 0.0) * scale
            dep_mm = min(L_mm, float(hx_f.get("depth") or 0.0) * scale)
            if af_mm <= 0 or dep_mm <= 0:
                raise ValueError("across_flats and depth must be positive")
            circum_d = af_mm / math.cos(math.radians(30.0))
            if circum_d / 2.0 >= r_out - 0.1:
                raise ValueError("hex socket exceeds outer diameter")
            at_h = str(hx_f.get("at") or "top").lower()
            z_start = -0.5 if at_h in {"bottom", "z0"} else (L_mm - dep_mm)
            cutter = cq.Workplane("XY").workplane(offset=z_start).polygon(6, circum_d).extrude(dep_mm + 0.5)
            solid, changed = _turned_checked_cut(solid, cutter, "Hex socket")
            if changed:
                applied.append(hx_f)
        except Exception as exc:
            warnings.append(f"Skipped hex socket: {exc}")

    # External opposing parallel wrench flats (`wrench_flats`)
    for wf in features:
        if wf.get("type") != "wrench_flats":
            continue
        try:
            af_mm = float(wf.get("across_flats") or 0.0) * scale
            dep_mm = min(L_mm, float(wf.get("depth") or 0.0) * scale)
            if af_mm <= 0 or dep_mm <= 0 or af_mm >= 2.0 * r_out:
                raise ValueError("across_flats must be positive and smaller than outer diameter")
            at_w = str(wf.get("at") or "top").lower()
            z_start = 0.0 if at_w in {"bottom", "z0"} else ((L_mm - dep_mm) / 2.0 if at_w == "center" else (L_mm - dep_mm))
            cut_w = 2.0 * r_out + 4.0
            half_af = af_mm / 2.0
            changed_wf = False
            for sign in (-1.0, 1.0):
                cutter = (
                    cq.Workplane("XY")
                    .workplane(offset=z_start - 0.2)
                    .center(0.0, sign * (half_af + cut_w / 2.0))
                    .box(cut_w, cut_w, dep_mm + 0.4, centered=(True, True, False))
                )
                solid, did_wf = _turned_checked_cut(solid, cutter, "Wrench flat")
                changed_wf = changed_wf or did_wf
            if changed_wf:
                applied.append(wf)
        except Exception as exc:
            warnings.append(f"Skipped wrench flats: {exc}")

    # Radial cross-drilled holes perpendicular to rotational Z axis (`cross_hole`)
    for xh in features:
        if xh.get("type") != "cross_hole":
            continue
        try:
            d_mm = float(xh.get("diameter") or 0.0) * scale
            if d_mm <= 0 or d_mm >= L_mm:
                raise ValueError("cross_hole diameter must be positive and smaller than part length")
            z_pos = float(xh["z_offset"]) * scale if xh.get("z_offset") is not None else (L_mm / 2.0)
            ang = math.radians(float(xh.get("angle") or 0.0))
            dx, dy = math.cos(ang), math.sin(ang)
            is_thru = _pattern_is_through(xh)
            if is_thru or xh.get("depth") is None:
                start_r = -(r_out + 2.0)
                cut_len = 2.0 * r_out + 4.0
            else:
                dep_mm = float(xh["depth"]) * scale
                start_r = r_out - dep_mm
                cut_len = dep_mm + 2.0
            cyl = cq.Solid.makeCylinder(
                d_mm / 2.0,
                cut_len,
                cq.Vector(start_r * dx, start_r * dy, z_pos),
                cq.Vector(dx, dy, 0.0),
            )
            solid, changed = _turned_checked_cut(solid, cq.Workplane("XY").add(cyl), "Radial cross hole")
            if changed:
                applied.append(xh)
        except Exception as exc:
            warnings.append(f"Skipped radial cross hole: {exc}")

    # Apply chamfers & fillets LAST!
    min_wall = min(r_out - r_bore, r_out - (cb_bottom[0] if cb_bottom else 0.0), r_out - (cb_top[0] if cb_top else 0.0))
    for ch in features:
        if ch.get("type") != "chamfer":
            continue
        sz = ch.get("size")
        if not sz or float(sz) <= 0:
            continue
        sz_mm = float(sz) * scale
        ch_ang = float(ch.get("angle") or 45.0)
        if not (5.0 <= ch_ang <= 85.0):
            ch_ang = 45.0
        sz_axial_mm = sz_mm * math.tan(math.radians(ch_ang)) if abs(ch_ang - 45.0) > 0.5 else sz_mm
        qty = int(ch.get("qty", 1) or 1)
        if sz_mm >= min_wall * 0.85:
            warnings.append(f"Chamfer {sz:g} too large for remaining wall thickness; skipped.")
            continue
        # Select outer perimeter edges on top and/or bottom end faces without replacing solid on stack
        applied_ch = False
        at = str(ch.get("at") or ("both_ends" if qty >= 2 else "top")).lower()
        both = at == "both_ends" or qty >= 2
        try:
            outer_edges = [
                e for e in solid.edges().vals()
                if abs(e.BoundingBox().zlen) < 1e-3
                and abs(max(abs(e.BoundingBox().xmin), abs(e.BoundingBox().xmax)) - r_out) < 0.25
                and (
                    both
                    or (at == "bottom" and e.Center().z <= 1e-2)
                    or (at != "bottom" and e.Center().z >= L_mm - 1e-2)
                )
            ]
            if outer_edges:
                if abs(ch_ang - 45.0) <= 0.5:
                    solid = solid.newObject(outer_edges).chamfer(sz_mm)
                else:
                    solid = solid.newObject(outer_edges).chamfer(sz_mm, sz_axial_mm)
                applied_ch = True
        except Exception as exc:
            # Fallback for non-45° or seam-edge OCCT failure: revolve exact corner triangle cutter in XZ
            ends_to_cut = []
            if both or at == "bottom":
                ends_to_cut.append("bottom")
            if both or at != "bottom":
                ends_to_cut.append("top")
            for end_name in ends_to_cut:
                if end_name == "bottom":
                    tri = [(r_out - sz_mm, -0.05), (r_out + 0.5, -0.05), (r_out + 0.5, sz_axial_mm), (r_out, sz_axial_mm)]
                else:
                    tri = [(r_out, L_mm - sz_axial_mm), (r_out + 0.5, L_mm - sz_axial_mm), (r_out + 0.5, L_mm + 0.05), (r_out - sz_mm, L_mm + 0.05)]
                solid, did_tri = _turned_checked_cut(
                    solid,
                    cq.Workplane("XZ").polyline(tri).close().revolve(360, (0, 0, 0), (0, 1, 0)),
                    f"Chamfer {sz:g}x{ch_ang:g}°",
                )
                applied_ch = applied_ch or did_tri
            if not applied_ch:
                warnings.append(f"Could not apply chamfer {sz:g} ({exc}).")
        if applied_ch:
            applied.append(ch)

    for fl in features:
        if fl.get("type") != "fillet":
            continue
        rad = fl.get("radius")
        if not rad or float(rad) <= 0:
            continue
        rad_mm = float(rad) * scale
        if rad_mm >= min_wall * 0.75:
            warnings.append(f"Fillet R{rad:g} exceeds safe wall margin; skipped.")
            continue
        try:
            qty = int(fl.get("qty", 1) or 1)
            outer_edges = [
                e for e in solid.edges().vals()
                if abs(e.BoundingBox().zlen) < 1e-3
                and abs(max(abs(e.BoundingBox().xmin), abs(e.BoundingBox().xmax)) - r_out) < 0.25
                and (qty >= 2 or e.Center().z >= L_mm - 1e-2)
            ]
            if outer_edges:
                solid = cq.Workplane("XY").add(solid.val()).newObject(outer_edges).fillet(rad_mm)
                applied.append(fl)
        except Exception as exc:
            warnings.append(f"Could not apply fillet R{rad:g} ({exc}).")

    return solid, applied


def _build_prismatic_extrude_cadquery(
    cq: Any,
    features: Sequence[dict[str, Any]],
    scale: float,
    warnings: list[str],
) -> tuple[Optional[Any], list[dict[str, Any]]]:
    """Generic extrude + cut + corner finish builder for PRISMATIC parts."""
    applied: list[dict[str, Any]] = []
    block = next((f for f in features if f.get("type") == "base_block"), None)
    if not block:
        warnings.append("No base_block feature present; cannot build prismatic solid.")
        return None, applied

    L, W, T = block.get("length"), block.get("width"), block.get("thickness")
    if not L or float(L) <= 0 or not W or float(W) <= 0:
        warnings.append("Missing overall length/width for base_block; cannot build prismatic solid.")
        return None, applied
    if not T or float(T) <= 0:
        warnings.append("Missing thickness dimension for base_block; cannot extrude without height.")
        return None, applied

    L_mm, W_mm, T_mm = float(L) * scale, float(W) * scale, float(T) * scale
    outline = block.get("outline")
    front_profile = block.get("front_profile")
    side_profile = block.get("side_profile")
    has_front = isinstance(front_profile, (list, tuple)) and len(front_profile) >= 3
    has_top = isinstance(outline, (list, tuple)) and len(outline) >= 3
    has_side = isinstance(side_profile, (list, tuple)) and len(side_profile) >= 3

    if has_front or has_top or has_side:
        try:
            prisms: list[Any] = []
            top_outline_clean: list[tuple[float, float]] = []
            if has_front:
                fpts_raw = [(float(p[0]) * scale, float(p[1]) * scale) for p in front_profile if isinstance(p, (list, tuple)) and len(p) >= 2]
                fpts = clean_polygon_points(fpts_raw, min_area=1e-4, ccw=True)
                if len(fpts) < 3 or any(not math.isfinite(v) for p in fpts for v in p):
                    raise ValueError("front profile contains invalid points")
                if min(x for x, _ in fpts) < -0.5 or max(x for x, _ in fpts) > L_mm * 1.08 or min(y for _, y in fpts) < -0.5 or max(y for _, y in fpts) > T_mm * 1.08:
                    raise ValueError("front profile exceeds the confirmed base dimensions")
                prisms.append(cq.Workplane("XZ").polyline(fpts).close().extrude(-W_mm))
            if has_top:
                tpts_raw = [(float(p[0]) * scale, float(p[1]) * scale) for p in outline if isinstance(p, (list, tuple)) and len(p) >= 2]
                tpts = clean_polygon_points(tpts_raw, min_area=1e-4, ccw=True)
                if len(tpts) < 3 or any(not math.isfinite(v) for p in tpts for v in p):
                    raise ValueError("top outline contains invalid points")
                if min(x for x, _ in tpts) < -0.5 or max(x for x, _ in tpts) > L_mm * 1.08 or min(y for _, y in tpts) < -0.5 or max(y for _, y in tpts) > W_mm * 1.08:
                    raise ValueError("top outline exceeds the confirmed base dimensions")
                top_outline_clean = tpts
                prisms.append(cq.Workplane("XY").polyline(tpts).close().extrude(T_mm))
            if has_side:
                spts_raw = [(float(p[0]) * scale, float(p[1]) * scale) for p in side_profile if isinstance(p, (list, tuple)) and len(p) >= 2]
                spts = clean_polygon_points(spts_raw, min_area=1e-4, ccw=True)
                if len(spts) < 3 or any(not math.isfinite(v) for p in spts for v in p):
                    raise ValueError("side profile contains invalid points")
                if min(x for x, _ in spts) < -0.5 or max(x for x, _ in spts) > W_mm * 1.08 or min(y for _, y in spts) < -0.5 or max(y for _, y in spts) > T_mm * 1.08:
                    raise ValueError("side profile exceeds the confirmed base dimensions")
                prisms.append(cq.Workplane("YZ").polyline(spts).close().extrude(L_mm))

            csg_solid = prisms[0]
            for extra_prism in prisms[1:]:
                csg_solid = csg_solid.intersect(extra_prism)
            csg_val = csg_solid.val()
            if not csg_val.isValid() or float(csg_val.Volume()) <= 1e-4:
                raise ValueError("CSG intersection yielded an empty or invalid B-Rep solid")
            csg_bb = csg_val.BoundingBox()
            if csg_bb.xlen < 0.85 * L_mm or csg_bb.ylen < 0.85 * W_mm or csg_bb.zlen < 0.85 * T_mm:
                raise ValueError("CSG intersection shrank envelope below confirmed drawing dimensions")
            solid = csg_solid
            applied.append(block)
            if top_outline_clean:
                _hole_checks: list[dict[str, Any]] = []
                for hf in features:
                    ht = str(hf.get("type") or "").lower()
                    if ht == "hole_pattern":
                        hdia = float(hf.get("major_diameter") or hf.get("diameter") or 0.0) * scale
                        for hx_u, hy_u in hole_pattern_positions(hf, default_center=(float(L) / 2.0, float(W) / 2.0)):
                            _hole_checks.append({"position": (hx_u * scale, hy_u * scale), "radius": hdia / 2.0, "label": "hole_pattern"})
                    elif ht in {"hole", "through_hole", "blind_hole", "tapped_hole", "counterbore", "countersink"} and isinstance(hf.get("position"), (list, tuple)) and len(hf["position"]) >= 2:
                        hdia = float(hf.get("major_diameter") or hf.get("diameter") or 0.0) * scale
                        _hole_checks.append({"position": (float(hf["position"][0]) * scale, float(hf["position"][1]) * scale), "radius": hdia / 2.0, "label": ht})
                for diag in validate_hole_positions_in_profile(top_outline_clean, _hole_checks):
                    warnings.append(f"2D geometry check: {diag['message']}")
        except Exception as exc:
            warnings.append(f"Orthographic profile intersection was unusable ({exc}); used a rectangular base instead.")
            solid = cq.Workplane("XY").box(L_mm, W_mm, T_mm, centered=(False, False, False))
            applied.append(block)
    else:
        solid = cq.Workplane("XY").box(L_mm, W_mm, T_mm, centered=(False, False, False))
        applied.append(block)

    def checked_boolean(current: Any, tool: Any, operation: str, label: str) -> tuple[Any, bool]:
        """Keep only valid booleans that make the expected volume change."""
        try:
            before_shape = current.val()
            before_volume = float(before_shape.Volume())
            candidate = current.union(tool) if operation == "add" else current.cut(tool)
            result_shape = candidate.val()
            if not result_shape.isValid() or float(result_shape.Volume()) <= 1e-8:
                warnings.append(f"{label}: boolean produced an invalid or empty solid; operation skipped.")
                return current, False
            after_volume = float(result_shape.Volume())
            if operation == "cut" and after_volume >= before_volume - 1e-6:
                warnings.append(f"{label}: cut removed no material; check feature position and dimensions.")
                return current, False
            if operation == "add" and after_volume <= before_volume + 1e-6:
                warnings.append(f"{label}: addition added no volume; check feature position and dimensions.")
                return current, False
            return candidate, True
        except Exception as exc:
            warnings.append(f"{label}: boolean failed and was skipped ({exc}).")
            return current, False

    # Parametric additive stages: preserve the reference workflow's
    # base -> additions -> cuts -> edge finishing order.
    for f in features:
        ftype = str(f.get("type") or "").lower()
        if ftype not in {"boss", "extrude_circle", "extrude_rect", "extrude_polygon", "rib", "step_add"}:
            continue
        try:
            pos = f.get("position") or [0.0, 0.0]
            if not isinstance(pos, (list, tuple)) or len(pos) < 2:
                raise ValueError("missing XY position")
            cx, cy = float(pos[0]) * scale, float(pos[1]) * scale
            height = f.get("height", f.get("depth"))
            if height is None or float(height) <= 0:
                raise ValueError("missing positive height/depth")
            h_mm = float(height) * scale
            z0 = float(f.get("z_offset", T)) * scale
            wp = cq.Workplane("XY").workplane(offset=z0).center(cx, cy)
            if ftype in {"boss", "extrude_circle"}:
                radius = f.get("radius")
                diameter = f.get("diameter")
                r_mm = float(radius) * scale if radius else float(diameter) * scale / 2.0 if diameter else 0.0
                if r_mm <= 0:
                    raise ValueError("missing positive diameter/radius")
                tool = wp.circle(r_mm).extrude(h_mm)
            else:
                points = f.get("profile_points") or f.get("points")
                if points:
                    raw_pts = [(float(p[0]) * scale + cx, float(p[1]) * scale + cy) for p in points if isinstance(p, (list, tuple)) and len(p) >= 2]
                    pts = clean_polygon_points(raw_pts, min_area=1e-4, ccw=True)
                    if len(pts) < 3:
                        raise ValueError("polygon profile needs at least three valid points")
                    tool = cq.Workplane("XY").workplane(offset=z0).polyline(pts).close().extrude(h_mm)
                else:
                    length = f.get("length")
                    width = f.get("width")
                    if not length or not width or float(length) <= 0 or float(width) <= 0:
                        raise ValueError("missing positive rectangle length/width")
                    tool = wp.rect(float(length) * scale, float(width) * scale).extrude(h_mm)
            solid, changed = checked_boolean(solid, tool, "add", f"Addition {ftype}")
            if changed:
                applied.append(f)
        except Exception as exc:
            warnings.append(f"Skipped additive feature {ftype or 'unknown'}: {exc}")

    # Subtract internal holes, counterbores, slots, pockets, steps
    for f in features:
        ftype = f.get("type")
        if ftype == "hole_pattern":
            try:
                solid, changed = _apply_hole_pattern_cadquery(
                    cq, solid, f, scale, T_mm, warnings, default_side="top",
                    default_center=(float(L) / 2.0, float(W) / 2.0),
                )
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting hole pattern: {exc}")
            continue

        if ftype in ("hole", "through_hole"):
            dia = f.get("diameter")
            pos = f.get("position")
            if not dia or float(dia) <= 0:
                warnings.append("Skipped hole with missing diameter.")
                continue
            if not pos or len(pos) < 2:
                warnings.append(f"Skipped hole Ø{dia}: missing XY position coordinates.")
                continue
            hx, hy = float(pos[0]) * scale, float(pos[1]) * scale
            r_h = (float(dia) * scale) / 2.0
            is_thru = bool(f.get("through", True)) or ftype == "through_hole"
            dep = f.get("depth")
            try:
                if is_thru or not dep:
                    cutter = cq.Workplane("XY").workplane(offset=-1.0).center(hx, hy).circle(r_h).extrude(T_mm + 2.0)
                else:
                    d_mm = min(T_mm, float(dep) * scale)
                    cutter = cq.Workplane("XY").workplane(offset=T_mm - d_mm).center(hx, hy).circle(r_h).extrude(d_mm + 1.0)
                solid, changed = checked_boolean(solid, cutter, "cut", f"Hole Ã˜{dia}")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting hole Ø{dia} at {pos}: {exc}")

        elif ftype == "counterbore":
            dia = f.get("diameter")
            dep = f.get("depth")
            pos = f.get("position")
            if not dia or not dep or not pos or len(pos) < 2:
                warnings.append(f"Skipped prismatic counterbore Ø{dia}: missing diameter/depth/position.")
                continue
            hx, hy = float(pos[0]) * scale, float(pos[1]) * scale
            d_mm = min(T_mm, float(dep) * scale)
            try:
                cutter = cq.Workplane("XY").workplane(offset=T_mm - d_mm).center(hx, hy).circle((float(dia) * scale) / 2.0).extrude(d_mm + 1.0)
                solid, changed = checked_boolean(solid, cutter, "cut", "Counterbore")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting counterbore: {exc}")

        elif ftype == "countersink":
            hole_dia = f.get("diameter")
            sink_dia = f.get("outer_diameter")
            angle = f.get("angle")
            pos = f.get("position")
            if not hole_dia or not sink_dia or not angle or not pos or len(pos) < 2:
                warnings.append("Skipped countersink with missing hole/outer diameter, angle, or position.")
                continue
            hole_dia_mm, sink_dia_mm = float(hole_dia) * scale, float(sink_dia) * scale
            included_angle = float(angle)
            if hole_dia_mm <= 0 or sink_dia_mm <= hole_dia_mm or not 0 < included_angle < 180:
                warnings.append("Skipped countersink with invalid diameters or included angle.")
                continue
            sink_depth = ((sink_dia_mm - hole_dia_mm) / 2.0) / math.tan(math.radians(included_angle / 2.0))
            if sink_depth <= 0 or sink_depth >= T_mm:
                warnings.append(f"Skipped countersink: calculated depth {sink_depth:g} mm does not fit plate thickness {T_mm:g} mm.")
                continue
            hx, hy = float(pos[0]) * scale, float(pos[1]) * scale
            try:
                cone = cq.Solid.makeCone(
                    hole_dia_mm / 2.0,
                    sink_dia_mm / 2.0,
                    sink_depth,
                    cq.Vector(hx, hy, T_mm - sink_depth),
                    cq.Vector(0, 0, 1),
                )
                cutter = cq.Workplane("XY").newObject([cone])
                solid, changed = checked_boolean(solid, cutter, "cut", "Countersink")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting countersink: {exc}")

        elif ftype == "slot":
            slen, swid, pos = f.get("length"), f.get("width"), f.get("position")
            if not slen or not swid or not pos or len(pos) < 2:
                warnings.append("Skipped slot missing length/width/position.")
                continue
            sx, sy = float(pos[0]) * scale, float(pos[1]) * scale
            ang = float(f.get("angle", 0.0))
            try:
                cutter = cq.Workplane("XY").workplane(offset=-1.0).center(sx, sy).slot2D(float(slen) * scale, float(swid) * scale, ang).extrude(T_mm + 2.0)
                solid, changed = checked_boolean(solid, cutter, "cut", "Slot")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting slot at {pos}: {exc}")

        elif ftype == "pocket":
            pw, ph, dep, pos = f.get("width"), f.get("length"), f.get("depth"), f.get("position")
            if not pw or not ph or not dep or not pos or len(pos) < 2:
                warnings.append(f"Skipped pocket (depth={dep}): missing explicit width/length/position.")
                continue
            px, py = float(pos[0]) * scale, float(pos[1]) * scale
            d_mm = min(T_mm, float(dep) * scale)
            try:
                cutter = cq.Workplane("XY").workplane(offset=T_mm - d_mm).center(px, py).rect(float(ph) * scale, float(pw) * scale).extrude(d_mm + 1.0)
                solid, changed = checked_boolean(solid, cutter, "cut", "Pocket")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting pocket: {exc}")

        elif ftype == "step":
            sw, sl, dep, pos = f.get("width"), f.get("length"), f.get("depth"), f.get("position")
            if not sw or not sl or not dep or not pos or len(pos) < 2:
                warnings.append("Skipped prismatic step missing width/length/depth/position.")
                continue
            px, py = float(pos[0]) * scale, float(pos[1]) * scale
            d_mm = min(T_mm, float(dep) * scale)
            try:
                cutter = cq.Workplane("XY").workplane(offset=T_mm - d_mm).center(px, py).rect(float(sl) * scale, float(sw) * scale).extrude(d_mm + 1.0)
                solid, changed = checked_boolean(solid, cutter, "cut", "Step")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting step: {exc}")

        elif ftype in ("cut_polygon", "pocket_polygon"):
            points = f.get("profile_points") or f.get("points")
            dep = f.get("depth")
            pos = f.get("position") or [0.0, 0.0]
            if not points or len(points) < 3 or not dep or float(dep) <= 0 or len(pos) < 2:
                warnings.append(f"Skipped {ftype}: missing polygon, depth, or XY position.")
                continue
            try:
                px, py = float(pos[0]) * scale, float(pos[1]) * scale
                raw_pts = [(float(p[0]) * scale + px, float(p[1]) * scale + py) for p in points if isinstance(p, (list, tuple)) and len(p) >= 2]
                pts = clean_polygon_points(raw_pts, min_area=1e-4, ccw=True)
                if len(pts) < 3:
                    raise ValueError("polygon pocket profile needs at least three valid points")
                d_mm = min(T_mm, float(dep) * scale)
                cutter = cq.Workplane("XY").workplane(offset=T_mm - d_mm).polyline(pts).close().extrude(d_mm + 1.0)
                solid, changed = checked_boolean(solid, cutter, "cut", "Polygon pocket")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting polygon pocket: {exc}")

        elif ftype == "tapped_hole":
            pos = f.get("position")
            if not pos or len(pos) < 2:
                warnings.append(f"Skipped tapped hole {f.get('designation') or ''}: missing XY position coordinates.".strip())
                continue
            try:
                hx, hy = float(pos[0]) * scale, float(pos[1]) * scale
                side = "bottom" if str(f.get("at") or "top").lower() in {"bottom", "z0"} else "top"
                cutters = _make_tapped_hole_cutters_cadquery(cq, f, hx, hy, scale, T_mm, side=side)
                changed_th = False
                for tool in cutters:
                    solid, did_th = checked_boolean(solid, tool, "cut", f"Tapped hole {f.get('designation') or ''}".strip())
                    changed_th = changed_th or did_th
                if changed_th:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting tapped hole at {pos}: {exc}")

        elif ftype == "hex_socket":
            pos = f.get("position") or [float(L) / 2.0, float(W) / 2.0]
            af = f.get("across_flats")
            dep = f.get("depth")
            if not af or not dep or len(pos) < 2:
                warnings.append("Skipped prismatic hex_socket missing across_flats, depth, or position.")
                continue
            try:
                hx, hy = float(pos[0]) * scale, float(pos[1]) * scale
                circum_d = (float(af) * scale) / math.cos(math.radians(30.0))
                d_mm = min(T_mm, float(dep) * scale)
                cutter = cq.Workplane("XY").workplane(offset=T_mm - d_mm).center(hx, hy).polygon(6, circum_d).extrude(d_mm + 0.5)
                solid, changed = checked_boolean(solid, cutter, "cut", "Hex socket")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting prismatic hex socket: {exc}")

        elif ftype == "cross_hole":
            dia = f.get("diameter")
            if not dia or float(dia) <= 0:
                warnings.append("Skipped prismatic cross_hole missing diameter.")
                continue
            try:
                axis = str(f.get("axis") or "x").lower()
                d_mm = float(dia) * scale
                z_pos = float(f.get("z_offset") if f.get("z_offset") is not None else (float(T) / 2.0)) * scale
                if axis == "y":
                    x_pos = float(f.get("offset") if f.get("offset") is not None else (float(L) / 2.0)) * scale
                    cut_len = float(f["depth"]) * scale + 1.0 if f.get("depth") else W_mm + 2.0
                    cyl = cq.Solid.makeCylinder(d_mm / 2.0, cut_len, cq.Vector(x_pos, -1.0, z_pos), cq.Vector(0, 1, 0))
                else:
                    y_pos = float(f.get("offset") if f.get("offset") is not None else (float(W) / 2.0)) * scale
                    cut_len = float(f["depth"]) * scale + 1.0 if f.get("depth") else L_mm + 2.0
                    cyl = cq.Solid.makeCylinder(d_mm / 2.0, cut_len, cq.Vector(-1.0, y_pos, z_pos), cq.Vector(1, 0, 0))
                solid, changed = checked_boolean(solid, cq.Workplane("XY").add(cyl), "cut", "Side cross hole")
                if changed:
                    applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting prismatic cross hole: {exc}")

    # Apply chamfers and fillets LAST
    for ch in features:
        if ch.get("type") != "chamfer":
            continue
        sz = ch.get("size")
        if not sz or float(sz) <= 0:
            continue
        sz_mm = float(sz) * scale
        ch_ang = float(ch.get("angle") or 45.0)
        if not (5.0 <= ch_ang <= 85.0):
            ch_ang = 45.0
        sz2_mm = sz_mm * math.tan(math.radians(ch_ang)) if abs(ch_ang - 45.0) > 0.5 else sz_mm
        if max(sz_mm, sz2_mm) >= min(L_mm, W_mm, T_mm) * 0.45:
            warnings.append(f"Chamfer {sz:g} exceeds block margin; skipped.")
            continue
        try:
            if abs(ch_ang - 45.0) <= 0.5:
                solid = solid.edges("|Z").chamfer(sz_mm)
            else:
                solid = solid.edges("|Z").chamfer(sz_mm, sz2_mm)
            applied.append(ch)
        except Exception as exc:
            warnings.append(f"Could not chamfer prismatic corners ({exc}).")

    for fl in features:
        if fl.get("type") != "fillet":
            continue
        rad = fl.get("radius")
        if not rad or float(rad) <= 0:
            continue
        rad_mm = float(rad) * scale
        if rad_mm >= min(L_mm, W_mm) * 0.45:
            warnings.append(f"Fillet R{rad:g} exceeds plate size; skipped.")
            continue
        try:
            solid = solid.edges("|Z").fillet(rad_mm)
            applied.append(fl)
        except Exception as exc:
            warnings.append(f"Could not fillet prismatic corners ({exc}).")

    return solid, applied


def build_solid_from_features(
    feature_spec: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    part_class: Optional[str] = None,
    unit: Optional[str] = None,
    out_dir: str | Path | None = None,
    stem: str = "part_model",
    backend: str | None = None,
) -> dict[str, Any]:
    """Build 3D CAD solid from extracted features using CadQuery (trimesh fallback) and export STEP & STL."""
    if isinstance(feature_spec, dict):
        features = list(feature_spec.get("features") or [])
        p_cls = str(part_class or feature_spec.get("part_class") or "PRISMATIC").upper()
        u_raw = unit or feature_spec.get("unit") or "mm"
        warnings = list(feature_spec.get("build_warnings") or [])
        model_pattern = feature_spec.get("model_pattern")
    else:
        features = list(feature_spec)
        p_cls = str(part_class or "PRISMATIC").upper()
        u_raw = unit or "mm"
        warnings = []
        model_pattern = None

    # Keep the legacy flat list as the CAD input, but expose the deterministic
    # reviewable tree used by the newer guided reconstruction workflow.
    feature_tree = build_feature_tree({
        "part_class": p_cls,
        "unit": u_raw,
        "features": features,
        "part_classification": feature_spec.get("part_classification", {}) if isinstance(feature_spec, dict) else {},
        "value_mode": feature_spec.get("value_mode", "nominal") if isinstance(feature_spec, dict) else "nominal",
    })
    review_questions = build_review_questions(feature_tree)

    scale, norm_u = _unit_scale_to_mm(u_raw)

    selected_backend = str(backend or os.getenv("NANVI_CAD_BACKEND", "auto")).strip().lower()
    if selected_backend in {"build123d", "build123d_first"} and not model_pattern:
        try:
            from .build123d_backend import build123d_solid_from_features
            b3d_result = build123d_solid_from_features(
                {"part_class": p_cls, "unit": u_raw, "features": features, "build_warnings": warnings},
                scale=scale,
                out_dir=out_dir,
                stem=stem,
            )
            b3d_result.update({"feature_tree": feature_tree, "review_questions": review_questions, "unit_source": norm_u, "cad_unit": "mm", "inch_to_mm_factor": scale})
            if b3d_result.get("ok"):
                return b3d_result
            warnings.extend(x for x in b3d_result.get("build_warnings", []) if x not in warnings)
        except ImportError as exc:
            warnings.append(f"build123d backend is unavailable ({exc}); falling back to CadQuery.")
        except Exception as exc:
            warnings.append(f"build123d backend failed ({exc}); falling back to CadQuery.")
    elif selected_backend in {"build123d", "build123d_first"} and model_pattern:
        warnings.append("Registered CAD templates require CadQuery; using CadQuery for this pattern.")

    # Primary backend: CadQuery
    cq_mod = None
    try:
        cq_mod = load_cadquery()
    except ImportError:
        cq_mod = None

    if cq_mod is not None:
        is_rotational = p_cls in {"TURNED", "GEAR"} or any(f.get("type") == "spur_gear" for f in features)
        if is_rotational:
            if model_pattern:
                try:
                    solid = build_pattern_workplane(cq_mod, model_pattern)
                    applied = [
                        *features,
                        {
                            "type": "registered_pattern",
                            "pattern_key": model_pattern.get("key"),
                            "pattern_name": model_pattern.get("name"),
                        },
                    ]
                except Exception as exc:
                    warnings.append(
                        f"Registered CAD pattern {model_pattern.get('key')!r} failed ({exc}); refusing to substitute different geometry."
                    )
                    solid, applied = None, []
            else:
                solid, applied = _build_turned_revolve_cadquery(cq_mod, features, scale, warnings)
        else:
            solid, applied = _build_prismatic_extrude_cadquery(cq_mod, features, scale, warnings)

        if solid is None:
            return {
                "ok": False,
                "backend": "cadquery",
                "part_class": p_cls,
                "unit_source": norm_u,
                "cad_unit": "mm",
                "build_warnings": warnings,
                "features_applied": applied,
                "step_path": None,
                "stl_path": None,
                "feature_tree": feature_tree,
                "review_questions": review_questions,
            }

        shp = solid.val()
        bb = shp.BoundingBox()
        vol = round(float(shp.Volume()), 3)
        try:
            solid_valid = bool(shp.isValid())
        except Exception:
            solid_valid = True
        try:
            solid_count = len(shp.Solids())
        except Exception:
            solid_count = 1
        if not solid_valid:
            warnings.append("CAD kernel returned an invalid B-Rep solid.")
        if solid_count < 1:
            warnings.append("CAD kernel returned no solid bodies.")
        step_path: Optional[Path] = None
        stl_path: Optional[Path] = None
        if out_dir is not None:
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            step_path = out_p / f"{stem}.step"
            stl_path = out_p / f"{stem}.stl"
            cq_mod.exporters.export(solid, str(step_path))
            cq_mod.exporters.export(solid, str(stl_path), tolerance=0.01, angularTolerance=0.1)

        return {
            "ok": True,
            "backend": "cadquery",
            "part_class": p_cls,
            "unit_source": norm_u,
            "cad_unit": "mm",
            "inch_to_mm_factor": scale,
            "volume_mm3": vol,
            "solid_valid": solid_valid,
            "solid_count": solid_count,
            "bounding_box_mm": {
                "xlen": round(float(bb.xlen), 3),
                "ylen": round(float(bb.ylen), 3),
                "zlen": round(float(bb.zlen), 3),
            },
            "features_applied": applied,
            "build_warnings": warnings,
            "step_path": str(step_path) if step_path else None,
            "stl_path": str(stl_path) if stl_path else None,
            "feature_tree": feature_tree,
            "review_questions": review_questions,
        }

    # Optional native build123d fallback when CadQuery/OpenCASCADE isn't present.
    if model_pattern:
        warnings.append("CadQuery is unavailable; registered CAD pattern cannot be built, so no substitute geometry was generated.")
        return {
            "ok": False,
            "backend": "cadquery",
            "part_class": p_cls,
            "unit_source": norm_u,
            "cad_unit": "mm",
            "build_warnings": warnings,
            "features_applied": [],
            "step_path": None,
            "stl_path": None,
            "feature_tree": feature_tree,
            "review_questions": review_questions,
        }

    try:
        from .build123d_backend import build123d_solid_from_features
        b3d_result = build123d_solid_from_features(
            {"part_class": p_cls, "unit": u_raw, "features": features, "build_warnings": warnings},
            scale=scale,
            out_dir=out_dir,
            stem=stem,
        )
        b3d_result.update({"feature_tree": feature_tree, "review_questions": review_questions, "unit_source": norm_u, "cad_unit": "mm", "inch_to_mm_factor": scale})
        if b3d_result.get("ok"):
            return b3d_result
        warnings.extend(x for x in b3d_result.get("build_warnings", []) if x not in warnings)
    except ImportError:
        pass
    except Exception as exc:
        warnings.append(f"build123d backend unavailable ({exc}).")

    # Trimesh fallback (STL only when CadQuery unavailable; STEP requires OCCT)
    try:
        import trimesh  # type: ignore

        mesh = None
        applied_tm: list[dict[str, Any]] = []
        if p_cls == "TURNED":
            outer = next((f for f in features if f.get("type") == "outer_cylinder"), None)
            if outer and outer.get("diameter") and outer.get("length"):
                r = (float(outer["diameter"]) * scale) / 2.0
                h = float(outer["length"]) * scale
                mesh = trimesh.creation.cylinder(radius=r, height=h, sections=64)
                applied_tm.append(outer)
                warnings.append("CadQuery unavailable; used trimesh cylinder fallback (STEP export unavailable without OCCT).")
        else:
            block = next((f for f in features if f.get("type") == "base_block"), None)
            if block and block.get("length") and block.get("width") and block.get("thickness"):
                ext = [float(block["length"]) * scale, float(block["width"]) * scale, float(block["thickness"]) * scale]
                mesh = trimesh.creation.box(extents=ext)
                applied_tm.append(block)
                warnings.append("CadQuery unavailable; used trimesh box fallback (STEP export unavailable without OCCT).")

        if mesh is None:
            warnings.append("Insufficient features for trimesh fallback.")
            return {"ok": False, "backend": "trimesh", "build_warnings": warnings, "features_applied": [], "feature_tree": feature_tree, "review_questions": review_questions}

        stl_path = None
        if out_dir is not None:
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            stl_path = out_p / f"{stem}.stl"
            mesh.export(str(stl_path))
        bb_ext = mesh.extents
        return {
            "ok": True,
            "backend": "trimesh",
            "part_class": p_cls,
            "unit_source": norm_u,
            "cad_unit": "mm",
            "inch_to_mm_factor": scale,
            "volume_mm3": round(float(mesh.volume), 3),
            "bounding_box_mm": {
                "xlen": round(float(bb_ext[0]), 3),
                "ylen": round(float(bb_ext[1]), 3),
                "zlen": round(float(bb_ext[2]), 3),
            },
            "features_applied": applied_tm,
            "build_warnings": warnings,
            "step_path": None,
            "stl_path": str(stl_path) if stl_path else None,
            "feature_tree": feature_tree,
            "review_questions": review_questions,
        }
    except Exception as exc:
        warnings.append(f"No 3D CAD backend available ({exc}).")
        return {"ok": False, "backend": None, "build_warnings": warnings, "features_applied": [], "feature_tree": feature_tree, "review_questions": review_questions}


__all__ = [
    "build_solid_from_features",
]
