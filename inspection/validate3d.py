"""Stage 8 3D CAD validation, weight/density cross-check, 2D re-projection overlay, and GLB export.

Performs automatic verification of built 3D solids:
1. Bounding-box dimensions vs overall dimensions read from the drawing.
2. Solid volume * material density (SAE 1018/1020/1040 steel ~7.85 g/cm3, Aluminum
   7075 ~2.81 g/cm3, Aluminum 6061 ~2.70 g/cm3, Brass ~8.50 g/cm3, Stainless 304 ~7.93 g/cm3, etc.)
   compared against stated drawing weight (e.g. `128 g approx`, `0.341 kg`), flagging
   mismatches > 10%.
3. Orthographic re-projection (front/side/top/section silhouettes & cross-section cuts)
   aligned onto the original drawing view contours to compute a match score (0..1) and
   generate a visual comparison overlay PNG.
4. Any failed check sets `needs_review=True` with clear diagnostic messages.
5. Exports `.glb` mesh from `.stl` via `trimesh` for interactive Three.js preview.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Material densities in g/cm^3 (ordered with specific alloys before generic keywords)
MATERIAL_DENSITIES_G_CM3: tuple[tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"\b(?:7075|7050|7068)\b", re.I), "Aluminum 7075", 2.81),
    (re.compile(r"\b(?:6061|6063|5052|2024|1100)\b", re.I), "Aluminum 6061/Wrought", 2.70),
    (re.compile(r"\b(?:ALUMINUM|ALUMINIUM|AA6061|AL\s*7075|6061-T6)\b", re.I), "Aluminum Alloy", 2.70),
    (re.compile(r"\b(?:316L?|CF8M)\b", re.I), "Stainless Steel 316", 7.98),
    (re.compile(r"\b(?:304L?|18-8|STAINLESS|SS\s*304)\b", re.I), "Stainless Steel 304", 7.93),
    (re.compile(r"\bEN\s*1A\s*PB?\b", re.I), "EN1A Free-Cutting Steel", 7.85),
    (re.compile(r"\b(?:1018|1020|1040|1045|4140|4340|8620|A36|SAE|AISI|CARBON\s*STEEL|HARDWARE\s*STEEL|MILD\s*STEEL|STEEL|FE\b)", re.I), "Carbon/Alloy Steel", 7.85),
    (re.compile(r"\b(?:CAST\s*IRON|DUCTILE\s*IRON|GRAY\s*IRON)\b", re.I), "Cast Iron", 7.20),
    (re.compile(r"\b(?:BRASS|C360\d*)\b", re.I), "Brass", 8.50),
    (re.compile(r"\b(?:BRONZE|PHOSPHOR)\b", re.I), "Bronze", 8.80),
    (re.compile(r"\b(?:COPPER|CU\b|C110)\b", re.I), "Copper", 8.96),
    (re.compile(r"\b(?:TITANIUM|TI-6AL-4V|GRADE\s*5)\b", re.I), "Titanium Ti-6Al-4V", 4.43),
    (re.compile(r"\b(?:DELRIN|ACETAL|POM)\b", re.I), "Acetal (POM)", 1.41),
    (re.compile(r"\b(?:PTFE|TEFLON)\b", re.I), "PTFE", 2.20),
    (re.compile(r"\b(?:NYLON|PA6|POLYAMIDE)\b", re.I), "Nylon (PA6)", 1.14),
    (re.compile(r"\b(?:ABS|POLYCARBONATE|PC\b)\b", re.I), "ABS/Polymer", 1.10),
    (re.compile(r"\b(?:PEEK)\b", re.I), "PEEK", 1.32),
)

_WEIGHT_VAL_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(kg|kgs|kilograms?|g|gm|gms|grams?|grs?|lbs?|pounds?|oz)\b",
    re.IGNORECASE,
)
_WEIGHT_LABEL_VAL_RE = re.compile(
    r"\b(?:WEIGHT|MASS)\s*\(\s*(kg|kgs|kilograms?|g|gm|gms|grams?|grs?|lbs?|pounds?|oz)\s*\)"
    r"\s*[:=]?\s*(\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)


def _weight_value_in_grams(value_text: str, unit_text: str) -> float:
    value = float(value_text.replace(",", "."))
    unit = unit_text.lower()
    if unit.startswith("kg"):
        return round(value * 1000.0, 3)
    if unit.startswith("g") or unit.startswith("gr"):
        return round(value, 3)
    if unit.startswith("lb") or unit.startswith("pound"):
        return round(value * 453.59237, 3)
    if unit == "oz":
        return round(value * 28.3495, 3)
    raise ValueError(f"Unsupported drawing weight unit {unit_text!r}.")


def lookup_material_density(material_text: str | None) -> tuple[Optional[float], Optional[str]]:
    """Return `(density_g_cm3, matched_material_label)` from title-block material text."""
    if not material_text:
        return None, None
    txt = str(material_text).strip()
    for pat, label, dens in MATERIAL_DENSITIES_G_CM3:
        if pat.search(txt):
            return dens, label
    return None, None


def parse_drawing_weight_grams(weight_text: str | None, fallback_texts: Sequence[str] = ()) -> Optional[float]:
    """Parse drawing weight strings with units before or after the value into grams."""
    candidates = [weight_text] + list(fallback_texts)
    for raw in candidates:
        if not raw:
            continue
        raw_text = str(raw)
        m = _WEIGHT_LABEL_VAL_RE.search(raw_text)
        if m:
            return _weight_value_in_grams(m.group(2), m.group(1))
        m = _WEIGHT_VAL_RE.search(raw_text)
        if not m:
            continue
        return _weight_value_in_grams(m.group(1), m.group(2))
    return None


def _expected_bbox_sorted_mm(feature_spec: dict[str, Any]) -> tuple[Optional[list[float]], str]:
    """Compute expected sorted bounding box extents `[max, mid, min]` in mm from Stage 7 features."""
    p_cls = str(feature_spec.get("part_class", "PRISMATIC")).upper()
    feats = list(feature_spec.get("features") or [])
    unit = str(feature_spec.get("unit") or "mm").lower()
    scale = 25.4 if unit in ("in", "inch", "inches") else (10.0 if unit == "cm" else 1.0)

    gear = next((f for f in feats if f.get("type") == "spur_gear"), None)
    if gear and gear.get("module") and gear.get("teeth") and (gear.get("thickness") or gear.get("length")):
        from .mechanical_standards import involute_gear_profile_points

        m_mm = float(gear["module"]) * (1.0 if str(gear.get("module_unit") or "mm").lower() == "mm" else scale)
        z_t = int(gear["teeth"])
        thk = float(gear.get("thickness") or gear["length"]) * scale
        if gear.get("hub_height"):
            thk += float(gear["hub_height"]) * scale
        pts = involute_gear_profile_points(
            m_mm,
            z_t,
            pressure_angle_deg=float(gear.get("pressure_angle") or 20.0),
            profile_shift=float(gear["profile_shift"]) if gear.get("profile_shift") is not None else None,
        )
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return sorted([max(xs) - min(xs), max(ys) - min(ys), thk], reverse=True), "spur_gear"

    if p_cls in ("TURNED", "GEAR"):
        rev = next((f for f in feats if f.get("type") == "revolved_profile"), None)
        if rev and rev.get("outer_diameter") and rev.get("length"):
            d = float(rev["outer_diameter"]) * (1.0 if str(rev.get("unit") or "mm").lower() == "mm" else scale)
            l = float(rev["length"]) * (1.0 if str(rev.get("unit") or "mm").lower() == "mm" else scale)
            return sorted([d, d, l], reverse=True), "revolved_profile"
        outer = next((f for f in feats if f.get("type") == "outer_cylinder"), None)
        if outer and outer.get("diameter") and outer.get("length"):
            d = float(outer["diameter"]) * scale
            l = float(outer["length"]) * scale
            return sorted([d, d, l], reverse=True), "outer_cylinder"
    else:
        blk = next((f for f in feats if f.get("type") == "base_block"), None)
        if blk and blk.get("length") and blk.get("width") and blk.get("thickness"):
            l = float(blk["length"]) * scale
            w = float(blk["width"]) * scale
            t = float(blk["thickness"]) * scale
            return sorted([l, w, t], reverse=True), "base_block"
    return None, "missing_envelope"


def check_bounding_box(
    build_result: dict[str, Any],
    feature_spec: dict[str, Any],
    tol_mm: float = 1.0,
) -> dict[str, Any]:
    """Check whether built 3D bounding box matches overall drawing dimensions."""
    bb = build_result.get("bounding_box_mm")
    expected, src_kind = _expected_bbox_sorted_mm(feature_spec)
    if not bb or not build_result.get("ok"):
        return {
            "check": "bounding_box_match",
            "passed": False,
            "model_bbox_mm": None,
            "expected_bbox_mm": expected,
            "max_delta_mm": None,
            "message": "3D model could not be built; bounding box verification failed.",
        }

    actual_sorted = sorted([float(bb["xlen"]), float(bb["ylen"]), float(bb["zlen"])], reverse=True)
    if expected is None:
        return {
            "check": "bounding_box_match",
            "passed": False,
            "model_bbox_mm": [round(v, 3) for v in actual_sorted],
            "expected_bbox_mm": None,
            "max_delta_mm": None,
            "message": "Drawing overall dimensions incomplete (`missing_envelope`); cannot confirm bounding box.",
        }

    deltas = [abs(a - e) for a, e in zip(actual_sorted, expected)]
    max_d = round(max(deltas), 3)
    # Allow tolerance + 1% relative rounding headroom
    allowed = max(tol_mm, 0.015 * max(expected))
    passed = max_d <= allowed
    return {
        "check": "bounding_box_match",
        "passed": passed,
        "model_bbox_mm": [round(v, 3) for v in actual_sorted],
        "expected_bbox_mm": [round(v, 3) for v in expected],
        "max_delta_mm": max_d,
        "source": src_kind,
        "message": (
            f"Model bbox {tuple(round(v, 2) for v in actual_sorted)} mm matches drawing envelope "
            f"{tuple(round(v, 2) for v in expected)} mm (max delta {max_d:.3f} mm)."
            if passed
            else f"Bounding box mismatch: model {tuple(round(v, 2) for v in actual_sorted)} mm vs drawing {tuple(round(v, 2) for v in expected)} mm (delta {max_d:.2f} mm)."
        ),
    }


def check_material_weight(
    build_result: dict[str, Any],
    layout: dict[str, Any] | None = None,
    *,
    material_override: str | None = None,
    drawing_weight_override: str | float | None = None,
    mismatch_threshold: float = 0.10,
) -> dict[str, Any]:
    """Compute volume * title-block material density and flag >10% weight discrepancy."""
    vol_mm3 = build_result.get("volume_mm3")
    if not vol_mm3 or float(vol_mm3) <= 0:
        return {
            "check": "material_weight_match",
            "passed": False,
            "volume_cm3": None,
            "density_g_cm3": None,
            "material_matched": None,
            "calculated_weight_g": None,
            "drawing_weight_g": None,
            "relative_diff": None,
            "message": "3D volume unavailable; weight validation failed.",
        }

    vol_cm3 = float(vol_mm3) / 1000.0
    md = ((layout or {}).get("title_block") or {}).get("metadata") or {}
    notes_texts = [str(n.get("text", "")) for n in ((layout or {}).get("notes_area") or {}).get("numbered_notes") or []]
    tb_lines = [str(l) for l in ((layout or {}).get("title_block") or {}).get("lines") or []]

    mat_str = material_override or md.get("material")
    dens, mat_label = lookup_material_density(mat_str)
    if dens is None:
        # Try scanning notes/title lines (often "MATERIAL: CARBON STEEL..." lives in notes/tb lines)
        for line_txt in notes_texts + tb_lines:
            dens_try, lbl_try = lookup_material_density(line_txt)
            if dens_try is not None:
                dens, mat_label = dens_try, lbl_try
                break

    if isinstance(drawing_weight_override, (int, float)):
        dwg_weight_g: Optional[float] = float(drawing_weight_override)
    else:
        dwg_weight_g = parse_drawing_weight_grams(
            str(drawing_weight_override) if drawing_weight_override else md.get("weight"),
            fallback_texts=tb_lines + notes_texts,
        )

    calc_weight_g = round(vol_cm3 * dens, 3) if dens is not None else None

    if dens is None or dwg_weight_g is None or dwg_weight_g <= 0:
        missing_parts = []
        if dens is None:
            missing_parts.append(f"material density unrecognized ({mat_str or 'unspecified'})")
        if dwg_weight_g is None:
            missing_parts.append("drawing weight not found in title block")
        return {
            "check": "material_weight_match",
            "passed": None,  # inconclusive/skipped when title block lacks weight or alloy
            "volume_cm3": round(vol_cm3, 3),
            "density_g_cm3": dens,
            "material_matched": mat_label,
            "calculated_weight_g": calc_weight_g,
            "drawing_weight_g": dwg_weight_g,
            "relative_diff": None,
            "message": "Weight cross-check skipped: " + "; ".join(missing_parts) + ".",
        }

    rel_diff = abs(calc_weight_g - dwg_weight_g) / dwg_weight_g  # type: ignore[operator]
    passed = rel_diff <= mismatch_threshold
    return {
        "check": "material_weight_match",
        "passed": passed,
        "volume_cm3": round(vol_cm3, 3),
        "density_g_cm3": dens,
        "material_matched": mat_label,
        "calculated_weight_g": calc_weight_g,
        "drawing_weight_g": round(dwg_weight_g, 3),
        "relative_diff": round(rel_diff, 4),
        "message": (
            f"Weight match: calculated {calc_weight_g:.1f}g ({mat_label} @ {dens} g/cm³) vs drawing "
            f"{dwg_weight_g:.1f}g (diff {rel_diff * 100:.1f}%)."
            if passed
            else f"Weight mismatch {rel_diff * 100:.1f}% (> {mismatch_threshold * 100:.0f}%): calculated "
            f"{calc_weight_g:.1f}g ({mat_label} @ {dens} g/cm³) vs drawing {dwg_weight_g:.1f}g."
        ),
    }


def _view_axes_and_normal(view_type: str, part_class: str) -> tuple[tuple[int, int], tuple[float, float, float], tuple[float, float, float]]:
    """Return `(axes_2d, view_normal_3d, x_axis_3d)` for 3D -> 2D projection."""
    if part_class in ("TURNED", "GEAR"):
        if view_type == "top":
            return (0, 1), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
        return (0, 2), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)
    if view_type == "side":
        return (1, 2), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    if view_type == "front":
        return (0, 2), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)
    return (0, 1), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)


def _project_mesh_edges_2d(
    mesh: Any,
    view_type: str,
    part_class: str,
    *,
    section_cut: bool = False,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Project 3D STL triangles into normalized 2D coordinates."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if len(verts) == 0:
        return np.zeros((10, 10), dtype=np.uint8), None
    axes, _, _ = _view_axes_and_normal(view_type, part_class)
    pts2d = verts[:, list(axes)]
    return pts2d, faces


def _mesh_feature_and_section_segments_2d(
    mesh: Any,
    view_type: str,
    part_class: str,
    *,
    section_cut: bool = False,
) -> Optional[np.ndarray]:
    """Extract 2D projected segments `[N, 2, 2]` from true cross-section cuts and front-facing sharp crease edges."""
    try:
        import trimesh  # type: ignore

        axes, view_dir, _ = _view_axes_and_normal(view_type, part_class)
        ax_u, ax_v = axes
        segs_list: list[np.ndarray] = []

        if section_cut:
            # Slice the 3D mesh right through its centroid along the viewing normal plane!
            center = np.asarray(mesh.bounds.mean(axis=0), dtype=np.float64)
            lines_3d = trimesh.intersections.mesh_plane(mesh, plane_normal=np.asarray(view_dir, dtype=np.float64), plane_origin=center)
            if lines_3d is not None and len(lines_3d) > 0:
                segs_list.append(np.asarray(lines_3d, dtype=np.float64)[:, :, [ax_u, ax_v]])

        # Visible sharp dihedral crease edges (e.g. internal holes, slots, shoulders, bosses, keyways)
        adj_angles = getattr(mesh, "face_adjacency_angles", None)
        adj_edges = getattr(mesh, "face_adjacency_edges", None)
        adj_faces = getattr(mesh, "face_adjacency", None)
        if adj_angles is not None and adj_edges is not None and adj_faces is not None and len(adj_angles) > 0:
            sharp_mask = adj_angles >= math.radians(28.0)
            if np.any(sharp_mask):
                fnorms = np.asarray(mesh.face_normals, dtype=np.float64)
                vdir = np.asarray(view_dir, dtype=np.float64)
                # View camera looks opposite to outward normal (+vdir faces viewer)
                f_pairs = adj_faces[sharp_mask]
                vis_mask = (fnorms[f_pairs[:, 0]] @ vdir >= -0.05) | (fnorms[f_pairs[:, 1]] @ vdir >= -0.05)
                vis_edges = adj_edges[sharp_mask][vis_mask]
                if len(vis_edges) > 0:
                    verts = np.asarray(mesh.vertices, dtype=np.float64)
                    crease_3d = verts[vis_edges]  # [K, 2, 3]
                    segs_list.append(crease_3d[:, :, [ax_u, ax_v]])

        if not segs_list:
            return None
        return np.concatenate(segs_list, axis=0)
    except Exception:
        return None


def _load_occt_shape_from_step(step_path: str | Path) -> Any:
    """Load an OpenCASCADE TopoDS_Shape from a STEP file via CadQuery's fast loader."""
    from .build3d import load_cadquery

    cq = load_cadquery()
    wp = cq.importers.importStep(str(step_path))
    return cq, wp.val().wrapped


def _occt_hlr_segments_2d(
    cq: Any,
    occt_shape: Any,
    view_type: str,
    part_class: str,
    *,
    section_cut: bool = False,
) -> Optional[np.ndarray]:
    """Run exact OpenCASCADE B-Rep Hidden-Line Removal (`HLRBRep_Algo`) and return visible 2D segments `[N, 2, 2]`."""
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
        from OCP.BRepLib import BRepLib
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.GCPnts import GCPnts_UniformDeflection
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
        from OCP.HLRAlgo import HLRAlgo_Projector
        from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        _, view_dir, x_dir = _view_axes_and_normal(view_type, part_class)
        target_shape = occt_shape

        if section_cut:
            # Cut away the front half-space along the central viewing plane so HLR exposes true internal section walls!
            bb = cq.Shape(occt_shape).BoundingBox()
            cx, cy, cz = 0.5 * (bb.xmin + bb.xmax), 0.5 * (bb.ymin + bb.ymax), 0.5 * (bb.zmin + bb.zmax)
            span = max(bb.xlen, bb.ylen, bb.zlen, 10.0) * 2.0
            vx, vy, vz = view_dir
            if abs(vy) > 0.5:
                # Cut front half in Y
                y0 = cy - span if vy < 0 else cy
                y1 = cy if vy < 0 else cy + span
                half_box = BRepPrimAPI_MakeBox(gp_Pnt(cx - span, y0, cz - span), gp_Pnt(cx + span, y1, cz + span)).Shape()
            elif abs(vx) > 0.5:
                x0 = cx - span if vx < 0 else cx
                x1 = cx if vx < 0 else cx + span
                half_box = BRepPrimAPI_MakeBox(gp_Pnt(x0, cy - span, cz - span), gp_Pnt(x1, cy + span, cz + span)).Shape()
            else:
                z0 = cz if vz > 0 else cz - span
                z1 = cz + span if vz > 0 else cz
                half_box = BRepPrimAPI_MakeBox(gp_Pnt(cx - span, cy - span, z0), gp_Pnt(cx + span, cy + span, z1)).Shape()
            cut_op = BRepAlgoAPI_Cut(occt_shape, half_box)
            if cut_op.IsDone() and not cut_op.Shape().IsNull():
                target_shape = cut_op.Shape()
            _ = BRepBuilderAPI_MakeSolid  # keep import clean

        # Note: HLRAlgo_Projector looks along -Z of gp_Ax2 (so Z-dir of gp_Ax2 points toward viewer)
        eye_dir = gp_Dir(-view_dir[0] if view_dir == (0.0, -1.0, 0.0) else view_dir[0], -view_dir[1] if view_dir == (0.0, -1.0, 0.0) else view_dir[1], view_dir[2])
        if view_dir == (0.0, -1.0, 0.0):
            # Front/XZ view: look from -Y toward +Y -> projector Z points toward -Y: (0, -1, 0), X=(1, 0, 0)
            ax2 = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, -1.0, 0.0), gp_Dir(1.0, 0.0, 0.0))
        else:
            ax2 = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), eye_dir, gp_Dir(x_dir[0], x_dir[1], x_dir[2]))

        hlr = HLRBRep_Algo()
        hlr.Add(target_shape)
        hlr.Projector(HLRAlgo_Projector(ax2))
        hlr.Update()
        h2s = HLRBRep_HLRToShape(hlr)

        segs: list[list[list[float]]] = []
        for comp in (h2s.VCompound(), h2s.OutLineVCompound(), h2s.Rg1LineVCompound()):
            if comp is None or comp.IsNull():
                continue
            BRepLib.BuildCurves3d_s(comp)
            exp = TopExp_Explorer(comp, TopAbs_EDGE)
            while exp.More():
                edge = TopoDS.Edge_s(exp.Current())
                exp.Next()
                try:
                    curve = BRepAdaptor_Curve(edge)
                    defl = GCPnts_UniformDeflection(curve, 0.20)
                    nb = defl.NbPoints()
                    if nb < 2:
                        continue
                    pts = [defl.Value(i) for i in range(1, nb + 1)]
                    for i in range(len(pts) - 1):
                        segs.append([[float(pts[i].X()), float(pts[i].Y())], [float(pts[i + 1].X()), float(pts[i + 1].Y())]])
                except Exception:
                    continue
        if not segs:
            return None
        return np.asarray(segs, dtype=np.float64)
    except Exception:
        return None


def _render_projected_mask(
    pts2d: np.ndarray,
    faces: np.ndarray,
    out_w: int,
    out_h: int,
    *,
    rotate_90: bool = False,
    px_per_unit: Optional[float] = None,
    extra_segments_2d: Optional[np.ndarray] = None,
    segments_have_own_frame: bool = False,
) -> np.ndarray:
    """Rasterize 2D projected triangle silhouette & optional HLR / section / crease segments into `(out_h, out_w)` bitmap."""
    p = pts2d[:, [1, 0]] if rotate_90 else pts2d
    u_min, v_min = p.min(axis=0)
    u_max, v_max = p.max(axis=0)

    if px_per_unit is None:
        du = max(1e-6, u_max - u_min)
        dv = max(1e-6, v_max - v_min)
        scale = min((out_w - 2) / du, (out_h - 2) / dv)
        ox = (out_w - du * scale) / 2.0
        oy = (out_h - dv * scale) / 2.0
        px_u = (p[:, 0] - u_min) * scale + ox
        px_v = (v_max - p[:, 1]) * scale + oy
    else:
        # Center the projection, but preserve its physical drawing scale.
        center_u = (u_min + u_max) / 2.0
        center_v = (v_min + v_max) / 2.0
        px_u = (p[:, 0] - center_u) * px_per_unit + out_w / 2.0
        px_v = (center_v - p[:, 1]) * px_per_unit + out_h / 2.0

    px_u = np.clip(np.round(px_u), 0, out_w - 1).astype(np.int32)
    px_v = np.clip(np.round(px_v), 0, out_h - 1).astype(np.int32)
    pts_px = np.stack([px_u, px_v], axis=1)

    fill_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    for tri in faces:
        poly = pts_px[tri].reshape((-1, 1, 2))
        cv2.fillConvexPoly(fill_mask, poly, 255)

    # Extract crisp outline + internal through-hole edges of silhouette
    outline = cv2.Canny(fill_mask, 50, 150)

    if extra_segments_2d is not None and len(extra_segments_2d) > 0:
        seg = extra_segments_2d[:, :, [1, 0]] if rotate_90 else extra_segments_2d
        if segments_have_own_frame:
            su_min, sv_min = seg.reshape(-1, 2).min(axis=0)
            su_max, sv_max = seg.reshape(-1, 2).max(axis=0)
        else:
            su_min, sv_min, su_max, sv_max = u_min, v_min, u_max, v_max

        if px_per_unit is None:
            sdu = max(1e-6, su_max - su_min)
            sdv = max(1e-6, sv_max - sv_min)
            s_scale = min((out_w - 2) / sdu, (out_h - 2) / sdv)
            sox = (out_w - sdu * s_scale) / 2.0
            soy = (out_h - sdv * s_scale) / 2.0
            su = (seg[:, :, 0] - su_min) * s_scale + sox
            sv = (sv_max - seg[:, :, 1]) * s_scale + soy
        else:
            sc_u = 0.5 * (su_min + su_max)
            sc_v = 0.5 * (sv_min + sv_max)
            su = (seg[:, :, 0] - sc_u) * px_per_unit + out_w / 2.0
            sv = (sc_v - seg[:, :, 1]) * px_per_unit + out_h / 2.0

        su_i = np.clip(np.round(su), 0, out_w - 1).astype(np.int32)
        sv_i = np.clip(np.round(sv), 0, out_h - 1).astype(np.int32)
        if segments_have_own_frame:
            hlr_canvas = np.zeros((out_h, out_w), dtype=np.uint8)
            for idx in range(len(su_i)):
                cv2.line(hlr_canvas, (int(su_i[idx, 0]), int(sv_i[idx, 0])), (int(su_i[idx, 1]), int(sv_i[idx, 1])), 255, 1)
            return hlr_canvas
        for idx in range(len(su_i)):
            cv2.line(outline, (int(su_i[idx, 0]), int(sv_i[idx, 0])), (int(su_i[idx, 1]), int(sv_i[idx, 1])), 255, 1)

    return outline


def _view_pixels_per_mm(view: dict[str, Any], drawing_unit: str) -> Optional[float]:
    """Convert calibrated view scale to pixels per model millimetre."""
    scale = view.get("scale") or {}
    if not scale.get("calibrated"):
        return None
    try:
        px_per_unit = float(scale.get("px_per_unit"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(px_per_unit) or px_per_unit <= 0:
        return None

    unit = str(scale.get("unit") or drawing_unit or "mm").strip().lower()
    mm_per_unit = (
        25.4 if unit in ("in", "inch", "inches", '"')
        else 10.0 if unit in ("cm", "centimeter", "centimeters")
        else 1.0
    )
    return px_per_unit / mm_per_unit


def reproject_and_score(
    build_result: dict[str, Any],
    views_result: dict[str, Any],
    gray: np.ndarray | None,
    *,
    part_class: str,
    out_overlay_path: str | Path | None = None,
    xor_pairs_out: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Re-project built 3D STL onto drawing orthographic/section views and score silhouette agreement."""
    stl_p = build_result.get("stl_path")
    if gray is None or gray.size == 0 or not stl_p or not Path(stl_p).is_file():
        return {
            "check": "reprojection_match",
            "passed": None,
            "match_score": None,
            "view_scores": [],
            "overlay_path": None,
            "message": "Re-projection overlay skipped (missing grayscale drawing or STL mesh).",
        }

    try:
        import trimesh  # type: ignore
        mesh = trimesh.load(str(stl_p), force="mesh")
    except Exception as exc:
        return {
            "check": "reprojection_match",
            "passed": False,
            "match_score": 0.0,
            "view_scores": [],
            "overlay_path": None,
            "message": f"Failed loading STL for re-projection ({exc}).",
        }

    H, W = gray.shape[:2]
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    scoreable_view_types = {"front", "side", "top", "section"}
    views = [
        v for v in (views_result.get("views") or [])
        if not v.get("ignore_for_inspection")
        and str(v.get("type") or "front").lower() in scoreable_view_types
    ]
    drawing_unit = str(views_result.get("unit") or "mm")
    view_scores: list[dict[str, Any]] = []

    occt_cq = None
    occt_shape = None
    step_p = build_result.get("step_path")
    if step_p and Path(step_p).is_file():
        try:
            occt_cq, occt_shape = _load_occt_shape_from_step(step_p)
        except Exception:
            occt_cq, occt_shape = None, None

    ink_full = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)

    for v in views:
        vb = v.get("bbox")
        if not vb or len(vb) < 4:
            continue
        vx, vy, vw, vh = [int(x) for x in vb[:4]]
        x0, y0 = max(0, vx), max(0, vy)
        x1, y1 = min(W, vx + vw), min(H, vy + vh)
        crop_ink = ink_full[y0:y1, x0:x1].copy()
        if crop_ink.size == 0:
            continue

        # Mask out text tokens in view crop so we score pure part geometry silhouette
        for d in v.get("dims_in_view") or []:
            tb = d.get("bbox")
            if tb and len(tb) >= 4:
                tx, ty, tw, th = [int(x) for x in tb[:4]]
                lx0 = max(0, tx - x0 - 2)
                ly0 = max(0, ty - y0 - 2)
                lx1 = min(x1 - x0, tx - x0 + tw + 2)
                ly1 = min(y1 - y0, ty - y0 + th + 2)
                if lx1 > lx0 and ly1 > ly0:
                    crop_ink[ly0:ly1, lx0:lx1] = 0

        # Locate dominant drawing geometry bounding box inside view crop
        closed = cv2.morphologyEx(crop_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        ext_cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not ext_cnts:
            continue
        main_c = max(ext_cnts, key=cv2.contourArea)
        gx, gy, gw, gh = cv2.boundingRect(main_c)
        if gw < 16 or gh < 16:
            continue

        vtype = str(v.get("type", "front")).lower()
        is_sec = vtype == "section"
        pts2d, faces = _project_mesh_edges_2d(mesh, vtype, part_class, section_cut=is_sec)
        if faces is None:
            continue

        px_per_mm = _view_pixels_per_mm(v, drawing_unit)
        candidate_masks: list[np.ndarray] = [
            _render_projected_mask(pts2d, faces, gw, gh, rotate_90=False, px_per_unit=px_per_mm),
            _render_projected_mask(pts2d, faces, gw, gh, rotate_90=True, px_per_unit=px_per_mm),
        ]

        # 1. Mesh cross-section slice (`trimesh.intersections.mesh_plane`) & visible sharp dihedral crease edges
        mesh_segs = _mesh_feature_and_section_segments_2d(mesh, vtype, part_class, section_cut=is_sec)
        if mesh_segs is not None and len(mesh_segs) > 0:
            candidate_masks.append(
                _render_projected_mask(pts2d, faces, gw, gh, rotate_90=False, px_per_unit=px_per_mm, extra_segments_2d=mesh_segs)
            )
            candidate_masks.append(
                _render_projected_mask(pts2d, faces, gw, gh, rotate_90=True, px_per_unit=px_per_mm, extra_segments_2d=mesh_segs)
            )

        # 2. Exact OpenCASCADE B-Rep Hidden-Line Removal (`HLRBRep_Algo` + half-space section cut)
        if occt_cq is not None and occt_shape is not None:
            hlr_segs = _occt_hlr_segments_2d(occt_cq, occt_shape, vtype, part_class, section_cut=is_sec)
            if hlr_segs is not None and len(hlr_segs) > 0:
                candidate_masks.append(
                    _render_projected_mask(
                        pts2d, faces, gw, gh, rotate_90=False, px_per_unit=px_per_mm,
                        extra_segments_2d=hlr_segs, segments_have_own_frame=True,
                    )
                )
                candidate_masks.append(
                    _render_projected_mask(
                        pts2d, faces, gw, gh, rotate_90=True, px_per_unit=px_per_mm,
                        extra_segments_2d=hlr_segs, segments_have_own_frame=True,
                    )
                )

        sub_ink = crop_ink[gy : gy + gh, gx : gx + gw]
        tol_px = max(4.0, 0.03 * min(gw, gh))
        # Distance transform from drawing ink edges -> fraction of projected model boundary falling within tol_px
        inv_ink = (sub_ink == 0).astype(np.uint8) * 255
        dt_ink = cv2.distanceTransform(inv_ink, cv2.DIST_L2, 3)

        best_score = 0.0
        best_proj = candidate_masks[0]
        for cand_proj in candidate_masks:
            edge_ys, edge_xs = np.where(cand_proj > 0)
            if len(edge_xs) == 0:
                continue
            dists = dt_ink[edge_ys, edge_xs]
            fwd_hit = float(np.mean(dists <= tol_px))

            # Reverse check: IoU / distance from projected edges to drawing edges
            inv_proj = (cand_proj == 0).astype(np.uint8) * 255
            dt_proj = cv2.distanceTransform(inv_proj, cv2.DIST_L2, 3)
            dwg_ys, dwg_xs = np.where(sub_ink > 0)
            rev_hit = float(np.mean(dt_proj[dwg_ys, dwg_xs] <= tol_px * 1.5)) if len(dwg_xs) > 0 else 0.0
            sc = round(0.6 * fwd_hit + 0.4 * rev_hit, 3)
            if sc > best_score:
                best_score = sc
                best_proj = cand_proj

        # Paint cyan re-projected wireframe cleanly onto drawing view!
        if xor_pairs_out is not None:
            xor_pairs_out.append((v, sub_ink.copy(), best_proj.copy()))
        dil_proj = cv2.dilate(best_proj, np.ones((2, 2), np.uint8))
        roi_vis = vis[y0 + gy : y0 + gy + gh, x0 + gx : x0 + gx + gw]
        roi_vis[dil_proj > 0] = (235, 195, 0)  # bright cyan in BGR
        cv2.putText(
            vis,
            f"3D Match {v.get('label', vtype)}: {best_score * 100:.0f}%",
            (x0 + gx, max(22, y0 + gy - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (200, 120, 0),
            2,
        )
        view_scores.append(
            {
                "view_id": v.get("id"),
                "view_label": v.get("label"),
                "view_type": vtype,
                "score": best_score,
                "calibrated_scale_used": px_per_mm is not None,
                "px_per_mm": round(px_per_mm, 6) if px_per_mm is not None else None,
            }
        )

    if out_overlay_path is not None:
        ov_p = Path(out_overlay_path)
        ov_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ov_p), vis)

    if not view_scores:
        return {
            "check": "reprojection_match",
            "passed": None,
            "match_score": None,
            "view_scores": [],
            "overlay_path": str(out_overlay_path) if out_overlay_path else None,
            "message": "No calibrated view silhouettes matched for re-projection scoring.",
        }

    avg_score = round(sum(vs["score"] for vs in view_scores) / len(view_scores), 3)
    passed = avg_score >= 0.45
    return {
        "check": "reprojection_match",
        "passed": passed,
        "match_score": avg_score,
        "view_scores": view_scores,
        "overlay_path": str(out_overlay_path) if out_overlay_path else None,
        "message": (
            f"3D re-projection matches drawing views ({avg_score * 100:.1f}% across {len(view_scores)} view(s))."
            if passed
            else f"3D re-projection match low ({avg_score * 100:.1f}% < 45%); geometry or orientation needs review."
        ),
    }


def export_glb_from_stl(stl_path: str | Path, glb_out_path: str | Path) -> Optional[Path]:
    """Convert an exported STL mesh into crease-angle smooth-shaded PBR GLB via `trimesh` for Three.js."""
    stl_p = Path(stl_path)
    if not stl_p.is_file():
        return None
    try:
        import trimesh  # type: ignore

        mesh = trimesh.load(str(stl_p), force="mesh")
        from .mesh_qa import clean_trimesh

        mesh = clean_trimesh(mesh)
        # Split vertex normals across sharp machined edges (>= 32 deg) while smoothing curved cylinders/cones/gears
        try:
            mesh = trimesh.graph.smooth_shade(mesh, angle=math.radians(32.0))
        except Exception:
            pass
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name="NanviCADGray",
                baseColorFactor=[186, 192, 200, 255],
                metallicFactor=0.18,
                roughnessFactor=0.42,
                doubleSided=True,
            )
        )
        glb_p = Path(glb_out_path)
        glb_p.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(glb_p))
        return glb_p
    except Exception as exc:
        logger.warning("GLB conversion failed (%s)", exc)
        return None


def check_feature_counts(
    build_result: dict[str, Any],
    feature_spec: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic check comparing requested FeatureTree cut/addition features vs build warnings."""
    feats = list(feature_spec.get("features") or [])
    skipped = [
        w for w in (build_result.get("build_warnings") or [])
        if any(tok in str(w).lower() for tok in ("skipped", "could not", "invalid", "missing"))
    ]
    passed = len(skipped) == 0 and bool(build_result.get("ok"))
    return {
        "check": "feature_count_match",
        "passed": passed,
        "requested_features": len(feats),
        "skipped_or_warned": len(skipped),
        "message": (
            f"All {len(feats)} requested feature(s) built without deterministic skips."
            if passed
            else f"{len(skipped)} feature warning(s)/skip(s) detected during deterministic 3D build."
        ),
    }


def validate_3d_model(
    build_result: dict[str, Any],
    feature_spec: dict[str, Any],
    views_result: dict[str, Any] | None = None,
    layout: dict[str, Any] | None = None,
    gray: np.ndarray | None = None,
    *,
    material_override: str | None = None,
    drawing_weight_override: str | float | None = None,
    out_dir: str | Path | None = None,
    stem: str = "model",
    project_id: str = "default",
    budget: Any = None,
    qa_attempt: int = 1,
    render_preview: bool = False,
) -> dict[str, Any]:
    """Run all deterministic Stage 8 validations first (bbox, density weight, mesh QA,
    feature counts, 2D re-projection), and invoke Gemini 3D-vs-2D silhouette XOR diff QA
    only if deterministic checks still fail."""
    from .mesh_qa import inspect_mesh_quality

    p_cls = str(feature_spec.get("part_class", "PRISMATIC")).upper()
    out_p = Path(out_dir) if out_dir else (Path(build_result["stl_path"]).parent if build_result.get("stl_path") else None)

    chk_bbox = check_bounding_box(build_result, feature_spec)
    chk_wt = check_material_weight(
        build_result,
        layout,
        material_override=material_override,
        drawing_weight_override=drawing_weight_override,
    )
    chk_feats = check_feature_counts(build_result, feature_spec)
    chk_mesh: dict[str, Any] = (
        inspect_mesh_quality(
            build_result["stl_path"],
            brep_volume_mm3=build_result.get("volume_mm3"),
            auto_repair=True,
        )
        if build_result.get("stl_path")
        else {"check": "mesh_quality", "passed": None, "message": "No STL mesh available for Trimesh QA."}
    )
    ov_path = (out_p / f"{stem}_reprojection_overlay.png") if out_p else None
    xor_pairs: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    chk_reproj = reproject_and_score(
        build_result,
        views_result or {"views": []},
        gray,
        part_class=p_cls,
        out_overlay_path=ov_path,
        xor_pairs_out=xor_pairs,
    )

    glb_path = None
    preview_path = None
    if out_p and build_result.get("stl_path"):
        glb_res = export_glb_from_stl(build_result["stl_path"], out_p / f"{stem}.glb")
        glb_path = str(glb_res) if glb_res else None
        if render_preview:
            from .preview3d import render_mesh_multiview_preview

            pv_res = render_mesh_multiview_preview(build_result["stl_path"], out_p / f"{stem}_preview_2x2.png")
            preview_path = str(pv_res) if pv_res else None

    checks = [chk_bbox, chk_wt, chk_feats, chk_mesh, chk_reproj]
    failed_messages = [c["message"] for c in checks if c.get("passed") is False]
    for w in (build_result.get("build_warnings") or []):
        failed_messages.append(str(w))

    needs_review = bool(failed_messages) or (chk_reproj.get("passed") is False)

    # Deterministic-first gate: invoke Gemini XOR diff QA ONLY when deterministic checks still fail
    ai_qa_result = None
    xor_diff_path = None
    if needs_review and xor_pairs and gray is not None and getattr(gray, "size", 0) > 0:
        try:
            from inspection.ai_assist import render_silhouette_xor_diff, run_3d_visual_qa_with_gemini

            view_scores = chk_reproj.get("view_scores") or []
            worst_idx = 0
            if view_scores and len(view_scores) == len(xor_pairs):
                worst_idx = min(range(len(view_scores)), key=lambda i: float(view_scores[i].get("score") or 0.0))
            worst_view, sub_ink, best_proj = xor_pairs[worst_idx]
            xor_vis, xor_stats = render_silhouette_xor_diff(sub_ink, best_proj)
            if out_p is not None:
                xd_p = out_p / f"{stem}_xor_diff.png"
                cv2.imwrite(str(xd_p), xor_vis)
                xor_diff_path = str(xd_p)
            vx, vy, vw, vh = [int(round(float(val))) for val in (worst_view.get("bbox") or [0, 0, gray.shape[1], gray.shape[0]])[:4]]
            view_crop = gray[max(0, vy):min(gray.shape[0], vy + vh), max(0, vx):min(gray.shape[1], vx + vw)]
            ai_qa_result = run_3d_visual_qa_with_gemini(
                view_crop,
                xor_vis,
                attempt_idx=qa_attempt,
                project_id=project_id,
                budget=budget,
            )
            if ai_qa_result is not None:
                ai_qa_result["xor_stats"] = xor_stats
        except Exception as exc:
            logger.debug("Gemini 3D XOR diff QA skipped: %s", exc)

    return {
        "schema_version": "1.0",
        "needs_review": needs_review,
        "checks": checks,
        "bounding_box": chk_bbox,
        "weight": chk_wt,
        "feature_counts": chk_feats,
        "mesh_quality": chk_mesh,
        "reprojection": chk_reproj,
        "messages": failed_messages,
        "glb_path": glb_path,
        **({"preview_path": preview_path} if preview_path else {}),
        **({"xor_diff_path": xor_diff_path} if xor_diff_path else {}),
        **({"ai_visual_qa": ai_qa_result} if ai_qa_result else {}),
    }


__all__ = [
    "lookup_material_density",
    "parse_drawing_weight_grams",
    "check_bounding_box",
    "check_material_weight",
    "reproject_and_score",
    "export_glb_from_stl",
    "validate_3d_model",
]
