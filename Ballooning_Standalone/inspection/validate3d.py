"""Stage 8 3D CAD validation, weight/density cross-check, and GLB export.

Performs automatic verification of built 3D solids:
1. Bounding-box dimensions vs overall dimensions specified in the Editable Table.
2. Solid volume * material density (SAE 1018/1020/1040 steel ~7.85 g/cm3, Aluminum
   7075 ~2.81 g/cm3, Aluminum 6061 ~2.70 g/cm3, Brass ~8.50 g/cm3, Stainless 304 ~7.93 g/cm3, etc.)
   compared against stated drawing weight (e.g. `128 g approx`, `0.341 kg`), flagging
   mismatches > 10%.
3. Any failed check sets `needs_review=True` with clear diagnostic messages.
4. Exports `.glb` mesh from `.stl` via `trimesh` for interactive Three.js preview.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

# Material densities in g/cm^3 (ordered with specific alloys before generic keywords)
MATERIAL_DENSITIES_G_CM3: tuple[tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"\b(?:7075|7050|7068)\b", re.I), "Aluminum 7075", 2.81),
    (re.compile(r"\b(?:6061|6063|5052|2024|1100)\b", re.I), "Aluminum 6061/Wrought", 2.70),
    (re.compile(r"\b(?:ALUMINUM|ALUMINIUM|AA6061|AL\s*7075|6061-T6)\b", re.I), "Aluminum Alloy", 2.70),
    (re.compile(r"\b(?:316L?|CF8M)\b", re.I), "Stainless Steel 316", 7.98),
    (re.compile(r"\b(?:304L?|18-8|STAINLESS|SS\s*304)\b", re.I), "Stainless Steel 304", 7.93),
    (re.compile(r"\b(?:1018|1020|1040|1045|4140|4340|8620|A36|SAE|AISI|CARBON\s*STEEL|HARDWARE\s*STEEL|MILD\s*STEEL|STEEL|FE\b|C[Qq]?\s*15|1\.1132|C45|16MNCR5|20MNCR5|S235|S355|EN\s*10149|EN\s*8|EN\s*19)\b", re.I), "Carbon/Alloy Steel", 7.85),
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
    r"(\d+(?:[.,]\d+)?)\s*(kg|kgs|kilograms?|g|gm|gms|grams?|lbs?|pounds?|oz)\b",
    re.IGNORECASE,
)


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
    """Parse drawing weight strings like '128 g approx', '0.341 kg', '0.75 lbs' into grams."""
    candidates = [weight_text] + list(fallback_texts)
    for raw in candidates:
        if not raw:
            continue
        m = _WEIGHT_VAL_RE.search(str(raw))
        if not m:
            continue
        val = float(m.group(1).replace(",", "."))
        unit = m.group(2).lower()
        if unit.startswith("kg"):
            return round(val * 1000.0, 3)
        if unit.startswith("g"):
            return round(val, 3)
        if unit.startswith("lb") or unit.startswith("pound"):
            return round(val * 453.59237, 3)
        if unit == "oz":
            return round(val * 28.3495, 3)
    return None


def _expected_bbox_sorted_mm(feature_spec: dict[str, Any]) -> tuple[Optional[list[float]], str]:
    """Compute expected sorted bounding box extents `[max, mid, min]` in mm from Stage 7 features."""
    p_cls = str(feature_spec.get("part_class", "PRISMATIC")).upper()
    feats = list(feature_spec.get("features") or [])
    unit = str(feature_spec.get("unit") or "mm").lower()
    scale = 25.4 if unit in ("in", "inch", "inches") else (10.0 if unit == "cm" else 1.0)

    if p_cls == "TURNED":
        outer = next((f for f in feats if f.get("type") == "outer_cylinder"), None)
        if outer and outer.get("diameter") and outer.get("length"):
            d = float(outer["diameter"]) * scale
            l = float(outer["length"]) * scale
            return sorted([d, d, l], reverse=True), "outer_cylinder"
        rp = feature_spec.get("rotational_profile")
        if isinstance(rp, dict):
            rp_d = rp.get("outer_max_diameter")
            rp_l = rp.get("total_axial_length")
            if rp_d and rp_l:
                return sorted([float(rp_d) * scale, float(rp_d) * scale, float(rp_l) * scale], reverse=True), "rotational_profile"
        seg_feats = [f for f in feats if f.get("type") in ("shaft_segment", "taper")]
        if seg_feats:
            seg_d = max(
                (
                    float(v) for s in seg_feats
                    for v in (s.get("diameter"), s.get("start_diameter"), s.get("end_diameter"))
                    if v is not None and float(v) > 0
                ),
                default=0.0,
            ) * scale
            z_ends = [float(s["z_end"]) for s in seg_feats if s.get("z_end") is not None]
            seg_l = (max(z_ends) if z_ends else sum(float(s.get("length") or 0.0) for s in seg_feats)) * scale
            if seg_d > 0 and seg_l > 0:
                return sorted([seg_d, seg_d, seg_l], reverse=True), "shaft_segments"
    else:
        blk = next((f for f in feats if f.get("type") == "base_block"), None)
        if blk and blk.get("length") and blk.get("width") and blk.get("thickness"):
            l = float(blk["length"]) * scale
            w = float(blk["width"]) * scale
            t = float(blk["thickness"]) * scale
            source = str(blk.get("subtype") or "base_block")
            if str(blk.get("profile") or "").lower() == "hexagon":
                across_flats = float(blk.get("hex_across_flats") or l) * scale
                orthogonal_width = across_flats * math.sqrt(3.0) / 2.0
                l = across_flats
                w = orthogonal_width
                source = "hex_nut_across_flats"
            top_boss_height = 0.0
            bottom_boss_height = 0.0
            for feature in feats:
                if feature.get("type") != "boss" or len(feature.get("position") or []) < 2:
                    continue
                try:
                    height = float(feature.get("height") or 0.0) * scale
                    z_base = float(feature.get("z_base") or 0.0) * scale
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(height) or height <= 0.0:
                    continue
                if str(feature.get("face") or "top").lower() == "bottom":
                    bottom_boss_height = max(bottom_boss_height, z_base + height)
                else:
                    top_boss_height = max(top_boss_height, z_base + height)
            t += top_boss_height + bottom_boss_height
            if top_boss_height or bottom_boss_height:
                source = "base_block+bosses"
            return sorted([l, w, t], reverse=True), source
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
    # Account for coarse 2-decimal kg title-block quantization on light parts (e.g. 16.3 g rounds to 0.02 kg)
    quantized_match = False
    raw_wt_candidates = [str(drawing_weight_override) if drawing_weight_override else str(md.get("weight") or "")] + tb_lines + notes_texts
    for raw_w in raw_wt_candidates:
        m_qw = _WEIGHT_VAL_RE.search(raw_w or "")
        if not m_qw:
            continue
        num_tok = m_qw.group(1).replace(",", ".")
        unit_tok = m_qw.group(2).lower()
        if unit_tok.startswith("kg") and "." in num_tok and dwg_weight_g <= 50.0:
            dec_places = len(num_tok.split(".", 1)[1])
            half_lsb_g = 0.5 * (10.0 ** (-dec_places)) * 1000.0
            if abs(calc_weight_g - dwg_weight_g) <= half_lsb_g + 1e-6 and round(calc_weight_g / 1000.0, dec_places) == round(dwg_weight_g / 1000.0, dec_places):
                quantized_match = True
            break

    passed = (rel_diff <= mismatch_threshold) or quantized_match
    return {
        "check": "material_weight_match",
        "passed": passed,
        "quantized_rounding_match": quantized_match,
        "volume_cm3": round(vol_cm3, 3),
        "density_g_cm3": dens,
        "material_matched": mat_label,
        "calculated_weight_g": calc_weight_g,
        "drawing_weight_g": round(dwg_weight_g, 3),
        "relative_diff": round(rel_diff, 4),
        "message": (
            f"Weight match (title-block rounding): calculated {calc_weight_g:.1f}g ({mat_label} @ {dens} g/cm³) rounds to {dwg_weight_g:.1f}g."
            if quantized_match and rel_diff > mismatch_threshold
            else (
                f"Weight match: calculated {calc_weight_g:.1f}g ({mat_label} @ {dens} g/cm³) vs drawing "
                f"{dwg_weight_g:.1f}g (diff {rel_diff * 100:.1f}%)."
                if passed
                else f"Weight mismatch {rel_diff * 100:.1f}% (> {mismatch_threshold * 100:.0f}%): calculated "
                f"{calc_weight_g:.1f}g ({mat_label} @ {dens} g/cm³) vs drawing {dwg_weight_g:.1f}g."
            )
        ),
    }


def export_glb_from_stl(stl_path: str | Path, glb_out_path: str | Path) -> Optional[Path]:
    """Convert an exported STL mesh into neutral-gray PBR GLB via free `trimesh` for Three.js."""
    stl_p = Path(stl_path)
    if not stl_p.is_file():
        return None
    try:
        import trimesh  # type: ignore

        mesh = trimesh.load(str(stl_p), force="mesh")
        mesh.fix_normals()
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name="NanviCADGray",
                baseColorFactor=[186, 192, 200, 255],
                metallicFactor=0.14,
                roughnessFactor=0.48,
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


def validate_cad_exports(
    build_result: dict[str, Any],
    glb_path: str | Path | None = None,
) -> dict[str, Any]:
    """Reopen exported STEP, STL, and GLB files and verify valid solid/mesh geometry."""
    step_raw = build_result.get("step_path")
    stl_raw = build_result.get("stl_path")
    results: dict[str, Any] = {"step": None, "stl": None, "glb": None, "passed": None}
    errors: list[str] = []
    any_checked = False

    if step_raw and Path(step_raw).is_file():
        any_checked = True
        try:
            import cadquery as cq  # type: ignore

            imp = cq.importers.importStep(str(step_raw))
            shp = imp.val()
            vol = float(shp.Volume())
            bb = shp.BoundingBox()
            ok_step = (
                math.isfinite(vol)
                and vol > 1e-6
                and all(math.isfinite(float(e)) and float(e) > 1e-4 for e in (bb.xlen, bb.ylen, bb.zlen))
            )
            results["step"] = {
                "ok": ok_step,
                "volume_mm3": round(vol, 3),
                "bounding_box_mm": {
                    "xlen": round(float(bb.xlen), 3),
                    "ylen": round(float(bb.ylen), 3),
                    "zlen": round(float(bb.zlen), 3),
                },
            }
            if not ok_step:
                errors.append("Reopened STEP file has invalid volume or bounding box.")
        except Exception as exc:
            results["step"] = {"ok": False, "error": str(exc)}
            errors.append(f"STEP reopen failed: {exc}")

    if stl_raw and Path(stl_raw).is_file():
        any_checked = True
        try:
            import trimesh  # type: ignore

            mesh = trimesh.load(str(stl_raw), force="mesh")
            exts = [float(v) for v in mesh.extents] if hasattr(mesh, "extents") else []
            vol = abs(float(getattr(mesh, "volume", 0.0)))
            ok_stl = len(getattr(mesh, "faces", [])) > 0 and vol > 1e-6 and all(e > 1e-4 for e in exts)
            results["stl"] = {
                "ok": ok_stl,
                "faces": int(len(getattr(mesh, "faces", []))),
                "volume_mm3": round(vol, 3),
                "extents_mm": [round(e, 3) for e in exts],
            }
            if not ok_stl:
                errors.append("Reopened STL mesh has zero faces or non-positive volume.")
        except Exception as exc:
            results["stl"] = {"ok": False, "error": str(exc)}
            errors.append(f"STL reopen failed: {exc}")

    if glb_path and Path(glb_path).is_file():
        any_checked = True
        try:
            import trimesh  # type: ignore

            gmesh = trimesh.load(str(glb_path), force="mesh")
            exts = [float(v) for v in gmesh.extents] if hasattr(gmesh, "extents") else []
            ok_glb = len(getattr(gmesh, "faces", [])) > 0 and len(exts) == 3 and all(e > 1e-4 for e in exts)
            results["glb"] = {
                "ok": ok_glb,
                "faces": int(len(getattr(gmesh, "faces", []))),
                "extents_mm": [round(e, 3) for e in exts],
            }
            if not ok_glb:
                errors.append("Reopened GLB mesh has zero faces or invalid extents.")
        except Exception as exc:
            results["glb"] = {"ok": False, "error": str(exc)}
            errors.append(f"GLB reopen failed: {exc}")

    results["passed"] = (len(errors) == 0) if any_checked else None
    results["errors"] = errors
    return results


def check_rotational_profile(
    feature_spec: dict[str, Any],
    build_result: dict[str, Any] | None = None,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Validate and summarize normalized `rotational_profile` data for Stage 8."""
    rp = feature_spec.get("rotational_profile")
    if not isinstance(rp, dict):
        return None, None

    unit = str(rp.get("unit") or feature_spec.get("unit") or "mm")
    validation = rp.get("validation") or {}
    ordering_valid = bool(validation.get("ordering_valid"))
    boundary_valid = bool(validation.get("boundary_valid"))
    complete = bool(validation.get("complete"))
    val_errors = [str(e) for e in (validation.get("errors") or []) if e]
    val_warnings = [str(w) for w in (validation.get("warnings") or []) if w]

    applied_fids = {
        f.get("feature_id")
        for f in ((build_result or {}).get("features_applied") or [])
        if isinstance(f, dict) and f.get("feature_id") is not None
    }
    applied_types = {
        f.get("type")
        for f in ((build_result or {}).get("features_applied") or [])
        if isinstance(f, dict)
    }

    raw_stations = list(rp.get("stations") or [])
    stations = sorted(raw_stations, key=lambda st: (int(st.get("sequence") or 0), str(st.get("station_id") or "")))
    station_count = int(rp.get("station_count") if rp.get("station_count") is not None else len(stations))
    resolved_station_count = int(
        rp.get("resolved_station_count")
        if rp.get("resolved_station_count") is not None
        else sum(1 for st in stations if not st.get("excluded_from_auto_build"))
    )

    conflicts = list(rp.get("conflicts") or [])
    duplicates = list(rp.get("duplicates") or [])
    missing_dims = list(rp.get("missing_dimensions") or [])
    ambiguous_dims = list(rp.get("ambiguous_dimensions") or [])
    sil_corr = dict(rp.get("silhouette_corroboration") or {})
    sil_conflicts = list(sil_corr.get("conflicts") or [])
    sil_status = str(sil_corr.get("status") or "unavailable")

    station_summaries: list[dict[str, Any]] = []
    taper_stations: list[dict[str, Any]] = []
    unresolved_stations: list[dict[str, Any]] = []
    excluded_station_ids: list[str] = []
    review_reasons: list[str] = list(dict.fromkeys([*val_errors, *val_warnings]))

    for sc in sil_conflicts:
        for rsn in (sc.get("reasons") or []):
            r_str = str(rsn).strip()
            if r_str and r_str not in review_reasons:
                review_reasons.append(r_str)
    if sil_status in ("conflict", "ambiguous") and sil_corr.get("reason"):
        s_rsn = str(sil_corr["reason"]).strip()
        if s_rsn and s_rsn not in review_reasons:
            review_reasons.append(s_rsn)
    for sw in (sil_corr.get("warnings") or []):
        sw_str = str(sw).strip()
        if sw_str and sw_str not in review_reasons:
            review_reasons.append(sw_str)

    for st in stations:
        sid = str(st.get("station_id") or "")
        seg_type = str(st.get("segment_type") or "unknown")
        fid = st.get("feature_id")
        excluded = bool(st.get("excluded_from_auto_build"))
        status = str(st.get("station_status") or "resolved")
        build_ok = bool((build_result or {}).get("ok"))
        if not build_ok:
            modeled = False
        elif seg_type == "tapered":
            modeled = bool(not excluded and "taper" in applied_types and (fid is None or fid in applied_fids))
        elif fid is not None and applied_fids:
            modeled = bool(not excluded and fid in applied_fids)
        else:
            modeled = bool(not excluded and build_ok and seg_type != "tapered")

        st_reasons = [str(r) for r in (st.get("review_reasons") or []) if r]
        for r in st_reasons:
            msg = f"{sid}: {r}" if sid and not r.startswith(f"{sid}:") else r
            if msg not in review_reasons:
                review_reasons.append(msg)

        st_summary = {
            "station_id": sid,
            "sequence": st.get("sequence"),
            "segment_type": seg_type,
            "transition_type": st.get("transition_type"),
            "diameter": st.get("diameter"),
            "start_diameter": st.get("start_diameter"),
            "end_diameter": st.get("end_diameter"),
            "taper_angle_deg": st.get("taper_angle_deg"),
            "z_start": st.get("z_start"),
            "z_end": st.get("z_end"),
            "axial_length": st.get("axial_length"),
            "feature_id": fid,
            "feature_type": st.get("feature_type"),
            "station_status": status,
            "confidence": st.get("confidence"),
            "confidence_level": st.get("confidence_level"),
            "needs_review": bool(st.get("needs_review")),
            "excluded_from_auto_build": excluded,
            "modeled_in_cad": modeled,
            "silhouette_region_id": st.get("silhouette_region_id"),
            "silhouette_corroborated": bool(st.get("silhouette_corroborated")),
            "source_view_id": st.get("source_view_id"),
            "source_view_type": st.get("source_view_type"),
            "source_view_label": st.get("source_view_label"),
            "source_dim_id": st.get("source_dim_id"),
            "source_text": st.get("source_text"),
            "length_source_dim_id": st.get("length_source_dim_id"),
            "length_source_text": st.get("length_source_text"),
            "review_reasons": st_reasons,
        }
        station_summaries.append(st_summary)

        if seg_type == "tapered":
            taper_stations.append(
                {
                    "station_id": sid,
                    "sequence": st.get("sequence"),
                    "start_diameter": st.get("start_diameter"),
                    "end_diameter": st.get("end_diameter"),
                    "taper_angle_deg": st.get("taper_angle_deg"),
                    "axial_length": st.get("axial_length"),
                    "station_status": status,
                    "excluded_from_auto_build": excluded,
                    "modeled_in_cad": modeled,
                    "silhouette_corroborated": bool(st.get("silhouette_corroborated")),
                }
            )
            if not modeled:
                taper_msg = f"{sid}: Tapered station is recorded in rotational_profile only and not physically modeled in CAD."
                if taper_msg not in review_reasons:
                    review_reasons.append(taper_msg)

        if excluded or status != "resolved":
            unresolved_stations.append(st_summary)
        if excluded and sid:
            excluded_station_ids.append(sid)

    for c in conflicts:
        reason = str(c.get("reason") or f"Conflicting rotational dimensions ({c.get('values')}).")
        if reason not in review_reasons:
            review_reasons.append(reason)
    for m in missing_dims:
        miss_txt = f"Missing {m.get('missing') or 'dimension'}" + (f" for {m['text']!r}" if m.get("text") else "")
        if miss_txt not in review_reasons:
            review_reasons.append(miss_txt)
    for a in ambiguous_dims:
        amb_txt = str(a.get("reason") or "Ambiguous rotational dimension.")
        if amb_txt not in review_reasons:
            review_reasons.append(amb_txt)

    sil_conflict_flag = (sil_status == "conflict") or bool(sil_conflicts)
    invalid_profile = (
        (not ordering_valid)
        or (not boundary_valid)
        or bool(conflicts)
        or sil_conflict_flag
        or bool(val_errors)
        or station_count == 0
        or resolved_station_count == 0
    )
    has_review_items = bool(
        validation.get("manual_review_required")
        or (not complete)
        or sil_status in ("conflict", "ambiguous")
        or missing_dims
        or ambiguous_dims
        or unresolved_stations
        or any(not t.get("modeled_in_cad") for t in taper_stations)
    )
    if invalid_profile:
        passed: Optional[bool] = False
    elif has_review_items:
        passed = None
    else:
        passed = True

    station_ids = [s["station_id"] for s in station_summaries if s.get("station_id")]
    max_od = rp.get("outer_max_diameter")
    tot_len = rp.get("total_axial_length")
    if invalid_profile:
        msg = (
            f"Rotational profile ({rp.get('profile_kind') or 'unknown'}) invalid or conflicting: "
            f"{resolved_station_count}/{station_count} resolved station(s), "
            f"{len(conflicts) + len(sil_conflicts)} conflict(s), {len(excluded_station_ids)} excluded."
        )
    elif has_review_items:
        msg = (
            f"Rotational profile ({rp.get('profile_kind') or 'unknown'}) requires review: "
            f"{resolved_station_count}/{station_count} resolved station(s) "
            f"[{', '.join(station_ids)}], {len(missing_dims)} missing, {len(taper_stations)} taper(s)."
        )
    else:
        od_txt = f"Ø{float(max_od):g}" if max_od is not None else "Ø?"
        len_txt = f"L={float(tot_len):g}" if tot_len is not None else "L=?"
        msg = (
            f"Rotational profile ({rp.get('profile_kind') or 'straight'}, {unit}) valid: "
            f"{resolved_station_count}/{station_count} station(s) [{', '.join(station_ids)}], "
            f"{od_txt}, {len_txt}."
        )

    check = {
        "check": "rotational_profile_match",
        "passed": passed,
        "valid": not invalid_profile,
        "profile_kind": rp.get("profile_kind"),
        "station_count": station_count,
        "resolved_station_count": resolved_station_count,
        "station_ids": station_ids,
        "conflicts_count": len(conflicts),
        "silhouette_conflicts_count": len(sil_conflicts),
        "silhouette_status": sil_status,
        "duplicates_count": len(duplicates),
        "missing_count": len(missing_dims),
        "excluded_count": len(excluded_station_ids),
        "taper_count": len(taper_stations),
        "message": msg,
    }
    summary = {
        "schema_version": rp.get("schema_version") or "1.0",
        "valid": not invalid_profile,
        "passed": passed,
        "profile_kind": rp.get("profile_kind"),
        "unit": unit,
        "station_count": station_count,
        "resolved_station_count": resolved_station_count,
        "station_ids": station_ids,
        "station_sequence": [
            {"station_id": s["station_id"], "sequence": s["sequence"]}
            for s in station_summaries
        ],
        "outer_max_diameter": max_od,
        "total_axial_length": tot_len,
        "stations": station_summaries,
        "taper_stations": taper_stations,
        "duplicates": duplicates,
        "conflicts": conflicts,
        "missing_dimensions": missing_dims,
        "ambiguous_dimensions": ambiguous_dims,
        "silhouette_corroboration": sil_corr,
        "unresolved_stations": unresolved_stations,
        "excluded_station_ids": excluded_station_ids,
        "manual_review_required": bool(invalid_profile or has_review_items),
        "manual_review_reasons": review_reasons,
        "validation": {
            "ordering_valid": ordering_valid,
            "boundary_valid": boundary_valid,
            "complete": complete,
            "manual_review_required": bool(invalid_profile or has_review_items),
            "errors": val_errors,
            "warnings": val_warnings,
        },
    }
    return check, summary


def _inspect_exported_step_topology(step_path: str | Path | None) -> Optional[dict[str, Any]]:
    """Read-only OCCT inspection of an exported STEP file for solids, surfaces, and exact optimal bbox."""
    if not step_path or not Path(step_path).is_file():
        return None
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepBndLib import BRepBndLib
        from OCP.BRepGProp import BRepGProp
        from OCP.Bnd import Bnd_Box
        from OCP.GProp import GProp_GProps
        from OCP.GeomAbs import (
            GeomAbs_Cone,
            GeomAbs_Cylinder,
            GeomAbs_Plane,
            GeomAbs_Torus,
        )
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
    except Exception:
        return None

    try:
        rdr = STEPControl_Reader()
        if rdr.ReadFile(str(step_path)) != IFSelect_RetDone or rdr.TransferRoots() <= 0:
            return {"ok": False, "solid_count": 0}
        sh = rdr.OneShape()

        solids = 0
        s_exp = TopExp_Explorer(sh, TopAbs_SOLID)
        while s_exp.More():
            solids += 1
            s_exp.Next()

        vp = GProp_GProps()
        BRepGProp.VolumeProperties_s(sh, vp)
        vol = round(float(vp.Mass()), 4)

        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(sh, box, False, False)
        xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
        bbox_dims = sorted([round(xmax - xmin, 4), round(ymax - ymin, 4), round(zmax - zmin, 4)])

        cyl_radii: list[float] = []
        cyl_centers: set[tuple[float, float, float]] = set()
        plane_cnt = 0
        cone_cnt = 0
        torus_cnt = 0
        f_exp = TopExp_Explorer(sh, TopAbs_FACE)
        while f_exp.More():
            face = TopoDS.Face_s(f_exp.Current())
            surf = BRepAdaptor_Surface(face, True)
            st = surf.GetType()
            if st == GeomAbs_Plane:
                plane_cnt += 1
            elif st == GeomAbs_Cylinder:
                cyl = surf.Cylinder()
                cyl_radii.append(round(float(cyl.Radius()), 3))
                loc = cyl.Location()
                cyl_centers.add((round(loc.X(), 2), round(loc.Y(), 2), round(loc.Z(), 2)))
            elif st == GeomAbs_Cone:
                cone_cnt += 1
            elif st == GeomAbs_Torus:
                torus_cnt += 1
            f_exp.Next()

        return {
            "ok": solids >= 1 and vol > 0,
            "solid_count": solids,
            "volume_mm3": vol,
            "bbox_optimal_mm": bbox_dims,
            "distinct_cylinder_diameters_mm": sorted({round(2.0 * r, 3) for r in cyl_radii}),
            "cylinder_center_count": len(cyl_centers),
            "plane_count": plane_cnt,
            "cone_count": cone_cnt,
            "torus_count": torus_cnt,
        }
    except Exception:
        return None


def _check_volume_sanity(
    build_result: dict[str, Any],
    feature_spec: dict[str, Any],
    chk_wt: dict[str, Any],
    views_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect extreme unit/scale/mass anomalies using weight ratio and scale/unit calibration evidence."""
    vol_mm3 = build_result.get("volume_mm3")
    if not build_result.get("ok") or not vol_mm3 or float(vol_mm3) <= 0:
        return {
            "check": "volume_sanity",
            "passed": False,
            "catastrophic": False,
            "message": "Volume unavailable; volume sanity check skipped.",
        }

    rel_diff = chk_wt.get("relative_diff")
    if rel_diff is not None and float(rel_diff) > 10.0:
        return {
            "check": "volume_sanity",
            "passed": False,
            "catastrophic": True,
            "relative_weight_diff": float(rel_diff),
            "message": (
                f"Catastrophic scale/volume anomaly: calculated weight deviates by {float(rel_diff) * 100:.1f}% "
                f"(> 1000%) from drawing reference weight."
            ),
        }

    bb = build_result.get("bounding_box_mm") or {}
    max_ext = max((float(bb.get(k) or 0.0) for k in ("xlen", "ylen", "zlen")), default=0.0)
    views_list = list((views_result or {}).get("views") or [])
    all_uncal = bool(views_list) and all(
        not bool(((v.get("scale") or {}) if isinstance(v.get("scale"), dict) else {}).get("calibrated"))
        for v in views_list
        if not v.get("ignore_for_inspection")
    )
    if max_ext > 10000.0 and all_uncal and chk_wt.get("passed") is not True:
        return {
            "check": "volume_sanity",
            "passed": False,
            "catastrophic": True,
            "max_extent_mm": max_ext,
            "message": (
                f"Extreme unverified dimension ({max_ext:g} mm > 10,000 mm) without calibrated view scale "
                "or matching weight verification; possible OCR decimal/unit distortion."
            ),
        }

    return {
        "check": "volume_sanity",
        "passed": True,
        "catastrophic": False,
        "volume_mm3": float(vol_mm3),
        "message": f"Volume sanity check passed ({float(vol_mm3):.2f} mm³).",
    }


def _check_topology_and_family_consistency(
    build_result: dict[str, Any],
    feature_spec: dict[str, Any],
    step_topo: Optional[dict[str, Any]],
    skipped_features: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Verify solid count, bore/hole/groove/step preservation, and component-family topology consistency."""
    if not build_result.get("ok"):
        return {
            "check": "family_topology_consistency",
            "passed": False,
            "issues": ["Model generation did not succeed."],
            "message": "Topology consistency failed because 3D model build failed.",
        }

    issues: list[str] = []
    comp_fam = str(build_result.get("component_family") or feature_spec.get("component_family") or "unknown").lower()
    applied = list(build_result.get("features_applied") or [])
    req_feats = [f for f in (feature_spec.get("features") or []) if str(f.get("type") or "") not in ("", "thread")]

    crit_skips = [s for s in skipped_features if s.get("severity") == "critical"]
    if crit_skips:
        issues.append(f"{len(crit_skips)} critical feature(s) skipped: {', '.join(str(s.get('feature_type')) for s in crit_skips[:4])}.")

    if step_topo is not None:
        sc = int(step_topo.get("solid_count") or 0)
        if sc != 1:
            issues.append(f"Expected 1 solid body in STEP, found {sc}.")

        step_diams = list(step_topo.get("distinct_cylinder_diameters_mm") or [])
        # Bore preservation for through/blind holes
        for af in applied:
            if isinstance(af, dict) and af.get("type") in ("through_hole", "blind_hole") and af.get("diameter"):
                d_mm = float(af["diameter"]) * float(build_result.get("inch_to_mm_factor") or 1.0)
                if step_diams and not any(abs(sd - d_mm) <= max(0.25, 0.02 * d_mm) for sd in step_diams):
                    issues.append(f"Requested bore Ø{d_mm:g} mm not confirmed in STEP cylindrical faces.")

        # Concave bracket check: solid cuboid masquerade detection
        base_b = next((f for f in req_feats if f.get("type") == "base_block"), None)
        if base_b and base_b.get("subtype") == "l_bracket":
            bb = build_result.get("bounding_box_mm") or {}
            bbox_vol = float(bb.get("xlen") or 0) * float(bb.get("ylen") or 0) * float(bb.get("zlen") or 0)
            svol = float(step_topo.get("volume_mm3") or 0)
            if bbox_vol > 0 and svol / bbox_vol >= 0.85:
                issues.append(f"L-bracket solid volume ratio ({svol / bbox_vol:.2f} >= 0.85) resembles plain block.")

        # Stepped shaft collapse check
        if comp_fam == "stepped_shaft":
            req_segs = [f for f in req_feats if f.get("type") in ("shaft_segment", "taper")]
            if (feature_spec.get("rotational_profile") or {}).get("incomplete_stepped_profile"):
                issues.append("Stepped shaft collapsed to unsegmented cylinder due to ambiguous axial step associations.")
            elif len(req_segs) >= 2 and len(step_diams) < 2 and int(step_topo.get("cone_count") or 0) == 0:
                issues.append("Stepped shaft STEP contains < 2 distinct coaxial diameters/cones.")

        # Pulley groove check
        if comp_fam == "pulley":
            has_vg = any(isinstance(f, dict) and f.get("type") == "v_groove" for f in applied)
            if not has_vg and not any(isinstance(f, dict) and f.get("type") in ("shaft_segment", "counterbore", "through_hole") for f in applied):
                issues.append("Pulley built without grooves or bore steps (bare cylinder fallback).")

        # Dust cap PCD preservation check (distinct from grooved pulley)
        if comp_fam == "dust_cap":
            if not any(isinstance(f, dict) and f.get("type") in ("hole_pattern", "through_hole", "counterbore") for f in applied):
                issues.append("Dust cap built without PCD hole pattern or bore geometry.")

        # Pin unmodeled taper guard
        if comp_fam == "pin" and (feature_spec.get("rotational_profile") or {}).get("incomplete_taper_geometry"):
            issues.append("Pin geometry contains unmodeled taper angle(s).")

        # Sleeve / bushing internal bore check
        if comp_fam in ("sleeve", "bushing"):
            if not any(isinstance(f, dict) and f.get("type") in ("through_hole", "counterbore", "blind_hole") for f in applied):
                issues.append(f"{comp_fam.title()} built without internal bore (solid rod fallback).")

        # Hybrid composite topology check (requires both rectangular/planar base and cylindrical boss)
        if comp_fam == "hybrid_flange_boss":
            if int(step_topo.get("cylinder_count") or 0) < 1 or int(step_topo.get("plane_count") or 0) < 2:
                issues.append("Hybrid flange+boss STEP missing either planar base or coaxial cylindrical boss topology.")

    passed = len(issues) == 0
    return {
        "check": "family_topology_consistency",
        "passed": passed,
        "component_family": comp_fam,
        "step_topology": step_topo,
        "issues": issues,
        "message": (
            f"Topology consistency passed for {comp_fam}."
            if passed
            else "; ".join(issues)
        ),
    }


def validate_3d_model(
    build_result: dict[str, Any],
    feature_spec: dict[str, Any],
    views_result: dict[str, Any] | None = None,
    layout: dict[str, Any] | None = None,
    gray: Any = None,
    *,
    material_override: str | None = None,
    drawing_weight_override: str | float | None = None,
    out_dir: str | Path | None = None,
    stem: str = "model",
) -> dict[str, Any]:
    """Run all Stage 8 validations (bbox, volume sanity, density weight, STEP topology, family checks) and GLB export."""
    out_p = Path(out_dir) if out_dir else (Path(build_result["stl_path"]).parent if build_result.get("stl_path") else None)

    chk_bbox = check_bounding_box(build_result, feature_spec)
    chk_wt = check_material_weight(
        build_result,
        layout,
        material_override=material_override,
        drawing_weight_override=drawing_weight_override,
    )
    chk_rot, rot_summary = check_rotational_profile(feature_spec, build_result)
    chk_vol_sanity = _check_volume_sanity(build_result, feature_spec, chk_wt, views_result=views_result)

    glb_path = None
    if out_p and build_result.get("stl_path"):
        glb_res = export_glb_from_stl(build_result["stl_path"], out_p / f"{stem}.glb")
        glb_path = str(glb_res) if glb_res else None

    export_verif = validate_cad_exports(build_result, glb_path) if build_result.get("ok") else None
    step_topo = _inspect_exported_step_topology(build_result.get("step_path")) if build_result.get("ok") else None
    del gray

    skipped_features = list(build_result.get("skipped_features") or [])
    chk_family = _check_topology_and_family_consistency(build_result, feature_spec, step_topo, skipped_features)

    checks = [chk_bbox, chk_vol_sanity, chk_wt, chk_family]
    if chk_rot is not None:
        checks.append(chk_rot)
    failed_messages = [c["message"] for c in checks if c.get("passed") is False]
    if export_verif and export_verif.get("passed") is False:
        failed_messages.extend(export_verif.get("errors") or [])
    if rot_summary and chk_rot is not None and chk_rot.get("passed") is False:
        for reason in rot_summary.get("manual_review_reasons") or []:
            if reason not in failed_messages:
                failed_messages.append(reason)
    for w in (build_result.get("build_warnings") or []):
        failed_messages.append(str(w))

    needs_review = bool(failed_messages) or (not bool(build_result.get("ok")))
    if rot_summary and rot_summary.get("manual_review_required"):
        needs_review = True
    feature_correspondences = feature_spec.get("feature_correspondences") or {}
    if feature_correspondences.get("manual_review_required") or feature_spec.get("cross_view_review_required"):
        needs_review = True
    physical_requested = [
        f for f in (feature_spec.get("features") or [])
        if str(f.get("type") or "") not in ("", "thread")
    ]
    applied_list = list(build_result.get("features_applied") or [])
    feature_coverage = {
        "component_family": build_result.get("component_family") or feature_spec.get("component_family") or "unknown",
        "requested_count": len(physical_requested),
        "applied_count": len(applied_list),
        "skipped_count": max(len(skipped_features), max(0, len(physical_requested) - len(applied_list))),
    }
    thread_features = [
        {
            "feature_id": thread.get("feature_id"),
            "designation": thread.get("designation"),
            "nominal_diameter": thread.get("nominal_diameter"),
            "pitch": thread.get("pitch"),
            "tpi": thread.get("tpi"),
            "thread_standard": thread.get("thread_standard"),
            "thread_class": thread.get("thread_class"),
            "thread_type": thread.get("thread_type"),
            "handedness": thread.get("handedness"),
            "depth": thread.get("depth"),
            "representation": thread.get("representation") or "symbolic",
            "host_feature_id": thread.get("host_feature_id"),
            "host_feature_type": thread.get("host_feature_type"),
            "confidence": thread.get("confidence"),
            "confidence_level": thread.get("confidence_level"),
            "needs_review": bool(thread.get("needs_review")),
            "source_view_id": thread.get("source_view_id"),
            "source_dim_id": thread.get("source_dim_id"),
        }
        for thread in feature_spec.get("features") or []
        if thread.get("type") == "thread"
    ]
    incomplete_geometry = (not bool(build_result.get("ok"))) or bool(skipped_features) or bool(
        any(
            str(w).startswith(("Skipped ", "Refused ", "Could not apply ", "Ignored invalid "))
            or "needs explicit" in str(w)
            for w in (build_result.get("build_warnings") or [])
        )
    )

    p_cls_norm = str(build_result.get("part_class") or feature_spec.get("part_class") or "").upper()
    is_unsupported = (
        build_result.get("validation_status") == "unsupported_geometry"
        or feature_spec.get("eligibility_status") == "unsupported_geometry"
        or p_cls_norm in ("UNKNOWN", "SHEET_METAL")
    )
    is_failed = (
        (not bool(build_result.get("ok")))
        or (chk_bbox.get("passed") is False)
        or (export_verif is not None and export_verif.get("passed") is False)
        or bool(chk_vol_sanity.get("catastrophic"))
    )
    is_partial = (
        incomplete_geometry
        or bool(skipped_features)
        or (chk_wt.get("passed") is False)
        or (chk_family.get("passed") is False)
        or (chk_rot is not None and chk_rot.get("passed") is not True)
        or bool((feature_spec.get("rotational_profile") or {}).get("incomplete_taper_geometry"))
        or bool(feature_spec.get("missing_dimensions"))
        or bool(feature_spec.get("cross_view_review_required"))
        or bool(feature_correspondences.get("manual_review_required"))
        or bool(needs_review)
    )
    if is_unsupported:
        validation_status = "unsupported_geometry"
    elif is_failed:
        validation_status = "failed"
    elif is_partial:
        validation_status = "partial_needs_review"
    else:
        validation_status = "success"

    return {
        "schema_version": "1.0",
        "validation_status": validation_status,
        "needs_review": needs_review,
        "incomplete_geometry": incomplete_geometry,
        "checks": checks,
        "bounding_box": chk_bbox,
        "volume_sanity": chk_vol_sanity,
        "weight": chk_wt,
        "family_consistency": chk_family,
        "step_topology": step_topo,
        "export_verification": export_verif,
        "feature_coverage": feature_coverage,
        "skipped_features": skipped_features,
        "projection_matches": feature_spec.get("projection_matches") or {},
        "feature_correspondences": feature_correspondences,
        "rotational_profile": rot_summary,
        "thread_features": thread_features,
        "reconstruction_confidence": build_result.get("correspondence_confidence"),
        "reconstruction_confidence_level": build_result.get("correspondence_confidence_level"),
        "messages": failed_messages,
        "glb_path": glb_path,
    }


__all__ = [
    "lookup_material_density",
    "parse_drawing_weight_grams",
    "check_bounding_box",
    "check_material_weight",
    "check_rotational_profile",
    "export_glb_from_stl",
    "validate_cad_exports",
    "validate_3d_model",
]
