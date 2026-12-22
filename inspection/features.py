"""Stage 7 feature extractor: converts Stage 6 views + Stage 1-5 dimensions into a 3D feature list.

Rules enforced:
- Uses stated NOMINAL values (never expands or substitutes tolerance limits).
- Prioritizes section views for internal bores, counterbores, and internal steps.
- Honors `2x`/`4x` quantity multipliers.
- Converts dimensions consistently onto title-block units (`mm` or `in`).
- Records provenance (`source_view_id`, `source_view_label`, `source_dim_id`, `source_text`)
  and explicit `missing_features` / `warnings` whenever a feature dimension is missing.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from .geometry2d import clean_polygon_points, polygon_contains_polygon
from .spatial_index import optimal_assign_cost_matrix
from .mechanical_standards import parse_keyway_callout, parse_thread_callout
from .model_patterns import resolve_model_pattern
from .parser import parse_dimension
from .vector_loops import extract_dxf_closed_profiles, extract_pdf_view_vector_outline

logger = logging.getLogger(__name__)

_CBORE_RE = re.compile(r"(?:⌴|⌵|CBORE|C['’]?BORE|COUNTERBORE|SF|SPOT\s*FACE|CSK|C['’]?SINK|DEEP|DP|\bDEPTH\b)", re.IGNORECASE)
_DEPTH_EXTRACT_RE = re.compile(r"(?:⌵|⌴|DEEP|DP|DEPTH)\s*[:=]?\s*(\d+(?:\.\d+)?|\.\d+)", re.IGNORECASE)
_COMP_SF_RE = re.compile(
    r"(?:spotface|counterbore|countersink)\s*Ø?\s*(\d+(?:\.\d+)?)\s*(?:depth\s*(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)
_COUNTERSINK_RE = re.compile(r"(?:countersink|counter\s*sink|c/?sink|\bcsk\b)", re.IGNORECASE)
_COUNTERSINK_ANGLE_RES = (
    re.compile(r"(?:countersink|counter\s*sink|c/?sink|\bcsk\b).{0,32}?(\d{2,3}(?:\.\d+)?)\s*(?:°|Â°|deg(?:rees?)?)", re.IGNORECASE),
    re.compile(r"(\d{2,3}(?:\.\d+)?)\s*(?:°|Â°|deg(?:rees?)?)\s*(?:countersink|counter\s*sink|c/?sink|\bcsk\b)", re.IGNORECASE),
)
_THRU_RE = re.compile(r"\b(?:THRU|THROUGH)\b", re.IGNORECASE)
_THREAD_RE = re.compile(
    r"(?:^M\d+(?:\.\d+)?\s*[xX×]|\.\d+-\d+\s*UN|\b(?:BSW|BSF|BSP|NPT|UNC|UNF|UNEF)\b|\d+/\d+\"\s*[xX×]\s*\d+/\d+)",
    re.IGNORECASE,
)
_DATE_VALUE_RE = re.compile(
    r"^\s*[Ø⌀ø∅]?\s*(?:\d{1,2}[.,/-]\d{1,2}[.,/-]\d{2,4}|"
    r"(?:19|20)\d{2}[.,/-](?:0?[1-9]|1[0-2])(?:[.,/-](?:0?[1-9]|[12]\d|3[01]))?)\s*$"
)
_TURNED_NON_PROFILE_RE = re.compile(
    r"\b(?:PCD|P\.C\.D|PITCH\s*CIRCLE|BOLT\s*CIRCLE|GAUGE\s*BALL|BALL\s*GAUGE|PIN\s*GAUGE|RING\s*GAUGE|BALL|DRILL|TAP|REAM)\b",
    re.IGNORECASE,
)
_ISO_HOLE_FIT_RE = re.compile(r"\b[HG](?:6|7|8|9|10|11)\b")


def _norm_unit(unit: str | None, default_unit: str) -> str:
    u = str(unit or default_unit or "mm").strip().lower()
    if u in ("in", "inch", "inches", '"'):
        return "in"
    if u in ("deg", "°", "degree", "degrees"):
        return "deg"
    if u == "cm":
        return "cm"
    return "mm"


def _to_unit(val: float, src_unit: str, dst_unit: str) -> float:
    """Convert linear quantity between mm / in / cm uniformly."""
    if src_unit == dst_unit or src_unit == "deg" or dst_unit == "deg":
        return float(val)
    in_mm = float(val) * 25.4 if src_unit == "in" else float(val) * 10.0 if src_unit == "cm" else float(val)
    if dst_unit == "in":
        return round(in_mm / 25.4, 6)
    if dst_unit == "cm":
        return round(in_mm / 10.0, 6)
    return round(in_mm, 6)


def _provenance(d: dict[str, Any], view: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    return {
        "source_view_id": (view or {}).get("id") or d.get("view_id"),
        "source_view_label": (view or {}).get("label") or d.get("view_label"),
        "source_view_type": (view or {}).get("type"),
        "source_dim_id": d.get("id"),
        "source_text": d.get("characteristic") or d.get("text") or "",
        "balloon_number": d.get("balloon_number", d.get("balloon")),
    }


def _recover_unballooned_diameter_dimensions(
    views_result: dict[str, Any],
    layout: dict[str, Any] | None,
    unit: str,
    existing_dimensions: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Recover clearly symbol-marked diameter callouts missed by balloon detection."""
    admin_boxes: list[tuple[float, float, float, float]] = []
    for key in (
        "title_block", "revision_table", "part_table", "legend", "notes_area",
        "inner_title_block", "inner_revision", "inner_legend", "inner_notes",
    ):
        region = (layout or {}).get(key)
        box = region.get("bbox") if isinstance(region, dict) else None
        if isinstance(box, (list, tuple)) and len(box) >= 4:
            admin_boxes.append(tuple(float(value) for value in box[:4]))

    def overlaps(first: Sequence[Any], second: Sequence[Any]) -> bool:
        ax, ay, aw, ah = (float(value) for value in first[:4])
        bx, by, bw, bh = (float(value) for value in second[:4])
        return ax <= bx + bw + 8 and bx <= ax + aw + 8 and ay <= by + bh + 8 and by <= ay + ah + 8

    recovered: list[dict[str, Any]] = []
    for index, token in enumerate(views_result.get("drawing_tokens") or []):
        text = str(token.get("text") or "").strip()
        bbox = token.get("bbox")
        if (
            not re.match(r"^\s*[Ø⌀ø∅@]\s*(?:\d|\.\d)", text, re.IGNORECASE)
            or not isinstance(bbox, (list, tuple))
            or len(bbox) < 4
        ):
            continue
        parsed = parse_dimension(text, default_unit=unit)
        if (
            not parsed
            or parsed.get("type") != "diameter"
            or parsed.get("is_reference")
            or _float_or_none(parsed.get("nominal")) is None
            or float(parsed["nominal"]) <= 0
        ):
            continue
        cx = float(bbox[0]) + float(bbox[2]) / 2.0
        cy = float(bbox[1]) + float(bbox[3]) / 2.0
        if any(bx <= cx <= bx + bw and by <= cy <= by + bh for bx, by, bw, bh in admin_boxes):
            continue
        nominal = float(parsed["nominal"])
        duplicate = False
        for dimension in [*existing_dimensions, *recovered]:
            existing_bbox = dimension.get("bbox")
            if (
                "diam" in str(dimension.get("cls") or dimension.get("type") or "").lower()
                and _float_or_none(dimension.get("nominal") or (dimension.get("parsed") or {}).get("nominal")) is not None
                and abs(float(dimension.get("nominal") or (dimension.get("parsed") or {}).get("nominal")) - nominal) <= 0.02
                and isinstance(existing_bbox, (list, tuple))
                and len(existing_bbox) >= 4
                and overlaps(bbox, existing_bbox)
            ):
                duplicate = True
                break
        if duplicate:
            continue
        recovered.append({
            "id": f"pdf-text-diameter-{index}",
            "cls": "diameter_dim",
            "type": "diameter_dim",
            "text": text,
            "parsed": parsed,
            "nominal": nominal,
            "unit": unit,
            "bbox": list(bbox[:4]),
            "view_label": "unballooned PDF text",
        })
    return recovered


def _distance_to_bbox(point: tuple[float, float], bbox: Sequence[float]) -> float:
    x, y = point
    bx, by, bw, bh = (float(value) for value in bbox[:4])
    dx = max(bx - x, 0.0, x - (bx + bw))
    dy = max(by - y, 0.0, y - (by + bh))
    return math.hypot(dx, dy)


def _recover_pulley_top_view_diameter(
    dims: list[dict[str, Any]],
    views: Sequence[dict[str, Any]],
    gray: np.ndarray | None,
    sheet_unit: str,
    excluded_diameters: set[float],
    warnings: list[str],
) -> dict[str, Any] | None:
    """Re-read a circular end view when its OD callout was missed by page OCR."""
    if gray is None or gray.size == 0:
        return None

    top_views = [
        view for view in views
        if view.get("type") == "top" and not view.get("ignore_for_inspection")
    ]
    for view in top_views:
        view_id = view.get("id")
        existing_diameters = [
            dim for dim in dims
            if dim.get("view_id") == view_id
            and "diam" in str(dim.get("cls") or "")
            and not _TURNED_NON_PROFILE_RE.search(str(dim.get("text") or ""))
        ]
        if existing_diameters:
            continue

        bbox = view.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        x, y, width, height = (int(round(float(value))) for value in bbox[:4])
        x0, y0 = max(0, x), max(0, y)
        x1 = min(gray.shape[1], x + width)
        y1 = min(gray.shape[0], y + height)
        if x1 - x0 < 40 or y1 - y0 < 40:
            continue

        try:
            from .ingest import _run_rapidocr

            crop = cv2.cvtColor(gray[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
            ocr_tokens = _run_rapidocr(crop, 1)
        except Exception as exc:
            logger.warning("Could not re-read pulley end-view dimensions: %s", exc)
            warnings.append(f"Could not re-read the pulley end view for its outer diameter: {exc}")
            continue

        known_diameter = max(
            (
                float(dim["nominal"])
                for dim in dims
                if "diam" in str(dim.get("cls") or "")
                and round(float(dim["nominal"]), 3) not in excluded_diameters
                and not _TURNED_NON_PROFILE_RE.search(str(dim.get("text") or ""))
            ),
            default=0.0,
        )
        candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for token in ocr_tokens:
            text = str(token.get("text") or "").strip()
            if not re.fullmatch(r"\d{2,3}[.,]\d{1,2}", text):
                continue
            if float(token.get("confidence") or 0.0) < 0.75:
                continue
            parsed = parse_dimension(text, default_unit=sheet_unit)
            if not parsed or parsed.get("nominal") is None:
                continue
            nominal = _to_unit(float(parsed["nominal"]), _norm_unit(parsed.get("unit"), sheet_unit), sheet_unit)
            if nominal <= known_diameter * 1.15 or nominal > 500.0:
                continue
            candidates.append((nominal, token, parsed))

        if not candidates:
            continue

        nominal, token, parsed = max(candidates, key=lambda item: item[0])
        token_bbox = token.get("bbox") or []
        absolute_bbox = (
            [x0 + int(round(float(value))) for value in token_bbox[:2]]
            + [int(round(float(value))) for value in token_bbox[2:4]]
            if len(token_bbox) >= 4
            else list(bbox)
        )
        recovered = {
            "id": f"recovered-pulley-od-{view_id}",
            "cls": "diameter_dim",
            "nominal": nominal,
            "source_unit": sheet_unit,
            "qty": 1,
            "text": str(token.get("text") or ""),
            "bbox": absolute_bbox,
            "view": view,
            "view_id": view_id,
            "view_type": "top",
            "view_label": view.get("label") or "top view",
            "balloon_number": None,
            "parsed": parsed,
            "pulley_diameter_inferred": True,
        }
        warnings.append(
            f"Recovered pulley outer-diameter callout {nominal:g} {sheet_unit} by re-reading the circular end view; confirm the OCR-supplied diameter symbol."
        )
        return recovered
    return None


def _recover_pulley_section_lengths(
    dims: list[dict[str, Any]],
    views: Sequence[dict[str, Any]],
    drawing_tokens: Sequence[dict[str, Any]],
    sheet_unit: str,
    outer_diameter: float,
) -> list[dict[str, Any]]:
    """Recover explicit, toleranced axial dimensions missed by callout detection."""
    section_views = [
        view for view in views
        if view.get("type") == "section" and not view.get("ignore_for_inspection")
    ]
    recovered: list[dict[str, Any]] = []
    tolerance_re = re.compile(r"(?:±|\+/-|\+\s*\d+(?:[.,]\d+)?\s*/\s*-\s*\d)", re.IGNORECASE)

    for token in drawing_tokens:
        text = str(token.get("text") or "").strip()
        bbox = token.get("bbox")
        confidence = float(token.get("confidence") if token.get("confidence") is not None else 0.8)
        if confidence < 0.7 or len(bbox or []) < 4 or not tolerance_re.search(text):
            continue
        if re.search(r"[Ø⌀ø∅Rr°]|(?:^|\s)\d+\s*[xX×]", text):
            continue
        parsed = parse_dimension(text, default_unit=sheet_unit)
        if (
            not parsed
            or parsed.get("type") != "linear"
            or parsed.get("nominal") is None
            or int(parsed.get("qty") or 1) != 1
        ):
            continue
        nominal = _to_unit(float(parsed["nominal"]), _norm_unit(parsed.get("unit"), sheet_unit), sheet_unit)
        if not (0.2 * outer_diameter <= nominal <= 1.5 * outer_diameter):
            continue

        tx = float(bbox[0]) + float(bbox[2]) / 2.0
        ty = float(bbox[1]) + float(bbox[3]) / 2.0
        nearby_sections = [
            (
                _distance_to_bbox((tx, ty), view.get("bbox") or []),
                view,
            )
            for view in section_views
            if len(view.get("bbox") or []) >= 4
        ]
        if not nearby_sections:
            continue
        distance, section_view = min(nearby_sections, key=lambda item: item[0])
        section_bbox = section_view["bbox"]
        if distance > max(120.0, 0.45 * max(float(section_bbox[2]), float(section_bbox[3]))):
            continue

        duplicate = any(
            dim.get("view_id") == section_view.get("id")
            and abs(float(dim.get("nominal") or 0.0) - nominal) <= 0.02
            for dim in dims + recovered
        )
        if duplicate:
            continue
        recovered.append({
            "id": f"recovered-pulley-length-{len(recovered) + 1}",
            "cls": "linear_dim",
            "nominal": nominal,
            "source_unit": sheet_unit,
            "qty": 1,
            "text": text,
            "bbox": list(bbox[:4]),
            "view": section_view,
            "view_id": section_view.get("id"),
            "view_type": "section",
            "view_label": section_view.get("label") or "section view",
            "balloon_number": None,
            "parsed": parsed,
            "pulley_axial_envelope_candidate": True,
        })
    return recovered


def _countersink_angle(text: str) -> float | None:
    for pattern in _COUNTERSINK_ANGLE_RES:
        match = pattern.search(text or "")
        if match:
            angle = float(match.group(1))
            if 30.0 <= angle < 180.0:
                return angle
    return None


def _detect_face_circles_and_slots(
    gray: np.ndarray | None,
    view: dict[str, Any],
    unit: str,
    envelope_dims: tuple[Optional[float], Optional[float]] = (None, None),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Measure real-unit circle centers [x, y] and slot rects inside a calibrated view."""
    if gray is None or gray.size == 0:
        return [], []
    ppu = (view.get("scale") or {}).get("px_per_unit")
    geom_box = (view.get("_geom") or {}).get("geometry_bbox_px")

    H, W = gray.shape[:2]
    vx, vy, vw, vh = [int(x) for x in view["bbox"][:4]]
    x0, y0 = max(0, vx), max(0, vy)
    x1, y1 = min(W, vx + vw), min(H, vy + vh)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return [], []

    ink = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)
    cnts, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if geom_box and len(geom_box) >= 4 and geom_box[2] > 16 and geom_box[3] > 16:
        gx = int(geom_box[0]) - x0
        gy = int(geom_box[1]) - y0
        gw = int(geom_box[2])
        gh = int(geom_box[3])
    else:
        # Prefer tight rectangular solid body contour (`fill_r >= 0.72`) so outer dim arrows/leaders don't offset origin
        rect_cands = []
        solid_cands = []
        crop_area = float(max(1, crop.shape[0] * crop.shape[1]))
        for c in cnts:
            bx_c, by_c, bw_c, bh_c = cv2.boundingRect(c)
            if bw_c < 30 or bh_c < 30:
                continue
            c_area = cv2.contourArea(c)
            fill_r = c_area / float(max(1, bw_c * bh_c))
            if fill_r >= 0.72 and (bw_c * bh_c) >= 0.22 * crop_area:
                rect_cands.append((bw_c * bh_c, (bx_c, by_c, bw_c, bh_c)))
            elif fill_r >= 0.55 and (bw_c * bh_c) >= 0.22 * crop_area:
                solid_cands.append((bw_c * bh_c, (bx_c, by_c, bw_c, bh_c)))
        if rect_cands:
            gx, gy, gw, gh = max(rect_cands, key=lambda p: p[0])[1]
        elif solid_cands:
            gx, gy, gw, gh = max(solid_cands, key=lambda p: p[0])[1]
        else:
            closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            ext_cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not ext_cnts:
                return [], []
            main_cnt = max(ext_cnts, key=cv2.contourArea)
            gx, gy, gw, gh = cv2.boundingRect(main_cnt)

    env_a, env_b = envelope_dims
    if env_a and env_b and env_a > 0 and env_b > 0 and gw > 10 and gh > 10:
        if gw >= gh:
            real_w, real_h = max(env_a, env_b), min(env_a, env_b)
        else:
            real_w, real_h = min(env_a, env_b), max(env_a, env_b)
        ppu_x = gw / float(real_w)
        ppu_y = gh / float(real_h)
        eff_ppu = 0.5 * (ppu_x + ppu_y)
    elif ppu and float(ppu) > 0:
        ppu_x = ppu_y = eff_ppu = float(ppu)
    else:
        return [], []

    circles_out: list[dict[str, Any]] = []
    slots_out: list[dict[str, Any]] = []
    min_r = max(5.0, 0.02 * min(gw, gh))

    for c in cnts:
        area = cv2.contourArea(c)
        if area < 40:
            continue
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        circularity = 4.0 * math.pi * area / (peri * peri)
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if not (gx <= cx <= gx + gw and gy <= cy <= gy + gh):
            continue
        if r >= min_r and circularity >= 0.72 and (area / (math.pi * r * r)) >= 0.70:
            if not any(abs(cx - u["cx_px"]) < 6 and abs(cy - u["cy_px"]) < 6 for u in circles_out):
                circles_out.append(
                    {
                        "cx_px": float(cx),
                        "cy_px": float(cy),
                        "diameter": round((2.0 * r) / eff_ppu, 3),
                        # Coordinate origin at bottom-left of part silhouette in view
                        "position": [round((cx - gx) / ppu_x, 3), round((gh - (cy - gy)) / ppu_y, 3)],
                        "unit": unit,
                    }
                )
            continue

        # Elongated slot contour inside outer silhouette (not outer boundary itself)
        rx, ry, rw, rh = cv2.boundingRect(c)
        if 0.015 * gw * gh <= area <= 0.45 * gw * gh and (rx > gx + 3 and rx + rw < gx + gw - 3):
            aspect = max(rw, rh) / max(1.0, float(min(rw, rh)))
            if aspect >= 2.1 and 0.68 <= circularity <= 0.90:
                slots_out.append(
                    {
                        "length": round(max(rw, rh) / eff_ppu, 3),
                        "width": round(min(rw, rh) / eff_ppu, 3),
                        "angle": 0.0 if rw >= rh else 90.0,
                        "position": [round((rx + rw / 2.0 - gx) / ppu_x, 3), round((gh - (ry + rh / 2.0 - gy)) / ppu_y, 3)],
                        "unit": unit,
                    }
                )

    # HoughCircles fallback for circles split by centerlines/crosshairs (e.g. concentric Ø60 + Ø64)
    if not circles_out and gw >= 40 and gh >= 40:
        roi_part = crop[max(0, gy) : min(crop.shape[0], gy + gh), max(0, gx) : min(crop.shape[1], gx + gw)]
        if roi_part.size > 0:
            blurred = cv2.GaussianBlur(roi_part, (5, 5), 1.2)
            hc = cv2.HoughCircles(
                blurred,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=max(12.0, 0.10 * min(gw, gh)),
                param1=90,
                param2=42,
                minRadius=max(8, int(0.06 * min(gw, gh))),
                maxRadius=max(16, int(0.49 * min(gw, gh))),
            )
            if hc is not None:
                for cx_h, cy_h, r_h in np.round(hc[0, :6], 2):
                    if 0 <= cx_h <= gw and 0 <= cy_h <= gh:
                        circles_out.append(
                            {
                                "cx_px": float(gx + cx_h),
                                "cy_px": float(gy + cy_h),
                                "diameter": round((2.0 * float(r_h)) / eff_ppu, 3),
                                "position": [round(float(cx_h) / ppu_x, 3), round((gh - float(cy_h)) / ppu_y, 3)],
                                "unit": unit,
                            }
                        )

    return circles_out, slots_out


def _detect_view_outline(
    gray: np.ndarray | None,
    view: dict[str, Any],
    x_size: float | None,
    y_size: float | None,
    *,
    source_path: str | Path | None = None,
    sheet_size: Sequence[float] | None = None,
) -> list[list[float]]:
    """Trace a clean view contour into a dimension-scaled 2D profile.

    Erases text callout bounding boxes inside the view before contour tracing so
    dimension labels never distort the silhouette, and optionally falls back to
    direct PyMuPDF vector loop extraction when a vector PDF source is supplied.
    """
    if not x_size or not y_size or min(x_size, y_size) <= 0:
        return []
    if gray is not None and gray.size > 0:
        geom_box = (view.get("_geom") or {}).get("geometry_bbox_px")
        if geom_box and len(geom_box) >= 4:
            H, W = gray.shape[:2]
            gx, gy, gw, gh = [int(round(float(v))) for v in geom_box[:4]]
            x0, y0, x1, y1 = max(0, gx), max(0, gy), min(W, gx + gw), min(H, gy + gh)
            if x1 - x0 >= 24 and y1 - y0 >= 24:
                crop = gray[y0:y1, x0:x1]
                ink = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)
                # Mask out dimension text callouts inside the view crop before contour closing
                for d in view.get("dims_in_view") or []:
                    tb = d.get("bbox")
                    if isinstance(tb, (list, tuple)) and len(tb) >= 4:
                        tx, ty, tw, th = [int(round(float(v))) for v in tb[:4]]
                        lx0, ly0 = max(0, tx - x0 - 2), max(0, ty - y0 - 2)
                        lx1, ly1 = min(x1 - x0, tx - x0 + tw + 2), min(y1 - y0, ty - y0 + th + 2)
                        if lx1 > lx0 and ly1 > ly0:
                            ink[ly0:ly1, lx0:lx1] = 0
                closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    bx, by, bw, bh = cv2.boundingRect(contour)
                    if bw >= 0.72 * crop.shape[1] and bh >= 0.72 * crop.shape[0]:
                        area_ratio = cv2.contourArea(contour) / float(max(1, bw * bh))
                        if area_ratio >= 0.48:
                            perimeter = cv2.arcLength(contour, True)
                            approx = cv2.approxPolyDP(contour, max(1.0, 0.008 * perimeter), True)
                            pts = approx.reshape(-1, 2)
                            if 4 <= len(pts) <= 48:
                                target_x, target_y = (max(x_size, y_size), min(x_size, y_size)) if bw >= bh else (min(x_size, y_size), max(x_size, y_size))
                                raw_profile = [
                                    [
                                        round((float(px) - bx) / max(1, bw) * target_x, 3),
                                        round((bh - (float(py) - by)) / max(1, bh) * target_y, 3),
                                    ]
                                    for px, py in pts
                                ]
                                cleaned_profile = clean_polygon_points(
                                    raw_profile,
                                    min_area=max(1e-3, 0.05 * target_x * target_y),
                                    simplify_tol=0.0,
                                    ccw=True,
                                    precision=3,
                                )
                                if len(cleaned_profile) >= 4:
                                    return [[x, y] for x, y in cleaned_profile]
                                return raw_profile

    # Direct vector PDF closed-loop fallback via PyMuPDF page.get_drawings()
    if source_path and str(source_path).lower().endswith(".pdf"):
        vb = view.get("bbox")
        sh_sz = sheet_size or ([gray.shape[1], gray.shape[0]] if gray is not None and gray.size > 0 else None)
        if isinstance(vb, (list, tuple)) and len(vb) >= 4 and sh_sz and len(sh_sz) >= 2:
            try:
                vec_outline = extract_pdf_view_vector_outline(source_path, vb, sh_sz, float(x_size), float(y_size))
                if len(vec_outline) >= 4:
                    return vec_outline
            except Exception:
                pass
    return []


def _measured_view_envelopes(views: Sequence[dict[str, Any]]) -> list[tuple[float, float, bool]]:
    """Return visible geometry bounds in CAD mm, with a flag for calibrated scale."""
    out: list[tuple[float, float, bool]] = []
    for view in views:
        if view.get("ignore_for_inspection"):
            continue
        geom = view.get("_geom") or {}
        box = geom.get("geometry_bbox_px")
        if not box or len(box) < 4:
            continue
        px_w, px_h = float(box[2]), float(box[3])
        if min(px_w, px_h) < 16:
            continue
        scale = view.get("scale") or {}
        ppu = _float_or_none(scale.get("px_per_unit"))
        calibrated = bool(scale.get("calibrated") and ppu and ppu > 0)
        if not calibrated:
            continue
        unit = _norm_unit(scale.get("unit") or view.get("unit"), "mm")
        a, b = px_w / float(ppu), px_h / float(ppu)
        if unit == "in":
            a, b = a * 25.4, b * 25.4
        elif unit == "cm":
            a, b = a * 10.0, b * 10.0
        if 0.2 <= min(a, b) and max(a, b) <= 5000:
            out.append((max(a, b), min(a, b), calibrated))
    return out


def _float_or_none(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _resolve_target_value(
    d: dict[str, Any],
    p: dict[str, Any],
    value_mode: str = "nominal",
) -> tuple[Optional[float], dict[str, Any]]:
    """Select the effective dimension magnitude from Characteristic Nominal / Tol+ / Tol- / Min / Max."""
    nom = _float_or_none(p.get("nominal") if p.get("nominal") is not None else d.get("nominal"))
    tp = _float_or_none(p.get("tol_plus") if p.get("tol_plus") is not None else d.get("tol_plus"))
    tm = _float_or_none(p.get("tol_minus") if p.get("tol_minus") is not None else d.get("tol_minus"))
    mn = _float_or_none(p.get("min") if p.get("min") is not None else d.get("min"))
    mx = _float_or_none(p.get("max") if p.get("max") is not None else d.get("max"))

    lo = mn if mn is not None else ((nom - tm) if (nom is not None and tm is not None) else nom)
    hi = mx if mx is not None else ((nom + tp) if (nom is not None and tp is not None) else nom)

    mode = str(value_mode or "nominal").strip().lower()
    chosen: Optional[float] = None
    basis = mode
    if mode == "min":
        if lo is not None and lo > 0:
            chosen = lo
        elif nom is not None and nom > 0:
            chosen = nom
        elif hi is not None and hi > 0:
            chosen = hi
    elif mode == "max":
        if hi is not None and hi > 0:
            chosen = hi
        elif nom is not None and nom > 0:
            chosen = nom
        elif lo is not None and lo > 0:
            chosen = lo
    elif mode in ("mean", "mid", "mid_tol"):
        if lo is not None and hi is not None and (lo + hi) > 0:
            chosen = (lo + hi) / 2.0
        elif nom is not None and nom > 0:
            chosen = nom
        elif lo is not None and lo > 0:
            chosen = lo
    else:
        basis = "nominal"
        if nom is not None and nom > 0:
            chosen = nom
        elif lo is not None and hi is not None and (lo + hi) > 0:
            chosen = (lo + hi) / 2.0
            basis = "mean_fallback"
        elif lo is not None and lo > 0:
            chosen = lo
            basis = "min_fallback"
        elif hi is not None and hi > 0:
            chosen = hi
            basis = "max_fallback"

    return chosen, {
        "nominal": nom,
        "tol_plus": tp,
        "tol_minus": tm,
        "min": lo,
        "max": hi,
        "value_basis": basis,
    }


def _flatten_all_dims(
    views: Sequence[dict[str, Any]],
    explicit_chars: Sequence[dict[str, Any]] | None,
    sheet_unit: str,
    value_mode: str = "nominal",
    layout: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[Any, dict[str, Any]], list[str]]:
    """Gather unique normalized dimensions with owning view metadata using the requested value basis."""
    view_by_id = {v["id"]: v for v in views}
    view_by_label = {str(v.get("label") or "").strip().lower(): v for v in views if v.get("label")}
    layout_size = (layout or {}).get("sheet_size") or []
    admin_pad = max(8, int(0.005 * max(layout_size[:2], default=0)))
    administrative_boxes: list[list[float]] = []
    for key in (
        "title_block", "revision_table", "part_table", "legend", "notes_area",
        "inner_title_block", "inner_revision", "inner_legend", "inner_notes",
    ):
        region = (layout or {}).get(key)
        box = region.get("bbox") if isinstance(region, dict) else None
        if isinstance(box, (list, tuple)) and len(box) >= 4:
            administrative_boxes.append([float(value) for value in box[:4]])

    def is_administrative_dimension(dimension: dict[str, Any]) -> bool:
        box = dimension.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            return False
        cx = float(box[0]) + float(box[2]) / 2.0
        cy = float(box[1]) + float(box[3]) / 2.0
        return any(
            bx - admin_pad <= cx <= bx + bw + admin_pad
            and by - admin_pad <= cy <= by + bh + admin_pad
            for bx, by, bw, bh in administrative_boxes
        )

    def is_explicit_dimension(dimension: dict[str, Any]) -> bool:
        parsed = dimension.get("parsed") or {}
        nominal = _float_or_none(parsed.get("nominal") if parsed.get("nominal") is not None else dimension.get("nominal"))
        cls = str(dimension.get("cls") or dimension.get("type") or "").strip().lower()
        parsed_type = str(parsed.get("type") or "").strip().lower()
        return (
            nominal is not None
            and nominal > 0
            and not parsed.get("is_reference")
            and parsed.get("kind") != "REFERENCE"
            and (
                cls.endswith("_dim")
                or parsed_type in {"linear", "diameter", "radius", "chamfer", "angle", "depth"}
            )
        )

    def should_ignore_view_dimension(
        view: Optional[dict[str, Any]],
        dimension: dict[str, Any],
    ) -> bool:
        if not view:
            return False
        is_isometric = view.get("type") == "isometric"
        if view.get("ignore_for_inspection") and not is_isometric:
            return True
        return is_isometric and not is_explicit_dimension(dimension)

    seen_ids: set[Any] = set()
    seen_keys: set[tuple[Any, ...]] = set()
    items: list[dict[str, Any]] = []
    rejected: list[str] = []
    geometry_blocking_flags = {"out_of_size_range", "non_positive_nominal"}

    raw_sources: list[tuple[Optional[dict[str, Any]], dict[str, Any]]] = []
    for d in (explicit_chars or []):
        vid = d.get("view_id")
        vlabel = str(d.get("view_label") or d.get("view") or "").strip().lower()
        v = view_by_id.get(vid) or view_by_label.get(vlabel)
        if should_ignore_view_dimension(v, d):
            continue
        if is_administrative_dimension(d):
            continue
        raw_sources.append((v, d))
    for v in views:
        for d in v.get("dims_in_view") or []:
            if should_ignore_view_dimension(v, d):
                continue
            raw_sources.append((v, d))

    for v, d in raw_sources:
        did = d.get("id")
        if did is not None and did in seen_ids:
            continue
        flags = set(d.get("validation_flags") or [])
        p = d.get("parsed") or {}
        raw_text = str(d.get("characteristic") or d.get("text") or "").strip()
        nominal = _float_or_none(p.get("nominal") if p.get("nominal") is not None else d.get("nominal"))
        min_value = _float_or_none(p.get("min") if p.get("min") is not None else d.get("min"))
        max_value = _float_or_none(p.get("max") if p.get("max") is not None else d.get("max"))
        invalid_limits = "invalid_limits" in flags or (
            min_value is not None and max_value is not None and min_value >= max_value
        )
        blocked = set(flags & geometry_blocking_flags)
        if invalid_limits and (nominal is None or nominal <= 0):
            blocked.add("invalid_limits")
        if blocked:
            if did is not None:
                seen_ids.add(did)
            text = raw_text or "dimension"
            rejected.append(f"Ignored OCR dimension {text[:80]!r} for geometry because it is flagged: {', '.join(sorted(blocked))}.")
            continue
        if p.get("is_reference") or p.get("kind") == "REFERENCE":
            continue
        if _DATE_VALUE_RE.fullmatch(raw_text):
            continue
        parsed_thread = parse_thread_callout(raw_text, default_unit=sheet_unit) if (
            _THREAD_RE.search(raw_text) or str(p.get("type") or "").lower() == "thread" or re.match(r"^\s*(?:\d+\s*[xX×-]\s*)?M\d{1,2}(?:\.\d+)?(?:\s|$|-)", raw_text, re.I)
        ) else None
        if _THREAD_RE.search(raw_text) and parsed_thread is None:
            continue
        if parsed_thread is not None:
            source_view_label = str(d.get("view_label") or d.get("view") or (v or {}).get("label") or "").strip()
            source_view_type = str(d.get("view_type") or (v or {}).get("type") or "unknown").lower()
            if re.search(r"\bSECTION\b", source_view_label, re.IGNORECASE):
                source_view_type = "section"
            maj_u = _to_unit(parsed_thread["major_diameter_mm"], "mm", sheet_unit)
            dedup_t = (did or raw_text, (v or {}).get("id"), round(maj_u, 4), "thread_dim")
            if dedup_t in seen_keys:
                continue
            seen_keys.add(dedup_t)
            if did is not None:
                seen_ids.add(did)
            pcd_raw_t = _float_or_none(p.get("pcd_diameter"))
            src_u_t = _norm_unit(d.get("unit") or p.get("unit"), sheet_unit)
            items.append({
                "id": did,
                "cls": "thread_dim",
                "nominal": round(maj_u, 4),
                "source_unit": src_u_t,
                "qty": max(1, int(p.get("qty") or d.get("qty") or parsed_thread.get("qty") or 1)),
                "pcd_diameter": _to_unit(pcd_raw_t, src_u_t, sheet_unit) if pcd_raw_t is not None else None,
                "thread_spec": parsed_thread,
                "text": raw_text,
                "bbox": d.get("bbox"),
                "view": v,
                "view_id": (v or {}).get("id") or d.get("view_id"),
                "view_type": source_view_type,
                "view_label": source_view_label or "unknown",
                "balloon_number": d.get("balloon_number", d.get("balloon")),
                "parsed": p,
            })
            continue
        if invalid_limits:
            rejected.append(
                f"Using the nominal value from OCR dimension {raw_text!r} for geometry despite invalid tolerance limits; verify the tolerance."
            )
        cls_raw = str(d.get("cls") or d.get("type") or "").strip().lower()
        p_type = str(p.get("type") or "").lower()
        if cls_raw in ("diameter_dim", "diameter"):
            cls = "diameter_dim"
        elif cls_raw in ("radius_dim", "radius", "fillet"):
            cls = "radius_dim"
        elif cls_raw in ("chamfer_dim", "chamfer"):
            cls = "chamfer_dim"
        elif cls_raw in ("angle_dim", "angle"):
            cls = "angle_dim"
        elif cls_raw in ("gdt_frame", "surface_finish", "datum_label", "note"):
            continue
        else:
            cls = cls_raw or "linear_dim"
            if p_type == "diameter":
                cls = "diameter_dim"
            elif p_type == "chamfer" and "chamfer" not in cls:
                cls = "chamfer_dim"
            elif p_type == "depth" and cls in ("linear", "linear_dim"):
                cls = "depth"

        src_u = _norm_unit(d.get("unit") or p.get("unit"), sheet_unit)
        if src_u == "deg" or p_type == "angle" or (
            re.search(r"(?:^|\s)\d+(?:\.\d+)?\s*°", raw_text)
            and "chamfer" not in cls
            and not re.search(r"[x×]\s*\d+(?:\.\d+)?\s*°", raw_text, re.IGNORECASE)
        ):
            if "chamfer" not in cls:
                cls = "angle_dim"

        val_raw, val_meta = _resolve_target_value(
            d, p, value_mode="nominal" if invalid_limits else value_mode
        )
        if val_raw is None or float(val_raw) <= 0.0:
            continue
        nom = float(val_raw) if cls == "angle_dim" or "angle" in cls else _to_unit(float(val_raw), src_u, sheet_unit)
        confidence = _float_or_none(d.get("confidence"))
        if nom > 500.0 and confidence is not None and confidence < 0.5:
            if did is not None:
                seen_ids.add(did)
            rejected.append(
                f"Ignored low-confidence OCR dimension {raw_text!r} ({nom:g} {sheet_unit}) for geometry; verify it manually."
            )
            continue
        qty = int(p.get("qty") or d.get("qty") or 1)
        pcd_raw = _float_or_none(p.get("pcd_diameter"))
        pcd_diameter = _to_unit(pcd_raw, src_u, sheet_unit) if pcd_raw is not None else None
        cham_ang = p.get("chamfer_angle") or d.get("chamfer_angle")
        if cham_ang is None and "chamfer" in cls:
            m_ang = re.search(r"(\d+(?:\.\d+)?)\s*°", raw_text)
            if m_ang:
                cham_ang = float(m_ang.group(1))

        dedup_k = (did or raw_text, (v or {}).get("id"), round(nom, 4), cls)
        if dedup_k in seen_keys:
            continue
        seen_keys.add(dedup_k)
        if did is not None:
            seen_ids.add(did)
        source_view_label = str(
            d.get("view_label") or d.get("view") or (v or {}).get("label") or ""
        ).strip()
        source_view_type = str(d.get("view_type") or (v or {}).get("type") or "unknown").lower()
        is_labeled_section = bool(re.search(r"\bSECTION\b", source_view_label, re.IGNORECASE))
        if is_labeled_section:
            source_view_type = "section"
        source_view = v
        if is_labeled_section and v:
            source_view = {**v, "type": "section", "label": source_view_label}

        items.append(
            {
                "id": did,
                "cls": cls,
                "nominal": round(nom, 4),
                "source_unit": src_u,
                "value_meta": val_meta,
                "qty": max(1, qty),
                "pcd_diameter": pcd_diameter,
                "pattern_count": int(p.get("hole_count") or qty) if pcd_diameter is not None else None,
                "pattern_start_angle": _float_or_none(p.get("start_angle_deg")),
                "chamfer_angle": float(cham_ang) if cham_ang is not None else 45.0,
                "text": raw_text,
                "bbox": d.get("bbox"),
                "view": source_view,
                "view_id": (v or {}).get("id") or d.get("view_id"),
                "view_type": source_view_type,
                "view_label": source_view_label or "unknown",
                "balloon_number": d.get("balloon_number", d.get("balloon")),
                "parsed": p,
            }
        )
    return items, view_by_id, rejected


def _extract_turned_features(
    dims: list[dict[str, Any]],
    views: Sequence[dict[str, Any]],
    sheet_unit: str,
    part_cls_info: dict[str, Any] | None = None,
    drawing_text: str = "",
    drawing_tokens: Sequence[dict[str, Any]] | None = None,
    gray: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build ordered CAD features for a rotationally symmetric TURNED part."""
    features: list[dict[str, Any]] = []
    warnings: list[str] = []
    evidence_blob = " ".join(str(x) for x in ((part_cls_info or {}).get("evidence") or []))
    pulley_part = bool(re.search(r"\bPULLEY\b", evidence_blob + " " + drawing_text, re.I))
    gage_callout = re.search(
        r"OVER\s*[ØÃ˜]?\s*(\d+(?:\.\d+)?)\s*GAGE\s*BALL\s*[ØÃ˜]?\s*(\d+(?:\.\d+)?)",
        drawing_text,
        re.I,
    )
    if gage_callout is None:
        gage_callout = re.search(
            r"OVER.{0,20}?(\d+(?:\.\d+)?)\s*GAGE\s*BALL.{0,20}?(\d+(?:\.\d+)?)",
            drawing_text,
            re.I,
        )
    gage_measurements = (
        {
            round(float(value), 3)
            for value in gage_callout.groups()
            if value is not None
        }
        if gage_callout
        else set()
    )
    drawing_tokens = list(drawing_tokens or [])
    if pulley_part:
        recovered_od = _recover_pulley_top_view_diameter(
            dims, views, gray, sheet_unit, gage_measurements, warnings
        )
        if recovered_od is not None:
            dims.append(recovered_od)
        outer_diameter_hint = max(
            (
                float(dim["nominal"])
                for dim in dims
                if "diam" in str(dim.get("cls") or "")
                and round(float(dim["nominal"]), 3) not in gage_measurements
                and not _TURNED_NON_PROFILE_RE.search(str(dim.get("text") or ""))
            ),
            default=0.0,
        )
        if outer_diameter_hint > 0.0:
            recovered_lengths = _recover_pulley_section_lengths(
                dims,
                views,
                drawing_tokens,
                sheet_unit,
                outer_diameter_hint,
            )
            dims.extend(recovered_lengths)
    gage_anchors = [
        token.get("bbox") for token in drawing_tokens
        if re.search(r"\b(?:GAGE|BALL|OVER)\b", str(token.get("text") or ""), re.I)
        and len(token.get("bbox") or []) >= 4
    ]
    for dim in dims:
        if "diam" not in dim["cls"] or not isinstance(dim.get("bbox"), (list, tuple)) or len(dim["bbox"]) < 4:
            continue
        db = dim["bbox"]
        dcx, dcy = float(db[0]) + float(db[2]) / 2.0, float(db[1]) + float(db[3]) / 2.0
        if any(
            math.hypot(dcx - (float(b[0]) + float(b[2]) / 2.0), dcy - (float(b[1]) + float(b[3]) / 2.0)) <= 190.0
            for b in gage_anchors
        ):
            gage_measurements.add(round(float(dim["nominal"]), 3))

    diam_dims = [
        d for d in dims
        if (
            "diam" in d["cls"]
            or d["text"].lstrip().startswith(("Ø", "⌀", "ø", "∅"))
            or (_ISO_HOLE_FIT_RE.search(d["text"]) and d["nominal"] >= 2.0)
        )
        and not _TURNED_NON_PROFILE_RE.search(d["text"])
        and not _THREAD_RE.search(d["text"])
        and not any(abs(d["nominal"] - g) <= 0.02 for g in gage_measurements)
    ]
    lin_dims = [
        d for d in dims
        if d["cls"] in ("linear", "linear_dim", "depth")
        and not _ISO_HOLE_FIT_RE.search(d["text"])
        and not _TURNED_NON_PROFILE_RE.search(d["text"])
    ]

    if pulley_part and diam_dims:
        largest_explicit_diameter = max(d["nominal"] for d in diam_dims)
        minimum_diameter_dims = [
            d for d in lin_dims
            if d["view_type"] == "section"
            and d["qty"] >= 2
            and d["nominal"] > largest_explicit_diameter * 1.15
            and re.search(r"\bMIN(?:IMUM)?\b", d["text"], re.I)
        ]
        if minimum_diameter_dims:
            diameter_dim = max(minimum_diameter_dims, key=lambda d: d["nominal"])
            promoted = dict(diameter_dim)
            promoted["cls"] = "diameter_dim"
            promoted["text"] = f"inferred pulley diameter from {diameter_dim['text']}"
            promoted["pulley_diameter_inferred"] = True
            diam_dims.append(promoted)
            lin_dims = [d for d in lin_dims if d.get("id") != diameter_dim.get("id")]
            warnings.append(
                f"Interpreted repeated section minimum callout {diameter_dim['text']!r} as the pulley outer diameter because OCR omitted the diameter symbol; confirm."
            )

    # Pulley end views often lose the diameter symbol during OCR. A top-view
    # envelope larger than the known bore is a strong outer-diameter candidate.
    promoted_linear_ids: set[Any] = set()
    if pulley_part and diam_dims:
        inner_max = max(d["nominal"] for d in diam_dims)
        top_envelopes = [
            d for d in lin_dims
            if d["view_type"] == "top" and d["nominal"] > inner_max * 1.25
        ]
        if top_envelopes:
            envelope = max(top_envelopes, key=lambda d: d["nominal"])
            promoted = dict(envelope)
            promoted["cls"] = "diameter_dim"
            promoted["text"] = f"inferred diameter from top-view envelope: {envelope['text']}"
            diam_dims.append(promoted)
            promoted_linear_ids.add(envelope.get("id"))
            warnings.append("Promoted a large top-view pulley envelope to an outer diameter after OCR omitted its diameter symbol; confirm the callout.")
            lin_dims = [d for d in lin_dims if d.get("id") not in promoted_linear_ids]

    # Groove pitch is commonly called out as N x pitch (N spaces produce N+1
    # grooves). Keep this separate from shallow counterbore depth matching.
    groove_pitch_dims: list[dict[str, Any]] = []
    if pulley_part:
        for d in dims:
            if d["cls"] not in ("linear", "linear_dim"):
                continue
            if d["qty"] >= 3 and 1.0 <= d["nominal"] <= 10.0 and re.search(r"\b\d+\s*[xX]\s*\d", d["text"]):
                groove_pitch_dims.append(d)
        repeated_section_dims = [
            d for d in lin_dims
            if d["view_type"] == "section" and d["qty"] >= 2
            and d.get("id") not in {g.get("id") for g in groove_pitch_dims}
        ]
        if repeated_section_dims:
            warnings.append("Repeated pulley section dimensions were not assigned to hub/shoulder geometry because their direction is ambiguous; review those callouts.")
    cham_dims = [d for d in dims if "chamfer" in d["cls"]]
    fillet_dims = [d for d in dims if "radius" in d["cls"] or "fillet" in d["cls"]]

    # Some annular spacer drawings dimension the end profile with radii rather
    # than diameter symbols (for example R88.2 / R91.8). Only reinterpret a
    # paired, near-size radius set when the drawing itself identifies a hollow
    # turned component; ordinary fillets remain fillets.
    ev_blob = evidence_blob
    ring_title = bool(re.search(r"\b(?:SPACER|SLEEVE|BUSHING|COLLAR|RING|WASHER)\b", evidence_blob, re.I))
    radius_envelopes = sorted(
        [d for d in fillet_dims if d["cls"] == "radius_dim" and d["nominal"] >= 20.0],
        key=lambda d: d["nominal"],
    )
    promoted_radius_ids: set[Any] = set()
    if not diam_dims and ring_title and len(radius_envelopes) >= 2:
        inner_r, outer_r = radius_envelopes[-2:]
        if inner_r["nominal"] / outer_r["nominal"] >= 0.75:
            for radius_dim in (inner_r, outer_r):
                promoted = dict(radius_dim)
                promoted["cls"] = "diameter_dim"
                promoted["nominal"] = round(radius_dim["nominal"] * 2.0, 4)
                promoted["text"] = f"derived from {radius_dim['text']}"
                diam_dims.append(promoted)
                promoted_radius_ids.add(radius_dim.get("id"))
            warnings.append(
                "Used the paired end-profile radii as inner/outer diameters for the titled hollow turned part; confirm this interpretation."
            )
            fillet_dims = [d for d in fillet_dims if d.get("id") not in promoted_radius_ids]

    section_dims = [d for d in dims if d["view_type"] == "section" or _CBORE_RE.search(d["text"])]
    has_section = any(v.get("type") == "section" for v in views) or any(
        d.get("view_type") == "section" for d in dims
    )

    # 1. Outer cylinder (largest OD nominal across non-reference diameter dims)
    # Some drawings print an OD as a plain linear value even when the title/view
    # clearly identifies a spacer or sleeve. Preserve the ability to build a
    # reviewable approximation from the two largest distinct envelope values.
    estimated_outer = not bool(diam_dims)
    if estimated_outer:
        ordered_envelope = sorted(lin_dims, key=lambda d: -d["nominal"])
        unique_envelope: list[dict[str, Any]] = []
        for candidate in ordered_envelope:
            if not any(abs(candidate["nominal"] - seen["nominal"]) <= 1e-3 for seen in unique_envelope):
                unique_envelope.append(candidate)
        if len(unique_envelope) >= 2:
            od_dim = unique_envelope[0]
            fallback_length_dim = unique_envelope[1]
            warnings.append(
                f"Outer diameter was not explicitly dimensioned; estimated Ã˜{od_dim['nominal']:g} and length {fallback_length_dim['nominal']:g} {sheet_unit} from the two largest linear dimensions. Confirm before manufacture."
            )
        else:
            envelopes = _measured_view_envelopes(views)
            if not envelopes:
                od_est = unique_envelope[0]["nominal"] if unique_envelope else None
                axial_est = unique_envelope[1]["nominal"] if len(unique_envelope) >= 2 else None
                scale_note = "from available linear dimensions only; no calibrated view scale was available"
            else:
                od_est = max(short for _, short, _ in envelopes)
                axial_est = max((long for long, short, _ in envelopes if long > short * 1.12), default=0.0)
                if unique_envelope:
                    od_est = max(od_est, unique_envelope[0]["nominal"])
                if axial_est <= 0:
                    axial_est = next((d["nominal"] for d in unique_envelope if d["nominal"] < od_est), None)
                scale_note = "using calibrated view geometry"
            od_dim = {
                "nominal": od_est, "cls": "estimated_geometry", "text": "view envelope estimate",
                "id": None, "view_id": None, "view_label": "geometry envelope", "characteristic": "",
            }
            fallback_length_dim = {"nominal": axial_est, "cls": "estimated_geometry", "text": "view envelope estimate"}
            if od_est is None or axial_est is None:
                warnings.append(
                    f"Turned-part envelope is incomplete; extracted dimensions are insufficient to establish both diameter and length {scale_note}. Add or correct dimensions before generating CAD."
                )
            else:
                warnings.append(
                    f"No explicit turned-part dimensions were usable; estimated Ã˜{od_est:g} x {axial_est:g} {sheet_unit} {scale_note}. Confirm before manufacture."
                )
    else:
        od_dim = max(diam_dims, key=lambda d: d["nominal"])
    od_val = _float_or_none(od_dim.get("nominal"))

    # Orientation sanity check for tall vertical non-pulley section/front views (e.g. SPACER 49.5 tall x 34 wide):
    # only re-orient when the callout itself is drawn vertically (`od_is_vertical`) and matches view height.
    if od_val is not None and not estimated_outer and not pulley_part and len(lin_dims) >= 1:
        for view in views:
            if view.get("ignore_for_inspection") or view.get("type") not in ("section", "front"):
                continue
            scale_v = view.get("scale") or {}
            rb_v = view.get("real_bbox_units") or {}
            pw_v = _float_or_none(rb_v.get("part_width"))
            ph_v = _float_or_none(rb_v.get("part_height"))
            if not scale_v.get("calibrated") or not pw_v or not ph_v or ph_v <= pw_v * 1.15:
                continue
            od_box_v = od_dim.get("bbox") or []
            od_is_vertical = len(od_box_v) >= 4 and od_box_v[3] > od_box_v[2] * 1.25
            if od_is_vertical and abs(od_val - ph_v) <= 0.14 * ph_v and pw_v < od_val * 0.88:
                alt_dias = [d for d in diam_dims if d is not od_dim]
                width_cands = [
                    d for d in (alt_dias + lin_dims)
                    if d is not od_dim and abs(d["nominal"] - pw_v) <= 0.35 * pw_v and d["nominal"] < od_val * 0.88
                ]
                chosen_pool = alt_dias or width_cands
                if chosen_pool:
                    better_od = max(chosen_pool, key=lambda d: d["nominal"])
                    lin_dims = [od_dim, *lin_dims]
                    diam_dims = alt_dias
                    od_dim = better_od
                    od_val = _float_or_none(od_dim.get("nominal"))
                    warnings.append(
                        f"Re-oriented vertical callout ({lin_dims[0]['nominal']:g} {sheet_unit}) as axial length and used Ø{od_val:g} {sheet_unit} matching vertical view."
                    )
                    break
    circular_envelopes: list[tuple[Any, float]] = []
    for view in views:
        if view.get("ignore_for_inspection") or view.get("type") not in ("front", "top", "side"):
            continue
        scale = view.get("scale") or {}
        signals = view.get("geometry_signals") or {}
        real_box = view.get("real_bbox_units") or {}
        part_width = _float_or_none(real_box.get("part_width"))
        part_height = _float_or_none(real_box.get("part_height"))
        if (
            not scale.get("calibrated")
            or not (signals.get("has_outer_circle") or int(signals.get("concentric_groups") or 0) > 0)
            or part_width is None
            or part_height is None
            or min(part_width, part_height) <= 0
            or max(part_width, part_height) / min(part_width, part_height) > 1.35
        ):
            continue
        circular_envelopes.append((view.get("id"), max(part_width, part_height)))

    geometry_od_estimated = False
    circle_view_diameter = max(circular_envelopes, key=lambda item: item[1]) if circular_envelopes else None
    explicit_od_on_circle_view = bool(
        circle_view_diameter
        and any(
            d.get("view_id") == circle_view_diameter[0]
            and abs(d["nominal"] - circle_view_diameter[1]) <= 0.10 * circle_view_diameter[1]
            for d in diam_dims
        )
    )
    if (
        circle_view_diameter
        and not explicit_od_on_circle_view
        and circle_view_diameter[1] > od_val * 1.05
    ):
        od_val = circle_view_diameter[1]
        od_dim = {
            "nominal": od_val,
            "cls": "estimated_geometry",
            "text": "calibrated circular-view envelope",
            "id": None,
            "view_id": None,
            "view_label": "circular view geometry",
            "characteristic": "calibrated circular-view envelope",
        }
        geometry_od_estimated = True
        warnings.append(
            f"Estimated outer diameter as {od_val:g} {sheet_unit} from a calibrated circular view because the largest extracted diameter was smaller; confirm before manufacture."
        )

    # Choose overall length (exclude clear shallow depths < 30% of max length when larger linear exists)
    axial_candidates = [
        d for d in lin_dims
        if d["cls"] != "depth" and not _CBORE_RE.search(d["text"])
        and (not estimated_outer or d["nominal"] < od_val - 1e-3)
    ]
    if pulley_part:
        groove_pitch_ids = {g.get("id") for g in groove_pitch_dims}
        axial_section_dims = [
            d for d in axial_candidates
            if d["view_type"] == "section"
            and d.get("id") not in groove_pitch_ids
            and int(d.get("qty") or 1) == 1
        ]
        if axial_section_dims:
            explicit_length_dims = [
                d for d in axial_section_dims
                if d.get("pulley_axial_envelope_candidate")
                or d.get("tol_plus") is not None
                or d.get("tol_minus") is not None
                or re.search(
                    r"(?:±|\+/-|[+\-]?\s*\d+(?:[.,]\d+)?\s*/\s*[+\-]?\s*\d+(?:[.,]\d+)?|\s-\s*\d+(?:[.,]\d+)?)",
                    d["text"],
                )
            ]
            axial_candidates = explicit_length_dims or axial_section_dims
    if estimated_outer and len(unique_envelope) < 2:
        axial_candidates = []
    if not axial_candidates and lin_dims and not (estimated_outer and len(unique_envelope) < 2):
        axial_candidates = lin_dims
    if not axial_candidates and estimated_outer and len(unique_envelope) < 2:
        length_dim = fallback_length_dim
        length_val = _float_or_none(fallback_length_dim.get("nominal"))
    elif not axial_candidates:
        warnings.append(f"Missing overall length dimension for outer_cylinder ({od_val:g} {sheet_unit}).")
        length_val: Optional[float] = None
        length_dim: Optional[dict[str, Any]] = None
    else:
        length_dim = max(axial_candidates, key=lambda d: d["nominal"])
        length_val = length_dim["nominal"]

    outer_feat: dict[str, Any] = {
        "type": "outer_cylinder",
        "diameter": od_val,
        "length": length_val,
        "unit": sheet_unit,
        **_provenance(od_dim, od_dim.get("view")),
    }
    if estimated_outer or geometry_od_estimated:
        outer_feat["estimated"] = True
        outer_feat["confidence"] = 0.55 if geometry_od_estimated else 0.38
    if od_dim.get("pulley_diameter_inferred"):
        outer_feat["estimated"] = True
        outer_feat["confidence"] = 0.62
        outer_feat["diameter_inferred"] = True
    if length_dim is not None:
        outer_feat["length_source_dim_id"] = length_dim.get("id")
        outer_feat["length_source_text"] = length_dim.get("text")
        if length_dim.get("pulley_axial_envelope_candidate"):
            warnings.append(
                f"Recovered overall pulley axial dimension {length_val:g} {sheet_unit} from a section-view OCR token."
            )
    features.append(outer_feat)
    if od_val is None:
        warnings.append("Missing outer_cylinder diameter; cannot generate turned CAD.")
        if length_val is None:
            warnings.append("Missing outer_cylinder length; cannot generate turned CAD.")
        return features, warnings

    # 2. Classify internal features (preferring section views when available!)
    smaller_diams = [d for d in diam_dims if d is not od_dim and d["nominal"] < od_val - 1e-4]
    # Deduplicate identical inner diameters reported across both end view & section view (prefer section view provenance!)
    inner_by_val: dict[float, dict[str, Any]] = {}
    for d in smaller_diams:
        key = round(d["nominal"], 3)
        prev = inner_by_val.get(key)
        if prev is None or (d["view_type"] == "section" and prev["view_type"] != "section"):
            inner_by_val[key] = d
    unique_smaller = sorted(inner_by_val.values(), key=lambda d: d["nominal"])

    # Candidate shallow depths for counterbores (e.g. "2x 3 ±0.1", "depth", or small linear dim with qty matching counterbore)
    depth_candidates = [
        d for d in lin_dims
        if d is not length_dim
        and d.get("id") not in {g.get("id") for g in groove_pitch_dims}
        and (
            d["cls"] == "depth"
            or _CBORE_RE.search(d["text"])
            or (
                length_val is not None
                and d["nominal"] <= 0.35 * length_val
                and (d["qty"] >= 2 or sheet_unit != "mm" or d["nominal"] > 0.35)
            )
        )
    ]

    used_depth_ids: set[Any] = set()
    cbore_entries: list[dict[str, Any]] = []
    thru_candidates: list[dict[str, Any]] = []
    step_candidates: list[dict[str, Any]] = []

    ev_blob = evidence_blob
    hollow_part_clue = bool(re.search(r"\b(?:SPACER|SLEEVE|BUSHING|COLLAR|RING|WASHER|CONCENTRIC)\b", ev_blob, re.I))
    has_multi_qty_diam = any(x["qty"] >= 2 or _CBORE_RE.search(x["text"]) for x in unique_smaller)

    for d in unique_smaller:
        in_section = (d["view_type"] == "section") or not has_section
        has_inline_depth = _CBORE_RE.search(d["text"])
        m_dp = _DEPTH_EXTRACT_RE.search(d["text"])

        if has_inline_depth and m_dp:
            cbore_entries.append({
                "dim": d,
                "depth": float(m_dp.group(1)),
                "depth_dim": d,
            })
            continue

        # Check matching qty=2 / section shallow depth dim for counterbore!
        matched_depth = None
        if (has_section and in_section) or d["qty"] >= 2 or (has_section and len(unique_smaller) >= 2 and d != unique_smaller[0]):
            # Prefer depth with identical qty (e.g. 2x Ø17.5 with 2x 3)
            for dep in depth_candidates:
                if dep.get("id") in used_depth_ids and dep.get("id") is not None:
                    continue
                if d["qty"] >= 2 and dep["qty"] == d["qty"]:
                    matched_depth = dep
                    break
            # Secondary match: explicit depth/cbore keyword in same section view when multiple inner diameters exist
            if matched_depth is None and (d["qty"] >= 2 or len(unique_smaller) >= 2) and in_section and has_section:
                for dep in depth_candidates:
                    if dep.get("id") in used_depth_ids and dep.get("id") is not None:
                        continue
                    if dep["view_id"] == d["view_id"] and (dep["cls"] == "depth" or _CBORE_RE.search(dep["text"]) or (len(unique_smaller) >= 2 and d is not unique_smaller[0])):
                        matched_depth = dep
                        break

        smallest_end_bore = (
            d is unique_smaller[0]
            and d["qty"] == 1
            and d["view_type"] != "detail"
            and (
                (has_section and in_section)
                or (has_section and (hollow_part_clue or has_multi_qty_diam or d["view_type"] == "front"))
                or (not has_section and hollow_part_clue)
            )
        )
        if matched_depth is not None:
            if matched_depth.get("id") is not None:
                used_depth_ids.add(matched_depth.get("id"))
            cbore_entries.append({"dim": d, "depth": matched_depth["nominal"], "depth_dim": matched_depth})
        elif _THRU_RE.search(d["text"]) or smallest_end_bore:
            thru_candidates.append(d)
        elif d["qty"] >= 2 and in_section:
            # Explicit 2x internal/end diameter without matched depth -> counterbore with missing depth warning
            cbore_entries.append({"dim": d, "depth": None, "depth_dim": None})
        elif in_section and not has_section and hollow_part_clue:
            thru_candidates.append(d)
        else:
            step_candidates.append(d)

    # Emit through holes (smallest straight internal bore when in section / concentric tube)
    for d in thru_candidates:
        features.append(
            {
                "type": "through_hole",
                "diameter": d["nominal"],
                "qty": 1,
                "unit": sheet_unit,
                **_provenance(d, d.get("view")),
            }
        )

    # Emit counterbores
    for cb in cbore_entries:
        d = cb["dim"]
        dep_val = cb["depth"]
        depth_dim_ref = cb["depth_dim"]
        depth_estimated = False
        qty = d["qty"]
        at = "both_ends" if qty == 2 else ("top" if qty == 1 else f"{qty}_locations")
        if (
            dep_val is None
            and at == "both_ends"
            and len(cbore_entries) == 1
            and length_val is not None
            and d["view_type"] == "section"
            and bool(thru_candidates)
        ):
            unmatched_section_lands = [
                dim for dim in lin_dims
                if dim.get("view_id") == d.get("view_id")
                and dim.get("view_type") == "section"
                and dim.get("id") != (length_dim or {}).get("id")
                and dim.get("id") not in used_depth_ids
                and dim.get("id") not in {g.get("id") for g in groove_pitch_dims}
                and dim["cls"] != "depth"
                and not _CBORE_RE.search(dim["text"])
                and 0.15 * length_val < dim["nominal"] < length_val - 0.5
            ]
            if len(unmatched_section_lands) == 1:
                land_dim = unmatched_section_lands[0]
                dep_val = round((length_val - float(land_dim["nominal"])) / 2.0, 4)
                depth_dim_ref = land_dim
                depth_estimated = True
                if land_dim.get("id") is not None:
                    used_depth_ids.add(land_dim.get("id"))
        feat_cb: dict[str, Any] = {
            "type": "counterbore",
            "diameter": d["nominal"],
            "depth": dep_val,
            "qty": qty,
            "at": at,
            "unit": sheet_unit,
            **_provenance(d, d.get("view")),
        }
        if depth_dim_ref is not None:
            feat_cb["depth_source_dim_id"] = depth_dim_ref.get("id")
            feat_cb["depth_source_text"] = depth_dim_ref.get("text")
        if depth_estimated:
            feat_cb["depth_association_estimated"] = True
            warnings.append(
                f"Symmetric counterbore Ø{d['nominal']:g} depth ({dep_val:g} {sheet_unit} per end) was derived from overall width {length_val:g} minus center land {depth_dim_ref['nominal']:g} {sheet_unit}; confirm before manufacture."
            )
        elif dep_val is None:
            warnings.append(f"Counterbore Ø{d['nominal']:g} ({qty}x) is missing explicit depth dimension.")
        features.append(feat_cb)

    # Emit external OD steps (if any smaller non-bore diameter + step length exists)
    unused_steps = [ld for ld in depth_candidates if ld.get("id") not in used_depth_ids]
    inferred_center_step_length = None
    if pulley_part and len(step_candidates) == 1 and length_val is not None:
        step_dim = step_candidates[0]
        if step_dim["view_type"] == "section":
            section_lengths = [
                dim for dim in lin_dims
                if dim.get("view_id") == step_dim.get("view_id")
                and dim.get("view_type") == "section"
                and dim.get("id") != (length_dim or {}).get("id")
                and dim.get("id") not in {g.get("id") for g in groove_pitch_dims}
                and dim["cls"] != "depth"
                and not _CBORE_RE.search(dim["text"])
                and 0.35 < dim["nominal"] < length_val
            ]
            if len(section_lengths) == 1:
                inferred_center_step_length = section_lengths[0]

    for idx_s, sd in enumerate(step_candidates):
        step_len = unused_steps[idx_s]["nominal"] if idx_s < len(unused_steps) else None
        step_length_dim = unused_steps[idx_s] if idx_s < len(unused_steps) else None
        centered_length_inferred = False
        if step_len is None and inferred_center_step_length is not None:
            step_length_dim = inferred_center_step_length
            step_len = step_length_dim["nominal"]
            centered_length_inferred = True
        if step_len is None:
            warnings.append(f"Step diameter Ø{sd['nominal']:g} missing associated axial shoulder length.")
        step_feature = {
                "type": "step",
                "diameter": sd["nominal"],
                "length": step_len,
                "qty": sd["qty"],
                "unit": sheet_unit,
                **_provenance(sd, sd.get("view")),
            }
        if centered_length_inferred:
            step_feature.update({
                "at": "center",
                "length_source_dim_id": step_length_dim.get("id"),
                "length_source_text": step_length_dim.get("text"),
                "length_association_estimated": True,
            })
            warnings.append(
                f"Centered Ø{sd['nominal']:g} step length was associated with the only unmatched section length {step_len:g} {sheet_unit}; confirm before manufacture."
            )
        features.append(step_feature)

    if groove_pitch_dims:
        pitch_dim = max(groove_pitch_dims, key=lambda d: d["qty"])
        count = int(pitch_dim["qty"]) + 1
        angle_candidates = [d for d in dims if d["cls"] == "angle_dim" and d["view_type"] == "detail"]
        if not angle_candidates and pitch_dim.get("view_id") is not None:
            same_view_angles = [
                d for d in dims
                if d["cls"] == "angle_dim" and d.get("view_id") == pitch_dim.get("view_id")
            ]
            primary_angles = [
                d for d in same_view_angles
                if re.fullmatch(r"\s*\d+\s*", str(d.get("balloon_number") or ""))
            ]
            if len(primary_angles) == 1:
                angle_candidates = primary_angles
            elif len(same_view_angles) == 1:
                angle_candidates = same_view_angles
        angle_value: float | None = None
        angle_source: dict[str, Any] | None = None
        angle_inferred = False
        if not angle_candidates:
            repeated_detail_angles = [
                d for d in dims
                if d["cls"] in ("linear", "linear_dim")
                and d["view_type"] == "detail"
                and int(d.get("qty") or 1) == count
                and 15.0 <= d["nominal"] <= 90.0
                and re.search(r"\b\d+\s*[xX]\s*\d", d["text"])
            ]
            if repeated_detail_angles:
                angle_source = max(repeated_detail_angles, key=lambda d: d["nominal"])
                angle_value = float(angle_source["nominal"])
                angle_inferred = True
                warnings.append(
                    f"Inferred a {angle_value:g} degree groove angle from repeated pulley detail callout {angle_source['text']!r} after OCR omitted the angle symbol; confirm."
                )
        for angle_dim in angle_candidates:
            box = angle_dim.get("bbox")
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            cx, cy = float(box[0]) + float(box[2]) / 2.0, float(box[1]) + float(box[3]) / 2.0
            nearby: list[tuple[float, float]] = []
            balloon = _float_or_none(angle_dim.get("balloon_number"))
            for token in drawing_tokens or []:
                tb = token.get("bbox") or []
                match = re.fullmatch(r"\s*(\d{2,3}(?:\.\d+)?)\s*(?:°|Â°)?\s*", str(token.get("text") or ""))
                if not match or len(tb) < 4:
                    continue
                value = float(match.group(1))
                if not 15.0 <= value <= 90.0 or (balloon is not None and abs(value - balloon) < 1e-6):
                    continue
                tx, ty = float(tb[0]) + float(tb[2]) / 2.0, float(tb[1]) + float(tb[3]) / 2.0
                is_unlinked_bare_callout = any(
                    other is not angle_dim
                    and other["cls"] in ("linear", "linear_dim")
                    and re.fullmatch(r"\s*\d{1,3}\s*", str(other["text"]))
                    and abs(float(other["nominal"]) - value) < 1e-6
                    and len(other.get("bbox") or []) >= 4
                    and math.hypot(
                        tx - (float(other["bbox"][0]) + float(other["bbox"][2]) / 2.0),
                        ty - (float(other["bbox"][1]) + float(other["bbox"][3]) / 2.0),
                    ) <= max(12.0, 0.5 * max(float(other["bbox"][2]), float(other["bbox"][3])))
                    for other in dims
                )
                if is_unlinked_bare_callout:
                    continue
                distance = math.hypot(tx - cx, ty - cy)
                if distance <= max(120.0, 2.0 * max(float(box[2]), float(box[3]))):
                    nearby.append((distance, value))
            if nearby:
                _, angle_value = min(nearby)
                angle_source = angle_dim
                break
            parsed_angle = angle_dim["nominal"]
            if balloon is None or abs(parsed_angle - balloon) > 1e-6:
                angle_value = parsed_angle
                angle_source = angle_dim
                break

        pitch = float(pitch_dim["nominal"])
        groove: dict[str, Any] = {
            "type": "groove_pattern",
            "count": count,
            "pitch": pitch,
            "angle": angle_value,
            "depth": None,
            "unit": sheet_unit,
            **_provenance(pitch_dim, pitch_dim.get("view")),
        }
        if angle_value is not None and length_val is not None:
            # The sheet gives pitch and flank angle but no groove depth. Estimate
            # a visible V cut from the pitch and keep the assumption explicit.
            depth = round(pitch * 0.7, 4)
            groove["depth"] = depth
            groove["depth_estimated"] = True
            groove["confidence"] = 0.55
            groove["axial_start"] = round(max(0.0, (float(length_val) - (count - 1) * pitch) / 2.0), 4)
            groove["angle_source_dim_id"] = angle_source.get("id") if angle_source else None
            groove["angle_inferred"] = angle_inferred
            groove["angle_source_text"] = angle_source.get("text") if angle_source else None
            warnings.append(
                f"Generated {count} pulley grooves at {pitch:g} {sheet_unit} pitch; depth {depth:g} {sheet_unit} is estimated because the drawing has no explicit groove-depth dimension."
            )
        else:
            warnings.append("Detected a pulley groove pitch, but could not resolve a reliable groove angle and axial envelope; groove geometry needs review.")
        features.append(groove)

    # 2b. ISO 68-1 / Unified Threads & DIN 6885 Keyways on TURNED parts
    thread_dims = [d for d in dims if d["cls"] == "thread_dim" and d.get("thread_spec")]
    existing_bore_d = max(
        (float(f["diameter"]) for f in features if f.get("type") == "through_hole" and f.get("diameter")),
        default=0.0,
    )
    for td in thread_dims:
        ts = td["thread_spec"]
        maj_u = _to_unit(float(ts["major_diameter_mm"]), "mm", sheet_unit)
        pitch_u = _to_unit(float(ts["pitch_mm"]), "mm", sheet_unit)
        tap_u = _to_unit(float(ts["internal_minor_diameter_mm"]), "mm", sheet_unit)
        dep_u = _to_unit(float(ts["depth_mm"]), "mm", sheet_unit) if ts.get("depth_mm") is not None else None
        if td["qty"] >= 2 and td.get("pcd_diameter") and od_val and td["pcd_diameter"] < od_val:
            features.append({
                "type": "hole_pattern",
                "shape": "tapped",
                "pattern_type": "pcd",
                "pcd_diameter": td["pcd_diameter"],
                "hole_count": td["qty"],
                "diameter": maj_u,
                "major_diameter": maj_u,
                "pitch": pitch_u,
                "tap_drill_diameter": tap_u,
                "designation": ts.get("designation"),
                "through": True if ts.get("through") else (dep_u is None),
                "depth": None if ts.get("through") else dep_u,
                "qty": td["qty"],
                "unit": sheet_unit,
                **_provenance(td, td.get("view")),
            })
        elif ts.get("is_internal") is True and od_val and maj_u < od_val - 0.5 and existing_bore_d < maj_u * 0.98:
            features.append({
                "type": "tapped_hole",
                "designation": ts.get("designation"),
                "standard": ts.get("standard"),
                "major_diameter": maj_u,
                "pitch": pitch_u,
                "tap_drill_diameter": tap_u,
                "position": [0.0, 0.0],
                "through": True if ts.get("through") else (dep_u is None),
                "depth": None if ts.get("through") else dep_u,
                "qty": 1,
                "unit": sheet_unit,
                **_provenance(td, td.get("view")),
            })
            if ts.get("pitch_inferred"):
                warnings.append(
                    f"Inferred ISO coarse pitch {ts['pitch_mm']:g} mm for internal thread {ts['designation']}; confirm pitch."
                )

    combined_text_for_kw = " | ".join([drawing_text, *(str(t.get("text") or "") for t in (drawing_tokens or []))])
    if re.search(r"\b(?:KEY\s*WAY|KEY\s*SEAT|DIN\s*6885)\b", combined_text_for_kw, re.I):
        ref_mm = _to_unit(existing_bore_d if existing_bore_d > 0 else (od_val or 0.0), sheet_unit, "mm")
        kw_info = parse_keyway_callout(
            combined_text_for_kw,
            reference_diameter_mm=ref_mm if ref_mm > 0 else None,
            is_hub=existing_bore_d > 0,
            default_unit=sheet_unit,
        )
        if kw_info:
            kw_w = _to_unit(float(kw_info["width_mm"]), "mm", sheet_unit)
            kw_d = _to_unit(float(kw_info["depth_mm"]), "mm", sheet_unit)
            kw_feat: dict[str, Any] = {
                "type": "keyway",
                "width": kw_w,
                "depth": kw_d,
                "location": kw_info["location"],
                "standard": kw_info["standard"],
                "unit": sheet_unit,
                "source_text": "drawing keyway specification",
            }
            if kw_info.get("depth_estimated"):
                kw_feat["estimated"] = True
                kw_feat["confidence"] = 0.72
                warnings.append(
                    f"Keyway depth {kw_d:g} {sheet_unit} was resolved from {kw_info['standard']} for width {kw_w:g} {sheet_unit}; confirm before manufacture."
                )
            features.append(kw_feat)

    # 3. Chamfers & fillets (applied last in build3d)
    for ch in cham_dims:
        features.append(
            {
                "type": "chamfer",
                "size": ch["nominal"],
                "angle": ch["chamfer_angle"],
                "qty": ch["qty"],
                "at": "both_ends" if ch["qty"] >= 2 else "one_end",
                "unit": sheet_unit,
                **_provenance(ch, ch.get("view")),
            }
        )
    for fl in fillet_dims:
        features.append(
            {
                "type": "fillet",
                "radius": fl["nominal"],
                "qty": fl["qty"],
                "unit": sheet_unit,
                **_provenance(fl, fl.get("view")),
            }
        )

    return features, warnings


def _extract_prismatic_features(
    dims: list[dict[str, Any]],
    views: Sequence[dict[str, Any]],
    gray: np.ndarray | None,
    sheet_unit: str,
    *,
    source_path: str | Path | None = None,
    sheet_size: Sequence[float] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build ordered CAD features for a PRISMATIC plate/block/bracket part."""
    features: list[dict[str, Any]] = []
    warnings: list[str] = []

    lin_dims = sorted(
        [d for d in dims if d["cls"] in ("linear", "linear_dim") and not _CBORE_RE.search(d["text"])],
        key=lambda d: -d["nominal"],
    )
    depth_dims = [d for d in dims if d["cls"] == "depth"]
    diam_dims = [d for d in dims if "diam" in d["cls"]]
    thread_dims = [d for d in dims if d["cls"] == "thread_dim" and d.get("thread_spec")]
    cham_dims = [d for d in dims if "chamfer" in d["cls"]]
    fillet_dims = [d for d in dims if "radius" in d["cls"] or "fillet" in d["cls"]]

    # Explicit thickness keyword ("THICKNESS10", "10 THK") wins immediately when present
    explicit_thk = [d for d in lin_dims if (d.get("parsed") or {}).get("is_thickness")]

    # Deduplicate same-value dimensions only within matching view+orientation, so square faces (e.g. 80x80) keep both axes!
    distinct_vals: list[dict[str, Any]] = []
    seen_axis_vals: set[tuple[Any, float, str]] = set()
    for d in lin_dims:
        bb = d.get("bbox")
        v = d.get("view") or {}
        vb = v.get("bbox")
        axis_tag = "u"
        if isinstance(bb, (list, tuple)) and len(bb) >= 4 and isinstance(vb, (list, tuple)) and len(vb) >= 4:
            dcx = bb[0] + bb[2] / 2.0
            dcy = bb[1] + bb[3] / 2.0
            vx_c = vb[0] + vb[2] / 2.0
            vy_c = vb[1] + vb[3] / 2.0
            # Vertical dimension text stands left/right of view center; horizontal sits above/below
            rel_x = abs(dcx - vx_c) / max(1.0, float(vb[2]))
            rel_y = abs(dcy - vy_c) / max(1.0, float(vb[3]))
            axis_tag = "Y" if rel_x > rel_y else "X"
        k_ax = (d.get("view_id"), round(d["nominal"], 3), axis_tag)
        if k_ax in seen_axis_vals:
            continue
        # Also skip cross-view exact-value duplicates unless a single view holds two orthogonal ones (square face)
        same_nom_in_other = [x for x in distinct_vals if abs(x["nominal"] - d["nominal"]) <= 1e-3]
        if same_nom_in_other and all(x.get("view_id") != d.get("view_id") for x in same_nom_in_other):
            continue
        seen_axis_vals.add(k_ax)
        distinct_vals.append(d)

    front_top_lins = [d for d in distinct_vals if d["view_type"] in ("front", "top") and d not in explicit_thk]
    side_sec_lins = [d for d in distinct_vals if d["view_type"] in ("side", "section") and d not in explicit_thk]

    overall_candidates = distinct_vals if len(distinct_vals) >= 3 else lin_dims
    non_thk_candidates = [d for d in overall_candidates if d not in explicit_thk]

    thickness_dim: Optional[dict[str, Any]] = None
    if explicit_thk:
        thickness_dim = explicit_thk[0]
        thickness = thickness_dim["nominal"]
        lw_pool = [d for d in non_thk_candidates if d is not thickness_dim]
    elif side_sec_lins:
        # Prefer envelope-sized thickness in side/section view (ignore tiny step/hole-depth fragments <= 0.35*side_max)
        side_max = max(d["nominal"] for d in side_sec_lins)
        plausible_side = [d for d in side_sec_lins if d["nominal"] >= 0.35 * side_max]
        top_lw_vals = [d["nominal"] for d in (front_top_lins[:2] if len(front_top_lins) >= 2 else non_thk_candidates[:2])]
        diff_side = [d for d in (plausible_side or side_sec_lins) if not any(abs(d["nominal"] - v) <= 1e-3 for v in top_lw_vals)]
        thickness_dim = max(diff_side, key=lambda d: d["nominal"]) if diff_side else min(plausible_side or side_sec_lins, key=lambda d: d["nominal"])
        thickness = thickness_dim["nominal"]
        lw_pool = [d for d in (front_top_lins if len(front_top_lins) >= 2 else non_thk_candidates) if d is not thickness_dim]
        if len(lw_pool) < 2:
            lw_pool = [d for d in overall_candidates if d is not thickness_dim]
    elif len(overall_candidates) >= 3:
        # Use view silhouette aspect ratio or repeated orthogonal dims to pick true 3rd-axis thickness over interior step lengths
        lw_pool = overall_candidates[:2]
        l0 = lw_pool[0]["nominal"]
        rem_cands = overall_candidates[2:]
        best_thk_d = rem_cands[0]
        aux_views = [v for v in views if v.get("type") in ("top", "side", "section") and not v.get("ignore_for_inspection")]
        best_score = -1.0
        for cand_t in rem_cands:
            t_val = cand_t["nominal"]
            if t_val < 0.08 * l0:
                continue
            sc = float(cand_t.get("view_id") in {v.get("id") for v in aux_views}) * 2.0
            # Reward values confirmed in multiple orthogonal placements (e.g. end face 40x40) or matching ~aspect * L
            occ = sum(1 for x in lin_dims if abs(x["nominal"] - t_val) <= 1e-3)
            sc += min(3.0, float(occ)) * 0.8
            for av in aux_views:
                vb = av.get("bbox")
                if vb and vb[2] > 10 and vb[3] > 10:
                    asp = min(vb[2], vb[3]) / float(max(vb[2], vb[3]))
                    if abs(t_val / max(1e-3, l0) - asp) <= 0.14:
                        sc += 2.5
            if sc > best_score:
                best_score = sc
                best_thk_d = cand_t
        thickness_dim = best_thk_d
        thickness = thickness_dim["nominal"]
    else:
        thickness = None
        lw_pool = overall_candidates

    length = lw_pool[0]["nominal"] if len(lw_pool) >= 1 else None
    width = lw_pool[1]["nominal"] if len(lw_pool) >= 2 else None
    # Calibrated geometry envelopes can fill a missing pair of linear callouts.
    # They are less certain than explicit dimensions, so mark the inference.
    envelope_estimated = False
    if (length is None or width is None):
        measured_pairs = []
        for view in views:
            if view.get("type") not in ("front", "top", "side") or view.get("ignore_for_inspection"):
                continue
            real = view.get("real_bbox_units") or {}
            a, b = real.get("part_width"), real.get("part_height")
            if a and b and float(a) > 0 and float(b) > 0:
                measured_pairs.append((max(float(a), float(b)), min(float(a), float(b))))
        if measured_pairs:
            env_l, env_w = max(measured_pairs, key=lambda pair: pair[0] * pair[1])
            length = length or env_l
            width = width or env_w
            envelope_estimated = True
            warnings.append("A missing base dimension was estimated from a calibrated view envelope; confirm before manufacture.")
        else:
            geometry_pairs = _measured_view_envelopes(views)
            if geometry_pairs:
                env_l, env_w, calibrated = max(geometry_pairs, key=lambda pair: pair[0] * pair[1])
                length = length or env_l
                width = width or env_w
                envelope_estimated = True
                scale_note = "calibrated drawing scale"
                warnings.append(f"A missing base dimension was estimated from visible geometry using {scale_note}; confirm before manufacture.")
            else:
                length = length or (lin_dims[0]["nominal"] if lin_dims else None)
                width = width or (lin_dims[1]["nominal"] if len(lin_dims) > 1 else None)
                envelope_estimated = True
                warnings.append("No usable base dimensions or calibrated view scale were available; missing envelope values were left unset for review.")
    # If view labels swapped face vs side on a non-explicit-thickness block, ensure length >= thickness
    if not explicit_thk and length is not None and width is not None and thickness is not None:
        if thickness > max(length, width):
            dims_sorted = sorted([length, width, thickness], reverse=True)
            length, width, thickness = dims_sorted[0], dims_sorted[1], dims_sorted[2]

    if thickness is None and length and width:
        side_values = [d["nominal"] for d in side_sec_lins if 0.05 * min(length, width) <= d["nominal"] < 0.8 * min(length, width)]
        plausible = [d["nominal"] for d in lin_dims if 0.05 * min(length, width) <= d["nominal"] < 0.8 * min(length, width)]
        pool = side_values or plausible
        if pool:
            thickness = min(pool)
            envelope_estimated = True
            warnings.append(f"Base thickness was estimated as {thickness:g} {sheet_unit} from a secondary linear dimension; confirm before manufacture.")
        else:
            warnings.append("No thickness dimension or usable secondary dimension was available; thickness was left unset for review.")

    if length is None:
        warnings.append("Missing overall length dimension for prismatic base block.")
    if width is None:
        warnings.append("Missing overall width dimension for prismatic base block.")
    if thickness is None:
        warnings.append("Missing thickness/height dimension for prismatic base block.")

    src_views = sorted({str(d.get("view_label")) for d in overall_candidates[:3] if d.get("view_label")})
    base_feature: dict[str, Any] = {
        "type": "base_block",
        "length": length,
        "width": width,
        "thickness": thickness,
        "unit": sheet_unit,
        "source_views": src_views,
        "source_dims": [d.get("text") for d in overall_candidates[:3]],
    }
    if envelope_estimated:
        base_feature["estimated"] = True
        base_feature["confidence"] = 0.38
    top_views = [v for v in views if v.get("type") == "top" and not v.get("ignore_for_inspection")]
    if top_views and length is not None and width is not None:
        outline = _detect_view_outline(gray, top_views[0], length, width, source_path=source_path, sheet_size=sheet_size)
        if outline:
            base_feature["outline"] = outline
            base_feature["outline_source_view_id"] = top_views[0].get("id")
        elif gray is not None:
            warnings.append("Top-view outer profile was unclear; using a rectangular base outline.")
    front_views = [v for v in views if v.get("type") == "front" and not v.get("ignore_for_inspection")]
    if front_views and length is not None and thickness is not None:
        front_profile = _detect_view_outline(gray, front_views[0], length, thickness, source_path=source_path, sheet_size=sheet_size)
        if front_profile:
            base_feature["front_profile"] = front_profile
            base_feature["front_profile_source_view_id"] = front_views[0].get("id")
    side_views_for_outline = [v for v in views if v.get("type") == "side" and not v.get("ignore_for_inspection")]
    if side_views_for_outline and width is not None and thickness is not None and (top_views or front_views):
        side_profile = _detect_view_outline(gray, side_views_for_outline[0], width, thickness, source_path=source_path, sheet_size=sheet_size)
        if side_profile:
            base_feature["side_profile"] = side_profile
            base_feature["side_profile_source_view_id"] = side_views_for_outline[0].get("id")

    # Direct DXF closed-loop outer boundary & inner polygon cutouts when source is a vector DXF
    dxf_inner_loops: list[list[list[float]]] = []
    if source_path and str(source_path).lower().endswith(".dxf") and Path(source_path).is_file():
        try:
            dxf_prof = extract_dxf_closed_profiles(source_path)
            if dxf_prof.get("outer_loop") and not base_feature.get("outline"):
                base_feature["outline"] = dxf_prof["outer_loop"]
            raw_inners = list(dxf_prof.get("inner_loops") or [])
            if base_feature.get("outline"):
                dxf_inner_loops = [
                    lp for lp in raw_inners
                    if len(lp) >= 3 and polygon_contains_polygon(base_feature["outline"], lp, tol=0.25)
                ]
            else:
                dxf_inner_loops = raw_inners
        except Exception:
            pass
    features.append(base_feature)
    for inner_lp in dxf_inner_loops:
        if thickness is not None and len(inner_lp) >= 3:
            features.append({
                "type": "cut_polygon",
                "profile_points": inner_lp,
                "position": [0.0, 0.0],
                "depth": thickness,
                "unit": sheet_unit,
                "source_text": "DXF vector inner closed loop",
            })

    # Locate image-measured holes & slots in calibrated orthogonal views (never inventing coords!)
    face_views = [v for v in views if v.get("type") in ("front", "top") and not v.get("ignore_for_inspection")]
    side_views = [v for v in views if v.get("type") == "side" and not v.get("ignore_for_inspection")]
    detected_circles_by_vid: dict[Any, list[dict[str, Any]]] = {}
    all_detected_circles: list[dict[str, Any]] = []
    detected_slots: list[dict[str, Any]] = []
    for fv in face_views + side_views:
        fv_id = fv.get("id")
        fv_lins = [d["nominal"] for d in distinct_vals if d.get("view_id") == fv_id]
        if length and fv_lins and any(abs(v - length) <= 1e-3 for v in fv_lins):
            env_pair = (length, width if fv in face_views else thickness)
        else:
            env_pair = (length, width) if fv in face_views else (width, thickness)
        c_list, s_list = _detect_face_circles_and_slots(gray, fv, sheet_unit, envelope_dims=env_pair)
        detected_circles_by_vid[fv_id] = c_list
        if fv in face_views:
            all_detected_circles.extend(c_list)
            detected_slots.extend(s_list)

    # Globally optimal Hungarian assignment (SciPy) of detected circles to diameter callouts
    # (prevents greedy stealing when multiple hole sizes appear in the same view).
    eligible_dim_indices = [
        di for di, d in enumerate(diam_dims)
        if not (length is not None and width is not None and d["nominal"] >= 0.98 * min(length, width))
    ]
    circle_pool: list[tuple[tuple[Any, int], Any, dict[str, Any]]] = []
    seen_pool_keys: set[tuple[Any, int]] = set()
    face_vids = {fv.get("id") for fv in face_views}
    dim_vids = {diam_dims[di].get("view_id") for di in eligible_dim_indices}
    for fv in face_views + side_views:
        fvid = fv.get("id")
        if fvid not in face_vids and fvid not in dim_vids:
            continue
        for ci, c_obj in enumerate(detected_circles_by_vid.get(fvid) or []):
            ck = (fvid, ci)
            if ck not in seen_pool_keys:
                seen_pool_keys.add(ck)
                circle_pool.append((ck, fvid, c_obj))

    hungarian_positions_by_dim: dict[int, list[list[float]]] = {}
    used_circle_keys: set[tuple[Any, int]] = set()
    if eligible_dim_indices and circle_pool:
        slot_to_dim: list[int] = []
        for di in eligible_dim_indices:
            for _ in range(max(1, int(diam_dims[di]["qty"]))):
                slot_to_dim.append(di)
        cost_mat = np.full((len(slot_to_dim), len(circle_pool)), np.inf, dtype=np.float64)
        for ri, di in enumerate(slot_to_dim):
            d_obj = diam_dims[di]
            nom = float(d_obj["nominal"])
            own_vid = d_obj.get("view_id")
            tol_m = max(0.45 * nom, 2.0 if sheet_unit == "mm" else 0.12)
            for ci, (_, c_vid, c_obj) in enumerate(circle_pool):
                err = abs(float(c_obj["diameter"]) - nom)
                if err <= tol_m:
                    same_view = (own_vid is None) or (c_vid == own_vid)
                    if not same_view and c_vid not in face_vids:
                        continue
                    cost_mat[ri, ci] = (err / tol_m) + (0.0 if same_view else 0.08)
        for ri, ci, _ in optimal_assign_cost_matrix(cost_mat, max_cost=1.10):
            ck, _, c_obj = circle_pool[ci]
            di = slot_to_dim[ri]
            hungarian_positions_by_dim.setdefault(di, []).append(c_obj["position"])
            used_circle_keys.add(ck)

    for di, d in enumerate(diam_dims):
        if length is not None and width is not None and d["nominal"] >= 0.98 * min(length, width):
            continue
        m_dp = _DEPTH_EXTRACT_RE.search(d["text"])
        p_note = str((d.get("parsed") or {}).get("note") or "")
        m_sf = _COMP_SF_RE.search(p_note)
        parsed_depth = (d.get("parsed") or {}).get("depth")
        is_thru = bool((d.get("parsed") or {}).get("thru") or _THRU_RE.search(d["text"]))
        is_blind = bool((m_dp or parsed_depth is not None) and not is_thru)
        hole_depth = float(parsed_depth) if parsed_depth is not None else (float(m_dp.group(1)) if m_dp else None)
        qty = d["qty"]

        matched_positions: list[list[float]] = list(hungarian_positions_by_dim.get(di) or [])

        if matched_positions:
            # Keep a repeated callout as one parametric feature.  This mirrors
            # the reconstruction workflow used by the reference app and makes
            # the drawing's hole pattern editable as a unit.
            if qty > 1 and len(matched_positions) > 1 and not m_sf:
                pattern_feature = {
                    "type": "hole_pattern",
                    "diameter": d["nominal"],
                    "positions": matched_positions,
                    "through": True if is_thru else (not is_blind),
                    "depth": None if is_thru else hole_depth,
                    "qty": len(matched_positions),
                    "unit": sheet_unit,
                    **_provenance(d, d.get("view")),
                }
                if d.get("pcd_diameter"):
                    center_x = sum(float(pos[0]) for pos in matched_positions) / len(matched_positions)
                    center_y = sum(float(pos[1]) for pos in matched_positions) / len(matched_positions)
                    first_angle = math.degrees(math.atan2(float(matched_positions[0][1]) - center_y, float(matched_positions[0][0]) - center_x))
                    pattern_feature.update({
                        "pattern_type": "pcd",
                        "pcd_diameter": d["pcd_diameter"],
                        "hole_count": len(matched_positions),
                        "center": [round(center_x, 4), round(center_y, 4)],
                        "start_angle": round(first_angle, 4),
                    })
                features.append(pattern_feature)
            else:
                for pos in matched_positions:
                    h_feat: dict[str, Any] = {
                        "type": "hole",
                        "diameter": d["nominal"],
                        "position": pos,
                        "through": True if is_thru else (not is_blind),
                        "depth": None if is_thru else hole_depth,
                        "qty": 1,
                        "unit": sheet_unit,
                        **_provenance(d, d.get("view")),
                    }
                    features.append(h_feat)
                    if m_sf and float(m_sf.group(1)) > d["nominal"]:
                        is_countersink = bool(_COUNTERSINK_RE.search(p_note) or _COUNTERSINK_RE.search(d["text"]))
                        if is_countersink:
                            sink_angle = _countersink_angle(d["text"])
                            sink_feat: dict[str, Any] = {
                                "type": "countersink",
                                "diameter": d["nominal"],
                                "outer_diameter": float(m_sf.group(1)),
                                "angle": sink_angle,
                                "position": pos,
                                "qty": 1,
                                "unit": sheet_unit,
                                **_provenance(d, d.get("view")),
                            }
                            if sink_angle is None:
                                warnings.append(f"Countersink at {pos} has no explicit included angle; confirm its angle before relying on the model.")
                            features.append(sink_feat)
                        else:
                            cb_feat: dict[str, Any] = {
                                "type": "counterbore",
                                "diameter": float(m_sf.group(1)),
                                "depth": float(m_sf.group(2)) if m_sf.group(2) else None,
                                "position": pos,
                                "qty": 1,
                                "unit": sheet_unit,
                                **_provenance(d, d.get("view")),
                            }
                            features.append(cb_feat)
            if len(matched_positions) < qty:
                warnings.append(
                    f"Only matched {len(matched_positions)}/{qty} geometric position(s) for Ø{d['nominal']:g}."
                )
        else:
            warnings.append(
                f"Hole Ø{d['nominal']:g} ({qty}x) has no explicit XY coordinate position in view; skipped guessing position."
            )
            features.append(
                {
                    "type": "hole",
                    "diameter": d["nominal"],
                    "position": None,
                    "through": True if is_thru else (not is_blind),
                    "depth": None if is_thru else hole_depth,
                    "qty": qty,
                    "unit": sheet_unit,
                    **_provenance(d, d.get("view")),
                }
            )

    # ISO 68-1 / ASME B1.1 Tapped holes on prismatic parts matched to unused circle centers
    for td in thread_dims:
        ts = td["thread_spec"]
        maj_u = _to_unit(float(ts["major_diameter_mm"]), "mm", sheet_unit)
        pitch_u = _to_unit(float(ts["pitch_mm"]), "mm", sheet_unit)
        tap_u = _to_unit(float(ts["internal_minor_diameter_mm"]), "mm", sheet_unit)
        dep_u = _to_unit(float(ts["depth_mm"]), "mm", sheet_unit) if ts.get("depth_mm") is not None else None
        is_thru_t = True if ts.get("through") else (dep_u is None)
        qty_t = td["qty"]

        own_vid = td.get("view_id")
        pool_t: list[tuple[tuple[Any, int], dict[str, Any]]] = []
        if own_vid in detected_circles_by_vid and detected_circles_by_vid[own_vid]:
            for i, c in enumerate(detected_circles_by_vid[own_vid]):
                k = (own_vid, i)
                if k not in used_circle_keys:
                    pool_t.append((k, c))
        if not pool_t:
            for fv in face_views:
                fvid = fv.get("id")
                for i, c in enumerate(detected_circles_by_vid.get(fvid) or []):
                    k = (fvid, i)
                    if k not in used_circle_keys:
                        pool_t.append((k, c))

        # Match against either major circle or tap-drill minor circle drawn on blueprint
        pool_t.sort(key=lambda pair: min(abs(pair[1]["diameter"] - maj_u), abs(pair[1]["diameter"] - tap_u)))
        tol_t = max(0.45 * maj_u, 2.0 if sheet_unit == "mm" else 0.12)
        matched_t_pos: list[list[float]] = []
        for k, c in pool_t[:qty_t]:
            if min(abs(c["diameter"] - maj_u), abs(c["diameter"] - tap_u)) <= tol_t:
                matched_t_pos.append(c["position"])
                used_circle_keys.add(k)

        if matched_t_pos:
            if qty_t > 1 and len(matched_t_pos) > 1:
                t_pat: dict[str, Any] = {
                    "type": "hole_pattern",
                    "shape": "tapped",
                    "diameter": maj_u,
                    "major_diameter": maj_u,
                    "pitch": pitch_u,
                    "tap_drill_diameter": tap_u,
                    "designation": ts.get("designation"),
                    "positions": matched_t_pos,
                    "through": is_thru_t,
                    "depth": None if is_thru_t else dep_u,
                    "qty": len(matched_t_pos),
                    "unit": sheet_unit,
                    **_provenance(td, td.get("view")),
                }
                if td.get("pcd_diameter"):
                    cx = sum(float(p[0]) for p in matched_t_pos) / len(matched_t_pos)
                    cy = sum(float(p[1]) for p in matched_t_pos) / len(matched_t_pos)
                    ang0 = math.degrees(math.atan2(float(matched_t_pos[0][1]) - cy, float(matched_t_pos[0][0]) - cx))
                    t_pat.update({
                        "pattern_type": "pcd",
                        "pcd_diameter": td["pcd_diameter"],
                        "hole_count": len(matched_t_pos),
                        "center": [round(cx, 4), round(cy, 4)],
                        "start_angle": round(ang0, 4),
                    })
                features.append(t_pat)
            else:
                for pos in matched_t_pos:
                    features.append({
                        "type": "tapped_hole",
                        "designation": ts.get("designation"),
                        "standard": ts.get("standard"),
                        "major_diameter": maj_u,
                        "pitch": pitch_u,
                        "tap_drill_diameter": tap_u,
                        "position": pos,
                        "through": is_thru_t,
                        "depth": None if is_thru_t else dep_u,
                        "qty": 1,
                        "unit": sheet_unit,
                        **_provenance(td, td.get("view")),
                    })
            if len(matched_t_pos) < qty_t:
                warnings.append(f"Only matched {len(matched_t_pos)}/{qty_t} position(s) for tapped hole {ts.get('designation')}.")
        else:
            warnings.append(
                f"Tapped hole {ts.get('designation')} ({qty_t}x) has no explicit XY coordinate position in view; skipped guessing position."
            )
            features.append({
                "type": "tapped_hole",
                "designation": ts.get("designation"),
                "standard": ts.get("standard"),
                "major_diameter": maj_u,
                "pitch": pitch_u,
                "tap_drill_diameter": tap_u,
                "position": None,
                "through": is_thru_t,
                "depth": None if is_thru_t else dep_u,
                "qty": qty_t,
                "unit": sheet_unit,
                **_provenance(td, td.get("view")),
            })

    # Slots detected from calibrated geometry
    for sl in detected_slots:
        features.append(
            {
                "type": "slot",
                "length": sl["length"],
                "width": sl["width"],
                "angle": sl["angle"],
                "position": sl["position"],
                "through": True,
                "unit": sl["unit"],
                "source_view_label": face_views[0].get("label") if face_views else None,
                "source_text": "OpenCV slot geometry",
            }
        )

    # Blind pockets from depth dims if not paired with holes
    for dp in depth_dims:
        features.append(
            {
                "type": "pocket",
                "depth": dp["nominal"],
                "length": None,
                "width": None,
                "position": None,
                "unit": sheet_unit,
                **_provenance(dp, dp.get("view")),
            }
        )
        warnings.append(f"Pocket depth {dp['nominal']:g} {sheet_unit} lacks explicit pocket width/length/position.")

    for ch in cham_dims:
        features.append(
            {
                "type": "chamfer",
                "size": ch["nominal"],
                "angle": ch["chamfer_angle"],
                "qty": ch["qty"],
                "unit": sheet_unit,
                **_provenance(ch, ch.get("view")),
            }
        )
    for fl in fillet_dims:
        features.append(
            {
                "type": "fillet",
                "radius": fl["nominal"],
                "qty": fl["qty"],
                "unit": sheet_unit,
                **_provenance(fl, fl.get("view")),
            }
        )
    return features, warnings


def _apply_pattern_feature_overrides(
    features: list[dict[str, Any]],
    pattern: dict[str, Any],
    unit: str,
) -> None:
    parameters = pattern.get("parameters") or {}
    parameter_sources = pattern.get("parameter_sources") or {}
    parameter_dimensions = pattern.get("parameter_dimensions") or {}
    for override in pattern.get("feature_overrides") or []:
        feature_type = str(override.get("feature_type") or "")
        fields = override.get("fields") or {}
        if not feature_type or not isinstance(fields, dict):
            continue
        target = next((feature for feature in features if feature.get("type") == feature_type), None)
        if target is None:
            if not override.get("create"):
                continue
            target = {"type": feature_type, "unit": unit}
            features.append(target)
        for field, parameter_name in fields.items():
            if parameter_name not in parameters:
                continue
            target[field] = parameters[parameter_name]
            dimension = parameter_dimensions.get(parameter_name) or {}
            if dimension:
                target.update({
                    "source_dim_id": dimension.get("id"),
                    "source_view_id": dimension.get("view_id"),
                    "source_view_label": dimension.get("view_label"),
                    "source_view_type": dimension.get("view_type"),
                    "source_text": dimension.get("text") or dimension.get("characteristic") or "",
                })
            elif field == "length" and parameter_sources.get(parameter_name, "").startswith(
                "sum of drawing dimensions"
            ):
                target.pop("length_source_dim_id", None)
                target.pop("length_source_text", None)
                target["length_source"] = parameter_sources[parameter_name]
            if parameter_sources.get(parameter_name, "").startswith(
                ("drawing dimension", "sum of drawing dimensions")
            ):
                target.pop("estimated", None)
                target.pop("confidence", None)


def extract_features(
    views_result: dict[str, Any],
    characteristics: Sequence[dict[str, Any]] | None = None,
    layout: dict[str, Any] | None = None,
    gray: np.ndarray | None = None,
    value_mode: str = "nominal",
    drawing_name: str | None = None,
    source_path: str | Path | None = None,
    project_id: str = "default",
    budget: Any = None,
) -> dict[str, Any]:
    """Convert Stage 6 views + characteristics into an ordered 3D CAD feature list."""
    views = list(views_result.get("views") or [])
    part_cls_info = views_result.get("part_classification") or {}
    part_class = str(part_cls_info.get("part_class") or "PRISMATIC").upper()

    md = ((layout or {}).get("title_block") or {}).get("metadata") or {}
    sheet_unit = _norm_unit(md.get("units") or views_result.get("unit"), "mm")
    mode_norm = str(value_mode or "nominal").strip().lower()
    if mode_norm not in ("nominal", "min", "max", "mean"):
        mode_norm = "nominal"

    existing_dimensions = [*(characteristics or [])]
    existing_dimensions.extend(
        dimension
        for view in views
        for dimension in (view.get("dims_in_view") or [])
    )
    recovered_dimensions = _recover_unballooned_diameter_dimensions(
        views_result,
        layout,
        sheet_unit,
        existing_dimensions,
    )
    dims, _, rejected_dims = _flatten_all_dims(
        views,
        [*(characteristics or []), *recovered_dimensions],
        sheet_unit,
        value_mode=mode_norm,
        layout=layout,
    )

    if part_class == "TURNED":
        revolved_sol = None
        if source_path and str(source_path).lower().endswith(".pdf") and Path(source_path).is_file():
            try:
                from .revolved_solver import solve_revolved_section_from_pdf

                revolved_sol = solve_revolved_section_from_pdf(source_path)
            except Exception as exc:
                logger.debug("Direct revolved PDF section solver skipped (%s)", exc)
                revolved_sol = None
        if revolved_sol and revolved_sol.get("profile_segments"):
            features = [
                {
                    "type": "revolved_profile",
                    "profile_segments": revolved_sol["profile_segments"],
                    "outer_diameter": revolved_sol["outer_diameter_mm"],
                    "bore_diameter": revolved_sol["bore_diameter_mm"],
                    "length": revolved_sol["length_mm"],
                    "unit": "mm",
                    "detect_mode": revolved_sol["detect_mode"],
                    "used_dimensions": revolved_sol["used_dimensions"],
                    "source_text": "Direct vector PDF Shapely least-squares section solver",
                }
            ]
            warnings = list(revolved_sol.get("notes") or [])
        else:
            features, warnings = _extract_turned_features(
                dims,
                views,
                sheet_unit,
                part_cls_info=part_cls_info,
                drawing_text=str(views_result.get("drawing_text") or ""),
                drawing_tokens=views_result.get("drawing_tokens") or [],
                gray=gray,
            )
    else:
        features, warnings = _extract_prismatic_features(
            dims,
            views,
            gray,
            sheet_unit,
            source_path=source_path,
            sheet_size=(layout or {}).get("sheet_size"),
        )
    warnings.extend(
        f"Recovered unballooned diameter callout {dimension['text']!r} from PDF text; verify the OCR value before manufacture."
        for dimension in recovered_dimensions
    )

    pattern_text = " ".join(
        [
            str(views_result.get("drawing_text") or ""),
            *(str(item) for item in (part_cls_info.get("evidence") or [])),
        ]
    )
    if part_class == "TURNED" and not any(f.get("type") == "revolved_profile" for f in features):
        pattern_dimensions = list(dims)
        known_dimension_ids = {dimension.get("id") for dimension in pattern_dimensions}
        for view in views:
            for dimension in view.get("dims_in_view") or []:
                dimension_id = dimension.get("id")
                parsed_dimension = dimension.get("parsed") or {}
                try:
                    nominal = float(dimension.get("nominal"))
                except (TypeError, ValueError):
                    continue
                if (
                    not dimension_id
                    or dimension_id in known_dimension_ids
                    or nominal <= 0
                    or parsed_dimension.get("is_reference")
                    or parsed_dimension.get("needs_review")
                ):
                    continue
                pattern_dimensions.append(
                    {
                        **dimension,
                        "cls": dimension.get("cls") or dimension.get("type"),
                        "text": dimension.get("text") or dimension.get("characteristic") or "",
                        "source_unit": dimension.get("unit") or sheet_unit,
                        "view_type": view.get("type"),
                    }
                )
                known_dimension_ids.add(dimension_id)
        model_pattern, pattern_warnings = resolve_model_pattern(
            pattern_text,
            features,
            sheet_unit,
            dimensions=pattern_dimensions,
            drawing_name=drawing_name,
        )
        if model_pattern is not None:
            _apply_pattern_feature_overrides(features, model_pattern, sheet_unit)
            if not any(
                feature.get("type") == "outer_cylinder" and feature.get("estimated")
                for feature in features
            ):
                warnings = [
                    warning for warning in warnings
                    if not warning.startswith((
                        "Estimated outer diameter as ",
                        "Outer diameter was not explicitly dimensioned",
                    ))
                ]
    else:
        model_pattern, pattern_warnings = None, []
    warnings.extend(pattern_warnings)
    warnings[:0] = rejected_dims

    if part_cls_info.get("needs_review"):
        warnings.append(
            f"Part classification ({part_class}, conf={part_cls_info.get('confidence')}) flagged needs_review."
        )

    # Optional Gemini constrained FeatureTree mapper (enum-restricted + source_dim_id bound)
    ai_feature_assist = None
    if gray is not None and getattr(gray, "size", 0) > 0 and dims:
        try:
            from inspection.ai_assist import map_constrained_feature_tree_with_gemini

            vlm_ft = map_constrained_feature_tree_with_gemini(
                gray,
                dims,
                views,
                layout=layout,
                project_id=project_id,
                budget=budget,
            )
            if vlm_ft is not None:
                ai_feature_assist = {
                    "part_class": vlm_ft.get("part_class"),
                    "features": vlm_ft.get("features") or [],
                    "rejected_reasons": vlm_ft.get("rejected_reasons") or [],
                    "provenance": vlm_ft.get("provenance"),
                }
                for rej in ai_feature_assist["rejected_reasons"]:
                    warnings.append(rej)
                # When deterministic extraction missed internal bores/steps (or estimated outer), promote
                # strictly validated source_dim_id-bound VLM features if all checks passed cleanly.
                det_has_est = any(f.get("estimated") for f in features)
                det_has_unbuilt = any("missing associated" in str(w).lower() for w in warnings) or any(
                    f.get("type") == "step" and not f.get("length") for f in features
                )
                multi_thru_bug = sum(1 for f in features if f.get("type") == "through_hole") > 1
                vlm_has_step = any(f.get("type") == "step" for f in ai_feature_assist["features"]) and not any(
                    f.get("type") == "step" for f in features
                )
                vlm_adds_features = len(ai_feature_assist["features"]) > len(features)
                if (
                    (det_has_est or det_has_unbuilt or len(features) <= 2 or multi_thru_bug or vlm_has_step or vlm_adds_features)
                    and len(ai_feature_assist["features"]) >= 2
                    and not ai_feature_assist["rejected_reasons"]
                ):
                    promoted_feats: list[dict[str, Any]] = []
                    for vf in ai_feature_assist["features"]:
                        pf = dict(vf)
                        pf.setdefault("unit", sheet_unit)
                        promoted_feats.append(pf)
                    if any(pf.get("type") in ("outer_cylinder", "base_block") for pf in promoted_feats):
                        features = promoted_feats
                        part_class = str(ai_feature_assist.get("part_class") or part_class).upper()
                        warnings.append(
                            "Applied validated Gemini 3.5 Flash-Lite FeatureTree (all parameters bound to extracted BoC IDs)."
                        )
        except Exception as exc:
            logger.debug("Gemini constrained FeatureTree mapper skipped: %s", exc)

    return {
        "schema_version": "1.0",
        "part_class": part_class,
        "unit": sheet_unit,
        "value_mode": mode_norm,
        "part_classification": part_cls_info,
        "features": features,
        "build_warnings": warnings,
        **({"model_pattern": model_pattern} if model_pattern is not None else {}),
        **({"ai_feature_assist": ai_feature_assist} if ai_feature_assist is not None else {}),
    }


__all__ = [
    "extract_features",
]
