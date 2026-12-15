"""Stage 6 View Analyzer: view classification, scale calibration, view linking, and TURNED vs PRISMATIC classification.

Consumes Stages 1-5 structured outputs (`characteristics` / `report_rows`,
`layout` views & title block, optional OCR tokens & grayscale drawing image),
classifies each view (`front`, `top`, `side`, `section`, `detail`, `isometric`)
using labels, cutting-plane arrows, and 1st/3rd angle projection rules, parses
per-view scales to convert pixel geometry into real units (never assuming 1:1),
links section/detail/orthographic views, classifies the part as `TURNED` or
`PRISMATIC` with calibrated confidence, and exports `views.json`.
"""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

VIEW_TYPES: tuple[str, ...] = ("front", "top", "side", "section", "detail", "isometric")

_SECTION_LABEL_RE = re.compile(
    r"\b(?:SECT(?:ION|10N)?|SEC\.?)\s+([A-Z])\s*(?:[-–—]?\s*([A-Z]))?\b",
    re.IGNORECASE,
)
_DETAIL_TITLE_RE = re.compile(r"\bDETAIL\s+([A-Z])\b", re.IGNORECASE)
_SEE_DETAIL_RE = re.compile(r"\b(?:SEE\s+)?DETAIL\s+([A-Z])\b", re.IGNORECASE)
_ISO_LABEL_RE = re.compile(r"\b(?:ISOMETRIC(?:\s+VIEW)?|ISO\s+VIEW|3D\s+VIEW|PICTORIAL)\b", re.IGNORECASE)
_SCALE_RATIO_RE = re.compile(r"\b(?:SCALE\s*[:=]?\s*)?(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_SCALE_FLOAT_RE = re.compile(r"\bSCALE\s*[:=]?\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)


def parse_view_scale(text: str | None) -> Optional[dict[str, Any]]:
    """Parse view or title-block scale strings like 'SCALE 2:1', '1:2', 'SCALE 2.000'.

    Returns `{text, ratio}` or None if no explicit scale could be parsed.
    Never defaults missing scales to 1:1.
    """
    if not text:
        return None
    s = str(text).strip()
    # Check ratio N:M first (ignore time-like or weird ratios outside engineering scales 0.01..100)
    m_rat = _SCALE_RATIO_RE.search(s)
    if m_rat:
        num = float(m_rat.group(1))
        den = float(m_rat.group(2))
        if den > 0 and 0.01 <= (num / den) <= 100.0:
            ratio = num / den
            return {"text": f"{m_rat.group(1)}:{m_rat.group(2)}", "ratio": round(ratio, 4)}

    m_flt = _SCALE_FLOAT_RE.search(s)
    if m_flt:
        val = float(m_flt.group(1))
        if 0.01 <= val <= 100.0:
            return {"text": f"SCALE {m_flt.group(1)}", "ratio": round(val, 4)}
    return None


def _bbox_center(bbox: Sequence[float]) -> tuple[float, float]:
    return (bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0)


def _point_in_bbox(px: float, py: float, bbox: Sequence[float], pad: float = 0.0) -> bool:
    x, y, w, h = bbox[:4]
    return (x - pad) <= px <= (x + w + pad) and (y - pad) <= py <= (y + h + pad)


def _bbox_dist(a: Sequence[float], b: Sequence[float]) -> float:
    dx = max(0.0, max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2])))
    dy = max(0.0, max(b[1] - (a[1] + a[3]), b[1] - (b[1] + b[3])))
    return float(math.hypot(dx, dy))


def _normalize_characteristics_input(
    characteristics_or_json: dict[str, Any] | Sequence[dict[str, Any]],
    layout: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Accept Stage 4 JSON or raw characteristics list + layout."""
    if isinstance(characteristics_or_json, dict):
        src = characteristics_or_json
        raw_chars = (
            list(src.get("characteristics") or [])
            or list(src.get("report_rows") or [])
            or list(src.get("items") or [])
        )
        if layout is None:
            layout = {
                "sheet_size": (src.get("drawing") or {}).get("sheet_size") or src.get("sheet_size"),
                "views": src.get("views") or [],
                "title_block": {"metadata": src.get("title_block") or (src.get("layout") or {}).get("title_block", {}).get("metadata", {})},
            }
        return raw_chars, (layout or {})
    return list(characteristics_or_json), (layout or {})


def _normalize_dim_entry(c: dict[str, Any]) -> dict[str, Any]:
    p = c.get("parsed") or {}
    cls = str(c.get("cls") or c.get("type") or "linear")
    nom = p.get("nominal") if p.get("nominal") is not None else c.get("nominal")
    tp = p.get("tol_plus") if p.get("tol_plus") is not None else c.get("tol_plus")
    tm = p.get("tol_minus") if p.get("tol_minus") is not None else c.get("tol_minus")
    mn = p.get("min") if p.get("min") is not None else c.get("min")
    mx = p.get("max") if p.get("max") is not None else c.get("max")
    unit = p.get("unit") or c.get("unit") or "mm"
    return {
        "id": c.get("id"),
        "balloon_number": c.get("balloon_number", c.get("balloon")),
        "type": cls,
        "cls": cls,
        "characteristic": c.get("characteristic") or c.get("text") or p.get("raw_text") or c.get("original_value") or "",
        "nominal": float(nom) if nom is not None else None,
        "tol_plus": float(tp) if tp is not None else None,
        "tol_minus": float(tm) if tm is not None else None,
        "min": float(mn) if mn is not None else None,
        "max": float(mx) if mx is not None else None,
        "unit": str(unit),
        "qty": int(p.get("qty", 1) or 1),
        "view_id": c.get("view_id"),
        "view_label": c.get("view_label") or c.get("view"),
        "bbox": list(c["bbox"]) if c.get("bbox") else None,
        "parsed": dict(p) if p else None,
    }


def _collect_nearby_text(
    view_bbox: Sequence[float],
    tokens: Sequence[dict[str, Any]],
    sheet_size: tuple[int, int],
) -> list[dict[str, Any]]:
    W, H = sheet_size
    vx, vy, vw, vh = view_bbox[:4]
    pad_x = max(45.0, 0.06 * W)
    pad_top = max(55.0, 0.07 * H)
    pad_bot = max(95.0, 0.10 * H)
    search_rect = [vx - pad_x, vy - pad_top, vw + 2 * pad_x, vh + pad_top + pad_bot]
    return [t for t in tokens if _point_in_bbox(*_bbox_center(t["bbox"]), search_rect)]


def _group_tokens_to_lines(tokens: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not tokens:
        return []
    # Sort tokens primarily by vertical center to cluster tokens on the same horizontal line
    by_y = sorted(tokens, key=lambda t: (t["bbox"][1] + t["bbox"][3] / 2.0, t["bbox"][0]))
    clusters: list[list[dict[str, Any]]] = []
    for tok in by_y:
        ty_c = tok["bbox"][1] + tok["bbox"][3] / 2.0
        th = tok["bbox"][3]
        matched_cluster = None
        for cl in clusters:
            cl_yc = sum(t["bbox"][1] + t["bbox"][3] / 2.0 for t in cl) / len(cl)
            cl_h = max(t["bbox"][3] for t in cl)
            tol_y = max(6.0, 0.55 * min(th, cl_h))
            if abs(ty_c - cl_yc) <= tol_y:
                matched_cluster = cl
                break
        if matched_cluster is not None:
            matched_cluster.append(tok)
        else:
            clusters.append([tok])

    lines: list[dict[str, Any]] = []
    for cl in clusters:
        # Sort tokens strictly left-to-right within each line cluster
        cl_sorted = sorted(cl, key=lambda t: t["bbox"][0])
        cur: list[dict[str, Any]] = [cl_sorted[0]]
        for tok in cl_sorted[1:]:
            prev = cur[-1]
            max_h = max(prev["bbox"][3], tok["bbox"][3], 12)
            gap_x = tok["bbox"][0] - (prev["bbox"][0] + prev["bbox"][2])
            if -15 <= gap_x <= max(80.0, 4.5 * max_h):
                cur.append(tok)
            else:
                x1 = min(t["bbox"][0] for t in cur)
                y1 = min(t["bbox"][1] for t in cur)
                x2 = max(t["bbox"][0] + t["bbox"][2] for t in cur)
                y2 = max(t["bbox"][1] + t["bbox"][3] for t in cur)
                lines.append({"text": " ".join(str(t["text"]).strip() for t in cur), "bbox": [x1, y1, x2 - x1, y2 - y1]})
                cur = [tok]
        if cur:
            x1 = min(t["bbox"][0] for t in cur)
            y1 = min(t["bbox"][1] for t in cur)
            x2 = max(t["bbox"][0] + t["bbox"][2] for t in cur)
            y2 = max(t["bbox"][1] + t["bbox"][3] for t in cur)
            lines.append({"text": " ".join(str(t["text"]).strip() for t in cur), "bbox": [x1, y1, x2 - x1, y2 - y1]})

    lines.sort(key=lambda ln: (ln["bbox"][1], ln["bbox"][0]))
    return lines


def _extract_view_geometry_signals(
    gray: np.ndarray | None,
    view_bbox: Sequence[float],
    tokens: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Inspect OpenCV contours inside a view for concentric circles, rectangles & symmetry."""
    if gray is None or gray.size == 0:
        return {
            "circles_count": 0,
            "concentric_groups": 0,
            "has_outer_circle": False,
            "has_outer_rectangle": False,
            "symmetry_x": 0.0,
            "symmetry_y": 0.0,
            "geometry_bbox_px": None,
            "circle_diameters_px": [],
        }

    H, W = gray.shape[:2]
    vx, vy, vw, vh = [int(v) for v in view_bbox[:4]]
    x0, y0 = max(0, vx), max(0, vy)
    x1, y1 = min(W, vx + vw), min(H, vy + vh)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 24:
        return {
            "circles_count": 0,
            "concentric_groups": 0,
            "has_outer_circle": False,
            "has_outer_rectangle": False,
            "symmetry_x": 0.0,
            "symmetry_y": 0.0,
            "geometry_bbox_px": None,
            "circle_diameters_px": [],
        }

    ch, cw = crop.shape[:2]
    ink = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)

    # Erase text tokens inside view so dimension text doesn't pollute part silhouette symmetry/contours
    ink_geom = ink.copy()
    for t in tokens:
        tcx, tcy = _bbox_center(t["bbox"])
        if x0 <= tcx <= x1 and y0 <= tcy <= y1:
            tx, ty, tw, th = [int(v) for v in t["bbox"][:4]]
            lx0 = max(0, tx - x0 - 2)
            ly0 = max(0, ty - y0 - 2)
            lx1 = min(cw, tx - x0 + tw + 2)
            ly1 = min(ch, ty - y0 + th + 2)
            if lx1 > lx0 and ly1 > ly0:
                ink_geom[ly0:ly1, lx0:lx1] = 0

    # 1. Detect closed circles in geometry (contours primary, verified Hough secondary)
    cnts, _ = cv2.findContours(ink_geom, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_r = max(6.0, 0.03 * min(cw, ch))
    circles: list[tuple[float, float, float]] = []
    rects: list[tuple[int, int, int, int, float]] = []

    def _add_circle(cx_v: float, cy_v: float, r_v: float) -> None:
        if r_v < min_r or r_v > 0.49 * min(cw, ch):
            return
        if any(
            abs(cx_v - ux) < max(8.0, 0.14 * ur)
            and abs(cy_v - uy) < max(8.0, 0.14 * ur)
            and abs(r_v - ur) < max(6.0, 0.08 * ur)
            for ux, uy, ur in circles
        ):
            return
        circles.append((float(cx_v), float(cy_v), float(r_v)))

    for c in cnts:
        area = cv2.contourArea(c)
        if area < 35:
            continue
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(c, 0.025 * peri, True)
        circularity = 4.0 * math.pi * area / (peri * peri)
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r >= min_r and circularity >= 0.70 and (area / (math.pi * r * r)) >= 0.65:
            _add_circle(cx, cy, r)
            continue

        rx, ry, rw, rh = cv2.boundingRect(c)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > 0.08 * cw * ch and (area / max(1, rw * rh)) > 0.75:
            rects.append((rx, ry, rw, rh, float(area)))

    # HoughCircles pass with circumference ink verification & quadrant check
    sc_h = min(1.0, 500.0 / max(cw, ch))
    hc_crop = crop if sc_h >= 0.95 else cv2.resize(crop, None, fx=sc_h, fy=sc_h, interpolation=cv2.INTER_AREA)
    hc_blur = cv2.GaussianBlur(hc_crop, (5, 5), 1.2)
    h_min_r = max(6, int(min_r * sc_h))
    h_max_r = max(h_min_r + 4, int(0.49 * min(hc_crop.shape[:2])))
    h_circs = cv2.HoughCircles(
        hc_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(12, int(min_r * sc_h * 0.8)),
        param1=100,
        param2=max(36, int(0.14 * min(hc_crop.shape[:2]))),
        minRadius=h_min_r,
        maxRadius=h_max_r,
    )
    if h_circs is not None:
        ink_dil = cv2.dilate(ink_geom, np.ones((3, 3), np.uint8))
        for hx, hy, hr in h_circs[0]:
            cx_v = float(hx) / sc_h
            cy_v = float(hy) / sc_h
            r_v = float(hr) / sc_h
            if r_v < min_r or r_v > 0.49 * min(cw, ch):
                continue
            n_pts = 32
            angles = np.linspace(0, 2 * math.pi, n_pts, endpoint=False)
            xs = np.clip(np.round(cx_v + r_v * np.cos(angles)).astype(int), 0, cw - 1)
            ys = np.clip(np.round(cy_v + r_v * np.sin(angles)).astype(int), 0, ch - 1)
            hits = ink_dil[ys, xs] > 0
            quads = [np.any(hits[k * 8 : (k + 1) * 8]) for k in range(4)]
            if float(np.mean(hits)) >= 0.45 and sum(quads) >= 3:
                _add_circle(cx_v, cy_v, r_v)

    # Group concentric circles (centers within 15% of larger radius)
    concentric_groups = 0
    if len(circles) >= 2:
        circles_sorted = sorted(circles, key=lambda t: -t[2])
        used = [False] * len(circles_sorted)
        for i in range(len(circles_sorted)):
            if used[i]:
                continue
            cx_i, cy_i, r_i = circles_sorted[i]
            group = [circles_sorted[i]]
            used[i] = True
            for j in range(i + 1, len(circles_sorted)):
                if used[j]:
                    continue
                cx_j, cy_j, r_j = circles_sorted[j]
                if math.hypot(cx_j - cx_i, cy_j - cy_i) <= max(10.0, 0.15 * r_i) and abs(r_i - r_j) >= max(4.0, 0.05 * r_i):
                    group.append(circles_sorted[j])
                    used[j] = True
            if len(group) >= 2:
                concentric_groups += 1

    # Largest coherent geometry component -> part silhouette bounding box & mirror symmetry
    closed = cv2.morphologyEx(ink_geom, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ext_cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    geom_box: Optional[list[int]] = None
    sym_x = 0.0
    sym_y = 0.0
    has_outer_circle = False
    has_outer_rect = False

    if ext_cnts:
        main_cnt = max(ext_cnts, key=cv2.contourArea)
        gx, gy, gw, gh = cv2.boundingRect(main_cnt)
        if gw * gh >= 0.03 * cw * ch:
            geom_box = [x0 + gx, y0 + gy, gw, gh]
            main_peri = cv2.arcLength(main_cnt, True)
            main_area = cv2.contourArea(main_cnt)
            ar = gw / max(1, gh)

            if main_peri > 0:
                circ = 4.0 * math.pi * main_area / (main_peri * main_peri)
                (_, _), mr = cv2.minEnclosingCircle(main_cnt)
                circ_fill = main_area / max(1.0, math.pi * mr * mr)
                rect_fill = main_area / max(1.0, gw * gh)
                approx_main = cv2.approxPolyDP(main_cnt, 0.03 * main_peri, True)

                # Outer circle condition:
                # Direct circular silhouette (0.80 <= ar <= 1.25, circ >= 0.82, circ_fill >= 0.70, len(approx_main) >= 6)
                # Or protruding arrows over circle (len(approx_main) >= 6, circ >= 0.70, and verified circle spanning >= 72% of part)
                if 0.80 <= ar <= 1.25 and circ >= 0.82 and circ_fill >= 0.70 and len(approx_main) >= 6:
                    has_outer_circle = True
                elif 0.75 <= ar <= 1.33 and circles and len(approx_main) >= 6 and circ >= 0.70:
                    mcx, mcy = gx + gw / 2.0, gy + gh / 2.0
                    for cx_c, cy_c, r_c in circles:
                        if 2.0 * r_c >= 0.72 * min(gw, gh) and math.hypot(cx_c - mcx, cy_c - mcy) <= 0.18 * min(gw, gh):
                            has_outer_circle = True
                            break

                # Outer rectangle condition: any non-circular view envelope is an orthographic/rectangular profile
                if not has_outer_circle:
                    has_outer_rect = True

            # Compute horizontal & vertical mirror symmetry of part silhouette inside geom_box
            sub = closed[gy : gy + gh, gx : gx + gw]
            if sub.size > 0 and np.any(sub > 0):
                sub_d = (cv2.dilate(sub, np.ones((3, 3), np.uint8)) > 0)
                sub_b = sub > 0
                flip_lr = np.fliplr(sub_d)
                flip_ud = np.flipud(sub_d)
                inter_x = float(np.sum(sub_b & flip_lr))
                inter_y = float(np.sum(sub_b & flip_ud))
                tot = float(np.sum(sub_b))
                if tot > 0:
                    sym_x = round(inter_x / tot, 3)
                    sym_y = round(inter_y / tot, 3)

    return {
        "circles_count": len(circles),
        "concentric_groups": concentric_groups,
        "has_outer_circle": has_outer_circle,
        "has_outer_rectangle": has_outer_rect,
        "symmetry_x": sym_x,
        "symmetry_y": sym_y,
        "geometry_bbox_px": geom_box,
        "circle_diameters_px": sorted([round(2.0 * r, 2) for _, _, r in circles], reverse=True),
    }


def _detect_cutting_planes(
    views: Sequence[dict[str, Any]],
    tokens: Sequence[dict[str, Any]],
    sheet_size: tuple[int, int],
) -> list[dict[str, Any]]:
    """Find cutting-plane arrow pairs like A---A associated with an orthographic/end view."""
    W, H = sheet_size
    single_letters = [
        t
        for t in tokens
        if re.fullmatch(r"[A-HJ-NP-Z]", str(t.get("text", "")).strip())
        and max(t["bbox"][2], t["bbox"][3]) <= 0.04 * max(W, H)
    ]
    planes: list[dict[str, Any]] = []
    used_pairs: set[tuple[int, int]] = set()

    for i in range(len(single_letters)):
        for j in range(i + 1, len(single_letters)):
            if (i, j) in used_pairs:
                continue
            t1, t2 = single_letters[i], single_letters[j]
            l1 = str(t1["text"]).strip()
            l2 = str(t2["text"]).strip()
            if l1 != l2:
                continue
            c1x, c1y = _bbox_center(t1["bbox"])
            c2x, c2y = _bbox_center(t2["bbox"])
            dx, dy = abs(c1x - c2x), abs(c1y - c2y)
            tol_align = max(24.0, 0.025 * max(W, H))

            is_horiz_pair = dy <= tol_align and dx >= max(50.0, 0.05 * W)
            is_vert_pair = dx <= tol_align and dy >= max(50.0, 0.05 * H)
            if not (is_horiz_pair or is_vert_pair):
                continue

            mid_x, mid_y = (c1x + c2x) / 2.0, (c1y + c2y) / 2.0
            # Find host view enclosing midpoint (with modest margin for external cutting-plane labels)
            host_view = None
            best_area = float("inf")
            for v in views:
                if v["type"] in ("section", "detail", "isometric"):
                    continue
                if _point_in_bbox(mid_x, mid_y, v["bbox"], pad=max(45.0, 0.05 * max(W, H))):
                    area = v["bbox"][2] * v["bbox"][3]
                    if area < best_area:
                        best_area = area
                        host_view = v
            if host_view is not None:
                used_pairs.add((i, j))
                planes.append(
                    {
                        "section_letter": l1,
                        "section_code": f"{l1}-{l1}",
                        "orientation": "horizontal" if is_horiz_pair else "vertical",
                        "view_id": host_view["id"],
                        "label_bboxes": [list(t1["bbox"]), list(t2["bbox"])],
                    }
                )
    return planes


def _detect_detail_callouts(
    views: Sequence[dict[str, Any]],
    lines: Sequence[dict[str, Any]],
    detail_letters: set[str],
    sheet_size: tuple[int, int],
) -> list[dict[str, Any]]:
    """Find 'SEE DETAIL B' / 'DETAIL B' callouts pointing to detail circle hosts."""
    if not detail_letters:
        return []
    W, H = sheet_size
    callouts: list[dict[str, Any]] = []
    for ln in lines:
        txt = ln["text"].strip()
        m = _SEE_DETAIL_RE.search(txt)
        if not m:
            continue
        letter = m.group(1).upper()
        if letter not in detail_letters:
            continue
        lcx, lcy = _bbox_center(ln["bbox"])
        # Match to nearest non-detail host view within generous search radius
        best_v = None
        best_d = float("inf")
        for v in views:
            if v["type"] in ("detail", "isometric"):
                continue
            d = _bbox_dist(ln["bbox"], v["bbox"])
            # Ignore matches strictly serving as a Detail view's own title
            if d <= max(140.0, 0.16 * max(W, H)) and d < best_d:
                best_d = d
                best_v = v
        if best_v is not None:
            callouts.append(
                {
                    "detail_letter": letter,
                    "text": txt,
                    "host_view_id": best_v["id"],
                    "bbox": list(ln["bbox"]),
                    "center": [round(lcx, 1), round(lcy, 1)],
                }
            )
    return callouts


def _infer_projection_standard(layout: dict[str, Any], tokens: Sequence[dict[str, Any]]) -> str:
    md = (layout.get("title_block") or {}).get("metadata") or {}
    proj = md.get("projection")
    if proj in ("first_angle", "third_angle"):
        return str(proj)

    # Reuse existing intelligence/projection.py detector if available
    tb_text = " ".join(
        str(x.get("text", "")) if isinstance(x, dict) else str(x)
        for x in ((layout.get("title_block") or {}).get("lines") or [])
    )
    if not tb_text and tokens:
        tb_text = " ".join(str(t.get("text", "")) for t in tokens[:80])
    try:
        from app.modules.drawing_to_3d.intelligence.projection import detect_projection_angle  # type: ignore

        res = detect_projection_angle(text=tb_text)
        det = str(res.get("detected_projection", "")).lower()
        if det in ("first_angle", "third_angle"):
            return det
    except Exception:
        pass
    return "unknown"


def _calibrate_pixels_to_units(
    views: list[dict[str, Any]],
    sheet_unit: str,
    tb_scale: Optional[dict[str, Any]],
) -> None:
    """Calibrate pixels-per-real-unit per view using dimensioned geometry spans (never assume 1:1)."""
    # First pass: direct calibration on views with geometry extents + known nominal dims
    for v in views:
        if v["type"] == "isometric":
            continue
        geom_box = (v.get("_geom") or {}).get("geometry_bbox_px")
        circ_diams_px = (v.get("_geom") or {}).get("circle_diameters_px") or []
        dims = v["dims_in_view"]
        ratios: list[float] = []

        if circ_diams_px and dims:
            dim_diams = [
                float(d["nominal"])
                for d in dims
                if d.get("nominal") and d["nominal"] > 0 and "diam" in str(d.get("type", "")).lower()
            ]
            if dim_diams and circ_diams_px:
                outer_d_px = max(circ_diams_px)
                outer_d_val = max(dim_diams)
                if 0.05 <= outer_d_px / outer_d_val <= 1500.0:
                    ratios.append(outer_d_px / outer_d_val)

        if geom_box and dims:
            gw_px, gh_px = float(geom_box[2]), float(geom_box[3])
            lin_vals = [
                float(d["nominal"])
                for d in dims
                if d.get("nominal") and d["nominal"] > 0 and str(d.get("type", "")).lower() in ("linear", "linear_dim", "diameter", "diameter_dim")
            ]
            if lin_vals:
                max_nom = max(lin_vals)
                max_geom_px = max(gw_px, gh_px)
                if 0.05 <= max_geom_px / max_nom <= 1500.0:
                    ratios.append(max_geom_px / max_nom)

        if ratios:
            px_per_u = float(statistics.median(ratios))
            v["scale"]["px_per_unit"] = round(px_per_u, 4)
            v["scale"]["calibrated"] = True
            v["scale"]["calibration_method"] = "geometry_vs_dimensions"

    # Second pass: propagate calibrated scale proportionally across linked/remaining views by ratio!
    calibrated_refs = [v for v in views if v["scale"].get("px_per_unit") is not None]
    if calibrated_refs:
        ref = max(calibrated_refs, key=lambda vv: len(vv["dims_in_view"]) * 10 + (vv["bbox"][2] * vv["bbox"][3]))
        ref_ppu = float(ref["scale"]["px_per_unit"])
        ref_ratio = float(ref["scale"].get("ratio") or (tb_scale or {}).get("ratio") or 1.0)
        for v in views:
            if v["type"] == "isometric" or v["scale"].get("px_per_unit") is not None:
                continue
            v_ratio = v["scale"].get("ratio")
            if v_ratio is not None and ref_ratio > 0:
                est_ppu = ref_ppu * (float(v_ratio) / ref_ratio)
                v["scale"]["px_per_unit"] = round(est_ppu, 4)
                v["scale"]["calibrated"] = True
                v["scale"]["calibration_method"] = "ratio_from_linked_or_base_view"

    same_scale_views: dict[tuple[float, str], list[dict[str, Any]]] = {}
    for view in views:
        scale = view.get("scale") or {}
        if view.get("type") == "isometric" or not scale.get("calibrated"):
            continue
        try:
            px_per_unit = float(scale.get("px_per_unit"))
            ratio = float(scale.get("ratio") or (tb_scale or {}).get("ratio"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(px_per_unit) or px_per_unit <= 0 or not math.isfinite(ratio) or ratio <= 0:
            continue
        unit = str(scale.get("unit") or sheet_unit).strip().lower()
        same_scale_views.setdefault((round(ratio, 6), unit), []).append(view)

    for group in same_scale_views.values():
        if len(group) < 3:
            continue
        px_values = [float(view["scale"]["px_per_unit"]) for view in group]
        median_px_per_unit = float(statistics.median(px_values))
        for view in group:
            current_px_per_unit = float(view["scale"]["px_per_unit"])
            if abs(current_px_per_unit - median_px_per_unit) > 0.3 * median_px_per_unit:
                view["scale"]["px_per_unit"] = round(median_px_per_unit, 4)
                view["scale"]["calibration_method"] = "cross_view_scale_consistency"

    # Compute real physical bounds where calibrated (never assume 1:1 when uncalibrated!)
    for v in views:
        ppu = v["scale"].get("px_per_unit")
        geom_box = (v.get("_geom") or {}).get("geometry_bbox_px")
        bx, by, bw, bh = v["bbox"]
        if ppu and ppu > 0:
            v["real_bbox_units"] = {
                "bbox_width": round(bw / ppu, 3),
                "bbox_height": round(bh / ppu, 3),
                "part_width": round(geom_box[2] / ppu, 3) if geom_box else None,
                "part_height": round(geom_box[3] / ppu, 3) if geom_box else None,
                "unit": sheet_unit,
            }
        else:
            v["real_bbox_units"] = None


def _classify_part_turned_vs_prismatic(
    views: Sequence[dict[str, Any]],
    chars: Sequence[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    tokens: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Classify part as TURNED, PRISMATIC, or UNKNOWN with calibrated confidence and evidence."""
    turned_score = 0.0
    prismatic_score = 0.0
    evidence: list[str] = []

    ignored_view_ids = {v.get("id") for v in views if v.get("ignore_for_inspection")}
    active_chars = [c for c in chars if c.get("view_id") not in ignored_view_ids]
    non_iso_views = [v for v in views if v["type"] != "isometric" and not v.get("ignore_for_inspection")]
    concentric_views = 0
    outer_circle_views = 0
    rect_views = 0
    high_sym_views = 0
    bolt_pattern_views = 0
    concentric_in_rect_face = 0

    for v in non_iso_views:
        g = v.get("_geom") or {}
        vtype = v.get("type", "front")
        has_c_grp = g.get("concentric_groups", 0) >= 1
        has_oc = bool(g.get("has_outer_circle") and not g.get("has_outer_rectangle"))
        has_or = bool(g.get("has_outer_rectangle"))

        if has_c_grp and has_oc:
            concentric_views += 1
            outer_circle_views += 1
        elif has_oc:
            outer_circle_views += 1
        elif has_c_grp and has_or:
            # Stepped concentric hole inside a rectangular block face (counterbore in block/plate)
            concentric_in_rect_face += 1

        if has_or:
            rect_views += 1

        if max(g.get("symmetry_x", 0.0), g.get("symmetry_y", 0.0)) >= 0.75:
            high_sym_views += 1

        # Multiple small off-center holes inside a rectangular face view (excluding section views!)
        if vtype != "section" and has_or and not has_oc:
            if g.get("circles_count", 0) >= 2 and g.get("concentric_groups", 0) == 0:
                bolt_pattern_views += 1

    # Characteristic evidence: single-axis diameters vs multi-qty holes & linear lengths
    def _is_diam(d: dict[str, Any]) -> bool:
        t = str(d.get("type", "")).lower()
        if "diam" in t:
            return True
        raw = str(d.get("characteristic") or d.get("text") or "")
        return bool(re.search(r"(?:[ØQ]\s*\d|\b\d+(?:\.\d+)?\s*\([a-z]\d\))", raw, re.I))

    diam_vals = sorted(
        {
            round(float(d["nominal"]), 3)
            for d in active_chars
            if d.get("nominal") and _is_diam(d) and d.get("qty", 1) == 1
        }
    )
    multi_qty_holes = [
        d for d in active_chars if "diam" in str(d.get("type", "")).lower() and int(d.get("qty", 1)) >= 2
    ]
    lin_dims = [d for d in active_chars if "linear" in str(d.get("type", "")).lower()]
    has_section = any(v["type"] == "section" for v in non_iso_views)

    # Title block printed title & drawing notes clues
    tb_lines = ((layout or {}).get("title_block") or {}).get("lines") or []
    tb_md = ((layout or {}).get("title_block") or {}).get("metadata") or {}
    title_blobs = [str(x) for x in tb_lines if str(x).strip()]
    title_blobs.extend(str(tb_md.get(k)) for k in ("description", "title") if tb_md.get(k))
    if tokens:
        # OCR token order is not spatially meaningful and long drawing notes can
        # push the actual title out of a fixed tail window. Search the usual
        # lower-right title-block area instead.
        max_x = max((float((t.get("bbox") or [0, 0, 0, 0])[0]) + float((t.get("bbox") or [0, 0, 0, 0])[2]) for t in tokens if len(t.get("bbox") or []) >= 4), default=0.0)
        max_y = max((float((t.get("bbox") or [0, 0, 0, 0])[1]) + float((t.get("bbox") or [0, 0, 0, 0])[3]) for t in tokens if len(t.get("bbox") or []) >= 4), default=0.0)
        title_tokens = []
        for token in tokens:
            box = token.get("bbox") or []
            if len(box) < 4:
                continue
            cx = float(box[0]) + float(box[2]) / 2.0
            cy = float(box[1]) + float(box[3]) / 2.0
            token_text = str(token.get("text", ""))
            if (
                cx >= max_x * 0.52
                and cy >= max_y * 0.62
                and re.search(r"\b(?:PIN|SHAFT|SLEEVE|SPACER|BUSHING|PULLEY|ROD|AXLE|NIPPLE|COLLAR|PLATE|BLOCK|BRACKET|HOUSING|MANIFOLD|COVER|BASE|PANEL)\b", token_text, re.I)
            ):
                title_tokens.append(token_text)
        title_blobs.extend(title_tokens)
    title_text = " ".join(title_blobs).upper()

    m_turn_title = re.search(r"\b(?:PIN|SHAFT|SLEEVE|SPACER|BUSHING|PULLEY|ROD|AXLE|NIPPLE|COLLAR)\b", title_text)
    m_prism_title = re.search(r"\b(?:PLATE|BLOCK|BRACKET|HOUSING|MANIFOLD|COVER|BASE|PANEL)\b", title_text)
    has_lathe_features = bool(re.search(r"\bCENTER\s+HOLE\b|\bBOTH\s+ENDS\b|\b[A-Z]\d\b", title_text)) or any(
        "CENTER HOLE" in str(t.get("text", "")).upper() for t in (tokens or [])
    )

    if m_turn_title:
        turned_score += 0.40
        evidence.append(f"Printed drawing title identifies turned component ('{m_turn_title.group(0)}').")
    elif m_prism_title and not m_turn_title:
        prismatic_score += 0.40
        evidence.append(f"Printed drawing title identifies prismatic component ('{m_prism_title.group(0)}').")

    if has_lathe_features:
        turned_score += 0.25
        evidence.append("Drawing specifies lathe center holes or cylindrical features matching a turned body.")

    # TURNED Primary Evidence:
    # 1. Concentric circles in circular end view AND axis-symmetric side or section profile
    has_turned_end_and_sym = (concentric_views >= 1 and outer_circle_views >= 1 and high_sym_views >= 1)
    # 2. Stepped diameters along section view or side profile with centerline
    has_stepped_section = (has_section and len(diam_vals) >= 2)

    if has_turned_end_and_sym:
        turned_score += 0.60
        evidence.append("Concentric circles in circular end view paired with axis-symmetric side/section profile.")
    elif concentric_views >= 1 and outer_circle_views >= 1:
        turned_score += 0.35
        evidence.append("End view shows concentric circles with circular outer profile.")
    elif outer_circle_views >= 1 and high_sym_views >= 1:
        turned_score += 0.35
        evidence.append("Circular end profile paired with axis-symmetric side profile.")

    if has_stepped_section:
        turned_score += 0.40
        evidence.append(f"Section view exhibits stepped diameters ({len(diam_vals)} distinct Ø values: {diam_vals}).")
    elif len(diam_vals) >= 2 and (high_sym_views >= 1 or rect_views >= 1) and not bolt_pattern_views and concentric_in_rect_face == 0:
        turned_score += 0.30
        evidence.append(f"Stepped cylindrical diameters ({len(diam_vals)} distinct Ø values) along part axis.")
    elif len(diam_vals) >= 1 and has_section and outer_circle_views == 0 and rect_views <= 1 and concentric_in_rect_face == 0:
        turned_score += 0.20
        evidence.append("Diameter dimension paired with cross-sectional profile.")

    # PRISMATIC Evidence:
    # Concentric stepped holes located inside a rectangular block face (e.g. demo_block_inches)
    if (
        concentric_in_rect_face >= 1
        and outer_circle_views == 0
        and not has_stepped_section
        and not m_turn_title
    ):
        prismatic_score += 0.45
        evidence.append(f"Detected {concentric_in_rect_face} view(s) with stepped hole(s) inside rectangular face outline.")

    # Hole pattern in rectangular outline (only if not a turned body with flange bolt pattern)
    if bolt_pattern_views >= 1 and not (has_turned_end_and_sym or has_stepped_section or m_turn_title):
        prismatic_score += 0.45
        evidence.append(f"Detected {bolt_pattern_views} rectangular view(s) containing non-concentric hole patterns.")

    # Rectangular outlines with no circular end view (requires at least one prismatic feature: holes, slots, or dimensions)
    has_prismatic_cues = bool(concentric_in_rect_face >= 1 or bolt_pattern_views >= 1 or multi_qty_holes or len(lin_dims) >= 2 or m_prism_title)
    if rect_views >= 1 and outer_circle_views == 0 and not has_stepped_section and not m_turn_title and has_prismatic_cues:
        prismatic_score += 0.35
        evidence.append(f"Detected {rect_views} rectangular outline view(s) containing prismatic features.")

    if multi_qty_holes and outer_circle_views == 0 and not has_stepped_section and not m_turn_title:
        prismatic_score += 0.25
        evidence.append(f"Multi-quantity hole pattern callout ({sum(h.get('qty', 1) for h in multi_qty_holes)} holes).")

    if len(lin_dims) >= 3 and len(diam_vals) == 0 and outer_circle_views == 0 and not m_turn_title:
        prismatic_score += 0.20
        evidence.append("Dimension set dominated by orthogonal linear lengths.")

    # A hole circle in an end view or cross hole must not reduce TURNED when part has concentric circles + symmetric section
    if (has_turned_end_and_sym or has_stepped_section or (m_turn_title and (has_section or outer_circle_views >= 1))) and turned_score >= 0.50:
        # Genuine turned body: flange bolt patterns or cross holes do not indicate a prismatic part
        prismatic_score = 0.0

    total = turned_score + prismatic_score

    # WEAK EVIDENCE (< 0.35 total score) -> UNKNOWN
    if total < 0.35:
        return {
            "part_class": "UNKNOWN",
            "confidence": round(max(0.20, min(0.50, 0.25 + 0.5 * total)), 3),
            "needs_review": True,
            "turned_score": round(turned_score, 3),
            "prismatic_score": round(prismatic_score, 3),
            "evidence": evidence if evidence else ["Insufficient geometric and dimensional clues to determine part class."],
            "review_reason": "Weak geometric evidence; unable to classify as TURNED or PRISMATIC.",
        }

    # CONFLICTING / CLOSE EVIDENCE (margin < 0.20 and both sides have score >= 0.25) -> UNKNOWN
    margin = abs(turned_score - prismatic_score)
    if margin < 0.20 and turned_score >= 0.25 and prismatic_score >= 0.25:
        return {
            "part_class": "UNKNOWN",
            "confidence": round(max(0.30, min(0.55, 0.35 + 0.5 * margin)), 3),
            "needs_review": True,
            "turned_score": round(turned_score, 3),
            "prismatic_score": round(prismatic_score, 3),
            "evidence": evidence,
            "review_reason": f"Conflicting evidence: TURNED ({turned_score:.2f}) vs PRISMATIC ({prismatic_score:.2f}) margin too small.",
        }

    part_class = "TURNED" if turned_score > prismatic_score else "PRISMATIC"
    conf = round(min(0.98, 0.55 + 0.43 * (margin / max(0.40, total))), 3)
    needs_review = conf < 0.65 or margin < 0.25
    return {
        "part_class": part_class,
        "confidence": conf,
        "needs_review": needs_review,
        "turned_score": round(turned_score, 3),
        "prismatic_score": round(prismatic_score, 3),
        "evidence": evidence,
        "review_reason": (
            f"Moderate TURNED ({turned_score:.2f}) vs PRISMATIC ({prismatic_score:.2f}) margin ({margin:.2f})."
            if needs_review
            else None
        ),
    }


def analyze_views(
    characteristics_or_json: dict[str, Any] | Sequence[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    *,
    gray: np.ndarray | None = None,
    tokens: Sequence[dict[str, Any]] | None = None,
    out_path: str | Path | None = None,
    project_id: str = "default",
    budget: Any = None,
) -> dict[str, Any]:
    """Classify views, resolve scales, link section/detail/projection views, classify part & export `views.json`."""
    raw_chars, layout = _normalize_characteristics_input(characteristics_or_json, layout)
    tokens = list(tokens or [])
    md = (layout.get("title_block") or {}).get("metadata") or {}
    sheet_unit = str(md.get("units") or "mm")
    tb_scale = parse_view_scale(md.get("scale"))
    proj_type = _infer_projection_standard(layout, tokens)

    sheet_sz = layout.get("sheet_size")
    if gray is not None and gray.size > 0:
        H, W = gray.shape[:2]
    elif isinstance(sheet_sz, (list, tuple)) and len(sheet_sz) >= 2:
        W, H = int(sheet_sz[0]), int(sheet_sz[1])
    else:
        W, H = 1200, 900

    norm_chars = [_normalize_dim_entry(c) for c in raw_chars]
    all_lines = _group_tokens_to_lines(tokens)

    # Discover sheet-wide DETAIL titles and their local scales (e.g. DETAIL B \n SCALE 2.000)
    sheet_details: dict[str, dict[str, Any]] = {}
    for i, ln in enumerate(all_lines):
        txt = ln["text"].strip()
        if "SEE DETAIL" in txt.upper():
            continue
        m_d = _DETAIL_TITLE_RE.search(txt)
        if not m_d:
            continue
        let = m_d.group(1).upper()
        sc = parse_view_scale(txt)
        if not sc:
            for nxt in all_lines:
                if nxt is ln:
                    continue
                if _bbox_dist(ln["bbox"], nxt["bbox"]) <= max(80.0, 0.05 * max(W, H)):
                    sc_cand = parse_view_scale(nxt["text"])
                    if sc_cand:
                        sc = sc_cand
                        break
        sheet_details[let] = {"letter": let, "bbox": ln["bbox"], "scale": sc}

    # Discover sheet-wide SECTION titles and their local scales (e.g. SECTION A-A \n SCALE 1:1)
    sheet_sections: dict[str, dict[str, Any]] = {}
    for i, ln in enumerate(all_lines):
        txt = ln["text"].strip()
        m_s = _SECTION_LABEL_RE.search(txt)
        if not m_s:
            continue
        l1 = m_s.group(1).upper()
        l2 = (m_s.group(2) or l1).upper()
        code = f"{l1}-{l2}"
        sc = parse_view_scale(txt)
        if not sc:
            for nxt in all_lines:
                if nxt is ln:
                    continue
                if _bbox_dist(ln["bbox"], nxt["bbox"]) <= max(80.0, 0.05 * max(W, H)):
                    sc_cand = parse_view_scale(nxt["text"])
                    if sc_cand and "DETAIL" not in nxt["text"].upper():
                        sc = sc_cand
                        break
        sheet_sections[code] = {"code": code, "bbox": ln["bbox"], "scale": sc}

    # 1. Build initial view objects from layout["views"] (rejecting any label-only box and attaching its title to nearest view)
    raw_views_in = list(layout.get("views") or [])
    raw_views: list[dict[str, Any]] = []
    detached_view_titles: list[tuple[list[int], str]] = []
    for rv in raw_views_in:
        vb = [int(x) for x in rv["bbox"][:4]]
        inside_toks = [t for t in tokens if _point_in_bbox(*_bbox_center(t["bbox"]), vb, pad=10)]
        inside_txt = " ".join(str(t.get("text", "")).strip() for t in inside_toks).strip()
        is_pure_label = bool(
            inside_txt
            and (_SECTION_LABEL_RE.fullmatch(inside_txt) or _DETAIL_TITLE_RE.fullmatch(inside_txt) or _ISO_LABEL_RE.fullmatch(inside_txt))
            and vb[3] <= 0.11 * H
        )
        if is_pure_label and len(raw_views_in) > 1:
            detached_view_titles.append((vb, inside_txt))
        else:
            raw_views.append(dict(rv))

    for lbox, ltxt in detached_view_titles:
        if not raw_views:
            break
        nearest_rv = min(raw_views, key=lambda r: _bbox_dist(lbox, r["bbox"]))
        m_s = _SECTION_LABEL_RE.search(ltxt)
        m_d = _DETAIL_TITLE_RE.search(ltxt)
        m_i = _ISO_LABEL_RE.search(ltxt)
        if m_s:
            nearest_rv["view_type"] = "section"
            nearest_rv["label"] = f"Section {m_s.group(1).upper()}-{(m_s.group(2) or m_s.group(1)).upper()}"
        elif m_d:
            nearest_rv["view_type"] = "detail"
            nearest_rv["label"] = f"Detail {m_d.group(1).upper()}"
        elif m_i:
            nearest_rv["view_type"] = "isometric"
            nearest_rv["label"] = "Isometric View"
            nearest_rv["ignore_for_inspection"] = True

    views: list[dict[str, Any]] = []
    for idx, rv in enumerate(raw_views, start=1):
        vid = rv.get("id", idx)
        vb = [int(x) for x in rv["bbox"][:4]]
        near_toks = _collect_nearby_text(vb, tokens, (W, H))
        near_lines = _group_tokens_to_lines(near_toks)
        near_blob = " ".join(ln["text"] for ln in near_lines)

        vtype = str(rv.get("view_type") or "view").lower()
        vlabel = str(rv.get("label") or f"View {vid}")
        section_code: Optional[str] = None
        detail_letter: Optional[str] = None
        local_scale: Optional[dict[str, Any]] = None

        dims_here = [
            d
            for d in norm_chars
            if (d["view_id"] == vid)
            or (d["view_id"] is None and d["bbox"] and _point_in_bbox(*_bbox_center(d["bbox"]), vb, pad=max(24.0, 0.04 * max(W, H))))
        ]
        real_dim_count = sum(
            1 for d in dims_here
            if (d.get("nominal") is not None and d["nominal"] > 0) or "gdt" in str(d.get("cls") or "").lower()
        )
        inside_view_toks = [t for t in tokens if _point_in_bbox(*_bbox_center(t["bbox"]), vb, pad=22.0)]
        inside_view_blob = " ".join(str(t.get("text", "")).strip() for t in inside_view_toks)

        # Check explicit titles around view (never let a neighboring view's ISOMETRIC title override a dimensioned orthographic view!)
        explicit_layout_iso = (vtype == "isometric" or bool(rv.get("ignore_for_inspection"))) and (
            real_dim_count == 0 or bool(_ISO_LABEL_RE.search(vlabel))
        )
        m_iso = explicit_layout_iso or (
            bool(_ISO_LABEL_RE.search(inside_view_blob) or _ISO_LABEL_RE.search(vlabel))
            and real_dim_count < 2
            and vtype not in ("front", "side", "top", "section", "detail")
        )
        m_sec = _SECTION_LABEL_RE.search(near_blob)
        m_det = _DETAIL_TITLE_RE.search(near_blob)

        # Ensure "SEE DETAIL B" on a main view doesn't misclassify the main view as DETAIL B!
        if m_det:
            det_title_lines = [
                ln for ln in near_lines
                if _DETAIL_TITLE_RE.search(ln["text"]) and "SEE DETAIL" not in ln["text"].upper()
            ]
            m_det = _DETAIL_TITLE_RE.search(det_title_lines[0]["text"]) if det_title_lines else None

        # Check match against sheet-wide detected detail titles
        closest_detail = None
        for dlet, dinfo in sheet_details.items():
            if _bbox_dist(vb, dinfo["bbox"]) <= max(90.0, 0.12 * max(W, H)):
                closest_detail = dinfo
                break

        if m_iso:
            vtype = "isometric"
        else:
            if vtype == "isometric":
                vl = vlabel.lower()
                vtype = "top" if "top" in vl or "plan" in vl else ("side" if "side" in vl else "front")
            if m_sec or vtype == "section" or re.search(r"(?:^|\b)SECTION\b", near_blob, re.I):
                if m_sec:
                    l1 = m_sec.group(1).upper()
                    l2 = (m_sec.group(2) or l1).upper()
                    section_code = f"{l1}-{l2}"
                    vlabel = f"Section {section_code}"
                    if section_code in sheet_sections and sheet_sections[section_code]["scale"]:
                        local_scale = sheet_sections[section_code]["scale"]
                elif vtype != "section" or "VIEW" in vlabel.upper() or vlabel.startswith("View "):
                    vlabel = "Section View"
                vtype = "section"
            elif m_det or vtype == "detail" or closest_detail is not None:
                vtype = "detail"
                if m_det:
                    detail_letter = m_det.group(1).upper()
                elif closest_detail:
                    detail_letter = closest_detail["letter"]
                elif "Detail" in vlabel:
                    m_v = _DETAIL_TITLE_RE.search(vlabel)
                    if m_v:
                        detail_letter = m_v.group(1).upper()
                if detail_letter:
                    vlabel = f"Detail {detail_letter}"
                    if detail_letter in sheet_details and sheet_details[detail_letter]["scale"]:
                        local_scale = sheet_details[detail_letter]["scale"]

        # Read local scale specifically associated with this view title/border if not already found
        if local_scale is None:
            for ln in near_lines:
                # Do NOT let section or front view steal a scale belonging to a Detail title!
                if vtype != "detail" and any(d["letter"] in ln["text"].upper() for d in sheet_details.values()):
                    continue
                parsed_sc = parse_view_scale(ln["text"])
                if parsed_sc:
                    if "SCALE" in ln["text"].upper() or vtype in ("section", "detail") or re.fullmatch(r"\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\s*", ln["text"]):
                        local_scale = parsed_sc
                        break

        if local_scale:
            scale_obj = {
                "text": local_scale["text"],
                "ratio": local_scale["ratio"],
                "source": "view_label",
                "px_per_unit": None,
                "calibrated": False,
                "assumed_1_to_1": False,
            }
        elif tb_scale:
            scale_obj = {
                "text": tb_scale["text"],
                "ratio": tb_scale["ratio"],
                "source": "title_block",
                "px_per_unit": None,
                "calibrated": False,
                "assumed_1_to_1": False,
            }
        else:
            scale_obj = {
                "text": "unknown",
                "ratio": None,
                "source": "unverified",
                "px_per_unit": None,
                "calibrated": False,
                "assumed_1_to_1": False,
            }

        geom = _extract_view_geometry_signals(gray, vb, tokens)

        views.append(
            {
                "id": vid,
                "label": vlabel,
                "type": vtype if vtype in VIEW_TYPES else "front",
                "projection_role": None,
                "ignore_for_inspection": bool(vtype == "isometric" or rv.get("ignore_for_inspection")),
                "ignore_reason": rv.get("ignore_reason"),
                "scale": scale_obj,
                "bbox": vb,
                "real_bbox_units": None,
                "linked_views": [],
                "dims_in_view": dims_here,
                "section_code": section_code,
                "detail_letter": detail_letter,
                "geometry_signals": {k: v for k, v in geom.items() if k != "geometry_bbox_px"},
                "_geom": geom,
            }
        )

    # 2. Detect cutting-plane arrows (A-A) & detail circles (SEE DETAIL B) across views
    cutting_planes = _detect_cutting_planes(views, tokens, (W, H))
    detail_letters = {v["detail_letter"] for v in views if v.get("detail_letter")}
    detail_callouts = _detect_detail_callouts(views, all_lines, detail_letters, (W, H))

    def _add_link(v_src: dict[str, Any], v_dst: dict[str, Any], relation: str) -> None:
        if v_src["id"] == v_dst["id"]:
            return
        if not any(l["view_id"] == v_dst["id"] and l["relation"] == relation for l in v_src["linked_views"]):
            v_src["linked_views"].append({"view_id": v_dst["id"], "label": v_dst["label"], "relation": relation})

    # Link cutting planes -> section views
    for cp in cutting_planes:
        host = next((v for v in views if v["id"] == cp["view_id"]), None)
        if not host:
            continue
        sec_matches = [
            v for v in views
            if v["type"] == "section" and (v.get("section_code") == cp["section_code"] or not v.get("section_code"))
        ]
        for sv in sec_matches:
            _add_link(host, sv, f"cuts_{cp['section_code']}")
            _add_link(sv, host, f"section_of_{cp['section_code']}")
            # Orient circular/parent view as top/front if it had generic role
            if cp["orientation"] == "horizontal" and sv["bbox"][1] > host["bbox"][1]:
                if proj_type == "third_angle" and host["type"] in ("view", "front", "top"):
                    host["type"] = "top"
                    host["label"] = "Top View"
                    host["projection_role"] = "top"

    # Link detail callouts -> detail views
    for dc in detail_callouts:
        host = next((v for v in views if v["id"] == dc["host_view_id"]), None)
        if not host:
            continue
        for dv in views:
            if dv["type"] == "detail" and dv.get("detail_letter") == dc["detail_letter"]:
                _add_link(host, dv, f"detail_circle_{dc['detail_letter']}")
                _add_link(dv, host, f"detail_from_{dc['detail_letter']}")

    # 3. Projection-aware orthographic classification (1st vs 3rd Angle)
    ortho_candidates = [v for v in views if v["type"] in ("front", "top", "side", "view") and not v["ignore_for_inspection"]]
    if ortho_candidates:
        front_v = next((v for v in ortho_candidates if v["type"] == "front"), None)
        if front_v is None:
            front_v = max(ortho_candidates, key=lambda v: v["bbox"][2] * v["bbox"][3])
            front_v["type"] = "front"
            front_v["label"] = "Front View"
            front_v["projection_role"] = "front"

        fcx, fcy = _bbox_center(front_v["bbox"])
        fw, fh = front_v["bbox"][2], front_v["bbox"][3]
        for v in ortho_candidates:
            if v["id"] == front_v["id"]:
                continue
            vcx, vcy = _bbox_center(v["bbox"])
            dx, dy = vcx - fcx, vcy - fcy
            if abs(dy) <= 0.65 * max(fh, v["bbox"][3]) and abs(dx) > 0.35 * fw:
                v["type"] = "side"
                if proj_type == "first_angle":
                    v["projection_role"] = "right_side" if dx < 0 else "left_side"
                else:
                    v["projection_role"] = "left_side" if dx < 0 else "right_side"
                v["label"] = "Side View"
                _add_link(front_v, v, f"orthographic_{v['projection_role']}")
                _add_link(v, front_v, "orthographic_front")
            elif abs(dx) <= 0.65 * max(fw, v["bbox"][2]) and abs(dy) > 0.35 * fh:
                v["type"] = "top"
                if proj_type == "first_angle":
                    v["projection_role"] = "top" if dy > 0 else "bottom"
                else:
                    v["projection_role"] = "top" if dy < 0 else "bottom"
                v["label"] = "Top View"
                _add_link(front_v, v, f"orthographic_{v['projection_role']}")
                _add_link(v, front_v, "orthographic_front")

    # 4. Calibrate pixel -> real unit per view (using dimensions + ratios, never assuming 1:1)
    _calibrate_pixels_to_units(views, sheet_unit, tb_scale)

    # 5. Classify part: TURNED vs PRISMATIC
    part_cls = _classify_part_turned_vs_prismatic(views, norm_chars, layout=layout, tokens=tokens)

    # Strip internal `_geom` scratch dict before JSON output
    clean_views: list[dict[str, Any]] = []
    for v in views:
        v_clean = {k: val for k, val in v.items() if not k.startswith("_")}
        clean_views.append(v_clean)

    # Optional Gemini 3.5 Flash-Lite multi-view semantic classification (shadow or active)
    ai_view_prov = None
    if gray is not None and getattr(gray, "size", 0) > 0 and clean_views:
        try:
            from inspection.ai_assist import classify_views_with_gemini

            vlm_views = classify_views_with_gemini(
                gray,
                clean_views,
                layout=layout,
                project_id=project_id,
                budget=budget,
            )
            if vlm_views and vlm_views.get("result"):
                vres = vlm_views["result"]
                ai_view_prov = vlm_views.get("provenance")
                if vres.get("projection_angle") in ("first_angle", "third_angle") and proj_type == "unknown":
                    proj_type = vres["projection_angle"]
                by_vid = {int(item["view_id"]): item for item in (vres.get("views") or []) if item.get("view_id") is not None}
                scale_updated = False
                for cv_item in clean_views:
                    vid = cv_item.get("id")
                    if vid is not None and int(vid) in by_vid:
                        v_pred = by_vid[int(vid)]
                        if v_pred.get("confidence", 0.0) >= 0.72 and v_pred.get("view_type") not in (None, "unknown"):
                            # Preserve explicit section/detail labels when already identified
                            if cv_item.get("type") in ("view", "front", "top", "side"):
                                cv_item["type"] = v_pred["view_type"]
                                cv_item["ignore_for_inspection"] = (v_pred["view_type"] == "isometric")
                        if v_pred.get("scale_text") and v_pred.get("confidence", 0.0) >= 0.75:
                            p_vsc = parse_view_scale(v_pred["scale_text"])
                            if p_vsc and ((cv_item.get("scale") or {}).get("source") != "view_label" or (cv_item.get("scale") or {}).get("ratio") != p_vsc["ratio"]):
                                cv_item["scale"] = {
                                    "text": p_vsc["text"],
                                    "ratio": p_vsc["ratio"],
                                    "source": "vlm_view_label",
                                    "px_per_unit": None,
                                    "calibrated": False,
                                    "assumed_1_to_1": False,
                                }
                                scale_updated = True
                        cv_item["ai_provenance"] = ai_view_prov
                if scale_updated:
                    # Re-calibrate real_bbox_units using updated per-view scales (e.g. 2:1 circular view)
                    raw_by_id = {v.get("id"): v for v in views}
                    for cv_item in clean_views:
                        rv = raw_by_id.get(cv_item.get("id"))
                        if rv is not None:
                            rv["type"] = cv_item["type"]
                            rv["ignore_for_inspection"] = cv_item["ignore_for_inspection"]
                            rv["scale"] = cv_item["scale"]
                    _calibrate_pixels_to_units(views, sheet_unit, tb_scale)
                    for cv_item in clean_views:
                        rv = raw_by_id.get(cv_item.get("id"))
                        if rv is not None:
                            cv_item["scale"] = rv.get("scale")
                            cv_item["real_bbox_units"] = rv.get("real_bbox_units")
                if part_cls.get("needs_review") and vres.get("part_class") in ("TURNED", "PRISMATIC"):
                    part_cls["part_class"] = vres["part_class"]
                    part_cls["ai_provenance"] = ai_view_prov
        except Exception as exc:
            logger.debug("Gemini view classification skipped: %s", exc)

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "projection": proj_type,
        "unit": sheet_unit,
        "title_block_scale": tb_scale,
        "part_classification": part_cls,
        "cutting_planes": cutting_planes,
        "detail_callouts": detail_callouts,
        "drawing_text": " ".join(str(t.get("text", "")).strip() for t in tokens if str(t.get("text", "")).strip()),
        "drawing_tokens": [
            {"text": str(t.get("text", "")), "bbox": list(t.get("bbox") or [])}
            for t in tokens if str(t.get("text", "")).strip() and len(t.get("bbox") or []) >= 4
        ],
        "views": clean_views,
        **({"ai_provenance": ai_view_prov} if ai_view_prov else {}),
    }

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return result


__all__ = [
    "VIEW_TYPES",
    "parse_view_scale",
    "analyze_views",
]
