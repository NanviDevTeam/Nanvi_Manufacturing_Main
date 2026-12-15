"""Gemini 3.5 Flash-Lite AI assistance for Ballooning and 3D CAD Accuracy.

Implements:
- Ballooning P0: Skeleton/graph candidate leader-line builder & Gemini visual picker
- Ballooning P0: Crop OCR/GD&T recovery with Unicode legend, two-pass critical check,
  OCR+regex cross-check, hard plausibility flags, and full provenance
- Ballooning P1: View-level hint-and-snap sweep (Gemini [0, 1000] boxes snapped to ink pixels)
- 3D P0: Multi-view semantic classifier (`gemini-3.5-flash-lite` + escalation)
- 3D P0: Constrained `FeatureTree` mapper (strict feature-type enums + mandatory `source_dim_id`/formula binding)
- 3D P1: Fixed-camera silhouette XOR diff renderer & capped 3D-vs-2D visual QA
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Literal, Optional, Sequence

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.gemini_client import (
    GDT_UNICODE_LEGEND,
    DrawingBudgetTracker,
    build_provenance,
    call_with_escalation_sync,
    encode_image_png,
    generate_structured_vision_sync,
    log_shadow_event,
    redact_title_block_pii,
    shadow_mode_enabled,
    vision_enabled,
)
from inspection.parser import parse_dimension, parse_gdt_frame

logger = logging.getLogger("nanvi.inspection.ai_assist")

PROMPT_VERSION_BALLOON = "balloon_link_v1.0"
PROMPT_VERSION_CROP_OCR = "crop_ocr_v1.1"
PROMPT_VERSION_DETECT_SWEEP = "detect_sweep_v1.0"
PROMPT_VERSION_VIEWS = "view_classify_v1.0"
PROMPT_VERSION_FEATURES = "feature_tree_v1.2"
PROMPT_VERSION_3D_QA = "3d_visual_qa_v1.0"

MAX_3D_QA_ITERATIONS = 2

CANONICAL_FEATURE_TYPES = Literal[
    "base_block",
    "outer_cylinder",
    "revolve_profile",
    "spur_gear",
    "through_hole",
    "hole",
    "hole_pattern",
    "tapped_hole",
    "external_thread",
    "keyway",
    "groove",
    "groove_pattern",
    "step",
    "taper",
    "counterbore",
    "countersink",
    "slot",
    "pocket",
    "boss",
    "chamfer",
    "fillet",
]


# ---------------------------------------------------------------------------
# Pydantic Schemas (never duplicated in prompts; allow null / "illegible")
# ---------------------------------------------------------------------------


class BalloonPickResponse(BaseModel):
    status: Literal["matched", "none", "illegible", "revision_or_zone_noise"]
    selected_candidate_id: Optional[str] = None
    selected_path_id: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class CropCalloutResponse(BaseModel):
    status: Literal["ok", "illegible", "not_a_dimension"]
    normalized_text: Optional[str] = None
    kind: Optional[
        Literal[
            "linear",
            "diameter",
            "radius",
            "angle",
            "chamfer",
            "thread",
            "gdt",
            "surface_finish",
            "datum",
            "note",
        ]
    ] = None
    qty: Optional[int] = None
    nominal: Optional[float] = None
    tol_plus: Optional[float] = None
    tol_minus: Optional[float] = None
    unit: Optional[Literal["mm", "in", "cm", "deg"]] = None
    depth: Optional[float] = None
    gdt_symbol: Optional[str] = None
    diameter_zone: Optional[bool] = None
    modifiers: list[str] = Field(default_factory=list)
    datums: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class BatchCropCalloutItem(CropCalloutResponse):
    item_key: str


class BatchCropCalloutResponse(BaseModel):
    items: list[BatchCropCalloutItem] = Field(default_factory=list)


class TitleBlockMetadataResponse(BaseModel):
    part_name: Optional[str] = None
    drawing_number: Optional[str] = None
    material: Optional[str] = None
    finish: Optional[str] = None
    scale: Optional[str] = None
    projection: Optional[Literal["first_angle", "third_angle", "unknown"]] = None
    units: Optional[Literal["mm", "in", "cm"]] = None
    weight_grams: Optional[float] = None
    general_tolerance_text: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)


class HintedCalloutBox(BaseModel):
    box_2d: list[int] = Field(min_length=4, max_length=4)  # [ymin, xmin, ymax, xmax] in [0, 1000]
    hint_text: Optional[str] = None
    kind: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)


class ViewSweepResponse(BaseModel):
    hints: list[HintedCalloutBox] = Field(default_factory=list)


class ViewLabelItem(BaseModel):
    view_id: int
    view_type: Literal["front", "top", "side", "bottom", "section", "detail", "isometric", "unknown"]
    scale_text: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)


class ViewClassificationResponse(BaseModel):
    part_class: Literal["TURNED", "PRISMATIC", "FLANGE", "GEAR", "SHEET_METAL", "UNKNOWN"]
    projection_angle: Literal["first_angle", "third_angle", "unknown"]
    views: list[ViewLabelItem] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class BoundParam(BaseModel):
    field_name: str
    value: Optional[float] = None
    source_dim_id: Optional[str] = None
    balloon_number: Optional[str] = None
    formula: Optional[str] = None


class ConstrainedFeature(BaseModel):
    feature_type: CANONICAL_FEATURE_TYPES
    source_view_id: Optional[int] = None
    at: Optional[Literal["top", "bottom", "center"]] = None
    params: list[BoundParam] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class ConstrainedFeatureTreeResponse(BaseModel):
    part_class: Literal["TURNED", "PRISMATIC"]
    unit: Literal["mm", "in", "cm"]
    features: list[ConstrainedFeature] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class Visual3DQAResponse(BaseModel):
    status: Literal["match", "mismatch", "illegible"]
    discrepancy_kinds: list[
        Literal[
            "missing_bore_or_hole",
            "boss_vs_hole_sign",
            "wrong_axis_or_orientation",
            "missing_step_or_groove",
            "scale_or_proportion_error",
            "other",
        ]
    ] = Field(default_factory=list)
    summary: str = ""
    confidence: float = Field(ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Plausibility & Cross-Check Helpers
# ---------------------------------------------------------------------------


def check_hard_plausibility(parsed: dict[str, Any] | None, cls: str = "linear_dim") -> list[tuple[str, str]]:
    """Return hard plausibility flags (`tolerance_exceeds_nominal`, `invalid_limits`, `non_positive_nominal`)."""
    if not isinstance(parsed, dict):
        return []
    flags: list[tuple[str, str]] = []
    nom = parsed.get("nominal")
    tp = parsed.get("tol_plus")
    tm = parsed.get("tol_minus")
    vmin = parsed.get("min")
    vmax = parsed.get("max")

    if cls != "gdt_frame" and not parsed.get("is_reference"):
        if nom is not None and float(nom) <= 0.0:
            flags.append(("non_positive_nominal", f"Nominal <= 0 ({nom})"))
        if vmin is not None and vmax is not None and float(vmin) >= float(vmax):
            flags.append(("invalid_limits", f"Invalid tolerance limits: min ({vmin}) >= max ({vmax})"))
        if nom is not None and float(nom) > 0.0:
            band = abs(float(tp or 0.0)) + abs(float(tm or 0.0))
            if band > float(nom):
                flags.append(
                    (
                        "tolerance_exceeds_nominal",
                        f"Plausibility failure: total tolerance band ({band:g}) > nominal ({float(nom):g})",
                    )
                )
    return flags


def cross_check_ocr_and_vlm(
    ocr_text: str,
    ocr_parsed: dict[str, Any] | None,
    vlm_resp: CropCalloutResponse,
    *,
    default_unit: str = "mm",
) -> dict[str, Any]:
    """Cross-check Gemini reading against OCR + regex parser (`inspection/parser.py`).

    - If VLM says 'illegible' or 'not_a_dimension': never guess; keep needs_review=True.
    - Parse VLM's `normalized_text` with deterministic `parser.py`.
    - Agree -> `agreed` (auto-accept eligible).
    - Disagree -> `disagreed_needs_review` (show both OCR and VLM readings).
    """
    if vlm_resp.status != "ok" or not vlm_resp.normalized_text:
        return {
            "cross_check_status": "illegible" if vlm_resp.status == "illegible" else "not_a_dimension",
            "agreed": False,
            "needs_review": True,
            "ocr_reading": ocr_text,
            "vlm_reading": vlm_resp.normalized_text or vlm_resp.status,
            "merged_parsed": ocr_parsed or {},
        }

    vlm_txt = str(vlm_resp.normalized_text).strip()
    sym_vlm = str(getattr(vlm_resp, "gdt_symbol", None) or "").strip()
    if sym_vlm and not vlm_txt.startswith(sym_vlm) and (vlm_resp.kind == "gdt" or parse_gdt_frame(f"{sym_vlm} {vlm_txt}", default_unit=vlm_resp.unit or default_unit)):
        vlm_txt = f"{sym_vlm} {vlm_txt}".strip()
    m_sf = re.search(r"\b(R[aztq]|Sa|Sq|N)\s*(\d+(?:[.,]\d+)?)", vlm_txt, re.I)
    if (vlm_resp.kind == "surface_finish" or m_sf) and not parse_gdt_frame(vlm_txt, default_unit=vlm_resp.unit or default_unit):
        sf_param = m_sf.group(1) if m_sf else "Ra"
        sf_val = float(m_sf.group(2).replace(",", ".")) if m_sf else (float(vlm_resp.nominal) if vlm_resp.nominal is not None else None)
        vlm_gdt = None
        vlm_dim = None
        vlm_parsed: dict[str, Any] = {
            "kind": "SURFACE_FINISH",
            "parameter": sf_param,
            "value": sf_val,
            "roughness_ra": sf_val,
            "unit": "um",
            "raw_text": vlm_txt,
        }
    else:
        vlm_gdt = parse_gdt_frame(vlm_txt, default_unit=vlm_resp.unit or default_unit)
        vlm_dim = None if vlm_gdt else parse_dimension(vlm_txt, default_unit=vlm_resp.unit or default_unit)
        vlm_parsed = vlm_gdt or vlm_dim or {}
    if not vlm_parsed and vlm_resp.nominal is not None:
        vlm_parsed = {
            "nominal": vlm_resp.nominal,
            "tol_plus": vlm_resp.tol_plus,
            "tol_minus": abs(vlm_resp.tol_minus) if vlm_resp.tol_minus is not None else None,
            "unit": vlm_resp.unit or default_unit,
            "qty": vlm_resp.qty or 1,
        }

    ocr_p = ocr_parsed or {}
    ocr_nom = ocr_p.get("nominal") if ocr_p.get("nominal") is not None else ocr_p.get("value")
    vlm_nom = vlm_parsed.get("nominal") if vlm_parsed.get("nominal") is not None else vlm_parsed.get("value")
    if vlm_nom is None:
        vlm_nom = vlm_resp.nominal

    def _close(a: Any, b: Any) -> bool:
        if a is None and b is None:
            return True
        if a is None or b is None:
            return False
        try:
            fa, fb = float(a), float(b)
            return abs(fa - fb) <= max(0.01, 0.005 * max(abs(fa), abs(fb)))
        except (TypeError, ValueError):
            return str(a).strip() == str(b).strip()

    ocr_clean = re.sub(r"\s+", "", (ocr_text or "").upper())
    vlm_clean = re.sub(r"\s+", "", vlm_txt.upper())
    agreed = False
    if ocr_clean and vlm_clean and ocr_clean == vlm_clean:
        agreed = True
    elif ocr_nom is not None and vlm_nom is not None and _close(ocr_nom, vlm_nom):
        # Also require tolerances to agree when both present
        tp_ok = _close(ocr_p.get("tol_plus"), vlm_parsed.get("tol_plus"))
        tm_ok = _close(ocr_p.get("tol_minus"), vlm_parsed.get("tol_minus"))
        agreed = tp_ok and tm_ok

    # Detect clearly garbled/broken OCR strings (e.g. "2391", "30'9.015", "30.8:28", "1,5*-2")
    ocr_garbled = bool(
        not ocr_text.strip()
        or any(ch in ocr_text for ch in ("'", "*", ":"))
        or ocr_nom is None
        or (ocr_nom is not None and float(ocr_nom) > 500.0 and vlm_nom is not None and float(vlm_nom) < 300.0)
    )

    cls_for_plaus = "gdt_frame" if (vlm_gdt or str(vlm_parsed.get("kind") or "").upper() in ("GDT", "SURFACE_FINISH")) else "linear_dim"
    hard_flags = check_hard_plausibility(vlm_parsed, cls=cls_for_plaus)
    needs_review = (not agreed) or bool(hard_flags)
    if agreed and not hard_flags:
        status_str = "agreed"
    elif ocr_garbled and vlm_parsed and vlm_resp.confidence >= 0.85 and not hard_flags:
        status_str = "vlm_repaired_ocr_needs_review"
    else:
        status_str = "disagreed_needs_review"

    return {
        "cross_check_status": status_str,
        "agreed": agreed,
        "ocr_garbled": ocr_garbled,
        "needs_review": needs_review,
        "ocr_reading": ocr_text,
        "vlm_reading": vlm_txt,
        "vlm_parsed": vlm_parsed,
        "hard_flags": hard_flags,
        "merged_parsed": vlm_parsed if ((agreed or ocr_garbled) and vlm_parsed) else (ocr_p or vlm_parsed),
    }


# ---------------------------------------------------------------------------
# P0 Ballooning 1: Skeleton / Connectivity-Graph Candidate Leader Picker
# ---------------------------------------------------------------------------


def build_skeleton_candidate_paths(
    gray: np.ndarray,
    balloon_bbox: Sequence[float],
    candidates: Sequence[dict[str, Any]],
    *,
    pad: int = 220,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build candidate leader paths from a balloon to nearby targets using OpenCV skeletonization/BFS.

    Returns `(annotated_bgr_crop, candidate_metadata_list)`.
    """
    gh, gw = gray.shape[:2]
    bx, by, bw, bh = [float(v) for v in balloon_bbox[:4]]
    bcx, bcy = bx + bw / 2.0, by + bh / 2.0

    x0 = max(0, int(round(bcx - pad)))
    y0 = max(0, int(round(bcy - pad)))
    x1 = min(gw, int(round(bcx + pad)))
    y1 = min(gh, int(round(bcy + pad)))
    for c in candidates:
        cx, cy, cw, ch = [float(v) for v in (c.get("bbox") or [0, 0, 0, 0])[:4]]
        x0 = max(0, min(x0, int(round(cx - 24))))
        y0 = max(0, min(y0, int(round(cy - 24))))
        x1 = min(gw, max(x1, int(round(cx + cw + 24))))
        y1 = min(gh, max(y1, int(round(cy + ch + 24))))

    crop = gray[y0:y1, x0:x1]
    vis = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    _, bin_inv = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Morphological thinning / skeleton-like mask via 3x3 close + erode-dilate residue
    closed = cv2.morphologyEx(bin_inv, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num_lbl, labels, _, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), connectivity=8)

    # Labels touching the outer ring of the balloon bbox
    bl_x0 = max(0, int(round(bx - x0 - 4)))
    bl_y0 = max(0, int(round(by - y0 - 4)))
    bl_x1 = min(crop.shape[1], int(round(bx + bw - x0 + 4)))
    bl_y1 = min(crop.shape[0], int(round(by + bh - y0 + 4)))
    balloon_lbls = set(np.unique(labels[bl_y0:bl_y1, bl_x0:bl_x1]).tolist()) - {0}

    cv2.rectangle(
        vis,
        (max(0, int(round(bx - x0))), max(0, int(round(by - y0)))),
        (min(vis.shape[1] - 1, int(round(bx + bw - x0))), min(vis.shape[0] - 1, int(round(by + bh - y0)))),
        (0, 0, 255),
        2,
    )
    cv2.putText(vis, "BALLOON", (max(2, int(round(bx - x0))), max(14, int(round(by - y0 - 4)))), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    palette = [(0, 140, 255), (0, 175, 0), (220, 60, 0), (180, 0, 180), (0, 165, 165), (120, 80, 220)]
    cand_meta: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates[:6]):
        cid = f"C{idx + 1}"
        pid = f"P{idx + 1}"
        cb = cand.get("bbox") or [0, 0, 0, 0]
        rx0 = max(0, int(round(cb[0] - x0)))
        ry0 = max(0, int(round(cb[1] - y0)))
        rx1 = min(vis.shape[1] - 1, int(round(cb[0] + cb[2] - x0)))
        ry1 = min(vis.shape[0] - 1, int(round(cb[1] + cb[3] - y0)))
        col = palette[idx % len(palette)]
        cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), col, 2)
        cv2.putText(vis, f"[{cid}]", (rx0, max(14, ry0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)

        t_lbls = set(np.unique(labels[max(0, ry0 - 5):min(crop.shape[0], ry1 + 5), max(0, rx0 - 5):min(crop.shape[1], rx1 + 5)]).tolist()) - {0}
        connected = bool(balloon_lbls & t_lbls)
        # Draw dashed/labelled candidate path hint line
        p_start = (int(round(bcx - x0)), int(round(bcy - y0)))
        p_end = ((rx0 + rx1) // 2, (ry0 + ry1) // 2)
        if connected:
            cv2.line(vis, p_start, p_end, col, 1, cv2.LINE_AA)
            cv2.putText(vis, pid, ((p_start[0] + p_end[0]) // 2, (p_start[1] + p_end[1]) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

        cand_meta.append(
            {
                "candidate_id": cid,
                "path_id": pid,
                "target_id": cand.get("id"),
                "text": cand.get("text") or "",
                "connected_via_ink_graph": connected,
            }
        )
    return vis, cand_meta


def resolve_balloon_target_with_gemini(
    gray: np.ndarray,
    balloon: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    *,
    project_id: str = "default",
    budget: Optional[DrawingBudgetTracker] = None,
    shadow_mode: Optional[bool] = None,
) -> Optional[dict[str, Any]]:
    """Ask Gemini 3.5 Flash-Lite to choose among skeleton/connectivity-graph candidates for a raster balloon."""
    if not vision_enabled() or not candidates:
        return None
    is_shadow = shadow_mode_enabled() if shadow_mode is None else shadow_mode
    vis_bgr, cand_meta = build_skeleton_candidate_paths(gray, balloon["bbox"], candidates)
    img_bytes = encode_image_png(vis_bgr)

    cand_lines = "\n".join(
        f"- {c['candidate_id']} (path {c['path_id']}, ink_connected={c['connected_via_ink_graph']}): {c['text']!r}"
        for c in cand_meta
    )
    prompt = (
        f"Balloon #{balloon.get('balloon_number')} is outlined in RED ('BALLOON'). "
        "Follow its printed leader line to pick which labeled candidate box [C1..C6] it points to.\n"
        "Candidates:\n"
        f"{cand_lines}\n"
        "If the leader line does not clearly connect to any candidate, return status='none'. "
        "If the image is unreadable, return status='illegible'. "
        "If it is a revision triangle or border zone marker rather than an inspection balloon, return status='revision_or_zone_noise'."
    )
    parsed, meta = generate_structured_vision_sync(
        images=[(img_bytes, "image/png", "high")],
        prompt=prompt,
        schema_cls=BalloonPickResponse,
        prompt_version=PROMPT_VERSION_BALLOON,
        task="balloon_link",
        budget=budget,
    )
    if parsed is None:
        return None

    chosen = next(
        (c for c in cand_meta if c["candidate_id"] == parsed.selected_candidate_id),
        None,
    )
    target_item = next(
        (cand for cand in candidates if chosen and cand.get("id") == chosen["target_id"]),
        None,
    )
    usage = meta.get("usage") or {}
    log_shadow_event(
        trigger="balloon_link",
        project_id=project_id,
        item_id=str(balloon.get("id") or balloon.get("balloon_number") or ""),
        deterministic_value=balloon.get("linked_to_id"),
        vlm_value=chosen["target_id"] if chosen else parsed.status,
        agreed=(chosen is not None and chosen["target_id"] == balloon.get("linked_to_id")),
        applied=(not is_shadow and parsed.status == "matched" and target_item is not None and parsed.confidence >= 0.70),
        model_version=str(meta.get("model_version") or ""),
        prompt_version=PROMPT_VERSION_BALLOON,
        cost_usd=float(usage.get("cost_usd") or 0.0),
        latency_s=float(meta.get("elapsed_seconds") or 0.0),
    )

    if is_shadow:
        return None
    if parsed.status != "matched" or target_item is None or parsed.confidence < 0.70:
        return None
    return {
        "target": target_item,
        "provenance": build_provenance(
            source="vlm",
            model_version=str(meta.get("model_version") or ""),
            prompt_version=PROMPT_VERSION_BALLOON,
            confidence=parsed.confidence,
            crop_hash=str(meta.get("crop_hash") or ""),
            cross_check_status="vlm_only",
        ),
    }


# ---------------------------------------------------------------------------
# P0 Ballooning 2: Crop OCR/GD&T Recovery + Two-Pass + OCR/Regex Cross-Check
# ---------------------------------------------------------------------------


def recover_callout_crop_with_gemini(
    crop_gray: np.ndarray,
    ocr_text: str = "",
    ocr_parsed: dict[str, Any] | None = None,
    *,
    default_unit: str = "mm",
    critical_two_pass: bool = True,
    project_id: str = "default",
    item_id: str = "",
    budget: Optional[DrawingBudgetTracker] = None,
    shadow_mode: Optional[bool] = None,
) -> Optional[dict[str, Any]]:
    """Read a padded callout crop with Gemini 3.5 Flash-Lite, run two-pass check on critical items,
    and cross-check against OCR + regex (`parser.py`)."""
    if not vision_enabled() or crop_gray is None or crop_gray.size == 0:
        return None
    is_shadow = shadow_mode_enabled() if shadow_mode is None else shadow_mode

    # Upscale small crops slightly for clean reading while keeping bounding clarity
    ch, cw = crop_gray.shape[:2]
    scale = max(1.0, min(3.0, 120.0 / max(1, min(ch, cw))))
    work = crop_gray if scale <= 1.05 else cv2.resize(crop_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(work, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
    img_bytes = encode_image_png(padded)

    prompt = (
        f"{GDT_UNICODE_LEGEND}\n\n"
        "Read the engineering drawing callout in this crop.\n"
        f"Existing deterministic OCR text (may contain glyph errors): {ocr_text!r}\n"
        "Return status='illegible' with null fields if the crop is too blurry to read reliably."
    )
    pass1, meta1 = generate_structured_vision_sync(
        images=[(img_bytes, "image/png", "high")],
        prompt=prompt,
        schema_cls=CropCalloutResponse,
        prompt_version=PROMPT_VERSION_CROP_OCR,
        task="crop_ocr",
        budget=budget,
    )
    if pass1 is None:
        return None

    two_pass_disagreed = False
    is_critical = critical_two_pass and (
        pass1.kind == "gdt"
        or pass1.tol_plus is not None
        or pass1.tol_minus is not None
        or (ocr_parsed or {}).get("tol_plus") is not None
        or "gdt" in str((ocr_parsed or {}).get("kind") or "").lower()
    )
    if is_critical and pass1.status == "ok":
        # Pass 2: CLAHE contrast-normalized ultra_high resolution verification
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(padded)
        img_bytes2 = encode_image_png(clahe)
        pass2, _ = generate_structured_vision_sync(
            images=[(img_bytes2, "image/png", "ultra_high")],
            prompt=prompt + "\n[Verification pass on contrast-enhanced crop]",
            schema_cls=CropCalloutResponse,
            prompt_version=f"{PROMPT_VERSION_CROP_OCR}_p2",
            task="crop_ocr",
            budget=budget,
        )
        if pass2 is not None and pass2.status == "ok":
            if (pass2.normalized_text or "").strip() != (pass1.normalized_text or "").strip() and pass2.nominal != pass1.nominal:
                two_pass_disagreed = True

    xchk = cross_check_ocr_and_vlm(ocr_text, ocr_parsed, pass1, default_unit=default_unit)
    if two_pass_disagreed:
        xchk["needs_review"] = True
        xchk["cross_check_status"] = "two_pass_disagreed"

    usage = meta1.get("usage") or {}
    provenance = build_provenance(
        source="ocr+vlm_agreed" if xchk["agreed"] and not two_pass_disagreed else "vlm",
        model_version=str(meta1.get("model_version") or ""),
        prompt_version=PROMPT_VERSION_CROP_OCR,
        confidence=pass1.confidence,
        crop_hash=str(meta1.get("crop_hash") or ""),
        cross_check_status=xchk["cross_check_status"],
        extra={
            "ocr_reading": xchk["ocr_reading"],
            "vlm_reading": xchk["vlm_reading"],
            "two_pass_disagreed": two_pass_disagreed,
        },
    )

    log_shadow_event(
        trigger="crop_ocr",
        project_id=project_id,
        item_id=item_id,
        deterministic_value=ocr_text,
        vlm_value=xchk["vlm_reading"],
        agreed=xchk["agreed"],
        applied=(not is_shadow and pass1.status == "ok"),
        model_version=provenance["model_version"],
        prompt_version=PROMPT_VERSION_CROP_OCR,
        cost_usd=float(usage.get("cost_usd") or 0.0),
        latency_s=float(meta1.get("elapsed_seconds") or 0.0),
    )

    return {
        "shadow_only": is_shadow,
        "vlm": pass1.model_dump(),
        "cross_check": xchk,
        "provenance": provenance,
    }


def recover_callout_crops_batch_with_gemini(
    crop_entries: Sequence[dict[str, Any]],
    *,
    default_unit: str = "mm",
    project_id: str = "default",
    budget: Optional[DrawingBudgetTracker] = None,
    shadow_mode: Optional[bool] = None,
) -> dict[str, dict[str, Any]]:
    """Batch up to 10 flagged callout crops into one labeled composite image to stay under RPM & budget caps.

    Each entry in `crop_entries` has `{item_key, crop_gray, ocr_text, ocr_parsed}`.
    Returns `{item_key: {shadow_only, vlm, cross_check, provenance}}`.
    """
    if not vision_enabled() or not crop_entries:
        return {}
    is_shadow = shadow_mode_enabled() if shadow_mode is None else shadow_mode

    tiles: list[np.ndarray] = []
    meta_rows: list[str] = []
    entries_by_key: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(crop_entries[:18], 1):
        cg = entry.get("crop_gray")
        if cg is None or getattr(cg, "size", 0) == 0:
            continue
        key = str(entry.get("item_key") or f"ITEM_{idx}")
        entries_by_key[key] = dict(entry)
        ch_raw, cw_raw = cg.shape[:2]
        # Vertical ISO dimensions are rotated 90 deg CCW; rotate CW to make upright for VLM & OCR
        if ch_raw > int(1.8 * max(1, cw_raw)) and cw_raw < 64:
            cg = cv2.rotate(cg, cv2.ROTATE_90_CLOCKWISE)
        ch, cw = cg.shape[:2]
        sc = max(1.5, min(3.0, 140.0 / max(1, min(ch, cw))))
        up = cv2.resize(cg, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        up_bgr = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR) if up.ndim == 2 else up
        # Add labeled header strip above each crop tile
        tile_w = max(280, up_bgr.shape[1] + 24)
        tile_h = up_bgr.shape[0] + 38
        tile = np.full((tile_h, tile_w, 3), 255, dtype=np.uint8)
        cv2.rectangle(tile, (0, 0), (tile_w - 1, 28), (235, 240, 250), -1)
        cv2.putText(tile, f"[{key}]", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 30, 20), 2)
        tile[32 : 32 + up_bgr.shape[0], 12 : 12 + up_bgr.shape[1]] = up_bgr
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (180, 185, 195), 1)
        tiles.append(tile)
        meta_rows.append(f"- {key}")

    if not tiles:
        return {}

    max_w = max(t.shape[1] for t in tiles)
    max_h = max(t.shape[0] for t in tiles)
    cols = 3 if len(tiles) >= 5 else (2 if len(tiles) >= 2 else 1)
    rows_imgs: list[np.ndarray] = []
    for r_start in range(0, len(tiles), cols):
        row_cells: list[np.ndarray] = []
        for c_idx in range(cols):
            idx_t = r_start + c_idx
            if idx_t < len(tiles):
                t = tiles[idx_t]
                cell = np.full((max_h, max_w, 3), 255, dtype=np.uint8)
                cell[0:t.shape[0], 0:t.shape[1]] = t
            else:
                cell = np.full((max_h, max_w, 3), 255, dtype=np.uint8)
            row_cells.append(cell)
        rows_imgs.append(np.hstack(row_cells))
    composite = np.vstack(rows_imgs)
    img_bytes = encode_image_png(composite)

    prompt = (
        f"{GDT_UNICODE_LEGEND}\n\n"
        "Read EVERY labeled engineering drawing callout crop [ITEM_...] independently and strictly from what is visibly drawn in the image.\n"
        "IMPORTANT RULES:\n"
        "1. Some crops are rotated or show stacked +upper / -lower tolerances (read upper as + and lower as -, e.g. '+0.015/-0').\n"
        "2. ONLY include Ø if a circle-slash diameter symbol is literally visible to the left of the number; NEVER mistake extension lines or arrowheads for Ø.\n"
        "3. For surface finish symbols (a √ check-mark or hollow V-triangle next to 1.6, 3.2, Rz12.5), set kind='surface_finish' and normalized_text='Ra 1.6' or 'Rz 12.5'.\n"
        "4. If a GD&T frame's first cell shows a diagonal arrow pointing up-right (↗), ALWAYS output '↗' (circular runout, e.g. '↗ 0.25 A B'), NEVER '▱', '//', or '⌫'.\n"
        "5. Never guess blurry symbols; set status='illegible' if unreadable.\n"
        "Items:\n" + "\n".join(meta_rows)
    )
    parsed, meta = generate_structured_vision_sync(
        images=[(img_bytes, "image/png", "high")],
        prompt=prompt,
        schema_cls=BatchCropCalloutResponse,
        prompt_version=f"{PROMPT_VERSION_CROP_OCR}_batch",
        task="crop_ocr",
        budget=budget,
    )
    if parsed is None:
        return {}

    usage = meta.get("usage") or {}
    per_item_cost = float(usage.get("cost_usd") or 0.0) / max(1, len(parsed.items))
    out: dict[str, dict[str, Any]] = {}
    for item_res in parsed.items:
        entry = entries_by_key.get(item_res.item_key)
        if not entry:
            continue
        ocr_txt = str(entry.get("ocr_text") or "")
        ocr_p = entry.get("ocr_parsed") or {}
        xchk = cross_check_ocr_and_vlm(ocr_txt, ocr_p, item_res, default_unit=default_unit)
        prov = build_provenance(
            source="ocr+vlm_agreed" if xchk["agreed"] else "vlm",
            model_version=str(meta.get("model_version") or ""),
            prompt_version=f"{PROMPT_VERSION_CROP_OCR}_batch",
            confidence=item_res.confidence,
            crop_hash=f"{meta.get('crop_hash', '')}:{item_res.item_key}",
            cross_check_status=xchk["cross_check_status"],
            extra={
                "ocr_reading": xchk["ocr_reading"],
                "vlm_reading": xchk["vlm_reading"],
                "batched": True,
            },
        )
        log_shadow_event(
            trigger="crop_ocr",
            project_id=project_id,
            item_id=item_res.item_key,
            deterministic_value=ocr_txt,
            vlm_value=xchk["vlm_reading"],
            agreed=xchk["agreed"],
            applied=(not is_shadow and item_res.status == "ok"),
            model_version=prov["model_version"],
            prompt_version=prov["prompt_version"],
            cost_usd=per_item_cost,
            latency_s=float(meta.get("elapsed_seconds") or 0.0),
        )
        out[item_res.item_key] = {
            "shadow_only": is_shadow,
            "vlm": item_res.model_dump(),
            "cross_check": xchk,
            "provenance": prov,
        }
    return out


def extract_title_block_with_gemini(
    gray: np.ndarray,
    layout: dict[str, Any] | None = None,
    *,
    project_id: str = "default",
    budget: Optional[DrawingBudgetTracker] = None,
    shadow_mode: Optional[bool] = None,
) -> Optional[dict[str, Any]]:
    """Recover missing title-block metadata (`weight`, `projection`, `general_tolerance`, `drawing_number`)
    using 1 Gemini call on the lower-right title block region."""
    if not vision_enabled() or gray is None or gray.size == 0:
        return None
    is_shadow = shadow_mode_enabled() if shadow_mode is None else shadow_mode
    gh, gw = gray.shape[:2]
    tb_box = ((layout or {}).get("title_block") or {}).get("bbox")
    if isinstance(tb_box, (list, tuple)) and len(tb_box) >= 4:
        x0 = max(0, int(tb_box[0]) - 20)
        y0 = max(0, int(tb_box[1]) - 20)
        x1 = min(gw, max(int(tb_box[0] + tb_box[2]) + 20, int(gw * 0.98)))
        y1 = min(gh, max(int(tb_box[1] + tb_box[3]) + 20, int(gh * 0.98)))
    else:
        x0, y0, x1, y1 = int(gw * 0.62), int(gh * 0.52), gw, gh
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    img_bytes = encode_image_png(crop)
    prompt = (
        "Read the engineering drawing title block in this crop. "
        "Note: 'VIEWS TO ISO-E' or the ISO-E projection symbol (cone frustum left of concentric circles) means projection='first_angle'; "
        "ISO-A means projection='third_angle'. Extract weight in grams if printed (e.g. 'WEIGHT(GR) 238' -> weight_grams=238.0)."
    )
    parsed, meta = generate_structured_vision_sync(
        images=[(img_bytes, "image/png", "high")],
        prompt=prompt,
        schema_cls=TitleBlockMetadataResponse,
        prompt_version="title_block_v1.0",
        task="layout",
        budget=budget,
    )
    if parsed is None:
        return None
    usage = meta.get("usage") or {}
    log_shadow_event(
        trigger="title_block",
        project_id=project_id,
        item_id="title_block",
        deterministic_value=((layout or {}).get("title_block") or {}).get("metadata"),
        vlm_value=parsed.model_dump(),
        agreed=None,
        applied=not is_shadow and parsed.confidence >= 0.70,
        model_version=str(meta.get("model_version") or ""),
        prompt_version="title_block_v1.0",
        cost_usd=float(usage.get("cost_usd") or 0.0),
        latency_s=float(meta.get("elapsed_seconds") or 0.0),
    )
    if is_shadow:
        return None
    return {
        "metadata": parsed.model_dump(),
        "provenance": build_provenance(
            source="vlm",
            model_version=str(meta.get("model_version") or ""),
            prompt_version="title_block_v1.0",
            confidence=parsed.confidence,
            crop_hash=str(meta.get("crop_hash") or ""),
        ),
    }


# ---------------------------------------------------------------------------
# P1 Ballooning 3: Hint-and-Snap View Sweep
# ---------------------------------------------------------------------------


def hint_and_snap_view_sweep(
    gray: np.ndarray,
    view_bbox: Sequence[int],
    existing_items: Sequence[dict[str, Any]],
    *,
    ocr_patch_fn: Optional[Any] = None,
    project_id: str = "default",
    budget: Optional[DrawingBudgetTracker] = None,
    shadow_mode: Optional[bool] = None,
) -> list[dict[str, Any]]:
    """Locate missed callouts in a view using Gemini [0, 1000] boxes strictly as hints,
    then snap each hinted box to real pixels via deterministic OCR/contour detection."""
    if not vision_enabled() or gray is None or gray.size == 0:
        return []
    is_shadow = shadow_mode_enabled() if shadow_mode is None else shadow_mode
    gh, gw = gray.shape[:2]
    vx, vy, vw, vh = [int(round(float(v))) for v in view_bbox[:4]]
    vx0, vy0 = max(0, vx), max(0, vy)
    vx1, vy1 = min(gw, vx + max(1, vw)), min(gh, vy + max(1, vh))
    view_crop = gray[vy0:vy1, vx0:vx1]
    if view_crop.size == 0:
        return []

    img_bytes = encode_image_png(view_crop)
    known_texts = [str(it.get("text") or "").strip() for it in existing_items if it.get("text")][:40]
    prompt = (
        f"{GDT_UNICODE_LEGEND}\n\n"
        "Find any engineering dimensions, tolerances, diameters, threads, surface roughness callouts (like Ra 1.6, 1.6√, Rz12.5), or GD&T callouts visible in this view "
        "that are MISSING from this already-detected list:\n"
        f"{known_texts}\n"
        "Return bounding boxes as [ymin, xmin, ymax, xmax] normalized to 0-1000."
    )
    parsed, meta = generate_structured_vision_sync(
        images=[(img_bytes, "image/png", "high")],
        prompt=prompt,
        schema_cls=ViewSweepResponse,
        prompt_version=PROMPT_VERSION_DETECT_SWEEP,
        task="detect_sweep",
        budget=budget,
    )
    if parsed is None or not parsed.hints:
        return []

    snapped_candidates: list[dict[str, Any]] = []
    cw_px = vx1 - vx0
    ch_px = vy1 - vy0
    for hint in parsed.hints[:15]:
        ymin, xmin, ymax, xmax = hint.box_2d
        hx0 = max(vx0, vx0 + int(round((xmin / 1000.0) * cw_px)) - 12)
        hy0 = max(vy0, vy0 + int(round((ymin / 1000.0) * ch_px)) - 12)
        hx1 = min(vx1, vx0 + int(round((xmax / 1000.0) * cw_px)) + 12)
        hy1 = min(vy1, vy0 + int(round((ymax / 1000.0) * ch_px)) + 12)
        if hx1 <= hx0 + 4 or hy1 <= hy0 + 4:
            continue

        # Snap to real ink pixels inside the hinted region
        patch = gray[hy0:hy1, hx0:hx1]
        _, bw = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ys, xs = np.where(bw > 0)
        if xs.size == 0 or ys.size == 0:
            continue
        sx0 = hx0 + int(xs.min())
        sy0 = hy0 + int(ys.min())
        sx1 = hx0 + int(xs.max()) + 1
        sy1 = hy0 + int(ys.max()) + 1
        snapped_box = [sx0, sy0, max(4, sx1 - sx0), max(4, sy1 - sy0)]

        # Re-run deterministic OCR inside the snapped box if provided
        det_text = ""
        if ocr_patch_fn is not None:
            try:
                toks = ocr_patch_fn(gray[sy0:sy1, sx0:sx1])
                det_text = " ".join(str(t.get("text") or "").strip() for t in (toks or [])).strip()
            except Exception:
                det_text = ""

        cand = {
            "snapped_bbox": snapped_box,
            "hint_bbox": [hx0, hy0, hx1 - hx0, hy1 - hy0],
            "hint_text": hint.hint_text,
            "ocr_snapped_text": det_text,
            "confidence": hint.confidence,
            "provenance": build_provenance(
                source="ocr+vlm_agreed" if det_text and hint.hint_text and det_text.replace(" ", "") == hint.hint_text.replace(" ", "") else "vlm",
                model_version=str(meta.get("model_version") or ""),
                prompt_version=PROMPT_VERSION_DETECT_SWEEP,
                confidence=hint.confidence,
                crop_hash=str(meta.get("crop_hash") or ""),
                cross_check_status="agreed" if det_text else "vlm_only",
            ),
        }
        snapped_candidates.append(cand)

    usage = meta.get("usage") or {}
    log_shadow_event(
        trigger="detect_sweep",
        project_id=project_id,
        item_id=f"view_{vx0}_{vy0}",
        deterministic_value=len(existing_items),
        vlm_value=len(snapped_candidates),
        agreed=None,
        applied=not is_shadow and bool(snapped_candidates),
        model_version=str(meta.get("model_version") or ""),
        prompt_version=PROMPT_VERSION_DETECT_SWEEP,
        cost_usd=float(usage.get("cost_usd") or 0.0),
        latency_s=float(meta.get("elapsed_seconds") or 0.0),
    )
    return [] if is_shadow else snapped_candidates


# ---------------------------------------------------------------------------
# P0 3D 1: Multi-View Semantic Classifier (with Escalation)
# ---------------------------------------------------------------------------


def classify_views_with_gemini(
    gray: np.ndarray,
    views: Sequence[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    *,
    project_id: str = "default",
    budget: Optional[DrawingBudgetTracker] = None,
    shadow_mode: Optional[bool] = None,
) -> Optional[dict[str, Any]]:
    """Classify numbered layout views (`front/top/side/section/detail/isometric`) and part class."""
    if not vision_enabled() or gray is None or gray.size == 0 or not views:
        return None
    is_shadow = shadow_mode_enabled() if shadow_mode is None else shadow_mode

    masked = redact_title_block_pii(gray, layout)
    vis = cv2.cvtColor(masked, cv2.COLOR_GRAY2BGR)
    for v in views:
        bx = v.get("bbox")
        if not isinstance(bx, (list, tuple)) or len(bx) < 4:
            continue
        x, y, w, h = [int(round(float(val))) for val in bx[:4]]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (220, 60, 0), 3)
        cv2.putText(vis, f"VIEW {v.get('id')}", (x + 6, max(22, y + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 60, 0), 2)

    img_bytes = encode_image_png(vis)
    prompt = (
        "Identify the engineering projection (first_angle vs third_angle), part_class "
        "(TURNED, PRISMATIC, FLANGE, GEAR, SHEET_METAL, UNKNOWN), and each numbered VIEW box's "
        "view_type (front, top, side, bottom, section, detail, isometric) and scale if visible."
    )
    parsed, meta = call_with_escalation_sync(
        images=[(img_bytes, "image/png", "medium")],
        prompt=prompt,
        schema_cls=ViewClassificationResponse,
        prompt_version=PROMPT_VERSION_VIEWS,
        task="view_classify",
        confidence_getter=lambda r: r.confidence,
        escalation_threshold=0.72,
        budget=budget,
    )
    if parsed is None:
        return None

    usage = meta.get("usage") or {}
    log_shadow_event(
        trigger="view_classify",
        project_id=project_id,
        item_id="sheet_views",
        deterministic_value=[{"id": v.get("id"), "type": v.get("type")} for v in views],
        vlm_value=parsed.model_dump(),
        agreed=None,
        applied=not is_shadow and parsed.confidence >= 0.72,
        model_version=str(meta.get("model_version") or ""),
        prompt_version=PROMPT_VERSION_VIEWS,
        cost_usd=float(usage.get("cost_usd") or 0.0),
        latency_s=float(meta.get("elapsed_seconds") or 0.0),
    )
    if is_shadow:
        return None
    return {
        "result": parsed.model_dump(),
        "provenance": build_provenance(
            source="vlm",
            model_version=str(meta.get("model_version") or ""),
            prompt_version=PROMPT_VERSION_VIEWS,
            confidence=parsed.confidence,
            crop_hash=str(meta.get("crop_hash") or ""),
            extra={"escalated_from": meta.get("escalated_from")},
        ),
    }


# ---------------------------------------------------------------------------
# P0 3D 2: Constrained FeatureTree Validator & Mapper
# ---------------------------------------------------------------------------


_SAFE_FORMULA_RE = re.compile(r"^[0-9\.\+\-\*\/\(\)\s_a-zA-Z]+$")


def validate_constrained_feature_tree(
    response: ConstrainedFeatureTreeResponse,
    dims_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate that every numeric field binds to a real `source_dim_id` or explicit formula.

    Auto-rejects any unbound numeric literal so Gemini can never invent geometry dimensions.
    """
    accepted: list[dict[str, Any]] = []
    rejected_reasons: list[str] = []

    for idx, feat in enumerate(response.features):
        feat_dict: dict[str, Any] = {
            "id": f"vlm_feature_{idx + 1:03d}",
            "type": feat.feature_type,
            "source_view_id": feat.source_view_id,
            "confidence": feat.confidence,
            "supporting_dims": [],
        }
        if getattr(feat, "at", None):
            feat_dict["at"] = feat.at
        missing = list(feat.missing_fields)
        for p in feat.params:
            if p.value is None:
                if p.field_name not in missing:
                    missing.append(p.field_name)
                continue
            has_dim = bool(p.source_dim_id and p.source_dim_id in dims_by_id)
            has_formula = bool(p.formula and _SAFE_FORMULA_RE.match(p.formula))
            if not has_dim and not has_formula:
                rejected_reasons.append(
                    f"Auto-rejected unbound numeric parameter {feat.feature_type}.{p.field_name}={p.value} (missing valid source_dim_id or formula)."
                )
                if p.field_name not in missing:
                    missing.append(p.field_name)
                continue
            if has_dim:
                dim_row = dims_by_id[str(p.source_dim_id)]
                dim_val = dim_row.get("nominal") if dim_row.get("nominal") is not None else dim_row.get("value")
                # Verify numerical binding matches the BoC item unless derived by formula
                if dim_val is not None and not has_formula and abs(float(p.value) - float(dim_val)) > max(0.05, 0.01 * abs(float(dim_val))):
                    rejected_reasons.append(
                        f"Auto-rejected mismatched parameter {feat.feature_type}.{p.field_name}={p.value} vs {p.source_dim_id}={dim_val}."
                    )
                    if p.field_name not in missing:
                        missing.append(p.field_name)
                    continue
                feat_dict["supporting_dims"].append(str(p.source_dim_id))
            feat_dict[p.field_name] = float(p.value)
            if p.formula:
                feat_dict.setdefault("formulas", {})[p.field_name] = p.formula
        if missing:
            feat_dict["missing_fields"] = missing
        accepted.append(feat_dict)

    return accepted, rejected_reasons


def map_constrained_feature_tree_with_gemini(
    gray: np.ndarray,
    dims: Sequence[dict[str, Any]],
    views: Sequence[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    *,
    project_id: str = "default",
    budget: Optional[DrawingBudgetTracker] = None,
    shadow_mode: Optional[bool] = None,
) -> Optional[dict[str, Any]]:
    """Map extracted BoC dimensions + annotated view image into a constrained FeatureTree."""
    if not vision_enabled() or gray is None or gray.size == 0 or not dims:
        return None
    is_shadow = shadow_mode_enabled() if shadow_mode is None else shadow_mode

    masked = redact_title_block_pii(gray, layout)
    vis = cv2.cvtColor(masked, cv2.COLOR_GRAY2BGR)
    for v in views:
        bx = v.get("bbox")
        if isinstance(bx, (list, tuple)) and len(bx) >= 4:
            x, y, w, h = [int(round(float(val))) for val in bx[:4]]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (220, 60, 0), 2)
            cv2.putText(vis, f"VIEW {v.get('id')} ({v.get('type')})", (x + 4, max(18, y + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 60, 0), 2)

    dims_by_id: dict[str, dict[str, Any]] = {}
    dim_lines: list[str] = []
    for idx, d in enumerate(dims[:80]):
        did = str(d.get("id") or f"dim_{idx + 1}")
        dims_by_id[did] = dict(d)
        dim_lines.append(
            f"- id={did!r}, balloon={d.get('balloon_number')!r}, cls={d.get('cls')!r}, "
            f"nominal={d.get('nominal')!r}, unit={d.get('unit')!r}, text={d.get('text')!r}, view_id={d.get('view_id')!r}"
        )

    img_bytes = encode_image_png(vis)
    prompt = (
        "Map the extracted dimensions below onto a complete 3D CAD feature tree using ONLY the stated nominal values.\n"
        "RULES:\n"
        "1. Always populate `features` with the main base body (`outer_cylinder` with `diameter` and `length`, or `base_block`) PLUS every bore (`through_hole` with `diameter`), end-face stepped counterbore (`counterbore` with `diameter`, `depth`, and `at='bottom'|'top'`), OD shoulders (`step` with `diameter`, `length`, and `at='top'|'bottom'`), and `fillet`/`chamfer`.\n"
        "2. Never use `groove` for a stepped end-face inner bore enlargement like Ø18.5 × 1.5; use `counterbore` with `at='bottom'` or `'top'`.\n"
        "3. When BOTH ends of a stepped shaft have turned OD shoulders (e.g., top step Ø30 × 23 AND bottom step Ø30 × 12), emit two separate `step` entries with `at='top'` and `at='bottom'`.\n"
        "4. Every numeric parameter MUST include `source_dim_id` matching one of the IDs below (or an explicit arithmetic `formula`). NEVER invent missing dimensions; list missing required parameters in `missing_fields`.\n"
        "5. On a vertical turned view, horizontal Ø callouts are diameters while vertical linear callouts (like 49.5, 23, 12, 1.5) are axial lengths — do NOT confuse axial length with outer diameter.\n\n"
        "Extracted Dimensions:\n" + "\n".join(dim_lines)
    )
    parsed, meta = call_with_escalation_sync(
        images=[(img_bytes, "image/png", "high")],
        prompt=prompt,
        schema_cls=ConstrainedFeatureTreeResponse,
        prompt_version=PROMPT_VERSION_FEATURES,
        task="feature_tree",
        confidence_getter=lambda r: r.confidence,
        escalation_threshold=0.75,
        budget=budget,
    )
    if parsed is None:
        return None

    accepted, rejected = validate_constrained_feature_tree(parsed, dims_by_id)
    usage = meta.get("usage") or {}
    log_shadow_event(
        trigger="feature_tree",
        project_id=project_id,
        item_id="feature_tree",
        deterministic_value=len(dims),
        vlm_value={"features": len(accepted), "rejected": len(rejected), "part_class": parsed.part_class},
        agreed=None,
        applied=not is_shadow and bool(accepted),
        model_version=str(meta.get("model_version") or ""),
        prompt_version=PROMPT_VERSION_FEATURES,
        cost_usd=float(usage.get("cost_usd") or 0.0),
        latency_s=float(meta.get("elapsed_seconds") or 0.0),
    )
    if is_shadow:
        return None
    return {
        "part_class": parsed.part_class,
        "unit": parsed.unit,
        "features": accepted,
        "rejected_reasons": rejected,
        "provenance": build_provenance(
            source="vlm",
            model_version=str(meta.get("model_version") or ""),
            prompt_version=PROMPT_VERSION_FEATURES,
            confidence=parsed.confidence,
            crop_hash=str(meta.get("crop_hash") or ""),
            extra={"escalated_from": meta.get("escalated_from")},
        ),
    }


# ---------------------------------------------------------------------------
# P1 3D 3: Fixed-Camera Silhouette XOR Diff Renderer & Capped 3D Visual QA
# ---------------------------------------------------------------------------


def render_silhouette_xor_diff(
    drawing_mask: np.ndarray,
    projected_3d_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build a visual XOR diff image between a 2D drawing view silhouette and fixed-camera 3D projection.

    Color coding (BGR):
    - Matched (drawing & 3D): Dark green-gray (70, 110, 70)
    - Missing in 3D (drawing only): Red (0, 0, 235)
    - Extra in 3D (3D only): Blue (235, 90, 0)
    """
    d_bin = (drawing_mask > 0).astype(np.uint8)
    p_bin = (projected_3d_mask > 0).astype(np.uint8)
    if d_bin.shape != p_bin.shape:
        p_bin = cv2.resize(p_bin, (d_bin.shape[1], d_bin.shape[0]), interpolation=cv2.INTER_NEAREST)

    matched = (d_bin & p_bin) > 0
    missing_3d = (d_bin & (1 - p_bin)) > 0
    extra_3d = ((1 - d_bin) & p_bin) > 0

    vis = np.full((d_bin.shape[0], d_bin.shape[1], 3), 255, dtype=np.uint8)
    vis[matched] = (70, 110, 70)
    vis[missing_3d] = (0, 0, 235)   # Red = missing 3D area
    vis[extra_3d] = (235, 90, 0)    # Blue = extra 3D area

    union = int(np.sum((d_bin | p_bin) > 0))
    inter = int(np.sum(matched))
    iou = round(inter / max(1, union), 4)
    missing_ratio = round(int(np.sum(missing_3d)) / max(1, union), 4)
    extra_ratio = round(int(np.sum(extra_3d)) / max(1, union), 4)
    return vis, {"iou": iou, "missing_ratio": missing_ratio, "extra_ratio": extra_ratio}


def run_3d_visual_qa_with_gemini(
    drawing_view_gray: np.ndarray,
    xor_diff_bgr: np.ndarray,
    *,
    attempt_idx: int = 1,
    max_attempts: int = MAX_3D_QA_ITERATIONS,
    project_id: str = "default",
    budget: Optional[DrawingBudgetTracker] = None,
    shadow_mode: Optional[bool] = None,
) -> Optional[dict[str, Any]]:
    """Run capped 3D-vs-2D visual QA on still-failing deterministic 3D checks."""
    if attempt_idx > max_attempts or not vision_enabled():
        return None
    if drawing_view_gray is None or drawing_view_gray.size == 0 or xor_diff_bgr is None or xor_diff_bgr.size == 0:
        return None
    is_shadow = shadow_mode_enabled() if shadow_mode is None else shadow_mode

    orig_bytes = encode_image_png(drawing_view_gray)
    xor_bytes = encode_image_png(xor_diff_bgr)
    prompt = (
        "Image 1 is the original 2D orthographic engineering view. "
        "Image 2 is the fixed-camera 3D-vs-2D silhouette XOR diff (RED = missing from 3D model, BLUE = extra in 3D model, GREEN-GRAY = matched). "
        "Diagnose why the 3D solid differs topologically from the 2D drawing."
    )
    parsed, meta = call_with_escalation_sync(
        images=[
            (orig_bytes, "image/png", "medium"),
            (xor_bytes, "image/png", "medium"),
        ],
        prompt=prompt,
        schema_cls=Visual3DQAResponse,
        prompt_version=PROMPT_VERSION_3D_QA,
        task="3d_qa",
        confidence_getter=lambda r: r.confidence,
        escalation_threshold=0.70,
        budget=budget,
    )
    if parsed is None:
        return None

    usage = meta.get("usage") or {}
    log_shadow_event(
        trigger="3d_qa",
        project_id=project_id,
        item_id=f"attempt_{attempt_idx}",
        deterministic_value="failed_deterministic_checks",
        vlm_value=parsed.model_dump(),
        agreed=None,
        applied=not is_shadow,
        model_version=str(meta.get("model_version") or ""),
        prompt_version=PROMPT_VERSION_3D_QA,
        cost_usd=float(usage.get("cost_usd") or 0.0),
        latency_s=float(meta.get("elapsed_seconds") or 0.0),
    )
    return {
        "shadow_only": is_shadow,
        "attempt": attempt_idx,
        "max_attempts": max_attempts,
        "qa": parsed.model_dump(),
        "provenance": build_provenance(
            source="vlm",
            model_version=str(meta.get("model_version") or ""),
            prompt_version=PROMPT_VERSION_3D_QA,
            confidence=parsed.confidence,
            crop_hash=str(meta.get("crop_hash") or ""),
        ),
    }
