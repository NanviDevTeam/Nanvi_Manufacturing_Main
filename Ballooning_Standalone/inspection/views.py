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

VIEW_TYPES: tuple[str, ...] = (
    "front",
    "back",
    "top",
    "bottom",
    "side",
    "left_side",
    "right_side",
    "section",
    "detail",
    "isometric",
    "auxiliary",
)

_SECTION_LABEL_RE = re.compile(
    r"\b(?:SECT(?:ION|10N)?|SEC\.?)\s+([A-Z])\s*(?:[-–—]?\s*([A-Z]))?\b",
    re.IGNORECASE,
)
_DETAIL_TITLE_RE = re.compile(r"\bDETAIL\s+([A-Z])\b", re.IGNORECASE)
_SEE_DETAIL_RE = re.compile(r"\b(?:SEE\s+)?DETAIL\s+([A-Z])\b", re.IGNORECASE)
_ISO_LABEL_RE = re.compile(r"\b(?:ISOMETRIC(?:\s+VIEW)?|ISO\s+VIEW|3D\s+VIEW|PICTORIAL)\b", re.IGNORECASE)
_AUXILIARY_LABEL_RE = re.compile(r"\b(?:AUXILIARY(?:\s+VIEW)?|AUX\.?\s*VIEW)\b", re.IGNORECASE)
_BACK_LABEL_RE = re.compile(r"\b(?:BACK(?:\s+VIEW)?|REAR(?:\s+VIEW)?)\b", re.IGNORECASE)
_BOTTOM_LABEL_RE = re.compile(r"\b(?:BOTTOM(?:\s+VIEW)?|UNDERSIDE(?:\s+VIEW)?)\b", re.IGNORECASE)
_LEFT_LABEL_RE = re.compile(r"\b(?:LEFT(?:\s+SIDE)?(?:\s+VIEW)?|L\.?H\.?\s*S\.?)(?:\b|$)", re.IGNORECASE)
_RIGHT_LABEL_RE = re.compile(r"\b(?:RIGHT(?:\s+SIDE)?(?:\s+VIEW)?|R\.?H\.?\s*S\.?)(?:\b|$)", re.IGNORECASE)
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


def _dimension_kind(char: dict[str, Any]) -> str:
    cls = str(char.get("cls") or char.get("type") or "").lower()
    aliases = {
        "linear_dim": "linear",
        "diameter_dim": "diameter",
        "radius_dim": "radius",
        "angle_dim": "angle",
        "chamfer_dim": "chamfer",
    }
    return aliases.get(cls, cls)


def _unit_scale_to_mm(unit: str | None) -> float:
    normalized = str(unit or "mm").strip().lower()
    if normalized in ("in", "inch", "inches", '"'):
        return 25.4
    if normalized == "cm":
        return 10.0
    return 1.0


def _analyze_cross_view_dimensions(
    norm_chars: Sequence[dict[str, Any]],
    views: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Reconcile repeated dimensions and record cross-view conflicts for manual review."""
    view_by_id = {view["id"]: view for view in views}
    duplicate_groups: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    consistency: list[dict[str, Any]] = []

    reusable: list[dict[str, Any]] = []
    for char in norm_chars:
        nominal = char.get("nominal")
        if nominal is None:
            continue
        assignment = char.get("view_assignment") or {}
        view_id = assignment.get("view_id")
        reusable.append(
            {
                "char": char,
                "nominal_mm": float(nominal) * _unit_scale_to_mm(char.get("unit")),
                "kind": _dimension_kind(char),
                "view_id": view_id,
                "balloon": char.get("balloon_number"),
                "text": str(char.get("characteristic") or "").strip(),
            }
        )

    balloon_groups: dict[str, list[dict[str, Any]]] = {}
    text_groups: dict[str, list[dict[str, Any]]] = {}
    for entry in reusable:
        if entry["balloon"] is not None:
            key = str(entry["balloon"]).strip()
            balloon_groups.setdefault(key, []).append(entry)
        text_key = f"{entry['kind']}|{entry['text'].lower()}"
        if entry["text"]:
            text_groups.setdefault(text_key, []).append(entry)

    handled_duplicates: set[tuple[str, str]] = set()

    def reconcile_group(entries: list[dict[str, Any]], basis: str) -> None:
        distinct_views = {entry["view_id"] for entry in entries if entry["view_id"] is not None}
        if len(distinct_views) < 1:
            return

        kinds = {entry["kind"] for entry in entries}
        nominal_values = {round(entry["nominal_mm"], 6) for entry in entries}
        if len(kinds) == 1 and len(nominal_values) == 1:
            ordered = sorted(entries, key=lambda entry: str(entry["char"].get("id") or ""))
            canonical = ordered[0]
            canonical_id = canonical["char"].get("id")
            ids = [entry["char"].get("id") for entry in entries if entry["char"].get("id") is not None]
            if len(ids) >= 2:
                group_key = (str(canonical_id), "|".join(str(value) for value in sorted(ids)))
                if group_key in handled_duplicates:
                    return
                handled_duplicates.add(group_key)
                duplicate_groups.append(
                    {
                        "basis": basis,
                        "canonical_dimension_id": canonical_id,
                        "dimension_ids": ids,
                        "nominal": next(iter(nominal_values)),
                        "kind": next(iter(kinds)),
                        "view_ids": sorted(distinct_views, key=lambda value: str(value)),
                        "status": "duplicate_reconciled",
                    }
                )
                for entry in entries:
                    char = entry["char"]
                    char["duplicate_reconciled"] = True
                    char["canonical_dimension_id"] = canonical_id
                    char["duplicate_basis"] = basis
                    if char.get("id") != canonical_id:
                        char["duplicate_of"] = canonical_id
            if len(distinct_views) > 1:
                consistency.append(
                    {
                        "basis": basis,
                        "kind": next(iter(kinds)),
                        "nominal_mm": next(iter(nominal_values)),
                        "view_ids": sorted(distinct_views, key=lambda value: str(value)),
                        "status": "consistent",
                    }
                )
            return

        if len(entries) >= 2:
            conflict_ids = [entry["char"].get("id") for entry in entries if entry["char"].get("id") is not None]
            conflict_views = sorted(distinct_views, key=lambda value: str(value))
            conflict = {
                "basis": basis,
                "dimension_ids": conflict_ids,
                "view_ids": conflict_views,
                "values_mm": sorted({round(entry["nominal_mm"], 6) for entry in entries}),
                "kinds": sorted(kinds),
                "status": "conflict",
                "needs_manual_review": True,
            }
            conflicts.append(conflict)
            for entry in entries:
                char = entry["char"]
                assignment = char.get("view_assignment") or {}
                assignment["needs_review"] = True
                assignment["cross_view_conflict"] = True
                char["view_assignment"] = assignment
                char["cross_view_conflict"] = True

    for entries in balloon_groups.values():
        if len({entry["char"].get("id") for entry in entries}) >= 2:
            reconcile_group(entries, "balloon_number")
    for entries in text_groups.values():
        if len({entry["char"].get("id") for entry in entries}) >= 2:
            reconcile_group(entries, "characteristic_text")

    return {
        "duplicates": duplicate_groups,
        "conflicts": conflicts,
        "consistent": consistency,
        "review_required": bool(conflicts),
    }


def _confidence_label(confidence: float) -> str:
    if confidence >= 0.90:
        return "verified"
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.50:
        return "medium"
    if confidence >= 0.25:
        return "low"
    return "manual_review"


def _build_projection_matches(
    norm_chars: Sequence[dict[str, Any]],
    views: Sequence[dict[str, Any]],
    projection: str,
    cross_view: dict[str, Any],
    cutting_planes: Sequence[dict[str, Any]],
    detail_callouts: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build traceable view-feature correspondence records without inventing geometry."""
    view_by_id = {view["id"]: view for view in views}
    matches: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []

    conflict_ids = {
        dimension_id
        for conflict in cross_view.get("conflicts") or []
        for dimension_id in conflict.get("dimension_ids") or []
        if dimension_id is not None
    }
    duplicate_ids = {
        dimension_id
        for duplicate in cross_view.get("duplicates") or []
        for dimension_id in duplicate.get("dimension_ids") or []
        if dimension_id is not None
    }

    chars_by_view: dict[Any, list[dict[str, Any]]] = {}
    chars_by_id: dict[Any, dict[str, Any]] = {}
    for char in norm_chars:
        char_id = char.get("id")
        if char_id is not None:
            chars_by_id[char_id] = char
        view_id = (char.get("view_assignment") or {}).get("view_id")
        if view_id is not None:
            chars_by_view.setdefault(view_id, []).append(char)

    def add_match(
        source_view_id: Any,
        target_view_id: Any,
        source_feature_id: Any,
        target_feature_id: Any,
        method: str,
        confidence: float,
        evidence: list[str],
        *,
        relation: str = "projection_correspondence",
    ) -> None:
        confidence = round(max(0.0, min(1.0, confidence)), 3)
        status = "conflict" if confidence < 0.25 else (
            "validated" if confidence >= 0.75 else "manual_review"
        )
        matches.append({
            "match_id": f"vm_{len(matches) + 1:04d}",
            "source_view_id": source_view_id,
            "target_view_id": target_view_id,
            "source_feature_id": source_feature_id,
            "target_feature_id": target_feature_id,
            "method": method,
            "relation": relation,
            "confidence": confidence,
            "confidence_level": _confidence_label(confidence),
            "validation_status": status,
            "manual_review": status == "manual_review" or status == "conflict",
            "projection": projection,
            "evidence": evidence,
        })

    # Orthographic links already resolved by first/third-angle position logic.
    for source in views:
        source_id = source["id"]
        for link in source.get("linked_views") or []:
            target_id = link.get("view_id")
            if target_id not in view_by_id:
                continue
            relation = str(link.get("relation") or "")
            if relation.startswith("orthographic"):
                confidence = 0.82
                evidence = [
                    f"{source.get('label') or source_id} and "
                    f"{view_by_id[target_id].get('label') or target_id} are linked by "
                    f"{relation}",
                    f"projection metadata={projection}",
                ]
            elif relation.startswith("cuts_") or relation.startswith("section_of_"):
                confidence = 0.88
                evidence = [
                    f"cutting-plane/section link: {relation}",
                    f"section code: {next((cp.get('section_code') for cp in cutting_planes if cp.get('view_id') == source_id or cp.get('view_id') == target_id), None)}",
                ]
            elif relation.startswith("detail"):
                confidence = 0.72
                evidence = [f"detail callout link: {relation}"]
            else:
                continue
            add_match(
                source_id,
                target_id,
                None,
                None,
                "orthographic_link" if relation.startswith("orthographic") else (
                    "section_parent_link" if relation.startswith(("cuts_", "section_of_")) else "detail_link"
                ),
                confidence,
                evidence,
                relation=relation,
            )

    # Explicit dimension agreement/conflict across views.
    by_kind_nominal: dict[tuple[str, float, str], list[dict[str, Any]]] = {}
    for char in norm_chars:
        char_id = char.get("id")
        nominal = char.get("nominal")
        kind = _dimension_kind(char)
        unit = str(char.get("unit") or "mm")
        view_id = (char.get("view_assignment") or {}).get("view_id")
        if char_id is None or nominal is None or view_id is None:
            continue
        nominal_mm = round(float(nominal) * _unit_scale_to_mm(unit), 6)
        by_kind_nominal.setdefault((kind, nominal_mm, unit), []).append(char)

    for (_kind, nominal_mm, unit), entries in by_kind_nominal.items():
        source_views = {}
        for entry in entries:
            view_id = (entry.get("view_assignment") or {}).get("view_id")
            source_views.setdefault(view_id, []).append(entry)
        view_ids = sorted(source_views, key=lambda value: str(value))
        for index, source_id in enumerate(view_ids):
            for target_id in view_ids[index + 1:]:
                source_entries = source_views[source_id]
                target_entries = source_views[target_id]
                source_entry = source_entries[0]
                target_entry = target_entries[0]
                source_feature_id = source_entry.get("id")
                target_feature_id = target_entry.get("id")
                if source_feature_id in conflict_ids or target_feature_id in conflict_ids:
                    confidence = 0.20
                    evidence = [
                        f"nominal disagreement or conflict: {nominal_mm:g} {unit}",
                        "cross-view conflict requires manual review",
                    ]
                    validation_status = "conflict"
                    conflicts.append({
                        "match_method": "cross_view_dimension",
                        "source_view_id": source_id,
                        "target_view_id": target_id,
                        "source_feature_id": source_feature_id,
                        "target_feature_id": target_feature_id,
                        "status": "conflict",
                        "needs_manual_review": True,
                        "evidence": evidence,
                    })
                elif source_feature_id in duplicate_ids or target_feature_id in duplicate_ids:
                    confidence = 0.92
                    evidence = [
                        f"matching {_kind} nominal {nominal_mm:g} {unit}",
                        "duplicate characteristic reconciled by Phase 3A",
                    ]
                    validation_status = "validated"
                else:
                    confidence = 0.90
                    evidence = [
                        f"matching {_kind} nominal {nominal_mm:g} {unit}",
                        "same-unit, same-kind cross-view dimension",
                    ]
                    validation_status = "validated"
                matches.append({
                    "match_id": f"dm_{len(matches) + 1:04d}",
                    "source_view_id": source_id,
                    "target_view_id": target_id,
                    "source_feature_id": source_feature_id,
                    "target_feature_id": target_feature_id,
                    "method": "cross_view_dimension",
                    "relation": "dimension_correspondence",
                    "confidence": confidence,
                    "confidence_level": _confidence_label(confidence),
                    "validation_status": validation_status,
                    "manual_review": confidence < 0.75,
                    "projection": projection,
                    "nominal_mm": nominal_mm,
                    "kind": _kind,
                    "unit": unit,
                    "evidence": evidence,
                })

    for conflict in cross_view.get("conflicts") or []:
        dimension_ids = [
            dimension_id
            for dimension_id in conflict.get("dimension_ids") or []
            if dimension_id in chars_by_id
        ]
        view_ids = list(conflict.get("view_ids") or [])
        if len(dimension_ids) >= 2:
            source_feature_id = dimension_ids[0]
            target_feature_id = dimension_ids[1]
            source_view_id = chars_by_id[source_feature_id].get("view_assignment", {}).get("view_id")
            target_view_id = chars_by_id[target_feature_id].get("view_assignment", {}).get("view_id")
        elif len(view_ids) >= 2:
            source_view_id = view_ids[0]
            target_view_id = view_ids[1]
            source_feature_id = next(
                (char.get("id") for char in chars_by_view.get(source_view_id, []) if char.get("id") is not None),
                None,
            )
            target_feature_id = next(
                (char.get("id") for char in chars_by_view.get(target_view_id, []) if char.get("id") is not None),
                None,
            )
        else:
            continue
        matches.append({
            "match_id": f"dm_conflict_{len(matches) + 1:04d}",
            "source_view_id": source_view_id,
            "target_view_id": target_view_id,
            "source_feature_id": source_feature_id,
            "target_feature_id": target_feature_id,
            "method": "cross_view_dimension",
            "relation": "dimension_conflict",
            "confidence": 0.20,
            "confidence_level": "manual_review",
            "validation_status": "conflict",
            "manual_review": True,
            "projection": projection,
            "values_mm": conflict.get("values_mm") or [],
            "kinds": conflict.get("kinds") or [],
            "evidence": [
                "cross-view dimensions disagree",
                "conflicting dimension excluded from automatic CAD reconstruction",
            ],
        })

    unassigned_feature_ids = [
        char.get("id")
        for char in norm_chars
        if char.get("id") is not None
        and (char.get("view_assignment") or {}).get("view_id") is None
    ]
    for feature_id in unassigned_feature_ids:
        unmatched.append({
            "feature_id": feature_id,
            "view_id": None,
            "status": "missing_view",
            "manual_review": True,
            "confidence": 0.25,
            "confidence_level": "manual_review",
            "evidence": [
                "dimension could not be assigned to an available view",
            ],
        })
    if len(views) == 1:
        for view_id, chars in chars_by_view.items():
            unmatched.append({
                "view_id": view_id,
                "feature_ids": [char.get("id") for char in chars if char.get("id") is not None],
                "status": "missing_corresponding_view",
                "manual_review": True,
                "confidence": 0.40,
                "confidence_level": "medium",
                "evidence": [
                    "only one orthographic view is available",
                    "corresponding top/side/section evidence could not be matched",
                ],
            })

    # Geometry-only matches are reported conservatively and never upgraded to CAD acceptance.
    for view_id, chars in chars_by_view.items():
        view = view_by_id.get(view_id)
        if not view or view.get("ignore_for_inspection") or view.get("type") == "isometric":
            continue
        geom = view.get("geometry_signals") or {}
        circle_count = int(geom.get("circles_count") or 0)
        centerline = geom.get("centerline_evidence") or {}
        hidden = geom.get("hidden_line_evidence") or {}
        if circle_count > 0 or centerline.get("candidate") or hidden.get("candidate"):
            evidence = []
            if circle_count:
                evidence.append(f"{circle_count} circular contour(s) detected")
            if centerline.get("candidate"):
                evidence.append("centerline candidate detected")
            if hidden.get("candidate"):
                evidence.append("hidden-line candidate detected")
            unmatched.append({
                "view_id": view_id,
                "feature_ids": [char.get("id") for char in chars if char.get("id") is not None],
                "status": "geometry_only",
                "manual_review": True,
                "confidence": 0.45,
                "confidence_level": "medium",
                "evidence": evidence,
            })

    match_count = len(matches)
    high_confidence = sum(1 for match in matches if match["confidence"] >= 0.75)
    low_confidence = sum(1 for match in matches if match["confidence"] < 0.75)
    return {
        "schema_version": "1.0",
        "projection": projection,
        "matches": matches,
        "unmatched": unmatched,
        "conflicts": conflicts,
        "summary": {
            "match_count": match_count,
            "high_confidence_count": high_confidence,
            "low_confidence_count": low_confidence,
            "manual_review_count": sum(1 for match in matches if match["manual_review"]) + len(unmatched),
        },
        "manual_review_required": bool(conflicts or low_confidence or unmatched),
    }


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
        "characteristic": c.get("characteristic") or c.get("text") or "",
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


def extract_clean_view_silhouette(
    gray: np.ndarray | None,
    view_bbox: Sequence[float],
    token_bboxes: Sequence[Sequence[float]] = (),
    dim_bboxes: Sequence[Sequence[float]] = (),
) -> Optional[dict[str, Any]]:
    """Extract a crisp part-only 2D silhouette mask & outer polygon inside a view crop.

    Masks OCR/table text boxes (which split dimension lines across their middle),
    flood-fills exterior empty space through open extension gaps, shaves protruding
    1-2px witness/centerline whiskers, and isolates solid view geometry.
    """
    if gray is None or gray.size == 0:
        return None
    H, W = gray.shape[:2]
    vx, vy, vw, vh = [int(v) for v in view_bbox[:4]]
    x0, y0 = max(0, vx), max(0, vy)
    x1, y1 = min(W, vx + vw), min(H, vy + vh)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 24:
        return None
    ch, cw = crop.shape[:2]

    ink_raw = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)
    ink = ink_raw.copy()
    for b in list(token_bboxes) + list(dim_bboxes):
        if not b or len(b) < 4:
            continue
        bx, by, bw, bh = [int(z) for z in b[:4]]
        if bw <= 0 or bh <= 0 or bw * bh >= 0.25 * cw * ch:
            continue
        cx_b, cy_b = bx + bw / 2.0, by + bh / 2.0
        if not (x0 - 8 <= cx_b <= x1 + 8 and y0 - 8 <= cy_b <= y1 + 8):
            continue
        lx0, ly0 = max(0, bx - x0 - 3), max(0, by - y0 - 3)
        lx1, ly1 = min(cw, bx - x0 + bw + 3), min(ch, by - y0 + bh + 3)
        if lx1 > lx0 and ly1 > ly0:
            ink[ly0:ly1, lx0:lx1] = 0

    sealed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    pad = cv2.copyMakeBorder(sealed, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    ff = pad.copy()
    ff_mask = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 128)
    solid = (ff[2:-2, 2:-2] != 128).astype(np.uint8) * 255

    # Fallback cleanly if view geometry consists solely of open/dashed wire lines with unsealed boundary
    if int(np.sum(solid > 0)) < max(36, int(0.015 * cw * ch)) and int(np.sum(ink > 0)) > 16:
        closed_fb = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fb_cnts, _ = cv2.findContours(closed_fb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not fb_cnts:
            return None
        main_fb = max(fb_cnts, key=cv2.contourArea)
        gx, gy, gw, gh = cv2.boundingRect(main_fb)
        if gw < 12 or gh < 12:
            return None
        solid = np.zeros((ch, cw), dtype=np.uint8)
        cv2.drawContours(solid, [main_fb], -1, 255, -1)
    else:
        k_sz = 5 if min(cw, ch) >= 220 else 3
        opened = cv2.morphologyEx(solid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
        if int(np.sum(opened > 0)) >= max(36, int(0.20 * int(np.sum(solid > 0)))):
            solid = opened
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(solid)
        if n_lbl > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_a = float(areas.max())
            keep = np.zeros_like(solid)
            for idx_c in range(1, n_lbl):
                if stats[idx_c, cv2.CC_STAT_AREA] >= max(80.0, 0.05 * max_a):
                    keep[lbls == idx_c] = 255
            solid = keep

    ys, xs = np.where(solid > 0)
    if len(xs) == 0:
        return None
    gx, gy = int(xs.min()), int(ys.min())
    gx1, gy1 = int(xs.max()) + 1, int(ys.max()) + 1
    gw, gh = gx1 - gx, gy1 - gy
    if gw < 12 or gh < 12:
        return None

    sub_sol = solid[gy:gy1, gx:gx1]
    sub_ink = ink[gy:gy1, gx:gx1].copy()
    sub_ink[cv2.dilate(sub_sol, np.ones((7, 7), np.uint8)) == 0] = 0
    rect_fill = float(np.sum(sub_sol > 0)) / float(max(1, gw * gh))

    cnts, _ = cv2.findContours(sub_sol, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly_uv: list[list[float]] = []
    if cnts:
        main_cnt = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(main_cnt, True)
        approx = cv2.approxPolyDP(main_cnt, max(1.0, 0.004 * peri), True)
        for pt in approx[:, 0, :]:
            u = round(float(pt[0]) / float(max(1, gw - 1 if gw > 1 else gw)), 4)
            v_coord = round(1.0 - float(pt[1]) / float(max(1, gh - 1 if gh > 1 else gh)), 4)
            if not poly_uv or math.hypot(u - poly_uv[-1][0], v_coord - poly_uv[-1][1]) > 1e-3:
                poly_uv.append([u, v_coord])

    return {
        "geom_bbox_px": [x0 + gx, y0 + gy, gw, gh],
        "local_xywh": [gx, gy, gw, gh],
        "crop_origin": [x0, y0, cw, ch],
        "solid_mask": sub_sol,
        "clean_ink": sub_ink,
        "sealed_crop": sealed,
        "ink_geom": ink,
        "rect_fill": round(rect_fill, 4),
        "poly_uv": poly_uv,
    }


def _detect_longitudinal_centerline(
    sub_mask: np.ndarray | None,
    ink_crop: np.ndarray | None,
    geom_origin_px: tuple[int, int],
    crop_origin_px: tuple[int, int],
    has_outer_circle: bool,
    dashed_check_fn: Any,
) -> dict[str, Any]:
    """Detect horizontal or vertical longitudinal shaft/section centerlines and axis orientation."""
    empty: dict[str, Any] = {
        "detected": False,
        "axis_orientation": None,
        "center_px": None,
        "coordinate_px": None,
        "axis_span_px": None,
        "symmetry_score": 0.0,
        "has_dashed_centerline": False,
        "confidence": 0.0,
        "ambiguous": False,
        "needs_review": False,
        "review_reason": None,
    }
    if has_outer_circle or sub_mask is None or sub_mask.size == 0:
        return empty
    gh, gw = sub_mask.shape[:2]
    if min(gh, gw) < 10 or max(gh, gw) < 24:
        return empty

    gx_sh, gy_sh = geom_origin_px
    x0_c, y0_c = crop_origin_px

    def _eval_orientation(orient: str) -> dict[str, Any]:
        # Sample foreground bounds along candidate axis (horiz -> iterate columns, vert -> iterate rows)
        mat = (sub_mask > 0) if orient == "horizontal" else (sub_mask.T > 0)
        perp_len, axial_len = mat.shape
        mids: list[float] = []
        spans: list[int] = []
        for idx in range(axial_len):
            hits = np.flatnonzero(mat[:, idx])
            if hits.size == 0:
                continue
            lo, hi = int(hits[0]), int(hits[-1])
            mids.append(0.5 * (lo + hi))
            spans.append(hi - lo + 1)
        coverage = float(len(mids)) / float(max(1, axial_len))
        if len(mids) < 6:
            return {"coverage": coverage, "sym": 0.0, "c_mid": 0.5 * perp_len, "mad_norm": 1.0, "dashed": False, "axial_len": axial_len, "perp_span": 0.0}
        mids_arr = np.asarray(mids, dtype=np.float64)
        c_mid = float(np.median(mids_arr))
        perp_span = float(np.median(spans))
        mad_norm = float(np.median(np.abs(mids_arr - c_mid))) / max(1.0, perp_span)

        # Mirror symmetry around detected midline c_mid: combine pixel reflection & trimmed boundary symmetry
        sub_b = mat
        tot = float(np.sum(sub_b))
        sym = 0.0
        if tot > 0:
            sub_d = cv2.dilate(sub_b.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) > 0
            p_idx = np.arange(perp_len)
            ref_idx = np.round(2.0 * c_mid - p_idx).astype(int)
            valid_ref = (ref_idx >= 0) & (ref_idx < perp_len)
            flipped = np.zeros_like(sub_d)
            flipped[p_idx[valid_ref], :] = sub_d[ref_idx[valid_ref], :]
            pix_sym = float(np.sum(sub_b & flipped)) / tot
            sym = max(pix_sym, max(0.0, 1.0 - mad_norm * 4.5) if coverage >= 0.85 else 0.0)

        # Scan narrow band around c_mid in ink_crop for dashed/chain centerline evidence
        has_dashed = False
        if ink_crop is not None and ink_crop.size > 0:
            local_off = (gy_sh - y0_c) if orient == "horizontal" else (gx_sh - x0_c)
            ax_off = (gx_sh - x0_c) if orient == "horizontal" else (gy_sh - y0_c)
            c_crop = int(round(local_off + c_mid))
            band = max(3, int(round(0.06 * perp_span)))
            ink_mat = ink_crop if orient == "horizontal" else ink_crop.T
            ax0 = max(0, ax_off + 3)
            ax1 = min(ink_mat.shape[1], ax_off + axial_len - 3)
            r0 = max(0, c_crop - min(3, band))
            r1 = min(ink_mat.shape[0], c_crop + min(3, band) + 1)
            if ax1 > ax0 + 12 and r1 > r0:
                band_profile = np.max(ink_mat[r0:r1, ax0:ax1], axis=0)
                ink_idx = np.flatnonzero(band_profile > 0)
                if ink_idx.size >= 6:
                    runs = [
                        r for r in np.split(ink_idx, np.flatnonzero(np.diff(ink_idx) > 1) + 1)
                        if 3 <= r.size <= int(0.40 * max(1, band_profile.size))
                    ]
                    if len(runs) >= 3:
                        cov_b = sum(r.size for r in runs) / float(max(1, band_profile.size))
                        span_b = int(runs[-1][-1] - runs[0][0] + 1)
                        if 0.08 <= cov_b <= 0.80 and span_b >= 0.55 * band_profile.size:
                            has_dashed = True
                if not has_dashed and dashed_check_fn(band_profile):
                    has_dashed = True
        return {
            "coverage": round(coverage, 3),
            "sym": round(sym, 3),
            "c_mid": round(c_mid, 2),
            "mad_norm": round(mad_norm, 4),
            "dashed": has_dashed,
            "axial_len": axial_len,
            "perp_span": round(perp_span, 2),
        }

    ev_h = _eval_orientation("horizontal")
    ev_v = _eval_orientation("vertical")
    aspect = max(gw, gh) / float(max(1, min(gw, gh)))

    # Choose best axis: explicit dashed centerline overrides aspect tie; otherwise prefer long axis
    if ev_h["dashed"] and not ev_v["dashed"]:
        chosen, ev = "horizontal", ev_h
    elif ev_v["dashed"] and not ev_h["dashed"]:
        chosen, ev = "vertical", ev_v
    elif aspect >= 1.25:
        chosen, ev = ("horizontal", ev_h) if gw >= gh else ("vertical", ev_v)
    else:
        # Near-square silhouette without distinguishing dashed centerline -> ambiguous orientation
        if abs(ev_h["sym"] - ev_v["sym"]) <= 0.08 and max(ev_h["sym"], ev_v["sym"]) >= 0.70:
            return {
                **empty,
                "axis_orientation": "ambiguous",
                "symmetry_score": max(ev_h["sym"], ev_v["sym"]),
                "ambiguous": True,
                "needs_review": True,
                "review_reason": "Ambiguous longitudinal axis orientation on near-square silhouette without dashed centerline.",
            }
        chosen, ev = ("horizontal", ev_h) if ev_h["sym"] >= ev_v["sym"] else ("vertical", ev_v)

    valid_sym = ev["sym"] >= (0.70 if ev["dashed"] else 0.84)
    valid_geo = ev["coverage"] >= 0.65 and ev["mad_norm"] <= 0.06 and ev["perp_span"] >= 10.0 and ev["axial_len"] >= 24
    if not (valid_sym and valid_geo):
        return {
            **empty,
            "axis_orientation": chosen,
            "symmetry_score": ev["sym"],
            "has_dashed_centerline": ev["dashed"],
            "needs_review": True,
            "review_reason": "Silhouette symmetry or completeness is insufficient for reliable longitudinal centerline detection.",
        }

    if chosen == "horizontal":
        coord_px = round(gy_sh + ev["c_mid"], 2)
        center_px = [round(gx_sh + 0.5 * gw, 2), coord_px]
        span_px = [gx_sh, gx_sh + gw]
    else:
        coord_px = round(gx_sh + ev["c_mid"], 2)
        center_px = [coord_px, round(gy_sh + 0.5 * gh, 2)]
        span_px = [gy_sh, gy_sh + gh]

    conf = min(0.97, 0.55 + 0.30 * ev["sym"] + (0.12 if ev["dashed"] else 0.0) - min(0.25, ev["mad_norm"] * 3.0))
    return {
        "detected": True,
        "axis_orientation": chosen,
        "center_px": center_px,
        "coordinate_px": coord_px,
        "axis_span_px": span_px,
        "symmetry_score": ev["sym"],
        "has_dashed_centerline": ev["dashed"],
        "confidence": round(max(0.1, conf), 3),
        "ambiguous": False,
        "needs_review": False,
        "review_reason": None,
    }


def _extract_rotational_silhouette_profile(
    sub_mask: np.ndarray | None,
    geom_origin_px: tuple[int, int],
    centerline: dict[str, Any],
) -> dict[str, Any]:
    """Build a 1D rotational radius profile R(z) and segment cylindrical, stepped, and tapered regions."""
    if not centerline.get("detected") or sub_mask is None or sub_mask.size == 0:
        return {
            "valid": False,
            "axis_orientation": centerline.get("axis_orientation"),
            "coverage_ratio": 0.0,
            "incomplete": True,
            "noisy": False,
            "needs_review": bool(centerline.get("needs_review")),
            "review_reason": centerline.get("review_reason") or "Longitudinal centerline unavailable for R(z) profiling.",
            "profile_kind": "incomplete",
            "regions": [],
            "radius_samples_px": [],
        }

    orient = centerline["axis_orientation"]
    mat = (sub_mask > 0) if orient == "horizontal" else (sub_mask.T > 0)
    _, axial_len = mat.shape
    ax_origin = geom_origin_px[0] if orient == "horizontal" else geom_origin_px[1]

    covered = np.zeros(axial_len, dtype=bool)
    r_raw = np.zeros(axial_len, dtype=np.float64)
    for i in range(axial_len):
        hits = np.flatnonzero(mat[:, i])
        if hits.size > 0:
            covered[i] = True
            r_raw[i] = 0.5 * float(int(hits[-1]) - int(hits[0]) + 1)

    cov_ratio = float(np.mean(covered)) if axial_len > 0 else 0.0
    if axial_len < 20 or cov_ratio < 0.70:
        return {
            "valid": False,
            "axis_orientation": orient,
            "coverage_ratio": round(cov_ratio, 3),
            "incomplete": True,
            "noisy": False,
            "needs_review": True,
            "review_reason": f"Incomplete silhouette profile (coverage={cov_ratio:.2f}); manual review required.",
            "profile_kind": "incomplete",
            "regions": [],
            "radius_samples_px": [],
        }

    # Interpolate small witness/text-mask gaps smoothly before filtering
    cov_idx = np.flatnonzero(covered)
    r_interp = np.interp(np.arange(axial_len), cov_idx, r_raw[cov_idx])

    # 5-px median filter to suppress isolated border whiskers, then check noise fraction
    k_med = 5 if axial_len >= 15 else 3
    half_k = k_med // 2
    r_med = np.copy(r_interp)
    for i in range(axial_len):
        r_med[i] = float(np.median(r_interp[max(0, i - half_k) : min(axial_len, i + half_k + 1)]))

    med_r_global = float(np.median(r_med))
    noise_thresh = max(3.5, 0.14 * med_r_global)
    noisy_frac = float(np.mean(np.abs(r_raw[covered] - r_med[covered]) > noise_thresh))
    step_diffs = np.abs(np.diff(r_med))
    chatter_frac = float(np.mean(step_diffs > max(2.0, 0.06 * med_r_global))) if step_diffs.size > 0 else 0.0
    if noisy_frac > 0.18 or chatter_frac > 0.22:
        return {
            "valid": False,
            "axis_orientation": orient,
            "coverage_ratio": round(cov_ratio, 3),
            "incomplete": False,
            "noisy": True,
            "needs_review": True,
            "review_reason": "Noisy or jagged silhouette boundary; R(z) regions suppressed.",
            "profile_kind": "noisy",
            "regions": [],
            "radius_samples_px": [],
        }

    # Detect sharp radial transitions to split profile into regions
    w = max(2, min(6, axial_len // 50))
    step_jump = max(2.5, 0.035 * float(np.median(r_med)))
    min_seg = max(4, int(0.02 * axial_len))
    jump_scores = np.zeros(axial_len, dtype=np.float64)
    for i in range(w, axial_len - w):
        left_v = float(np.median(r_med[max(0, i - w) : i]))
        right_v = float(np.median(r_med[i : min(axial_len, i + w)]))
        jump_scores[i] = abs(right_v - left_v)

    split_points: list[int] = [0]
    i = min_seg
    while i < axial_len - min_seg:
        if jump_scores[i] >= step_jump:
            win_end = min(axial_len - min_seg, i + w + 2)
            peak_i = i + int(np.argmax(jump_scores[i:win_end]))
            if peak_i - split_points[-1] >= min_seg:
                split_points.append(peak_i)
            i = peak_i + min_seg
        else:
            i += 1
    if axial_len - split_points[-1] < min_seg and len(split_points) > 1:
        split_points[-1] = axial_len
    else:
        split_points.append(axial_len)

    regions: list[dict[str, Any]] = []
    any_uncertain = False
    for r_idx, (a, b) in enumerate(zip(split_points, split_points[1:]), start=1):
        pad = min(max(6, w + 3), max(2, (b - a) // 8)) if (b - a) >= 16 else 0
        ia, ib = a + pad, b - pad
        zs = np.arange(ia, ib, dtype=np.float64)
        rs = r_med[ia:ib]
        if zs.size < 3:
            zs = np.arange(a, b, dtype=np.float64)
            rs = r_med[a:b]
        z_mean = float(np.mean(zs))
        r_mean = float(np.mean(rs))
        denom = float(np.sum((zs - z_mean) ** 2))
        slope = float(np.sum((zs - z_mean) * (rs - r_mean)) / denom) if denom > 1e-6 else 0.0
        intercept = r_mean - slope * z_mean
        pred = slope * zs + intercept
        rmse = float(np.sqrt(np.mean((rs - pred) ** 2)))
        ss_tot = float(np.sum((rs - r_mean) ** 2))
        r2 = (1.0 - float(np.sum((rs - pred) ** 2)) / ss_tot) if ss_tot > 1e-6 else 1.0

        r_start = float(slope * a + intercept)
        r_end = float(slope * (b - 1) + intercept)
        delta_r = abs(r_end - r_start)
        flat_tol = max(2.5, 0.045 * max(r_mean, 1.0))

        if delta_r <= flat_tol and rmse <= flat_tol:
            reg_type = "cylindrical"
            r_const = float(np.median(rs))
            d0_px = round(2.0 * r_const, 2)
            d1_px = d0_px
            half_ang = 0.0
        elif delta_r >= max(3.5, 0.05 * float(np.max(r_med))) and r2 >= 0.88 and rmse <= max(2.5, 0.05 * max(r_mean, 1.0)):
            reg_type = "tapered"
            d0_px = round(2.0 * max(0.5, r_start), 2)
            d1_px = round(2.0 * max(0.5, r_end), 2)
            half_ang = round(math.degrees(math.atan2(delta_r, float(max(1, b - a)))), 2)
        else:
            reg_type = "uncertain"
            any_uncertain = True
            d0_px = round(2.0 * max(0.5, float(rs[0])), 2)
            d1_px = round(2.0 * max(0.5, float(rs[-1])), 2)
            half_ang = None

        trans = "straight" if r_idx == 1 else ("taper" if reg_type == "tapered" else "step")
        regions.append(
            {
                "region_id": f"R{r_idx:02d}",
                "sequence": r_idx,
                "region_type": reg_type,
                "transition_type": trans,
                "z0_px": ax_origin + int(a),
                "z1_px": ax_origin + int(b),
                "length_px": int(b - a),
                "start_diameter_px": d0_px,
                "end_diameter_px": d1_px,
                "diameter_px": round(max(d0_px, d1_px), 2),
                "half_angle_deg": half_ang,
                "fit_r2": round(r2, 4),
                "fit_rmse_px": round(rmse, 3),
                "corroboration_only": True,
                "modeled_in_cad": False,
            }
        )

    reg_types = {rg["region_type"] for rg in regions}
    if any_uncertain:
        p_kind = "uncertain"
    elif "tapered" in reg_types and len(reg_types) == 1:
        p_kind = "tapered"
    elif "tapered" in reg_types:
        p_kind = "mixed"
    elif len(regions) >= 2:
        for rg in regions:
            if rg["region_type"] == "cylindrical":
                rg["region_type"] = "stepped"
        p_kind = "stepped"
    else:
        p_kind = "cylindrical"

    sample_count = min(64, axial_len)
    sample_indices = np.linspace(0, axial_len - 1, num=sample_count, dtype=int) if axial_len > 1 else [0]
    samples = [
        {"z_px": int(ax_origin + idx), "r_px": round(float(r_med[idx]), 2)}
        for idx in sample_indices
    ]

    return {
        "valid": not any_uncertain,
        "axis_orientation": orient,
        "axis_coordinate_px": centerline.get("coordinate_px"),
        "coverage_ratio": round(cov_ratio, 3),
        "incomplete": False,
        "noisy": False,
        "needs_review": any_uncertain,
        "review_reason": "One or more silhouette regions had non-linear/uncertain boundary fit." if any_uncertain else None,
        "profile_kind": p_kind,
        "regions": regions,
        "radius_samples_px": samples,
    }


def _extract_view_geometry_signals(
    gray: np.ndarray | None,
    view_bbox: Sequence[float],
    tokens: Sequence[dict[str, Any]],
    dim_bboxes: Sequence[Sequence[float]] = (),
) -> dict[str, Any]:
    """Extract circle, silhouette, hatch, and dashed-centerline evidence from a view crop."""
    if gray is None or gray.size == 0:
        return {
            "circles_count": 0,
            "concentric_groups": 0,
            "has_outer_circle": False,
            "has_outer_rectangle": False,
            "has_outer_hexagon": False,
            "has_bolt_circle_pattern": False,
            "rect_fill": None,
            "solidity": None,
            "symmetry_x": 0.0,
            "symmetry_y": 0.0,
            "geometry_bbox_px": None,
            "circle_diameters_px": [],
            "circular_contours": [],
            "hatching_evidence": {"candidate": False, "line_count": 0, "dominant_angle_deg": None},
            "centerline_evidence": {"candidate": False, "candidates": []},
            "hidden_line_evidence": {"candidate": False, "candidates": []},
            "longitudinal_centerline": _detect_longitudinal_centerline(None, None, (0, 0), (0, 0), False, lambda _: False),
            "rotational_silhouette": None,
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
            "has_outer_hexagon": False,
            "has_bolt_circle_pattern": False,
            "rect_fill": None,
            "solidity": None,
            "symmetry_x": 0.0,
            "symmetry_y": 0.0,
            "geometry_bbox_px": None,
            "circle_diameters_px": [],
            "circular_contours": [],
            "hatching_evidence": {"candidate": False, "line_count": 0, "dominant_angle_deg": None},
            "centerline_evidence": {"candidate": False, "candidates": []},
            "hidden_line_evidence": {"candidate": False, "candidates": []},
            "longitudinal_centerline": _detect_longitudinal_centerline(None, None, (0, 0), (0, 0), False, lambda _: False),
            "rotational_silhouette": None,
        }

    ch, cw = crop.shape[:2]
    tok_bboxes = [t["bbox"] for t in tokens if t.get("bbox")]
    clean_sil = extract_clean_view_silhouette(gray, view_bbox, tok_bboxes, dim_bboxes)
    circ_ink = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)
    for db in dim_bboxes:
        if isinstance(db, (list, tuple)) and len(db) >= 4:
            dx, dy, dw, dh = [int(v) for v in db[:4]]
            lx0, ly0 = max(0, dx - x0 - 2), max(0, dy - y0 - 2)
            lx1, ly1 = min(cw, dx - x0 + dw + 2), min(ch, dy - y0 + dh + 2)
            if lx1 > lx0 and ly1 > ly0:
                circ_ink[ly0:ly1, lx0:lx1] = 0
    for t in tokens:
        if not t.get("bbox"):
            continue
        txt_t = str(t.get("text", "")).strip().upper()
        tx, ty, tw, th = [int(v) for v in t["bbox"][:4]]
        # OCR often misreads circular drilled holes as standalone 'O'/'0'/'Q' tokens; keep those ink strokes
        if len(txt_t) == 1 and txt_t in ("O", "0", "Q") and min(tw, th) >= 18 and 0.65 <= (tw / max(1, th)) <= 1.5:
            continue
        tcx, tcy = _bbox_center(t["bbox"])
        if x0 <= tcx <= x1 and y0 <= tcy <= y1:
            lx0, ly0 = max(0, tx - x0 - 2), max(0, ty - y0 - 2)
            lx1, ly1 = min(cw, tx - x0 + tw + 2), min(ch, ty - y0 + th + 2)
            if lx1 > lx0 and ly1 > ly0:
                circ_ink[ly0:ly1, lx0:lx1] = 0
    if clean_sil is not None:
        ink_geom = clean_sil["ink_geom"]
    else:
        ink_geom = circ_ink.copy()
        for t in tokens:
            if not t.get("bbox"):
                continue
            tcx, tcy = _bbox_center(t["bbox"])
            if x0 <= tcx <= x1 and y0 <= tcy <= y1:
                tx, ty, tw, th = [int(v) for v in t["bbox"][:4]]
                lx0 = max(0, tx - x0 - 2)
                ly0 = max(0, ty - y0 - 2)
                lx1 = min(cw, tx - x0 + tw + 2)
                ly1 = min(ch, ty - y0 + th + 2)
                if lx1 > lx0 and ly1 > ly0:
                    ink_geom[ly0:ly1, lx0:lx1] = 0

    hatch_min_length = max(10, int(0.06 * min(cw, ch)))
    hatch_lines = cv2.HoughLinesP(
        ink_geom,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(10, hatch_min_length // 2),
        minLineLength=hatch_min_length,
        maxLineGap=max(3, int(0.015 * min(cw, ch))),
    )
    diagonal_lines: list[tuple[float, float, float]] = []
    if hatch_lines is not None:
        for line in hatch_lines.reshape(-1, 4):
            lx1, ly1, lx2, ly2 = [int(value) for value in line]
            angle = math.degrees(math.atan2(ly2 - ly1, lx2 - lx1)) % 180.0
            length = math.hypot(lx2 - lx1, ly2 - ly1)
            if length >= hatch_min_length and (20.0 <= angle <= 70.0 or 110.0 <= angle <= 160.0):
                diagonal_lines.append((angle, (lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0))

    hatch_cluster: list[tuple[float, float, float]] = []
    for angle, _, _ in diagonal_lines:
        cluster = [
            item for item in diagonal_lines
            if abs((item[0] - angle + 90.0) % 180.0 - 90.0) <= 8.0
        ]
        if len(cluster) > len(hatch_cluster):
            hatch_cluster = cluster
    dominant_hatch_angle: Optional[float] = None
    if hatch_cluster:
        dominant_hatch_angle = float(statistics.median(item[0] for item in hatch_cluster))
        normal_angle = math.radians(dominant_hatch_angle)
        normal_positions = [
            -item[1] * math.sin(normal_angle) + item[2] * math.cos(normal_angle)
            for item in hatch_cluster
        ]
    else:
        normal_positions = []
    unique_normal_positions: list[float] = []
    position_tolerance = max(4.0, 0.025 * min(cw, ch))
    for position in sorted(normal_positions):
        if not unique_normal_positions or position - unique_normal_positions[-1] > position_tolerance:
            unique_normal_positions.append(position)
    hatch_span = (
        unique_normal_positions[-1] - unique_normal_positions[0]
        if unique_normal_positions
        else 0.0
    )
    hatching_evidence = {
        "candidate": len(unique_normal_positions) >= 4 and hatch_span >= max(8.0, 0.06 * min(cw, ch)),
        "line_count": len(unique_normal_positions),
        "dominant_angle_deg": round(dominant_hatch_angle, 1) if dominant_hatch_angle is not None else None,
    }

    # 1. Detect closed circles in geometry (contours primary, verified Hough secondary)
    cnts, _ = cv2.findContours(circ_ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_r = max(5.0, 0.015 * min(cw, ch))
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
        ink_dil = cv2.dilate(circ_ink, np.ones((3, 3), np.uint8))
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

    def _dashed_axis_candidate(values: np.ndarray) -> bool:
        ink_indices = np.flatnonzero(values > 0)
        if ink_indices.size < 3:
            return False
        runs = np.split(ink_indices, np.flatnonzero(np.diff(ink_indices) > 1) + 1)
        runs = [run for run in runs if run.size >= 2]
        if len(runs) < 3:
            return False
        coverage = sum(run.size for run in runs) / max(1, values.size)
        span = int(runs[-1][-1] - runs[0][0] + 1)
        return 0.08 <= coverage <= 0.65 and span >= 0.65 * values.size

    centerline_candidates: list[dict[str, Any]] = []
    for circle_x, circle_y, radius in circles:
        half_span = max(3, int(0.62 * radius))
        center_x, center_y = int(round(circle_x)), int(round(circle_y))
        axes: list[str] = []
        if 0 <= center_y < ch:
            left, right = max(0, center_x - half_span), min(cw, center_x + half_span + 1)
            if right - left >= 6 and _dashed_axis_candidate(ink_geom[center_y, left:right]):
                axes.append("horizontal")
        if 0 <= center_x < cw:
            top, bottom = max(0, center_y - half_span), min(ch, center_y + half_span + 1)
            if bottom - top >= 6 and _dashed_axis_candidate(ink_geom[top:bottom, center_x]):
                axes.append("vertical")
        if axes:
            centerline_candidates.append(
                {
                    "center_px": [round(x0 + circle_x, 1), round(y0 + circle_y, 1)],
                    "diameter_px": round(2.0 * radius, 2),
                    "axes": axes,
                }
            )

    def _dashed_line_candidates(mask: np.ndarray, orientation: str) -> list[dict[str, Any]]:
        axis_rows = mask if orientation == "horizontal" else mask.T
        axis_size = axis_rows.shape[1]
        min_dash = max(2, int(0.008 * min(cw, ch)))
        max_dash = max(min_dash + 2, int(0.07 * min(cw, ch)))
        line_candidates: list[dict[str, Any]] = []
        for coordinate, values in enumerate(axis_rows):
            ink_indices = np.flatnonzero(values > 0)
            if ink_indices.size < 6:
                continue
            runs = np.split(ink_indices, np.flatnonzero(np.diff(ink_indices) > 1) + 1)
            intervals = [
                (int(run[0]), int(run[-1]) + 1)
                for run in runs
                if min_dash <= run.size <= max_dash
            ]
            cursor = 0
            while cursor + 2 < len(intervals):
                group = [intervals[cursor]]
                next_index = cursor + 1
                while next_index < len(intervals):
                    start, end = intervals[next_index]
                    prev_start, prev_end = group[-1]
                    dash_lengths = [right - left for left, right in group]
                    mean_dash = float(statistics.mean(dash_lengths))
                    gap = start - prev_end
                    if (
                        gap < max(2, int(0.35 * mean_dash))
                        or gap > max(6, int(4.0 * mean_dash))
                        or abs((end - start) - mean_dash) > max(2.0, 0.75 * mean_dash)
                    ):
                        break
                    group.append(intervals[next_index])
                    next_index += 1
                if len(group) >= 3:
                    first, last = group[0][0], group[-1][1]
                    lengths = [right - left for left, right in group]
                    mean_dash = float(statistics.mean(lengths))
                    mean_gap = float(
                        statistics.mean(
                            group[index + 1][0] - group[index][1]
                            for index in range(len(group) - 1)
                        )
                    )
                    if orientation == "horizontal":
                        bbox = [x0 + first, y0 + coordinate, last - first, 1]
                        center = [x0 + (first + last) / 2.0, y0 + coordinate]
                    else:
                        bbox = [x0 + coordinate, y0 + first, 1, last - first]
                        center = [x0 + coordinate, y0 + (first + last) / 2.0]
                    line_candidates.append(
                        {
                            "orientation": orientation,
                            "center_px": [round(center[0], 1), round(center[1], 1)],
                            "bbox_px": bbox,
                            "dash_count": len(group),
                            "mean_dash_px": round(mean_dash, 1),
                            "mean_gap_px": round(mean_gap, 1),
                            "needs_review": True,
                            "modeled_in_cad": False,
                        }
                    )
                    cursor = next_index
                else:
                    cursor += 1
        return line_candidates

    hidden_line_candidates: list[dict[str, Any]] = []
    for orientation in ("horizontal", "vertical"):
        for candidate in _dashed_line_candidates(ink_geom, orientation):
            cx, cy = candidate["center_px"]
            if any(math.hypot(cx - (x0 + circle_x), cy - (y0 + circle_y)) <= 1.15 * radius for circle_x, circle_y, radius in circles):
                continue
            if any(
                existing["orientation"] == orientation
                and abs(existing["center_px"][1 if orientation == "horizontal" else 0] - candidate["center_px"][1 if orientation == "horizontal" else 0]) <= 2
                and abs(existing["center_px"][0 if orientation == "horizontal" else 1] - candidate["center_px"][0 if orientation == "horizontal" else 1]) <= 4
                for existing in hidden_line_candidates
            ):
                continue
            hidden_line_candidates.append(candidate)

    # Largest coherent geometry component -> part silhouette bounding box & mirror symmetry
    closed = cv2.morphologyEx(ink_geom, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ext_cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    geom_box: Optional[list[int]] = None
    sym_x = 0.0
    sym_y = 0.0
    has_outer_circle = False
    has_outer_rect = False
    has_outer_hexagon = False
    has_bolt_circle_pattern = False
    rect_fill: Optional[float] = None
    solidity: Optional[float] = None

    def _classify_outer_contour(cnt: Any, gx_v: int, gy_v: int, gw_v: int, gh_v: int) -> None:
        nonlocal has_outer_circle, has_outer_rect, has_outer_hexagon, rect_fill, solidity
        main_peri = cv2.arcLength(cnt, True)
        main_area = cv2.contourArea(cnt)
        ar = gw_v / max(1, gh_v)
        rect_fill = round(main_area / max(1.0, float(gw_v * gh_v)), 3)
        if main_peri <= 0:
            return
        circ = 4.0 * math.pi * main_area / (main_peri * main_peri)
        (_, _), mr = cv2.minEnclosingCircle(cnt)
        circ_fill = main_area / max(1.0, math.pi * mr * mr)
        approx_main = cv2.approxPolyDP(cnt, 0.03 * main_peri, True)
        hull_main = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull_main))
        solidity = round(main_area / max(1.0, hull_area), 3) if hull_area > 0 else rect_fill
        hull_peri = cv2.arcLength(hull_main, True)
        approx_hull = cv2.approxPolyDP(hull_main, 0.03 * hull_peri, True) if hull_peri > 0 else approx_main

        is_regular_hex = False
        if len(approx_hull) == 6 and 0.80 <= ar <= 1.25 and 0.72 <= circ_fill <= 0.885:
            pts_h = approx_hull.reshape(-1, 2)
            sides = [
                float(math.hypot(float(pts_h[(k + 1) % 6][0] - pts_h[k][0]), float(pts_h[(k + 1) % 6][1] - pts_h[k][1])))
                for k in range(6)
            ]
            if min(sides) > 0 and (max(sides) / min(sides)) <= 1.55:
                is_regular_hex = True

        if is_regular_hex:
            has_outer_hexagon = True
        elif 0.80 <= ar <= 1.25 and circ >= 0.82 and circ_fill >= 0.70 and len(approx_hull) >= 7:
            has_outer_circle = True
        elif 0.75 <= ar <= 1.33 and circles and len(approx_hull) >= 7 and circ >= 0.70:
            mcx_v, mcy_v = gx_v + gw_v / 2.0, gy_v + gh_v / 2.0
            for cx_c, cy_c, r_c in circles:
                if 2.0 * r_c >= 0.72 * min(gw_v, gh_v) and math.hypot(cx_c - mcx_v, cy_c - mcy_v) <= 0.18 * min(gw_v, gh_v):
                    has_outer_circle = True
                    break
        if not has_outer_circle and not has_outer_hexagon:
            has_outer_rect = True

    if clean_sil is not None and clean_sil.get("geom_bbox_px"):
        geom_box = clean_sil["geom_bbox_px"]
        gx, gy, gw, gh = clean_sil["local_xywh"]
        sub_mask = clean_sil["solid_mask"]
        closed_sub = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if closed_sub:
            main_cnt = max(closed_sub, key=cv2.contourArea)
            _classify_outer_contour(main_cnt, gx, gy, gw, gh)
            if sub_mask.size > 0 and np.any(sub_mask > 0):
                sub_d = cv2.dilate(sub_mask, np.ones((3, 3), np.uint8)) > 0
                sub_b = sub_mask > 0
                tot = float(np.sum(sub_b))
                if tot > 0:
                    sym_x = round(float(np.sum(sub_b & np.fliplr(sub_d))) / tot, 3)
                    sym_y = round(float(np.sum(sub_b & np.flipud(sub_d))) / tot, 3)
    elif ext_cnts:
        main_cnt = max(ext_cnts, key=cv2.contourArea)
        gx, gy, gw, gh = cv2.boundingRect(main_cnt)
        if gw * gh >= 0.03 * cw * ch:
            geom_box = [x0 + gx, y0 + gy, gw, gh]
            _classify_outer_contour(main_cnt, gx, gy, gw, gh)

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

    if has_outer_circle and geom_box is not None and len(circles) >= 3:
        min_g = float(min(geom_box[2], geom_box[3]))
        gcx_b = (geom_box[0] - x0) + geom_box[2] / 2.0
        gcy_b = (geom_box[1] - y0) + geom_box[3] / 2.0
        bolt_rads = [
            math.hypot(cx - gcx_b, cy - gcy_b)
            for cx, cy, r in circles
            if 0.20 * min_g <= math.hypot(cx - gcx_b, cy - gcy_b) <= 0.48 * min_g and 2.0 * r <= 0.35 * min_g
        ]
        if len(bolt_rads) >= 3:
            mean_br = sum(bolt_rads) / float(len(bolt_rads))
            if mean_br > 0 and max(abs(br - mean_br) / mean_br for br in bolt_rads) <= 0.25:
                has_bolt_circle_pattern = True

    interior_rects = [
        r for r in rects
        if r[4] > 0.15 * cw * ch
        and (r[4] / max(1, r[2] * r[3])) > 0.85
        and not (r[0] <= 1 and r[1] <= 1 and r[2] >= cw - 2 and r[3] >= ch - 2)
    ]
    best_rect = max(interior_rects, key=lambda r: r[4]) if interior_rects else (max(rects, key=lambda r: r[4]) if rects else None)

    sil_mask = clean_sil.get("solid_mask") if clean_sil is not None else None
    if clean_sil is not None and clean_sil.get("geom_bbox_px"):
        sil_origin = (int(clean_sil["geom_bbox_px"][0]), int(clean_sil["geom_bbox_px"][1]))
    elif geom_box is not None:
        sil_origin = (int(geom_box[0]), int(geom_box[1]))
    else:
        sil_origin = (x0, y0)
    long_cl = _detect_longitudinal_centerline(
        sil_mask,
        ink_geom,
        sil_origin,
        (x0, y0),
        has_outer_circle,
        _dashed_axis_candidate,
    )
    rot_sil = _extract_rotational_silhouette_profile(sil_mask, sil_origin, long_cl)

    return {
        "circles_count": len(circles),
        "concentric_groups": concentric_groups,
        "has_outer_circle": has_outer_circle,
        "has_outer_rectangle": has_outer_rect,
        "has_outer_hexagon": has_outer_hexagon,
        "has_bolt_circle_pattern": has_bolt_circle_pattern,
        "rect_fill": rect_fill,
        "solidity": solidity,
        "symmetry_x": sym_x,
        "symmetry_y": sym_y,
        "geometry_bbox_px": geom_box,
        "outer_rect_px": [x0 + best_rect[0], y0 + best_rect[1], best_rect[2], best_rect[3]] if best_rect is not None else None,
        "circle_diameters_px": sorted([round(2.0 * r, 2) for _, _, r in circles], reverse=True),
        "circular_contours": [
            {
                "center_px": [round(x0 + cx, 1), round(y0 + cy, 1)],
                "diameter_px": round(2.0 * radius, 2),
                "estimated_diameter": None,
                "unit": None,
                "needs_review": True,
            }
            for cx, cy, radius in sorted(circles, key=lambda circle: -circle[2])
        ],
        "hatching_evidence": hatching_evidence,
        "centerline_evidence": {
            "candidate": bool(centerline_candidates or long_cl.get("has_dashed_centerline")),
            "candidates": centerline_candidates,
            "longitudinal": long_cl,
        },
        "hidden_line_evidence": {
            "candidate": bool(hidden_line_candidates),
            "candidates": hidden_line_candidates[:16],
        },
        "longitudinal_centerline": long_cl,
        "rotational_silhouette": rot_sil,
    }


def _detect_cutting_planes(
    views: Sequence[dict[str, Any]],
    tokens: Sequence[dict[str, Any]],
    sheet_size: tuple[int, int],
    *,
    layout: dict[str, Any] | None = None,
    ignore_boxes: Sequence[Sequence[float]] = (),
) -> list[dict[str, Any]]:
    """Find cutting-plane arrow pairs like A---A associated with an orthographic/end view."""
    W, H = sheet_size
    excl_boxes: list[Sequence[float]] = [list(b) for b in ignore_boxes if isinstance(b, (list, tuple)) and len(b) >= 4]
    sheet_border = None
    if layout:
        for k in ("title_block", "revision_table", "notes_area", "legend", "part_info", "inner_title_block", "inner_revision", "inner_legend", "inner_notes"):
            v = layout.get(k)
            if isinstance(v, dict) and isinstance(v.get("bbox"), (list, tuple)) and len(v["bbox"]) >= 4:
                excl_boxes.append(v["bbox"])
        for b in (layout.get("non_view_exclusions") or ()):
            if isinstance(b, (list, tuple)) and len(b) >= 4:
                excl_boxes.append(b)
        sb = layout.get("sheet_border")
        if isinstance(sb, (list, tuple)) and len(sb) >= 4:
            sheet_border = [float(x) for x in sb[:4]]

    def _valid_cp_token(t: dict[str, Any]) -> bool:
        tb = t["bbox"]
        cx, cy = _bbox_center(tb)
        # Exclude outer sheet-border alphanumeric grid markers (e.g., A..F rows and 1..8 cols)
        if cx < 0.03 * W or cx > 0.97 * W or cy < 0.03 * H or cy > 0.96 * H:
            return False
        if sheet_border is not None:
            sx, sy, sw, sh = sheet_border
            if cx <= sx + 10.0 or cx >= sx + sw - 10.0 or cy <= sy + 10.0 or cy >= sy + sh - 10.0:
                return False
        if any(_point_in_bbox(cx, cy, eb, pad=4.0) for eb in excl_boxes):
            return False
        return True

    single_letters = [
        t
        for t in tokens
        if re.fullmatch(r"[A-HJ-NP-Z]", str(t.get("text", "")).strip())
        and max(t["bbox"][2], t["bbox"][3]) <= 0.04 * max(W, H)
        and _valid_cp_token(t)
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
    *,
    tokens: Sequence[dict[str, Any]] | None = None,
    layout: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Find 'SEE DETAIL B' / 'DETAIL B' or detail-circle letters pointing from host views to detail views."""
    if not detail_letters:
        return []
    W, H = sheet_size
    callouts: list[dict[str, Any]] = []
    matched_letters: set[str] = set()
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
            matched_letters.add(letter)
            callouts.append(
                {
                    "detail_letter": letter,
                    "text": txt,
                    "host_view_id": best_v["id"],
                    "bbox": list(ln["bbox"]),
                    "center": [round(lcx, 1), round(lcy, 1)],
                }
            )

    # Also match standalone single-letter detail-circle callouts on host views (e.g. 'Y' / 'Z') when not already matched via 'SEE DETAIL'
    remaining_letters = detail_letters - matched_letters
    if remaining_letters and tokens:
        excl_boxes: list[Sequence[float]] = []
        if layout:
            for k in ("title_block", "revision_table", "notes_area", "legend", "part_info", "inner_title_block", "inner_revision", "inner_legend", "inner_notes"):
                v = layout.get(k)
                if isinstance(v, dict) and isinstance(v.get("bbox"), (list, tuple)) and len(v["bbox"]) >= 4:
                    excl_boxes.append(v["bbox"])
            for b in (layout.get("non_view_exclusions") or ()):
                if isinstance(b, (list, tuple)) and len(b) >= 4:
                    excl_boxes.append(b)
        detail_view_boxes = [v["bbox"] for v in views if v.get("type") == "detail"]
        for tk in tokens:
            ts = str(tk.get("text", "")).strip()
            if ts not in remaining_letters:
                continue
            tb = tk["bbox"]
            lcx, lcy = _bbox_center(tb)
            if lcx < 0.03 * W or lcx > 0.97 * W or lcy < 0.03 * H or lcy > 0.96 * H:
                continue
            if any(_point_in_bbox(lcx, lcy, eb, pad=4.0) for eb in excl_boxes):
                continue
            # Ignore the Detail view's own title letter sitting inside/directly beside the Detail view
            if any(_point_in_bbox(lcx, lcy, db, pad=max(45.0, 0.04 * max(W, H))) for db in detail_view_boxes):
                continue
            host_v = None
            best_area = float("inf")
            for v in views:
                if v["type"] in ("detail", "isometric") or v.get("ignore_for_inspection"):
                    continue
                if _point_in_bbox(lcx, lcy, v["bbox"], pad=16.0):
                    area = v["bbox"][2] * v["bbox"][3]
                    if area < best_area:
                        best_area = area
                        host_v = v
            if host_v is not None:
                callouts.append(
                    {
                        "detail_letter": ts,
                        "text": f"DETAIL {ts}",
                        "host_view_id": host_v["id"],
                        "bbox": list(tb),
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

        axis_spans: dict[str, list[tuple[float, float]]] = {"X": [], "Y": [], "diag": []}
        if geom_box and dims:
            gw_px, gh_px = float(geom_box[2]), float(geom_box[3])
            gx_b, gy_b = float(geom_box[0]), float(geom_box[1])
            vcx_b, vcy_b = gx_b + gw_px / 2.0, gy_b + gh_px / 2.0
            for d in dims:
                nom_v = d.get("nominal")
                t_low = str(d.get("type", "")).lower()
                if not nom_v or float(nom_v) <= 0 or t_low not in ("linear", "linear_dim", "diameter", "diameter_dim"):
                    continue
                nom_f = float(nom_v)
                dbb = d.get("bbox")
                ax_key = "diag"
                if dbb and len(dbb) >= 4 and list(dbb[:4]) != [20, 20, 80, 24]:
                    dcx_b, dcy_b = dbb[0] + dbb[2] / 2.0, dbb[1] + dbb[3] / 2.0
                    rx = abs(dcx_b - vcx_b) / max(1.0, gw_px)
                    ry = abs(dcy_b - vcy_b) / max(1.0, gh_px)
                    if rx > 1.25 * ry:
                        span_px, ax_key = gh_px, "Y"
                    elif ry > 1.25 * rx:
                        span_px, ax_key = gw_px, "X"
                    else:
                        span_px = max(gw_px, gh_px)
                else:
                    span_px = max(gw_px, gh_px)
                r_cand = span_px / nom_f
                if 0.05 <= r_cand <= 1500.0:
                    ratios.append(r_cand)
                    axis_spans[ax_key].append((nom_f, r_cand))
            # Per-axis outer span verification avoids treating sub-step dims as conflicting with full view bounds
            evidence_ratios = list(ratios[:1] if circ_diams_px and ratios else [])
            for ax_k in ("X", "Y"):
                if axis_spans[ax_k]:
                    best_ax = max(axis_spans[ax_k], key=lambda item: item[0])
                    evidence_ratios.append(best_ax[1])
            if not evidence_ratios and axis_spans["diag"]:
                best_diag = max(axis_spans["diag"], key=lambda item: item[0])
                evidence_ratios.append(best_diag[1])
            if ratios:
                # Keep ratio with largest span match when multiple linear dims exist in view
                lin_vals = [
                    float(d["nominal"])
                    for d in dims
                    if d.get("nominal") and d["nominal"] > 0 and str(d.get("type", "")).lower() in ("linear", "linear_dim")
                ]
                if lin_vals and not circ_diams_px:
                    max_nom = max(lin_vals)
                    # Find oriented ratio corresponding to max_nom if clearly horizontal/vertical
                    max_d = max(
                        (d for d in dims if d.get("nominal") and str(d.get("type", "")).lower() in ("linear", "linear_dim")),
                        key=lambda dd: float(dd["nominal"]),
                        default=None,
                    )
                    if max_d is not None:
                        dbb = max_d.get("bbox")
                        sp_m = max(gw_px, gh_px)
                        if dbb and len(dbb) >= 4 and list(dbb[:4]) != [20, 20, 80, 24]:
                            rx = abs((dbb[0] + dbb[2] / 2.0) - vcx_b) / max(1.0, gw_px)
                            ry = abs((dbb[1] + dbb[3] / 2.0) - vcy_b) / max(1.0, gh_px)
                            if rx > 1.25 * ry:
                                sp_m = gh_px
                            elif ry > 1.25 * rx:
                                sp_m = gw_px
                        if 0.05 <= sp_m / max_nom <= 1500.0:
                            ratios = [sp_m / max_nom]

        if ratios:
            px_per_u = float(statistics.median(ratios))
            ev_med = float(statistics.median(evidence_ratios)) if evidence_ratios else px_per_u
            spread = (max(evidence_ratios) - min(evidence_ratios)) / max(ev_med, 1e-6) if len(evidence_ratios) >= 2 else None
            conflicting_in_view = bool(spread is not None and spread > 0.22)
            v["scale"]["px_per_unit"] = round(px_per_u, 4)
            v["scale"]["calibrated"] = True
            v["scale"]["calibration_method"] = "geometry_vs_dimensions"
            v["scale"]["_raw_ratios"] = evidence_ratios
            v["scale"]["verification"] = {
                "status": "conflicting" if conflicting_in_view else ("verified" if len(evidence_ratios) >= 2 else "single_dimension"),
                "independent_evidence_count": len(evidence_ratios),
                "relative_spread": round(float(spread), 4) if spread is not None else None,
                "discrepancy_ratio": None,
                "needs_review": conflicting_in_view,
                "review_reason": (
                    f"Within-view dimension-to-geometry ratios disagree ({spread:.1%} spread)."
                    if conflicting_in_view
                    else None
                ),
            }
            v["scale"]["verified"] = bool(not conflicting_in_view and len(evidence_ratios) >= 2)

    # Sheet consensus correction: reject single outlier calibration when sibling same-scale views agree closely
    base_ratio = float((tb_scale or {}).get("ratio") or 1.0)
    same_scale_views = [
        v for v in views
        if v["type"] not in ("isometric", "detail")
        and v["scale"].get("px_per_unit") is not None
        and abs(float(v["scale"].get("ratio") or base_ratio) - base_ratio) <= 1e-3
    ]
    if len(same_scale_views) >= 2:
        ppus = sorted(float(v["scale"]["px_per_unit"]) for v in same_scale_views)
        cons_ppu = float(statistics.median(ppus))
        # Prefer ratio backed by matched shared pixel span across aligned views
        aligned_ppus = []
        for va in same_scale_views:
            ga = (va.get("_geom") or {}).get("geometry_bbox_px")
            if not ga:
                continue
            dims_a = [
                float(d["nominal"])
                for d in va["dims_in_view"]
                if d.get("nominal") and d["nominal"] > 0 and str(d.get("type", "")).lower() in ("linear", "linear_dim")
            ]
            for dim_v in dims_a:
                for span_px in (float(ga[2]), float(ga[3])):
                    cand_r = span_px / dim_v
                    # Check if span_px appears in another view too
                    shared_span = any(
                        vb is not va
                        and (vb.get("_geom") or {}).get("geometry_bbox_px")
                        and min(
                            abs(span_px - float((vb.get("_geom") or {}).get("geometry_bbox_px")[2])),
                            abs(span_px - float((vb.get("_geom") or {}).get("geometry_bbox_px")[3])),
                        ) <= 0.06 * span_px
                        for vb in same_scale_views
                    )
                    if shared_span and 0.65 * cons_ppu <= cand_r <= 1.45 * cons_ppu:
                        aligned_ppus.append(cand_r)
        if aligned_ppus:
            cons_ppu = float(statistics.median(aligned_ppus))
        for v in same_scale_views:
            cur_p = float(v["scale"]["px_per_unit"])
            ver = v["scale"].setdefault(
                "verification",
                {
                    "status": "single_dimension",
                    "independent_evidence_count": 1,
                    "relative_spread": None,
                    "discrepancy_ratio": None,
                    "needs_review": False,
                    "review_reason": None,
                },
            )
            disc = abs(cur_p - cons_ppu) / max(cons_ppu, 1e-6)
            ver["discrepancy_ratio"] = round(float(disc), 4)
            if cur_p < 0.72 * cons_ppu or cur_p > 1.32 * cons_ppu:
                v["scale"]["px_per_unit"] = round(cons_ppu, 4)
                v["scale"]["calibration_method"] = "sheet_consensus_scale"
                ver["status"] = "consensus_override"
                ver["needs_review"] = True
                ver["review_reason"] = f"View scale deviated {disc:.1%} from sheet consensus ({cons_ppu:.2f} px/unit)."
                v["scale"]["verified"] = False
            elif ver.get("status") != "conflicting":
                ver["status"] = "verified"
                ver["independent_evidence_count"] = max(2, int(ver.get("independent_evidence_count") or 1))
                v["scale"]["verified"] = True

    # Second pass: verify target view independently before propagating scale from linked views
    calibrated_refs = [v for v in views if v["scale"].get("px_per_unit") is not None]
    if calibrated_refs:
        ref = max(calibrated_refs, key=lambda vv: len(vv["dims_in_view"]) * 10 + (vv["bbox"][2] * vv["bbox"][3]))
        ref_ppu = float(ref["scale"]["px_per_unit"])
        ref_ratio = float(ref["scale"].get("ratio") or (tb_scale or {}).get("ratio") or 1.0)
        sheet_dim_diams = sorted(
            {
                float(d["nominal"])
                for sv in views
                for d in (sv.get("dims_in_view") or [])
                if d.get("nominal") and float(d["nominal"]) > 0 and "diam" in str(d.get("type", "")).lower()
            },
            reverse=True,
        )
        for v in views:
            if v["type"] == "isometric" or v["scale"].get("px_per_unit") is not None:
                continue
            v_ratio = v["scale"].get("ratio")
            scale_mult = (float(v_ratio) / ref_ratio) if (v_ratio is not None and ref_ratio > 0) else 1.0
            cand_ppu = ref_ppu * scale_mult

            # Independent check A: target circular contours match known sheet diameter dimensions near cand_ppu
            v_circs = (v.get("_geom") or {}).get("circle_diameters_px") or []
            matched_circ_ppu: Optional[float] = None
            matched_circ_disc: Optional[float] = None
            if v_circs and sheet_dim_diams:
                for cd_px in v_circs[:3]:
                    est_d = float(cd_px) / max(cand_ppu, 1e-6)
                    for nom_d in sheet_dim_diams:
                        rel_err = abs(est_d - nom_d) / max(nom_d, 1e-6)
                        if rel_err <= 0.10:
                            matched_circ_ppu = float(cd_px) / nom_d
                            matched_circ_disc = rel_err
                            break
                    if matched_circ_ppu is not None:
                        break

            # Independent check B: orthographic shared projection extent with a calibrated linked view
            ortho_matched_ppu: Optional[float] = None
            ortho_disc: Optional[float] = None
            v_gb = (v.get("_geom") or {}).get("geometry_bbox_px")
            if v_gb and len(v_gb) >= 4:
                for lv in v.get("linked_views") or []:
                    rel_lbl = str(lv.get("relation") or "")
                    partner = next((pv for pv in calibrated_refs if pv["id"] == lv.get("view_id")), None)
                    if partner is None:
                        continue
                    p_gb = (partner.get("_geom") or {}).get("geometry_bbox_px")
                    p_ppu = partner["scale"].get("px_per_unit")
                    if not (p_gb and len(p_gb) >= 4 and p_ppu):
                        continue
                    if "side" in rel_lbl or "front" in rel_lbl and v["type"] in ("side", "left_side", "right_side"):
                        err = abs(float(v_gb[3]) - float(p_gb[3])) / max(float(p_gb[3]), 1.0)
                        if err <= 0.10 and v_ratio is None:
                            ortho_matched_ppu = float(p_ppu)
                            ortho_disc = err
                            break
                    elif ("top" in rel_lbl or "bottom" in rel_lbl) and v["type"] in ("top", "bottom"):
                        err = abs(float(v_gb[2]) - float(p_gb[2])) / max(float(p_gb[2]), 1.0)
                        if err <= 0.10 and v_ratio is None:
                            ortho_matched_ppu = float(p_ppu)
                            ortho_disc = err
                            break

            if matched_circ_ppu is not None:
                v["scale"]["px_per_unit"] = round(matched_circ_ppu, 4)
                v["scale"]["calibrated"] = True
                v["scale"]["verified"] = True
                v["scale"]["calibration_method"] = "cross_view_geometry_verified"
                v["scale"]["verification"] = {
                    "status": "verified",
                    "independent_evidence_count": 1,
                    "relative_spread": None,
                    "discrepancy_ratio": round(float(matched_circ_disc or 0.0), 4),
                    "needs_review": False,
                    "review_reason": None,
                }
            elif ortho_matched_ppu is not None:
                v["scale"]["px_per_unit"] = round(ortho_matched_ppu, 4)
                v["scale"]["calibrated"] = True
                v["scale"]["verified"] = True
                v["scale"]["calibration_method"] = "orthographic_span_verified"
                v["scale"]["verification"] = {
                    "status": "verified",
                    "independent_evidence_count": 1,
                    "relative_spread": None,
                    "discrepancy_ratio": round(float(ortho_disc or 0.0), 4),
                    "needs_review": False,
                    "review_reason": None,
                }
            elif v_ratio is not None and ref_ratio > 0:
                v["scale"]["px_per_unit"] = round(cand_ppu, 4)
                v["scale"]["calibrated"] = True
                v["scale"]["verified"] = False
                v["scale"]["calibration_method"] = "unverified_ratio_propagation"
                v["scale"]["verification"] = {
                    "status": "propagated_unverified",
                    "independent_evidence_count": 0,
                    "relative_spread": None,
                    "discrepancy_ratio": None,
                    "needs_review": True,
                    "review_reason": "Scale computed from printed view ratio without independent target view verification.",
                }
            else:
                v["scale"]["verified"] = False
                v["scale"]["verification"] = {
                    "status": "unverified",
                    "independent_evidence_count": 0,
                    "relative_spread": None,
                    "discrepancy_ratio": None,
                    "needs_review": True,
                    "review_reason": "Target view scale could not be independently verified; propagation skipped.",
                }

    # Compute real physical bounds where calibrated (never assume 1:1 when uncalibrated!)
    for v in views:
        v["scale"].pop("_raw_ratios", None)
        if "verified" not in v["scale"]:
            v["scale"]["verified"] = bool(v["scale"].get("calibrated"))
        if "verification" not in v["scale"]:
            v["scale"]["verification"] = {
                "status": "unverified",
                "independent_evidence_count": 0,
                "relative_spread": None,
                "discrepancy_ratio": None,
                "needs_review": not bool(v["scale"].get("calibrated")),
                "review_reason": None if v["scale"].get("calibrated") else "No calibration evidence.",
            }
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
        contours = (v.get("geometry_signals") or {}).get("circular_contours") or []
        for contour in contours:
            diameter_px = contour.get("diameter_px")
            if v["scale"].get("calibrated") and ppu and ppu > 0 and diameter_px is not None:
                contour["estimated_diameter"] = round(float(diameter_px) / float(ppu), 3)
                contour["unit"] = sheet_unit
        rot_sil = (v.get("geometry_signals") or {}).get("rotational_silhouette")
        if isinstance(rot_sil, dict) and rot_sil.get("valid"):
            scale_verified = bool(v["scale"].get("calibrated") and v["scale"].get("verified") and ppu and ppu > 0)
            rot_sil["calibrated"] = scale_verified
            rot_sil["unit"] = sheet_unit if scale_verified else None
            if scale_verified and rot_sil.get("regions"):
                z_origin = rot_sil["regions"][0]["z0_px"]
                for rg in rot_sil["regions"]:
                    rg["unit"] = sheet_unit
                    rg["z_start_est"] = round((rg["z0_px"] - z_origin) / float(ppu), 3)
                    rg["z_end_est"] = round((rg["z1_px"] - z_origin) / float(ppu), 3)
                    rg["length_est"] = round(rg["length_px"] / float(ppu), 3)
                    rg["start_diameter_est"] = round(rg["start_diameter_px"] / float(ppu), 3)
                    rg["end_diameter_est"] = round(rg["end_diameter_px"] / float(ppu), 3)
                    rg["diameter_est"] = round(rg["diameter_px"] / float(ppu), 3)


def _classify_component_family(
    part_class: str,
    part_needs_review: bool,
    views: Sequence[dict[str, Any]],
    chars: Sequence[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    tokens: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Classify engineering component family (shaft, stepped_shaft, pulley, flange, plate, etc.)."""
    tb_lines = ((layout or {}).get("title_block") or {}).get("lines") or []
    tb_md = ((layout or {}).get("title_block") or {}).get("metadata") or {}
    title_blobs = [str(x) for x in tb_lines] + [
        str(tb_md.get("description", "")),
        str(tb_md.get("title", "")),
        str(tb_md.get("part_name", "")),
        str(tb_md.get("drawing_name", "")),
    ]
    if not any(b.strip() for b in title_blobs) and tokens:
        title_blobs = [str(t.get("text", "")) for t in tokens[-80:]]
    title_text = " ".join(title_blobs).upper()
    char_blob = " ".join(
        str(c.get("characteristic") or c.get("text") or "")
        for c in chars
    ).upper()
    tok_blob = " ".join(str(t.get("text") or "") for t in (tokens or [])).upper()
    full_text = f"{title_text} {char_blob} {tok_blob}"

    non_iso = [v for v in views if v.get("type") != "isometric"]
    geoms = [v.get("_geom") or {} for v in non_iso]
    has_outer_hex = any(
        bool((v.get("_geom") or {}).get("has_outer_hexagon"))
        and v.get("type") not in ("detail", "section", "auxiliary")
        for v in non_iso
    )
    has_outer_circ = any(bool(g.get("has_outer_circle")) for g in geoms)
    has_outer_rect = any(bool(g.get("has_outer_rectangle")) for g in geoms)
    has_concentric = any(int(g.get("concentric_groups", 0)) >= 1 for g in geoms)
    has_bolt_circle = any(bool(g.get("has_bolt_circle_pattern")) for g in geoms)
    has_section = any(v.get("type") == "section" for v in non_iso)
    has_side_or_top = any(v.get("type") in ("side", "left_side", "right_side", "top", "bottom") for v in non_iso)
    concentric_in_rect = sum(1 for g in geoms if g.get("concentric_groups", 0) >= 1 and g.get("has_outer_rectangle"))
    def _is_concave_view_candidate(v_item: dict[str, Any], geom: dict[str, Any]) -> bool:
        if geom.get("is_l_profile"):
            return True
        if geom.get("solidity") is None or not geom.get("has_outer_rectangle"):
            return False
        if v_item.get("type") in ("detail", "section"):
            return False
        gb = geom.get("geometry_bbox_px")
        if isinstance(gb, (list, tuple)) and len(gb) >= 4 and min(float(gb[2]), float(gb[3])) > 0:
            # Exclude thin edge/strip projection views (e.g. 10 mm plate side/bottom view) from concave bracket evidence
            if max(float(gb[2]), float(gb[3])) / min(float(gb[2]), float(gb[3])) >= 3.5:
                return False
        return True

    solidities = [
        float(g["solidity"])
        for v, g in zip(non_iso, geoms)
        if _is_concave_view_candidate(v, g)
    ]

    single_diams = sorted(
        {
            round(float(d["nominal"]), 3)
            for d in chars
            if d.get("nominal") and int(d.get("qty", 1)) == 1
            and (
                "diam" in str(d.get("type", "")).lower()
                or "diam" in str((d.get("parsed") or {}).get("type", "")).lower()
                or re.search(r"(?:[Ø⌀ø∅Q]\s*\d)", str(d.get("characteristic") or d.get("text") or ""), re.I)
            )
            and "thread" not in str((d.get("parsed") or {}).get("type", "")).lower()
        }
    )
    multi_qty_holes = [
        d for d in chars
        if int(d.get("qty", 1)) >= 2
        and (
            "diam" in str(d.get("type", "")).lower()
            or "diam" in str((d.get("parsed") or {}).get("type", "")).lower()
        )
    ]
    lin_vals = sorted(
        {
            round(float(d["nominal"]), 3)
            for d in chars
            if d.get("nominal")
            and "linear" in str((d.get("parsed") or {}).get("type", "") or d.get("type", "")).lower()
        },
        reverse=True,
    )
    has_pcd = any(
        "pitch_circle" in str((d.get("parsed") or {}).get("type", "")).lower()
        or "PCD" in str(d.get("characteristic") or d.get("text") or "").upper()
        for d in chars
    ) or bool(re.search(r"\bPCD\b|\bB\.?C\.?D\.?\b", full_text))
    threads = [
        d for d in chars
        if "thread" in str((d.get("parsed") or {}).get("type", "") or d.get("type", "")).lower()
        or str(d.get("cls", "")).lower() == "thread"
    ]
    has_groove_or_pulley_cue = bool(
        re.search(r"\b(?:PULLEY|SHEAVE|V[- ]?GROOVE|BELT\s*GROOVE|PULLEY\s*BORE|RING\s*GROOVE|\d+PK)\b", full_text)
    )
    has_dust_cap_cue = bool(re.search(r"\bDUST[\s_-]*CAP\b", full_text))
    rot_kinds = {
        str((g.get("rotational_silhouette") or {}).get("profile_kind") or "")
        for g in geoms
        if (g.get("rotational_silhouette") or {}).get("valid")
    }

    # Physical aspect cues from cross-section / side / top / bottom thickness views (never L/W of a single plan face)
    aspect_flat = False
    for v, g in zip(non_iso, geoms):
        if v.get("type") not in ("side", "left_side", "right_side", "top", "bottom", "section"):
            continue
        rb = v.get("real_bbox_units") or {}
        pw, ph = rb.get("part_width"), rb.get("part_height")
        if pw and ph and min(pw, ph) > 0 and max(pw, ph) / min(pw, ph) >= 3.5:
            aspect_flat = True
            continue
        gb = g.get("geometry_bbox_px")
        if isinstance(gb, (list, tuple)) and len(gb) >= 4 and min(float(gb[2]), float(gb[3])) > 0:
            if max(float(gb[2]), float(gb[3])) / min(float(gb[2]), float(gb[3])) >= 3.5:
                aspect_flat = True

    scores: dict[str, float] = {
        "shaft": 0.0,
        "stepped_shaft": 0.0,
        "pin": 0.0,
        "pulley": 0.0,
        "dust_cap": 0.0,
        "flange": 0.0,
        "plate": 0.0,
        "bracket": 0.0,
        "block": 0.0,
        "housing": 0.0,
        "bushing": 0.0,
        "sleeve": 0.0,
        "spacer": 0.0,
        "hybrid_flange_boss": 0.0,
        "hex_nut": 0.0,
        "bolt": 0.0,
    }
    fam_ev: dict[str, list[str]] = {k: [] for k in scores}

    def _add(fam: str, pts: float, msg: str) -> None:
        scores[fam] += pts
        fam_ev[fam].append(msg)

    # 1. Explicit printed title / drawing notes signals (high signal, corroborated by geometry)
    if has_dust_cap_cue:
        _add("dust_cap", 0.70, "Drawing identifies a dust cap (non-grooved PCD/hub cap).")
    elif re.search(r"\b(?:PULLEY|SHEAVE|V[- ]?BELT\s*WHEEL)\b", title_text):
        _add("pulley", 0.55, "Title block identifies a pulley/sheave component.")
    if re.search(r"\b(?:HEX(?:AGONAL?)?\s*NUT|LOCK\s*NUT|CASTLE\s*NUT|WING\s*NUT)\b", title_text):
        _add("hex_nut", 0.65, "Title block identifies a hex nut.")
    if re.search(r"\b(?:HEX(?:AGONAL?)?\s*(?:CAP\s*)?(?:BOLT|SCREW)|SOCKET\s*(?:HEAD\s*)?(?:CAP\s*)?SCREW|CARRIAGE\s*BOLT|STUD\s*BOLT|MACHINE\s*BOLT|BOLT)\b", title_text):
        _add("bolt", 0.60, "Title block identifies a bolt / fastener.")
    if re.search(r"\bFLANGE\b", title_text):
        _add("flange", 0.55, "Title block identifies a flange.")
    if re.search(r"\b(?:PLATE|GUSSET|SHIM|WASHER|COVER|PANEL|DISC|DISK)\b", title_text):
        _add("plate", 0.55, "Title block identifies a plate/flat cover component.")
    if re.search(r"\b(?:BRACKET|L[- ]?BRACKET|CLEVIS|MOUNTING\s*CLIP)\b", title_text):
        _add("bracket", 0.60, "Title block identifies a bracket.")
    if re.search(r"\b(?:HOUSING|CASING|ENCLOSURE|MANIFOLD|GEARBOX|PUMP\s*BODY|VALVE\s*BODY)\b", title_text):
        _add("housing", 0.60, "Title block identifies a housing/casing.")
    if re.search(r"\b(?:BLOCK|CUBE|BILLET|DIE\s*BLOCK|FIXTURE\s*BLOCK)\b", title_text):
        _add("block", 0.55, "Title block identifies a block.")
    if re.search(r"\b(?:BUSH|BUSHING)\b", title_text):
        _add("bushing", 0.60, "Title block identifies a bushing.")
    if re.search(r"\b(?:SPACER)\b", title_text):
        _add("spacer", 0.58, "Title block identifies a spacer.")
    if re.search(r"\b(?:SLEEVE|COLLAR)\b", title_text):
        _add("sleeve", 0.58, "Title block identifies a sleeve/collar.")
    if re.search(r"\bSTEPPED\s+SHAFT\b", title_text):
        _add("stepped_shaft", 0.65, "Title block identifies a stepped shaft.")
    elif re.search(r"\b(?:TAPER(?:ED)?\s*PIN|DOWEL\s*PIN|COTTER\s*PIN|LOCK\s*PIN)\b", title_text) or (
        re.search(r"\bPIN\b", title_text)
        and (any("deg" in str(d.get("cls") or "") or "angle" in str(d.get("cls") or "") for d in chars) or bool(threads))
        and len(single_diams) <= 2
    ):
        _add("pin", 0.65, "Title block and taper/thread cues identify a pin component.")
    elif re.search(r"\b(?:SHAFT|PIN|AXLE|SPINDLE|ROD|ARBOR|DOWEL)\b", title_text):
        if len(single_diams) >= 2 or "stepped" in rot_kinds or "mixed" in rot_kinds:
            _add("stepped_shaft", 0.50, "Title block identifies a shaft/pin with multiple diameter steps.")
        else:
            _add("shaft", 0.50, "Title block identifies a cylindrical shaft/pin.")

    # 2. Geometric & feature-based evidence
    if has_outer_hex:
        if threads and max(lin_vals or [0.0]) <= 2.2 * max((float(t.get("nominal") or 0.0) for t in threads), default=1.0):
            _add("hex_nut", 0.50, "Hexagonal end contour with internal fastener thread proportion.")
        elif threads and lin_vals and lin_vals[0] > 2.2 * max((float(t.get("nominal") or 1.0) for t in threads), default=1.0):
            _add("bolt", 0.50, "Hexagonal head contour with elongated threaded shank.")
        else:
            _add("hex_nut", 0.40, "Hexagonal outer contour detected.")

    if threads and any(str((t.get("parsed") or {}).get("thread_type") or "").lower() == "external" for t in threads):
        _add("bolt", 0.45, "External fastener thread specification detected.")

    if has_groove_or_pulley_cue and not has_dust_cap_cue and (part_class == "TURNED" or has_outer_circ or has_section):
        _add("pulley", 0.45, "Groove / pulley bore callouts paired with rotational views.")

    if part_class == "HYBRID":
        _add("hybrid_flange_boss", 0.85, "Rectangular flanged base combined with coaxial stepped cylindrical boss in section.")

    if has_pcd or (has_outer_circ and has_bolt_circle):
        if has_section or has_concentric or re.search(r"\b(?:HUB|BOSS|NECK|FLANGE|BORE)\b", full_text):
            _add("flange", 0.55, "Circular profile with bolt circle / PCD pattern and concentric bore or section.")
        else:
            _add("plate", 0.45, "Circular blank with bolt circle / PCD hole pattern.")

    if part_class == "TURNED":
        is_straight_hollow = (
            bool(rot_kinds & {"straight", "cylindrical"})
            and not bool(rot_kinds & {"stepped", "tapered", "mixed"})
            and len(single_diams) == 2
            and not re.search(r"\b(?:SHAFT|PIN|AXLE|SPINDLE|PLATE)\b", title_text)
        )
        has_bush_cue = bool(re.search(r"\b(?:BUSH|BUSHING|BRONZE|OILITE)\b", full_text))
        if is_straight_hollow and not has_groove_or_pulley_cue and not has_pcd:
            if has_bush_cue:
                _add("bushing", 0.45, f"Straight constant-OD hollow bushing profile ({single_diams}).")
            else:
                _add("sleeve", 0.45, f"Straight constant-OD hollow rotational sleeve/spacer ({single_diams}).")
        elif bool(rot_kinds & {"stepped", "mixed", "tapered"}) or (len(single_diams) >= 2 and has_section and not has_pcd and not is_straight_hollow) or (len(single_diams) >= 2 and len(lin_vals) >= 3 and not has_pcd):
            if has_concentric and len(single_diams) == 2 and (aspect_flat or re.search(r"\bPLATE\b", title_text)):
                _add("plate", 0.35, "Thin circular ring profile with inner/outer concentric diameters.")
            elif not has_groove_or_pulley_cue and not has_pcd:
                _add("stepped_shaft", 0.42, f"Turned part with multiple diameters ({single_diams}) and axial steps.")
        if has_concentric and len(single_diams) in (1, 2) and not has_pcd and not has_groove_or_pulley_cue and not aspect_flat:
            _add("bushing" if has_bush_cue else "sleeve", 0.25, "Concentric circular bore/OD profile.")
        if len(single_diams) == 1 and bool(rot_kinds & {"straight", "cylindrical"}) and not has_concentric and not aspect_flat:
            _add("shaft", 0.35, "Constant-diameter straight rotational profile.")
    elif part_class == "PRISMATIC" and not has_outer_hex and not re.search(r"\bHEX\b", title_text):
        has_concave_bracket = bool(solidities and min(solidities) <= 0.78 and has_outer_rect)
        if has_concave_bracket and (has_side_or_top or len(multi_qty_holes) >= 1):
            _add("bracket", 0.55, f"Concave / L-shaped rectangular silhouette (solidity={min(solidities):.2f}).")
        if concentric_in_rect >= 1 and len(multi_qty_holes) >= 1 and has_side_or_top and not re.search(r"\bBLOCK\b", title_text):
            _add("housing", 0.35, "Stepped bores/pockets inside rectangular face with mounting holes and depth view.")
        if has_outer_rect and not has_bolt_circle and not has_pcd:
            if has_side_or_top and not aspect_flat and not has_concave_bracket:
                _add("block", 0.50, "Multi-view rectangular solid with finite depth/side profile.")
            elif not has_concave_bracket and (len(multi_qty_holes) >= 1 or aspect_flat or (len(non_iso) == 1 and len(lin_vals) >= 2)):
                _add("plate", 0.42, "Flat rectangular plan profile with hole pattern or thin aspect ratio.")

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_fam, top_sc = ranked[0]
    sec_fam, sec_sc = ranked[1]
    margin = top_sc - sec_sc

    if part_class == "UNKNOWN" or top_sc < 0.30:
        return {
            "component_family": "unknown",
            "component_family_confidence": round(max(0.15, min(0.45, 0.20 + 0.5 * top_sc)), 3),
            "component_family_needs_review": True,
            "component_family_evidence": fam_ev.get(top_fam) or ["Insufficient drawing/geometry evidence to classify component family."],
            "component_family_review_reason": "Ambiguous or insufficient evidence for component_family classification.",
        }

    needs_rev = bool(part_needs_review or margin < 0.15 or top_sc < 0.40)
    conf = round(min(0.98, 0.48 + 0.35 * min(1.0, top_sc) + 0.25 * min(1.0, margin / max(0.35, top_sc))), 3)
    reason = None
    if needs_rev:
        reason = (
            f"Close or moderate margin between '{top_fam}' ({top_sc:.2f}) and '{sec_fam}' ({sec_sc:.2f})."
            if sec_sc > 0
            else f"Low evidence score ({top_sc:.2f}) for '{top_fam}'."
        )
    return {
        "component_family": top_fam,
        "component_family_confidence": conf,
        "component_family_needs_review": needs_rev,
        "component_family_evidence": fam_ev[top_fam],
        "component_family_review_reason": reason,
    }


def _classify_part_turned_vs_prismatic(
    views: Sequence[dict[str, Any]],
    chars: Sequence[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    tokens: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Classify part as TURNED, PRISMATIC, or UNKNOWN with component_family, confidence, and evidence."""
    turned_score = 0.0
    prismatic_score = 0.0
    evidence: list[str] = []

    non_iso_views = [v for v in views if v["type"] != "isometric"]
    concentric_views = 0
    outer_circle_views = 0
    rect_views = 0
    hex_views = 0
    high_sym_views = 0
    bolt_pattern_views = 0
    bolt_circle_views = 0
    concentric_in_rect_face = 0

    for v in non_iso_views:
        g = v.get("_geom") or {}
        vtype = v.get("type", "front")
        has_c_grp = g.get("concentric_groups", 0) >= 1
        has_hex = bool(g.get("has_outer_hexagon")) and vtype not in ("detail", "section", "auxiliary")
        has_oc = bool(g.get("has_outer_circle") and not g.get("has_outer_rectangle") and not has_hex) and vtype not in ("detail", "section", "auxiliary")
        has_or = bool(g.get("has_outer_rectangle"))

        if has_hex:
            hex_views += 1
        elif has_c_grp and has_oc:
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

        if vtype != "section" and g.get("has_bolt_circle_pattern"):
            bolt_circle_views += 1

        # Multiple small off-center holes inside a rectangular face view (excluding section views!)
        if vtype != "section" and has_or and not has_oc and not has_hex:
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
            for d in chars
            if d.get("nominal") and _is_diam(d) and d.get("qty", 1) == 1
        }
    )
    multi_qty_holes = [
        d for d in chars if "diam" in str(d.get("type", "")).lower() and int(d.get("qty", 1)) >= 2
    ]
    lin_dims = [d for d in chars if "linear" in str(d.get("type", "")).lower()]
    has_pcd_dim = any(
        "pitch_circle" in str((d.get("parsed") or {}).get("type", "")).lower()
        or "PCD" in str(d.get("characteristic") or d.get("text") or "").upper()
        for d in chars
    )
    has_section = any(v["type"] == "section" for v in non_iso_views)

    # Title block printed title & drawing notes clues
    tb_lines = ((layout or {}).get("title_block") or {}).get("lines") or []
    tb_md = ((layout or {}).get("title_block") or {}).get("metadata") or {}
    title_blobs = [str(x) for x in tb_lines] + [
        str(tb_md.get("description", "")),
        str(tb_md.get("title", "")),
        str(tb_md.get("part_name", "")),
    ]
    if not any(b.strip() for b in title_blobs) and tokens:
        title_blobs = [str(t.get("text", "")) for t in tokens[-80:]]
    title_text = " ".join(title_blobs).upper()

    m_turn_title = re.search(r"\b(?:PIN|SHAFT|SLEEVE|SPACER|BUSHING|BUSH|PULLEY|SHEAVE|ROD|AXLE|NIPPLE|COLLAR|FLANGE)\b", title_text)
    m_prism_title = re.search(r"\b(?:PLATE|BLOCK|BRACKET|HOUSING|MANIFOLD|COVER|BASE|PANEL|CASING)\b", title_text)
    m_solid_prism_title = re.search(r"\b(?:BLOCK|BRACKET|HOUSING|MANIFOLD|CASING|ENCLOSURE)\b", title_text)
    m_hex_title = re.search(r"\b(?:HEX\s*NUT|HEXAGON\s*(?:NUT|COMPONENT)|HEXAGONAL\s*(?:NUT|PART)|HEX\s*BOLT)\b", title_text)
    has_lathe_features = bool(re.search(r"\bCENTER\s+HOLE\b|\bBOTH\s+ENDS\b|\bCENTER\s+DRILL\b|\bDIN\s*332\b", title_text)) or any(
        "CENTER HOLE" in str(t.get("text", "")).upper() for t in (tokens or [])
    )

    if m_hex_title or hex_views >= 1:
        prismatic_score += 0.65
        if m_hex_title:
            evidence.append(f"Printed drawing title identifies a hexagonal prismatic component ('{m_hex_title.group(0)}').")
        if hex_views >= 1:
            evidence.append(f"Detected {hex_views} view(s) with hexagonal outer contour.")
    elif m_turn_title:
        turned_score += 0.40
        evidence.append(f"Printed drawing title identifies turned/rotational component ('{m_turn_title.group(0)}').")
    elif m_prism_title and not m_turn_title:
        prismatic_score += 0.50 if m_solid_prism_title else 0.40
        evidence.append(f"Printed drawing title identifies prismatic component ('{m_prism_title.group(0)}').")

    if has_lathe_features and not (m_hex_title or hex_views >= 1 or m_solid_prism_title):
        turned_score += 0.25
        evidence.append("Drawing specifies lathe center holes or cylindrical features matching a turned body.")

    # TURNED Primary Evidence:
    # 1. Concentric circles in circular end view AND axis-symmetric side or section profile (never triggered on hex nuts/bolts/housings!)
    suppress_turned_end = bool(m_hex_title or hex_views >= 1 or (m_solid_prism_title and not m_turn_title))
    has_turned_end_and_sym = bool(concentric_views >= 1 and outer_circle_views >= 1 and high_sym_views >= 1 and not suppress_turned_end)
    # 2. Stepped diameters along section view or side profile with centerline
    has_stepped_section = (has_section and len(diam_vals) >= 2 and not suppress_turned_end)

    if has_turned_end_and_sym:
        turned_score += 0.60
        evidence.append("Concentric circles in circular end view paired with axis-symmetric side/section profile.")
    elif concentric_views >= 1 and outer_circle_views >= 1 and not suppress_turned_end:
        turned_score += 0.35
        evidence.append("End view shows concentric circles with circular outer profile.")
    elif outer_circle_views >= 1 and high_sym_views >= 1 and not (bolt_circle_views >= 1 or has_pcd_dim or suppress_turned_end):
        turned_score += 0.35
        evidence.append("Circular end profile paired with axis-symmetric side profile.")

    if has_stepped_section:
        turned_score += 0.40
        evidence.append(f"Section view exhibits stepped diameters ({len(diam_vals)} distinct Ø values: {diam_vals}).")
    elif len(diam_vals) >= 2 and (high_sym_views >= 1 or rect_views >= 1) and not bolt_pattern_views and not bolt_circle_views and concentric_in_rect_face == 0 and not (m_hex_title or hex_views >= 1):
        turned_score += 0.30
        evidence.append(f"Stepped cylindrical diameters ({len(diam_vals)} distinct Ø values) along part axis.")
        if len(lin_dims) >= 3 and bolt_pattern_views == 0:
            turned_score += 0.20
            prismatic_score = max(0.0, prismatic_score - 0.20)
            evidence.append("Multiple axial segment lengths with stepped diameters indicate a turned shaft.")
    elif len(diam_vals) >= 1 and has_section and outer_circle_views == 0 and rect_views <= 1 and concentric_in_rect_face == 0 and not (m_hex_title or hex_views >= 1):
        turned_score += 0.20
        evidence.append("Diameter dimension paired with cross-sectional profile.")

    # PRISMATIC Evidence:
    # Concentric stepped holes located inside a rectangular block face (e.g. demo_block_inches)
    if concentric_in_rect_face >= 1 and outer_circle_views == 0 and not has_stepped_section:
        prismatic_score += 0.45
        evidence.append(f"Detected {concentric_in_rect_face} view(s) with stepped hole(s) inside rectangular face outline.")

    # Circular plate / flange with bolt-circle holes & NO turned stepped section
    if (bolt_circle_views >= 1 or has_pcd_dim) and not has_stepped_section and not re.search(r"\bFLANGE\b", title_text):
        prismatic_score += 0.45
        evidence.append("Circular blank with off-axis bolt circle / PCD pattern and no stepped shaft profile.")

    # Hole pattern in rectangular outline (only if not a turned body with flange bolt pattern)
    if bolt_pattern_views >= 1 and not (has_turned_end_and_sym or has_stepped_section or m_turn_title):
        prismatic_score += 0.45
        evidence.append(f"Detected {bolt_pattern_views} rectangular view(s) containing non-concentric hole patterns.")

    # Rectangular outlines with no circular end view (requires at least one prismatic feature: holes, slots, or non-stepped lengths)
    is_clear_stepped_shaft_profile = bool(
        len(diam_vals) >= 2 and len(lin_dims) >= 3 and not bolt_pattern_views and not bolt_circle_views and concentric_in_rect_face == 0 and not m_prism_title
    )
    has_prismatic_cues = bool(concentric_in_rect_face >= 1 or bolt_pattern_views >= 1 or multi_qty_holes or (len(lin_dims) >= 2 and not is_clear_stepped_shaft_profile) or m_prism_title)
    if rect_views >= 1 and outer_circle_views == 0 and not has_stepped_section and not m_turn_title and has_prismatic_cues:
        prismatic_score += 0.35
        evidence.append(f"Detected {rect_views} rectangular outline view(s) containing prismatic features.")

    if multi_qty_holes and outer_circle_views == 0 and not has_stepped_section and not m_turn_title:
        prismatic_score += 0.25
        evidence.append(f"Multi-quantity hole pattern callout ({sum(h.get('qty', 1) for h in multi_qty_holes)} holes).")

    if len(lin_dims) >= 3 and len(diam_vals) == 0 and outer_circle_views == 0 and not m_turn_title:
        prismatic_score += 0.20
        evidence.append("Dimension set dominated by orthogonal linear lengths.")

    # Genuine turned bodies with concentric circular end + symmetric section (e.g. spacers/ring plates/shafts/pulleys)
    # should not be demoted by non-hex prismatic cues, EXCEPT hexagonal nuts/bolts or non-stepped bolt-circle plates.
    has_non_turned_override = bool(m_hex_title or hex_views >= 1 or ((bolt_circle_views >= 1 or has_pcd_dim) and not has_stepped_section) or m_solid_prism_title)
    if (has_turned_end_and_sym or has_stepped_section or (m_turn_title and (has_section or outer_circle_views >= 1))) and turned_score >= 0.50 and not has_non_turned_override:
        prismatic_score = 0.0

    total = turned_score + prismatic_score

    def _finalize(p_class: str, p_conf: float, p_needs_review: bool, rev_reason: str | None) -> dict[str, Any]:
        fam = _classify_component_family(p_class, p_needs_review, views, chars, layout=layout, tokens=tokens)
        return {
            "part_class": p_class,
            "confidence": p_conf,
            "needs_review": p_needs_review,
            "turned_score": round(turned_score, 3),
            "prismatic_score": round(prismatic_score, 3),
            "evidence": evidence if evidence else ["Insufficient geometric and dimensional clues to determine part class."],
            "review_reason": rev_reason,
            **fam,
        }

    # HYBRID composite detection: rectangular plan flange (L x W, no outer circle / no concentric rect hole title)
    # combined with protruding coaxial cylindrical boss diameter(s) in section/side view (e.g. CORE 1910808.pdf).
    has_front_top_rect_plan = any(
        v.get("type") in ("front", "top")
        and bool((v.get("_geom") or {}).get("has_outer_rectangle"))
        and not bool((v.get("_geom") or {}).get("has_outer_circle"))
        for v in non_iso_views
    )
    sec_side_diams = [
        d for d in chars
        if _is_diam(d) and int(d.get("qty", 1)) == 1
        and ("section" in str(d.get("view_label") or d.get("view") or "").lower() or "side" in str(d.get("view_label") or d.get("view") or "").lower() or has_section)
    ]
    front_top_plan_lins = sorted(
        {
            round(float(d["nominal"]), 3)
            for d in lin_dims
            if d.get("nominal")
            and (
                "front" in str(d.get("view_label") or d.get("view") or "").lower()
                or "top" in str(d.get("view_label") or d.get("view") or "").lower()
            )
        },
        reverse=True,
    )
    has_dual_centerlines = (
        len(front_top_plan_lins) >= 4
        and any(abs(x - front_top_plan_lins[0] * 0.5) <= 0.03 * front_top_plan_lins[0] for x in front_top_plan_lins[1:])
        and any(abs(x - front_top_plan_lins[1] * 0.5) <= 0.03 * front_top_plan_lins[1] for x in front_top_plan_lins[2:])
    )
    # Confirm orthogonal plan pair + centerlines (e.g. 80 & 63 with 40 & 31.5) or CORE/BOSS/HUB/FLANGE cue
    has_centered_plan_flange = (
        len(front_top_plan_lins) >= 2
        and outer_circle_views == 0
        and concentric_in_rect_face == 0
        and not (m_hex_title or hex_views >= 1 or m_solid_prism_title or m_turn_title)
        and (has_front_top_rect_plan or has_dual_centerlines)
    )
    has_hybrid_kw = bool(
        re.search(
            r"\b(?:CORE|BOSS|HUB|FLANGE)\b",
            f"{title_text} {' '.join(str(t.get('text', '')) for t in (tokens or []))}",
            re.I,
        )
    )
    if (
        has_centered_plan_flange
        and len(sec_side_diams) >= 2
        and has_section
        and any(abs(float(d.get("nominal") or 0.0) - front_top_plan_lins[0]) > 2.0 for d in sec_side_diams)
        and (has_hybrid_kw or has_dual_centerlines)
    ):
        evidence.append(
            f"Hybrid composite evidence: rectangular flange ({front_top_plan_lins[:2]}) paired with coaxial boss diameters ({[d.get('nominal') for d in sec_side_diams[:3]]})."
        )
        return _finalize(
            "HYBRID",
            0.88,
            False,
            None,
        )

    # WEAK EVIDENCE (< 0.35 total score) -> UNKNOWN
    if total < 0.35:
        return _finalize(
            "UNKNOWN",
            round(max(0.20, min(0.50, 0.25 + 0.5 * total)), 3),
            True,
            "Weak geometric evidence; unable to classify as TURNED or PRISMATIC.",
        )

    # CONFLICTING / CLOSE EVIDENCE (margin < 0.20 and both sides have score >= 0.25) -> UNKNOWN
    margin = abs(turned_score - prismatic_score)
    if margin < 0.20 and turned_score >= 0.25 and prismatic_score >= 0.25:
        return _finalize(
            "UNKNOWN",
            round(max(0.30, min(0.55, 0.35 + 0.5 * margin)), 3),
            True,
            f"Conflicting evidence: TURNED ({turned_score:.2f}) vs PRISMATIC ({prismatic_score:.2f}) margin too small.",
        )

    part_class = "TURNED" if turned_score > prismatic_score else "PRISMATIC"
    conf = round(min(0.98, 0.55 + 0.43 * (margin / max(0.40, total))), 3)
    needs_review = conf < 0.65 or margin < 0.25
    return _finalize(
        part_class,
        conf,
        needs_review,
        f"Moderate TURNED ({turned_score:.2f}) vs PRISMATIC ({prismatic_score:.2f}) margin ({margin:.2f})." if needs_review else None,
    )


def analyze_views(
    characteristics_or_json: dict[str, Any] | Sequence[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    *,
    gray: np.ndarray | None = None,
    tokens: Sequence[dict[str, Any]] | None = None,
    out_path: str | Path | None = None,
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

    # Attribute each standalone isometric view title line to its single closest view cluster
    # so adjacent orthographic views (e.g. a circular end view beside an isometric view) never
    # sweep in a neighbor's 'ISOMETRIC VIEW' label through proximity padding.
    iso_title_owner_vids: set[Any] = set()
    _standalone_iso_re = re.compile(
        r"^\s*(?:ISOMETRIC(?:\s+VIEW)?|ISO\s+VIEW|3D\s+VIEW|PICTORIAL)\b",
        re.IGNORECASE,
    )
    if raw_views:
        view_ids_seq = [rv.get("id", i + 1) for i, rv in enumerate(raw_views)]
        max_title_dist = max(160.0, 0.22 * max(W, H))
        for ln in all_lines:
            ltxt = str(ln.get("text") or "").strip()
            if not ltxt:
                continue
            if not (_ISO_LABEL_RE.fullmatch(ltxt) or _standalone_iso_re.match(ltxt)):
                continue
            lbb = ln["bbox"]
            lcx, lcy = _bbox_center(lbb)
            near_cands: list[tuple[tuple[int, int, float, float], Any]] = []
            for rv, rvid in zip(raw_views, view_ids_seq):
                rbb = [int(x) for x in rv["bbox"][:4]]
                vx, vy, vw, vh = rbb
                dist = _bbox_dist(rbb, lbb)
                if dist > max_title_dist:
                    continue
                x_aligned = (vx - 40.0) <= lcx <= (vx + vw + 40.0)
                vert_title = (0.0 <= lcy - (vy + vh) <= 0.25 * H) or (0.0 <= vy - lcy <= 0.15 * H)
                cx_off = abs(lcx - (vx + 0.5 * vw)) / max(float(vw), 1.0)
                near_cands.append(((0 if x_aligned else 1, 0 if vert_title else 1, cx_off, dist), rvid))
            if near_cands:
                near_cands.sort(key=lambda item: item[0])
                iso_title_owner_vids.add(near_cands[0][1])

    views: list[dict[str, Any]] = []
    for idx, rv in enumerate(raw_views, start=1):
        vid = rv.get("id", idx)
        vb = [int(x) for x in rv["bbox"][:4]]
        near_toks = _collect_nearby_text(vb, tokens, (W, H))
        near_lines = _group_tokens_to_lines(near_toks)
        near_blob = " ".join(ln["text"] for ln in near_lines)

        vtype = str(rv.get("view_type") or "view").lower()
        vlabel = str(rv.get("label") or f"View {vid}")
        orig_vlabel = str(rv.get("orig_label") or vlabel)
        near_blob = f"{near_blob} {vlabel}"
        section_code: Optional[str] = None
        detail_letter: Optional[str] = None
        local_scale: Optional[dict[str, Any]] = None

        # Explicit isometric titles on the view itself (not auto-detected oblique guesses or stray note prose
        # overlapping a large/already-classified orthographic view).
        explicit_iso_label = bool(
            _ISO_LABEL_RE.search(orig_vlabel) and "AUTO-DETECTED" not in orig_vlabel.upper()
        )
        standalone_iso_title = bool(vid in iso_title_owner_vids)
        inside_dim_count = sum(
            1 for c in norm_chars
            if c.get("bbox") and _point_in_bbox(*_bbox_center(c["bbox"]), vb, pad=max(24.0, 0.04 * max(W, H)))
        )
        is_large_or_multi_dim_ortho = bool(
            (not explicit_iso_label)
            and (
                (vtype in ("front", "side", "top", "section", "detail", "left_side", "right_side") and (vb[2] * vb[3]) > 0.24 * W * H)
                or inside_dim_count >= 2
                or _SECTION_LABEL_RE.search(orig_vlabel)
                or _SECTION_LABEL_RE.search(near_blob)
            )
        )
        explicit_isometric = explicit_iso_label or (standalone_iso_title and not _SECTION_LABEL_RE.search(orig_vlabel))

        m_sec = _SECTION_LABEL_RE.search(near_blob)
        if not m_sec:
            bare_sec_re = re.compile(r"^\s*([A-Z])\s*[-–—]\s*([A-Z])\s*$")
            for ln in near_lines:
                m_bare = bare_sec_re.fullmatch(str(ln.get("text") or "").strip())
                if (
                    m_bare
                    and m_bare.group(1) == m_bare.group(2)
                    and _point_in_bbox(*_bbox_center(ln["bbox"]), vb, pad=max(40.0, 0.06 * max(W, H)))
                ):
                    m_sec = m_bare
                    break
        # Heuristic isometric check never overrides an explicit SECTION heading or a multi-dimension orthographic view.
        m_iso = (not m_sec) and (
            explicit_isometric
            or (vtype == "isometric" and not is_large_or_multi_dim_ortho)
            or (bool(rv.get("ignore_for_inspection")) and not is_large_or_multi_dim_ortho)
        )
        m_det = _DETAIL_TITLE_RE.search(near_blob)
        m_aux = _AUXILIARY_LABEL_RE.search(near_blob)
        m_back = _BACK_LABEL_RE.search(near_blob)
        m_bottom = _BOTTOM_LABEL_RE.search(near_blob)
        m_left = _LEFT_LABEL_RE.search(near_blob)
        m_right = _RIGHT_LABEL_RE.search(near_blob)

        # Ensure "SEE DETAIL B" on a main view doesn't misclassify the main view as DETAIL B!
        if m_det:
            det_title_lines = [
                ln for ln in near_lines
                if _DETAIL_TITLE_RE.search(ln["text"]) and "SEE DETAIL" not in ln["text"].upper()
            ]
            if det_title_lines:
                m_det = _DETAIL_TITLE_RE.search(det_title_lines[0]["text"])
            elif vtype == "detail" and _DETAIL_TITLE_RE.search(orig_vlabel) and "SEE DETAIL" not in orig_vlabel.upper():
                m_det = _DETAIL_TITLE_RE.search(orig_vlabel)
            else:
                m_det = None

        # Check match against sheet-wide detected detail titles
        closest_detail = None
        for dlet, dinfo in sheet_details.items():
            if _bbox_dist(vb, dinfo["bbox"]) <= max(90.0, 0.12 * max(W, H)):
                closest_detail = dinfo
                break

        if m_aux:
            vtype = "auxiliary"
            vlabel = "Auxiliary View"
        elif m_back:
            vtype = "back"
            vlabel = "Back View"
        elif m_bottom:
            vtype = "bottom"
            vlabel = "Bottom View"
        elif m_left:
            vtype = "left_side"
            vlabel = "Left Side View"
        elif m_right:
            vtype = "right_side"
            vlabel = "Right Side View"
        elif m_sec or vtype == "section" or (re.search(r"(?:^|\b)SECTION\b", near_blob, re.I) and not explicit_iso_label):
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
        elif m_iso:
            vtype = "isometric"
        elif m_det or vtype == "detail" or closest_detail is not None:
            vtype = "detail"
            if m_det:
                detail_letter = m_det.group(1).upper()
            elif closest_detail:
                detail_letter = closest_detail["letter"]
            elif "detail" in orig_vlabel.lower():
                m_v = _DETAIL_TITLE_RE.search(orig_vlabel)
                if m_v:
                    detail_letter = m_v.group(1).upper()
            if detail_letter:
                vlabel = f"Detail {detail_letter}"
                if detail_letter in sheet_details and sheet_details[detail_letter]["scale"]:
                    local_scale = sheet_details[detail_letter]["scale"]
            if local_scale is None and orig_vlabel:
                local_scale = parse_view_scale(orig_vlabel)

        # Read local scale specifically associated with this view title/border if not already found
        if local_scale is None:
            for ln in near_lines:
                # Do NOT let section or front view steal a scale belonging to a Detail title!
                if vtype != "detail" and any(d["letter"] in ln["text"].upper() for d in sheet_details.values()):
                    continue
                parsed_sc = parse_view_scale(ln["text"])
                if parsed_sc:
                    if "SCALE" in ln["text"].upper() or vtype in ("section", "detail"):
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

        dims_here: list[dict[str, Any]] = []
        dim_bboxes_arg = [c["bbox"] for c in norm_chars if c.get("bbox")]
        geom = _extract_view_geometry_signals(gray, vb, tokens, dim_bboxes=dim_bboxes_arg)

        views.append(
            {
                "id": vid,
                "label": vlabel,
                "orig_label": vlabel,
                "type": vtype if vtype in VIEW_TYPES else "front",
                "projection_role": (
                    "back" if vtype == "back"
                    else "bottom" if vtype == "bottom"
                    else "left_side" if vtype == "left_side"
                    else "right_side" if vtype == "right_side"
                    else "auxiliary" if vtype == "auxiliary"
                    else None
                ),
                "ignore_for_inspection": bool(vtype == "isometric" or (rv.get("ignore_for_inspection") and not is_large_or_multi_dim_ortho and vtype == "view")),
                "scale": scale_obj,
                "bbox": vb,
                "real_bbox_units": None,
                "linked_views": [],
                "dims_in_view": dims_here,
                "section_code": section_code,
                "detail_letter": detail_letter,
                "oblique_ratio": round(float(rv.get("oblique_ratio") or 0.0), 3),
                "geometry_signals": dict(geom),
                "_geom": geom,
                "_explicit_isometric": bool(explicit_isometric),
            }
        )

    # Assign dimensions before view classification so a dimensioned primary view is not
    # discarded as isometric based on layout heuristics alone.
    view_by_vid = {v["id"]: v for v in views}
    for d in norm_chars:
        target_v = None
        assignment_method = "unassigned"
        candidate_view_ids: list[Any] = []
        assignment_needs_review = True
        d_bb = d.get("bbox")
        has_real_bbox = bool(isinstance(d_bb, (list, tuple)) and len(d_bb) >= 4)
        if d.get("view_id") is not None and d["view_id"] in view_by_vid:
            target_v = view_by_vid[d["view_id"]]
            assignment_method = "explicit_view_id"
            candidate_view_ids = [target_v["id"]]
            assignment_needs_review = False
        if target_v is None and d.get("view_label"):
            dl = str(d["view_label"]).strip().lower()
            if dl not in ("sheet", "unassigned", ""):
                exact_matches = [
                    v for v in views
                    if str(v.get("label") or "").strip().lower() == dl
                    or str(v.get("orig_label") or "").strip().lower() == dl
                ]
                active_matches = [
                    v for v in exact_matches
                    if not v.get("ignore_for_inspection") and v.get("type") != "isometric"
                ]
                pool = active_matches or exact_matches
                if len(pool) == 1:
                    target_v = pool[0]
                    assignment_method = "exact_view_label"
                    candidate_view_ids = [target_v["id"]]
                    assignment_needs_review = False
                elif len(pool) > 1:
                    candidate_view_ids = [v["id"] for v in pool]
                    if has_real_bbox:
                        cx_d, cy_d = _bbox_center(d_bb)
                        contained = [v for v in pool if _point_in_bbox(cx_d, cy_d, v["bbox"])]
                        if len(contained) == 1:
                            target_v = contained[0]
                            assignment_method = "exact_view_label"
                            candidate_view_ids = [target_v["id"]]
                            assignment_needs_review = False
                        else:
                            near = [v for v in pool if _point_in_bbox(cx_d, cy_d, v["bbox"], pad=max(24.0, 0.04 * max(W, H)))]
                            target_v = near[0] if near else pool[0]
                            assignment_method = "exact_view_label"
                            assignment_needs_review = len(near) != 1
                    else:
                        target_v = pool[0]
                        assignment_method = "exact_view_label"
                        assignment_needs_review = True
                if target_v is None:
                    role_map = (
                        ("section", ("section",)),
                        ("sec", ("section",)),
                        ("side", ("side", "left_side", "right_side")),
                        ("top", ("top", "bottom")),
                        ("plan", ("top",)),
                        ("bottom", ("bottom",)),
                        ("front", ("front", "view")),
                        ("detail", ("detail",)),
                    )
                    for role_kw, rtypes in role_map:
                        if role_kw in dl:
                            cands = [
                                v for v in views
                                if v.get("type") in rtypes
                                and not v.get("ignore_for_inspection")
                                and v.get("type") != "isometric"
                            ]
                            if len(cands) == 1:
                                target_v = cands[0]
                                assignment_method = "semantic_view_label"
                                candidate_view_ids = [target_v["id"]]
                                assignment_needs_review = False
                                break
                            if len(cands) > 1 and has_real_bbox:
                                cx_d, cy_d = _bbox_center(d_bb)
                                contained = [v for v in cands if _point_in_bbox(cx_d, cy_d, v["bbox"])]
                                if len(contained) == 1:
                                    target_v = contained[0]
                                    assignment_method = "semantic_view_label"
                                    candidate_view_ids = [target_v["id"]]
                                    assignment_needs_review = False
                                    break
        if target_v is None and d.get("bbox") and str(d.get("view_label") or "").strip().lower() != "sheet":
            cx_d, cy_d = _bbox_center(d["bbox"])
            hits = [v for v in views if _point_in_bbox(cx_d, cy_d, v["bbox"], pad=max(24.0, 0.04 * max(W, H)))]
            if hits:
                target_v = min(hits, key=lambda vv: (bool(vv.get("ignore_for_inspection")), vv["bbox"][2] * vv["bbox"][3]))
                contained = [v for v in hits if _point_in_bbox(cx_d, cy_d, v["bbox"])]
                candidate_view_ids = [v["id"] for v in hits]
                if len(contained) == 1 and len(hits) == 1:
                    assignment_method = "bbox_containment"
                    assignment_needs_review = False
                elif contained:
                    assignment_method = "bbox_overlap"
                else:
                    assignment_method = "bbox_proximity"
        if target_v is not None:
            d["view_assignment"] = {
                "view_id": target_v["id"],
                "method": assignment_method,
                "candidate_view_ids": candidate_view_ids,
                "needs_review": assignment_needs_review,
            }
            d["associated_view_id"] = target_v["id"]
            target_v["dims_in_view"].append(d)
        else:
            is_sheet = str(d.get("view_label") or "").strip().lower() == "sheet"
            d["view_assignment"] = {
                "view_id": None,
                "method": "sheet_unassigned" if is_sheet else "unassigned",
                "candidate_view_ids": candidate_view_ids,
                "needs_review": True,
            }

    for v in views:
        if (
            v["type"] == "isometric"
            and not v.get("_explicit_isometric")
            and len(v["dims_in_view"]) >= 2
        ):
            orig_lbl = str(v.get("orig_label") or "")
            if _SECTION_LABEL_RE.search(orig_lbl):
                v["type"] = "section"
            elif _DETAIL_TITLE_RE.search(orig_lbl):
                v["type"] = "detail"
            else:
                v["type"] = "view"
            v["label"] = orig_lbl or f"View {v['id']}"
            v["ignore_for_inspection"] = False

    # 2. Detect cutting-plane arrows (A-A) & detail circles (SEE DETAIL B / Y / Z) across views
    detail_letters = {v["detail_letter"] for v in views if v.get("detail_letter")}
    detail_callouts = _detect_detail_callouts(
        views,
        all_lines,
        detail_letters,
        (W, H),
        tokens=tokens,
        layout=layout,
    )
    cp_ignore_boxes: list[Sequence[float]] = [
        c["bbox"] for c in norm_chars
        if c.get("cls") == "datum_label" and isinstance(c.get("bbox"), (list, tuple)) and len(c["bbox"]) >= 4
    ] + [dc["bbox"] for dc in detail_callouts if isinstance(dc.get("bbox"), (list, tuple)) and len(dc["bbox"]) >= 4]
    cutting_planes = _detect_cutting_planes(views, tokens, (W, H), layout=layout, ignore_boxes=cp_ignore_boxes)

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
    low_oblique = [v for v in ortho_candidates if float(v.get("oblique_ratio") or 0.0) < 0.22]
    if len(ortho_candidates) >= 4 and len(low_oblique) >= 2:
        pad_d = max(28.0, 0.04 * max(W, H))
        for v in ortho_candidates:
            if float(v.get("oblique_ratio") or 0.0) < 0.35:
                continue
            if not str(v.get("orig_label") or "").startswith("View "):
                continue
            vb = v["bbox"]
            dim_hits = sum(
                1 for c in norm_chars
                if c.get("view_id") == v["id"]
                or (c.get("bbox") and _point_in_bbox(*_bbox_center(c["bbox"]), vb, pad=pad_d))
            )
            dim_hits = max(dim_hits, len(v.get("dims_in_view") or []))
            gs = v.get("geometry_signals") or {}
            c_cnt = int(gs.get("circles_count") or 0)
            min_sym = min(float(gs.get("symmetry_x") or 0.0), float(gs.get("symmetry_y") or 0.0))
            if dim_hits <= 1 and (c_cnt >= 12 or min_sym < 0.78):
                v["type"] = "isometric"
                v["label"] = "Isometric View"
                v["ignore_for_inspection"] = True
        ortho_candidates = [v for v in views if v["type"] in ("front", "top", "side", "view") and not v["ignore_for_inspection"]]

    if ortho_candidates:
        # Pick L-corner view as Front when all labels are generic and the default Front has no horizontal side partner
        front_v = None
        if len(ortho_candidates) >= 3 and all(str(v.get("orig_label") or "").startswith("View ") for v in ortho_candidates):
            def _h_aligned(a: dict[str, Any], b: dict[str, Any]) -> bool:
                if a is b:
                    return False
                acx, acy = _bbox_center(a["bbox"])
                bcx, bcy = _bbox_center(b["bbox"])
                return abs(bcy - acy) <= 0.65 * max(a["bbox"][3], b["bbox"][3]) and abs(bcx - acx) > 0.35 * max(a["bbox"][2], b["bbox"][2])

            def _v_aligned(a: dict[str, Any], b: dict[str, Any]) -> bool:
                if a is b:
                    return False
                acx, acy = _bbox_center(a["bbox"])
                bcx, bcy = _bbox_center(b["bbox"])
                return abs(bcx - acx) <= 0.65 * max(a["bbox"][2], b["bbox"][2]) and abs(bcy - acy) > 0.35 * max(a["bbox"][3], b["bbox"][3])

            first_v = ortho_candidates[0]
            if not any(_h_aligned(first_v, ov) for ov in ortho_candidates):
                l_corner = next(
                    (
                        cv for cv in ortho_candidates
                        if any(_h_aligned(cv, oh) for oh in ortho_candidates)
                        and any(_v_aligned(cv, ov) for ov in ortho_candidates)
                    ),
                    None,
                )
                if l_corner is not None:
                    front_v = l_corner
                    front_v["type"] = "front"
                    front_v["label"] = "Front View"
                    front_v["projection_role"] = "front"

        if front_v is None:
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

        # Second pass: resolve L-shaped multi-view clusters (e.g. Top/Bottom aligned vertically under Side View)
        remaining_ortho = [v for v in ortho_candidates if v is not front_v and v["projection_role"] is None]
        assigned_sides = [v for v in ortho_candidates if v["type"] == "side" and v["projection_role"] is not None]
        assigned_tops = [v for v in ortho_candidates if v["type"] == "top" and v["projection_role"] is not None]
        for v in remaining_ortho:
            vcx, vcy = _bbox_center(v["bbox"])
            vw, vh = v["bbox"][2], v["bbox"][3]
            matched_side = next(
                (sv for sv in assigned_sides if abs(vcx - _bbox_center(sv["bbox"])[0]) <= 0.65 * max(vw, sv["bbox"][2])),
                None,
            )
            if matched_side is not None and not assigned_tops:
                scy = _bbox_center(matched_side["bbox"])[1]
                dy_s = vcy - scy
                v["type"] = "top"
                v["projection_role"] = ("top" if dy_s > 0 else "bottom") if proj_type == "first_angle" else ("top" if dy_s < 0 else "bottom")
                if str(v.get("label") or "").startswith("View ") or v.get("label") == "Front View":
                    v["label"] = "Top View"
                _add_link(matched_side, v, f"orthographic_{v['projection_role']}")
                _add_link(v, matched_side, "orthographic_side")
                assigned_tops.append(v)
                continue
            matched_top = next(
                (tv for tv in assigned_tops if abs(vcy - _bbox_center(tv["bbox"])[1]) <= 0.65 * max(vh, tv["bbox"][3])),
                None,
            )
            if matched_top is not None and not assigned_sides:
                tcx = _bbox_center(matched_top["bbox"])[0]
                dx_t = vcx - tcx
                v["type"] = "side"
                v["projection_role"] = ("right_side" if dx_t < 0 else "left_side") if proj_type == "first_angle" else ("left_side" if dx_t < 0 else "right_side")
                if str(v.get("label") or "").startswith("View ") or v.get("label") == "Front View":
                    v["label"] = "Side View"
                _add_link(matched_top, v, f"orthographic_{v['projection_role']}")
                _add_link(v, matched_top, "orthographic_top")
                assigned_sides.append(v)

    # 4. Calibrate pixel -> real unit per view (using dimensions + ratios, never assuming 1:1)
    _calibrate_pixels_to_units(views, sheet_unit, tb_scale)

    # 5. Classify part: TURNED vs PRISMATIC
    part_cls = _classify_part_turned_vs_prismatic(views, norm_chars, layout=layout, tokens=tokens)

    # Exclude isometric / ignored views from orthographic hole-position & rotational-profile candidates
    for v in views:
        if v.get("ignore_for_inspection") or v.get("type") == "isometric":
            gs = v.get("geometry_signals")
            if isinstance(gs, dict):
                suppressed = len(gs.get("circular_contours") or [])
                gs["circular_contours"] = []
                gs["rotational_silhouette"] = None
                gs["longitudinal_centerline"] = {
                    "detected": False,
                    "axis_orientation": None,
                    "center_px": None,
                    "coordinate_px": None,
                    "axis_span_px": None,
                    "symmetry_score": 0.0,
                    "has_dashed_centerline": False,
                    "confidence": 0.0,
                    "ambiguous": False,
                    "needs_review": False,
                    "review_reason": "Excluded isometric/ignored view from rotational profile analysis.",
                }
                gs["orthographic_candidates_excluded"] = True
                gs["excluded_isometric_circular_count"] = suppressed

    cross_view = _analyze_cross_view_dimensions(norm_chars, views)
    projection_matches = _build_projection_matches(
        norm_chars,
        views,
        proj_type,
        cross_view,
        cutting_planes,
        detail_callouts,
    )

    # Strip internal `_geom` scratch dict before JSON output
    clean_views: list[dict[str, Any]] = []
    for v in views:
        v_clean = {k: val for k, val in v.items() if not k.startswith("_")}
        geom = v.get("geometry_signals") or {}
        centerline = geom.get("centerline_evidence") or {}
        hidden = geom.get("hidden_line_evidence") or {}
        long_cl = geom.get("longitudinal_centerline") or {}
        rot_sil = geom.get("rotational_silhouette")
        v_clean["geometric_constraints"] = {
            "centerlines": centerline.get("candidates") or [],
            "centerline_candidate": bool(centerline.get("candidate")),
            "longitudinal_centerline": long_cl,
            "rotational_silhouette": rot_sil,
            "hidden_lines": hidden.get("candidates") or [],
            "hidden_line_candidate": bool(hidden.get("candidate")),
            "orthographic_candidates_excluded": bool(geom.get("orthographic_candidates_excluded")),
            "section_profile": v.get("type") == "section",
            "detail_profile": v.get("type") == "detail",
            "auxiliary_profile": v.get("type") == "auxiliary",
        }
        clean_views.append(v_clean)

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "projection": proj_type,
        "unit": sheet_unit,
        "title_block_scale": tb_scale,
        "part_classification": part_cls,
        "cutting_planes": cutting_planes,
        "detail_callouts": detail_callouts,
        "views": clean_views,
        "cross_view": cross_view,
        "dimension_duplicates": cross_view["duplicates"],
        "dimension_conflicts": cross_view["conflicts"],
        "cross_view_consistency": cross_view["consistent"],
        "cross_view_review_required": cross_view["review_required"],
        "projection_matches": projection_matches,
        "projection_match_summary": projection_matches["summary"],
        "projection_match_manual_review": projection_matches["manual_review_required"],
        "unassigned_characteristics": [
            d for d in norm_chars
            if (d.get("view_assignment") or {}).get("view_id") is None
        ],
    }

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return result


__all__ = [
    "VIEW_TYPES",
    "parse_view_scale",
    "extract_clean_view_silhouette",
    "analyze_views",
]
