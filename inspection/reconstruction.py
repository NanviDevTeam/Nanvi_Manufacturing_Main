"""Deterministic feature-tree layer for drawing-to-CAD reconstruction.

The drawing recognizer deliberately remains probabilistic; this module is the
small boundary between recognition and CAD.  It gives every feature a stable
identity, records where it came from, exposes uncertainty as structured
questions, and applies edits without changing operation order.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable


_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "base_block": ("length", "width", "thickness"),
    "outer_cylinder": ("diameter", "length"),
    "spur_gear": ("module", "teeth", "thickness"),
    "through_hole": ("diameter",),
    "hole": ("diameter", "position"),
    "hole_pattern": ("diameter",),
    "tapped_hole": ("major_diameter", "pitch"),
    "external_thread": ("major_diameter", "pitch", "length"),
    "keyway": ("width", "depth"),
    "groove": ("width", "depth"),
    "taper": ("start_diameter", "end_diameter", "length"),
    "hex_socket": ("across_flats", "depth"),
    "wrench_flats": ("across_flats", "depth"),
    "cross_hole": ("diameter",),
    "boss": ("diameter", "height"),
    "extrude_circle": ("radius", "height"),
    "extrude_rect": ("length", "width", "height"),
    "extrude_polygon": ("profile_points", "height"),
    "rib": ("height",),
    "step_add": ("length", "width", "height"),
    "counterbore": ("diameter", "depth"),
    "groove_pattern": ("count", "pitch", "depth", "angle", "axial_start"),
    "countersink": ("diameter", "outer_diameter", "angle", "position"),
    "slot": ("length", "width", "position"),
    "pocket": ("width", "length", "depth", "position"),
    "cut_polygon": ("profile_points", "depth"),
    "pocket_polygon": ("profile_points", "depth"),
}

_PHASES = {
    "base": {"base_block", "outer_cylinder", "revolve_profile", "base_polygon", "spur_gear"},
    "additions": {"boss", "rib", "step_add", "extrude_circle", "extrude_rect", "extrude_polygon"},
    "cuts": {
        "hole",
        "through_hole",
        "hole_pattern",
        "tapped_hole",
        "external_thread",
        "keyway",
        "counterbore",
        "countersink",
        "slot",
        "pocket",
        "cut_polygon",
        "pocket_polygon",
        "step",
        "taper",
        "groove",
        "groove_pattern",
        "hex_socket",
        "wrench_flats",
        "cross_hole",
        "revolve_cut",
    },
    "edge_ops": {"chamfer", "fillet"},
}


def _phase(feature: dict[str, Any]) -> str:
    kind = str(feature.get("type") or feature.get("op") or "").lower()
    for phase, kinds in _PHASES.items():
        if kind in kinds:
            return phase
    return "cuts"


def _missing(feature: dict[str, Any]) -> list[str]:
    feature_type = str(feature.get("type") or "")
    required = _REQUIRED_FIELDS.get(feature_type, ())
    missing = [key for key in required if feature.get(key) in (None, "", [])]
    if feature_type != "hole_pattern" or missing:
        return missing
    if feature.get("positions"):
        return []

    pattern_type = str(feature.get("pattern_type") or "").strip().lower().replace("-", "_")
    if pattern_type in {"pcd", "bolt_circle", "circular"}:
        if not any(feature.get(key) is not None for key in ("hole_count", "n_bolts", "pattern_count", "qty")):
            missing.append("hole_count")
        if feature.get("pcd_diameter") is None and feature.get("bolt_circle_r") is None:
            missing.append("pcd_diameter")
    elif pattern_type in {"corner", "corners"}:
        missing.extend(key for key in ("spacing_x", "spacing_y") if feature.get(key) is None)
    elif pattern_type == "grid":
        if not any(feature.get(key) is not None for key in ("nx", "columns")):
            missing.append("nx")
        if not any(feature.get(key) is not None for key in ("ny", "rows")):
            missing.append("ny")
        missing.extend(key for key in ("spacing_x", "spacing_y") if feature.get(key) is None)
    elif pattern_type == "staggered":
        if not any(feature.get(key) is not None for key in ("nx", "holes_per_row")):
            missing.append("nx")
        missing.extend(key for key in ("spacing_x", "spacing_y") if feature.get(key) is None)
    elif pattern_type in {"linear", "row", "line"}:
        if not any(feature.get(key) is not None for key in ("hole_count", "count", "nx", "qty")):
            missing.append("hole_count")
        if not any(feature.get(key) is not None for key in ("pitch", "spacing", "spacing_x")):
            missing.append("pitch")
    elif pattern_type == "arc":
        if not any(feature.get(key) is not None for key in ("hole_count", "n_bolts", "pattern_count", "qty")):
            missing.append("hole_count")
        if feature.get("pcd_diameter") is None and feature.get("bolt_circle_r") is None:
            missing.append("pcd_diameter")
        if feature.get("span_angle") is None and feature.get("arc_angle") is None:
            missing.append("span_angle")
    else:
        missing.append("positions")
    return missing


def build_feature_tree(feature_spec: dict[str, Any] | Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return a JSON-safe, stable feature tree from the existing flat spec."""
    if isinstance(feature_spec, dict):
        source = feature_spec
        raw_features = source.get("features") or []
    else:
        source = {}
        raw_features = list(feature_spec)

    features: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_features):
        feature = copy.deepcopy(raw)
        feature.setdefault("id", f"feature_{index + 1:03d}")
        feature.setdefault("confidence", 1.0)
        feature.setdefault("supporting_dims", [feature.get("source_dim_id")] if feature.get("source_dim_id") else [])
        feature.setdefault("supporting_views", [feature.get("source_view_id")] if feature.get("source_view_id") else [])
        feature["missing_fields"] = _missing(feature)
        feature["phase"] = _phase(feature)
        feature["_source_order"] = index
        features.append(feature)

    # Stable construction order is part of the model contract.  Recognition
    # may emit features in view order, but CAD must always build base → adds →
    # cuts → edge finishing.  The original index breaks ties deterministically.
    phase_rank = {"base": 0, "additions": 1, "cuts": 2, "edge_ops": 3}
    features.sort(key=lambda f: (phase_rank.get(str(f.get("phase")), 2), int(f.get("_source_order", 0))))
    for feature in features:
        feature.pop("_source_order", None)

    return {
        "schema_version": "reconstruction-tree-v1",
        "part_class": str(source.get("part_class") or "PRISMATIC").upper(),
        "unit": str(source.get("unit") or "mm"),
        "features": features,
        "operation_order": [f["id"] for f in features],
        "source": {
            "classification": copy.deepcopy(source.get("part_classification") or {}),
            "value_mode": source.get("value_mode", "nominal"),
        },
    }


def tree_to_feature_spec(tree: dict[str, Any]) -> dict[str, Any]:
    """Convert a tree back to the builder's backwards-compatible input shape."""
    return {
        "schema_version": "1.0",
        "part_class": str(tree.get("part_class") or "PRISMATIC").upper(),
        "unit": tree.get("unit") or "mm",
        "features": [
            {k: copy.deepcopy(v) for k, v in f.items() if k != "missing_fields"}
            for f in tree.get("features") or []
        ],
        "build_warnings": [],
        "value_mode": (tree.get("source") or {}).get("value_mode", "nominal"),
    }


def build_review_questions(tree: dict[str, Any]) -> list[dict[str, Any]]:
    """Create deterministic structured questions for uncertain CAD inputs."""
    questions: list[dict[str, Any]] = []
    for index, feature in enumerate(tree.get("features") or []):
        fid = str(feature.get("id") or f"feature_{index + 1:03d}")
        missing = list(feature.get("missing_fields") or _missing(feature))
        confidence = float(feature.get("confidence", 1.0) or 0.0)
        reason = feature.get("uncertainty_reason") or ("missing dimension" if missing else "low confidence")
        if not missing and confidence >= 0.80:
            continue
        fields = []
        for key in missing or ["confidence_check"]:
            fields.append({
                "key": key,
                "label": key.replace("_", " ").title(),
                "kind": "point2d" if key == "position" else "number",
                "unit": tree.get("unit", "mm") if key != "confidence_check" else None,
                "value": feature.get(key),
            })
        questions.append({
            "id": f"feature:{fid}",
            "step": "features",
            "feature_ref": fid,
            "prompt": f"Confirm the {feature.get('type', 'feature').replace('_', ' ')} dimensions.",
            "reason": reason,
            "fields": fields,
            "required": True,
        })
    return questions


def apply_feature_answers(tree: dict[str, Any], answers: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Apply structured edits by feature id and return a new tree."""
    updated = copy.deepcopy(tree)
    by_id = {str(f.get("id")): f for f in updated.get("features") or []}
    for answer in answers:
        feature = by_id.get(str(answer.get("feature_ref") or answer.get("id") or ""))
        if feature is None:
            continue
        action = str(answer.get("action") or "edit").lower()
        if action == "delete":
            updated["features"] = [f for f in updated["features"] if f is not feature]
            continue
        for key, value in (answer.get("values") or {}).items():
            if key not in {"id", "type", "confidence", "supporting_dims", "supporting_views"}:
                feature[key] = value
        feature["missing_fields"] = _missing(feature)
        feature["confidence"] = max(float(feature.get("confidence", 0.0) or 0.0), 0.95)
    updated["operation_order"] = [f.get("id") for f in updated.get("features") or []]
    return updated


__all__ = ["apply_feature_answers", "build_feature_tree", "build_review_questions", "tree_to_feature_spec"]
