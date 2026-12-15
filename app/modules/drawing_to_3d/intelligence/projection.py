"""Angle Projection Module (ISO 1st Angle vs ANSI 3rd Angle).
Implements:
1. Orthographic Projection Rules (1st Angle ISO vs 3rd Angle ANSI)
2. Rejection & Explanation for 2nd and 4th Angle Projections
3. Automatic Detection of Projection Angle from Drawing Text / Symbols / View Positions
4. Spatial Orientation Mapping for 3D CAD Reconstruction
"""
from __future__ import annotations

import re
from typing import Any

PROJECTION_TYPES: dict[str, dict[str, Any]] = {
    "first_angle": {
        "name": "1st Angle Projection",
        "standard": "ISO Standard",
        "regions": "India, Europe, Asia, International (except USA & Canada)",
        "quadrant": "1st Quadrant",
        "layout_relationship": "Object is between Observer and Plane",
        "top_view_position": "Below Front View",
        "bottom_view_position": "Above Front View",
        "left_view_position": "Right of Front View",
        "right_view_position": "Left of Front View",
        "symbol_description": "Truncated cone on left, concentric circles on right",
        "symbol_code": "cone_then_circles",
        "status": "APPROVED",
        "is_standard": True,
        "cad_transform_rule": "Invert vertical projection coordinates when mapping Top View to 3D Z-plane.",
    },
    "third_angle": {
        "name": "3rd Angle Projection",
        "standard": "ANSI / ASME Standard",
        "regions": "USA, Canada, Mexico, and North America",
        "quadrant": "3rd Quadrant",
        "layout_relationship": "Plane is between Observer and Object",
        "top_view_position": "Above Front View",
        "bottom_view_position": "Below Front View",
        "left_view_position": "Left of Front View",
        "right_view_position": "Right of Front View",
        "symbol_description": "Concentric circles on left, truncated cone on right",
        "symbol_code": "circles_then_cone",
        "status": "APPROVED",
        "is_standard": True,
        "cad_transform_rule": "Direct natural orthographic mapping: Top View maps directly above Front View.",
    },
    "second_angle": {
        "name": "2nd Angle Projection",
        "standard": "Non-Standard (Rejected)",
        "regions": "None",
        "quadrant": "2nd Quadrant",
        "layout_relationship": "Plane is between Observer and Object in quadrant 2",
        "top_view_position": "Overlaps with Front View",
        "status": "REJECTED",
        "is_standard": False,
        "rejection_reason": (
            "Not used in engineering practice: Horizontal and Vertical projection planes fold "
            "into the same quadrant, causing the Top View and Front View to overlap and create confusion."
        ),
    },
    "fourth_angle": {
        "name": "4th Angle Projection",
        "standard": "Non-Standard (Rejected)",
        "regions": "None",
        "quadrant": "4th Quadrant",
        "layout_relationship": "Object is between Observer and Plane in quadrant 4",
        "top_view_position": "Overlaps with Front View",
        "status": "REJECTED",
        "is_standard": False,
        "rejection_reason": (
            "Not used in engineering practice: Both projection planes fold in the same direction, "
            "causing the Top View and Front View to overlap and create confusion."
        ),
    },
}


def detect_projection_angle(
    text: str = "",
    annotations: list[dict] | None = None,
    view_boxes: list[dict] | None = None,
) -> dict[str, Any]:
    """Detect whether drawing uses 1st Angle (ISO) or 3rd Angle (ANSI) projection.
    Uses:
    1. Title block text and standard notes (e.g. ISO 128, ASME Y14.3, '1st ANGLE', '3rd ANGLE')
    2. Spatial relative positions of detected views (Top vs Front)
    """
    text_lower = (text or "").lower()
    score_1st = 0
    score_3rd = 0
    detected_reasons = []

    # Text keyword checks
    if re.search(r"\b(1st\s+angle|first\s+angle|iso\s*128|iso\s*standard)\b", text_lower):
        score_1st += 5
        detected_reasons.append("Drawing text specifies 1st Angle / ISO standard explicitly.")
    if re.search(r"\b(3rd\s+angle|third\s+angle|ansi\s*y14|asme\s*y14)\b", text_lower):
        score_3rd += 5
        detected_reasons.append("Drawing text specifies 3rd Angle / ANSI/ASME standard explicitly.")

    # European / Indian vs American unit clues
    if re.search(r"\b(is\s*2062|din\s*\d+|en\s*\d+)\b", text_lower):
        score_1st += 2
        detected_reasons.append("Standard notes reference European/Indian engineering codes (ISO/DIN/IS).")
    if re.search(r"\b(astm|sae|inch|inches|\bin\b)\b", text_lower):
        score_3rd += 2
        detected_reasons.append("Standard notes reference North American engineering codes (ASTM/SAE/Imperial).")

    # Spatial view positioning clues (if bounding boxes for views are present)
    if view_boxes and len(view_boxes) >= 2:
        front_box = None
        top_box = None
        for b in view_boxes:
            vtype = (b.get("view_type") or b.get("label") or "").lower()
            if "front" in vtype:
                front_box = b
            elif "top" in vtype or "plan" in vtype:
                top_box = b

        if front_box and top_box:
            # Note: in standard 2D image coordinates, Y increases downwards
            front_y = (front_box.get("y", 0) + front_box.get("height", 0) / 2)
            top_y = (top_box.get("y", 0) + top_box.get("height", 0) / 2)

            if top_y > front_y:
                # Top view is positioned BELOW Front view -> 1st Angle!
                score_1st += 6
                detected_reasons.append("Spatial layout: Top View is placed BELOW Front View (ISO 1st Angle).")
            elif top_y < front_y:
                # Top view is positioned ABOVE Front view -> 3rd Angle!
                score_3rd += 6
                detected_reasons.append("Spatial layout: Top View is placed ABOVE Front View (ANSI 3rd Angle).")

    # Determine winning projection
    if score_1st >= score_3rd and score_1st > 0:
        chosen = "first_angle"
        confidence = min(0.95, 0.6 + score_1st * 0.05)
    elif score_3rd > score_1st:
        chosen = "third_angle"
        confidence = min(0.95, 0.6 + score_3rd * 0.05)
    else:
        # Default in international/ISO engineering contexts is 1st angle unless specified
        chosen = "first_angle"
        confidence = 0.65
        detected_reasons.append("Defaulting to ISO 1st Angle Projection (standard international convention).")

    meta = PROJECTION_TYPES[chosen]
    return {
        "projection_type": chosen,
        "name": meta["name"],
        "standard": meta["standard"],
        "regions": meta["regions"],
        "confidence": round(confidence, 2),
        "reasons": detected_reasons,
        "symbol_code": meta["symbol_code"],
        "symbol_description": meta["symbol_description"],
        "view_rules": {
            "top_view": meta["top_view_position"],
            "bottom_view": meta["bottom_view_position"],
            "left_view": meta["left_view_position"],
            "right_view": meta["right_view_position"],
        },
        "cad_transform_rule": meta["cad_transform_rule"],
    }


def get_projection_view_mapping(projection_type: str = "first_angle") -> dict[str, Any]:
    """Return coordinate transformations and normal vectors for CAD reconstruction
    based on the specified projection convention.
    """
    is_first = "first" in projection_type.lower() or "1" in projection_type

    if is_first:
        return {
            "projection": "1st Angle (ISO)",
            "views": {
                "front": {"normal": [0, -1, 0], "up": [0, 0, 1], "pos": "center"},
                "top": {"normal": [0, 0, 1], "up": [0, 1, 0], "pos": "below_front", "y_offset_sign": -1},
                "bottom": {"normal": [0, 0, -1], "up": [0, -1, 0], "pos": "above_front", "y_offset_sign": 1},
                "left": {"normal": [-1, 0, 0], "up": [0, 0, 1], "pos": "right_of_front", "x_offset_sign": 1},
                "right": {"normal": [1, 0, 0], "up": [0, 0, 1], "pos": "left_of_front", "x_offset_sign": -1},
            },
            "reconstruction_guidance": (
                "When interpreting views drawn below Front View, treat as Top View looking downward. "
                "Views drawn to the left represent the Right Side View."
            ),
        }
    else:
        return {
            "projection": "3rd Angle (ANSI)",
            "views": {
                "front": {"normal": [0, -1, 0], "up": [0, 0, 1], "pos": "center"},
                "top": {"normal": [0, 0, 1], "up": [0, 1, 0], "pos": "above_front", "y_offset_sign": 1},
                "bottom": {"normal": [0, 0, -1], "up": [0, -1, 0], "pos": "below_front", "y_offset_sign": -1},
                "left": {"normal": [-1, 0, 0], "up": [0, 0, 1], "pos": "left_of_front", "x_offset_sign": -1},
                "right": {"normal": [1, 0, 0], "up": [0, 0, 1], "pos": "right_of_front", "x_offset_sign": 1},
            },
            "reconstruction_guidance": (
                "Views drawn above Front View are Top View. "
                "Views drawn to the right represent the Right Side View."
            ),
        }
