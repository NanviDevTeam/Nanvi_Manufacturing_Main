"""Deterministic 2D placement expansion for drawing-derived hole patterns.

The supported layouts follow the pattern vocabulary in CadQuarry 0.6.0
(``cadquarry/ir.py``, Apache-2.0); this module consumes explicit feature data
and does not sample or invent dimensions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


_MAX_PATTERN_HOLES = 512


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number.") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        requirement = "a positive finite number" if positive else "a finite number"
        raise ValueError(f"{label} must be {requirement}.")
    return result


def _count(feature: Mapping[str, Any], *keys: str, minimum: int = 1) -> int:
    value = next((feature.get(key) for key in keys if feature.get(key) is not None), None)
    number = _number(value, keys[0], positive=True)
    count = int(number)
    if number != count or count < minimum:
        raise ValueError(f"{keys[0]} must be an integer of at least {minimum}.")
    return count


def _center(
    feature: Mapping[str, Any],
    default_center: tuple[float, float],
) -> tuple[float, float]:
    center = feature.get("center") or feature.get("position") or default_center
    if not isinstance(center, Sequence) or isinstance(center, (str, bytes)) or len(center) < 2:
        raise ValueError("Pattern center must contain two coordinates.")
    return _number(center[0], "center x"), _number(center[1], "center y")


def _explicit_positions(value: Any) -> list[tuple[float, float]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError("Hole pattern needs positions or complete placement dimensions.")
    positions: list[tuple[float, float]] = []
    for index, point in enumerate(value):
        if not isinstance(point, Sequence) or isinstance(point, (str, bytes)) or len(point) < 2:
            raise ValueError(f"Hole position {index + 1} must contain two coordinates.")
        positions.append((
            _number(point[0], f"hole position {index + 1} x"),
            _number(point[1], f"hole position {index + 1} y"),
        ))
    if len(positions) > _MAX_PATTERN_HOLES:
        raise ValueError(f"Hole pattern exceeds the {_MAX_PATTERN_HOLES}-hole limit.")
    return positions


def hole_pattern_positions(
    feature: Mapping[str, Any],
    *,
    default_center: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[float, float]]:
    """Resolve explicit positions or a supported parametric pattern layout.

    PCD and other complete pattern definitions take precedence over their
    cached positions so edits to count, pitch, or angle rebuild the layout.
    """
    pattern_type = str(feature.get("pattern_type") or "").strip().lower().replace("-", "_")
    explicit = feature.get("positions")

    if pattern_type in {"pcd", "bolt_circle", "circular"}:
        has_count = any(feature.get(key) is not None for key in ("hole_count", "n_bolts", "pattern_count", "qty"))
        has_radius = feature.get("pcd_diameter") is not None or feature.get("bolt_circle_r") is not None
        if not (has_count and has_radius):
            return _explicit_positions(explicit)
        center_x, center_y = _center(feature, default_center)
        count = _count(feature, "hole_count", "n_bolts", "pattern_count", "qty", minimum=2)
        if count > _MAX_PATTERN_HOLES:
            raise ValueError(f"Hole pattern exceeds the {_MAX_PATTERN_HOLES}-hole limit.")
        if feature.get("pcd_diameter") is not None:
            radius = _number(feature["pcd_diameter"], "pcd_diameter", positive=True) / 2.0
        else:
            radius = _number(feature["bolt_circle_r"], "bolt_circle_r", positive=True)
        start = math.radians(_number(feature.get("start_angle", 0.0), "start_angle"))
        positions = [
            (
                center_x + radius * math.cos(start + 2.0 * math.pi * index / count),
                center_y + radius * math.sin(start + 2.0 * math.pi * index / count),
            )
            for index in range(count)
        ]
    elif pattern_type in {"corner", "corners"}:
        if feature.get("spacing_x") is None or feature.get("spacing_y") is None:
            return _explicit_positions(explicit)
        center_x, center_y = _center(feature, default_center)
        spacing_x = _number(feature["spacing_x"], "spacing_x", positive=True)
        spacing_y = _number(feature["spacing_y"], "spacing_y", positive=True)
        positions = [
            (center_x + x * spacing_x / 2.0, center_y + y * spacing_y / 2.0)
            for x in (-1.0, 1.0)
            for y in (-1.0, 1.0)
        ]
    elif pattern_type == "grid":
        has_counts = (
            any(feature.get(key) is not None for key in ("nx", "columns"))
            and any(feature.get(key) is not None for key in ("ny", "rows"))
        )
        if not has_counts or feature.get("spacing_x") is None or feature.get("spacing_y") is None:
            return _explicit_positions(explicit)
        center_x, center_y = _center(feature, default_center)
        nx = _count(feature, "nx", "columns")
        ny = _count(feature, "ny", "rows")
        if nx * ny > _MAX_PATTERN_HOLES:
            raise ValueError(f"Hole pattern exceeds the {_MAX_PATTERN_HOLES}-hole limit.")
        spacing_x = _number(feature["spacing_x"], "spacing_x", positive=True)
        spacing_y = _number(feature["spacing_y"], "spacing_y", positive=True)
        positions = [
            (
                center_x + spacing_x * (column - (nx - 1) / 2.0),
                center_y + spacing_y * (row - (ny - 1) / 2.0),
            )
            for row in range(ny)
            for column in range(nx)
        ]
    elif pattern_type == "staggered":
        if (
            not any(feature.get(key) is not None for key in ("nx", "holes_per_row"))
            or feature.get("spacing_x") is None
            or feature.get("spacing_y") is None
        ):
            return _explicit_positions(explicit)
        center_x, center_y = _center(feature, default_center)
        nx = _count(feature, "nx", "holes_per_row", minimum=2)
        if 2 * nx - 1 > _MAX_PATTERN_HOLES:
            raise ValueError(f"Hole pattern exceeds the {_MAX_PATTERN_HOLES}-hole limit.")
        spacing_x = _number(feature["spacing_x"], "spacing_x", positive=True)
        spacing_y = _number(feature["spacing_y"], "spacing_y", positive=True)
        positions = [
            (center_x + spacing_x * (index - (nx - 1) / 2.0), center_y - spacing_y / 2.0)
            for index in range(nx)
        ] + [
            (center_x + spacing_x * (index - (nx - 2) / 2.0), center_y + spacing_y / 2.0)
            for index in range(nx - 1)
        ]
    elif pattern_type in {"linear", "row", "line"}:
        has_count = any(feature.get(key) is not None for key in ("hole_count", "count", "nx", "qty"))
        has_pitch = any(feature.get(key) is not None for key in ("pitch", "spacing", "spacing_x"))
        if not (has_count and has_pitch):
            return _explicit_positions(explicit)
        center_x, center_y = _center(feature, default_center)
        count = _count(feature, "hole_count", "count", "nx", "qty", minimum=2)
        if count > _MAX_PATTERN_HOLES:
            raise ValueError(f"Hole pattern exceeds the {_MAX_PATTERN_HOLES}-hole limit.")
        pitch_val = next(feature.get(k) for k in ("pitch", "spacing", "spacing_x") if feature.get(k) is not None)
        pitch = _number(pitch_val, "pitch", positive=True)
        ang = math.radians(_number(feature.get("angle", 0.0), "angle"))
        dx, dy = math.cos(ang), math.sin(ang)
        positions = [
            (
                center_x + dx * pitch * (index - (count - 1) / 2.0),
                center_y + dy * pitch * (index - (count - 1) / 2.0),
            )
            for index in range(count)
        ]
    elif pattern_type == "arc":
        has_count = any(feature.get(key) is not None for key in ("hole_count", "n_bolts", "pattern_count", "qty"))
        has_radius = feature.get("pcd_diameter") is not None or feature.get("bolt_circle_r") is not None
        has_span = feature.get("span_angle") is not None or feature.get("arc_angle") is not None
        if not (has_count and has_radius and has_span):
            return _explicit_positions(explicit)
        center_x, center_y = _center(feature, default_center)
        count = _count(feature, "hole_count", "n_bolts", "pattern_count", "qty", minimum=2)
        if count > _MAX_PATTERN_HOLES:
            raise ValueError(f"Hole pattern exceeds the {_MAX_PATTERN_HOLES}-hole limit.")
        if feature.get("pcd_diameter") is not None:
            radius = _number(feature["pcd_diameter"], "pcd_diameter", positive=True) / 2.0
        else:
            radius = _number(feature["bolt_circle_r"], "bolt_circle_r", positive=True)
        start = math.radians(_number(feature.get("start_angle", 0.0), "start_angle"))
        span_raw = feature.get("span_angle") if feature.get("span_angle") is not None else feature.get("arc_angle")
        span = math.radians(_number(span_raw, "span_angle", positive=True))
        positions = [
            (
                center_x + radius * math.cos(start + span * index / (count - 1)),
                center_y + radius * math.sin(start + span * index / (count - 1)),
            )
            for index in range(count)
        ]
    else:
        return _explicit_positions(explicit)

    return positions


__all__ = ["hole_pattern_positions"]
