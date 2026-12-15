"""Stage 7 feature extractor: converts Editable Characteristics & 3D Build Values Table rows into a pure value-based 3D feature list.

Rules enforced:
- Uses strictly Table values (`nominal`, `min`, `max`, `mean`) and `Characteristic` tokens (`L`, `W`, `H`/`T`, `HEX`, `RECT`, `BOSS`, `SLOT`, `POCKET`, `STEP`, `@(x, y)`, `CENTER`).
- Extracts turned V-grooves only from explicit `V-GROOVE WIDTH=... DEPTH=... POSITIONS=...` callouts; missing dimensions or locations remain review warnings.
- Never reads 2D image pixels, contours, silhouettes, or OpenCV patterns to guess shapes or coordinates.
- Prioritizes section views for internal bores, counterbores, and internal steps.
- Honors `2x`/`4x` quantity multipliers and converts dimensions onto title-block units (`mm` or `in`).
- Records provenance (`source_view_id`, `source_view_label`, `source_dim_id`, `source_text`)
  and explicit warnings whenever a Table feature dimension or XY coordinate is missing.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Optional, Sequence

from .rotational_profile import (
    RotationalSourceRef,
    RotationalStation,
    _bbox_axis_span,
    _bbox_center_axis,
    _infer_dominant_axis,
    _match_diameter_to_lengths_by_geometry,
    assemble_rotational_profile_summary,
    build_rotational_profile_from_station_dims,
    extract_rotational_callout_metadata,
    is_taper_callout,
    match_stations_to_silhouette,
    reconcile_rotational_dimensions,
    select_verified_rotational_silhouette,
    validate_rotational_stations,
    verify_taper_against_silhouette,
)

logger = logging.getLogger(__name__)

_CBORE_RE = re.compile(r"(?:⌴|⌵|CBORE|C['’]?BORE|COUNTERBORE|SF|SPOT\s*FACE|CSK|C['’]?SINK|DEEP|DP|\bDEPTH\b)", re.IGNORECASE)
_CBORE_FEATURE_RE = re.compile(
    r"(?:⌴|⌵|CBORE|C['’]?BORE|COUNTERBORE|SF|SPOT\s*FACE)",
    re.IGNORECASE,
)
_CSK_RE = re.compile(r"(?:⌵|CSK|C['’]?SINK|COUNTERSINK)", re.IGNORECASE)
_PCD_RE = re.compile(r"\b(?:PCD|PITCH\s*CIRCLE\s*(?:DIAMETER|DIA)?|BOLT\s*CIRCLE)\b", re.IGNORECASE)
_DEPTH_EXTRACT_RE = re.compile(r"(?:⌵|⌴|DEEP|DP|DEPTH)\s*[:=]?\s*(\d+(?:\.\d+)?|\.\d+)", re.IGNORECASE)
_COMP_SF_RE = re.compile(
    r"(?:spotface|counterbore|countersink)\s*Ø?\s*(\d+(?:\.\d+)?)\s*(?:depth\s*(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)
_THRU_RE = re.compile(r"\b(?:THRU|THROUGH)\b", re.IGNORECASE)
_THREAD_RE = re.compile(r"^(?:M\d+(?:\.\d+)?\s*[xX×]|\.\d+-\d+\s*UN)", re.IGNORECASE)
_COORD_PAIR_RE = re.compile(r"\(\s*([+-]?\d+(?:\.\d+)?)\s*[,;]\s*([+-]?\d+(?:\.\d+)?)\s*\)")
_XY_COORD_RE = re.compile(r"\bX\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\s*[,;]?\s*Y\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\b", re.IGNORECASE)
_VAL_SLOT_RE = re.compile(
    r"\b(?:SLOT|KEYWAY|KEYSEAT)\s+(\d+(?:\.\d+)?)\s*[x×X]\s*(\d+(?:\.\d+)?)(?:\s*(?:[x×X]|DP|DEPTH)\s*(\d+(?:\.\d+)?))?|"
    r"\b(\d+(?:\.\d+)?)\s*[x×X]\s*(\d+(?:\.\d+)?)(?:\s*(?:[x×X]|DP|DEPTH)\s*(\d+(?:\.\d+)?))?\s*(?:SLOT|KEYWAY|KEYSEAT)\b",
    re.IGNORECASE,
)
_VAL_POCKET_RE = re.compile(
    r"\b(?:POCKET|RECESS)\s+(\d+(?:\.\d+)?)\s*[x×X]\s*(\d+(?:\.\d+)?)(?:\s*(?:[x×X]|DP|DEPTH)\s*(\d+(?:\.\d+)?))?|"
    r"\b(\d+(?:\.\d+)?)\s*[x×X]\s*(\d+(?:\.\d+)?)(?:\s*(?:[x×X]|DP|DEPTH)\s*(\d+(?:\.\d+)?))?\s*(?:POCKET|RECESS)\b",
    re.IGNORECASE,
)
_VAL_RECESS_CIRC_RE = re.compile(
    r"(?:\bRECESS\b[^0-9Ø⌀ø∅Q]*[Ø⌀ø∅Q]?\s*(\d+(?:\.\d+)?)|[Ø⌀ø∅Q]\s*(\d+(?:\.\d+)?)\s*\bRECESS\b)(?:\s*(?:DP|DEPTH|[x×X])\s*[:=]?\s*(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)
_VAL_STEP_RE = re.compile(
    r"\bSTEP\s+(\d+(?:\.\d+)?)\s*[x×X]\s*(\d+(?:\.\d+)?)(?:\s*(?:[x×X]|DP|DEPTH)\s*(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)
_VAL_HEX_RE = re.compile(
    r"\b(?:HEXAGON|HEX)\b(?:\s*(?P<af>A/?F|FLATS))?\s*[Ø⌀ø∅:=]?\s*(\d+(?:\.\d+)?)|\b(?P<af2>A/?F)\s*[Ø⌀ø∅:=]?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_VAL_BOSS_RE = re.compile(
    r"(?:\bBOSS\b[^0-9Ø⌀ø∅Q]*[Ø⌀ø∅Q]?\s*(\d+(?:\.\d+)?)(?:\s*[x×X]\s*(\d+(?:\.\d+)?)|\s+(?:H|HT|HEIGHT|DP|DEPTH)\s*[:=]?\s*(\d+(?:\.\d+)?))?|"
    r"[Ø⌀ø∅Q]?\s*(\d+(?:\.\d+)?)\s*(?:[x×X]\s*(\d+(?:\.\d+)?)\s*)?\bBOSS\b)",
    re.IGNORECASE,
)
_VAL_RECT_RE = re.compile(r"\b(?:RECT|RECTANGLE|BOX|SQUARE)\b", re.IGNORECASE)
_VAL_CENTER_RE = re.compile(r"\b(?:CENTER|CENTERED|CENTRE)\b", re.IGNORECASE)
_VAL_ROLE_PREFIX_RE = re.compile(
    r"^\s*(L|LEN|LENGTH|W|WID|WIDTH|H|HT|HEIGHT|T|THK|THICKNESS)\s*[:=]?\s*(.+)$",
    re.IGNORECASE,
)
_AT_COORD_SUFFIX_RE = re.compile(r"\s*@\s*.*$")
_V_GROOVE_RE = re.compile(
    r"\b(?:V[\s-]*GROOVE|O[\s-]*RING\s*GROOVE|SNAP[\s-]*RING\s*GROOVE|CIRCLIP\s*GROOVE|BELT\s*GROOVE|RING\s*GROOVE|UNDERCUT)\b",
    re.IGNORECASE,
)
_V_GROOVE_WIDTH_RE = re.compile(r"\b(?:WIDTH|W)\s*[:=]\s*(\d+(?:\.\d+)?|\.\d+)", re.IGNORECASE)
_V_GROOVE_DEPTH_RE = re.compile(r"\b(?:DEPTH|D)\s*[:=]\s*(\d+(?:\.\d+)?|\.\d+)", re.IGNORECASE)
_V_GROOVE_POSITIONS_RE = re.compile(
    r"\b(?:POSITIONS?|POS|CENTER_Z|CENTER|Z)\s*[:=]\s*"
    r"(\d+(?:\.\d+)?|\.\d+)(?:\s*[,;/]\s*(\d+(?:\.\d+)?|\.\d+))*",
    re.IGNORECASE,
)
# Case-sensitive ISO 286 tolerance grades: lowercase = external shaft fit (e.g. h6, g6, (m6)); uppercase = internal hole fit (e.g. H7)
_ISO_EXTERNAL_SHAFT_FIT_RE = re.compile(
    r"(?:\(\s*(?:js|cd|ef|fg|[a-hjkm-pr-uz])(?:[4-9]|1[01])\s*\)|"
    r"(?:\d+(?:[.,]\d+)?)\s*(?:[+-]\s*\d+(?:[.,]\d+)?(?:\s*/\s*[+-]?\d+(?:[.,]\d+)?)?\s*)?\s+(?:js|[a-hjkm-pr-uz])(?:[4-9]|1[01])\b)",
)
_ISO_INTERNAL_BORE_FIT_RE = re.compile(
    r"(?:\(\s*(?:JS|CD|EF|FG|[A-HJKM-PR-UZ])(?:[4-9]|1[01])\s*\)|"
    r"(?:\d+(?:[.,]\d+)?)\s*(?:[+-]\s*\d+(?:[.,]\d+)?(?:\s*/\s*[+-]?\d+(?:[.,]\d+)?)?\s*)?\s+(?:JS|[A-HJKM-PR-UZ])(?:[4-9]|1[01])\b)",
)


def _assign_extracted_feature_ids(features: list[dict[str, Any]]) -> None:
    """Assign stable sequential IDs without overwriting IDs retained for feature editing."""
    for index, feature in enumerate(features, start=1):
        feature.setdefault("feature_id", f"F{index:03d}")


def _parse_table_characteristic_text(
    raw_text: str,
    default_unit: str = "mm",
) -> Optional[dict[str, Any]]:
    """Parse Editable Table `Characteristic` text into numeric bounds and structural hints."""
    s = str(raw_text or "").strip()
    if not s:
        return None
    # Decode residual Pro/E '#' +/- glyph & decimal commas before parsing numeric bounds
    s = re.sub(r"(?<=[\d°])\s*#\s*(?=\d+(?:[.,]\d+)?)", " ±", s)
    s = re.sub(r"(?<=\d)\s*,\s*(?=\d)", ".", s)
    role_axis: Optional[str] = None
    m_role = _VAL_ROLE_PREFIX_RE.match(s)
    if m_role:
        rk = m_role.group(1).upper()
        if rk in ("L", "LEN", "LENGTH"):
            role_axis = "length"
        elif rk in ("W", "WID", "WIDTH"):
            role_axis = "width"
        elif rk in ("H", "HT", "HEIGHT", "T", "THK", "THICKNESS"):
            role_axis = "thickness"
        s = m_role.group(2).strip()

    expr = _AT_COORD_SUFFIX_RE.sub("", s).strip()
    unit = default_unit or "mm"
    low = expr.lower()
    if re.search(r"(?:\binch(?:es)?\b|\bin\b|[\"”])", low):
        unit = "in"
    elif re.search(r"\bcm\b", low):
        unit = "cm"
    elif "°" in expr or re.search(r"\bdeg\b", low):
        unit = "deg"
    elif re.search(r"\bmm\b", low):
        unit = "mm"

    qty = 1
    m_qty = re.match(r"^\s*(\d+)\s*[xX×]\s*", expr)
    if m_qty:
        qty = max(1, int(m_qty.group(1)))

    thru = bool(_THRU_RE.search(expr))
    m_dp = _DEPTH_EXTRACT_RE.search(expr)
    depth = float(m_dp.group(1)) if m_dp else None
    is_thk = (role_axis == "thickness") or bool(re.search(r"\b(?:THK|THICK|THICKNESS)\b", expr, re.I))

    dim_type = "linear"
    cham_ang: Optional[float] = None
    if re.search(r"[Ø⌀ø∅]|^\s*Q\s*\d|\bTHRU\b|\bTHROUGH\b|\bCBORE\b|\bC'?BORE\b|\bSF\b|\bSPOT\s*FACE\b|\b\d+\s*[xX×]\s*0\d+", expr, re.I):
        dim_type = "diameter"
    elif re.match(r"^\s*(?:\d+\s*[xX×]\s*)?R\s*\d", expr, re.I):
        dim_type = "radius"
    elif re.search(r"^\s*C\s*\d|[xX×]\s*\d+(?:\.\d+)?\s*°|\bCHAMFER\b", expr, re.I):
        dim_type = "chamfer"
        m_ca = re.search(r"(\d+(?:\.\d+)?)\s*°", expr)
        if m_ca:
            cham_ang = float(m_ca.group(1))
    elif re.match(r"^\s*\d+(?:\.\d+)?\s*°", expr):
        dim_type = "angle"
        unit = "deg"
    if re.search(r"\b(?:HEX|HEXAGON|RECT|RECTANGLE|BOX|SQUARE|SLOT|POCKET|STEP)\b", expr, re.I):
        dim_type = "linear"

    m_pm = re.search(r"(\d+(?:\.\d+)?|\.\d+)\s*±\s*(\d+(?:\.\d+)?|\.\d+)", expr)
    if m_pm:
        nom = float(m_pm.group(1))
        tol = float(m_pm.group(2))
        return {
            "type": dim_type, "unit": unit, "nominal": nom,
            "tol_plus": tol, "tol_minus": tol,
            "min": round(nom - tol, 6), "max": round(nom + tol, 6),
            "qty": qty, "thru": thru, "depth": depth, "chamfer_angle": cham_ang,
            "is_thickness": is_thk, "role_axis": role_axis,
        }

    m_asym = re.search(r"(\d+(?:\.\d+)?|\.\d+)\s*\+\s*(\d+(?:\.\d+)?|\.\d+)\s*(?:[/,]\s*)?-\s*(\d+(?:\.\d+)?|\.\d+)", expr)
    if m_asym:
        nom, tp, tm = float(m_asym.group(1)), float(m_asym.group(2)), float(m_asym.group(3))
        return {
            "type": dim_type, "unit": unit, "nominal": nom,
            "tol_plus": tp, "tol_minus": tm,
            "min": round(nom - tm, 6), "max": round(nom + tp, 6),
            "qty": qty, "thru": thru, "depth": depth, "chamfer_angle": cham_ang,
            "is_thickness": is_thk, "role_axis": role_axis,
        }

    m_slash = re.search(r"\d+(?:\.\d+)?\s*°\s*/\s*(\d+(?:\.\d+)?|\.\d+)", expr)
    if m_slash and dim_type == "chamfer":
        return {
            "type": "chamfer", "unit": "mm" if unit == "deg" else unit,
            "nominal": float(m_slash.group(1)),
            "tol_plus": None, "tol_minus": None, "min": None, "max": None,
            "qty": qty, "thru": False, "depth": None, "chamfer_angle": cham_ang or 45.0,
            "is_thickness": False, "role_axis": None,
        }

    cleaned = re.sub(r"^\s*\d+\s*[xX×]\s*", "", expr)
    cleaned = re.sub(r"^\s*(?:HEXAGON|HEX|A/?F|FLATS|RECT|RECTANGLE|BOX|SQUARE|BOSS|SLOT|POCKET|STEP|CENTER|CENTERED|CENTRE)\b\s*[:=]?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"^[Ø⌀ø∅RQ]\s*", "", cleaned, flags=re.I)
    if dim_type == "diameter" and re.match(r"^0[1-9]", cleaned):
        cleaned = cleaned[1:]
    m_num = re.search(r"(\d+(?:\.\d+)?|\.\d+)", cleaned)
    if not m_num:
        return None
    return {
        "type": dim_type, "unit": unit, "nominal": float(m_num.group(1)),
        "tol_plus": None, "tol_minus": None, "min": None, "max": None,
        "qty": qty, "thru": thru, "depth": depth, "chamfer_angle": cham_ang,
        "is_thickness": is_thk, "role_axis": role_axis,
    }
_VAL_RECT_RE = re.compile(r"\b(?:RECT(?:ANGLE)?|BOX|SQUARE)\b", re.IGNORECASE)
_VAL_CENTER_RE = re.compile(r"\b(?:CENTER(?:ED)?|CENTRE|CTR|MIDDLE)\b", re.IGNORECASE)
_VAL_ROLE_AXIS_RE = re.compile(
    r"^\s*(?:(?P<len>LENGTH|LEN|L)|(?P<wid>WIDTH|WID|W)|(?P<thk>THICKNESS|THK|HEIGHT|HT|H|T))\b\s*[:=]?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_table_characteristic_text(raw_text: str, default_unit: str = "mm") -> Optional[dict[str, Any]]:
    """Parse any Characteristic table entry (standard dim, HEX/RECT/BOSS/SLOT/POCKET/STEP, or L/W/H/T role)."""
    from inspection.parser import parse_dimension

    s = str(raw_text or "").strip()
    if not s:
        return None
    s_no_at = re.sub(r"@\s*.*$", "", s).strip()
    base_str = s_no_at or s

    role_axis: Optional[str] = None
    is_thk_role = False
    m_role = _VAL_ROLE_AXIS_RE.match(base_str)
    if m_role:
        if m_role.group("len"):
            role_axis = "length"
        elif m_role.group("wid"):
            role_axis = "width"
        elif m_role.group("thk"):
            role_axis = "thickness"
            is_thk_role = True

    base_profile: Optional[str] = None
    if _VAL_HEX_RE.search(base_str):
        base_profile = "hexagon"
    elif _VAL_RECT_RE.search(base_str):
        base_profile = "rectangle"

    is_feature_kw = bool(
        _VAL_HEX_RE.search(base_str)
        or _VAL_RECT_RE.search(base_str)
        or _VAL_BOSS_RE.search(base_str)
        or _VAL_SLOT_RE.search(base_str)
        or _VAL_POCKET_RE.search(base_str)
        or _VAL_STEP_RE.search(base_str)
    )

    # Strip leading shape/role keyword so parse_dimension handles tolerances & units cleanly
    stripped = re.sub(
        r"^\s*(?:HEXAGON|HEX(?:\s*(?:A/?F|FLATS))?|RECT(?:ANGLE)?|BOX|BOSS|SLOT|POCKET|STEP|LENGTH|LEN|L|WIDTH|WID|W|HEIGHT|HT|H|THICKNESS|THK|T)\b\s*[:=]?\s*",
        "",
        base_str,
        flags=re.IGNORECASE,
    ).strip()

    parsed = parse_dimension(stripped or base_str, default_unit=default_unit)
    if parsed is None and stripped and base_str != stripped:
        # Handle expressions like "20x4" or "30x10 DP 3" where leading keyword was stripped
        m_first = re.search(r"([+-]?\d+(?:\.\d+)?|\.\d+)\s*±\s*(\d+(?:\.\d+)?|\.\d+)", stripped)
        if m_first:
            nom_v = float(m_first.group(1))
            tol_v = float(m_first.group(2))
            parsed = {
                "type": "linear",
                "nominal": nom_v,
                "tol_plus": tol_v,
                "tol_minus": tol_v,
                "min": round(nom_v - tol_v, 6),
                "max": round(nom_v + tol_v, 6),
                "unit": default_unit,
                "qty": 1,
                "thru": False,
            }
        else:
            m_num = re.search(r"[Ø⌀ø∅Q]?\s*(\d+(?:\.\d+)?|\.\d+)", stripped)
            if m_num:
                parsed = {
                    "type": "linear",
                    "nominal": float(m_num.group(1)),
                    "tol_plus": None,
                    "tol_minus": None,
                    "min": None,
                    "max": None,
                    "unit": default_unit,
                    "qty": 1,
                    "thru": bool(_THRU_RE.search(base_str)),
                }

    if parsed is None:
        return None
    out = dict(parsed)
    if is_feature_kw and out.get("type") not in ("chamfer", "radius", "angle"):
        out["type"] = "linear"
    if _THRU_RE.search(base_str):
        out["thru"] = True
    if role_axis:
        out["role_axis"] = role_axis
    if is_thk_role:
        out["is_thickness"] = True
    if base_profile:
        out["base_profile"] = base_profile
    return out


def _parse_explicit_positions(text: str, notes: str = "") -> list[list[float]]:
    """Extract explicit 2D coordinates `(x, y)` or `X.. Y..` from Table characteristic / notes."""
    pts: list[list[float]] = []
    blob = f"{text or ''} {notes or ''}"
    for m in _COORD_PAIR_RE.finditer(blob):
        pts.append([float(m.group(1)), float(m.group(2))])
    for m in _XY_COORD_RE.finditer(blob):
        pt = [float(m.group(1)), float(m.group(2))]
        if pt not in pts:
            pts.append(pt)
    return pts


_VALID_LINEAR_UNITS = {"mm", "millimeter", "millimeters", "in", "inch", "inches", '"', "cm", "centimeter", "centimeters"}
_VALID_ANGLE_UNITS = {"deg", "°", "degree", "degrees"}


def _validate_unit_token(unit: Any, default_unit: str, *, allow_angle: bool = False) -> tuple[str, bool]:
    """Validate and normalize a unit string without silently masking unsupported unit tokens."""
    if unit is None or str(unit).strip() == "":
        return _norm_unit(None, default_unit), True
    u = str(unit).strip().lower()
    if u in ("in", "inch", "inches", '"'):
        return "in", True
    if u in ("cm", "centimeter", "centimeters"):
        return "cm", True
    if u in ("mm", "millimeter", "millimeters"):
        return "mm", True
    if u in _VALID_ANGLE_UNITS:
        return "deg", allow_angle
    return u, False


def _norm_unit(unit: str | None, default_unit: str) -> str:
    u = str(unit or default_unit or "mm").strip().lower()
    if u in ("in", "inch", "inches", '"'):
        return "in"
    if u in ("deg", "°", "degree", "degrees"):
        return "deg"
    if u in ("cm", "centimeter", "centimeters"):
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
        "source_page": (view or {}).get("page"),
        "source_dim_id": d.get("id"),
        "source_text": d.get("characteristic") or d.get("text") or "",
        "balloon_number": d.get("balloon_number", d.get("balloon")),
        "view_assignment": d.get("view_assignment"),
    }


def _float_or_none(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _visual_feature_candidates(views: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep detected circular contours as review-only evidence, separate from CAD geometry."""
    candidates: list[dict[str, Any]] = []
    for view in views:
        signals = view.get("geometry_signals") or {}
        contours = signals.get("circular_contours") or []
        for index, contour in enumerate(contours, start=1):
            diameter_px = _float_or_none(contour.get("diameter_px"))
            if diameter_px is None or diameter_px <= 0:
                continue
            center_px = contour.get("center_px")
            if isinstance(center_px, (list, tuple)) and len(center_px) >= 2:
                center = [_float_or_none(center_px[0]), _float_or_none(center_px[1])]
                center_px_out = center if all(value is not None for value in center) else None
            else:
                center_px_out = None
            page = view.get("page")
            view_id = view.get("id")
            candidates.append(
                {
                    "candidate_id": f"p{page or 1}-view{view_id}-{index}",
                    "type": "circular_contour",
                    "center_px": center_px_out,
                    "diameter_px": diameter_px,
                    "estimated_diameter": _float_or_none(contour.get("estimated_diameter")),
                    "unit": contour.get("unit"),
                    "geometry_status": "visual_candidate",
                    "modeled_in_cad": False,
                    "needs_review": True,
                    "source_view_id": view_id,
                    "source_view_label": view.get("label"),
                    "source_page": page,
                }
            )
    return candidates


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


def _infer_view_type(v: Optional[dict[str, Any]], view_label: Any) -> str:
    if v and v.get("type"):
        return str(v["type"])
    lbl = str(view_label or "").strip().lower()
    if "iso" in lbl or "pictorial" in lbl or "3d" in lbl:
        return "isometric"
    if "sec" in lbl:
        return "section"
    if "side" in lbl or "left" in lbl or "right" in lbl:
        return "side"
    if "top" in lbl or "plan" in lbl or "bottom" in lbl:
        return "top"
    if "detail" in lbl:
        return "detail"
    if "front" in lbl:
        return "front"
    return "unknown"


def _flatten_all_dims(
    views: Sequence[dict[str, Any]],
    explicit_chars: Sequence[dict[str, Any]] | None,
    sheet_unit: str,
    value_mode: str = "nominal",
    *,
    diagnostics_out: dict[str, Any] | None = None,
    unassigned_characteristics: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[Any, dict[str, Any]], list[dict[str, Any]]]:
    """Gather unique normalized dimensions with owning view metadata using the requested value basis."""
    view_by_id = {v["id"]: v for v in views}
    view_by_label: dict[str, list[dict[str, Any]]] = {}
    view_by_dim_id: dict[Any, dict[str, Any]] = {}
    view_dim_by_id: dict[Any, dict[str, Any]] = {}
    for v in views:
        if v.get("orig_label"):
            view_by_label.setdefault(str(v["orig_label"]).strip().lower(), []).append(v)
        if v.get("label"):
            key_lbl = str(v["label"]).strip().lower()
            if v not in view_by_label.get(key_lbl, []):
                view_by_label.setdefault(key_lbl, []).append(v)
        for vd in v.get("dims_in_view") or []:
            vdid = vd.get("id")
            if vdid is not None and vdid not in view_by_dim_id:
                view_by_dim_id[vdid] = v
                view_dim_by_id[vdid] = vd
    def _is_diam_row(d: dict[str, Any], raw_txt: str, p_dict: dict[str, Any]) -> bool:
        c_raw = str(d.get("cls") or d.get("type") or "").strip().lower()
        p_t = str(p_dict.get("type") or "").strip().lower()
        return bool(
            c_raw in ("diameter_dim", "diameter")
            or p_t in ("diameter", "taper")
            or raw_txt.lstrip().startswith(("Ø", "⌀", "ø", "∅"))
        )

    for ud in unassigned_characteristics or ():
        udid = ud.get("id")
        if udid is None or udid in view_dim_by_id:
            continue
        ud_txt = str(ud.get("characteristic") or ud.get("text") or "").strip()
        ud_p = ud.get("parsed") or {}
        ud_vlabel = str(ud.get("view_label") or ud.get("view") or "").strip().lower()
        if _is_diam_row(ud, ud_txt, ud_p) or ud_vlabel == "sheet" or ud.get("source") == "user_review":
            view_dim_by_id[udid] = ud

    seen_ids: set[Any] = set()
    seen_keys: set[tuple[Any, ...]] = set()
    items: list[dict[str, Any]] = []
    excluded_dims: dict[tuple[Any, str], dict[str, Any]] = {}
    reconciled_duplicate_dims: dict[tuple[Any, str], dict[str, Any]] = {}
    diag_excluded: list[dict[str, Any]] = []
    diag_diam_rows: list[dict[str, Any]] = []

    def _pick_view_for_label(vlabel: str) -> Optional[dict[str, Any]]:
        cands = view_by_label.get(vlabel) or []
        if not cands:
            return None
        active = [cv for cv in cands if not cv.get("ignore_for_inspection") and cv.get("type") != "isometric"]
        return active[0] if active else cands[0]

    def _log_diag(
        d: dict[str, Any],
        raw_txt: str,
        reason_code: str,
        reason: str,
        view_obj: Optional[dict[str, Any]] = None,
        *,
        is_diam: bool = False,
        unit_str: Any = None,
    ) -> None:
        entry = {
            "id": d.get("id"),
            "text": raw_txt,
            "cls": str(d.get("cls") or d.get("type") or ""),
            "is_diameter": is_diam,
            "reason_code": reason_code,
            "reason": reason,
            "view_id": (view_obj or {}).get("id") if view_obj else d.get("view_id"),
            "view_label": (view_obj or {}).get("label") or d.get("view_label") or d.get("view"),
            "unit": unit_str or d.get("unit"),
        }
        diag_excluded.append(entry)

    raw_sources: list[tuple[Optional[dict[str, Any]], dict[str, Any]]] = []
    for d in (explicit_chars or []):
        vid = d.get("view_id")
        vlabel = str(d.get("view_label") or d.get("view") or "").strip().lower()
        v = (
            view_by_id.get(vid)
            or (view_by_dim_id.get(d.get("id")) if d.get("id") is not None else None)
            or _pick_view_for_label(vlabel)
        )
        raw_txt_d = str(d.get("characteristic") or d.get("text") or "").strip()
        p_d = d.get("parsed") or {}
        if _is_diam_row(d, raw_txt_d, p_d) and d.get("id") not in {x.get("id") for x in diag_diam_rows if x.get("id") is not None}:
            diag_diam_rows.append(
                {
                    "id": d.get("id"),
                    "text": raw_txt_d,
                    "cls": d.get("cls") or d.get("type"),
                    "view": (v or {}).get("label") or d.get("view_label") or d.get("view"),
                    "unit": d.get("unit") or p_d.get("unit"),
                    "nominal": p_d.get("nominal") if p_d.get("nominal") is not None else d.get("nominal"),
                }
            )
        if v and (v.get("ignore_for_inspection") or v.get("type") == "isometric"):
            _log_diag(
                d,
                raw_txt_d,
                "dropped_in_ignored_view",
                f"View '{v.get('label') or v.get('id')}' is classified as isometric/ignored.",
                v,
                is_diam=_is_diam_row(d, raw_txt_d, p_d),
            )
            continue
        if v is None and _infer_view_type(None, vlabel) == "isometric":
            _log_diag(
                d,
                raw_txt_d,
                "dropped_in_ignored_view",
                f"View '{d.get('view_label') or d.get('view')}' is isometric/ignored.",
                None,
                is_diam=_is_diam_row(d, raw_txt_d, p_d),
            )
            continue
        raw_sources.append((v, d))
    for v in views:
        if v.get("ignore_for_inspection") or v.get("type") == "isometric":
            for d in v.get("dims_in_view") or []:
                raw_txt_d = str(d.get("characteristic") or d.get("text") or "").strip()
                p_d = d.get("parsed") or {}
                if _is_diam_row(d, raw_txt_d, p_d):
                    _log_diag(
                        d,
                        raw_txt_d,
                        "dropped_in_ignored_view",
                        f"View '{v.get('label') or v.get('id')}' is classified as isometric/ignored.",
                        v,
                        is_diam=True,
                    )
            continue
        for d in v.get("dims_in_view") or []:
            raw_sources.append((v, d))

    for v, d in raw_sources:
        did = d.get("id")
        if did is not None and did in seen_ids:
            continue
        raw_text = str(d.get("characteristic") or d.get("text") or "").strip()
        p = d.get("parsed") or {}
        is_diam_hint = _is_diam_row(d, raw_text, p)
        if d.get("duplicate_reconciled") and d.get("canonical_dimension_id") not in (None, did):
            reconciled_duplicate_dims[(did, raw_text)] = d
            continue
        view_dim = view_dim_by_id.get(did) if did is not None else None
        assignment = d.get("view_assignment") or (view_dim or {}).get("view_assignment")
        if isinstance(assignment, dict) and (
            assignment.get("view_id") is None
            or assignment.get("view_id") not in view_by_id
            or assignment.get("needs_review")
        ):
            excluded_dims[(did, raw_text)] = d
            _log_diag(
                d,
                raw_text,
                "excluded_unassigned_view",
                f"Excluded due to unresolved/ambiguous view assignment ({assignment.get('method') or 'unassigned'}).",
                v,
                is_diam=is_diam_hint,
            )
            continue
        if p.get("is_reference") or p.get("kind") == "REFERENCE":
            _log_diag(d, raw_text, "reference_dimension", "Reference dimension excluded from CAD build.", v, is_diam=is_diam_hint)
            continue
        # Synchronize/fallback parsed metadata from Characteristic text whenever missing, unparsed, or user-edited
        if raw_text and (not p or p.get("nominal") is None or d.get("source") == "user_review" or _VAL_ROLE_AXIS_RE.match(raw_text) or _VAL_RECT_RE.search(raw_text) or _VAL_HEX_RE.search(raw_text)):
            p_fallback = parse_table_characteristic_text(raw_text, default_unit=_norm_unit(d.get("unit") or p.get("unit"), sheet_unit))
            if p_fallback:
                merged_p = dict(p)
                for k_keep in ("role_axis", "base_profile", "is_thickness", "thru", "qty", "depth"):
                    if p_fallback.get(k_keep):
                        merged_p[k_keep] = p_fallback[k_keep]
                if merged_p.get("nominal") is None and p_fallback.get("nominal") is not None:
                    merged_p["nominal"] = p_fallback["nominal"]
                if not merged_p.get("type") and p_fallback.get("type"):
                    merged_p["type"] = p_fallback["type"]
                p = merged_p
        cls_raw = str(d.get("cls") or d.get("type") or "").strip().lower()
        p_type = str(p.get("type") or "").lower()
        if p_type == "thread" or (
            _THREAD_RE.match(raw_text)
            and not (cls_raw in ("diameter_dim", "diameter") and (d.get("source") == "user_review" or p.get("type") == "diameter"))
        ):
            if is_diam_hint:
                _log_diag(
                    d,
                    raw_text,
                    "thread_callout_not_od",
                    f"Thread callout '{raw_text}' is treated as a symbolic thread rather than an outer cylinder diameter.",
                    v,
                    is_diam=True,
                )
            continue
        if p_type == "pitch_circle_diameter":
            cls = "pitch_circle_dim"
        elif is_taper_callout(raw_text):
            cls = "taper_dim"
        elif cls_raw in ("diameter_dim", "diameter"):
            cls = "diameter_dim"
        elif cls_raw in ("radius_dim", "radius", "fillet"):
            cls = "radius_dim"
        elif cls_raw in ("chamfer_dim", "chamfer"):
            cls = "chamfer_dim"
        elif cls_raw in ("angle_dim", "angle"):
            cls = "angle_dim"
        elif p_type == "pitch_circle_diameter":
            cls = "pitch_circle_dim"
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

        is_angle_dim = cls in ("angle_dim", "taper_dim") or "angle" in cls or (
            str(d.get("unit") or p.get("unit") or "").strip().lower() in _VALID_ANGLE_UNITS
            and cls != "diameter_dim"
        )
        src_u_raw = d.get("unit") if d.get("unit") not in (None, "") else p.get("unit")
        src_u, unit_valid = _validate_unit_token(src_u_raw, sheet_unit, allow_angle=is_angle_dim)
        if not unit_valid:
            _log_diag(
                d,
                raw_text,
                "unsupported_unit_conversion",
                f"Unsupported unit '{src_u_raw}' cannot be converted to CAD '{sheet_unit}'.",
                v,
                is_diam=(cls == "diameter_dim" or is_diam_hint),
                unit_str=src_u_raw,
            )
            excluded_dims[(did, raw_text)] = d
            continue

        if cls != "taper_dim" and (
            src_u == "deg"
            or p_type == "angle"
            or (
                re.search(r"(?:^|\s)\d+(?:\.\d+)?\s*°", raw_text)
                and "chamfer" not in cls
                and not re.search(r"[x×]\s*\d+(?:\.\d+)?\s*°", raw_text, re.IGNORECASE)
            )
        ):
            if "chamfer" not in cls:
                cls = "angle_dim"

        val_raw, val_meta = _resolve_target_value(d, p, value_mode=value_mode)
        if val_raw is None or not math.isfinite(float(val_raw)) or float(val_raw) <= 0.0:
            _log_diag(
                d,
                raw_text,
                "invalid_or_nonpositive_value",
                f"Dimension value ({val_raw}) is missing, zero, or non-positive.",
                v,
                is_diam=(cls == "diameter_dim" or is_diam_hint),
                unit_str=src_u,
            )
            continue
        nom = float(val_raw) if cls == "angle_dim" or "angle" in cls else _to_unit(float(val_raw), src_u, sheet_unit)
        qty = int(p.get("qty") or d.get("qty") or 1)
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

        conf_val = _float_or_none(d.get("confidence") if d.get("confidence") is not None else p.get("confidence"))
        vlabel_eff = (v or {}).get("label") or d.get("view_label") or d.get("view")
        items.append(
            {
                "id": did,
                "cls": cls,
                "nominal": round(nom, 4),
                "source_unit": src_u,
                "value_meta": val_meta,
                "qty": max(1, qty),
                "chamfer_angle": float(cham_ang) if cham_ang is not None else 45.0,
                "text": raw_text,
                "bbox": d.get("bbox"),
                "confidence": conf_val,
                "view_assignment": d.get("view_assignment"),
                "view": v,
                "view_id": (v or {}).get("id") or d.get("view_id"),
                "view_type": _infer_view_type(v, vlabel_eff),
                "view_label": vlabel_eff,
                "balloon_number": d.get("balloon_number", d.get("balloon")),
                "notes": d.get("notes") or p.get("note") or "",
                "validation_messages": list(d.get("validation_messages") or []),
                "parsed": p,
            }
        )
    if diagnostics_out is not None:
        diagnostics_out["included_count"] = len(items)
        diagnostics_out["excluded_rows"] = diag_excluded
        diagnostics_out["diameter_rows_seen"] = diag_diam_rows
        diagnostics_out["excluded_count"] = len(excluded_dims) + len(diag_excluded)
    return items, view_by_id, list(excluded_dims.values())


def _associate_thread_hosts(
    features: Sequence[dict[str, Any]],
    warnings: list[str],
) -> list[dict[str, Any]]:
    """Associate thread callouts with explicit bore/shaft host features; never guess missing depth."""
    threads = [feature for feature in features if feature.get("type") == "thread"]
    hosts = [feature for feature in features if feature.get("type") in (
        "hole", "blind_hole", "through_hole", "counterbore",
        "shaft_segment", "outer_cylinder", "step",
    )]

    seen_threads: dict[tuple[Any, Any, Any, Any], dict[str, Any]] = {}
    conflicting_threads: dict[tuple[Any, Any], dict[str, Any]] = {}
    for thread in threads:
        diameter = thread.get("nominal_diameter")
        pitch = thread.get("pitch")
        depth = thread.get("depth")
        thread_type = thread.get("thread_type") or "unspecified"
        designation = thread.get("designation")
        key = (
            str(designation or "").strip().lower(),
            round(float(diameter), 6) if diameter is not None else None,
            round(float(pitch), 6) if pitch is not None else None,
            round(float(depth), 6) if depth is not None else None,
        )
        conflict_key = (
            round(float(diameter), 6) if diameter is not None else None,
            thread_type,
        )
        prior_conflict = conflicting_threads.get(conflict_key)
        if prior_conflict is not None:
            prior_pitch = prior_conflict.get("pitch")
            prior_depth = prior_conflict.get("depth")
            if (
                (prior_pitch is not None and pitch is not None and abs(float(prior_pitch) - float(pitch)) > 1e-3)
                or (prior_depth is not None and depth is not None and abs(float(prior_depth) - float(depth)) > 1e-3)
            ):
                thread["thread_conflict"] = True
                thread["conflicting_with_feature_id"] = prior_conflict.get("feature_id")
                warnings.append(
                    f"Conflicting thread callouts for {thread_type} Ø{diameter:g}: "
                    f"{prior_conflict.get('designation')} versus {designation}; manual review required."
                )
        else:
            conflicting_threads[conflict_key] = thread
        previous = seen_threads.get(key)
        if previous is not None:
            thread["duplicate_of"] = previous.get("feature_id")
            thread["duplicate_thread"] = True
            warnings.append(
                f"Duplicate thread callout {designation} references the same diameter/pitch/depth as {previous.get('feature_id')}."
            )
        else:
            seen_threads[key] = thread

        host_feature = None
        if thread_type == "internal":
            candidates = [
                host for host in hosts
                if host.get("type") in ("hole", "blind_hole", "through_hole", "counterbore")
                and host.get("diameter") is not None
                and diameter is not None
                and abs(float(host["diameter"]) - float(diameter)) <= 0.75
            ]
        elif thread_type == "external":
            candidates = [
                host for host in hosts
                if host.get("type") in ("shaft_segment", "outer_cylinder", "step")
                and host.get("diameter") is not None
                and diameter is not None
                and abs(float(host["diameter"]) - float(diameter)) <= 0.75
            ]
        else:
            candidates = [
                host for host in hosts
                if host.get("diameter") is not None
                and diameter is not None
                and abs(float(host["diameter"]) - float(diameter)) <= 0.75
            ]

        if candidates:
            def host_score(host: dict[str, Any]) -> tuple[float, str]:
                score = 0.0
                evidence = "host diameter matches"
                host_depth = host.get("depth")
                if host.get("type") == "shaft_segment":
                    host_depth = host.get("length")
                if depth is not None and host_depth is not None:
                    try:
                        if abs(float(host_depth) - float(depth)) <= 1e-3:
                            score += 1.0
                            evidence = "host diameter and depth/length match"
                    except (TypeError, ValueError):
                        pass
                return score, evidence

            host_feature = max(candidates, key=lambda host: host_score(host)[0])
            host_feature_id = host_feature.get("feature_id")
            host_feature_type = host_feature.get("type")
            thread["host_feature_id"] = host_feature_id
            thread["host_feature_type"] = host_feature_type
            thread["host_source_view_id"] = host_feature.get("source_view_id")
            thread["host_source_dim_id"] = host_feature.get("source_dim_id")

        has_host = host_feature is not None
        has_pitch = pitch is not None
        has_depth = depth is not None
        is_duplicate = bool(thread.get("duplicate_thread"))

        if bool(thread.get("thread_conflict")):
            confidence = 0.20
            confidence_level = "manual_review"
            thread["needs_review"] = True
            thread["geometry_status"] = "symbolic_only"
            thread["representation"] = "symbolic"
            thread["confidence_reason"] = "conflicting thread callouts; no automatic resolution"
        elif is_duplicate:
            confidence = 0.45
            confidence_level = "low"
            thread["needs_review"] = True
            thread["geometry_status"] = "symbolic_only"
            thread["representation"] = "symbolic"
            thread["confidence_reason"] = "duplicate thread callout; verify which callout is authoritative"
        elif has_host and has_pitch and has_depth:
            confidence = 0.94
            confidence_level = "verified"
            thread["needs_review"] = False
            thread["geometry_status"] = "simplified"
            thread["representation"] = "simplified"
            thread["confidence_reason"] = "diameter, pitch, and depth agree with an explicit host feature"
        elif has_host and has_pitch:
            confidence = 0.72
            confidence_level = "high"
            thread["needs_review"] = True
            thread["geometry_status"] = "symbolic_only"
            thread["representation"] = "symbolic"
            thread["confidence_reason"] = "pitch and host are explicit but thread depth is missing"
        else:
            confidence = 0.45 if has_pitch else 0.25
            confidence_level = "medium" if has_pitch else "manual_review"
            thread["needs_review"] = True
            thread["geometry_status"] = "symbolic_only"
            thread["representation"] = "symbolic"
            thread["confidence_reason"] = (
                "thread pitch and host feature are explicit but host association remains unavailable"
                if has_pitch
                else "thread pitch is missing; symbolic representation only"
            )

        thread["confidence"] = round(confidence, 3)
        thread["confidence_level"] = confidence_level
        thread["modeled_in_cad"] = False
        thread["helical_available"] = False
        thread["helical_geometry_status"] = "unsupported_by_installed_cadquery"

    return features


def _extract_thread_features(
    characteristics: Sequence[dict[str, Any]] | None,
    views: Sequence[dict[str, Any]],
    sheet_unit: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Retain thread callouts as symbolic features without inventing helical geometry."""
    view_by_id = {v.get("id"): v for v in views}
    view_by_dim_id = {
        d.get("id"): v
        for v in views
        for d in (v.get("dims_in_view") or [])
        if d.get("id") is not None
    }
    view_by_label = {
        str(v.get("label") or "").strip().lower(): v
        for v in views
        if v.get("label")
    }
    sources: list[dict[str, Any]] = list(characteristics or [])
    seen = {
        (d.get("id"), str(d.get("characteristic") or d.get("text") or "").strip())
        for d in sources
    }
    for view in views:
        for item in view.get("dims_in_view") or []:
            key = (item.get("id"), str(item.get("characteristic") or item.get("text") or "").strip())
            if key not in seen:
                sources.append(item)
                seen.add(key)

    features: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_threads: set[tuple[Any, str]] = set()
    for item in sources:
        parsed = item.get("parsed") or {}
        text = str(item.get("characteristic") or item.get("text") or parsed.get("raw_text") or "").strip()
        designation = str(parsed.get("thread_designation") or "").strip()
        if str(parsed.get("type") or "").lower() != "thread" and not designation and not _THREAD_RE.match(text):
            continue
        key = (item.get("id"), designation or text)
        if key in seen_threads:
            continue
        seen_threads.add(key)

        view = view_by_id.get(item.get("view_id"))
        if view is None and item.get("id") is not None:
            view = view_by_dim_id.get(item.get("id"))
        if view is None:
            label = str(item.get("view_label") or item.get("view") or "").strip().lower()
            view = view_by_label.get(label)
        src_unit = _norm_unit(item.get("unit") or parsed.get("unit"), sheet_unit)
        diameter = _float_or_none(parsed.get("nominal") if parsed.get("nominal") is not None else item.get("nominal"))
        pitch = _float_or_none(parsed.get("pitch"))
        thread_depth = _float_or_none(parsed.get("depth"))
        raw_qty = parsed.get("qty") if parsed.get("qty") is not None else item.get("qty")
        try:
            qty = max(1, int(raw_qty)) if raw_qty is not None else 1
        except (TypeError, ValueError):
            qty = 1
            warnings.append(f"Thread quantity for {designation or text} is invalid; verify the callout.")
        feature = {
            "type": "thread",
            "designation": designation or text,
            "nominal_diameter": _to_unit(diameter, src_unit, sheet_unit) if diameter is not None else None,
            "pitch": _to_unit(pitch, src_unit, sheet_unit) if pitch is not None else None,
            "tpi": _float_or_none(parsed.get("tpi")),
            "thread_standard": parsed.get("thread_standard"),
            "thread_class": parsed.get("thread_class"),
            "thread_type": parsed.get("thread_type") or (
                "internal" if re.search(r"\b(?:INTERNAL|TAPPED|HOLE|THRU|BLIND)\b", text, re.I)
                else "external" if re.search(r"\b(?:EXTERNAL|SHAFT|STUD|BOLT)\b", text, re.I)
                else "unspecified"
            ),
            "handedness": parsed.get("handedness") or "unspecified",
            "unit": sheet_unit,
            "qty": qty,
            "depth": _to_unit(thread_depth, src_unit, sheet_unit) if thread_depth is not None else None,
            "thru": bool(parsed.get("thru")),
            "geometry_status": "symbolic_only",
            "modeled_in_cad": False,
            "representation": "symbolic",
            "confidence": round(max(0.10, min(1.0, float(item.get("confidence") or parsed.get("confidence") or 0.96))), 3),
            "confidence_level": "medium",
            "needs_review": True,
            **_provenance(item, view),
        }
        features.append(feature)
        warnings.append(
            f"Thread {feature['designation']} is retained as a symbolic feature; helical thread geometry was not modeled."
        )
    return features, warnings


def _extract_turned_features(
    dims: list[dict[str, Any]],
    views: Sequence[dict[str, Any]],
    sheet_unit: str,
    part_cls_info: dict[str, Any] | None = None,
    *,
    views_result: dict[str, Any] | None = None,
    layout: dict[str, Any] | None = None,
    excluded_dims: Sequence[dict[str, Any]] | None = None,
    profile_out: dict[str, Any] | None = None,
    filter_diagnostics: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build ordered CAD features for a rotationally symmetric TURNED part."""
    features: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _is_unverified_gdt_noise(dim_item: dict[str, Any]) -> bool:
        if float(dim_item.get("nominal") or 0.0) >= 0.5:
            return False
        msgs = [
            str(dim_item.get("notes") or ""),
            str((dim_item.get("parsed") or {}).get("note") or ""),
            *(str(m) for m in (dim_item.get("validation_messages") or [])),
            *(str(m) for m in ((dim_item.get("parsed") or {}).get("notes") or [])),
        ]
        return any("gd&t symbol unverified" in m.lower() for m in msgs)

    groove_dims = [d for d in dims if _V_GROOVE_RE.search(d["text"])]
    angle_dims = [d for d in dims if d["cls"] in ("angle", "angle_dim")]
    diam_dims = [
        d for d in dims
        if not _V_GROOVE_RE.search(d["text"])
        and (
            "diam" in d["cls"]
            or d["cls"] == "taper_dim"
            or d["text"].lstrip().startswith(("Ø", "⌀", "ø", "∅"))
        )
    ]
    lin_dims = [
        d for d in dims
        if d["cls"] in ("linear", "linear_dim", "depth")
        and not _V_GROOVE_RE.search(d["text"])
        and not _is_unverified_gdt_noise(d)
    ]
    cham_dims = [d for d in dims if "chamfer" in d["cls"]]
    fillet_dims = [d for d in dims if "radius" in d["cls"] or "fillet" in d["cls"]]

    reconcile_info = reconcile_rotational_dimensions(diam_dims, lin_dims, views_result=views_result)
    superseded_ids = reconcile_info["superseded_ids"]
    conflict_ids = reconcile_info["conflict_dim_ids"]
    diam_dims = [d for d in diam_dims if d.get("id") not in superseded_ids]
    lin_dims = [d for d in lin_dims if d.get("id") not in superseded_ids]
    dim_by_id = {d.get("id"): d for d in [*diam_dims, *lin_dims] if d.get("id") is not None}

    safe_diam_dims = [d for d in diam_dims if d.get("id") not in conflict_ids]
    safe_lin_dims = [d for d in lin_dims if d.get("id") not in conflict_ids]
    if conflict_ids:
        warnings.append(
            "Excluded conflicting rotational dimension(s) from automatic reconstruction; manual review required."
        )

    section_dims = [d for d in dims if d["view_type"] == "section" or _CBORE_RE.search(d["text"])]
    has_section = any(v.get("type") == "section" for v in views)
    verified_sil = select_verified_rotational_silhouette(views_result, part_class="TURNED")
    sil_corr_result: Optional[dict[str, Any]] = None
    used_station_diam_objs: list[dict[str, Any]] = []

    # Explicit ordered station / taper profile mode (when Z=/POS=/STATION # or TAPER callouts are present).
    # For mixed cylinder+taper drawings with plain OD dims and a verified 2+ region silhouette without Z= tags,
    # route through the silhouette-guided multi-station path so cylindrical and tapered stations associate cleanly.
    explicit_station_dims = [
        d for d in diam_dims
        if (
            d["cls"] == "taper_dim"
            or extract_rotational_callout_metadata(d["text"])["z_start"] is not None
            or extract_rotational_callout_metadata(d["text"])["inline_length"] is not None
            or extract_rotational_callout_metadata(d["text"])["explicit_seq"] is not None
        )
    ]
    has_explicit_z_or_seq = any(
        extract_rotational_callout_metadata(d["text"])["z_start"] is not None
        or extract_rotational_callout_metadata(d["text"])["explicit_seq"] is not None
        for d in explicit_station_dims
    )
    is_mixed_sil_multi = bool(
        explicit_station_dims
        and not has_explicit_z_or_seq
        and verified_sil.get("available")
        and len(verified_sil.get("regions") or []) >= 2
        and len(safe_diam_dims) > len(explicit_station_dims)
    )
    if is_mixed_sil_multi:
        explicit_station_dims = []
    used_explicit_stations = False
    explicit_prof: dict[str, Any] | None = None
    explicit_ids: set[Any] = set()
    paired_lin_ids: set[Any] = set()
    ambiguous_rot_dims: list[dict[str, Any]] = []
    for ed in (excluded_dims or []):
        ambiguous_rot_dims.append(
            {
                "dim_id": ed.get("id"),
                "text": ed.get("characteristic") or ed.get("text"),
                "reason": "unresolved_or_ambiguous_view_assignment",
            }
        )

    if explicit_station_dims:
        used_explicit_stations = True
        explicit_ids = {d.get("id") for d in explicit_station_dims if d.get("id") is not None}
        # If single taper dim lacks inline length and a single safe linear dim exists, pair its length
        augmented_station_dims: list[dict[str, Any]] = []
        overall_len_dims = [
            d for d in safe_lin_dims
            if extract_rotational_callout_metadata(d["text"])["is_explicit_overall"]
            or (d.get("parsed") or {}).get("role_axis") == "length"
        ]
        avail_seg_lins = [d for d in safe_lin_dims if d not in overall_len_dims and d["cls"] != "depth"]
        for sd in explicit_station_dims:
            sd_copy = dict(sd)
            meta = extract_rotational_callout_metadata(sd["text"])
            if meta["is_taper"] and meta["inline_length"] is None and len(explicit_station_dims) == 1 and len(avail_seg_lins) == 1:
                ld = avail_seg_lins[0]
                sd_copy["text"] = f"{sd['text']} L={ld['nominal']:g}"
                paired_lin_ids.add(ld.get("id"))
            augmented_station_dims.append(sd_copy)
        total_len_explicit = overall_len_dims[0]["nominal"] if len(overall_len_dims) == 1 else None
        prof = build_rotational_profile_from_station_dims(
            augmented_station_dims,
            sheet_unit,
            reconcile_info,
            total_axial_length=total_len_explicit,
            excluded_dims=excluded_dims,
            verified_silhouette=verified_sil,
        )
        explicit_prof = prof
        resolved_stations = [st for st in prof["stations"] if not st.get("excluded_from_auto_build")]
        seq_resolved = [st for st in resolved_stations if st.get("segment_type") in ("cylindrical", "stepped", "tapered")]
        if (
            seq_resolved
            and len(seq_resolved) == len(prof["stations"])
            and not prof.get("conflicts")
            and prof["validation"]["ordering_valid"]
            and prof["validation"]["boundary_valid"]
        ):
            max_od = max(
                float(val_d)
                for st in seq_resolved
                for val_d in (st.get("start_diameter"), st.get("end_diameter"), st.get("diameter"))
                if val_d is not None and float(val_d) > 0
            )
            sum_len = sum(float(st["axial_length"]) for st in seq_resolved if st.get("axial_length"))
            first_st = seq_resolved[0]
            od_val = max_od
            length_val = sum_len
            length_dim = None
            od_dim = dim_by_id.get(first_st.get("source_dim_id")) or safe_diam_dims[0]
            features.append(
                {
                    "type": "outer_cylinder",
                    "diameter": max_od,
                    "length": sum_len,
                    "unit": sheet_unit,
                    "source_view_id": first_st.get("source_view_id"),
                    "source_view_label": first_st.get("source_view_label"),
                    "source_view_type": first_st.get("source_view_type"),
                    "source_page": first_st.get("source_page"),
                    "source_dim_id": first_st.get("source_dim_id"),
                    "source_text": first_st.get("source_text"),
                    "balloon_number": first_st.get("balloon_number"),
                }
            )
            _assign_extracted_feature_ids(features)
            has_taper_station = any(st.get("segment_type") == "tapered" for st in seq_resolved)
            if len(seq_resolved) >= 2 or has_taper_station:
                for st_idx, st in enumerate(seq_resolved, start=1):
                    if st.get("segment_type") == "tapered":
                        seg_feat = {
                            "type": "taper",
                            "diameter": st["diameter"],
                            "start_diameter": st["start_diameter"],
                            "end_diameter": st["end_diameter"],
                            "taper_angle_deg": st.get("taper_angle_deg"),
                            "z_start": st.get("z_start"),
                            "z_end": st.get("z_end"),
                            "length": st["axial_length"],
                            "sequence": st_idx,
                            "unit": sheet_unit,
                            "source_view_id": st.get("source_view_id"),
                            "source_view_label": st.get("source_view_label"),
                            "source_view_type": st.get("source_view_type"),
                            "source_page": st.get("source_page"),
                            "source_dim_id": st.get("source_dim_id"),
                            "source_text": st.get("source_text"),
                            "balloon_number": st.get("balloon_number"),
                            "length_source_dim_id": st.get("length_source_dim_id"),
                            "length_source_text": st.get("length_source_text"),
                        }
                    else:
                        seg_feat = {
                            "type": "shaft_segment",
                            "diameter": st["diameter"],
                            "z_start": st.get("z_start"),
                            "z_end": st.get("z_end"),
                            "length": st["axial_length"],
                            "sequence": st_idx,
                            "unit": sheet_unit,
                            "source_view_id": st.get("source_view_id"),
                            "source_view_label": st.get("source_view_label"),
                            "source_view_type": st.get("source_view_type"),
                            "source_page": st.get("source_page"),
                            "source_dim_id": st.get("source_dim_id"),
                            "source_text": st.get("source_text"),
                            "balloon_number": st.get("balloon_number"),
                            "length_source_dim_id": st.get("length_source_dim_id"),
                            "length_source_text": st.get("length_source_text"),
                        }
                    features.append(seg_feat)
                    _assign_extracted_feature_ids(features)
                    st["feature_id"] = seg_feat["feature_id"]
            else:
                seq_resolved[0]["feature_id"] = features[0]["feature_id"]
        else:
            warnings.extend(prof.get("warnings") or [])
            if profile_out is not None:
                profile_out.update(prof)
            return features, list(dict.fromkeys(warnings))
        warnings.extend(prof.get("warnings") or [])

    # OCR-loss fallback: only when zero diameter rows (even excluded/invalid) exist in table.
    diam_filter_diags = [
        entry for entry in ((filter_diagnostics or {}).get("excluded_rows") or [])
        if entry.get("is_diameter")
    ]
    if not safe_diam_dims and not conflict_ids and not diam_filter_diags:
        section_linear = [
            d for d in safe_lin_dims
            if d["view_type"] == "section"
            and d["cls"] != "depth"
            and d["nominal"] > 0
        ]
        section_linear_unique = {
            round(float(d["nominal"]), 4): d
            for d in section_linear
        }
        section_values = sorted(section_linear_unique.values(), key=lambda d: d["nominal"], reverse=True)
        if len(section_values) >= 2:
            od_dim = section_values[0]
            bore_dim = section_values[1]
            od_val = od_dim["nominal"]
            inner_diameter = bore_dim["nominal"]
            length_candidates = [
                d for d in safe_lin_dims
                if d["view_type"] == "section"
                and d["cls"] != "depth"
                and d["nominal"] < min(od_val, inner_diameter) * 0.25
            ]
            length_dim = max(length_candidates, key=lambda d: d["nominal"], default=None)
            length_val = length_dim["nominal"] if length_dim is not None else None
            if length_val is not None:
                outer_f = {
                    "type": "outer_cylinder",
                    "diameter": od_val,
                    "length": length_val,
                    "unit": sheet_unit,
                    **_provenance(od_dim, od_dim.get("view")),
                }
                if length_dim is not None:
                    outer_f["length_source_dim_id"] = length_dim.get("id")
                    outer_f["length_source_text"] = length_dim.get("text")
                    outer_f["length_source_view_label"] = (length_dim.get("view") or {}).get("label")
                features.append(outer_f)
                features.append(
                    {
                        "type": "through_hole",
                        "diameter": inner_diameter,
                        "qty": 1,
                        "unit": sheet_unit,
                        **_provenance(bore_dim, bore_dim.get("view")),
                    }
                )
                _assign_extracted_feature_ids(features)
                msg = f"Recovered Ø{od_val:g} outer diameter and Ø{inner_diameter:g} inner bore from concentric section dimensions."
                warnings.append(msg)
                if profile_out is not None:
                    profile_out.update(
                        assemble_rotational_profile_summary(
                            sheet_unit=sheet_unit,
                            features=features,
                            dim_by_id=dim_by_id,
                            reconcile_info=reconcile_info,
                        )
                    )
                return features, warnings

    if not used_explicit_stations:
        # 1. Outer cylinder (largest OD nominal across unconflicted non-reference diameter dims)
        if not safe_diam_dims:
            failure_code = "missing_outer_diameter"
            if conflict_ids:
                failure_code = "conflicting_diameters"
                warnings.append("Conflicting diameter dimensions prevent safe outer cylinder reconstruction.")
            elif diam_filter_diags:
                by_code: dict[str, list[dict[str, Any]]] = {}
                for entry in diam_filter_diags:
                    by_code.setdefault(str(entry.get("reason_code") or "other"), []).append(entry)
                if by_code.get("dropped_in_ignored_view"):
                    failure_code = "diameter_excluded_ignored_view"
                    items_e = by_code["dropped_in_ignored_view"]
                    texts = ", ".join(repr(x.get("text") or "?") for x in items_e[:4])
                    vlabels = ", ".join(dict.fromkeys(str(x.get("view_label") or "Isometric") for x in items_e))
                    warnings.append(
                        f"Missing usable outer diameter: table diameter ({texts}) excluded because view ({vlabels}) is marked isometric/ignored; assign to an active orthographic or section view."
                    )
                elif by_code.get("excluded_unassigned_view"):
                    failure_code = "diameter_excluded_unassigned_view"
                    items_e = by_code["excluded_unassigned_view"]
                    texts = ", ".join(repr(x.get("text") or "?") for x in items_e[:4])
                    warnings.append(
                        f"Missing usable outer diameter: table diameter ({texts}) excluded due to unresolved/ambiguous view assignment; assign to an active Front, Side, or Section view in Step 3."
                    )
                elif by_code.get("unsupported_unit_conversion"):
                    failure_code = "diameter_unsupported_unit"
                    items_e = by_code["unsupported_unit_conversion"]
                    texts = ", ".join(repr(x.get("text") or "?") for x in items_e[:4])
                    units_e = ", ".join(dict.fromkeys(str(x.get("unit") or "?") for x in items_e))
                    warnings.append(
                        f"Diameter unit conversion failed for ({texts}): unsupported unit ({units_e}); use mm, in, or cm."
                    )
                elif by_code.get("invalid_or_nonpositive_value"):
                    failure_code = "diameter_invalid_value"
                    items_e = by_code["invalid_or_nonpositive_value"]
                    texts = ", ".join(repr(x.get("text") or "?") for x in items_e[:4])
                    warnings.append(
                        f"Invalid outer diameter value for ({texts}): nominal/build value is missing, zero, or non-positive."
                    )
                elif by_code.get("thread_callout_not_od"):
                    failure_code = "diameter_thread_only"
                    items_e = by_code["thread_callout_not_od"]
                    texts = ", ".join(repr(x.get("text") or "?") for x in items_e[:4])
                    warnings.append(
                        f"Missing outer diameter dimension for turned part: table row(s) ({texts}) are thread callouts only; add the part's outer diameter."
                    )
                else:
                    warnings.append("Missing outer diameter dimension for turned part.")
            else:
                warnings.append("Missing outer diameter dimension for turned part.")
            if filter_diagnostics is not None:
                filter_diagnostics["primary_failure_code"] = failure_code
            missing_info = [
                {
                    "dim_id": None,
                    "text": None,
                    "missing": "outer_diameter",
                    "reason_code": failure_code,
                }
            ]
            if profile_out is not None:
                profile_out.update(
                    assemble_rotational_profile_summary(
                        sheet_unit=sheet_unit,
                        features=[],
                        dim_by_id=dim_by_id,
                        reconcile_info=reconcile_info,
                        missing_dimensions=missing_info,
                        extra_warnings=warnings,
                        verified_silhouette=verified_sil,
                    )
                )
            return features, list(dict.fromkeys(warnings))

        od_dim = max(safe_diam_dims, key=lambda d: d["nominal"])
        od_val = od_dim["nominal"]

        # Choose overall length (prefer primary view-assigned dims over unassigned/detail numbers)
        # Never use a bore/ID dimension (explicit BORE note match or vertical limit-fit perpendicular to width)
        # as an axial cylinder length.
        note_texts = [
            str(n.get("text") if isinstance(n, dict) else n or "")
            for n in (
                ((layout or {}).get("notes") or [])
                + ((views_result or {}).get("notes") or [])
            )
            if n
        ]
        bore_note_ranges: list[tuple[float, float]] = []
        for nt in note_texts:
            if re.search(r"\b(?:BORE|I\.?D\.?)\b", nt, re.I):
                for m_rng in re.finditer(r"(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)", nt):
                    lo_v = float(m_rng.group(1).replace(",", "."))
                    hi_v = float(m_rng.group(2).replace(",", "."))
                    bore_note_ranges.append((min(lo_v, hi_v), max(lo_v, hi_v)))

        def _is_bore_misclassified_linear_dim(d: dict[str, Any], pool: Sequence[dict[str, Any]]) -> bool:
            txt_d = str(d.get("text") or "")
            note_d = str(d.get("notes") or "")
            if re.search(r"\b(?:BORE|INTERNAL\s+DIAMETER|PULLEY\s+BORE)\b", f"{txt_d} {note_d}", re.I):
                return True
            nom_d = float(d.get("nominal") or 0.0)
            if nom_d < od_val - 1e-4:
                for lo_b, hi_b in bore_note_ranges:
                    if lo_b - 0.15 <= nom_d <= hi_b + 0.15:
                        return True
                # Vertical limit-fit (< OD) alongside a horizontal axial linear dim in the same turned view
                p_d = d.get("parsed") or {}
                has_limit_pair = (
                    p_d.get("min") is not None
                    and p_d.get("max") is not None
                    and bool(re.search(r"\d\s*[-–—]\s*\d", txt_d))
                )
                bb = d.get("bbox")
                is_vertical_box = isinstance(bb, (list, tuple)) and len(bb) >= 4 and float(bb[3]) >= 1.8 * max(1.0, float(bb[2]))
                if has_limit_pair and is_vertical_box:
                    has_horiz_partner = any(
                        other is not d
                        and isinstance(other.get("bbox"), (list, tuple))
                        and len(other["bbox"]) >= 4
                        and float(other["bbox"][2]) >= 1.5 * max(1.0, float(other["bbox"][3]))
                        for other in pool
                    )
                    if has_horiz_partner:
                        return True
            return False

        primary_view_types = {"section", "front", "side", "left_side", "right_side", "top", "bottom"}
        raw_axial_pool = [
            d for d in safe_lin_dims
            if d["cls"] != "depth" and not _CBORE_RE.search(d["text"]) and not _is_unverified_gdt_noise(d)
        ]
        bore_excluded = [d for d in raw_axial_pool if _is_bore_misclassified_linear_dim(d, raw_axial_pool)]
        for bd in bore_excluded:
            warnings.append(
                f"Excluded bore-matched dimension '{bd['text']}' from axial length selection; assign diameter symbol Ø in Step 3 to model internal bore."
            )
        axial_candidates = [d for d in raw_axial_pool if d not in bore_excluded]
        if not axial_candidates and safe_lin_dims:
            axial_candidates = [
                d for d in safe_lin_dims
                if not _is_unverified_gdt_noise(d) and not _is_bore_misclassified_linear_dim(d, safe_lin_dims)
            ]
        primary_axial = [
            d for d in axial_candidates
            if d.get("view") is not None and d.get("view_type") in primary_view_types
        ]
        if not axial_candidates:
            warnings.append(f"Missing overall length dimension for outer_cylinder (Ø{od_val:g} {sheet_unit}).")
            length_val = None
            length_dim = None
        else:
            len_pool = primary_axial if primary_axial else axial_candidates
            explicit_len_t = [d for d in axial_candidates if (d.get("parsed") or {}).get("role_axis") == "length"]
            length_dim = explicit_len_t[0] if explicit_len_t else max(len_pool, key=lambda d: d["nominal"])
            length_val = length_dim["nominal"]

        outer_feat: dict[str, Any] = {
            "type": "outer_cylinder",
            "diameter": od_val,
            "length": length_val,
            "unit": sheet_unit,
            **_provenance(od_dim, od_dim.get("view")),
        }
        if length_dim is not None:
            outer_feat["length_source_dim_id"] = length_dim.get("id")
            outer_feat["length_source_text"] = length_dim.get("text")
            outer_feat["length_source_view_assignment"] = length_dim.get("view_assignment")
            outer_feat["length_source_page"] = (length_dim.get("view") or {}).get("page")
            outer_feat["length_source_view_label"] = (length_dim.get("view") or {}).get("label")
        features.append(outer_feat)

        seg_len_source = primary_axial if primary_axial else axial_candidates
        eff_axis = (
            verified_sil.get("spatial_axis")
            if verified_sil.get("available")
            else _infer_dominant_axis(seg_len_source, safe_diam_dims)
        )
        max_ax = max((float(x["nominal"]) for x in seg_len_source), default=1.0)
        shaft_axial_candidates = [
            d for d in seg_len_source
            if d["cls"] != "depth"
            and d.get("view_type") != "detail"
            and d["nominal"] >= (0.08 * max_ax if verified_sil.get("available") else 0.25 * max_ax)
        ]

        def _is_disjoint_chain(len_items: Sequence[dict[str, Any]], axis: str = "x") -> bool:
            view_ids = {d.get("view_id") for d in len_items if d.get("view_id") is not None}
            if len(view_ids) > 1:
                return False
            spans = []
            for d in len_items:
                sp = _bbox_axis_span(d, axis)
                if sp is not None:
                    spans.append((sp[0], max(sp[0] + 1.0, sp[1])))
            if len(spans) == len(len_items) and len(spans) >= 2:
                overlap_pairs = 0
                for idx_a in range(len(spans)):
                    for idx_b in range(idx_a + 1, len(spans)):
                        a0, a1 = spans[idx_a]
                        b0, b1 = spans[idx_b]
                        ov = min(a1, b1) - max(a0, b0)
                        min_w = min(a1 - a0, b1 - b0)
                        if ov > 0.35 * min_w:
                            overlap_pairs += 1
                if overlap_pairs >= 1 and length_dim in len_items and (length_val or 0.0) >= max((float(d["nominal"]) for d in len_items), default=0.0):
                    return False
            return True

        ordered_lengths: list[dict[str, Any]] = []
        seg_nominal_lengths: list[float] = []
        sil_matched_diams: Optional[list[dict[str, Any]]] = None

        # Prefer calibrated verified silhouette station association when multi-region profile is present
        if verified_sil.get("available"):
            sil_regs = list(verified_sil.get("regions") or [])
            if len(sil_regs) >= 2 or any(is_taper_callout(d.get("text", "")) or d.get("cls") == "taper_dim" for d in safe_diam_dims):
                # Exclude multi-qty shallow counterbore/depth annotations from station lengths unless matching region count
                non_cbore_seg_lens = [
                    d for d in shaft_axial_candidates
                    if not (d.get("qty", 1) >= 2 and d["nominal"] < 0.20 * max_ax)
                ]
                sil_match = match_stations_to_silhouette(
                    safe_diam_dims,
                    non_cbore_seg_lens,
                    verified_sil,
                    views_result=views_result,
                )
                sil_corr_result = sil_match
                if sil_match.get("matched") and sil_match.get("paired_diam_dims") and sil_match.get("ordered_lengths"):
                    ordered_lengths = list(sil_match["ordered_lengths"])
                    seg_nominal_lengths = [float(ld["nominal"]) for ld in ordered_lengths]
                    sil_matched_diams = list(sil_match["paired_diam_dims"])
                    ov_len = sil_match.get("overall_length_dim")
                    if ov_len is not None:
                        length_dim = ov_len
                        length_val = float(ov_len["nominal"])
                elif len(sil_regs) >= 2 and sil_match.get("status") in ("conflict", "ambiguous"):
                    # Keep safe single-cylinder spacers untouched only if only 1 non-overall length exists without multi-station intent;
                    # fail closed when multiple station lengths or explicit conflicts collide with the silhouette.
                    if sil_match.get("conflicts") or len(non_cbore_seg_lens) >= 2:
                        warnings.append(sil_match.get("reason") or "Rotational station silhouette association failed.")
                        ambiguous_rot_dims.append({
                            "dim_ids": [d.get("id") for d in non_cbore_seg_lens],
                            "reason": sil_match.get("reason") or "silhouette_association_failed",
                        })
            elif len(sil_regs) == 1 and length_val is not None:
                rg0 = sil_regs[0]
                if rg0.get("region_type") == "tapered" and not is_taper_callout(od_dim.get("text", "")):
                    msg_tap = f"Diameter Ø{od_val:g} disagrees with tapered silhouette region {rg0.get('region_id')}."
                    warnings.append(msg_tap)
                    sil_corr_result = {
                        "matched": False,
                        "status": "conflict",
                        "corroborated": False,
                        "reason": msg_tap,
                        "conflicts": [{"region_id": rg0.get("region_id"), "dim_id": od_dim.get("id"), "reasons": [msg_tap]}],
                    }
                elif rg0.get("diameter_est") is not None:
                    rg_d0 = float(rg0["diameter_est"])
                    if abs(float(od_val) - rg_d0) <= max(2.0, 0.22 * max(float(od_val), rg_d0)):
                        sil_corr_result = {
                            "matched": True,
                            "status": "corroborated",
                            "corroborated": True,
                            "station_matches": [{
                                "sequence": 1,
                                "region_id": rg0.get("region_id"),
                                "region_type": rg0.get("region_type"),
                                "diameter_dim_id": od_dim.get("id"),
                                "length_dim_id": length_dim.get("id") if length_dim else None,
                            }],
                            "conflicts": [],
                        }

        if not ordered_lengths and not (sil_corr_result and sil_corr_result.get("status") in ("conflict", "ambiguous") and (sil_corr_result.get("conflicts") or ambiguous_rot_dims)):
            if len(shaft_axial_candidates) >= 3 and len(safe_diam_dims) >= 2:
                if _is_disjoint_chain(shaft_axial_candidates, axis=eff_axis):
                    ordered_lengths = sorted(
                        shaft_axial_candidates,
                        key=lambda d: (
                            (_bbox_center_axis(d, eff_axis) if _bbox_center_axis(d, eff_axis) is not None else 0.0),
                            d["nominal"],
                        ),
                    )
                    seg_nominal_lengths = [float(d["nominal"]) for d in ordered_lengths]
                elif length_dim in shaft_axial_candidates and length_val is not None:
                    # Convert strictly increasing cumulative datum measurements (e.g. 30.4 < 35.4 < 104.0) into delta lengths
                    uniq_cum: dict[float, dict[str, Any]] = {}
                    for d in shaft_axial_candidates:
                        uniq_cum.setdefault(round(float(d["nominal"]), 4), d)
                    cum_sorted = sorted(uniq_cum.values(), key=lambda d: float(d["nominal"]))
                    if len(cum_sorted) >= 3 and abs(float(cum_sorted[-1]["nominal"]) - float(length_val)) <= 1e-3:
                        deltas: list[float] = []
                        prev_z = 0.0
                        for d_cum in cum_sorted:
                            delta = round(float(d_cum["nominal"]) - prev_z, 6)
                            if delta <= 0.1:
                                deltas = []
                                break
                            deltas.append(delta)
                            prev_z = float(d_cum["nominal"])
                        if len(deltas) == len(cum_sorted):
                            ordered_lengths = cum_sorted
                            seg_nominal_lengths = deltas
            elif len(shaft_axial_candidates) >= 2 and len(safe_diam_dims) >= 2 and not conflict_ids:
                # 2-segment stepped shaft (without verified silhouette):
                # case A: overall length + 2 segments summing to overall length (e.g. [30, 50, 80])
                # case B: 2 same-view disjoint bbox segments along active shaft axis (e.g. [30 @ x1, 50 @ x2])
                if len(shaft_axial_candidates) == 3 and length_dim in shaft_axial_candidates and length_val is not None:
                    rem2 = [d for d in shaft_axial_candidates if d is not length_dim]
                    if len(rem2) == 2 and abs(sum(float(x["nominal"]) for x in rem2) - float(length_val)) <= 0.1:
                        ordered_lengths = sorted(
                            rem2,
                            key=lambda d: (
                                (_bbox_center_axis(d, eff_axis) if _bbox_center_axis(d, eff_axis) is not None else 0.0),
                                d["nominal"],
                            ),
                        )
                        seg_nominal_lengths = [float(d["nominal"]) for d in ordered_lengths]
                elif len(shaft_axial_candidates) == 2:
                    l_spans = [_bbox_axis_span(d, eff_axis) for d in shaft_axial_candidates]
                    same_view_2 = len({d.get("view_id") for d in shaft_axial_candidates if d.get("view_id") is not None}) <= 1
                    if (
                        same_view_2
                        and all(sp is not None for sp in l_spans)
                        and _is_disjoint_chain(shaft_axial_candidates, axis=eff_axis)
                        and min(a["nominal"] for a in shaft_axial_candidates) >= 0.25 * max(a["nominal"] for a in shaft_axial_candidates)
                    ):
                        ordered_lengths = sorted(
                            shaft_axial_candidates,
                            key=lambda d: (
                                (_bbox_center_axis(d, eff_axis) if _bbox_center_axis(d, eff_axis) is not None else 0.0),
                                d["nominal"],
                            ),
                        )
                        seg_nominal_lengths = [float(d["nominal"]) for d in ordered_lengths]

        if ordered_lengths and len(seg_nominal_lengths) == len(ordered_lengths):
            if sil_matched_diams is not None and len(sil_matched_diams) == len(ordered_lengths):
                segment_diameters, is_ambiguous_seg, amb_reason = sil_matched_diams, False, None
            else:
                segment_diameters, is_ambiguous_seg, amb_reason = _match_diameter_to_lengths_by_geometry(
                    safe_diam_dims,
                    ordered_lengths,
                    axis=eff_axis,
                    verified_silhouette=verified_sil if verified_sil.get("available") else None,
                    views_result=views_result,
                )
            if is_ambiguous_seg and amb_reason:
                warnings.append(amb_reason)
                ambiguous_rot_dims.append(
                    {
                        "dim_ids": [d.get("id") for d in ordered_lengths],
                        "reason": amb_reason,
                    }
                )
            elif segment_diameters is not None and len(segment_diameters) == len(ordered_lengths):
                total_length = round(sum(seg_nominal_lengths), 6)
                max_seg_od = max(
                    float(val_d)
                    for d_s in segment_diameters
                    for m_s in (extract_rotational_callout_metadata(d_s.get("text") or ""),)
                    for val_d in (m_s.get("start_diameter"), m_s.get("end_diameter"), d_s.get("nominal"))
                    if val_d is not None and float(val_d) > 0
                )
                outer_feat["diameter"] = max_seg_od
                od_val = max_seg_od
                outer_feat["length"] = total_length
                length_val = total_length
                outer_feat["length_source_text"] = (
                    str(length_dim["text"])
                    if length_dim is not None and abs(total_length - float(length_dim["nominal"])) <= 1e-3
                    else " + ".join(str(d["text"]) for d in ordered_lengths)
                )
                cursor_seg_z = 0.0
                for index, (len_dim, dia_dim, seg_len_val) in enumerate(zip(ordered_lengths, segment_diameters, seg_nominal_lengths), start=1):
                    used_station_diam_objs.append(dia_dim)
                    if not len_dim.get("_is_inline_len") and len_dim.get("id") is not None:
                        paired_lin_ids.add(len_dim.get("id"))
                    z0_s = round(cursor_seg_z, 6)
                    z1_s = round(cursor_seg_z + float(seg_len_val), 6)
                    cursor_seg_z = z1_s
                    d_meta = extract_rotational_callout_metadata(dia_dim.get("text") or "")
                    is_tap_seg = bool(d_meta.get("is_taper") or dia_dim.get("cls") == "taper_dim")
                    if is_tap_seg:
                        d0_s = float(d_meta.get("start_diameter") if d_meta.get("start_diameter") is not None else dia_dim["nominal"])
                        d1_s = float(d_meta.get("end_diameter")) if d_meta.get("end_diameter") is not None else None
                        if d1_s is None and d_meta.get("taper_angle_deg") is not None and d_meta.get("taper_direction") in ("converging", "diverging"):
                            dd_t = 2.0 * float(seg_len_val) * math.tan(math.radians(float(d_meta["taper_angle_deg"])))
                            d1_s = round(d0_s - dd_t, 6) if d_meta["taper_direction"] == "converging" else round(d0_s + dd_t, 6)
                        ang_s = d_meta.get("taper_angle_deg")
                        if ang_s is None and d1_s is not None and seg_len_val > 0:
                            ang_s = round(math.degrees(math.atan2(abs(d0_s - d1_s) / 2.0, float(seg_len_val))), 4)
                        seg_d_main = max(d0_s, d1_s) if d1_s is not None else d0_s
                        features.append(
                            {
                                "type": "taper",
                                "diameter": seg_d_main,
                                "start_diameter": d0_s,
                                "end_diameter": d1_s,
                                "taper_angle_deg": ang_s,
                                "z_start": z0_s,
                                "z_end": z1_s,
                                "length": seg_len_val,
                                "sequence": index,
                                "unit": sheet_unit,
                                **_provenance(dia_dim, dia_dim.get("view")),
                                "length_source_dim_id": None if len_dim.get("_is_inline_len") else len_dim.get("id"),
                                "length_source_text": len_dim.get("text"),
                                "length_source_view_assignment": len_dim.get("view_assignment"),
                                "length_source_page": (len_dim.get("view") or {}).get("page"),
                                "length_source_view_label": (len_dim.get("view") or {}).get("label"),
                            }
                        )
                    else:
                        features.append(
                            {
                                "type": "shaft_segment",
                                "diameter": dia_dim["nominal"],
                                "z_start": z0_s,
                                "z_end": z1_s,
                                "length": seg_len_val,
                                "sequence": index,
                                "unit": sheet_unit,
                                **_provenance(dia_dim, dia_dim.get("view")),
                                "length_source_dim_id": None if len_dim.get("_is_inline_len") else len_dim.get("id"),
                                "length_source_text": len_dim.get("text"),
                                "length_source_view_assignment": len_dim.get("view_assignment"),
                                "length_source_page": (len_dim.get("view") or {}).get("page"),
                                "length_source_view_label": (len_dim.get("view") or {}).get("label"),
                            }
                        )

    # 2. Classify internal features (preferring section views when available!)
    has_shaft_segments = any(f.get("type") in ("shaft_segment", "taper") for f in features)
    if used_explicit_stations:
        smaller_diams = [
            d for d in safe_diam_dims
            if d.get("id") not in explicit_ids
            and not is_taper_callout(d.get("text", ""))
            and d["nominal"] < od_val - 1e-4
        ]
    elif has_shaft_segments:
        used_od_identities = {id(d) for d in used_station_diam_objs}
        used_od_ids = {d.get("id") for d in used_station_diam_objs if d.get("id") is not None}
        station_ods = [
            float(val)
            for f in features
            if f.get("type") in ("shaft_segment", "taper")
            for val in (f.get("diameter"), f.get("start_diameter"), f.get("end_diameter"))
            if val is not None and float(val) > 0
        ]
        min_station_od = min(station_ods) if station_ods else float(od_val)
        smaller_diams = [
            d for d in safe_diam_dims
            if id(d) not in used_od_identities
            and (d.get("id") is None or d.get("id") not in used_od_ids)
            and d is not od_dim
            and not is_taper_callout(d.get("text", ""))
            and d["nominal"] < od_val - 1e-4
            and (
                d["nominal"] < min_station_od - 1e-4
                or d["view_type"] == "section"
                or bool(_THRU_RE.search(d["text"]))
                or bool(_CBORE_RE.search(d["text"]))
                or bool(_DEPTH_EXTRACT_RE.search(d["text"]))
                or (d.get("parsed") or {}).get("depth") is not None
                or bool((d.get("parsed") or {}).get("thru"))
            )
        ]
    else:
        smaller_diams = [d for d in safe_diam_dims if d is not od_dim and d["nominal"] < od_val - 1e-4]
    # Deduplicate identical inner diameters reported across both end view & section view (prefer section view provenance!)
    inner_by_val: dict[float, dict[str, Any]] = {}
    for d in smaller_diams:
        key = round(d["nominal"], 3)
        prev = inner_by_val.get(key)
        if prev is None or (d["view_type"] == "section" and prev["view_type"] != "section"):
            inner_by_val[key] = d
    unique_smaller = sorted(inner_by_val.values(), key=lambda d: d["nominal"])
    non_detail_smaller = [d for d in unique_smaller if d["view_type"] != "detail"]

    # Exclude detail-view small tolerances/chamfers and gage-ball ODs from false counterbore depth matching
    is_pulley_or_cap_family = str((part_cls_info or {}).get("component_family") or "").lower() in ("pulley", "dust_cap")
    gage_ball_texts = " ".join(str(x.get("text") or "") for x in dims).upper()
    has_gage_ball_cue = bool(re.search(r"\bOVER\s*(?:Ø|DIA)?\s*\d+(?:\.\d+)?\s*BALL", gage_ball_texts))

    depth_candidates = [
        d for d in safe_lin_dims
        if d is not length_dim
        and d.get("id") not in paired_lin_ids
        and (d.get("view_type") != "detail" or _CBORE_RE.search(d["text"]) or d["cls"] == "depth")
        and not re.search(r"\b(?:PITCH|BALL|MIN\.?|MAX\.?)\b", d["text"], re.I)
        and (
            d["cls"] == "depth"
            or _CBORE_RE.search(d["text"])
            or (
                length_val is not None
                and d["nominal"] <= 0.35 * length_val
                and (d["qty"] >= 2 or sheet_unit != "mm" or d["nominal"] > 0.35)
                and not (is_pulley_or_cap_family and d.get("view_type") == "detail")
            )
        )
    ]

    used_depth_ids: set[Any] = set()
    used_detail_lin_ids: set[Any] = set()
    cbore_entries: list[dict[str, Any]] = []
    thru_candidates: list[dict[str, Any]] = []
    step_candidates: list[dict[str, Any]] = []
    blind_bore_entries: list[dict[str, Any]] = []
    detail_internal_holes: list[dict[str, Any]] = []

    part_family = str((part_cls_info or {}).get("component_family") or "").lower()
    ev_blob = " ".join(str(x) for x in ((part_cls_info or {}).get("evidence") or []))
    hollow_part_clue = (
        bool(re.search(r"\b(?:SPACER|SLEEVE|BUSHING|COLLAR|RING|WASHER|CONCENTRIC)\b", ev_blob, re.I))
        or part_family in ("bush_sleeve", "sleeve", "spacer", "bushing", "pulley", "dust_cap", "flange", "hex_nut")
    )
    is_shaft_family = part_family in ("shaft", "stepped_shaft", "pin", "bolt") and not hollow_part_clue
    has_multi_qty_diam = any(x["qty"] >= 2 or _CBORE_RE.search(x["text"]) for x in unique_smaller)

    for d in unique_smaller:
        in_section = (d["view_type"] == "section") or not has_section
        has_inline_depth = _CBORE_FEATURE_RE.search(d["text"])
        m_dp = _DEPTH_EXTRACT_RE.search(d["text"])

        if has_inline_depth and m_dp:
            cbore_entries.append({
                "dim": d,
                "depth": float(m_dp.group(1)),
                "depth_dim": d,
            })
            continue

        parsed_depth = (d.get("parsed") or {}).get("depth")
        explicit_blind_depth = (
            float(parsed_depth)
            if parsed_depth is not None and not _THRU_RE.search(d["text"])
            else (float(m_dp.group(1)) if m_dp and not _THRU_RE.search(d["text"]) else None)
        )
        if explicit_blind_depth is not None and explicit_blind_depth > 0:
            blind_bore_entries.append({"dim": d, "depth": explicit_blind_depth})
            continue

        # Distinguish internal bores/counterbores from external stepped ODs & ISO external shaft fits (m6, h6, g6)
        is_iso_shaft_fit = bool(_ISO_EXTERNAL_SHAFT_FIT_RE.search(d["text"])) and not bool(_CBORE_RE.search(d["text"]))
        is_iso_bore_fit = bool(_ISO_INTERNAL_BORE_FIT_RE.search(d["text"]))
        is_explicit_thru = (
            (bool(_THRU_RE.search(d["text"])) or bool((d.get("parsed") or {}).get("thru")))
            and not _CBORE_FEATURE_RE.search(d["text"])
        )
        is_small_detail_hole = (
            d["view_type"] == "detail"
            and not is_iso_shaft_fit
            and not _CBORE_RE.search(d["text"])
            and od_val > 0
            and float(d["nominal"]) < 0.35 * float(od_val)
        )
        if is_iso_shaft_fit:
            step_candidates.append(d)
            continue
        if is_small_detail_hole:
            # Preserve internal detail-view drill/lubrication holes as internal holes rather than external steps
            matched_det_dp = None
            det_cands = [
                ld for ld in safe_lin_dims
                if ld is not length_dim
                and ld.get("id") not in used_depth_ids
                and ld.get("id") not in used_detail_lin_ids
                and ld.get("id") not in paired_lin_ids
                and ld.get("view_id") == d.get("view_id")
                and (length_val is None or ld["nominal"] < 0.45 * float(length_val))
                and ld["nominal"] > 0.25 * float(d["nominal"])
            ]
            if len(det_cands) == 1:
                matched_det_dp = det_cands[0]
                if matched_det_dp.get("id") is not None:
                    used_detail_lin_ids.add(matched_det_dp.get("id"))
            detail_internal_holes.append({"dim": d, "depth_dim": matched_det_dp})
            continue

        # On solid stepped_shaft/shaft/bolt parts without hollow/bore keywords, require explicit cbore/depth/bore-fit cue
        allow_multi_step_cbore = (
            bool(_CBORE_RE.search(d["text"]))
            or is_iso_bore_fit
            or hollow_part_clue
            or (not is_shaft_family and len(non_detail_smaller) >= 2)
        )
        can_match_cbore = (not is_explicit_thru) and allow_multi_step_cbore

        # Check matching qty=2 / section shallow depth dim for counterbore!
        matched_depth = None
        if can_match_cbore and (in_section or d["qty"] >= 2 or (len(unique_smaller) >= 2 and d != unique_smaller[0])):
            # Prefer depth with identical qty (e.g. 2x Ø17.5 with 2x 3)
            for dep in depth_candidates:
                if dep.get("id") in used_depth_ids and dep.get("id") is not None:
                    continue
                if d["qty"] >= 2 and dep["qty"] == d["qty"]:
                    matched_depth = dep
                    break
            # Secondary match: explicit depth/cbore keyword in same section view when multiple inner diameters exist
            if matched_depth is None and (d["qty"] >= 2 or len(unique_smaller) >= 2) and in_section:
                for dep in depth_candidates:
                    if dep.get("id") in used_depth_ids and dep.get("id") is not None:
                        continue
                    if dep["qty"] >= 2 and d["qty"] != dep["qty"]:
                        continue
                    if dep["view_id"] == d["view_id"] and (
                        dep["cls"] == "depth"
                        or _CBORE_RE.search(dep["text"])
                        or ((not is_shaft_family or is_iso_bore_fit) and len(unique_smaller) >= 2 and d is not unique_smaller[0])
                    ):
                        matched_depth = dep
                        break

        smallest_end_bore = (
            d is unique_smaller[0]
            and d["qty"] == 1
            and d["view_type"] != "detail"
            and (
                not is_shaft_family
                or is_explicit_thru
                or is_iso_bore_fit
                or bool(re.search(r"\b(?:BORE|I\.?D\.?)\b", f"{d['text']} {d.get('notes') or ''}", re.I))
            )
            and (
                in_section
                or (has_section and (hollow_part_clue or has_multi_qty_diam or d["view_type"] == "front"))
            )
        )
        if is_pulley_or_cap_family and d.get("view_type") == "detail" and not _CBORE_RE.search(d["text"]):
            # Detail-view diameters on pulleys (e.g. gage ball Ø60.99 or nose radii) are external groove features, never internal bores
            step_candidates.append(d)
            continue
        if matched_depth is not None:
            if matched_depth.get("id") is not None:
                used_depth_ids.add(matched_depth.get("id"))
            cbore_entries.append({"dim": d, "depth": matched_depth["nominal"], "depth_dim": matched_depth})
        elif _THRU_RE.search(d["text"]) or smallest_end_bore:
            thru_candidates.append(d)
        elif d["qty"] >= 2 and in_section and can_match_cbore and (hollow_part_clue or bool(_CBORE_RE.search(d["text"])) or is_iso_bore_fit):
            # Explicit 2x internal/end diameter without matched depth -> counterbore with missing depth warning
            cbore_entries.append({"dim": d, "depth": None, "depth_dim": None})
        elif in_section and not has_section and (
            not is_shaft_family
            or is_explicit_thru
            or is_iso_bore_fit
            or bool(re.search(r"\b(?:BORE|I\.?D\.?)\b", f"{d['text']} {d.get('notes') or ''}", re.I))
        ):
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

    # Emit explicit blind bores only when a positive depth is present.
    for blind in blind_bore_entries:
        d = blind["dim"]
        features.append(
            {
                "type": "blind_hole",
                "diameter": d["nominal"],
                "depth": blind["depth"],
                "at": "top",
                "qty": d["qty"],
                "unit": sheet_unit,
                **_provenance(d, d.get("view")),
            }
        )

    # Emit counterbores
    for cb in cbore_entries:
        d = cb["dim"]
        dep_val = cb["depth"]
        qty = d["qty"]
        at = "both_ends" if qty == 2 else ("top" if qty == 1 else f"{qty}_locations")
        feat_cb: dict[str, Any] = {
            "type": "counterbore",
            "diameter": d["nominal"],
            "depth": dep_val,
            "qty": qty,
            "at": at,
            "unit": sheet_unit,
            **_provenance(d, d.get("view")),
        }
        if cb["depth_dim"] is not None:
            feat_cb["depth_source_dim_id"] = cb["depth_dim"].get("id")
            feat_cb["depth_source_text"] = cb["depth_dim"].get("text")
            feat_cb["depth_source_view_assignment"] = cb["depth_dim"].get("view_assignment")
            feat_cb["depth_source_page"] = (cb["depth_dim"].get("view") or {}).get("page")
            feat_cb["depth_source_view_label"] = (cb["depth_dim"].get("view") or {}).get("label")
        if dep_val is None:
            warnings.append(f"Counterbore Ø{d['nominal']:g} ({qty}x) is missing explicit depth dimension.")
        features.append(feat_cb)

    # Preserve internal detail-view holes as internal hole/blind_hole features (never external OD steps)
    for dh in detail_internal_holes:
        d = dh["dim"]
        dep_d = dh["depth_dim"]
        dep_val = dep_d["nominal"] if dep_d is not None else None
        if dep_val is not None:
            feat_dh: dict[str, Any] = {
                "type": "blind_hole",
                "diameter": d["nominal"],
                "depth": dep_val,
                "at": "detail",
                "qty": d["qty"],
                "internal_detail_hole": True,
                "needs_review": True,
                "geometry_status": "needs_review",
                "unit": sheet_unit,
                **_provenance(d, d.get("view")),
                "depth_source_dim_id": dep_d.get("id"),
                "depth_source_text": dep_d.get("text"),
                "depth_source_view_id": dep_d.get("view_id"),
            }
            warnings.append(
                f"Detail view hole Ø{d['nominal']:g} (depth {dep_val:g} {sheet_unit}) preserved as internal blind hole for review; excluded from external shaft steps."
            )
            features.append(feat_dh)
        else:
            features.append(
                {
                    "type": "hole",
                    "diameter": d["nominal"],
                    "through": None,
                    "depth": None,
                    "at": "detail",
                    "qty": d["qty"],
                    "internal_detail_hole": True,
                    "needs_review": True,
                    "geometry_status": "needs_review",
                    "unit": sheet_unit,
                    **_provenance(d, d.get("view")),
                }
            )
            warnings.append(
                f"Detail view hole Ø{d['nominal']:g} preserved as internal hole for review (missing explicit depth/position); excluded from external shaft steps."
            )

    # Emit external OD steps (if any smaller non-bore diameter + step length exists on non-segmented cylinders)
    if not used_explicit_stations and not has_shaft_segments:
        unused_steps = [
            ld for ld in safe_lin_dims
            if ld is not length_dim
            and ld.get("id") not in used_depth_ids
            and ld.get("id") not in used_detail_lin_ids
            and ld.get("id") not in paired_lin_ids
            and not _CBORE_RE.search(ld["text"])
            and length_val is not None
            and 0.0 < ld["nominal"] < length_val - 1e-3
        ]
        # Prefer unambiguous matching-view step lengths; avoid arbitrary cross-view fallback when ambiguous
        for idx_s, sd in enumerate(step_candidates):
            same_view_unused = [u for u in unused_steps if u.get("view_id") == sd.get("view_id")]
            step_dim = None
            if len(same_view_unused) == 1:
                step_dim = same_view_unused[0]
            elif same_view_unused and not ambiguous_rot_dims:
                step_dim = same_view_unused[0]
            elif unused_steps and not ambiguous_rot_dims:
                step_dim = unused_steps[0]
            if step_dim is not None and step_dim in unused_steps:
                unused_steps.remove(step_dim)
            step_len = step_dim["nominal"] if step_dim is not None else None
            if step_len is None:
                warnings.append(f"Step diameter Ø{sd['nominal']:g} missing associated axial shoulder length.")
            features.append(
                {
                    "type": "step",
                    "diameter": sd["nominal"],
                    "length": step_len,
                    "qty": sd["qty"],
                    "unit": sheet_unit,
                    **_provenance(sd, sd.get("view")),
                    **(
                        {
                            "length_source_dim_id": step_dim.get("id"),
                            "length_source_text": step_dim.get("text"),
                            "length_source_view_assignment": step_dim.get("view_assignment"),
                            "length_source_page": (step_dim.get("view") or {}).get("page"),
                            "length_source_view_label": (step_dim.get("view") or {}).get("label"),
                        }
                        if step_dim is not None
                        else {}
                    ),
                }
            )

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

    for groove in groove_dims:
        g_txt = groove["text"]
        if re.search(r"\bO[\s-]*RING\b", g_txt, re.I):
            groove_kind = "o_ring_groove"
        elif re.search(r"\b(?:SNAP[\s-]*RING|CIRCLIP)\b", g_txt, re.I):
            groove_kind = "snap_ring_groove"
        elif re.search(r"\bBELT\b", g_txt, re.I):
            groove_kind = "belt_groove"
        elif re.search(r"\bUNDERCUT\b", g_txt, re.I):
            groove_kind = "undercut"
        else:
            groove_kind = "v_groove"
        width_match = _V_GROOVE_WIDTH_RE.search(g_txt)
        depth_match = _V_GROOVE_DEPTH_RE.search(g_txt)
        position_match = _V_GROOVE_POSITIONS_RE.search(g_txt)
        if (not width_match or not depth_match) and groove_kind != "v_groove":
            m_g_wxd = re.search(r"(\d+(?:\.\d+)?)\s*[x×X]\s*(\d+(?:\.\d+)?)", g_txt)
            if m_g_wxd and not width_match and not depth_match:
                class _M:
                    def __init__(self, v: str):
                        self._v = v
                    def group(self, _: int) -> str:
                        return self._v
                width_match = _M(m_g_wxd.group(1))
                depth_match = _M(m_g_wxd.group(2))
        if not width_match or not depth_match or not position_match:
            if groove_kind == "v_groove":
                warnings.append(
                    f"V-groove callout {g_txt!r} needs explicit WIDTH, DEPTH, and Z/POSITION values; not used in CAD."
                )
            else:
                source_unit = _norm_unit(groove.get("source_unit"), sheet_unit)
                features.append(
                    {
                        "type": "groove",
                        "groove_kind": groove_kind,
                        "width": _to_unit(float(width_match.group(1)), source_unit, sheet_unit) if width_match else None,
                        "depth": _to_unit(float(depth_match.group(1)), source_unit, sheet_unit) if depth_match else None,
                        "positions": [],
                        "qty": int(groove.get("qty") or 1),
                        "needs_review": True,
                        "geometry_status": "needs_review",
                        "unit": sheet_unit,
                        **_provenance(groove, groove.get("view")),
                    }
                )
                warnings.append(
                    f"Groove callout {g_txt!r} ({groove_kind}) lacks explicit WIDTH/DEPTH/Z position; retained as needs_review."
                )
            continue

        position_text = position_match.group(0).split("=", 1)[-1].split(":", 1)[-1]
        position_values = [
            float(value)
            for value in re.findall(r"\d+(?:\.\d+)?|\.\d+", position_text)
        ]
        if not position_values:
            warnings.append(f"V-groove callout {g_txt!r} has no usable axial position; not used in CAD.")
            continue

        qty_match = re.match(r"^\s*(\d+)\s*[x×]", g_txt, re.IGNORECASE)
        declared_qty = int(qty_match.group(1)) if qty_match else int(groove.get("qty") or 1)
        if declared_qty != len(position_values):
            warnings.append(
                f"V-groove callout specifies {declared_qty} groove(s) but {len(position_values)} explicit axial position(s); not used in CAD."
            )
            continue

        source_unit = _norm_unit(groove.get("source_unit"), sheet_unit)
        feature: dict[str, Any] = {
            "type": "v_groove",
            "groove_kind": groove_kind,
            "width": _to_unit(float(width_match.group(1)), source_unit, sheet_unit),
            "depth": _to_unit(float(depth_match.group(1)), source_unit, sheet_unit),
            "positions": [_to_unit(value, source_unit, sheet_unit) for value in position_values],
            "qty": declared_qty,
            "unit": sheet_unit,
            **_provenance(groove, groove.get("view")),
        }
        if len(position_values) == 1:
            feature["center_z"] = feature["positions"][0]
        features.append(feature)

    # Poly-V (PK) pulley groove spec detection from Detail B / Section dimensions (SAE J1459 / pitch + angle)
    if part_family == "pulley" and not any(f.get("type") in ("v_groove", "groove") for f in features):
        pitch_cands = [
            d for d in safe_lin_dims
            if d["qty"] >= 2 and 2.1 <= float(d["nominal"]) <= 5.5
            and d.get("view_type") in ("detail", "section", "front")
            and "diam" not in d["cls"]
        ]
        poly_pitch_dim = max(pitch_cands, key=lambda d: (int(d["qty"]), -float(d["nominal"])), default=None)
        angle_cands = [
            d for d in dims
            if "diam" not in d["cls"]
            and not d["text"].lstrip().startswith(("Ø", "⌀", "ø", "∅"))
            and d["qty"] >= 2 and 30.0 <= float(d["nominal"]) <= 45.0
            and ("#" in d["text"] or "°" in d["text"] or d["cls"] == "angle_dim")
        ]
        poly_angle_dim = max(angle_cands, key=lambda d: int(d["qty"]), default=None)
        if poly_pitch_dim is not None and poly_angle_dim is not None:
            pv_pitch = float(poly_pitch_dim["nominal"])
            pv_angle = float(poly_angle_dim["nominal"])
            pv_qty = max(int(poly_angle_dim["qty"]), int(poly_pitch_dim["qty"]) + 1)
            pv_gage = next(
                (
                    d for d in safe_diam_dims
                    if d is not od_dim
                    and d.get("view_type") == "detail"
                    and 0.70 * float(od_val) <= float(d["nominal"]) < float(od_val)
                ),
                None,
            )
            # Check explicit gage-ball diameter callout in notes/chars (never fabricate ball diameter!)
            m_ball = re.search(r"\bOVER\s*(?:Ø|⌀|DIA\.?)?\s*(\d+(?:\.\d+)?)\s*BALL", f"{gage_ball_texts} {' '.join(note_texts)}", re.I)
            ball_d = float(m_ball.group(1)) if m_ball else None
            if pv_gage is not None and ball_d is not None and length_val is not None and pv_qty * pv_pitch < float(length_val):
                # Deterministic SAE J1459 V-groove geometry from verified OD, gage M_b, ball_d, and pitch
                half_a = math.radians(pv_angle / 2.0)
                ball_center_r = (float(pv_gage["nominal"]) - ball_d) / 2.0
                root_r = ball_center_r - (ball_d / 2.0) / math.sin(half_a)
                pv_depth = round(max(0.5, float(od_val) / 2.0 - root_r), 4)
                pv_width = round(min(pv_pitch * 0.92, 2.0 * pv_depth * math.tan(half_a) + 0.4), 4)
                start_z = (float(length_val) - (pv_qty - 1) * pv_pitch) / 2.0
                pv_positions = [round(start_z + i * pv_pitch, 4) for i in range(pv_qty)]
                features.append(
                    {
                        "type": "v_groove",
                        "groove_kind": "v_groove",
                        "geometry_source": "sae_j1459_gage_ball",
                        "width": pv_width,
                        "depth": pv_depth,
                        "pitch": pv_pitch,
                        "angle_deg": pv_angle,
                        "positions": pv_positions,
                        "qty": pv_qty,
                        "unit": sheet_unit,
                        **_provenance(poly_pitch_dim, poly_pitch_dim.get("view")),
                    }
                )
            else:
                features.append(
                    {
                        "type": "groove",
                        "groove_kind": "poly_v_groove",
                        "pitch": pv_pitch,
                        "angle_deg": pv_angle,
                        "width": None,
                        "depth": None,
                        "positions": [],
                        "qty": pv_qty,
                        "gage_diameter": float(pv_gage["nominal"]) if pv_gage else None,
                        "needs_review": True,
                        "geometry_status": "needs_review",
                        "unit": sheet_unit,
                        **_provenance(poly_pitch_dim, poly_pitch_dim.get("view")),
                    }
                )
                warnings.append(
                    f"Poly-V pulley specification ({pv_qty}x {pv_angle:g}° @ pitch {pv_pitch:g} {sheet_unit}) lacks explicit gage-ball diameter / groove depth for CAD cutting; flagged for review."
                )

    # Taper-angle check on pins/shafts: never report clean single-cylinder success when taper angle exists unmodeled
    if part_family in ("pin", "shaft", "stepped_shaft") and not any(f.get("type") == "taper" for f in features):
        unmodeled_tapers = [
            a for a in angle_dims
            if 0.5 <= float(a["nominal"]) <= 25.0
            and not re.search(r"\bCHAMFER\b", a["text"], re.I)
            and a.get("view_type") != "detail"
        ]
        if unmodeled_tapers:
            ang_txt = ", ".join(f"{float(a['nominal']):g}°" for a in unmodeled_tapers[:3])
            warnings.append(
                f"Detected explicit taper angle(s) ({ang_txt}) not resolved into conical taper stations; untapered cylinder requires review."
            )
            if profile_out is not None:
                profile_out["incomplete_taper_geometry"] = True

    # Turned flange PCD bolt patterns & structural flange metadata
    pcd_dims_turned = [d for d in dims if d["cls"] == "pitch_circle_dim"]
    for pcd_d in pcd_dims_turned:
        parsed_pcd = pcd_d.get("parsed") or {}
        hole_diameter = parsed_pcd.get("hole_diameter")
        if hole_diameter is None:
            continue
        p_qty = max(1, int(pcd_d["qty"]))
        p_notes = str(pcd_d.get("notes") or "")
        explicit_pos = _parse_explicit_positions(pcd_d["text"], p_notes)
        center_pos: Optional[list[float]] = explicit_pos[0] if explicit_pos else None
        if center_pos is None and part_family in ("flange", "pulley"):
            # Turned flanges/pulleys are concentric about rotational axis [0.0, 0.0]
            center_pos = [0.0, 0.0]
        if center_pos is not None:
            pcd_r = 0.5 * float(pcd_d["nominal"])
            pts_list = [
                [round(center_pos[0] + pcd_r * math.cos(2.0 * math.pi * i / p_qty), 3),
                 round(center_pos[1] + pcd_r * math.sin(2.0 * math.pi * i / p_qty), 3)]
                for i in range(p_qty)
            ]
        else:
            pts_list = []
        features.append(
            {
                "type": "hole_pattern",
                "hole_diameter": _to_unit(float(hole_diameter), pcd_d["source_unit"], sheet_unit),
                "pitch_circle_diameter": pcd_d["nominal"],
                "qty": p_qty,
                "position": center_pos,
                "positions": pts_list,
                "needs_review": center_pos is None,
                "geometry_status": "specified" if center_pos is not None else "needs_review",
                "through": bool(_THRU_RE.search(pcd_d["text"]) or parsed_pcd.get("thru")),
                "unit": sheet_unit,
                **_provenance(pcd_d, pcd_d.get("view")),
            }
        )
    if part_family == "flange":
        outer_f = next((f for f in features if f.get("type") == "outer_cylinder"), None)
        if outer_f is not None:
            outer_f["subtype"] = "flange"
            outer_f["flange"] = {
                "outer_diameter": outer_f.get("diameter"),
                "flange_thickness": outer_f.get("length"),
                "bore_diameter": thru_candidates[0]["nominal"] if thru_candidates else None,
                "bolt_circle_count": sum(int(f.get("qty") or 0) for f in features if f.get("type") == "hole_pattern"),
            }

    _assign_extracted_feature_ids(features)
    if profile_out is not None:
        if explicit_prof is not None:
            explicit_prof["warnings"] = list(dict.fromkeys([*warnings, *(explicit_prof.get("warnings") or [])]))
            profile_out.update(explicit_prof)
        else:
            profile_out.update(
                assemble_rotational_profile_summary(
                    sheet_unit=sheet_unit,
                    features=features,
                    dim_by_id=dim_by_id,
                    reconcile_info=reconcile_info,
                    ambiguous_dimensions=ambiguous_rot_dims,
                    extra_warnings=warnings,
                    total_axial_length=length_val if not used_explicit_stations else None,
                    verified_silhouette=verified_sil,
                    silhouette_corroboration=sil_corr_result,
                )
            )
        val_info = profile_out.get("validation") or {}
        invalid_profile = (not val_info.get("ordering_valid", True)) or (not val_info.get("boundary_valid", True))
        excluded_seg_ids = {
            st.get("feature_id")
            for st in (profile_out.get("stations") or [])
            if st.get("excluded_from_auto_build")
            and (
                st.get("feature_type") in ("shaft_segment", "taper")
                or st.get("station_status") in ("conflict", "invalid_order")
                or invalid_profile
            )
            and st.get("feature_id") is not None
        }
        if invalid_profile or excluded_seg_ids:
            removed_any = False
            filtered_feats: list[dict[str, Any]] = []
            for feat in features:
                ftype = feat.get("type")
                fid = feat.get("feature_id")
                if ftype in ("shaft_segment", "taper", "outer_cylinder") and (invalid_profile or fid in excluded_seg_ids):
                    removed_any = True
                    continue
                filtered_feats.append(feat)
            if removed_any:
                features = filtered_feats
                warnings.append(
                    "Excluded invalid or conflicting rotational station(s) from automatic CAD reconstruction; manual review required."
                )
        if ambiguous_rot_dims:
            val_info["manual_review_required"] = True
            profile_out["manual_review_required"] = True
        if part_family == "stepped_shaft" and len({round(float(d["nominal"]), 4) for d in safe_diam_dims}) >= 2 and not has_shaft_segments:
            val_info["manual_review_required"] = True
            profile_out["manual_review_required"] = True
            profile_out["incomplete_stepped_profile"] = True
            reasons = list(profile_out.get("manual_review_reasons") or [])
            msg_step = "Stepped shaft could not resolve axial stations cleanly; prevented silent collapse into generic straight cylinder."
            if msg_step not in reasons:
                reasons.append(msg_step)
            profile_out["manual_review_reasons"] = reasons
        if profile_out.get("incomplete_taper_geometry"):
            val_info["manual_review_required"] = True
            profile_out["manual_review_required"] = True
        warnings = list(dict.fromkeys([*warnings, *(profile_out.get("warnings") or [])]))

    return features, warnings


def _extract_prismatic_features(
    dims: list[dict[str, Any]],
    views: Sequence[dict[str, Any]],
    gray: Any,
    sheet_unit: str,
    part_cls_info: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build ordered pure value-based CAD features for a PRISMATIC plate/block part."""
    features: list[dict[str, Any]] = []
    warnings: list[str] = []

    part_family = str((part_cls_info or {}).get("component_family") or "").lower()

    # Separate explicit value-based SLOT / KEYWAY / POCKET / RECESS / STEP / BOSS / HEX entries from Editable Table
    explicit_cutout_ids: set[Any] = set()
    explicit_slots_parsed: list[tuple[dict[str, Any], float, float, Optional[float], str]] = []
    explicit_pockets_parsed: list[tuple[dict[str, Any], str, float, float, Optional[float], str]] = []
    explicit_recesses_parsed: list[tuple[dict[str, Any], float, Optional[float]]] = []
    explicit_bosses_parsed: list[tuple[dict[str, Any], float, Optional[float]]] = []
    hex_profile_spec: Optional[dict[str, Any]] = None
    rect_override = False
    for idx_d, d in enumerate(dims):
        txt = str(d.get("text") or "")
        m_hx = _VAL_HEX_RE.search(txt)
        if m_hx:
            is_af = bool(m_hx.group("af") or m_hx.group("af2"))
            val_hx = float(d["nominal"]) if d.get("nominal") else float(m_hx.group(1) or m_hx.group(2))
            circum_d = val_hx * 2.0 / math.sqrt(3.0) if is_af else val_hx
            hex_profile_spec = {"across_flats": is_af, "circum_diameter": round(circum_d, 4), "size": val_hx}
        if _VAL_RECT_RE.search(txt):
            rect_override = True
        m_bs = _VAL_BOSS_RE.search(txt)
        if m_bs:
            g_dia = m_bs.group(1) or m_bs.group(4)
            g_h = m_bs.group(2) or m_bs.group(3) or m_bs.group(5)
            b_dia = float(d["nominal"]) if (d.get("nominal") and float(d["nominal"]) > 0) else float(g_dia)
            b_h = float(g_h) if g_h else None
            explicit_bosses_parsed.append((d, b_dia, b_h))
            explicit_cutout_ids.add(d.get("id") or f"idx_{idx_d}")
            continue
        m_sl = _VAL_SLOT_RE.search(txt)
        if m_sl:
            sl_l = float(m_sl.group(1) or m_sl.group(4))
            sl_w = float(m_sl.group(2) or m_sl.group(5))
            sl_dep_raw = m_sl.group(3) or m_sl.group(6)
            sl_dep = float(sl_dep_raw) if sl_dep_raw else None
            sl_sub = "keyway" if re.search(r"\bKEY(?:WAY|SEAT)\b", txt, re.I) else "slot"
            explicit_slots_parsed.append((d, max(sl_l, sl_w), min(sl_l, sl_w), sl_dep, sl_sub))
            explicit_cutout_ids.add(d.get("id") or f"idx_{idx_d}")
            continue
        m_pk = _VAL_POCKET_RE.search(txt)
        if m_pk:
            pk_l = float(m_pk.group(1) or m_pk.group(4))
            pk_w = float(m_pk.group(2) or m_pk.group(5))
            pk_dep_raw = m_pk.group(3) or m_pk.group(6)
            pk_dep = float(pk_dep_raw) if pk_dep_raw else None
            pk_sub = "recess" if re.search(r"\bRECESS\b", txt, re.I) else "pocket"
            explicit_pockets_parsed.append((d, "pocket", pk_l, pk_w, pk_dep, pk_sub))
            explicit_cutout_ids.add(d.get("id") or f"idx_{idx_d}")
            continue
        m_rc = _VAL_RECESS_CIRC_RE.search(txt)
        if m_rc and re.search(r"\bRECESS\b", txt, re.I):
            rc_dia = float(m_rc.group(1) or m_rc.group(2))
            rc_dep = float(m_rc.group(3)) if m_rc.group(3) else None
            explicit_recesses_parsed.append((d, rc_dia, rc_dep))
            explicit_cutout_ids.add(d.get("id") or f"idx_{idx_d}")
            continue
        m_st = _VAL_STEP_RE.search(txt)
        if m_st:
            explicit_pockets_parsed.append(
                (d, "step", float(m_st.group(1)), float(m_st.group(2)), float(m_st.group(3)) if m_st.group(3) else None, "step")
            )
            explicit_cutout_ids.add(d.get("id") or f"idx_{idx_d}")

    lin_dims = sorted(
        [
            d for idx_d, d in enumerate(dims)
            if d["cls"] in ("linear", "linear_dim")
            and not _CBORE_RE.search(d["text"])
            and (d.get("id") or f"idx_{idx_d}") not in explicit_cutout_ids
        ],
        key=lambda d: -d["nominal"],
    )
    depth_dims = [d for d in dims if d["cls"] == "depth"]
    diam_dims = [
        d for idx_d, d in enumerate(dims)
        if "diam" in d["cls"] and (d.get("id") or f"idx_{idx_d}") not in explicit_cutout_ids
    ]
    cham_dims = [d for d in dims if "chamfer" in d["cls"]]
    fillet_dims = [d for d in dims if "radius" in d["cls"] or "fillet" in d["cls"]]

    # Explicit role overrides ("L 120", "W 80", "THICKNESS 10", "T 17", "10 THK") win immediately when present
    explicit_len = [d for d in lin_dims if (d.get("parsed") or {}).get("role_axis") == "length"]
    explicit_wid = [d for d in lin_dims if (d.get("parsed") or {}).get("role_axis") == "width"]
    explicit_thk = [
        d for d in lin_dims
        if (d.get("parsed") or {}).get("is_thickness") or (d.get("parsed") or {}).get("role_axis") == "thickness"
    ]

    # Compute elevation-vertical dims from Side/Section BEFORE cross-view dedup strips matching heights (e.g. 30 in Front & Side)
    all_tagged_lins: list[dict[str, Any]] = []
    distinct_vals: list[dict[str, Any]] = []
    seen_axis_vals: set[tuple[Any, float, Any]] = set()
    for d_idx, d in enumerate(lin_dims):
        bb = d.get("bbox")
        v = d.get("view") or {}
        vb = v.get("bbox")
        is_dummy_box = not isinstance(bb, (list, tuple)) or len(bb) < 4 or list(bb[:4]) == [20, 20, 80, 24]
        axis_tag: Any = f"row:{d.get('id') or d_idx}" if is_dummy_box else "u"
        if not is_dummy_box and isinstance(vb, (list, tuple)) and len(vb) >= 4:
            dcx = bb[0] + bb[2] / 2.0
            dcy = bb[1] + bb[3] / 2.0
            vx_c = vb[0] + vb[2] / 2.0
            vy_c = vb[1] + vb[3] / 2.0
            # Vertical dimension text stands left/right of view center; horizontal sits above/below
            rel_x = abs(dcx - vx_c) / max(1.0, float(vb[2]))
            rel_y = abs(dcy - vy_c) / max(1.0, float(vb[3]))
            axis_tag = "Y" if rel_x > rel_y else "X"
        d_rec = dict(d)
        d_rec["_axis_tag"] = axis_tag
        all_tagged_lins.append(d_rec)
        k_ax = (d.get("view_id") or d.get("view_type"), round(d["nominal"], 3), axis_tag)
        if k_ax in seen_axis_vals:
            continue
        # Only drop cross-view repeats when same axis orientation repeats (e.g. Front horizontal L = Top horizontal L), never dropping orthogonal square/cube axes!
        if not is_dummy_box:
            same_nom_in_other = [
                x for x in distinct_vals
                if abs(x["nominal"] - d["nominal"]) <= 1e-3 and x.get("view_id") != d.get("view_id")
            ]
            if same_nom_in_other and any(x.get("_axis_tag") == axis_tag for x in same_nom_in_other) and (len(distinct_vals) + len(lin_dims) - d_idx) > 3:
                continue
        seen_axis_vals.add(k_ax)
        distinct_vals.append(d_rec)

    # In 3-view orthographic sheets (Front + Side sharing elevation Z-height + Top showing plan LxW),
    # Front's vertical ("Y") dims belong to Z-elevation height rather than plan W.
    def _v_geom_h(vw: dict[str, Any]) -> Optional[float]:
        gb = (vw.get("_geom") or vw.get("geometry_signals") or {}).get("geometry_bbox_px")
        if gb and len(gb) >= 4 and gb[3] > 10:
            return float(gb[3])
        vb = vw.get("bbox")
        return float(vb[3]) if (vb and len(vb) >= 4 and vb[3] > 10) else None

    f_views_chk = [v for v in views if v.get("type") == "front" and not v.get("ignore_for_inspection")]
    t_views_chk = [v for v in views if v.get("type") == "top" and not v.get("ignore_for_inspection")]
    s_views_chk = [v for v in views if v.get("type") == "side" and not v.get("ignore_for_inspection")]
    front_is_elevation = False
    if f_views_chk and t_views_chk and s_views_chk:
        fh = _v_geom_h(f_views_chk[0])
        sh = _v_geom_h(s_views_chk[0])
        th = _v_geom_h(t_views_chk[0])
        if fh and sh and th and 0.78 <= (fh / sh) <= 1.28 and th > 1.30 * fh:
            front_is_elevation = True

    def _is_explicit_thk_dim(item: dict[str, Any]) -> bool:
        p = item.get("parsed") or {}
        return bool(p.get("is_thickness") or p.get("role_axis") == "thickness")

    front_top_lins = [
        d for d in distinct_vals
        if not _is_explicit_thk_dim(d)
        and (
            d["view_type"] == "top"
            or (d["view_type"] == "front" and not (front_is_elevation and d.get("_axis_tag") == "Y"))
        )
    ]
    side_sec_own_lins = [d for d in distinct_vals if d["view_type"] in ("side", "section") and not _is_explicit_thk_dim(d)]
    side_sec_own_raw = [d for d in all_tagged_lins if d["view_type"] in ("side", "section") and not _is_explicit_thk_dim(d)]
    front_elev_vert_raw = (
        [d for d in all_tagged_lins if d["view_type"] == "front" and d.get("_axis_tag") == "Y" and not _is_explicit_thk_dim(d)]
        if front_is_elevation
        else []
    )
    side_sec_lins = side_sec_own_lins if side_sec_own_lins else [
        d for d in distinct_vals if front_is_elevation and d["view_type"] == "front" and d.get("_axis_tag") == "Y" and not _is_explicit_thk_dim(d)
    ]
    # In Side/Section elevation views, horizontal dims (axis_tag=="X") represent plan length/width,
    # whereas vertical dims (axis_tag=="Y") or explicit/dummy-box dims represent elevation thickness/height.
    side_vert_own = [d for d in side_sec_own_raw if d.get("_axis_tag") != "X"]
    front_top_y_lins = [d for d in front_top_lins if d.get("_axis_tag") == "Y"]
    side_horiz_lins = [d for d in side_sec_own_lins if d.get("_axis_tag") == "X"]
    # When a side/section view only dimensions horizontal plan length or cross-section width tagged "X"
    # (e.g. horizontal Section A-A showing 4.44±0.2 plate thickness), keep distinct smaller Section/Side
    # cross-section dims before ever falling back to Front/Top Y centerlines!
    top_front_ref_vals = [float(d["nominal"]) for d in front_top_lins[:2]]
    sec_cross_dims = [
        d for d in side_sec_own_lins
        if not any(abs(float(d["nominal"]) - rv) <= 1e-3 for rv in top_front_ref_vals)
        and (
            len(front_top_lins) < 2
            or float(d["nominal"]) < 0.75 * min(float(front_top_lins[0]["nominal"]), float(front_top_lins[1]["nominal"]))
        )
    ]
    side_vert_lins = side_vert_own if side_vert_own else (
        sec_cross_dims if sec_cross_dims else (
            front_elev_vert_raw if front_elev_vert_raw else (front_top_y_lins if side_horiz_lins else [])
        )
    )

    overall_candidates = distinct_vals if len(distinct_vals) >= 3 else lin_dims
    non_thk_candidates = [d for d in overall_candidates if not _is_explicit_thk_dim(d)]

    thickness_dim: Optional[dict[str, Any]] = None
    if explicit_thk:
        thickness_dim = explicit_thk[0]
        thickness = thickness_dim["nominal"]
        lw_pool = [d for d in non_thk_candidates if d.get("id") != thickness_dim.get("id") or d.get("text") != thickness_dim.get("text")]
    elif side_vert_lins or side_sec_lins:
        thk_pool = side_vert_lins if side_vert_lins else side_sec_lins
        side_max = max(d["nominal"] for d in thk_pool)
        plausible_side = [
            d for d in thk_pool
            if d["nominal"] >= 0.35 * side_max
            or d.get("view_type") == "section"
            or (sec_cross_dims and d in sec_cross_dims)
        ]
        top_lw_vals = [d["nominal"] for d in (front_top_lins[:2] if len(front_top_lins) >= 2 else non_thk_candidates[:2])]
        diff_side = [d for d in (plausible_side or thk_pool) if not any(abs(d["nominal"] - v) <= 1e-3 for v in top_lw_vals)]
        if diff_side and sec_cross_dims and all(d in sec_cross_dims for d in diff_side):
            thickness_dim = min(diff_side, key=lambda d: d["nominal"])
        else:
            thickness_dim = max(diff_side, key=lambda d: d["nominal"]) if diff_side else min(plausible_side or thk_pool, key=lambda d: d["nominal"])
        thickness = thickness_dim["nominal"]
        plan_pool = sorted(
            [d for d in front_top_lins if d is not thickness_dim] + side_horiz_lins,
            key=lambda d: -d["nominal"],
        )
        lw_pool = [
            d for d in (plan_pool if len(plan_pool) >= 2 else non_thk_candidates)
            if (d is not thickness_dim and (abs(d["nominal"] - thickness) > 1e-3 or d.get("_axis_tag") == "X"))
        ]
        if len(lw_pool) < 2:
            lw_pool = [d for d in overall_candidates if d is not thickness_dim]
    elif len(overall_candidates) >= 3:
        # Pair primary face length (largest overall) with an orthogonal width BEFORE choosing thickness,
        # so an orthogonal Y width (e.g. 110 alongside X dims 170/140) is never consumed as thickness.
        len_first = overall_candidates[0]
        len_tag0 = len_first.get("_axis_tag")
        len_vid0 = len_first.get("view_id")
        orth_w0 = next(
            (
                c for c in overall_candidates[1:]
                if (len_tag0 in ("X", "Y") and c.get("_axis_tag") in ("X", "Y") and c.get("_axis_tag") != len_tag0)
                or (c.get("view_id") != len_vid0 and not str(c.get("_axis_tag") or "").startswith("row:"))
            ),
            None,
        )
        if orth_w0 is None:
            orth_w0 = overall_candidates[1] if len(overall_candidates) >= 2 else None
        lw_pool = [len_first] + ([orth_w0] if orth_w0 is not None else [])
        l0 = len_first["nominal"]
        rem_cands = [c for c in overall_candidates[1:] if c is not orth_w0]
        aux_views = [v for v in views if v.get("type") in ("top", "side", "section", "bottom") and not v.get("ignore_for_inspection")]
        has_multi_view_sheet = len([v for v in views if not v.get("ignore_for_inspection")]) >= 2
        aux_has_dims = any(c.get("view_id") in {v.get("id") for v in aux_views if v.get("id") != len_vid0} for c in rem_cands)

        best_thk_d = None
        best_score = -1.0
        for cand_t in rem_cands:
            t_val = cand_t["nominal"]
            in_aux_other = bool(cand_t.get("view_id") in {v.get("id") for v in aux_views if v.get("id") != len_vid0})
            if t_val < 0.08 * l0 and not in_aux_other:
                continue
            if orth_w0 is not None and not in_aux_other and (
                abs(t_val - 0.5 * l0) <= 0.025 * l0
                or abs(t_val - 0.5 * float(orth_w0["nominal"])) <= 0.025 * float(orth_w0["nominal"])
            ):
                # Half-span centerline coordinate in primary face is not physical plate thickness
                continue
            occ = sum(1 for x in lin_dims if abs(x["nominal"] - t_val) <= 1e-3)
            # On multi-view drawings where secondary views (e.g. Bottom/Side) have 0 dims, only accept 3rd-axis
            # thickness from remaining face-view dims if confirmed by repeated orthogonal end-face evidence;
            # never turn an uncorroborated step/slot offset into fabricated block thickness.
            if has_multi_view_sheet and not aux_has_dims and not in_aux_other and occ < 2:
                continue
            sc = (2.0 if in_aux_other else 0.0) + min(3.0, float(occ)) * 0.8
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
        thickness = thickness_dim["nominal"] if thickness_dim is not None else None
    else:
        thickness = None
        lw_pool = overall_candidates

    len_dim: Optional[dict[str, Any]] = lw_pool[0] if len(lw_pool) >= 1 else None
    w_chosen: Optional[dict[str, Any]] = None
    length = len_dim["nominal"] if len_dim is not None else None
    width = None
    if len(lw_pool) >= 1 and len_dim is not None:
        len_tag = len_dim.get("_axis_tag")
        len_vid = len_dim.get("view_id")
        view_axis_max: dict[tuple[Any, Any], float] = {}
        for td in all_tagged_lins:
            k_va = (td.get("view_id"), td.get("_axis_tag"))
            view_axis_max[k_va] = max(view_axis_max.get(k_va, 0.0), float(td["nominal"]))

        def _is_collinear_subspan(cand: dict[str, Any]) -> bool:
            ctag = cand.get("_axis_tag")
            if len_tag not in ("X", "Y") or ctag != len_tag:
                return False
            cvid = cand.get("view_id")
            if cvid == len_vid:
                return True
            if view_axis_max.get((cvid, ctag), 0.0) > float(cand["nominal"]) + 1e-3:
                return True
            if (
                ctag == "X"
                and cand.get("view_type") == len_dim.get("view_type")
                and abs(float(cand["nominal"]) - 0.5 * float(length)) <= 0.05 * float(length)
            ):
                return True
            return False

        orth_w_cands = [d for d in lw_pool[1:] if not _is_collinear_subspan(d)]
        if orth_w_cands and not (hex_profile_spec is not None and orth_w_cands[0]["nominal"] < 0.72 * float(length or 0.0)):
            perp_pref = [
                d for d in orth_w_cands
                if d.get("_axis_tag") != len_tag
                or d.get("view_type") == "side"
                or str(d.get("_axis_tag") or "").startswith("row:")
            ]
            if perp_pref and (
                perp_pref[0]["nominal"] >= 0.72 * orth_w_cands[0]["nominal"]
                or (orth_w_cands[0].get("view_type") == len_dim.get("view_type") and orth_w_cands[0].get("_axis_tag") == len_tag)
            ):
                w_chosen = perp_pref[0]
            else:
                w_chosen = orth_w_cands[0]
            width = w_chosen["nominal"]
        elif hex_profile_spec is not None:
            width = round(float(hex_profile_spec["circum_diameter"]) * math.sqrt(3.0) / 2.0, 4)
        elif length and sum(1 for x in lin_dims if abs(x["nominal"] - float(length)) <= 1e-3) >= 2:
            # Square/equal XY envelope confirmed by duplicate overall Table rows when only L/2 center offsets remain
            width = length

    if explicit_len:
        length = explicit_len[0]["nominal"]
        len_dim = explicit_len[0]
    if explicit_wid:
        width = explicit_wid[0]["nominal"]
        w_chosen = explicit_wid[0]

    # If view labels swapped face vs side on a non-explicit-thickness block, ensure length >= thickness
    if not explicit_thk and not explicit_len and not explicit_wid and length is not None and width is not None and thickness is not None:
        if thickness > max(length, width):
            dims_sorted = sorted([length, width, thickness], reverse=True)
            length, width, thickness = dims_sorted[0], dims_sorted[1], dims_sorted[2]

    if length is None:
        warnings.append("Missing overall length dimension for prismatic base block.")
    if width is None:
        warnings.append("Missing overall width dimension for prismatic base block.")
    if thickness is None:
        warnings.append("Missing thickness/height dimension for prismatic base block.")

    pcd_dims = [d for d in dims if d["cls"] == "pitch_circle_dim"]
    if length is not None and width is not None:
        for d in pcd_dims:
            parsed = d.get("parsed") or {}
            hole_diameter = parsed.get("hole_diameter")
            if hole_diameter is None:
                continue
            qty = max(1, int(d["qty"]))
            p_note = f"{parsed.get('note') or ''} {d.get('notes') or ''}".strip()
            explicit_positions = _parse_explicit_positions(d["text"], p_note)
            position = explicit_positions[0] if explicit_positions else None
            coord_src = "explicit_table" if position is not None else None
            if position is None and _VAL_CENTER_RE.search(f"{d['text']} {p_note}"):
                position = [round(float(length) / 2.0, 3), round(float(width) / 2.0, 3)]
                coord_src = "center_callout"
            if position is None:
                # Resolve circular flange / concentric outer-circle center when view geometry confirms centered circle
                d_v = d.get("view") if isinstance(d.get("view"), dict) else None
                cand_circ_views = ([d_v] if d_v and not d_v.get("ignore_for_inspection") else []) + [
                    v for v in views
                    if isinstance(v, dict) and v is not d_v and not v.get("ignore_for_inspection") and v.get("type") in ("front", "top")
                ]
                for vc in cand_circ_views:
                    gs = vc.get("geometry_signals") or {}
                    oc = gs.get("outer_circle_px") if gs.get("has_outer_circle") else None
                    circs = gs.get("circular_contours") or []
                    if isinstance(oc, (list, tuple)) and len(oc) >= 3 and len(circs) >= 2:
                        # Concentric circular outer boundary -> centered bolt pattern at (L/2, W/2)
                        position = [round(float(length) / 2.0, 3), round(float(width) / 2.0, 3)]
                        coord_src = "concentric_outer_circle"
                        break
            positions_list: list[list[float]] = []
            if position is not None and float(d["nominal"]) > 0:
                pcd_r = 0.5 * float(d["nominal"])
                positions_list = [
                    [
                        round(float(position[0]) + pcd_r * math.cos(2.0 * math.pi * i / qty), 3),
                        round(float(position[1]) + pcd_r * math.sin(2.0 * math.pi * i / qty), 3),
                    ]
                    for i in range(qty)
                ]
            needs_review = position is None
            features.append(
                {
                    "type": "hole_pattern",
                    "hole_diameter": _to_unit(float(hole_diameter), d["source_unit"], sheet_unit),
                    "pitch_circle_diameter": d["nominal"],
                    "qty": qty,
                    "position": position,
                    "positions": positions_list,
                    "coordinate_source": coord_src,
                    "needs_review": needs_review,
                    "geometry_status": "specified" if position is not None else "needs_review",
                    "through": bool(_THRU_RE.search(d["text"]) or parsed.get("thru")),
                    "unit": sheet_unit,
                    **_provenance(d, d.get("view")),
                }
            )

    chosen_env_dims = [d for d in (len_dim, w_chosen, thickness_dim) if d is not None]
    src_dims_ref = chosen_env_dims if chosen_env_dims else overall_candidates[:3]
    src_views = sorted({str(d.get("view_label")) for d in src_dims_ref if d.get("view_label")})
    base_block_feat: dict[str, Any] = {
        "type": "base_block",
        "length": length,
        "width": width,
        "thickness": thickness,
        "unit": sheet_unit,
        "source_views": src_views,
        "source_dims": [d.get("text") for d in src_dims_ref],
    }
    if hex_profile_spec is not None and not rect_override:
        base_block_feat["profile"] = "hexagon"
        base_block_feat["circum_diameter"] = hex_profile_spec["circum_diameter"]
        base_block_feat["hex_across_flats"] = hex_profile_spec["across_flats"]

    # L-bracket & flange structural geometry metadata (never inventing missing wall thickness)
    l_profile_vids = {
        v.get("id")
        for v in views
        if isinstance(v, dict)
        and not v.get("ignore_for_inspection")
        and (v.get("geometry_signals") or {}).get("is_l_profile")
    }
    concave_bracket_vids = {
        v.get("id")
        for v in views
        if isinstance(v, dict)
        and not v.get("ignore_for_inspection")
        and (
            (v.get("geometry_signals") or {}).get("is_l_profile")
            or (
                part_family == "bracket"
                and (v.get("geometry_signals") or {}).get("solidity") is not None
                and float((v.get("geometry_signals") or {}).get("solidity") or 1.0) <= 0.78
            )
        )
    }
    if part_family == "l_bracket" or l_profile_vids or concave_bracket_vids:
        span_ref = min(
            val for val in (length, thickness)
            if val is not None and float(val) > 0
        ) if any(val is not None and float(val) > 0 for val in (length, thickness)) else None
        wall_cands = [
            td for td in all_tagged_lins
            if td is not len_dim
            and td is not w_chosen
            and td is not thickness_dim
            and (not l_profile_vids or td.get("view_id") in l_profile_vids)
            and span_ref is not None
            and 0.0 < float(td["nominal"]) <= 0.45 * float(span_ref)
        ]
        unique_wall_vals = sorted({round(float(td["nominal"]), 3) for td in wall_cands})
        wall_thk: Optional[float] = unique_wall_vals[0] if len(unique_wall_vals) == 1 else None
        if wall_thk is None:
            warnings.append("L-bracket wall/leg thickness requires a unique explicit dimension; flagged for review.")
        base_block_feat["subtype"] = "l_bracket"
        base_block_feat["l_bracket"] = {
            "leg1_length": length,
            "leg2_height": thickness,
            "width": width,
            "wall_thickness": wall_thk,
            "bend_fillet_radius": fillet_dims[0]["nominal"] if fillet_dims else None,
            "needs_review": wall_thk is None or length is None or thickness is None,
        }
    elif part_family == "flange":
        base_block_feat["subtype"] = "flange"
        base_block_feat["flange"] = {
            "length": length,
            "width": width,
            "thickness": thickness,
            "bolt_circle_count": sum(int(f.get("qty") or 0) for f in features if f.get("type") == "hole_pattern"),
        }
    features.append(base_block_feat)

    # Pre-scan coaxial vertically stacked hole + counterbore callouts in the same view (e.g. demo_block_inches '01.000 THRU 10.000' above '01.250.250')
    def _hole_depth_info(item: dict[str, Any]) -> tuple[bool, Optional[float]]:
        txt_h = str(item.get("text") or "")
        p_h = item.get("parsed") or {}
        m_dph = _DEPTH_EXTRACT_RE.search(txt_h)
        is_th = bool(p_h.get("thru") or _THRU_RE.search(txt_h))
        dep_v = float(p_h["depth"]) if p_h.get("depth") is not None else (float(m_dph.group(1)) if m_dph else None)
        if not is_th and dep_v is not None and any(sp is not None and abs(dep_v - float(sp)) <= 1e-3 for sp in (length, width, thickness)):
            # Inline depth equal to full part length/width/thickness is functionally a through-bore
            is_th = False  # keep depth preserved while recognizing full-span depth below
        return is_th, dep_v

    stacked_cbore_host: dict[int, dict[str, Any]] = {}
    max_part_span = max([float(s) for s in (length, width, thickness) if s is not None] or [0.0])
    for d_cb in diam_dims:
        bb_cb = d_cb.get("bbox")
        if not isinstance(bb_cb, (list, tuple)) or len(bb_cb) < 4 or list(bb_cb[:4]) == [20, 20, 80, 24]:
            continue
        th_cb, dep_cb = _hole_depth_info(d_cb)
        if th_cb or dep_cb is None or dep_cb <= 0 or (max_part_span > 0 and dep_cb > 0.35 * max_part_span):
            continue
        cx_cb = float(bb_cb[0]) + 0.5 * float(bb_cb[2])
        for d_host in diam_dims:
            if d_host is d_cb or d_host.get("view_id") != d_cb.get("view_id") or int(d_host.get("qty") or 1) != int(d_cb.get("qty") or 1):
                continue
            if float(d_cb["nominal"]) <= float(d_host["nominal"]) + 0.05:
                continue
            bb_h = d_host.get("bbox")
            if not isinstance(bb_h, (list, tuple)) or len(bb_h) < 4 or list(bb_h[:4]) == [20, 20, 80, 24]:
                continue
            cx_h = float(bb_h[0]) + 0.5 * float(bb_h[2])
            if abs(cx_cb - cx_h) > 0.25 * max(float(bb_cb[2]), float(bb_h[2]), 1.0):
                continue
            gap_v = float(bb_cb[1]) - (float(bb_h[1]) + float(bb_h[3]))
            gap_v_alt = float(bb_h[1]) - (float(bb_cb[1]) + float(bb_cb[3]))
            min_gap = gap_v if gap_v >= -2.0 else gap_v_alt
            if min_gap < -2.0 or min_gap > 1.2 * max(float(bb_cb[3]), float(bb_h[3]), 1.0):
                continue
            th_h, dep_h = _hole_depth_info(d_host)
            if th_h or (dep_h is not None and dep_h >= 3.0 * dep_cb):
                stacked_cbore_host[id(d_cb)] = d_host
                break

    # Pre-count host holes per view so orthographic X/Y resolution only fires when unambiguous (1 host hole callout/view)
    host_holes_per_view: dict[Any, int] = {}
    for d in diam_dims:
        if id(d) in stacked_cbore_host:
            continue
        if length is not None and width is not None and d["nominal"] >= 0.98 * min(length, width):
            continue
        vid_h = d.get("view_id")
        host_holes_per_view[vid_h] = host_holes_per_view.get(vid_h, 0) + 1

    resolved_entries_by_dim_obj: dict[int, list[tuple[list[float], str, Any]]] = {}

    # Pure value-based holes/counterbores placed from Table @ (x, y), CENTER, calibrated contours, or unambiguous ortho X/Y dims
    used_depth_ids: set[Any] = set()
    for d in diam_dims:
        if length is not None and width is not None and d["nominal"] >= 0.98 * min(length, width):
            continue
        m_dp = _DEPTH_EXTRACT_RE.search(d["text"])
        p_note = f"{(d.get('parsed') or {}).get('note') or ''} {d.get('notes') or ''}".strip()
        m_sf = _COMP_SF_RE.search(p_note)
        parsed_depth = (d.get("parsed") or {}).get("depth")
        is_thru = bool((d.get("parsed") or {}).get("thru") or _THRU_RE.search(d["text"]))
        coaxial_host = stacked_cbore_host.get(id(d))
        is_cbore_txt = bool(_CBORE_FEATURE_RE.search(d["text"])) or (coaxial_host is not None)
        is_blind = bool((m_dp or parsed_depth is not None) and not is_thru)
        hole_depth = float(parsed_depth) if parsed_depth is not None else (float(m_dp.group(1)) if m_dp else None)
        is_csk = bool(_CSK_RE.search(d["text"]) or re.search(r"\bcountersink\b", p_note, re.I))
        if hole_depth is None and is_cbore_txt and depth_dims:
            dp_match = next(
                (dp for dp in depth_dims if (dp.get("id") not in used_depth_ids) and (dp.get("qty", 1) == d["qty"] or dp.get("view_id") == d.get("view_id"))),
                None,
            )
            if dp_match is not None:
                hole_depth = float(dp_match["nominal"])
                if dp_match.get("id") is not None:
                    used_depth_ids.add(dp_match["id"])
                is_blind = True
        qty = d["qty"]
        through_status: Optional[bool] = True if is_thru else (False if is_blind else None)

        d_view = d.get("view")
        is_side_view_hole = isinstance(d_view, dict) and d_view.get("type") == "side"
        coord_source: Optional[str] = None
        coord_dim_ids: list[Any] = []
        explicit_pts = _parse_explicit_positions(d["text"], p_note)
        matched_entries: list[tuple[list[float], str, Any]] = []
        if explicit_pts:
            default_axis = "X" if re.search(r"\bAXIS\s*[:=]?\s*X\b", f"{d['text']} {p_note}", re.I) else ("Y" if is_side_view_hole else "Z")
            matched_entries = [(pt, default_axis, d_view) for pt in explicit_pts[: max(qty, len(explicit_pts))]]
            coord_source = "explicit_table"
        elif _VAL_CENTER_RE.search(f"{d['text']} {p_note}") and length and width:
            matched_entries = [([round(length / 2.0, 3), round(width / 2.0, 3)], "Z", d_view)]
            coord_source = "center_callout"
        elif coaxial_host is not None and id(coaxial_host) in resolved_entries_by_dim_obj:
            matched_entries = list(resolved_entries_by_dim_obj[id(coaxial_host)])
            coord_source = "coaxial_host"
        elif length and width and qty >= 1 and d.get("nominal", 0) > 0:
            # 1. Resolve hole XY / XZ / YZ positions strictly from calibrated view outer rectangle + circular contours
            cand_planes: list[tuple[dict[str, Any], float, float, str]] = []
            if isinstance(d_view, dict) and not d_view.get("ignore_for_inspection"):
                if d_view.get("type") in ("front", "top"):
                    cand_planes.append((d_view, float(length), float(width), "Z"))
                elif d_view.get("type") == "side" and thickness:
                    cand_planes.append((d_view, float(length), float(thickness), "Y"))
                    if abs(float(width) - float(length)) > 1e-3:
                        cand_planes.append((d_view, float(width), float(thickness), "X"))
            for v_cand in views:
                if (
                    isinstance(v_cand, dict)
                    and v_cand is not d_view
                    and not v_cand.get("ignore_for_inspection")
                    and v_cand.get("type") in ("front", "top")
                ):
                    cand_planes.append((v_cand, float(length), float(width), "Z"))
            nom_d = float(d["nominal"])
            r_nom = 0.5 * nom_d
            for v_cand, span_u, span_v, cand_axis in cand_planes:
                if span_u <= 0 or span_v <= 0:
                    continue
                gs = v_cand.get("geometry_signals") or {}
                rect = gs.get("outer_rect_px") or (gs.get("geometry_bbox_px") if gs.get("has_outer_rectangle") else None)
                raw_circs = gs.get("circular_contours") or []
                if not (isinstance(rect, (list, tuple)) and len(rect) >= 4 and raw_circs):
                    continue
                rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
                if rw <= 20.0 or rh <= 20.0:
                    continue
                expected_ar = span_u / span_v
                actual_ar = rw / rh
                if abs(actual_ar - expected_ar) > 0.12 * expected_ar:
                    continue
                clusters: list[list[tuple[float, float, float]]] = []
                for cc in raw_circs:
                    c_px = cc.get("center_px") if isinstance(cc, dict) else None
                    d_px = cc.get("diameter_px") if isinstance(cc, dict) else None
                    if not isinstance(c_px, (list, tuple)) or len(c_px) < 2 or not d_px:
                        continue
                    cx, cy, diam_px = float(c_px[0]), float(c_px[1]), float(d_px)
                    if not (rx < cx < rx + rw and ry < cy < ry + rh):
                        continue
                    matched_cluster = None
                    for cl in clusters:
                        mcx = sum(item[0] for item in cl) / len(cl)
                        mcy = sum(item[1] for item in cl) / len(cl)
                        md = sum(item[2] for item in cl) / len(cl)
                        if (
                            math.hypot(cx - mcx, cy - mcy) <= max(6.0, 0.25 * min(diam_px, md))
                            and abs(diam_px - md) <= max(10.0, 0.28 * max(diam_px, md))
                        ):
                            matched_cluster = cl
                            break
                    if matched_cluster is not None:
                        matched_cluster.append((cx, cy, diam_px))
                    else:
                        clusters.append([(cx, cy, diam_px)])
                scale_x = rw / span_u
                scale_y = rh / span_v
                scale_avg = 0.5 * (scale_x + scale_y)
                tol_d = max(0.22 * nom_d, 2.5 / max(scale_avg, 1e-6))
                matched_pts: list[list[float]] = []
                for cl in clusters:
                    cx = sum(item[0] for item in cl) / len(cl)
                    cy = sum(item[1] for item in cl) / len(cl)
                    diam_px = sum(item[2] for item in cl) / len(cl)
                    hx = (cx - rx) / scale_x
                    hy = (ry + rh - cy) / scale_y
                    hd = diam_px / scale_avg
                    if not (r_nom < hx < span_u - r_nom and r_nom < hy < span_v - r_nom):
                        continue
                    if abs(hd - nom_d) <= tol_d:
                        matched_pts.append([round(hx, 2), round(hy, 2)])
                if len(matched_pts) == qty:
                    matched_pts.sort(key=lambda pt: (pt[1], pt[0]))
                    matched_entries = [(pt, cand_axis, v_cand) for pt in matched_pts]
                    coord_source = "view_contours"
                    break

            # 2. Unambiguous orthographic X/Y offset dimensions in the hole's own view (single host hole callout in view)
            if (
                not matched_entries
                and isinstance(d_view, dict)
                and not d_view.get("ignore_for_inspection")
                and d_view.get("type") in ("front", "top", "side")
                and host_holes_per_view.get(d.get("view_id"), 0) == 1
            ):
                if d_view.get("type") == "side":
                    span_u, span_v, cand_axis = float(length), float(thickness or 0.0), "Y"
                else:
                    span_u, span_v, cand_axis = float(length), float(width), "Z"
                if span_u > 0 and span_v > 0 and not (d_view.get("type") == "side" and abs(float(length) - float(width)) < 1e-3 and abs(float(length) - float(thickness or 0.0)) < 1e-3):
                    view_ints = [
                        td for td in all_tagged_lins
                        if td.get("view_id") == d.get("view_id")
                        and td is not len_dim
                        and td is not w_chosen
                        and td is not thickness_dim
                        and td.get("_axis_tag") in ("X", "Y")
                    ]
                    x_ints = [td for td in view_ints if td["_axis_tag"] == "X" and r_nom < float(td["nominal"]) < span_u - r_nom]
                    y_ints = [td for td in view_ints if td["_axis_tag"] == "Y" and r_nom < float(td["nominal"]) < span_v - r_nom]
                    if qty == 1 and len(x_ints) == 1 and len(y_ints) == 1:
                        pt = [round(float(x_ints[0]["nominal"]), 3), round(float(y_ints[0]["nominal"]), 3)]
                        matched_entries = [(pt, cand_axis, d_view)]
                        coord_source = "orthographic_xy"
                        coord_dim_ids = [x_ints[0].get("id"), y_ints[0].get("id")]
                    elif qty == 4 and len(x_ints) == 2 and len(y_ints) == 2:
                        xs = sorted(x_ints, key=lambda td: float(td["nominal"]))
                        ys = sorted(y_ints, key=lambda td: float(td["nominal"]))
                        xm, xp = float(xs[0]["nominal"]), float(xs[1]["nominal"])
                        ym, yp = float(ys[0]["nominal"]), float(ys[1]["nominal"])
                        if (
                            abs((2.0 * xm + xp) - span_u) <= max(0.5, 0.025 * span_u)
                            and abs((2.0 * ym + yp) - span_v) <= max(0.5, 0.025 * span_v)
                        ):
                            pts4 = sorted(
                                [
                                    [round(xm, 3), round(ym, 3)],
                                    [round(span_u - xm, 3), round(ym, 3)],
                                    [round(xm, 3), round(span_v - ym, 3)],
                                    [round(span_u - xm, 3), round(span_v - ym, 3)],
                                ],
                                key=lambda pt: (pt[1], pt[0]),
                            )
                            matched_entries = [(pt, cand_axis, d_view) for pt in pts4]
                            coord_source = "orthographic_xy"
                            coord_dim_ids = [xs[0].get("id"), xs[1].get("id"), ys[0].get("id"), ys[1].get("id")]

            # 3. Cross-view half-span centerlines on Front/Top matching central bore (e.g. 38.75 ≈ L/2, 30.25 ≈ W/2 for Ø48)
            if not matched_entries and qty == 1 and len(diam_dims) == 1 and length and width:
                plan_cands = [
                    td for td in front_top_lins
                    if td is not len_dim and td is not w_chosen and td is not thickness_dim
                ]
                xc_dim = next((td for td in plan_cands if abs(float(td["nominal"]) - 0.5 * float(length)) <= max(0.2, 0.025 * float(length))), None)
                yc_dim = next((td for td in plan_cands if td is not xc_dim and abs(float(td["nominal"]) - 0.5 * float(width)) <= max(0.2, 0.025 * float(width))), None)
                if xc_dim is not None and yc_dim is not None:
                    matched_entries = [([round(float(xc_dim["nominal"]), 3), round(float(yc_dim["nominal"]), 3)], "Z", d_view)]
                    coord_source = "cross_view_centerlines"
                    coord_dim_ids = [xc_dim.get("id"), yc_dim.get("id")]

        if matched_entries:
            resolved_entries_by_dim_obj[id(d)] = list(matched_entries)
            for pos, h_axis, h_view in matched_entries:
                if is_csk:
                    csk_match = re.search(
                        r"(?:CSK|C['’]?SINK|COUNTERSINK)\s*(?:Ø|Q|DIA\.?)?\s*(\d+(?:\.\d+)?)"
                        r"(?:\s*(?:[xX×]\s*)?(\d+(?:\.\d+)?)\s*°)?",
                        d["text"] + " " + p_note,
                        re.I,
                    )
                    small_diameter = d["nominal"]
                    large_diameter = float(csk_match.group(1)) if csk_match else d["nominal"] * 1.8
                    if large_diameter <= small_diameter:
                        large_diameter = small_diameter * 1.8
                    features.append(
                        {
                            "type": "countersink",
                            "diameter": large_diameter,
                            "small_diameter": small_diameter,
                            "depth": hole_depth,
                            "angle": float(csk_match.group(2)) if csk_match and csk_match.group(2) else 90.0,
                            "position": pos,
                            "through": is_thru,
                            **({"axis": h_axis, "side_face": True} if h_axis in ("X", "Y") else {}),
                            **({"coordinate_source": coord_source} if coord_source else {}),
                            **({"coord_source_dim_ids": coord_dim_ids} if coord_dim_ids else {}),
                            "unit": sheet_unit,
                            **_provenance(d, h_view),
                        }
                    )
                    continue
                if is_cbore_txt and hole_depth is not None and not is_thru:
                    features.append(
                        {
                            "type": "counterbore",
                            "diameter": d["nominal"],
                            "depth": hole_depth,
                            "position": pos,
                            "qty": 1,
                            **({"axis": h_axis, "side_face": True} if h_axis in ("X", "Y") else {}),
                            **({"coaxial_with": coaxial_host.get("id")} if coaxial_host is not None else {}),
                            **({"coordinate_source": coord_source} if coord_source else {}),
                            **({"coord_source_dim_ids": coord_dim_ids} if coord_dim_ids else {}),
                            "unit": sheet_unit,
                            **_provenance(d, h_view),
                        }
                    )
                    continue
                h_feat: dict[str, Any] = {
                    "type": "hole",
                    "diameter": d["nominal"],
                    "position": pos,
                    "through": through_status,
                    "depth": None if is_thru else hole_depth,
                    "geometry_status": "needs_review" if through_status is None else "specified",
                    "needs_review": through_status is None,
                    "qty": 1,
                    "unit": sheet_unit,
                    **_provenance(d, h_view),
                }
                if coord_source:
                    h_feat["coordinate_source"] = coord_source
                if coord_dim_ids:
                    h_feat["coord_source_dim_ids"] = list(coord_dim_ids)
                if h_axis in ("X", "Y"):
                    h_feat["axis"] = h_axis
                    h_feat["side_face"] = True
                elif is_side_view_hole:
                    h_feat["side_face"] = True
                features.append(h_feat)
                if m_sf and float(m_sf.group(1)) > d["nominal"]:
                    cb_feat: dict[str, Any] = {
                        "type": "counterbore",
                        "diameter": float(m_sf.group(1)),
                        "depth": float(m_sf.group(2)) if m_sf.group(2) else None,
                        "position": pos,
                        "qty": 1,
                        "unit": sheet_unit,
                        **_provenance(d, h_view),
                    }
                    features.append(cb_feat)
            if len(matched_entries) < qty:
                warnings.append(
                    f"Only {len(matched_entries)}/{qty} XY coordinate(s) entered in Table for Ø{d['nominal']:g}."
                )
        else:
            side_hint = " on Side View" if is_side_view_hole else ""
            warnings.append(
                f"Hole Ø{d['nominal']:g} ({qty}x){side_hint} needs explicit XY coordinates in Table Characteristic "
                f"(e.g. 'Ø{d['nominal']:g} THRU @ (x, y)' or 'Ø{d['nominal']:g} THRU CENTER')."
            )
            if is_cbore_txt and hole_depth is not None and not is_thru:
                cb_unpos: dict[str, Any] = {
                    "type": "counterbore",
                    "diameter": d["nominal"],
                    "depth": hole_depth,
                    "position": None,
                    "through": False,
                    "geometry_status": "needs_review",
                    "needs_review": True,
                    "qty": qty,
                    "unit": sheet_unit,
                    **_provenance(d, d_view),
                }
                if coaxial_host is not None:
                    cb_unpos["coaxial_with"] = coaxial_host.get("id")
                if is_side_view_hole:
                    cb_unpos["side_face"] = True
                    cb_unpos["axis"] = "Y"
                features.append(cb_unpos)
            else:
                h_unpos: dict[str, Any] = {
                    "type": "countersink" if is_csk else "hole",
                    "diameter": d["nominal"],
                    "position": None,
                    "through": through_status,
                    "depth": None if is_thru else hole_depth,
                    "geometry_status": "needs_review",
                    "needs_review": True,
                    "qty": qty,
                    "unit": sheet_unit,
                    **_provenance(d, d_view),
                }
                if is_side_view_hole:
                    h_unpos["side_face"] = True
                    h_unpos["axis"] = "Y"
                features.append(h_unpos)

    # Explicit value-based BOSS features parsed from Editable Characteristics Table (diameter + optional height)
    vert_elev_dims = [
        td for td in all_tagged_lins
        if td.get("_axis_tag") == "Y"
        and td.get("view_type") in ("front", "top", "side", "section")
        and (length is None or abs(td["nominal"] - length) > 1e-3)
        and (width is None or abs(td["nominal"] - width) > 1e-3)
    ]
    used_boss_step_ids: set[Any] = set()
    for b_d, b_dia, b_h in explicit_bosses_parsed:
        b_notes = str(b_d.get("notes") or "")
        b_pts = _parse_explicit_positions(b_d["text"], b_notes)
        if b_pts:
            b_pos = b_pts[0]
        elif _VAL_CENTER_RE.search(f"{b_d['text']} {b_notes}") and length and width:
            b_pos = [round(length / 2.0, 3), round(width / 2.0, 3)]
        else:
            b_pos = None
        b_h_eff = b_h
        if b_h_eff is None and thickness is not None:
            step_cands = [
                vd for vd in vert_elev_dims
                if vd.get("id") not in used_boss_step_ids
                and abs(vd["nominal"] - thickness) > 1e-3
                and vd["nominal"] < 0.65 * thickness
            ]
            if step_cands:
                step_pick = min(step_cands, key=lambda vd: vd["nominal"])
                b_h_eff = step_pick["nominal"]
                if step_pick.get("id") is not None:
                    used_boss_step_ids.add(step_pick["id"])
        b_face = "bottom" if re.search(r"\b(?:BOT|BOTTOM|LOWER)\b", f"{b_d['text']} {b_notes}", re.I) else "top"
        if b_pos is not None and b_h_eff is not None:
            features.append(
                {
                    "type": "boss",
                    "diameter": b_dia,
                    "height": b_h_eff,
                    "position": b_pos,
                    "face": b_face,
                    "qty": 1,
                    "unit": sheet_unit,
                    **_provenance(b_d, b_d.get("view")),
                }
            )
        else:
            missing = []
            if b_pos is None:
                missing.append("XY position")
            if b_h_eff is None:
                missing.append("height")
            warnings.append(f"Boss Ø{b_dia:g} skipped: missing explicit {' and '.join(missing)}.")

    # Resolve concentric outer non-THRU ring + inner THRU bore so outer ring never erases the THRU hole
    if features:
        pos_tol_conc = max(2.5, 0.08 * float(length or 50.0))
        thk_now = base_block_feat.get("thickness")
        for idx_f, f_out in enumerate(list(features)):
            if (
                f_out.get("type") != "hole"
                or not f_out.get("through")
                or f_out.get("depth") is not None
                or not f_out.get("position")
                or _THRU_RE.search(str(f_out.get("source_text") or ""))
            ):
                continue
            ox, oy = float(f_out["position"][0]), float(f_out["position"][1])
            has_inner_thru = any(
                f_in is not f_out
                and f_in.get("type") == "hole"
                and f_in.get("through") is True
                and f_in.get("position")
                and float(f_in["diameter"]) + 1.0 < float(f_out["diameter"])
                and math.hypot(float(f_in["position"][0]) - ox, float(f_in["position"][1]) - oy) <= pos_tol_conc
                for f_in in features
            )
            if not has_inner_thru:
                continue
            step_cands = (
                [
                    vd for vd in vert_elev_dims
                    if vd.get("id") not in used_boss_step_ids
                    and abs(vd["nominal"] - float(thk_now)) > 1e-3
                    and vd["nominal"] < 0.65 * float(thk_now)
                ]
                if thk_now
                else []
            )
            if step_cands:
                # Prefer step height h_b when T_body + h_b matches overall elevation thickness
                chosen_step = min(step_cands, key=lambda vd: vd["nominal"])
                matched_body_h = None
                for sc in step_cands:
                    cand_h = float(sc["nominal"])
                    body_match = next(
                        (
                            vd["nominal"] for vd in vert_elev_dims
                            if vd is not sc
                            and abs(vd["nominal"] - float(thk_now)) > 1e-3
                            and vd["nominal"] >= 0.35 * float(thk_now)
                            and abs((vd["nominal"] + cand_h) - float(thk_now)) <= 0.05 * float(thk_now)
                        ),
                        None,
                    )
                    if body_match is not None:
                        chosen_step = sc
                        matched_body_h = body_match
                        break
                boss_h = float(chosen_step["nominal"])
                if chosen_step.get("id") is not None:
                    used_boss_step_ids.add(chosen_step["id"])
                if matched_body_h is not None:
                    base_block_feat["thickness"] = matched_body_h
                features[idx_f] = {
                    "type": "boss",
                    "diameter": f_out["diameter"],
                    "height": boss_h,
                    "position": f_out["position"],
                    "face": "bottom",
                    "qty": 1,
                    "unit": f_out.get("unit") or sheet_unit,
                    "source_view_id": f_out.get("source_view_id"),
                    "source_view_label": f_out.get("source_view_label"),
                    "source_view_type": f_out.get("source_view_type"),
                    "source_dim_id": f_out.get("source_dim_id"),
                    "source_text": f_out.get("source_text"),
                    "balloon_number": f_out.get("balloon_number"),
                }
            else:
                warnings.append(
                f"Hole Ø{f_out['diameter']:g} at {f_out['position']} has concentric geometry "
                "but no explicit boss/step depth; skipped guessing a counterbore depth."
                )
                features[idx_f] = f_out

    # Pure value-based Slots/Keyways, Pockets/Recesses & Steps parsed from Editable Characteristics Table (no image contour guessing!)
    for sl_d, sl_l, sl_w, sl_dep, sl_sub in explicit_slots_parsed:
        sl_notes = str(sl_d.get("notes") or "")
        sl_pts = _parse_explicit_positions(sl_d["text"], sl_notes)
        pos = sl_pts[0] if sl_pts else ([round(length / 2.0, 3), round(width / 2.0, 3)] if (_VAL_CENTER_RE.search(f"{sl_d['text']} {sl_notes}") and length and width) else None)
        if pos is None:
            warnings.append(f"Slot {sl_l:g} x {sl_w:g} {sheet_unit} lacks explicit XY position; skipped guessing position.")
        else:
            sl_is_blind = sl_dep is not None and not _THRU_RE.search(f"{sl_d['text']} {sl_notes}")
            sl_feat: dict[str, Any] = {
                "type": "slot",
                "subtype": sl_sub,
                "length": sl_l,
                "width": sl_w,
                "depth": sl_dep if sl_is_blind else None,
                "angle": 0.0,
                "position": pos,
                "through": not sl_is_blind,
                "unit": sheet_unit,
                **_provenance(sl_d, sl_d.get("view")),
            }
            features.append(sl_feat)

    for pk_d, pk_type, pk_l, pk_w, pk_dep, pk_sub in explicit_pockets_parsed:
        pk_notes = str(pk_d.get("notes") or "")
        pk_pts = _parse_explicit_positions(pk_d["text"], pk_notes)
        pos = pk_pts[0] if pk_pts else ([round(length / 2.0, 3), round(width / 2.0, 3)] if (_VAL_CENTER_RE.search(f"{pk_d['text']} {pk_notes}") and length and width) else None)
        if pos is None:
            dep_lbl = f" x {pk_dep:g}" if pk_dep is not None else ""
            warnings.append(
                f"{pk_type.title()} {pk_l:g} x {pk_w:g}{dep_lbl} {sheet_unit} "
                "lacks explicit XY position; skipped guessing position."
            )
        else:
            pk_feat: dict[str, Any] = {
                "type": pk_type,
                "length": pk_l,
                "width": pk_w,
                "depth": pk_dep,
                "position": pos,
                "unit": sheet_unit,
                **_provenance(pk_d, pk_d.get("view")),
            }
            if pk_sub != pk_type:
                pk_feat["subtype"] = pk_sub
            features.append(pk_feat)

    for rc_d, rc_dia, rc_dep in explicit_recesses_parsed:
        rc_notes = str(rc_d.get("notes") or "")
        rc_pts = _parse_explicit_positions(rc_d["text"], rc_notes)
        pos = rc_pts[0] if rc_pts else ([round(length / 2.0, 3), round(width / 2.0, 3)] if (_VAL_CENTER_RE.search(f"{rc_d['text']} {rc_notes}") and length and width) else None)
        if pos is None or rc_dep is None:
            missing_rc = []
            if pos is None:
                missing_rc.append("XY position")
            if rc_dep is None:
                missing_rc.append("depth")
            warnings.append(f"Circular recess Ø{rc_dia:g} {sheet_unit} lacks explicit {' and '.join(missing_rc)}; skipped guessing geometry.")
        else:
            features.append(
                {
                    "type": "pocket",
                    "subtype": "recess",
                    "shape": "circular",
                    "diameter": rc_dia,
                    "depth": rc_dep,
                    "position": pos,
                    "through": False,
                    "unit": sheet_unit,
                    **_provenance(rc_d, rc_d.get("view")),
                }
            )

    # Blind pockets from unpaired depth dims
    for dp in depth_dims:
        if dp.get("id") in used_depth_ids:
            continue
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


def _build_feature_correspondences(
    features: Sequence[dict[str, Any]],
    views_result: dict[str, Any],
) -> dict[str, Any]:
    """Create evidence-based feature/view correspondences and reconstruction confidence."""
    projection_matches = views_result.get("projection_matches") or {}
    view_matches = list(projection_matches.get("matches") or [])
    dimension_conflicts = list(views_result.get("dimension_conflicts") or [])
    conflict_dim_ids = {
        dim_id
        for conflict in dimension_conflicts
        for dim_id in conflict.get("dimension_ids") or []
        if dim_id is not None
    }

    associations: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    def numeric_match(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, list[str]]:
        numeric_fields = ("diameter", "length", "width", "thickness", "depth", "radius", "size")
        evidence: list[str] = []
        compared = 0
        matched = 0
        for field in numeric_fields:
            if a.get(field) is None or b.get(field) is None:
                continue
            compared += 1
            try:
                delta = abs(float(a[field]) - float(b[field]))
            except (TypeError, ValueError):
                continue
            if delta <= 1e-4:
                matched += 1
                evidence.append(f"matching {field}={float(a[field]):g}")
        return compared > 0 and matched == compared, evidence

    feature_groups: dict[str, list[dict[str, Any]]] = {}
    for feature in features:
        feature_groups.setdefault(str(feature.get("type") or "unknown"), []).append(feature)

    seen_pairs: set[tuple[Any, Any]] = set()
    for feature_type, grouped in feature_groups.items():
        for index, source in enumerate(grouped):
            for target in grouped[index + 1:]:
                pair = (source.get("feature_id"), target.get("feature_id"))
                if None in pair or pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                exact, evidence = numeric_match(source, target)
                source_dim = source.get("source_dim_id")
                target_dim = target.get("source_dim_id")
                source_view = source.get("source_view_id")
                target_view = target.get("source_view_id")
                if (
                    source_dim in conflict_dim_ids
                    or target_dim in conflict_dim_ids
                    or source_dim is None
                    or target_dim is None
                ):
                    confidence = 0.20
                    status = "manual_review"
                    evidence = evidence or [f"{feature_type} lacks independent cross-view dimension evidence"]
                    evidence.append("manual review required")
                    review = True
                elif exact:
                    linked = any(
                        (
                            match.get("source_view_id") == source_view
                            and match.get("target_view_id") == target_view
                        ) or (
                            match.get("source_view_id") == target_view
                            and match.get("target_view_id") == source_view
                        )
                        for match in view_matches
                    )
                    confidence = 0.94 if linked else 0.82
                    status = "validated" if confidence >= 0.75 else "manual_review"
                    evidence.append("same feature type and matching numeric values")
                    if linked:
                        evidence.append("orthographic/section projection link exists")
                    review = confidence < 0.75
                else:
                    confidence = 0.45
                    status = "manual_review"
                    evidence.append("same feature type but numeric evidence disagrees")
                    review = True

                associations.append({
                    "association_id": f"fc_{len(associations) + 1:04d}",
                    "feature_type": feature_type,
                    "source_feature_id": source.get("feature_id"),
                    "target_feature_id": target.get("feature_id"),
                    "source_view_id": source_view,
                    "target_view_id": target_view,
                    "source_dim_id": source_dim,
                    "target_dim_id": target_dim,
                    "method": "numeric_feature_match",
                    "confidence": round(confidence, 3),
                    "confidence_level": (
                        "verified" if confidence >= 0.90
                        else "high" if confidence >= 0.75
                        else "medium" if confidence >= 0.50
                        else "low" if confidence >= 0.25
                        else "manual_review"
                    ),
                    "validation_status": status,
                    "manual_review": review,
                    "evidence": evidence,
                })

    for feature in features:
        source_view = feature.get("source_view_id")
        source_dim = feature.get("source_dim_id")
        requires_review = bool(feature.get("needs_review") or feature.get("geometry_status") == "needs_review")
        if (source_view is None or source_dim is None) and requires_review:
            unmatched.append({
                "feature_id": feature.get("feature_id"),
                "feature_type": feature.get("type"),
                "source_view_id": source_view,
                "source_dim_id": source_dim,
                "status": "unresolved",
                "manual_review": True,
                "confidence": 0.35,
                "confidence_level": "low",
                "evidence": [
                    "feature lacks complete source-view and source-dimension provenance",
                ],
            })
        elif source_dim in conflict_dim_ids:
            unmatched.append({
                "feature_id": feature.get("feature_id"),
                "feature_type": feature.get("type"),
                "source_view_id": source_view,
                "source_dim_id": source_dim,
                "status": "conflict",
                "manual_review": True,
                "confidence": 0.20,
                "confidence_level": "manual_review",
                "evidence": [
                    "source dimension participates in a cross-view conflict",
                ],
            })

    reconstruction_confidence = 0.0
    if features:
        scored: list[float] = []
        for feature in features:
            source_dim = feature.get("source_dim_id")
            source_view = feature.get("source_view_id")
            if source_dim is not None and source_view is not None and source_dim not in conflict_dim_ids:
                scored.append(0.80)
            else:
                scored.append(0.35)
        reconstruction_confidence = round(sum(scored) / len(scored), 3)

    if reconstruction_confidence >= 0.90:
        reconstruction_level = "verified"
    elif reconstruction_confidence >= 0.75:
        reconstruction_level = "high"
    elif reconstruction_confidence >= 0.50:
        reconstruction_level = "medium"
    elif reconstruction_confidence >= 0.25:
        reconstruction_level = "low"
    else:
        reconstruction_level = "manual_review"

    return {
        "schema_version": "1.0",
        "associations": associations,
        "unmatched": unmatched,
        "reconstruction_confidence": reconstruction_confidence,
        "reconstruction_confidence_level": reconstruction_level,
        "manual_review_required": bool(unmatched or any(a["manual_review"] for a in associations)),
    }


def _extract_hybrid_features(
    dims: list[dict[str, Any]],
    views: Sequence[dict[str, Any]],
    sheet_unit: str,
    part_cls_info: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Extract rectangular flange + coaxial stepped cylindrical boss features for HYBRID parts (e.g. CORE 1910808.pdf)."""
    features, warnings = _extract_prismatic_features(dims, views, None, sheet_unit, part_cls_info=part_cls_info)
    base = next((f for f in features if f.get("type") == "base_block"), None)
    if base is None:
        return features, warnings

    L = _float_or_none(base.get("length"))
    W = _float_or_none(base.get("width"))
    # Collect section/side linear dims (filtering hatch '1' noise when real flange/total heights > 2 exist)
    sec_lins_all = sorted(
        {
            round(float(d["nominal"]), 4): d
            for d in dims
            if d["cls"] in ("linear", "linear_dim")
            and d.get("view_type") in ("section", "side", "left_side", "right_side")
            and float(d.get("nominal") or 0.0) > 0.0
        }.values(),
        key=lambda d: float(d["nominal"]),
    )
    nontrivial_sec = [d for d in sec_lins_all if float(d["nominal"]) > 2.0] or sec_lins_all
    if len(nontrivial_sec) >= 2:
        base_thk_dim = nontrivial_sec[0]
        total_h_dim = nontrivial_sec[-1]
        base["thickness"] = float(base_thk_dim["nominal"])
        total_h = float(total_h_dim["nominal"])
        boss_total_h = max(0.0, round(total_h - float(base["thickness"]), 4))
        # Remove missing thickness warning if Section had genuine thickness
        warnings = [w for w in warnings if "Missing thickness/height dimension" not in w]
    else:
        total_h = _float_or_none(base.get("thickness"))
        boss_total_h = 0.0

    # Locate boss XY center from Front/Top half-span centerlines or explicit coordinates
    plan_lins = [
        d for d in dims
        if d["cls"] in ("linear", "linear_dim")
        and d.get("view_type") in ("front", "top")
    ]
    center_x = round(L / 2.0, 4) if L else None
    center_y = round(W / 2.0, 4) if W else None
    has_center_coords = False
    if L and W:
        cx_match = any(abs(float(d["nominal"]) - 0.5 * L) <= max(0.2, 0.025 * L) for d in plan_lins)
        cy_match = any(abs(float(d["nominal"]) - 0.5 * W) <= max(0.2, 0.025 * W) for d in plan_lins)
        has_center_coords = cx_match and cy_match
    boss_pos = [center_x, center_y] if (center_x is not None and center_y is not None) else None

    # Drop hole false-positives synthesized from boss ODs and emit coaxial boss steps
    features = [f for f in features if f.get("type") not in ("hole", "through_hole", "counterbore", "boss")]
    warnings = [w for w in warnings if "Skipped hole" not in w and "needs explicit XY" not in w]

    sec_diams = sorted(
        {
            round(float(d["nominal"]), 4): d
            for d in dims
            if "diam" in d["cls"]
            and d.get("view_type") in ("section", "side", "front", "top")
            and float(d.get("nominal") or 0.0) > 0.0
        }.values(),
        key=lambda d: float(d["nominal"]),
        reverse=True,
    )
    if sec_diams and boss_total_h > 0 and boss_pos is not None:
        if len(sec_diams) == 1:
            bd = sec_diams[0]
            features.append(
                {
                    "type": "boss",
                    "diameter": float(bd["nominal"]),
                    "height": boss_total_h,
                    "z_base": 0.0,
                    "position": boss_pos,
                    "face": "top",
                    "qty": 1,
                    "unit": sheet_unit,
                    **_provenance(bd, bd.get("view")),
                }
            )
        else:
            # Stepped coaxial boss: distribute step heights explicitly ONLY if distinct intermediate height dim exists,
            # otherwise preserve outer boss Ø + total height with explicit partial review warning on upper step split.
            step_splits = [d for d in nontrivial_sec[1:-1] if float(d["nominal"]) < boss_total_h - 0.5]
            if len(step_splits) == 1 and len(sec_diams) == 2:
                h_low = float(step_splits[0]["nominal"])
                h_hi = round(boss_total_h - h_low, 4)
                for idx_b, (bd, h_seg, z_b) in enumerate(((sec_diams[0], h_low, 0.0), (sec_diams[1], h_hi, h_low))):
                    features.append(
                        {
                            "type": "boss",
                            "diameter": float(bd["nominal"]),
                            "height": h_seg,
                            "z_base": z_b,
                            "position": boss_pos,
                            "face": "top",
                            "qty": 1,
                            "unit": sheet_unit,
                            **_provenance(bd, bd.get("view")),
                        }
                    )
            else:
                # Never fabricate intermediate axial shoulder split: build outer boss at full height + retain upper step note
                bd_main = sec_diams[0]
                features.append(
                    {
                        "type": "boss",
                        "diameter": float(bd_main["nominal"]),
                        "height": boss_total_h,
                        "z_base": 0.0,
                        "position": boss_pos,
                        "face": "top",
                        "qty": 1,
                        "stepped_upper_diameters": [float(d["nominal"]) for d in sec_diams[1:]],
                        "needs_review": True,
                        "geometry_status": "needs_review",
                        "unit": sheet_unit,
                        **_provenance(bd_main, bd_main.get("view")),
                    }
                )
                upper_txt = ", ".join(f"Ø{float(d['nominal']):g}" for d in sec_diams[1:])
                warnings.append(
                    f"Hybrid coaxial boss Ø{float(bd_main['nominal']):g} x {boss_total_h:g} {sheet_unit} has stepped upper diameter(s) ({upper_txt}) without an explicit shoulder height split; flagged for review."
                )
        if not has_center_coords:
            warnings.append("Hybrid coaxial boss placed at flange midpoint; confirm centerlines against drawing.")
    base["subtype"] = "hybrid_flange_boss"
    return features, list(dict.fromkeys(warnings))


def extract_features(
    views_result: dict[str, Any],
    characteristics: Sequence[dict[str, Any]] | None = None,
    layout: dict[str, Any] | None = None,
    gray: Any = None,
    value_mode: str = "nominal",
) -> dict[str, Any]:
    """Convert Editable Characteristics & 3D Build Values Table rows into a pure value-based 3D CAD feature list."""
    del gray  # 3D reconstruction uses strictly Table values & Characteristic coordinates, never 2D image pixels
    views = list(views_result.get("views") or [])
    part_cls_info = dict(views_result.get("part_classification") or {})
    raw_part_class = str(part_cls_info.get("part_class") or "").upper()
    part_class = raw_part_class or "PRISMATIC"
    comp_family_norm = str(part_cls_info.get("component_family") or "unknown").strip().lower()

    md = ((layout or {}).get("title_block") or {}).get("metadata") or {}
    sheet_unit = _norm_unit(md.get("units") or views_result.get("unit"), "mm")
    mode_norm = str(value_mode or "nominal").strip().lower()
    if mode_norm not in ("nominal", "min", "max", "mean"):
        mode_norm = "nominal"

    filter_diagnostics: dict[str, Any] = {}
    dims, _, excluded_dims = _flatten_all_dims(
        views,
        characteristics,
        sheet_unit,
        value_mode=mode_norm,
        diagnostics_out=filter_diagnostics,
        unassigned_characteristics=views_result.get("unassigned_characteristics"),
    )
    thread_features, thread_warnings = _extract_thread_features(characteristics, views, sheet_unit)

    title_lines = ((layout or {}).get("title_block") or {}).get("lines") or []
    title_meta = ((layout or {}).get("title_block") or {}).get("metadata") or {}
    title_blob = " ".join(
        [str(line) for line in title_lines]
        + [str(title_meta.get(key) or "") for key in ("title", "description", "part_name", "drawing_name")]
    ).upper()
    hex_nut_hint = bool(re.search(r"\b(?:HEX\s*NUT|HEXAGON\s*NUT)\b", title_blob))
    if hex_nut_hint:
        linear_values = sorted(
            {float(d["nominal"]) for d in dims if d["cls"] in ("linear", "linear_dim")},
            reverse=True,
        )
        side_linear = [
            d for d in dims
            if d["cls"] in ("linear", "linear_dim")
            and d.get("view_type") in ("side", "left_side", "right_side")
        ]
        across_candidates = [
            d for d in dims
            if d["cls"] in ("linear", "linear_dim")
            and "MIN" not in d["text"].upper()
        ]
        across_dim = max(across_candidates, key=lambda d: d["nominal"], default=None)
        across_values = sorted(
            {round(float(d["nominal"]), 4) for d in across_candidates},
            reverse=True,
        )
        if across_values:
            max_nominal = across_values[0]
            lower_candidates = [
                d for d in across_candidates
                if d["nominal"] < max_nominal
                and d["nominal"] >= max_nominal * 0.90
                and "MIN" not in d["text"].upper()
            ]
            nominal_pair = next(
                (
                    d for d in across_candidates
                    if d["nominal"] == max_nominal
                    and "MIN" not in d["text"].upper()
                ),
                None,
            )
            if nominal_pair is not None and lower_candidates:
                across_dim = nominal_pair
            elif nominal_pair is not None:
                across_dim = nominal_pair
        thickness_candidates = [
            d for d in dims
            if d["cls"] in ("linear", "linear_dim")
            and d["nominal"] < across_dim["nominal"] * 0.75
            and "MIN" not in d["text"].upper()
        ]
        thickness_dim = max(
            thickness_candidates,
            key=lambda d: d["nominal"],
            default=max(
                (d for d in side_linear if "MIN" not in d["text"].upper()),
                key=lambda d: d["nominal"],
                default=None,
            ),
        )
        if across_dim is not None and thickness_dim is not None:
            across_flats = float(across_dim["nominal"])
            thickness = float(thickness_dim["nominal"])
            bore_diameter = None
            for thread in thread_features:
                nominal = thread.get("nominal_diameter")
                pitch = thread.get("pitch")
                if nominal and pitch:
                    bore_diameter = round(float(nominal) - 1.082532 * float(pitch), 6)
            features = [
                {
                    "type": "base_block",
                    "length": across_flats,
                    "width": across_flats,
                    "thickness": thickness,
                    "profile": "hexagon",
                    "hex_across_flats": across_flats,
                    "circum_diameter": across_flats,
                    "unit": sheet_unit,
                    "source_views": [across_dim.get("view_label"), thickness_dim.get("view_label")],
                    "source_dims": [across_dim.get("text"), thickness_dim.get("text")],
                    "feature_id": "F001",
                }
            ]
            if bore_diameter:
                features.append(
                    {
                        "type": "hole",
                        "diameter": bore_diameter,
                        "position": [across_flats / 2.0, across_flats / 2.0],
                        "through": True,
                        "depth": None,
                        "geometry_status": "specified",
                        "needs_review": False,
                        "unit": sheet_unit,
                        "source_view_id": (thread_features[0].get("source_view_id") if thread_features else None),
                        "source_dim_id": (thread_features[0].get("source_dim_id") if thread_features else None),
                        "feature_id": "F002",
                    }
                )
            features.extend(thread_features)
            for feature_index, feature in enumerate(features, start=1):
                feature.setdefault("feature_id", f"F{feature_index:03d}")
            warnings = [
                "Hex-nut envelope reconstructed from explicit across-flats, thickness, and thread evidence.",
            ] + thread_warnings
            _assign_extracted_feature_ids(features)
            _associate_thread_hosts(features, warnings)
            feature_correspondences = _build_feature_correspondences(features, views_result)
            hex_part_cls = {
                **part_cls_info,
                "part_class": "PRISMATIC",
                "component_family": "hex_nut",
                "component_family_confidence": max(0.85, float(part_cls_info.get("component_family_confidence") or 0.85)),
                "component_family_needs_review": False,
            }
            return {
                "part_class": "PRISMATIC",
                "component_family": "hex_nut",
                "component_family_confidence": hex_part_cls["component_family_confidence"],
                "unit": sheet_unit,
                "features": features,
                "build_warnings": warnings,
                "excluded_characteristics": excluded_dims,
                "thread_features": thread_features,
                "feature_correspondences": feature_correspondences,
                "projection_matches": views_result.get("projection_matches") or {},
                "part_classification": hex_part_cls,
            }

    rotational_profile: dict[str, Any] | None = None
    unsupported_families = {"gear", "sheet_metal", "casting", "forging"}
    is_unsupported = (part_class in ("UNKNOWN", "SHEET_METAL")) or (comp_family_norm in unsupported_families)
    unsupported_reason: Optional[str] = None
    if is_unsupported:
        features = []
        unsupported_reason = (
            f"Unsupported or ambiguous part classification ({part_class} / {comp_family_norm}); "
            "refusing silent conversion to generic cylinder or rectangular block."
        )
        warnings = [unsupported_reason]
    elif part_class == "TURNED":
        rot_out: dict[str, Any] = {}
        features, warnings = _extract_turned_features(
            dims,
            views,
            sheet_unit,
            part_cls_info=part_cls_info,
            views_result=views_result,
            layout=layout,
            excluded_dims=excluded_dims,
            profile_out=rot_out,
            filter_diagnostics=filter_diagnostics,
        )
        rotational_profile = rot_out or None
    elif part_class == "HYBRID":
        features, warnings = _extract_hybrid_features(dims, views, sheet_unit, part_cls_info=part_cls_info)
    else:
        features, warnings = _extract_prismatic_features(dims, views, None, sheet_unit, part_cls_info=part_cls_info)
    if not is_unsupported:
        features.extend(thread_features)
        warnings.extend(thread_warnings)
    if excluded_dims:
        excluded_ids = [str(d.get("id")) for d in excluded_dims if d.get("id") is not None]
        id_note = f" Source IDs: {', '.join(excluded_ids[:8])}." if excluded_ids else ""
        warnings.append(
            f"Excluded {len(excluded_dims)} characteristic(s) with unresolved or ambiguous view assignments from CAD geometry; review them before rebuilding."
            f"{id_note}"
        )

    if part_cls_info.get("needs_review"):
        warnings.append(
            f"Part classification ({part_class}, conf={part_cls_info.get('confidence')}) flagged needs_review."
        )

    for index, feature in enumerate(features, start=1):
        if not feature.get("feature_id"):
            feature["feature_id"] = f"F{index:03d}"

    _associate_thread_hosts(features, warnings)
    feature_correspondences = _build_feature_correspondences(features, views_result)

    missing_dimensions: list[str] = []
    if part_class == "TURNED":
        oc = next((f for f in features if f.get("type") == "outer_cylinder"), None)
        if oc is None or not oc.get("diameter"):
            missing_dimensions.append("outer_diameter")
        if oc is None or not oc.get("length"):
            missing_dimensions.append("length")
    elif part_class in ("PRISMATIC", "HYBRID"):
        bb_f = next((f for f in features if f.get("type") == "base_block"), None)
        if bb_f is None or not bb_f.get("length"):
            missing_dimensions.append("length")
        if bb_f is None or not bb_f.get("width"):
            missing_dimensions.append("width")
        if bb_f is None or not bb_f.get("thickness"):
            missing_dimensions.append("thickness")

    family_contract = {
        "part_class": part_class,
        "component_family": comp_family_norm,
        "supported": not is_unsupported,
        "strategy": (
            "unsupported_geometry" if is_unsupported
            else (
                "hybrid_flange_boss" if part_class == "HYBRID"
                else ("turned_revolve" if part_class == "TURNED" else "prismatic_extrude")
            )
        ),
        "unsupported_reason": unsupported_reason,
    }
    return {
        "schema_version": "1.0",
        "part_class": part_class,
        "component_family": part_cls_info.get("component_family") or "unknown",
        "component_family_confidence": float(part_cls_info.get("component_family_confidence") or 0.0),
        "geometry_eligible": not is_unsupported,
        "eligibility_status": "unsupported_geometry" if is_unsupported else "eligible",
        "unsupported_reason": unsupported_reason,
        "missing_dimensions": missing_dimensions,
        "component_family_contract": family_contract,
        "unit": sheet_unit,
        "value_mode": mode_norm,
        "part_classification": part_cls_info,
        "rotational_profile": rotational_profile,
        "features": features,
        "visual_feature_candidates": _visual_feature_candidates(views),
        "build_warnings": warnings,
        "excluded_characteristics": excluded_dims,
        "diagnostics": filter_diagnostics,
        "feature_view_associations": [
            {
                "feature_id": feature.get("feature_id"),
                "feature_type": feature.get("type"),
                "source_dim_id": feature.get("source_dim_id"),
                "source_view_id": feature.get("source_view_id"),
                "source_view_type": feature.get("source_view_type"),
                "source_view_label": feature.get("source_view_label"),
                "source_page": feature.get("source_page"),
                "balloon_number": feature.get("balloon_number"),
            }
            for feature in features
        ],
        "cross_view": views_result.get("cross_view") or {},
        "dimension_duplicates": views_result.get("dimension_duplicates") or [],
        "dimension_conflicts": views_result.get("dimension_conflicts") or [],
        "cross_view_consistency": views_result.get("cross_view_consistency") or [],
        "cross_view_review_required": bool(views_result.get("cross_view_review_required")),
        "feature_correspondences": feature_correspondences,
        "projection_matches": views_result.get("projection_matches") or {},
    }


def refresh_edited_feature_spec(
    new_spec: dict[str, Any],
    views_result: dict[str, Any] | None = None,
    characteristics: Sequence[dict[str, Any]] | None = None,
    *,
    prev_spec: dict[str, Any] | None = None,
    value_mode: str = "nominal",
    rotational_edited: bool = False,
) -> dict[str, Any]:
    """Preserve non-stale feature_spec metadata across edits and recompute dependent summaries."""
    spec = dict(new_spec)
    vr = dict(views_result or {})
    prev = dict(prev_spec or {})

    features = [dict(f) for f in (spec.get("features") or [])]
    _assign_extracted_feature_ids(features)
    spec["features"] = features

    part_class = str(spec.get("part_class") or prev.get("part_class") or "PRISMATIC").upper()
    spec["part_class"] = part_class
    sheet_unit = _norm_unit(spec.get("unit") or prev.get("unit") or vr.get("unit"), "mm")
    spec["unit"] = sheet_unit
    spec["value_mode"] = str(spec.get("value_mode") or prev.get("value_mode") or value_mode or "nominal")

    if not spec.get("part_classification"):
        spec["part_classification"] = vr.get("part_classification") or prev.get("part_classification") or {}
    pc_spec = spec["part_classification"]
    if not spec.get("component_family"):
        spec["component_family"] = pc_spec.get("component_family") or prev.get("component_family") or "unknown"
    if spec.get("component_family_confidence") is None:
        spec["component_family_confidence"] = float(pc_spec.get("component_family_confidence") or prev.get("component_family_confidence") or 0.0)

    views = list(vr.get("views") or [])
    if not spec.get("visual_feature_candidates"):
        spec["visual_feature_candidates"] = _visual_feature_candidates(views) or prev.get("visual_feature_candidates") or []

    # Preserve upstream view-level inspection metadata when views_res has it, else fall back to prev_spec
    for key, default_val in (
        ("cross_view", {}),
        ("dimension_duplicates", []),
        ("dimension_conflicts", []),
        ("cross_view_consistency", []),
        ("projection_matches", {}),
    ):
        val_vr = vr.get(key)
        spec[key] = val_vr if val_vr else (prev.get(key) if prev.get(key) is not None else default_val)
    spec["cross_view_review_required"] = bool(
        vr.get("cross_view_review_required") or prev.get("cross_view_review_required")
    )
    if prev.get("excluded_characteristics") and not spec.get("excluded_characteristics"):
        spec["excluded_characteristics"] = list(prev["excluded_characteristics"])

    warnings = list(spec.get("build_warnings") or [])
    _associate_thread_hosts(features, warnings)

    # Recompute feature_view_associations and feature_correspondences from the edited features
    spec["feature_view_associations"] = [
        {
            "feature_id": feature.get("feature_id"),
            "feature_type": feature.get("type"),
            "source_dim_id": feature.get("source_dim_id"),
            "source_view_id": feature.get("source_view_id"),
            "source_view_type": feature.get("source_view_type"),
            "source_view_label": feature.get("source_view_label"),
            "source_page": feature.get("source_page"),
            "balloon_number": feature.get("balloon_number"),
        }
        for feature in features
    ]
    views_for_corr = {
        **vr,
        "projection_matches": spec["projection_matches"],
        "dimension_conflicts": spec["dimension_conflicts"],
        "dimension_duplicates": spec["dimension_duplicates"],
    }
    spec["feature_correspondences"] = _build_feature_correspondences(features, views_for_corr)

    # Recompute or clear rotational_profile so edited diameter/length/part_class never leaves stale stations
    prev_profile = prev.get("rotational_profile")
    prev_has_taper = bool(
        isinstance(prev_profile, dict)
        and any(st.get("segment_type") == "tapered" for st in (prev_profile.get("stations") or []))
    )
    part_or_unit_changed = (
        prev.get("part_class") is not None and str(prev.get("part_class")).upper() != part_class
    ) or (
        prev.get("unit") is not None and _norm_unit(prev.get("unit"), "mm") != sheet_unit
    )

    if part_class != "TURNED":
        spec["rotational_profile"] = None
    elif prev_has_taper and not rotational_edited and not part_or_unit_changed:
        # Preserve explicit unmodeled taper stations when only non-rotational features (e.g. hole/thread) were edited
        preserved_rp = dict(prev_profile)
        preserved_rp["duplicates"] = spec["dimension_duplicates"]
        preserved_rp["conflicts"] = spec["dimension_conflicts"]
        spec["rotational_profile"] = preserved_rp
    else:
        dims, _, excluded_dims = _flatten_all_dims(
            views,
            characteristics,
            sheet_unit,
            value_mode=spec["value_mode"],
            unassigned_characteristics=vr.get("unassigned_characteristics"),
        )
        diam_dims = [
            d for d in dims
            if "diam" in d["cls"] or d["cls"] == "taper_dim" or d["text"].lstrip().startswith(("Ø", "⌀", "ø", "∅"))
        ]
        lin_dims = [d for d in dims if d["cls"] in ("linear", "linear_dim", "depth")]
        reconcile_info = reconcile_rotational_dimensions(diam_dims, lin_dims, views_result=views_for_corr)
        superseded_ids = reconcile_info["superseded_ids"]
        dim_by_id = {
            d.get("id"): dict(d)
            for d in [*diam_dims, *lin_dims]
            if d.get("id") is not None and d.get("id") not in superseded_ids
        }
        # Reflect any edited feature values into dim_by_id copies so source_references match edited nominals
        for feat in features:
            if feat.get("type") not in ("outer_cylinder", "shaft_segment", "step", "taper"):
                continue
            sdid = feat.get("source_dim_id")
            if sdid in dim_by_id:
                nom_v = feat.get("diameter") if feat.get("diameter") is not None else feat.get("start_diameter")
                if nom_v is not None:
                    dim_by_id[sdid]["nominal"] = float(nom_v)
            ldid = feat.get("length_source_dim_id")
            if ldid in dim_by_id and feat.get("length") is not None:
                dim_by_id[ldid]["nominal"] = float(feat["length"])
        ambig = [
            {
                "dim_id": ed.get("id"),
                "text": ed.get("characteristic") or ed.get("text"),
                "reason": "unresolved_or_ambiguous_view_assignment",
            }
            for ed in excluded_dims
        ]
        spec["rotational_profile"] = assemble_rotational_profile_summary(
            sheet_unit=sheet_unit,
            features=features,
            dim_by_id=dim_by_id,
            reconcile_info=reconcile_info,
            ambiguous_dimensions=ambig,
            extra_warnings=warnings,
        )

    spec["build_warnings"] = list(dict.fromkeys(warnings))
    return spec


__all__ = [
    "RotationalSourceRef",
    "RotationalStation",
    "extract_features",
    "parse_table_characteristic_text",
    "reconcile_rotational_dimensions",
    "refresh_edited_feature_spec",
    "validate_rotational_stations",
]
