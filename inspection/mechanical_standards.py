"""Open-source mechanical CAD standards, formulas, and parametric 2D/3D profiles.

Implements standard, freely published engineering geometry and lookup tables
adapted from the open-source Python CAD ecosystem (``cq_warehouse`` /
``bd_warehouse`` Apache-2.0 thread/keyway/groove conventions and ``cq_gears``
Apache-2.0 analytical involute spur gear formulation):

1. ISO 68-1 / ISO 261 / ISO 724 Metric Screw Threads (M1..M68) & ASME B1.1
   Unified Screw Threads (UNC / UNF / UNEF / UN) & ISO 228 / ANSI Pipe Threads.
2. DIN 6885-1 / ISO R773 Parallel Shaft Keys & Hub Keyways (6 < d <= 230 mm).
3. DIN 471 (External Shaft) & DIN 472 (Internal Bore) Retaining-Ring / Circlip
   Grooves and general turned relief / O-ring grooves.
4. Analytical Involute Spur Gear 2D Closed Profile Generator (strictly simple,
   star-shaped non-self-intersecting polygon wire for CadQuery & build123d).
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

SQRT3 = math.sqrt(3.0)

# ---------------------------------------------------------------------------
# 1. ISO 68-1 / ISO 261 / ASME B1.1 Screw Thread Standards
# ---------------------------------------------------------------------------

# ISO 261 / ISO 724 Standard Coarse Pitch Table: nominal major diameter (mm) -> coarse pitch P (mm)
ISO_METRIC_COARSE_PITCH_MM: dict[float, float] = {
    1.0: 0.25,
    1.2: 0.25,
    1.4: 0.30,
    1.6: 0.35,
    1.8: 0.35,
    2.0: 0.40,
    2.2: 0.45,
    2.5: 0.45,
    3.0: 0.50,
    3.5: 0.60,
    4.0: 0.70,
    4.5: 0.75,
    5.0: 0.80,
    6.0: 1.00,
    7.0: 1.00,
    8.0: 1.25,
    10.0: 1.50,
    12.0: 1.75,
    14.0: 2.00,
    16.0: 2.00,
    18.0: 2.50,
    20.0: 2.50,
    22.0: 2.50,
    24.0: 3.00,
    27.0: 3.00,
    30.0: 3.50,
    33.0: 3.50,
    36.0: 4.00,
    39.0: 4.00,
    42.0: 4.50,
    45.0: 4.50,
    48.0: 5.00,
    52.0: 5.00,
    56.0: 5.50,
    60.0: 5.50,
    64.0: 6.00,
    68.0: 6.00,
}

# ASME B1.1 numbered screw gauge major diameters in inches (#0 .. #12)
UNIFIED_NUMBER_GAUGE_IN: dict[int, float] = {
    0: 0.060,
    1: 0.073,
    2: 0.086,
    3: 0.099,
    4: 0.112,
    5: 0.125,
    6: 0.138,
    8: 0.164,
    10: 0.190,
    12: 0.216,
}

# ISO 228-1 (BSP / G) & ANSI B1.20.1 (NPT) nominal pipe size -> (major_od_mm, tpi)
PIPE_THREAD_TABLE: dict[str, tuple[float, float]] = {
    "1/16": (7.723, 28.0),
    "1/8": (9.728, 28.0),
    "1/4": (13.157, 19.0),
    "3/8": (16.662, 19.0),
    "1/2": (20.955, 14.0),
    "5/8": (22.911, 14.0),
    "3/4": (26.441, 14.0),
    "1": (33.249, 11.0),
    "1-1/4": (41.910, 11.0),
    "1-1/2": (47.803, 11.0),
    "2": (59.614, 11.0),
}

_QTY_PREFIX_RE = re.compile(r"^\s*(\d+)\s*[xX×-]\s*(?=[M#.\dG]|BSP|NPT)", re.IGNORECASE)
_DEPTH_RE = re.compile(r"(?:⌵|⌴|↧|DEEP|DP|\bDEPTH\b)\s*[:=]?\s*(\d+(?:\.\d+)?|\.\d+)", re.IGNORECASE)
_THRU_RE = re.compile(r"\b(?:THRU|THROUGH)\b", re.IGNORECASE)

_METRIC_THREAD_RE = re.compile(
    r"(?<![A-Z0-9])M\s*(\d{1,3}(?:\.\d+)?)(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?"
    r"(?:\s*-\s*([3-9][A-Za-z][0-9A-Za-z]*))?(?![A-Z0-9])",
    re.IGNORECASE,
)
_UNIFIED_DEC_RE = re.compile(
    r"(?<![A-Z0-9])(\d*\.\d+)\s*-\s*(\d{1,3})\s*(UNC|UNF|UNEF|UNS|UN)(?:\s*-\s*([123][AB]))?\b",
    re.IGNORECASE,
)
_UNIFIED_FRAC_RE = re.compile(
    r"(?<![A-Z0-9])(?:(\d+)\s*[-\s])?(\d+)\s*/\s*(\d+)\s*\"?\s*-\s*(\d{1,3})\s*"
    r"(UNC|UNF|UNEF|UNS|UN)(?:\s*-\s*([123][AB]))?\b",
    re.IGNORECASE,
)
_UNIFIED_NUM_RE = re.compile(
    r"#\s*(\d{1,2})\s*-\s*(\d{1,3})\s*(UNC|UNF|UNEF|UNS|UN)(?:\s*-\s*([123][AB]))?\b",
    re.IGNORECASE,
)
_PIPE_THREAD_RE = re.compile(
    r"\b(?:(G|R|Rp|BSPP?|BSPT|NPT|NPTF)\s*(\d+(?:-\d+/\d+|/\d+)?)|(\d+(?:-\d+/\d+|/\d+)?)\s*\"?\s*(?:-\s*\d+\s*)?(BSPP?|BSPT|NPT|NPTF))\b",
    re.IGNORECASE,
)


def lookup_iso_coarse_pitch(major_mm: float) -> float:
    """Return ISO 261 coarse pitch (mm) for a metric nominal major diameter."""
    key = round(float(major_mm), 2)
    if key in ISO_METRIC_COARSE_PITCH_MM:
        return ISO_METRIC_COARSE_PITCH_MM[key]
    nearest = min(ISO_METRIC_COARSE_PITCH_MM.keys(), key=lambda d: abs(d - major_mm))
    if abs(nearest - major_mm) <= 0.25:
        return ISO_METRIC_COARSE_PITCH_MM[nearest]
    # Standard engineering power-law approximation for non-table sizes
    return round(max(0.25, 0.25 * round((0.45 * (major_mm ** 0.5)) / 0.25)), 2)


def compute_iso68_thread_geometry(major_mm: float, pitch_mm: float) -> dict[str, float]:
    """Compute exact ISO 68-1 / ASME B1.1 60-degree V-thread diameters in mm.

    Formulas (ISO 68-1):
    - Fundamental triangle height: H = (sqrt(3) / 2) * P
    - Basic profile radial thread height: H1 = (5 / 8) * H
    - Internal minor diameter: D1 = D - 2 * H1 = D - (5 / 4) * H = D - 1.08253175 * P
    - Pitch diameter: D2 = D - (3 / 4) * H = D - 0.64951905 * P
    - External root minor diameter: d3 = D - (17 / 12) * H = D - 1.226869 * P
    - Practical 75% tap drill diameter: D_tap = D - P
    """
    D = float(major_mm)
    P = float(pitch_mm)
    if D <= 0 or P <= 0 or P >= D * 0.6:
        raise ValueError(f"Invalid thread major diameter ({D}) or pitch ({P}).")
    H = (SQRT3 / 2.0) * P
    H1 = (5.0 / 8.0) * H
    D1 = max(0.1, D - 2.0 * H1)
    D2 = max(0.1, D - 0.75 * H)
    d3 = max(0.1, D - (17.0 / 12.0) * H)
    tap_drill = max(D1, D - P)
    return {
        "major_diameter_mm": round(D, 4),
        "pitch_mm": round(P, 4),
        "fundamental_H_mm": round(H, 5),
        "thread_height_H1_mm": round(H1, 5),
        "internal_minor_diameter_mm": round(D1, 4),
        "external_minor_diameter_mm": round(d3, 4),
        "pitch_diameter_mm": round(D2, 4),
        "tap_drill_diameter_mm": round(tap_drill, 4),
        "lead_chamfer_mm": round(min(max(0.5 * P, 0.25), 0.15 * D), 3),
    }


def parse_thread_callout(text: str | None, default_unit: str = "mm") -> Optional[dict[str, Any]]:
    """Parse metric, Unified (UNC/UNF), or BSP/NPT thread callouts into CAD geometry."""
    if not text:
        return None
    raw = str(text).strip()
    if not raw:
        return None

    # Reject dates or plain material/part codes like "M2" without digits or "M1000"
    qty = 1
    m_qty = _QTY_PREFIX_RE.match(raw)
    body = raw[m_qty.end():].strip() if m_qty else raw
    if m_qty:
        qty = max(1, int(m_qty.group(1)))

    unit_norm = str(default_unit or "mm").strip().lower()
    unit_scale_to_mm = 25.4 if unit_norm in {"in", "inch", "inches", '"'} else (10.0 if unit_norm == "cm" else 1.0)

    depth_raw: Optional[float] = None
    m_dep = _DEPTH_RE.search(raw)
    if m_dep:
        depth_raw = float(m_dep.group(1))
    is_thru = bool(_THRU_RE.search(raw))

    # 1. ISO Metric Thread (e.g. "M10x1.5 - 6H", "M8", "4x M6x1.0 ↧ 12")
    m_iso = _METRIC_THREAD_RE.search(body)
    if m_iso:
        major_mm = float(m_iso.group(1))
        if not (1.0 <= major_mm <= 120.0):
            return None
        explicit_pitch = float(m_iso.group(2)) if m_iso.group(2) else None
        tol_class = (m_iso.group(3) or "").strip()
        # Require either explicit pitch, tolerance class, depth/tap keyword, or exact M<number> token
        if explicit_pitch is None and not tol_class and not m_dep and not is_thru:
            if not re.search(r"\b(?:TAP|TAPPED|THD|THREAD|DRILL|HOLE)\b", raw, re.IGNORECASE):
                if not re.fullmatch(r"M\s*\d{1,2}(?:\.\d+)?", body, re.IGNORECASE):
                    return None
        pitch_mm = explicit_pitch if explicit_pitch is not None else lookup_iso_coarse_pitch(major_mm)
        if pitch_mm <= 0 or pitch_mm >= major_mm * 0.5:
            return None
        geom = compute_iso68_thread_geometry(major_mm, pitch_mm)
        is_internal: Optional[bool] = None
        if tol_class:
            # ISO 965: uppercase letter (6H, 7G) = internal nut/tapped hole; lowercase (6g, 6h) = external bolt/shaft
            letters = [ch for ch in tol_class if ch.isalpha()]
            if letters:
                is_internal = letters[0].isupper()
        if is_internal is None and (m_dep or is_thru or re.search(r"\b(?:TAP|TAPPED|HOLE|DRILL)\b", raw, re.I)):
            is_internal = True
        designation = f"M{major_mm:g}x{pitch_mm:g}" if explicit_pitch else f"M{major_mm:g}"
        if tol_class:
            designation = f"{designation}-{tol_class}"
        return {
            "designation": designation,
            "standard": "ISO_METRIC",
            "qty": qty,
            "tolerance_class": tol_class or None,
            "is_internal": is_internal,
            "through": is_thru,
            "depth_mm": round(depth_raw * unit_scale_to_mm, 4) if depth_raw is not None else None,
            "pitch_inferred": explicit_pitch is None,
            **geom,
        }

    # 2. Unified Decimal Inch Thread (e.g. ".375-16 UNC-2B", "0.500-13 UNC")
    m_udec = _UNIFIED_DEC_RE.search(body)
    if m_udec:
        major_in = float(m_udec.group(1))
        tpi = float(m_udec.group(2))
        series = m_udec.group(3).upper()
        fit_cls = (m_udec.group(4) or "").upper()
        if major_in <= 0 or tpi <= 0:
            return None
        geom = compute_iso68_thread_geometry(major_in * 25.4, 25.4 / tpi)
        is_internal = True if fit_cls.endswith("B") else (False if fit_cls.endswith("A") else None)
        if is_internal is None and (m_dep or is_thru or re.search(r"\b(?:TAP|TAPPED|HOLE|DRILL)\b", raw, re.I)):
            is_internal = True
        desig = f"{major_in:g}-{int(tpi)} {series}" + (f"-{fit_cls}" if fit_cls else "")
        return {
            "designation": desig,
            "standard": "UNIFIED",
            "series": series,
            "tpi": tpi,
            "qty": qty,
            "tolerance_class": fit_cls or None,
            "is_internal": is_internal,
            "through": is_thru,
            "depth_mm": round(depth_raw * unit_scale_to_mm, 4) if depth_raw is not None else None,
            "pitch_inferred": False,
            **geom,
        }

    # 3. Unified Fractional Inch Thread (e.g. "1/4-20 UNC-2B", "1-1/8 - 7 UNC")
    m_ufrac = _UNIFIED_FRAC_RE.search(body)
    if m_ufrac:
        whole = float(m_ufrac.group(1) or 0.0)
        num = float(m_ufrac.group(2))
        den = float(m_ufrac.group(3))
        tpi = float(m_ufrac.group(4))
        series = m_ufrac.group(5).upper()
        fit_cls = (m_ufrac.group(6) or "").upper()
        if den <= 0 or tpi <= 0:
            return None
        major_in = whole + num / den
        geom = compute_iso68_thread_geometry(major_in * 25.4, 25.4 / tpi)
        is_internal = True if fit_cls.endswith("B") else (False if fit_cls.endswith("A") else None)
        if is_internal is None and (m_dep or is_thru or re.search(r"\b(?:TAP|TAPPED|HOLE|DRILL)\b", raw, re.I)):
            is_internal = True
        frac_txt = f"{int(whole)}-{int(num)}/{int(den)}" if whole > 0 else f"{int(num)}/{int(den)}"
        desig = f"{frac_txt}-{int(tpi)} {series}" + (f"-{fit_cls}" if fit_cls else "")
        return {
            "designation": desig,
            "standard": "UNIFIED",
            "series": series,
            "tpi": tpi,
            "qty": qty,
            "tolerance_class": fit_cls or None,
            "is_internal": is_internal,
            "through": is_thru,
            "depth_mm": round(depth_raw * unit_scale_to_mm, 4) if depth_raw is not None else None,
            "pitch_inferred": False,
            **geom,
        }

    # 4. Unified Numbered Gauge Thread (e.g. "#10-32 UNF-2B")
    m_unum = _UNIFIED_NUM_RE.search(body)
    if m_unum:
        gauge = int(m_unum.group(1))
        tpi = float(m_unum.group(2))
        series = m_unum.group(3).upper()
        fit_cls = (m_unum.group(4) or "").upper()
        major_in = UNIFIED_NUMBER_GAUGE_IN.get(gauge)
        if major_in is None or tpi <= 0:
            return None
        geom = compute_iso68_thread_geometry(major_in * 25.4, 25.4 / tpi)
        is_internal = True if fit_cls.endswith("B") else (False if fit_cls.endswith("A") else None)
        desig = f"#{gauge}-{int(tpi)} {series}" + (f"-{fit_cls}" if fit_cls else "")
        return {
            "designation": desig,
            "standard": "UNIFIED",
            "series": series,
            "tpi": tpi,
            "qty": qty,
            "tolerance_class": fit_cls or None,
            "is_internal": is_internal,
            "through": is_thru,
            "depth_mm": round(depth_raw * unit_scale_to_mm, 4) if depth_raw is not None else None,
            "pitch_inferred": False,
            **geom,
        }

    # 5. Pipe Thread (BSP / G / NPT, e.g. "G 1/4", "1/2 NPT")
    m_pipe = _PIPE_THREAD_RE.search(body)
    if m_pipe:
        prefix = (m_pipe.group(1) or m_pipe.group(4) or "G").upper()
        size_key = (m_pipe.group(2) or m_pipe.group(3) or "").strip()
        if size_key in PIPE_THREAD_TABLE:
            od_mm, tpi = PIPE_THREAD_TABLE[size_key]
            geom = compute_iso68_thread_geometry(od_mm, 25.4 / tpi)
            return {
                "designation": f"{prefix} {size_key}",
                "standard": "NPT" if "NPT" in prefix else "BSP",
                "tpi": tpi,
                "qty": qty,
                "tolerance_class": None,
                "is_internal": True if m_dep or is_thru else None,
                "through": is_thru,
                "depth_mm": round(depth_raw * unit_scale_to_mm, 4) if depth_raw is not None else None,
                "pitch_inferred": False,
                **geom,
            }

    return None


# ---------------------------------------------------------------------------
# 2. DIN 6885-1 / ISO R773 Parallel Shaft & Hub Keyway Standards
# ---------------------------------------------------------------------------

# Format: (d_min_exclusive_mm, d_max_inclusive_mm, width_b_mm, height_h_mm, shaft_t1_mm, hub_t2_mm)
DIN_6885_TABLE: tuple[tuple[float, float, float, float, float, float], ...] = (
    (6.0, 8.0, 2.0, 2.0, 1.2, 1.0),
    (8.0, 10.0, 3.0, 3.0, 1.8, 1.4),
    (10.0, 12.0, 4.0, 4.0, 2.5, 1.8),
    (12.0, 17.0, 5.0, 5.0, 3.0, 2.3),
    (17.0, 22.0, 6.0, 6.0, 3.5, 2.8),
    (22.0, 30.0, 8.0, 7.0, 4.0, 3.3),
    (30.0, 38.0, 10.0, 8.0, 5.0, 3.3),
    (38.0, 44.0, 12.0, 8.0, 5.0, 3.3),
    (44.0, 50.0, 14.0, 9.0, 5.5, 3.8),
    (50.0, 58.0, 16.0, 10.0, 6.0, 4.3),
    (58.0, 65.0, 18.0, 11.0, 7.0, 4.4),
    (65.0, 75.0, 20.0, 12.0, 7.5, 4.9),
    (75.0, 85.0, 22.0, 14.0, 9.0, 5.4),
    (85.0, 95.0, 25.0, 14.0, 9.0, 5.4),
    (95.0, 110.0, 28.0, 16.0, 10.0, 6.4),
    (110.0, 130.0, 32.0, 18.0, 11.0, 7.4),
    (130.0, 150.0, 36.0, 20.0, 12.0, 8.4),
    (150.0, 170.0, 40.0, 22.0, 13.0, 9.4),
    (170.0, 200.0, 45.0, 25.0, 15.0, 10.4),
    (200.0, 230.0, 50.0, 28.0, 17.0, 11.4),
)

_KEYWAY_TEXT_RE = re.compile(
    r"\b(?:KEY\s*WAY|KEY\s*SEAT|DIN\s*6885|ISO\s*R?\s*773)\b",
    re.IGNORECASE,
)
_KEYWAY_W_X_D_RE = re.compile(
    r"(\d+(?:\.\d+)?|\.\d+)\s*(?:JS9|P9|N9|H9|D10)?\s*[xX×]\s*(\d+(?:\.\d+)?|\.\d+)",
    re.IGNORECASE,
)
_KEYWAY_WIDTH_RE = re.compile(
    r"(?:KEY\s*WAY|KEY\s*SEAT)[^0-9]{0,20}(\d+(?:\.\d+)?|\.\d+)"
    r"|(\d+(?:\.\d+)?|\.\d+)\s*(?:mm\s*)?(?:JS9|P9|N9)\b",
    re.IGNORECASE,
)


def lookup_din6885_keyway(diameter_mm: float) -> Optional[dict[str, float | str]]:
    """Lookup DIN 6885-1 / ISO R773 standard parallel key & keyway dimensions for shaft/bore diameter (mm)."""
    d = float(diameter_mm)
    for d_min, d_max, b, h, t1, t2 in DIN_6885_TABLE:
        if d_min < d <= d_max or (d_min == 6.0 and abs(d - 6.0) <= 1e-4):
            return {
                "width_mm": b,
                "key_height_mm": h,
                "shaft_depth_t1_mm": t1,
                "hub_depth_t2_mm": t2,
                "standard": "DIN 6885-1 / ISO R773",
            }
    return None


def lookup_din6885_by_width(width_b_mm: float) -> Optional[dict[str, float | str]]:
    """Lookup DIN 6885-1 depths t1 and t2 when only nominal keyway width (e.g. '8 JS9') is given."""
    w = float(width_b_mm)
    for _, _, b, h, t1, t2 in DIN_6885_TABLE:
        if abs(b - w) <= 0.05:
            return {
                "width_mm": b,
                "key_height_mm": h,
                "shaft_depth_t1_mm": t1,
                "hub_depth_t2_mm": t2,
                "standard": "DIN 6885-1 / ISO R773",
            }
    return None


def parse_keyway_callout(
    text: str | None,
    *,
    reference_diameter_mm: float | None = None,
    is_hub: bool = True,
    default_unit: str = "mm",
) -> Optional[dict[str, Any]]:
    """Parse explicit keyway/keyseat text or ISO fit callouts (e.g. 'KEYWAY 8x3.3', 'KEYWAY 6 JS9', 'DIN 6885')."""
    if not text:
        return None
    raw = str(text).strip()
    has_kw = bool(_KEYWAY_TEXT_RE.search(raw))
    m_fit_only = re.search(r"\b(\d+(?:\.\d+)?)\s*(JS9|P9)\b", raw)
    if not has_kw and not m_fit_only:
        return None

    u = str(default_unit or "mm").strip().lower()
    scale = 25.4 if u in {"in", "inch", "inches", '"'} else (10.0 if u == "cm" else 1.0)

    # 1. Explicit width x depth (e.g. "KEYWAY 8 x 3.3", "KEYSEAT 0.250 x 0.125")
    m_wxd = _KEYWAY_W_X_D_RE.search(raw)
    if m_wxd and has_kw:
        v1 = float(m_wxd.group(1)) * scale
        v2 = float(m_wxd.group(2)) * scale
        width_mm = max(v1, v2)
        depth_mm = min(v1, v2)
        if width_mm > 0 and depth_mm > 0:
            return {
                "width_mm": round(width_mm, 4),
                "depth_mm": round(depth_mm, 4),
                "location": "bore" if is_hub else "shaft",
                "depth_estimated": False,
                "standard": "explicit",
            }

    # 2. Explicit width + DIN 6885 depth lookup (e.g. "KEYWAY 8 JS9" or "8 P9")
    m_w = _KEYWAY_WIDTH_RE.search(raw)
    w_raw = m_w.group(1) or m_w.group(2) if m_w else (m_fit_only.group(1) if m_fit_only else None)
    if w_raw is not None:
        width_mm = float(w_raw) * scale
        std = lookup_din6885_by_width(width_mm)
        if std is None and reference_diameter_mm:
            std = lookup_din6885_keyway(reference_diameter_mm)
        if std is not None:
            loc = "bore" if (is_hub and "P9" not in raw.upper()) else "shaft"
            depth_mm = float(std["hub_depth_t2_mm"] if loc == "bore" else std["shaft_depth_t1_mm"])
            return {
                "width_mm": round(width_mm, 4),
                "depth_mm": round(depth_mm, 4),
                "location": loc,
                "depth_estimated": True,
                "standard": str(std["standard"]),
            }

    # 3. Standard reference only ("KEYWAY PER DIN 6885") with known shaft/bore diameter
    if has_kw and reference_diameter_mm and reference_diameter_mm > 0:
        std = lookup_din6885_keyway(reference_diameter_mm)
        if std is not None:
            loc = "bore" if is_hub else "shaft"
            depth_mm = float(std["hub_depth_t2_mm"] if loc == "bore" else std["shaft_depth_t1_mm"])
            return {
                "width_mm": float(std["width_mm"]),
                "depth_mm": round(depth_mm, 4),
                "location": loc,
                "depth_estimated": True,
                "standard": str(std["standard"]),
            }
    return None


# ---------------------------------------------------------------------------
# 3. DIN 471 / DIN 472 Retaining-Ring (Circlip) Grooves
# ---------------------------------------------------------------------------

# Nominal shaft diameter d1 (mm) -> (groove_diameter_d2_mm, groove_width_m_mm)
DIN_471_SHAFT_GROOVES: dict[int, tuple[float, float]] = {
    4: (3.8, 0.50),
    5: (4.8, 0.70),
    6: (5.7, 0.80),
    7: (6.7, 0.90),
    8: (7.6, 0.90),
    9: (8.6, 1.10),
    10: (9.6, 1.10),
    12: (11.5, 1.10),
    14: (13.4, 1.10),
    15: (14.3, 1.10),
    16: (15.2, 1.10),
    17: (16.2, 1.10),
    18: (17.0, 1.30),
    20: (19.0, 1.30),
    22: (21.0, 1.30),
    24: (22.9, 1.30),
    25: (23.9, 1.30),
    28: (26.6, 1.60),
    30: (28.6, 1.60),
    32: (30.3, 1.60),
    35: (33.0, 1.60),
    38: (36.0, 1.85),
    40: (37.5, 1.85),
    42: (39.5, 1.85),
    45: (42.5, 1.85),
    48: (45.5, 1.85),
    50: (47.0, 2.15),
    55: (52.0, 2.15),
    60: (57.0, 2.15),
    65: (62.0, 2.65),
    70: (67.0, 2.65),
    75: (72.0, 2.65),
    80: (76.5, 2.65),
    85: (81.5, 3.15),
    90: (86.5, 3.15),
    95: (91.5, 3.15),
    100: (96.5, 3.15),
}

# Nominal bore diameter D1 (mm) -> (groove_diameter_d2_mm, groove_width_m_mm)
DIN_472_BORE_GROOVES: dict[int, tuple[float, float]] = {
    8: (8.4, 0.90),
    10: (10.4, 1.10),
    12: (12.5, 1.10),
    14: (14.6, 1.10),
    15: (15.7, 1.10),
    16: (16.8, 1.10),
    17: (17.8, 1.10),
    18: (19.0, 1.10),
    20: (21.0, 1.10),
    22: (23.0, 1.10),
    24: (25.2, 1.30),
    25: (26.2, 1.30),
    28: (29.4, 1.30),
    30: (31.4, 1.30),
    32: (33.7, 1.30),
    35: (37.0, 1.60),
    37: (39.0, 1.60),
    40: (42.5, 1.85),
    42: (44.5, 1.85),
    45: (47.5, 1.85),
    47: (49.5, 1.85),
    50: (53.0, 2.15),
    52: (55.0, 2.15),
    55: (58.0, 2.15),
    60: (63.0, 2.15),
    62: (65.0, 2.15),
    65: (68.0, 2.65),
    70: (73.0, 2.65),
    72: (75.0, 2.65),
    75: (78.0, 2.65),
    80: (83.5, 2.65),
    85: (88.5, 3.15),
    90: (93.5, 3.15),
    100: (103.5, 3.15),
}


def lookup_retaining_ring_groove(standard: str, nominal_dia_mm: float) -> Optional[dict[str, Any]]:
    """Lookup DIN 471 (external shaft) or DIN 472 (internal bore) circlip groove dimensions."""
    key = int(round(float(nominal_dia_mm)))
    if abs(key - float(nominal_dia_mm)) > 0.25:
        return None
    std = str(standard).strip().upper()
    if "471" in std or std == "SHAFT":
        if key not in DIN_471_SHAFT_GROOVES:
            return None
        d2, m = DIN_471_SHAFT_GROOVES[key]
        return {
            "standard": "DIN 471",
            "location": "outer",
            "nominal_diameter_mm": float(key),
            "groove_diameter_mm": d2,
            "width_mm": m,
            "depth_mm": round((float(key) - d2) / 2.0, 4),
        }
    if "472" in std or std == "BORE":
        if key not in DIN_472_BORE_GROOVES:
            return None
        d2, m = DIN_472_BORE_GROOVES[key]
        return {
            "standard": "DIN 472",
            "location": "inner",
            "nominal_diameter_mm": float(key),
            "groove_diameter_mm": d2,
            "width_mm": m,
            "depth_mm": round((d2 - float(key)) / 2.0, 4),
        }
    return None


# ---------------------------------------------------------------------------
# 4. True Analytical Involute Spur Gear Profile Generator (cq_gears math)
# ---------------------------------------------------------------------------

def involute_gear_profile_points(
    module: float,
    teeth: int,
    *,
    pressure_angle_deg: float = 20.0,
    profile_shift: float | None = None,
    clearance_factor: float = 0.25,
    flank_steps: int = 9,
) -> list[tuple[float, float]]:
    """Generate a closed, strictly non-self-intersecting 2D involute spur gear profile in (x, y) mm.

    Uses standard ISO 53 / ``cq_gears`` involute parameterization:
    - Pitch radius: r_p = m * z / 2
    - Base radius: r_b = r_p * cos(alpha)
    - Automatic minimum profile shift x when z < 17 (if not explicitly set) to prevent undercut.
    - Polar angles around (0, 0) strictly increase monotonically across every tooth's right flank,
      addendum tip, left flank, and dedendum root, guaranteeing a valid OpenCASCADE B-Rep wire.
    """
    m = float(module)
    z = int(teeth)
    if not math.isfinite(m) or m <= 0:
        raise ValueError("Gear module must be positive.")
    if z < 6:
        raise ValueError("Gear requires at least 6 teeth.")
    alpha = math.radians(float(pressure_angle_deg))
    if not (math.radians(10.0) <= alpha <= math.radians(35.0)):
        raise ValueError("Gear pressure angle must be between 10 and 35 degrees.")

    # Auto undercut-avoidance shift x for small pinions when unspecified, capped gently
    if profile_shift is None:
        sin_a = math.sin(alpha)
        min_z = 2.0 / (sin_a * sin_a)
        x_shift = max(0.0, min(0.45, (min_z - z) / min_z)) if z < min_z else 0.0
    else:
        x_shift = float(profile_shift)

    r_p = 0.5 * m * z
    r_b = r_p * math.cos(alpha)
    r_a = r_p + (1.0 + x_shift) * m
    r_f = max(0.2 * m, r_p - (1.0 + clearance_factor - x_shift) * m)

    inv_alpha = math.tan(alpha) - alpha
    # Half angular tooth thickness at pitch circle and at base circle
    psi_p = (math.pi / (2.0 * z)) + (2.0 * x_shift * math.tan(alpha)) / z
    psi_b = psi_p + inv_alpha
    half_pitch_angle = math.pi / z

    # Clamp base angular half-width below valley midpoint so adjacent teeth never collide at root
    max_half_ang = half_pitch_angle * 0.88
    if psi_b > max_half_ang and r_f < r_b:
        psi_b = max_half_ang

    r_start = max(r_b, r_f)

    def beta_at(r: float) -> float:
        if r <= r_b + 1e-12:
            return psi_b
        phi = math.acos(min(1.0, r_b / r))
        inv_phi = math.tan(phi) - phi
        return psi_b - inv_phi

    # Trim addendum radius if tooth becomes pointed before r_a
    r_tip = r_a
    if beta_at(r_tip) < 0.003:
        lo, hi = r_start, r_a
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if beta_at(mid) >= 0.003:
                lo = mid
            else:
                hi = mid
        r_tip = lo

    steps = max(4, int(flank_steps))
    radii = [r_start + (r_tip - r_start) * (k / steps) for k in range(steps + 1)]
    betas = [beta_at(r) for r in radii]

    pts: list[tuple[float, float]] = []
    pitch_step = 2.0 * math.pi / z
    for i in range(z):
        tc = i * pitch_step
        # 1. Root-to-base radial transition on right flank if dedendum lies below base circle
        if r_f < r_b - 1e-6:
            ang_r0 = tc - betas[0]
            pts.append((r_f * math.cos(ang_r0), r_f * math.sin(ang_r0)))

        # 2. Right involute flank (r_start -> r_tip)
        for r, b in zip(radii, betas):
            ang = tc - b
            pts.append((r * math.cos(ang), r * math.sin(ang)))

        # 3. Tip land midpoint at addendum circle
        pts.append((r_tip * math.cos(tc), r_tip * math.sin(tc)))

        # 4. Left involute flank (r_tip -> r_start)
        for r, b in zip(reversed(radii), reversed(betas)):
            ang = tc + b
            pts.append((r * math.cos(ang), r * math.sin(ang)))

        # 5. Base-to-root radial transition on left flank
        if r_f < r_b - 1e-6:
            ang_l0 = tc + betas[0]
            pts.append((r_f * math.cos(ang_l0), r_f * math.sin(ang_l0)))

        # 6. Dedendum root valley midpoint before next tooth
        ang_valley = tc + half_pitch_angle
        pts.append((r_f * math.cos(ang_valley), r_f * math.sin(ang_valley)))

    # Deduplicate any near-coincident consecutive vertices
    clean: list[tuple[float, float]] = []
    for x, y in pts:
        if not clean or math.hypot(x - clean[-1][0], y - clean[-1][1]) > 1e-5:
            clean.append((round(x, 6), round(y, 6)))
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1e-5:
        clean.pop()
    return clean


__all__ = [
    "ISO_METRIC_COARSE_PITCH_MM",
    "DIN_6885_TABLE",
    "DIN_471_SHAFT_GROOVES",
    "DIN_472_BORE_GROOVES",
    "lookup_iso_coarse_pitch",
    "compute_iso68_thread_geometry",
    "parse_thread_callout",
    "lookup_din6885_keyway",
    "lookup_din6885_by_width",
    "parse_keyway_callout",
    "lookup_retaining_ring_groove",
    "involute_gear_profile_points",
]
