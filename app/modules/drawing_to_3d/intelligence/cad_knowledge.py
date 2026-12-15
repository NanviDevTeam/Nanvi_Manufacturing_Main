"""Comprehensive Engineering CAD Knowledge Base.
Contains ISO 286 Fit classifications, ISO 2768 general tolerance tables,
metric thread tables, metrology instrument recommendations, and geometry classification.
"""
from __future__ import annotations

import re
from typing import Any

# ISO 286 Hole & Shaft tolerance classifications
ISO_FIT_GUIDE: dict[str, tuple[str, str]] = {
    "H6": ("Precision clearance hole (ISO 286: EI = 0)", "Honing, precision boring, or jig grinding; inspect with Go/No-Go plug, bore gauge, or CMM"),
    "H7": ("Standard precision locating hole (ISO 286: EI = 0)", "Reaming or precision boring; inspect with Go/No-Go plug gauge, bore gauge, or CMM"),
    "H8": ("Medium clearance hole (ISO 286: EI = 0)", "Reaming or CNC boring; inspect with Go/No-Go plug gauge or bore gauge"),
    "H9": ("General clearance hole (ISO 286: EI = 0)", "Drilling or boring; inspect with Go/No-Go plug gauge or pin gauge"),
    "H11": ("Coarse clearance / pilot hole (ISO 286: EI = 0)", "Standard drilling or rough boring; inspect with Go/No-Go plug gauge or digital caliper"),
    "g6": ("Precision sliding / running shaft fit (ISO 286)", "CNC finish turning or cylindrical grinding; inspect with outside micrometer"),
    "f7": ("Close running shaft fit (ISO 286)", "Finish turning or cylindrical grinding; inspect with outside micrometer"),
    "h6": ("Precision datum / locating shaft (ISO 286: es = 0)", "Precision turning or cylindrical grinding; inspect with outside micrometer"),
    "h7": ("Standard locating shaft (ISO 286: es = 0)", "CNC finish turning; inspect with outside micrometer"),
    "h9": ("General machined shaft (ISO 286: es = 0)", "CNC turning; inspect with outside micrometer"),
    "k6": ("Transition shaft fit (light keying / locating)", "Precision CNC turning / grinding; inspect with outside micrometer"),
    "m6": ("Transition / tight locating shaft", "Precision CNC turning / grinding; inspect with outside micrometer"),
    "n6": ("Tight transition / light press fit", "Cylindrical grinding or precision turning; inspect with outside micrometer or CMM"),
    "p6": ("Light interference / press fit", "Cylindrical grinding; inspect with outside micrometer or CMM; thermal assembly verification"),
    "s6": ("Medium-heavy interference / permanent press fit", "Cylindrical grinding or precision turning; verify shaft runout and press allowance"),
}

# ISO 2768-1 general linear tolerance table (mm) -> (range_max, fine, medium, coarse, very_coarse)
ISO_2768_LINEAR: list[tuple[float, float, float, float, float]] = [
    (3.0, 0.05, 0.1, 0.2, 0.5),
    (6.0, 0.05, 0.1, 0.3, 0.5),
    (30.0, 0.1, 0.2, 0.5, 1.0),
    (120.0, 0.15, 0.3, 0.8, 1.5),
    (400.0, 0.2, 0.5, 1.2, 2.5),
    (1000.0, 0.3, 0.8, 2.0, 4.0),
    (2000.0, 0.5, 1.2, 3.0, 6.0),
]

# Standard ISO metric coarse thread pitches (mm)
METRIC_COARSE_PITCH: dict[int, float] = {
    3: 0.5, 4: 0.7, 5: 0.8, 6: 1.0, 8: 1.25, 10: 1.5,
    12: 1.75, 14: 2.0, 16: 2.0, 18: 2.5, 20: 2.5, 24: 3.0, 30: 3.5,
}


def explain_iso_fit(code: str) -> dict[str, str] | None:
    """Explain an ISO 286 fit code, describing its fit class and machining guidance."""
    if not code:
        return None
    normalized = code.strip()
    if normalized in ISO_FIT_GUIDE:
        meaning, guidance = ISO_FIT_GUIDE[normalized]
        return {"code": normalized, "meaning": meaning, "guidance": guidance}
    letter = normalized[0]
    if letter == "H":
        return {"code": normalized, "meaning": f"Hole tolerance zone {normalized} (ISO 286: EI = 0)", "guidance": "Ream or bore; inspect with Go/No-Go plug gauge or bore gauge"}
    if letter in {"s", "p", "r", "t", "u"}:
        return {"code": normalized, "meaning": f"Shaft tolerance zone {normalized} (interference fit)", "guidance": "Precision turn or grind; inspect with outside micrometer or CMM"}
    if letter in {"k", "m", "n"}:
        return {"code": normalized, "meaning": f"Shaft tolerance zone {normalized} (transition fit)", "guidance": "Precision turn or grind; inspect with outside micrometer"}
    if letter in {"f", "g", "h", "e", "d"}:
        return {"code": normalized, "meaning": f"Shaft tolerance zone {normalized} (clearance fit)", "guidance": "CNC turn; inspect OD with outside micrometer"}
    return None


def iso_2768_tolerance(nominal_mm: float, tol_class: str = "m") -> float:
    """Calculate ISO 2768-1 general tolerance value for a given nominal dimension."""
    cls_idx = {"f": 1, "m": 2, "c": 3, "v": 4}.get(tol_class.lower(), 2)
    for max_nom, f_val, m_val, c_val, v_val in ISO_2768_LINEAR:
        if nominal_mm <= max_nom:
            return (max_nom, f_val, m_val, c_val, v_val)[cls_idx]
    return ISO_2768_LINEAR[-1][cls_idx]


def recommend_instrument(
    feature_name: str = "",
    tolerance_mm: float | None = None,
    iso_fit: str | None = None,
    gdt_type: str | None = None,
) -> str:
    """Recommend the optimal metrology instrument for quality inspection."""
    low = (feature_name or "").casefold()
    if "thread" in low or re.search(r"\bm\d+\b", low):
        return "Thread Go/No-Go Plug/Ring Gauge"
    if gdt_type or any(k in low for k in ("coaxial", "concentric", "runout", "perpendicular", "flatness", "position")):
        return "CMM or Dial Test Indicator on V-Block (verify GD&T datum)"
    if "ra" in low or "roughness" in low or "finish" in low:
        return "Surface Roughness Tester (Profilometer)"
    if iso_fit:
        if iso_fit == "H11":
            return "Go/No-Go Plug Gauge / Digital Caliper"
        if iso_fit[0].isupper():
            return "Go/No-Go Plug Gauge / Bore Gauge / CMM"
        if iso_fit in {"s6", "p6", "n6"}:
            return "Outside Micrometer or CMM (with calibrated uncertainty)"
        return "Outside Micrometer"
    if "bore" in low or "hole" in low or "diameter" in low:
        if tolerance_mm is not None and tolerance_mm <= 0.05:
            return "Bore Gauge / Inside Micrometer / CMM"
        if tolerance_mm is not None and tolerance_mm <= 0.15:
            return "Pin Gauge / Digital Caliper"
    if tolerance_mm is not None:
        if tolerance_mm <= 0.02:
            return "Outside Micrometer / CMM"
        if tolerance_mm <= 0.08:
            return "Micrometer / Digital Caliper"
    return "Digital Vernier Caliper / Micrometer"


def classify_cad_geometry(text: str, features: dict[str, int] | None = None) -> dict[str, Any]:
    """Classify 3D geometry from drawing text and detected features."""
    low = (text or "").casefold()
    rotational_hits = re.findall(
        r"\b(turning|lathe|cylindrical|cylinder|rotational|coaxial|flange|neck|pilot|shaft|spindle|bushing|sleeve|collar|bore|tube)\b",
        low,
    )
    prismatic_hits = re.findall(
        r"\b(pocket|slot|plate|bracket|block|housing|wrench\s+flats|across\s+flats|keyway|milling)\b",
        low,
    )
    has_rot = len(rotational_hits) >= 2 or ("coaxial" in low and "cylinder" in low)
    has_pris = len(prismatic_hits) >= 1 or bool((features or {}).get("pocket") or (features or {}).get("slot") or (features or {}).get("flats"))

    if has_rot and has_pris:
        part_type = "hybrid_mill_turn"
        recommended_process = "Mill-Turn / 4-5 Axis Machining"
    elif has_rot:
        part_type = "rotational_turned"
        recommended_process = "CNC Turning / Lathe + Boring"
    else:
        part_type = "prismatic_milled"
        recommended_process = "3-Axis CNC Milling"

    views = sorted(set(re.findall(
        r"\b(front\s+view|top\s+view|side\s+view|section\s+[a-z]-[a-z]|detail\s+[a-z]|isometric)\b",
        low,
    )))

    return {
        "part_geometry_type": part_type,
        "recommended_process": recommended_process,
        "rotational_cues": sorted(set(rotational_hits)),
        "prismatic_cues": sorted(set(prismatic_hits)),
        "cad_views_detected": [v.title() for v in views],
    }


def extract_cad_annotations(text: str) -> dict[str, Any]:
    """Extract ISO fits, surface finishes, chamfers/radii, heat/surface treatments, and threads."""
    fits = []
    seen_fits = set()
    for m in re.finditer(
        r"(?:[Ø⌀@Oo]?\s*(?P<nom>(?<![./])\d+(?:\.\d+)?)\s*(?:\([^)]*?\b(?P<code_in>(?:H[6-9]|H1[01]|[ghf][6-9]|[kmnps]6))\b[^)]*\)|(?:\([^)]+\)\s*|\s*[+\-]\d+(?:\.\d+)?\s*/\s*(?:0|[+\-]?\d+(?:\.\d+)?)\s*)?(?:\(\s*)?\b(?P<code>(?:H[6-9]|H1[01]|[ghf][6-9]|[kmnps]6))\b(?:\s*\))?))",
        text,
    ):
        code = m.group("code_in") or m.group("code")
        info = explain_iso_fit(code)
        key = (m.group("nom") or "", code)
        if info and key not in seen_fits:
            seen_fits.add(key)
            fits.append({
                "nominal_mm": float(m.group("nom")) if m.group("nom") else None,
                "fit_code": code,
                "original_text": m.group(0).strip(),
                **info,
            })

    # Surface roughness (Ra values)
    surface_finishes = []
    for m in re.finditer(r"\b(?:ra\s*[:=]?\s*|n)(\d+(?:\.\d+)?)\s*(?:µm|um|\b)", text, re.IGNORECASE):
        try:
            val = float(m.group(1))
            surface_finishes.append({"type": "Ra", "value_um": val, "match": m.group(0).strip()})
        except ValueError:
            pass

    # Chamfers and Fillet radii
    chamfers = []
    for m in re.finditer(r"\b(?:c\s*[:=]?\s*|\b(?P<val>\d+(?:\.\d+)?)\s*x\s*45\s*°)", text, re.IGNORECASE):
        v = m.group("val") or m.group(0)
        chamfers.append(v.strip())

    fillets = []
    for m in re.finditer(r"\br\s*[:=]?\s*(\d+(?:\.\d+)?)\b", text, re.IGNORECASE):
        try:
            fillets.append(float(m.group(1)))
        except ValueError:
            pass

    # Metric Threads (e.g. M12, M16x2)
    threads = []
    for m in re.finditer(r"\bM(\d+)(?:\s*[xX]\s*(\d+(?:\.\d+)?))?\b", text):
        dia = int(m.group(1))
        pitch = float(m.group(2)) if m.group(2) else METRIC_COARSE_PITCH.get(dia, 1.5)
        threads.append({"thread": f"M{dia}x{pitch}", "diameter_mm": dia, "pitch_mm": pitch})

    return {
        "iso_fits": fits,
        "surface_finishes": surface_finishes,
        "chamfers": chamfers,
        "fillets_r": fillets,
        "threads": threads,
    }
