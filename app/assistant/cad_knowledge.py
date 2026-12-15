"""Comprehensive Engineering CAD Diagram & Standards Knowledge Base for all Nanvi agents."""
from __future__ import annotations

import re
from typing import Any

# ISO 286 Hole & Shaft Fit classifications (general machining knowledge)
# ISO 286 Hole & Shaft tolerance zone classifications (never treat a single zone as a full mating fit)
ISO_FIT_GUIDE: dict[str, tuple[str, str]] = {
    "H6": ("Precision clearance hole", "Honing / precision boring / jig grinding; inspect with air or bore gauge"),
    "H7": ("Standard precision locating hole", "Reaming or precision boring; inspect with bore gauge / CMM / Go-NoGo plug"),
    "H8": ("Medium clearance hole", "Reaming or CNC boring; inspect with bore gauge / pin gauge"),
    "H9": ("General clearance hole", "Drilling or boring; inspect with pin gauge / micrometer"),
    "H11": ("Coarse clearance / pilot hole", "Standard drilling or rough boring; inspect with caliper or pin gauge"),
    "g6": ("Precision sliding / running shaft fit", "CNC finish turning or cylindrical grinding; inspect with micrometer"),
    "f7": ("Close running shaft fit", "Finish turning or cylindrical grinding; inspect with micrometer"),
    "h6": ("Precision datum / locating shaft", "Precision turning or cylindrical grinding; inspect with micrometer"),
    "h7": ("Standard locating shaft", "CNC finish turning; inspect with micrometer"),
    "h9": ("General machined shaft / neck fit", "CNC turning; inspect with micrometer / digital caliper"),
    "k6": ("Transition shaft fit (light keying)", "Precision CNC turning / grinding; inspect with micrometer"),
    "m6": ("Transition / tight locating shaft", "Precision CNC turning / grinding; inspect with micrometer"),
    "n6": ("Tight transition / light press fit", "Cylindrical grinding or precision turning; inspect with micrometer"),
    "p6": ("Light interference / press fit", "Cylindrical grinding; requires thermal/press assembly verification"),
    "s6": ("Medium-heavy interference / press fit", "Cylindrical grinding / precision turning; verify shaft runout and press allowance"),
    "H6": ("Hole tolerance zone H6 (ISO 286: lower deviation EI = 0; precision hole — limits depend on verified nominal size)", "Honing, precision boring, or jig grinding; inspect with Go/No-Go plug, bore gauge, or CMM"),
    "H7": ("Hole tolerance zone H7 (ISO 286: lower deviation EI = 0; standard locating hole — limits depend on verified nominal size)", "Reaming or precision boring; inspect with Go/No-Go plug gauge, bore gauge, or CMM"),
    "H8": ("Hole tolerance zone H8 (ISO 286: lower deviation EI = 0; medium clearance hole — limits depend on verified nominal size)", "Reaming or CNC boring; inspect with Go/No-Go plug gauge or bore gauge"),
    "H9": ("Hole tolerance zone H9 (ISO 286: lower deviation EI = 0; general clearance hole — limits depend on verified nominal size)", "Drilling or boring; inspect with Go/No-Go plug gauge or pin gauge"),
    "H11": ("Hole tolerance zone H11 (ISO 286: lower deviation EI = 0; coarse hole — limits depend on verified nominal size)", "Standard drilling or rough boring; inspect with Go/No-Go plug gauge (once ISO 286 limits are established)"),
    "g6": ("Shaft tolerance zone g6 (ISO 286: small negative upper deviation — typically paired in sliding/running fits; mating hole required)", "CNC finish turning or cylindrical grinding; inspect with outside micrometer"),
    "f7": ("Shaft tolerance zone f7 (ISO 286: negative upper deviation — typically paired in close running fits; mating hole required)", "Finish turning or cylindrical grinding; inspect with outside micrometer"),
    "h6": ("Shaft tolerance zone h6 (ISO 286: upper deviation es = 0 — precision datum shaft; limits depend on verified nominal size)", "Precision turning or cylindrical grinding; inspect with outside micrometer"),
    "h7": ("Shaft tolerance zone h7 (ISO 286: upper deviation es = 0 — standard locating shaft; limits depend on verified nominal size)", "CNC finish turning; inspect with outside micrometer"),
    "h9": ("Shaft tolerance zone h9 (ISO 286: upper deviation es = 0 — general machined shaft; limits depend on verified nominal size)", "CNC turning; inspect with outside micrometer"),
    "k6": ("Shaft tolerance zone k6 (ISO 286: typically paired in transition fits; mating hole tolerance required)", "Precision CNC turning / grinding; inspect with outside micrometer"),
    "m6": ("Shaft tolerance zone m6 (ISO 286: positive lower deviation — transition/tight locating shaft; mating hole required)", "Precision CNC turning / grinding; inspect with outside micrometer"),
    "n6": ("Shaft tolerance zone n6 (ISO 286: positive fundamental deviation — tight transition/press shaft; mating hole required)", "Cylindrical grinding or precision turning; inspect with outside micrometer or CMM"),
    "p6": ("Shaft tolerance zone p6 (ISO 286: positive fundamental deviation — typically paired in interference/press fits; mating hole required)", "Cylindrical grinding; inspect with outside micrometer or CMM"),
    "s6": ("Shaft tolerance zone s6 (ISO 286: positive fundamental deviation — typically paired in interference fits; mating hole tolerance required to establish actual fit)", "Cylindrical grinding or precision turning; inspect with outside micrometer or CMM (with suitable measurement uncertainty)"),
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

GDT_GUIDE: dict[str, tuple[str, str]] = {
    "position": ("True Position (⌖)", "Requires datum reference frame (A/B/C) and CMM or functional gauge check"),
    "perpendicularity": ("Perpendicularity (⟂)", "Squareness to datum plane/axis; inspect with CMM or square + dial indicator"),
    "parallelism": ("Parallelism (∥)", "Parallelism between faces/axes; inspect on surface plate with dial indicator or CMM"),
    "flatness": ("Flatness (⏥)", "Surface form control; inspect with surface plate + dial indicator or CMM"),
    "cylindricity": ("Cylindricity (⌭)", "Combined roundness + straightness + taper; inspect with CMM or roundness tester"),
    "concentricity": ("Concentricity / Coaxiality (◎)", "Coaxial alignment to datum axis; turn between centers/single setup and verify on CMM / V-block + dial indicator"),
    "coaxial": ("Coaxiality / Concentricity (◎)", "Machine coaxial bores/ODs in a single chucking setup where possible; verify with CMM or dial indicator"),
    "runout": ("Circular / Total Runout (↗/⌰)", "Rotational alignment relative to datum axis; inspect with V-block / centers + dial test indicator"),
    "profile": ("Surface / Line Profile (⌒/⌓)", "Complex 3D/2D contour tolerance; inspect via CMM or optical comparator"),
}

CAD_SYSTEM_PRIMER = (
    "CAD RULES (ISO 286/2768/1101, ASME Y14.5): "
    "OCR often reads Ø as '@', 'O', '0', or '9', and 'M16x2' as 'M16 X21'. "
    "ISO fits: H7/H11=clearance holes, g6/h9=running/locating shafts, s6/p6=press/interference fits. "
    "Classify rotational/coaxial parts (cylinders, flanges, bores, steps) as Turning+Boring (+Milling for wrench flats/slots)."
)

AGENT_ROLE_GUIDES: dict[str, str] = {
    "extract": "Focus on extracting all dimensions, overall stock envelope (L×W×H or Ø×L), unilateral/bilateral tolerances, ISO 286 fits (H7/H11/s6/h9), GD&T callouts, threads, surface finishes (Ra), chamfers/fillets, material grade, standards (ISO 2768/286/1101, ASTM), and reference weight. Flag OCR symbol artifacts (like '@' or '9' for 'Ø').",
    "features": "Identify every geometric feature: cylindrical steps/flanges/necks/pilots, coaxial bores, through-holes, blind holes, tapped threads, thread relief recesses, wrench flats (AF), slots, pockets, chamfers, fillets, and key control characteristics (<KCC>).",
    "feasible": "Evaluate manufacturability against machine envelopes, tightest linear/fit tolerances, GD&T coaxiality/runout, surface roughness (Ra), and rotational vs prismatic geometry (CNC Turning vs CNC Milling vs Mill-Turn).",
    "material": "Identify exact alloy/grade (e.g., Carbon Steel ASTM 1040, Mild Steel IS 2062, SS 304/316, Al 6061-T6), heat-treatment/hardness notes, machinability considerations, and exact source document.",
    "process": "Build a logical manufacturing sequence from raw stock: e.g., for cylindrical/coaxial parts -> Facing, Turning, Drilling, Boring, Tapping, plus Contour/Face Milling for wrench flats/slots, Grinding for tight fits/Ra, and Deburring.",
    "quality": "Assign a specific metrology instrument to every controlled dimension, ISO fit, thread, surface finish, and GD&T callout (e.g., Micrometer, Bore Gauge, CMM, Thread Go/No-Go Plug Gauge, Dial Indicator, Profilometer).",
    "risk": "Flag tight tolerances (≤ ±0.02 mm), interference fits (s6/p6), KCC/CTQ characteristics, coaxiality/runout stack-up, deep/small bores, and OCR symbol ambiguities.",
}


def agent_cad_guide(agent_id: str) -> str:
    role = AGENT_ROLE_GUIDES.get(agent_id, "")
    return f"{CAD_SYSTEM_PRIMER}\nROLE FOCUS: {role}".strip()


def explain_iso_fit(code: str) -> dict[str, str] | None:
    if not code:
        return None
    normalized = code.strip()
    if normalized in ISO_FIT_GUIDE:
        meaning, guidance = ISO_FIT_GUIDE[normalized]
        return {"code": normalized, "meaning": meaning, "guidance": guidance}
    letter = normalized[0]
    if letter == "H":
        return {"code": normalized, "meaning": "Hole-basis clearance/locating fit", "guidance": "Ream or bore; verify with bore/pin gauge"}
        return {"code": normalized, "meaning": f"Hole tolerance zone {normalized} (ISO 286: EI = 0; complete limits depend on verified nominal size)", "guidance": "Ream or bore; inspect with Go/No-Go plug gauge or bore gauge"}
    if letter in {"s", "p", "r", "t", "u"}:
        return {"code": normalized, "meaning": "Shaft-basis interference / press fit", "guidance": "Precision turn or grind; verify tight OD tolerance"}
        return {"code": normalized, "meaning": f"Shaft tolerance zone {normalized} (ISO 286: positive fundamental deviation; mating hole tolerance required to confirm interference)", "guidance": "Precision turn or grind; inspect with outside micrometer or CMM"}
    if letter in {"k", "m", "n"}:
        return {"code": normalized, "meaning": "Shaft-basis transition fit", "guidance": "Precision turn or grind; check mating bore"}
        return {"code": normalized, "meaning": f"Shaft tolerance zone {normalized} (ISO 286: mating hole tolerance required for fit class)", "guidance": "Precision turn or grind; inspect with outside micrometer"}
    if letter in {"f", "g", "h", "e", "d"}:
        return {"code": normalized, "meaning": "Shaft-basis clearance / running fit", "guidance": "CNC turn; verify OD with micrometer"}
        return {"code": normalized, "meaning": f"Shaft tolerance zone {normalized} (ISO 286: limits depend on verified nominal size and mating hole)", "guidance": "CNC turn; inspect OD with outside micrometer"}
    return None


def iso_2768_tolerance(nominal_mm: float, tol_class: str = "m") -> float:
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
    low = (feature_name or "").casefold()
    if "thread" in low or re.search(r"\bm\d+\b", low):
        return "Thread Go/No-Go Plug/Ring Gauge"
    if gdt_type or any(k in low for k in ("coaxial", "concentric", "runout", "perpendicular", "flatness", "position")):
        return "CMM or Dial Test Indicator on V-Block (verify GD&T datum)"
    if "ra" in low or "roughness" in low or "finish" in low:
        return "Surface Roughness Tester (Profilometer)"
    if iso_fit:
        if iso_fit == "H11":
            return "Go/No-Go Plug Gauge (confirm ISO 286 limits)"
        if iso_fit[0].isupper():
            return "Go/No-Go Plug Gauge / Bore Gauge / CMM"
        if iso_fit in {"s6", "p6", "n6"}:
            return "Outside Micrometer or CMM (with suitable uncertainty)"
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
    low = (text or "").casefold()
    rotational_hits = re.findall(
        r"\b(turning|lathe|cylindrical|cylinder|rotational|coaxial|flange|neck|pilot|shaft|spindle|bushing|sleeve|collar|bore|tube|outer\s+tube|section\s+a-a|t\.?s\.?c\.?)\b",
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
    elif has_rot:
        part_type = "rotational_turned"
    else:
        part_type = "prismatic_milled"
    views = sorted(set(re.findall(
        r"\b(front\s+view|top\s+view|side\s+view|section\s+[a-z]-[a-z]|detail\s+[a-z]|isometric|3d\s+model)\b",
        low,
    )))
    return {
        "part_geometry_type": part_type,
        "rotational_cues": sorted(set(rotational_hits)),
        "prismatic_cues": sorted(set(prismatic_hits)),
        "cad_views_detected": [v.title() for v in views],
    }


def extract_cad_annotations(text: str) -> dict[str, Any]:
    """Extract ISO fits, GD&T, surface finishes, chamfers/radii, heat/surface treatments, and KCC.
    Never converts uncertain numbers (e.g. 930.0) into Ø symbols; merges duplicate OCR variants and flags ambiguity."""
    fits: list[dict[str, Any]] = []
    fit_by_key: dict[tuple[Any, str], dict[str, Any]] = {}
    for m in re.finditer(
        r"(?:[Ø⌀@Oo]?\s*(?P<nom>(?<![./])\d+(?:\.\d+)?)\s*(?:\([^)]*?\b(?P<code_in>(?:H[6-9]|H1[01]|[ghf][6-9]|[kmnps]6))\b[^)]*\)|(?:\([^)]+\)\s*|\s*[+\-]\d+(?:\.\d+)?\s*/\s*(?:0|[+\-]?\d+(?:\.\d+)?)\s*)?(?:\(\s*)?\b(?P<code>(?:H[6-9]|H1[01]|[ghf][6-9]|[kmnps]6))\b(?:\s*\))?))",
        text,
    ):
        code = m.group("code_in") or m.group("code")
        start = max(0, m.start() - 25)
        snippet = text[start:m.end() + 15]
        raw_nom = m.group("nom")
        if not raw_nom and not re.search(r"\b(fit|iso|pilot|cylinder|neck|bore|step|tol)\b", snippet, re.I):
            continue
        info = explain_iso_fit(code)
        if not info:
            continue
        orig = m.group(0).strip()
        nom_val = float(raw_nom) if raw_nom else None
        # Leading zero (e.g. 053, 062) or zero nominal (e.g. 0 H11) indicates OCR symbol loss / missing digit
        zero_nominal = nom_val is not None and nom_val <= 0
        ocr_ambiguous = bool(
            zero_nominal
            or re.match(r"^(?:[@Oo]|0\d)", orig)
        )
        effective_nom = None if zero_nominal else nom_val
        key = (round(effective_nom, 4) if effective_nom is not None else orig.casefold(), code)
        if key in fit_by_key:
            existing = fit_by_key[key]
            existing["occurrence_count"] += 1
            if orig not in existing["raw_variants"]:
                existing["raw_variants"].append(orig)
            existing["verification_required"] = True
            existing["verification_note"] = (
                "Repeated callout or OCR variant detected ("
                + ", ".join(existing["raw_variants"])
                + ") — verify on original drawing whether separate features or duplicate extraction."
            )
            continue
        note = ""
        if zero_nominal:
            note = "Nominal diameter is unreadable or lost in OCR ('0') — complete ISO 286 tolerance limits cannot be established until verified from drawing."
        elif ocr_ambiguous:
            note = "Leading character (@/O/0) suggests OCR diameter-symbol distortion — verify raw callout region on original drawing."
        entry = {
            "nominal_mm": effective_nom,
            "fit_code": code,
            "original_text": orig,
            "raw_variants": [orig],
            "occurrence_count": 1,
            "verification_required": ocr_ambiguous,
            "verification_note": note,
            **info,
        }
        fit_by_key[key] = entry
        fits.append(entry)

    gdt = []
    seen_gdt = set()
    for key, (label, rule) in GDT_GUIDE.items():
        if re.search(rf"\b{key}\b", text, re.I):
            if label not in seen_gdt:
                seen_gdt.add(label)
                gdt.append({"type": label, "guidance": rule})
    for sym, label in (("⌖", "True Position (⌖)"), ("⟂", "Perpendicularity (⟂)"), ("∥", "Parallelism (∥)"),
                       ("⏥", "Flatness (⏥)"), ("⌭", "Cylindricity (⌭)"), ("◎", "Concentricity (◎)"), ("⌰", "Total Runout (⌰)")):
        if sym in text and label not in seen_gdt:
            seen_gdt.add(label)
            gdt.append({"type": label, "guidance": "Explicit GD&T symbol found on drawing"})

    chamfers = sorted(set(re.findall(r"\b\d+(?:\.\d+)?\s*(?:mm\s*)?[x×]\s*\d+\s*°(?:\s*chamfer)?", text, re.I)))
    radii = sorted(set(re.findall(r"\bR\s*\d+(?:\.\d+)?\b", text)))
    angles = sorted(set(re.findall(r"\b\d+(?:\.\d+)?\s*°", text)))
    kcc = bool(re.search(r"\b(KCC|CTQ|key\s+control\s+characteristic|critical\s+characteristic)\b", text, re.I))
    tsc = bool(re.search(r"\bT\.?S\.?C\.?\b|theoretical\s+sharp\s+corner", text, re.I))
    projection = (
        "Third Angle" if re.search(r"\bthird\s+angle\b", text, re.I)
        else ("First Angle" if re.search(r"\bfirst\s+angle\b", text, re.I) else None)
    )
    heat_treatment = sorted(set(re.findall(
        r"\b(?:\d{2}\s*[-–]?\s*\d{0,2}\s*HRC|case\s+harden\w*|carburiz\w*|nitrid\w*|normaliz\w*|anneal\w*|temper\w*)\b",
        text,
        re.I,
    )))
    surface_treatment = sorted(set(re.findall(
        r"\b(?:anodiz\w*|zinc\s+plat\w*|black\s+oxide|passivat\w*|powder\s+coat\w*|chromate|galvaniz\w*|electroless\s+nickel)\b",
        text,
        re.I,
    )))

    return {
        "iso_fits": fits,
        "gdt_callouts": gdt,
        "chamfers": chamfers,
        "radii": radii,
        "angles": angles,
        "has_kcc": kcc,
        "has_tsc": tsc,
        "projection": projection,
        "heat_treatment": heat_treatment,
        "surface_treatment": surface_treatment,
    }

