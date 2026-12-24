"""Universal 2D engineering drawing pattern library and structural fallback parser.

Pure-Python (stdlib-only) registry covering global 2D manufacturing drawing standards:
- ASME Y14.5 / Y14.6 / Y14.2, ISO 128 / 129 / 1101 / 286 / 1302 / 13715 / 21920 / 2553 / 2768 / 22081
- DIN 7168 / 6885 / 471 / 472 / 509 / 76 / 82 / 405
- JIS B 0405 / B 0001, BS 8888, GB/T 1804, GOST 30893, NF E04, Indian IS
- AWS A2.4 welding, ASME B46.1 surface texture, Rockwell/Vickers/Brinell hardness
- Multi-language qualifiers (EN, DE, FR, ES, IT, JA, ZH)
- Extended balloon numbering formats (1..999, 21-1, 21.1, 3A, #1, enclosed Unicode 1..50, negative 1..20)
- Future-proof structural fallback grammar for never-before-seen drawing callout structures.

Design contract:
- Every match returns either a structured dict matching `inspection.parser.DimensionSpec`
  schema (plus optional `sub_type` / `prefix_tag` / `fit_class` / `pattern_family` keys),
  or `None` for clearly non-dimensional prose, dates, timestamps, sheet metadata, etc.
- Unknown/novel structures parsed by the universal structural fallback ALWAYS set
  `needs_review=True` and conservative `confidence`, preserving zero-guess safety.
"""

from __future__ import annotations

import math
import re
from typing import Any

# ---------------------------------------------------------------------------
# Shared numeric & symbol building blocks
# ---------------------------------------------------------------------------

_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
_FRAC = r"(?:(\d+)\s*[-\s]\s*)?(\d+)\s*/\s*(\d+)"
_SIGNED = rf"[+-]\s*{_NUM}"
_ZERO_OR_SIGNED = rf"(?:[+-]\s*{_NUM}|0(?:\.0+)?)"

# Extended GD&T feature-control-frame symbols & modifiers (ISO 1101 / ASME Y14.5-2018)
EXTENDED_GDT_SPECS: list[tuple[str, str, bool | str, list[str]]] = [
    ("⊕", "position", True, [r"⌖", r"⊕", r"\(\+\)", r"\bTRUE\s+POSITION\b", r"\bPOSITION\b", r"\bPOS\b", r"\bTP\b"]),
    ("⌰", "total_runout", True, [r"⌰", r"↗↗", r"↗\s*↗", r"\bTOTAL\s+RUNOUT\b", r"\bTOT\s+RUNOUT\b", r"\bTIR\b"]),
    ("↗", "circular_runout", True, [r"↗", r"\bCIRCULAR\s+RUNOUT\b", r"\bRUNOUT\b", r"\bFIM\b"]),
    ("//", "parallelism", True, [r"//", r"∥", r"‖", r"⫽", r"\bPARALLELISM\b", r"\bPARALLEL\b", r"\bPAR\b"]),
    ("⊥", "perpendicularity", True, [r"⊥", r"⟂", r"_\|_", r"\bPERPENDICULARITY\b", r"\bPERPENDICULAR\b", r"\bPERP\b", r"\bSQ\s*TOL\b"]),
    ("▱", "flatness", False, [r"▱", r"⏥", r"□", r"◻", r"▫", r"\[_\]", r"\bFLATNESS\b", r"\bFLAT\b"]),
    ("—", "straightness", False, [r"⏤", r"⎯", r"\u2014", r"\bSTRAIGHTNESS\b", r"\bSTRT\b"]),
    ("⌭", "cylindricity", False, [r"⌭", r"/O/", r"\bCYLINDRICITY\b", r"\bCYL\b"]),
    ("○", "circularity", False, [r"○", r"◯", r"\bCIRCULARITY\b", r"\bROUNDNESS\b", r"\bRND\b"]),
    ("∠", "angularity", True, [r"∠", r"\bANGULARITY\b", r"\bANG\b"]),
    ("◎", "concentricity", True, [r"◎", r"\(\(O\)\)", r"\bCONCENTRICITY\b", r"\bCOAXIALITY\b", r"\bCOAXIAL\b", r"\bCONC\b"]),
    ("⌯", "symmetry", True, [r"⌯", r"=\|=", r"\bSYMMETRY\b", r"\bSYMM\b"]),
    ("⌒", "profile_of_line", "Optional", [r"⌒", r"⌢", r"\bPROFILE\s+OF\s+(?:A\s+)?LINE\b", r"\bPROFILE\s+LINE\b", r"\bLINE\s+PROFILE\b"]),
    ("⌓", "profile_of_surface", "Optional", [r"⌓", r"⌣", r"\bPROFILE\s+OF\s+(?:A\s+)?SURFACE\b", r"\bPROFILE\s+SURFACE\b", r"\bSURFACE\s+PROFILE\b", r"\bSURF\s+PROF\b"]),
]

# Extended circled & keyword GD&T modifiers (ISO 1101 + ASME Y14.5-2018)
EXTENDED_GDT_MODIFIER_MAP: dict[str, str] = {
    "Ⓜ": "MMC",
    "Ⓛ": "LMC",
    "Ⓢ": "RFS",
    "Ⓕ": "F",
    "Ⓟ": "P",
    "Ⓣ": "T",
    "Ⓔ": "E",
    "Ⓤ": "U",
    "Ⓘ": "I",
    "CZ": "CZ",
    "UZ": "UZ",
    "OZ": "OZ",
    "SZ": "SZ",
    "CF": "CF",
    "ACS": "ACS",
    "ST": "ST",
    "STAT": "STAT",
    "LD": "LD",
    "MD": "MD",
    "PD": "PD",
    "SD": "SD",
    "UF": "UF",
}

# Surface texture (ISO 1302 / ISO 21920 / ASME B46.1 / JIS B 0031)
SURFACE_FINISH_RE = re.compile(
    r"(?:^|\b)(?:"
    r"(?:R[aztqpmvkαΑ]|Rmax|Rsm|Rmr|Rpk|Rvk|Rk|S[aqzpv]|Wt|Pt|Pa|Pq|RMS|AA)\s*[=:]?\s*\d+(?:\s*[.,]\s*\d+)?(?:\s*(?:µm|um|μm|µin|uin|microinch))?"
    r"|\bN(?:1[0-2]|[1-9])\b"
    r"|[▽∇√]{1,4}\s*\d*(?:[.,]\d+)?"
    r"|\b(?:0\.025|0\.05|0\.1|0\.2|0\.4|0\.8|1\.6|3\.2|6\.3|12\.5|25|50)\s*(?:µm|um|μm|µin|uin)\b"
    r"|\b(?:4|8|16|32|63|125|250|500)\s*(?:µin|uin|RMS|AA)\b"
    r")",
    re.IGNORECASE,
)

# Extended enclosed Unicode balloon glyphs (1..50 white circled + 1..20 black circled)
ENCLOSED_BALLOON_MAP: dict[str, int] = {
    **{chr(0x2460 + i): i + 1 for i in range(20)},   # ① .. ⑳ (1..20)
    **{chr(0x3251 + i): 21 + i for i in range(15)},  # ㉑ .. ㉟ (21..35)
    **{chr(0x32B1 + i): 36 + i for i in range(15)},  # ㊱ .. ㊿ (36..50)
    **{chr(0x2776 + i): i + 1 for i in range(10)},   # ❶ .. ❿ (1..10)
    **{chr(0x24EB + i): 11 + i for i in range(10)},  # ⓫ .. ⓴ (11..20)
}

# Extended balloon label regex:
# - 1..999, #1, (1), [1]
# - Sub-balloons: 21-1, 21.1, 21/1, 3A, 3a, 12-1A
BALLOON_ID_RE = re.compile(
    r"^\s*[#(\[]?\s*([1-9][0-9]{0,2})(?:\s*([\-./])\s*([1-9][0-9]?)|([A-HJ-NP-Za-hj-np-z]))?\s*[)\]]?\s*$"
)

# Standalone characteristic classification tags placed beside pre-printed balloons
# (e.g. `[12] KEY`, `[5] KC`, `[8] SC`, `[3] CC`, `[4] CTQ`, `MAJOR`, `MINOR`).
# These classify the balloon — they must NEVER replace the balloon's actual value.
BALLOON_CLASSIFICATION_TAG_RE = re.compile(
    r"^(?:KEY(?:\s+CHAR(?:ACTERISTIC)?)?|KC|SC|CC|CTQ|KPC|SPC|CRITICAL(?:\s+CHAR(?:ACTERISTIC)?)?|MAJOR(?:\s+CHAR(?:ACTERISTIC)?)?|MINOR(?:\s+CHAR(?:ACTERISTIC)?)?|SAFETY|TOOLING(?:\s+CHAR(?:ACTERISTIC)?)?)$",
    re.IGNORECASE,
)

# Extended general tolerance standards (title block)
GENERAL_TOL_STANDARD_PATTERNS: list[tuple[re.Pattern[str], str, str | None]] = [
    (re.compile(r"\bISO\s*2768\s*[-–—:/\s]*([FMCV])([HKLT])?\b", re.I), "ISO 2768-{g1}{g2}", "{g1}"),
    (re.compile(r"\bISO\s*22081\b", re.I), "ISO 22081", None),
    (re.compile(r"\bDIN\s*(?:ISO\s*)?7168\s*[-–—:/\s]*([FMCVG])([STUW])?\b", re.I), "DIN 7168-{g1}{g2}", "{g1}"),
    (re.compile(r"\bJIS\s*B\s*0405\s*[-–—:/\s]*([FMCV])\b", re.I), "JIS B 0405-{g1}", "{g1}"),
    (re.compile(r"\bGB\s*/?\s*T\s*1804\s*(?:[-–—]\s*(?:19|20)\d{2}\s*)?[-–—:/\s]*([FMCV])\s*级?\b", re.I), "GB/T 1804-{g1}", "{g1}"),
    (re.compile(r"\bGB\s*/?\s*T\s*1184\s*(?:[-–—]\s*(?:19|20)\d{2}\s*)?[-–—:/\s]*([HKL])\b", re.I), "GB/T 1184-{g1}", None),
    (re.compile(r"\bGOST\s*30893(?:\.\d)?\s*[-–—:/\s]*([FMCV])\b", re.I), "GOST 30893-{g1}", "{g1}"),
    (re.compile(r"\bIS\s*2102\s*[-–—:/\s]*([FMCV])\b", re.I), "IS 2102-{g1}", "{g1}"),
    (re.compile(r"\bNF\s*E\s*02\s*[-–—]?\s*352\s*[-–—:/\s]*([FMCV])\b", re.I), "NF E02-352-{g1}", "{g1}"),
    (re.compile(r"\bBS\s*4500\b", re.I), "BS 4500", None),
    (re.compile(r"\bASME\s*Y14\.5(?:\s*[-–]\s*\d{4})?\b", re.I), "ASME Y14.5", None),
]

# Multi-language qualifier normalization (German, French, Spanish, Italian, Japanese, Chinese)
_MULTILANG_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    # Depth
    (re.compile(r"\b(?:TIEFE|TIEF|PROFONDEUR|PROF\.?|PROFUNDIDAD|PROFONDIT[AÀ])\b", re.I), "DEEP"),
    (re.compile(r"深さ|深度"), "DEEP"),
    # Through
    (re.compile(r"\b(?:DURCHGANG|DURCHGEHEND|D[EÉ]BOUCHANT|PASANTE|PASSANTE)\b", re.I), "THRU"),
    (re.compile(r"貫通|通孔|贯穿"), "THRU"),
    # Chamfer
    (re.compile(r"\b(?:FASE|CHANFREIN|CHAFL[AÁ]N|SMUSSO)\b", re.I), "CHAMFER"),
    (re.compile(r"面取り|倒角"), "CHAMFER"),
    # Radius / Fillet
    (re.compile(r"\b(?:RAYON|RAGGIO|VERRUNDUNG)\b", re.I), "R"),
    # Equally spaced
    (re.compile(r"\b(?:EQUI[\s-]?SPACED|EQUALLY\s+SPACED|EQ\.?\s*SP\.?|GLEICHM[AÄ][Sß]IG|REPARTIS|[EÉ]QUIDISTANT)\b", re.I), "EQ SP"),
    (re.compile(r"均布|等分|均等"), "EQ SP"),
    # Across flats (hex / square)
    (re.compile(r"\b(?:SCHL[UÜ]SSELWEITE|SW|WAF|A\s*/\s*F|ACROSS\s+FLATS)\b", re.I), "A/F"),
    (re.compile(r"对边|二面幅"), "A/F"),
    # Thickness
    (re.compile(r"\b(?:DICKE|[EÉ]PAISSEUR|ESPESOR|SPESSORE|T)\b(?=\s*[:=]?\s*\d)", re.I), "THK"),
    (re.compile(r"板厚|厚度"), "THK"),
    # Counterbore / Countersink / Spotface
    (re.compile(r"\b(?:SENKUNG|FLACHSENKUNG|LAMAGE|ABOCARDADO|LAMATURA)\b", re.I), "CBORE"),
    (re.compile(r"座ぐり|沉孔"), "CBORE"),
    (re.compile(r"\b(?:KEGELSENKUNG|FRAISURE|AVELLANADO|SVASATURA)\b", re.I), "CSK"),
    (re.compile(r"皿座ぐり|锪窝"), "CSK"),
    # Reference
    (re.compile(r"\b(?:R[EÉ]F\.?|RIF\.?|BEZUG)\b", re.I), "REF"),
    (re.compile(r"参考"), "REF"),
    # Typical
    (re.compile(r"\b(?:TYPISCH|T[IÍ]P\.?|TYPIQUE)\b", re.I), "TYP"),
    # Undercut / Groove
    (re.compile(r"\b(?:FREISTICH|GORGE|RANURA|SCARICO)\b", re.I), "UNDERCUT"),
    (re.compile(r"退刀槽|逃げ溝"), "UNDERCUT"),
    # Keyway / Slot
    (re.compile(r"\b(?:PASSFEDERNUT|RAINURE\s+DE\s+CLAVETTE|CHAVETERO|CAVA\s+CHIAVETTA)\b", re.I), "KEYWAY"),
    (re.compile(r"键槽|キー溝"), "KEYWAY"),
    # Knurl
    (re.compile(r"\b(?:R[AÄ]NDEL|MOLETAGE|MOLETEADO|GODRONATURA)\b", re.I), "KNURL"),
    (re.compile(r"滚花|ローレット"), "KNURL"),
    # Pitch Circle Diameter
    (re.compile(r"\b(?:TEILKREIS|TK|CERCLE\s+DE\s+PER[CÇ]AGE)\b", re.I), "PCD"),
    (re.compile(r"分度圆"), "PCD"),
]

# Reject tokens that are strictly metadata / dates / legal boilerplate / emails / URLs
_HARD_NON_DIM_RE = re.compile(
    r"^(?:"
    r"(?:SCALE|SHEET|REV(?:ISION)?|DWG|DRAWING|PAGE|DATE|ISO|ASME|DIN|ANSI|ASTM|JIS|BS|GOST|GB/T)\s*[:#]?\s*[A-Z0-9.\-/]*$"
    r"|(?:SECTION|DETAIL|VIEW|PROJECTION|THIRD|FIRST|ANGLE|WEIGHT|MASS|MAT(?:ERIAL)?|FINISH|COATING|TITLE|CHECKED|APPROVED|DRAWN)\b"
    r"|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}$"
    r"|(?:19|20)\d{2}[./-]\d{1,2}[./-]\d{1,2}$"
    r"|\d{1,2}:\d{2}(?::\d{2})?"
    r"|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r"|https?://"
    r")",
    re.IGNORECASE,
)

# Keywords that clearly identify legitimate engineering callouts even when prose-heavy
ENGINEERING_KEYWORD_RE = re.compile(
    r"\b(?:"
    r"MAX|MIN|DEEP|DEPTH|DP|THRU|THROUGH|TYP|REF|BASIC|THEO|THK|THICKNESS|"
    r"DRILL|CBORE|C/?BORE|CSK|CSINK|C/?SINK|SF|SPOTFACE|REAM|BORE|TAP|THREAD|"
    r"PCD|BCD|PITCH|LEAD|EQ\s*SP|EQUI[\s-]?SPACED|STAGGERED|"
    r"BSW|BSF|BSP|BSPP|BSPT|BA|UNC|UNF|UNEF|UNS|UNJ|UNR|UNM|UN|NPT|NPTF|NPSC|NPSM|NPSL|ACME|TR|RD|PG|MJ|ST|"
    r"CHAMFER|BREAK\s+EDGE|EDGE\s+BREAK|FILLET|UNDERCUT|GROOVE|KEYWAY|SLOT|KNURL|SPLINE|GEAR|"
    r"ARC|CHORD|TAPER|SLOPE|DRAFT|MORSE|MT\d|"
    r"BEND|UP|DOWN|FLANGE|HEM|K-?FACTOR|"
    r"WELD|FILLET\s+WELD|CJP|PJP|GMAW|GTAW|SMAW|FCAW|SAW|MIG|TIG|BRAZE|"
    r"HRC|HRB|HRA|HV|HB|HBW|HSD|CASE\s+DEPTH|EHT|CHD|NHD|SHD|"
    r"RA|RZ|RMAX|RQ|RT|RP|RV|RSM|SA|SQ|SZ|RMS|AA|"
    r"ISO\s*13715|DIN\s*509|DIN\s*76|DIN\s*6885|DIN\s*47[12]|DIN\s*82|"
    r"OVER|GAUGE|GAGE|BALL|PIN|WIRE|A/F|WAF|SQ|HEX|SPHERICAL|SR|CR|"
    r"BOTH\s+SIDES|FAR\s+SIDE|NEAR\s+SIDE|ALL\s+AROUND|ALL\s+OVER|BETWEEN"
    r")\b",
    re.IGNORECASE,
)


def _round_num(value: float) -> float:
    return round(float(value), 6)


def _to_float(num_str: str) -> float:
    s = str(num_str).strip().replace(",", ".").replace(" ", "")
    if s.startswith("."):
        s = "0" + s
    elif s.startswith("+."):
        s = "+0" + s[1:]
    elif s.startswith("-."):
        s = "-0" + s[1:]
    return float(s)


def _count_decimals(num_str: str) -> int:
    s = str(num_str).strip().replace(",", ".")
    return len(s.split(".", 1)[1]) if "." in s else 0


def _fraction_to_float(whole: str | None, num: str, den: str) -> float | None:
    d = float(den)
    if d <= 0:
        return None
    w = float(whole) if whole else 0.0
    return _round_num(w + float(num) / d)


def normalize_multilang_qualifiers(text: str) -> tuple[str, list[str]]:
    """Normalize international engineering keywords (DE/FR/ES/IT/JA/ZH) into canonical English tags."""
    s = str(text or "")
    notes: list[str] = []
    for rx, rep in _MULTILANG_REPLACEMENTS:
        ns = rx.sub(rep, s)
        if ns != s:
            notes.append(f"localized->{rep}")
            s = ns
    s = re.sub(r"\s+", " ", s).strip()
    return s, notes


def format_balloon_id(raw: str) -> int | str | None:
    """Parse any real-world balloon identifier into int or normalized sub-balloon string."""
    s = str(raw or "").strip()
    if not s:
        return None
    if s in ENCLOSED_BALLOON_MAP:
        return ENCLOSED_BALLOON_MAP[s]
    m = BALLOON_ID_RE.fullmatch(s)
    if not m:
        return None
    base = m.group(1)
    sep = m.group(2)
    sub = m.group(3)
    letter = m.group(4)
    if sep and sub:
        canon_sep = "." if sep == "." else "-"
        return f"{base}{canon_sep}{sub}"
    if letter:
        return f"{base}{letter.upper()}"
    return int(base)


def _build_spec(
    *,
    raw: str,
    dim_type: str,
    nominal: float,
    unit: str = "mm",
    qty: int = 1,
    tol_plus: float | None = None,
    tol_minus: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    is_reference: bool = False,
    confidence: float = 0.88,
    needs_review: bool = False,
    decimals: int = 0,
    note: str | None = None,
    depth: float | None = None,
    chamfer_angle: float | None = None,
    thread_designation: str | None = None,
    pitch: float | None = None,
    thru: bool = False,
    sub_type: str | None = None,
    prefix_tag: str | None = None,
    fit_class: str | None = None,
    pattern_family: str | None = None,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not is_reference and min_val is None and tol_minus is not None:
        min_val = _round_num(nominal - tol_minus)
    if not is_reference and max_val is None and tol_plus is not None:
        max_val = _round_num(nominal + tol_plus)
    out: dict[str, Any] = {
        "qty": max(1, int(qty)),
        "type": dim_type,
        "nominal": _round_num(nominal),
        "tol_plus": _round_num(tol_plus) if tol_plus is not None else None,
        "tol_minus": _round_num(tol_minus) if tol_minus is not None else None,
        "min": _round_num(min_val) if min_val is not None else None,
        "max": _round_num(max_val) if max_val is not None else None,
        "unit": unit,
        "is_reference": bool(is_reference),
        "raw_text": raw,
        "confidence": round(max(0.1, min(1.0, confidence)), 2),
        "needs_review": bool(needs_review),
        "kind": "REFERENCE" if is_reference else "DIMENSION",
        "note": note,
        "decimals": decimals,
        "chamfer_angle": chamfer_angle,
        "depth": _round_num(depth) if depth is not None else None,
        "is_thickness": False,
        "thru": bool(thru),
        "alt_value": None,
        "alt_unit": None,
        "thread_designation": thread_designation,
        "pitch": _round_num(pitch) if pitch is not None else None,
        "pcd_diameter": None,
        "hole_count": None,
        "start_angle_deg": None,
    }
    if sub_type:
        out["sub_type"] = sub_type
    if prefix_tag:
        out["prefix_tag"] = prefix_tag
    if fit_class:
        out["fit_class"] = fit_class
    if pattern_family:
        out["pattern_family"] = pattern_family
    if extras:
        out.update(extras)
    return out


# ---------------------------------------------------------------------------
# Extended Global 2D Engineering Pattern Parsers
# ---------------------------------------------------------------------------

def _parse_tolerance_suffix(tail: str, nominal: float) -> tuple[float | None, float | None, float | None, float | None, list[str]]:
    """Parse symmetric, bilateral, unilateral, limit, MAX/MIN, and inequality tolerances."""
    t = str(tail or "").strip()
    notes: list[str] = []
    if not t:
        return None, None, None, None, notes
    # Unwrap optional enclosing parentheses around explicit tolerance (e.g. "10N9 (0/-0.036)")
    if t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    t_norm = re.sub(r"\+\s*/?\s*-", "±", t)

    m_sym = re.match(rf"^±\s*({_NUM})\s*(?:°|DEG|mm|in|\"|')?$", t_norm, re.I)
    if m_sym:
        v = _to_float(m_sym.group(1))
        return v, v, _round_num(nominal - v), _round_num(nominal + v), notes

    m_frac_sym = re.match(rf"^±\s*{_FRAC}\s*(?:\"|IN)?$", t_norm, re.I)
    if m_frac_sym:
        v = _fraction_to_float(m_frac_sym.group(1), m_frac_sym.group(2), m_frac_sym.group(3))
        if v is not None:
            return v, v, _round_num(nominal - v), _round_num(nominal + v), notes

    m_stk = re.match(rf"^({_ZERO_OR_SIGNED})\s*(?:/|\s)\s*({_ZERO_OR_SIGNED})\s*(?:°|DEG|mm|in)?$", t_norm, re.I)
    if m_stk:
        s1 = _to_float(m_stk.group(1))
        s2 = _to_float(m_stk.group(2))
        hi, lo = max(s1, s2), min(s1, s2)
        return _round_num(hi), _round_num(-lo), _round_num(nominal + lo), _round_num(nominal + hi), notes

    m_uni = re.match(rf"^({_SIGNED})\s*(?:°|DEG|mm|in)?$", t_norm, re.I)
    if m_uni:
        s1 = _to_float(m_uni.group(1))
        hi, lo = max(s1, 0.0), min(s1, 0.0)
        return _round_num(hi), _round_num(-lo), _round_num(nominal + lo), _round_num(nominal + hi), notes

    if re.fullmatch(r"MAX(?:IMUM)?\.?", t_norm, re.I):
        notes.append("MAX limit only (min=0)")
        return 0.0, _round_num(nominal), 0.0, _round_num(nominal), notes
    if re.fullmatch(r"MIN(?:IMUM)?\.?", t_norm, re.I):
        notes.append("MIN limit only (upper unbounded)")
        return None, 0.0, _round_num(nominal), None, notes

    return None, None, None, None, notes


def parse_extended_engineering_pattern(
    raw: str,
    norm: str,
    *,
    default_unit: str = "mm",
    qty: int = 1,
    is_reference: bool = False,
) -> dict[str, Any] | None:
    """Match specialized global 2D engineering callouts not covered by core linear/dia/rad rules."""
    s = str(norm or "").strip()
    if not s:
        return None

    s_ml, ml_notes = normalize_multilang_qualifiers(s)
    # Extract common leading qty if caller didn't strip it yet
    q_cur = max(1, int(qty))
    m_q = re.match(r"^(\d{1,3})\s*[xX×]\s+(.+)$", s_ml)
    body = s_ml
    if m_q and q_cur == 1 and not re.match(r"^\d+(?:\.\d+)?\s*(?:°|DEG)", m_q.group(2)):
        q_cur = int(m_q.group(1))
        body = m_q.group(2).strip()

    # 1. Spherical Diameter (SØ) / Spherical Radius (SR) / Controlled Radius (CR) / Square (□) / Hex (A/F)
    m_sph = re.match(rf"^(SØ|S\.?DIA\.?|SR|S\.?RAD\.?|CR|□|SQ\.?|HEX)\s*({_NUM})(.*)$", body, re.I)
    if m_sph:
        pfx_u = m_sph.group(1).upper().replace(".", "")
        nom = _to_float(m_sph.group(2))
        dec = _count_decimals(m_sph.group(2))
        tail = (m_sph.group(3) or "").strip()
        tp, tm, mn, mx, t_notes = _parse_tolerance_suffix(tail, nom)
        if pfx_u in ("SØ", "SDIA"):
            dtype, stype, fam = "diameter", "spherical_diameter", "spherical"
        elif pfx_u in ("SR", "SRAD"):
            dtype, stype, fam = "radius", "spherical_radius", "spherical"
        elif pfx_u == "CR":
            dtype, stype, fam = "radius", "controlled_radius", "controlled_radius"
        elif pfx_u in ("□", "SQ"):
            dtype, stype, fam = "linear", "square", "geometric_section"
        else:
            dtype, stype, fam = "linear", "hex_af", "geometric_section"
        has_tol = tp is not None or tm is not None
        notes = [stype.replace("_", " "), *ml_notes, *t_notes]
        return _build_spec(
            raw=raw,
            dim_type=dtype,
            sub_type=stype,
            prefix_tag=pfx_u,
            pattern_family=fam,
            nominal=nom,
            unit=default_unit,
            qty=q_cur,
            tol_plus=tp,
            tol_minus=tm,
            min_val=mn,
            max_val=mx,
            is_reference=is_reference,
            confidence=0.92 if has_tol else 0.85,
            needs_review=(not is_reference and not has_tol),
            decimals=dec,
            note="; ".join(notes),
        )

    # 1b. Across-flats hex/wrench dimension (e.g. "17 A/F", "24 SW", "19 WAF")
    m_af = re.match(rf"^({_NUM})\s*(?:A/F|WAF|SW)\b(.*)$", body, re.I)
    if m_af:
        nom = _to_float(m_af.group(1))
        dec = _count_decimals(m_af.group(1))
        tp, tm, mn, mx, t_notes = _parse_tolerance_suffix(m_af.group(2) or "", nom)
        has_tol = tp is not None or tm is not None
        return _build_spec(
            raw=raw,
            dim_type="linear",
            sub_type="across_flats",
            prefix_tag="A/F",
            pattern_family="geometric_section",
            nominal=nom,
            unit=default_unit,
            qty=q_cur,
            tol_plus=tp,
            tol_minus=tm,
            min_val=mn,
            max_val=mx,
            is_reference=is_reference,
            confidence=0.90 if has_tol else 0.84,
            needs_review=(not is_reference and not has_tol),
            decimals=dec,
            note="; ".join(["across flats (A/F)", *ml_notes, *t_notes]),
        )

    # 2. Degrees-Minutes-Seconds angles (e.g. "45°30'15\" ±0°05'", "12° 30'")
    m_dms = re.match(
        r"^(\d{1,3})\s*°\s*(\d{1,2})\s*['′’](?:\s*(\d{1,2}(?:\.\d+)?)\s*[\"″”])?(.*)$",
        body,
    )
    if m_dms:
        deg_i = float(m_dms.group(1))
        min_i = float(m_dms.group(2))
        sec_i = float(m_dms.group(3)) if m_dms.group(3) else 0.0
        if 0 <= deg_i <= 360 and 0 <= min_i < 60 and 0 <= sec_i < 60:
            nom = deg_i + min_i / 60.0 + sec_i / 3600.0
            tail = (m_dms.group(4) or "").strip()
            tp: float | None = None
            tm: float | None = None
            m_dms_tol = re.match(
                r"^±\s*(?:(\d+)\s*°\s*)?(?:(\d+)\s*['′’]\s*)?(?:(\d+(?:\.\d+)?)\s*[\"″”])?$",
                tail,
            )
            if m_dms_tol and any(m_dms_tol.groups()):
                td = float(m_dms_tol.group(1) or 0)
                tmn = float(m_dms_tol.group(2) or 0)
                ts = float(m_dms_tol.group(3) or 0)
                tp = tm = _round_num(td + tmn / 60.0 + ts / 3600.0)
            else:
                tp, tm, _, _, _ = _parse_tolerance_suffix(tail, nom)
            has_tol = tp is not None or tm is not None
            return _build_spec(
                raw=raw,
                dim_type="angle",
                sub_type="dms_angle",
                pattern_family="angle_dms",
                nominal=nom,
                unit="deg",
                qty=q_cur,
                tol_plus=tp,
                tol_minus=tm,
                is_reference=is_reference,
                confidence=0.92 if has_tol else 0.85,
                needs_review=(not is_reference and not has_tol),
                decimals=4,
                note="; ".join([f"DMS {int(deg_i)}°{int(min_i)}'{sec_i:g}\"", *ml_notes]),
            )

    # 3. Arc Length & Chord Length (e.g. "ARC 45.2 ±0.3", "⌒25.4", "CHORD 18.0")
    m_arc = re.match(rf"^(⌒|∩|ARC(?:\s*LEN(?:GTH)?)?|CHORD(?:\s*LEN(?:GTH)?)?)\s*[:=]?\s*({_NUM})(.*)$", body, re.I)
    if m_arc:
        kw = m_arc.group(1).upper()
        is_chord = "CHORD" in kw
        nom = _to_float(m_arc.group(2))
        dec = _count_decimals(m_arc.group(2))
        tp, tm, mn, mx, t_notes = _parse_tolerance_suffix(m_arc.group(3) or "", nom)
        has_tol = tp is not None or tm is not None
        return _build_spec(
            raw=raw,
            dim_type="linear",
            sub_type="chord_length" if is_chord else "arc_length",
            prefix_tag="CHORD" if is_chord else "⌒",
            pattern_family="arc_chord",
            nominal=nom,
            unit=default_unit,
            qty=q_cur,
            tol_plus=tp,
            tol_minus=tm,
            min_val=mn,
            max_val=mx,
            is_reference=is_reference,
            confidence=0.90 if has_tol else 0.84,
            needs_review=(not is_reference and not has_tol),
            decimals=dec,
            note="; ".join([("chord length" if is_chord else "arc length"), *ml_notes, *t_notes]),
        )

    # 4. Extended Global Threads (MJ, Tr, ACME, Rd, Pg, G, R, Rp, Rc, BSF, BA, UNJ, UNR, UNM, UN, ST, NPSC, NPSM, NPSL, numbered #10-32)
    m_num_thr = re.match(
        r"^#?\s*(\d{1,2})\s*[-–]\s*(\d{1,3})\s*(UNC|UNF|UNEF|UNS|UNJ|UNR|UNM|UN)(?:\s*[-–]\s*([123][AB]|LH|RH))?(.*)$",
        body,
        re.I,
    )
    if m_num_thr:
        gauge = int(m_num_thr.group(1))
        tpi = float(m_num_thr.group(2))
        ser = m_num_thr.group(3).upper()
        cls_s = (m_num_thr.group(4) or "").upper()
        gauge_map = {0: 0.060, 1: 0.073, 2: 0.086, 3: 0.099, 4: 0.112, 5: 0.125, 6: 0.138, 8: 0.164, 10: 0.190, 12: 0.216}
        if gauge in gauge_map and 4 <= tpi <= 120:
            desig = f"#{gauge}-{int(tpi)} {ser}" + (f"-{cls_s}" if cls_s else "")
            tail_t = (m_num_thr.group(5) or "").strip()
            thru = bool(re.search(r"\bTHRU\b", tail_t, re.I))
            m_dep = re.search(r"(?:[↓↧]|DEEP|DEPTH|DP\.?)\s*[:=]?\s*(\d+(?:\.\d+)?|\.\d+)", tail_t, re.I)
            dep = _to_float(m_dep.group(1)) if m_dep else None
            return _build_spec(
                raw=raw,
                dim_type="thread",
                sub_type="unified_numbered_thread",
                pattern_family="thread_extended",
                nominal=gauge_map[gauge],
                unit="in",
                qty=q_cur,
                confidence=0.93,
                needs_review=False,
                decimals=3,
                thread_designation=desig,
                pitch=_round_num(1.0 / tpi),
                depth=dep,
                thru=thru,
                note="; ".join([f"thread {desig}", *ml_notes]),
            )

    m_ext_thr = re.match(
        r"^(MJ|Tr|TR|ACME|Rd|RD|Pg|PG|ST|Rp|Rc|BSPP|BSPT|BSP|BSW|BSF|BA|G|R)\s*"
        r"(\d+(?:\s*/\s*\d+|\.\d+)?)"
        r"(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?"
        r"(?:\s*\(\s*P\s*(\d+(?:\.\d+)?)\s*\))?"
        r"(?:\s*[-–]\s*([0-9][A-Za-z](?:[0-9][A-Za-z])?|LH|RH|[AB]))?(.*)$",
        body,
        re.I,
    )
    if m_ext_thr:
        pfx_raw = m_ext_thr.group(1)
        pfx_u = pfx_raw.upper()
        dia_s = m_ext_thr.group(2).replace(" ", "")
        pitch_lead_s = m_ext_thr.group(3)
        sub_p_s = m_ext_thr.group(4)
        cls_s = (m_ext_thr.group(5) or "").upper()
        tail_t = (m_ext_thr.group(6) or "").strip()
        # Guard against single-letter 'R' matching normal radius callouts like 'R5.0' or 'R8 MAX'
        is_pipe_r = pfx_u == "R" and ("/" in dia_s or bool(re.search(r"\b(?:THRU|DEEP|LH|RH|ISO|DIN|EN)\b", tail_t, re.I)) or bool(cls_s))
        is_pipe_g = pfx_u == "G" and ("/" in dia_s or float(dia_s) in (1, 2, 3, 4, 5, 6) or bool(re.search(r"\b(?:THRU|DEEP|LH|RH|A|B)\b", tail_t, re.I)))
        if (pfx_u == "R" and not is_pipe_r) or (pfx_u == "G" and not is_pipe_g):
            pass
        elif pfx_u == "ST" and not re.match(r"^\d+(?:\.\d+)?$", dia_s):
            pass
        elif pfx_u not in ("R", "G") or is_pipe_r or is_pipe_g:
            nom = _fraction_to_float(None, *dia_s.split("/", 1)) if "/" in dia_s else _to_float(dia_s)
            if nom is not None and nom > 0:
                pitch_v = _to_float(sub_p_s) if sub_p_s else (_to_float(pitch_lead_s) if pitch_lead_s else None)
                unit_t = "in" if ("/" in dia_s and pfx_u not in ("G", "R", "RP", "RC", "BSP", "BSPP", "BSPT")) else default_unit
                desig = f"{pfx_raw}{dia_s}" + (f"x{pitch_lead_s}" if pitch_lead_s else "") + (f"(P{sub_p_s})" if sub_p_s else "") + (f"-{cls_s}" if cls_s else "")
                thru = bool(re.search(r"\bTHRU\b", tail_t, re.I))
                m_dep = re.search(r"(?:[↓↧]|DEEP|DEPTH|DP\.?)\s*[:=]?\s*(\d+(?:\.\d+)?|\.\d+)", tail_t, re.I)
                dep = _to_float(m_dep.group(1)) if m_dep else None
                return _build_spec(
                    raw=raw,
                    dim_type="thread",
                    sub_type=f"{pfx_u.lower()}_thread",
                    prefix_tag=pfx_raw,
                    pattern_family="thread_extended",
                    nominal=nom,
                    unit=unit_t,
                    qty=q_cur,
                    confidence=0.92,
                    needs_review=False,
                    decimals=_count_decimals(dia_s),
                    thread_designation=desig,
                    pitch=pitch_v,
                    depth=dep,
                    thru=thru,
                    note="; ".join([f"thread {desig}", *ml_notes]),
                )

    m_un_ext = re.match(
        rf"^({_FRAC}|{_NUM})\s*[-–]\s*(\d+(?:\.\d+)?)\s*(UNJ|UNR|UNM|UN|BSF|BA|NPSC|NPSM|NPSL)\b(?:\s*[-–]\s*([123][AB]|LH|RH))?(.*)$",
        body,
        re.I,
    )
    if m_un_ext:
        dia_s = m_un_ext.group(1).strip()
        tpi = float(m_un_ext.group(5))
        ser = m_un_ext.group(6).upper()
        cls_s = (m_un_ext.group(7) or "").upper()
        nom = _fraction_to_float(m_un_ext.group(2), m_un_ext.group(3), m_un_ext.group(4)) if m_un_ext.group(3) else _to_float(dia_s)
        if nom is not None and nom > 0 and tpi > 0:
            desig = f"{dia_s}-{tpi:g} {ser}" + (f"-{cls_s}" if cls_s else "")
            return _build_spec(
                raw=raw,
                dim_type="thread",
                sub_type=f"{ser.lower()}_thread",
                pattern_family="thread_extended",
                nominal=nom,
                unit="in",
                qty=q_cur,
                confidence=0.91,
                needs_review=False,
                decimals=4 if "/" in dia_s else _count_decimals(dia_s),
                thread_designation=desig,
                pitch=_round_num(1.0 / tpi),
                note="; ".join([f"thread {desig}", *ml_notes]),
            )

    # 5. ISO 286 Hole/Shaft Fit & Double Fit (e.g. "Ø25 H7", "Ø25 H7/g6", "40 h6", "Ø12 K7 +0.018/0")
    m_fit = re.match(
        rf"^(Ø|DIA\.?)?\s*({_NUM})\s*([A-HJ-NP-Za-hj-np-z]{{1,2}}\d{{1,2}}(?:\s*/\s*[A-HJ-NP-Za-hj-np-z]{{1,2}}\d{{1,2}})?)(.*)$",
        body,
    )
    if m_fit:
        has_dia = bool(m_fit.group(1))
        nom = _to_float(m_fit.group(2))
        fit_code = re.sub(r"\s+", "", m_fit.group(3))
        tail_f = (m_fit.group(4) or "").strip()
        # Reject common non-fit codes like "M6", "A4", "C2", "B1", "H1" and hardness scales ("HV10", "HRB", etc.)
        if fit_code.upper().startswith(("HV", "HB", "HR", "HS")):
            pass
        elif re.fullmatch(r"[A-HJ-NP-Za-hj-np-z]{1,2}(?:[3-9]|1[0-8])(?:/[A-HJ-NP-Za-hj-np-z]{1,2}(?:[3-9]|1[0-8]))?", fit_code):
            if has_dia or "/" in fit_code or fit_code[0].lower() in ("h", "g", "f", "e", "d", "j", "k", "m", "n", "p", "r", "s"):
                if not re.match(r"^[MS]\d+$", fit_code, re.I) or "/" in fit_code:
                    tp, tm, mn, mx, t_notes = _parse_tolerance_suffix(tail_f, nom)
                    has_tol = tp is not None or tm is not None
                    return _build_spec(
                        raw=raw,
                        dim_type="diameter" if has_dia else "linear",
                        sub_type="iso_fit",
                        fit_class=fit_code,
                        pattern_family="iso286_fit",
                        nominal=nom,
                        unit=default_unit,
                        qty=q_cur,
                        tol_plus=tp,
                        tol_minus=tm,
                        min_val=mn,
                        max_val=mx,
                        is_reference=is_reference,
                        confidence=0.92 if has_tol else 0.86,
                        needs_review=(not is_reference and not has_tol),
                        decimals=_count_decimals(m_fit.group(2)),
                        note="; ".join([f"ISO 286 fit {fit_code}", *ml_notes, *t_notes]),
                    )

    # 6. Fractional Inches & Feet-Inches (e.g. "2'-6 1/2\"", "1-3/8\" ±1/64", "3/4\" ±.010")
    m_ft = re.match(rf"^(\d+)\s*['′]\s*[-–\s]?\s*(\d+)?(?:\s*[-\s]?\s*(\d+)\s*/\s*(\d+))?\s*[\"″]?(.*)$", body)
    if m_ft and (m_ft.group(2) is not None or m_ft.group(3) is not None):
        ft = float(m_ft.group(1))
        inch = float(m_ft.group(2) or 0)
        frac = (float(m_ft.group(3)) / float(m_ft.group(4))) if (m_ft.group(3) and m_ft.group(4) and float(m_ft.group(4)) > 0) else 0.0
        nom = _round_num(ft * 12.0 + inch + frac)
        tp, tm, mn, mx, t_notes = _parse_tolerance_suffix(m_ft.group(5) or "", nom)
        has_tol = tp is not None or tm is not None
        return _build_spec(
            raw=raw,
            dim_type="linear",
            sub_type="feet_inches",
            pattern_family="imperial_fraction",
            nominal=nom,
            unit="in",
            qty=q_cur,
            tol_plus=tp,
            tol_minus=tm,
            min_val=mn,
            max_val=mx,
            is_reference=is_reference,
            confidence=0.90 if has_tol else 0.82,
            needs_review=(not is_reference and not has_tol),
            decimals=4,
            note="; ".join([f"feet-inches {int(ft)}'-{inch + frac:g}\"", *ml_notes, *t_notes]),
        )

    m_frac_dim = re.match(rf"^(Ø|DIA\.?|R)?\s*{_FRAC}\s*(\"|″|IN\.?)?(.*)$", body, re.I)
    if m_frac_dim:
        has_dia = bool(m_frac_dim.group(1) and m_frac_dim.group(1).upper().startswith(("Ø", "DIA")))
        has_rad = bool(m_frac_dim.group(1) and m_frac_dim.group(1).upper() == "R")
        whole, num_s, den_s = m_frac_dim.group(2), m_frac_dim.group(3), m_frac_dim.group(4)
        unit_mark = m_frac_dim.group(5)
        tail_fr = (m_frac_dim.group(6) or "").strip()
        den_i = int(den_s)
        is_thread_tail = bool(re.match(r"^[-–]\s*\d+\s*(?:UNC|UNF|UNEF|UNS|UNJ|UNR|UNM|UN|NPT|NPTF|NPSC|NPSM|NPSL|BSP[PF]?|BSW|BSF)\b", tail_fr, re.I))
        # Only interpret classic imperial denominators (2,4,8,16,32,64) or explicit inch mark to avoid matching dates/ratios/threads
        if not is_thread_tail and den_i in (2, 4, 8, 16, 32, 64) and (unit_mark or whole or has_dia or has_rad or "±" in tail_fr):
            nom = _fraction_to_float(whole, num_s, den_s)
            if nom is not None and nom > 0:
                tp, tm, mn, mx, t_notes = _parse_tolerance_suffix(tail_fr, nom)
                has_tol = tp is not None or tm is not None
                return _build_spec(
                    raw=raw,
                    dim_type="diameter" if has_dia else ("radius" if has_rad else "linear"),
                    sub_type="fractional_inch",
                    pattern_family="imperial_fraction",
                    nominal=nom,
                    unit="in",
                    qty=q_cur,
                    tol_plus=tp,
                    tol_minus=tm,
                    min_val=mn,
                    max_val=mx,
                    is_reference=is_reference,
                    confidence=0.90 if has_tol else 0.82,
                    needs_review=(not is_reference and not has_tol),
                    decimals=4,
                    note="; ".join([f"fraction {(whole + '-' if whole else '')}{num_s}/{den_s}\"", *ml_notes, *t_notes]),
                )

    # 7. Taper / Slope / Cone / Draft (e.g. "TAPER 1:10", "SLOPE 1:100", "∠ 1:20", "MORSE #3", "MT3", "3° DRAFT")
    m_taper = re.match(rf"^(?:(TAPER|SLOPE|CONE|∠|◺)\s*)(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)(.*)$", body, re.I)
    if m_taper:
        kw = m_taper.group(1).upper()
        a_v, b_v = _to_float(m_taper.group(2)), _to_float(m_taper.group(3))
        if b_v > 0 and a_v > 0:
            ratio = a_v / b_v
            ang_deg = _round_num(math.degrees(math.atan(ratio if "SLOPE" in kw else ratio / 2.0)))
            return _build_spec(
                raw=raw,
                dim_type="angle",
                sub_type="slope" if "SLOPE" in kw else "taper",
                prefix_tag=kw,
                pattern_family="taper_slope",
                nominal=ang_deg,
                unit="deg",
                qty=q_cur,
                confidence=0.88,
                needs_review=True,
                decimals=3,
                note="; ".join([f"{kw} {a_v:g}:{b_v:g} (≈{ang_deg:g}°)", *ml_notes]),
                extras={"ratio": f"{a_v:g}:{b_v:g}"},
            )

    m_morse = re.match(r"^(?:MORSE(?:\s*TAPER)?\s*#?|MT)\s*([0-6])\b", body, re.I)
    if m_morse:
        mt_num = int(m_morse.group(1))
        return _build_spec(
            raw=raw,
            dim_type="angle",
            sub_type="morse_taper",
            pattern_family="taper_slope",
            nominal=float(mt_num),
            unit="MT",
            qty=q_cur,
            confidence=0.88,
            needs_review=True,
            note="; ".join([f"Morse taper MT{mt_num}", *ml_notes]),
        )

    m_draft = re.match(rf"^({_NUM})\s*(?:°|DEG)?\s*DRAFT\b(.*)$", body, re.I)
    if m_draft:
        nom = _to_float(m_draft.group(1))
        tp, tm, mn, mx, t_notes = _parse_tolerance_suffix(m_draft.group(2) or "", nom)
        return _build_spec(
            raw=raw,
            dim_type="angle",
            sub_type="draft_angle",
            pattern_family="taper_slope",
            nominal=nom,
            unit="deg",
            qty=q_cur,
            tol_plus=tp,
            tol_minus=tm,
            min_val=mn,
            max_val=mx,
            confidence=0.90,
            needs_review=(tp is None and tm is None),
            decimals=_count_decimals(m_draft.group(1)),
            note="; ".join(["draft angle", *ml_notes, *t_notes]),
        )

    # 8. Standalone Counterbore / Countersink / Spotface (e.g. "CBORE Ø16 ↧ 8", "CSK Ø12 x 90°", "SF Ø20", "L0.625 ±.020 V.50 ±.02")
    m_cb = re.match(
        rf"^(⌴|⌵|CBORE|C/?BORE|CSK|CSINK|C/?SINK|SF|SPOT\s*FACE|L(?=\s*[Ø0.]?\d.*(?:[↓↧]|(?<![A-Za-z])[VvT]\s*\.?\d)))\s*(?:Ø|DIA\.?)?\s*({_NUM})"
        rf"(?:\s*(?:±\s*{_NUM}|{_ZERO_OR_SIGNED}\s*/\s*{_ZERO_OR_SIGNED}))?"
        rf"(?:\s*[xX×]\s*({_NUM})\s*(?:°|DEG)?)?"
        rf"(?:\s*(?:[↓↧]|DEPTH|DEEP|DP\.?|(?<![A-Za-z])[VvT](?=\s*\.?\d))\s*[:=]?\s*({_NUM})(?:\s*(?:±\s*{_NUM}|{_ZERO_OR_SIGNED}\s*/\s*{_ZERO_OR_SIGNED}))?)?(.*)$",
        body,
        re.I,
    )
    if m_cb:
        tag = m_cb.group(1).upper()
        nom = _to_float(m_cb.group(2))
        ang = _to_float(m_cb.group(3)) if m_cb.group(3) else None
        dep = _to_float(m_cb.group(4)) if m_cb.group(4) else None
        # Check optional tolerance immediately after counterbore diameter
        tp_cb: float | None = None
        tm_cb: float | None = None
        mn_cb: float | None = None
        mx_cb: float | None = None
        m_cb_tol = re.search(rf"^\s*(±\s*{_NUM}|{_ZERO_OR_SIGNED}\s*/\s*{_ZERO_OR_SIGNED})", body[m_cb.start(2) + len(m_cb.group(2)):])
        if m_cb_tol:
            tp_cb, tm_cb, mn_cb, mx_cb, _ = _parse_tolerance_suffix(m_cb_tol.group(1), nom)
        if tag in ("⌵", "CSK", "CSINK", "C/SINK"):
            stype = "countersink"
        elif "SF" in tag or "SPOT" in tag:
            stype = "spotface"
        else:
            stype = "counterbore"
        has_cb_tol = tp_cb is not None or tm_cb is not None
        return _build_spec(
            raw=raw,
            dim_type="diameter",
            sub_type=stype,
            prefix_tag="⌴" if tag == "L" else tag,
            pattern_family="hole_feature",
            nominal=nom,
            unit=default_unit if not m_cb.group(2).startswith(".") else "in",
            qty=q_cur,
            tol_plus=tp_cb,
            tol_minus=tm_cb,
            min_val=mn_cb,
            max_val=mx_cb,
            depth=dep,
            chamfer_angle=ang,
            confidence=0.90 if has_cb_tol else 0.88,
            needs_review=(not has_cb_tol),
            decimals=_count_decimals(m_cb.group(2)),
            note="; ".join([stype, *ml_notes]),
        )

    # 9. Slot / Keyway / Groove / Undercut / Knurl (e.g. "SLOT 8 x 25", "KEYWAY 6 x 2.8", "UNDERCUT DIN 509-E0.8x0.3", "KNURL 1.0")
    m_slot = re.match(
        rf"^(SLOT|KEYWAY|GROOVE|UNDERCUT|KNURL)\s*[:=]?\s*({_NUM})(?:\s*[xX×]\s*({_NUM}))?(.*)$",
        body,
        re.I,
    )
    if m_slot:
        kw = m_slot.group(1).upper()
        nom = _to_float(m_slot.group(2))
        sec = _to_float(m_slot.group(3)) if m_slot.group(3) else None
        notes_s = [kw.lower(), *([f"x {sec:g}"] if sec is not None else []), *ml_notes]
        return _build_spec(
            raw=raw,
            dim_type="linear",
            sub_type=kw.lower(),
            prefix_tag=kw,
            pattern_family="machining_feature",
            nominal=nom,
            unit=default_unit,
            qty=q_cur,
            depth=sec if kw in ("KEYWAY", "GROOVE", "UNDERCUT") else None,
            confidence=0.88,
            needs_review=True,
            decimals=_count_decimals(m_slot.group(2)),
            note="; ".join(notes_s),
        )

    m_din_feat = re.match(r"^(?:UNDERCUT\s+)?(DIN\s*(?:509|76|6885|471|472|82))\s*[-–]?\s*([A-Z]?\s*\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?)", body, re.I)
    if m_din_feat:
        std_s = re.sub(r"\s+", " ", m_din_feat.group(1).upper())
        code_s = m_din_feat.group(2).strip()
        m_first_n = re.search(rf"({_NUM})", code_s)
        nom = _to_float(m_first_n.group(1)) if m_first_n else 0.0
        return _build_spec(
            raw=raw,
            dim_type="linear",
            sub_type="standard_feature",
            pattern_family="din_standard_feature",
            nominal=nom,
            unit=default_unit,
            qty=q_cur,
            confidence=0.88,
            needs_review=True,
            note="; ".join([f"{std_s}-{code_s}", *ml_notes]),
        )

    # 10. Edge break / ISO 13715 (e.g. "BREAK EDGE 0.2-0.5", "ISO 13715 -0.2/-0.5")
    m_edge = re.match(
        rf"^(?:ISO\s*13715|BREAK\s+EDGES?|EDGE\s+BREAK)\s*[:=]?\s*([+-]?\s*{_NUM})(?:\s*(?:/|[-–~])\s*([+-]?\s*{_NUM}))?(.*)$",
        body,
        re.I,
    )
    if m_edge:
        v1 = _to_float(m_edge.group(1))
        v2 = _to_float(m_edge.group(2)) if m_edge.group(2) else None
        lo, hi = (min(v1, v2), max(v1, v2)) if v2 is not None else (v1, v1)
        nom = _round_num((abs(lo) + abs(hi)) / 2.0)
        return _build_spec(
            raw=raw,
            dim_type="chamfer",
            sub_type="edge_break",
            pattern_family="iso13715_edge",
            nominal=nom,
            unit=default_unit,
            qty=q_cur,
            min_val=lo if lo >= 0 else None,
            max_val=hi if hi >= 0 else None,
            confidence=0.86,
            needs_review=True,
            decimals=_count_decimals(m_edge.group(1)),
            note="; ".join([f"edge break {lo:g} to {hi:g}", *ml_notes]),
        )

    # 11. Sheet metal bend callout (e.g. "UP 90° R2.0", "DOWN 45° R1.5", "BEND 90° R3")
    m_bend = re.match(rf"^(UP|DOWN|BEND)\s+(\d+(?:\.\d+)?)\s*(?:°|DEG)(?:\s+R\s*({_NUM}))?(.*)$", body, re.I)
    if m_bend:
        dir_u = m_bend.group(1).upper()
        ang = _to_float(m_bend.group(2))
        rad = _to_float(m_bend.group(3)) if m_bend.group(3) else None
        note_b = f"sheet metal bend {dir_u} {ang:g}°" + (f" R{rad:g}" if rad is not None else "")
        return _build_spec(
            raw=raw,
            dim_type="angle",
            sub_type="sheet_metal_bend",
            prefix_tag=dir_u,
            pattern_family="sheet_metal",
            nominal=ang,
            unit="deg",
            qty=q_cur,
            confidence=0.90,
            needs_review=True,
            decimals=_count_decimals(m_bend.group(2)),
            note="; ".join([note_b, *ml_notes]),
            extras={"bend_radius": rad} if rad is not None else None,
        )

    # 12. Weld callouts (ISO 2553 / AWS A2.4): "a5", "z6", "FILLET 6", "a4 6x50(100)"
    m_weld = re.match(
        rf"^(?:(a|z)\s*({_NUM})|(?:FILLET(?:\s+WELD)?|WELD)\s*({_NUM}))"
        rf"(?:\s+(\d+)\s*[xX×]\s*({_NUM})(?:\s*\(\s*({_NUM})\s*\))?)?(.*)$",
        body,
        re.I,
    )
    if m_weld and not (m_weld.group(1) and m_weld.group(1).upper() == "A" and body.strip().upper().startswith("A4") and len(body.strip()) == 2):
        # Guard against sheet sizes A0..A4
        w_sym = (m_weld.group(1) or "FILLET").lower()
        w_size = _to_float(m_weld.group(2) or m_weld.group(3))
        if 0.5 <= w_size <= 50.0 and not (w_sym == "a" and body.strip().upper() in ("A0", "A1", "A2", "A3", "A4")):
            seg_n = int(m_weld.group(4)) if m_weld.group(4) else None
            seg_l = _to_float(m_weld.group(5)) if m_weld.group(5) else None
            seg_p = _to_float(m_weld.group(6)) if m_weld.group(6) else None
            lbl = f"weld {w_sym}{w_size:g}" + (f" {seg_n}x{seg_l:g}" if seg_n and seg_l else "") + (f"({seg_p:g})" if seg_p else "")
            return _build_spec(
                raw=raw,
                dim_type="linear",
                sub_type="weld",
                prefix_tag=w_sym,
                pattern_family="weld_iso2553",
                nominal=w_size,
                unit=default_unit,
                qty=seg_n or q_cur,
                confidence=0.84,
                needs_review=True,
                decimals=_count_decimals(m_weld.group(2) or m_weld.group(3)),
                note="; ".join([lbl, *ml_notes]),
            )

    # 13. Hardness / Case depth (e.g. "58-62 HRC", "450 HV10", "220 HBW", "CASE DEPTH 0.5-0.8")
    m_hard = re.match(
        rf"^(?:(\d+(?:\.\d+)?)\s*(?:[-–~]|TO)\s*)?(\d+(?:\.\d+)?)\s*(HRC|HRB|HRA|HV\d*|HBW?|HSD)\b(.*)$",
        body,
        re.I,
    )
    if m_hard:
        v1 = _to_float(m_hard.group(1)) if m_hard.group(1) else None
        v2 = _to_float(m_hard.group(2))
        scale = m_hard.group(3).upper()
        lo, hi = (min(v1, v2), max(v1, v2)) if v1 is not None else (v2, v2)
        nom = _round_num((lo + hi) / 2.0)
        half = _round_num((hi - lo) / 2.0) if v1 is not None else None
        return _build_spec(
            raw=raw,
            dim_type="linear",
            sub_type="hardness",
            pattern_family="hardness_heat_treat",
            nominal=nom,
            unit=scale,
            qty=1,
            tol_plus=half,
            tol_minus=half,
            min_val=lo if v1 is not None else None,
            max_val=hi if v1 is not None else None,
            confidence=0.90,
            needs_review=True,
            decimals=1 if "." in (m_hard.group(2) or "") else 0,
            note="; ".join([f"hardness {lo:g}-{hi:g} {scale}" if v1 is not None else f"hardness {v2:g} {scale}", *ml_notes]),
        )

    m_case = re.match(
        rf"^(CASE\s+DEPTH|EHT|CHD|NHD|SHD)\s*[:=]?\s*({_NUM})(?:\s*(?:[-–~]|TO)\s*({_NUM}))?\s*(mm|in)?(.*)$",
        body,
        re.I,
    )
    if m_case:
        kw = m_case.group(1).upper()
        v1 = _to_float(m_case.group(2))
        v2 = _to_float(m_case.group(3)) if m_case.group(3) else None
        u_c = (m_case.group(4) or default_unit).lower()
        lo, hi = (min(v1, v2), max(v1, v2)) if v2 is not None else (v1, v1)
        nom = _round_num((lo + hi) / 2.0)
        half = _round_num((hi - lo) / 2.0) if v2 is not None else None
        return _build_spec(
            raw=raw,
            dim_type="depth",
            sub_type="case_depth",
            prefix_tag=kw,
            pattern_family="hardness_heat_treat",
            nominal=nom,
            unit=u_c,
            qty=1,
            tol_plus=half,
            tol_minus=half,
            min_val=lo if v2 is not None else None,
            max_val=hi if v2 is not None else None,
            confidence=0.88,
            needs_review=True,
            decimals=_count_decimals(m_case.group(2)),
            note="; ".join([f"{kw} {lo:g}-{hi:g} {u_c}" if v2 is not None else f"{kw} {v1:g} {u_c}", *ml_notes]),
        )

    return None


# ---------------------------------------------------------------------------
# Universal Structural Fallback ("even when a new structure is born")
# ---------------------------------------------------------------------------

_UNIT_CANON_MAP: dict[str, str] = {
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "cm": "cm", "m": "m", "in": "in", "inch": "in", "inches": "in", '"': "in", "″": "in",
    "ft": "ft", "µm": "um", "um": "um", "μm": "um", "µin": "uin", "uin": "uin",
    "mil": "mil", "thou": "thou", "°": "deg", "deg": "deg", "degree": "deg", "degrees": "deg",
    "rad": "rad",
}


def _infer_generic_type(prefix: str, text_u: str, unit: str) -> tuple[str, str]:
    """Infer semantic (dim_type, sub_type) from structural clues on an unseen callout format."""
    if unit == "deg" or "°" in prefix or "ANG" in text_u or "DEG" in text_u:
        return "angle", "generic_angle"
    if any(ch in prefix for ch in ("Ø", "⌀", "ø", "∅", "Φ")) or "DIA" in text_u or "BORE" in text_u or "HOLE" in text_u:
        return "diameter", "generic_diameter"
    if prefix.upper() in ("R", "SR", "CR", "RAD") or "RAD" in text_u or "FILLET" in text_u:
        return "radius", "generic_radius"
    if "CHAM" in text_u or prefix.upper() == "CH":
        return "chamfer", "generic_chamfer"
    if any(ch in prefix for ch in ("↓", "↧")) or "DEEP" in text_u or "DEPTH" in text_u:
        return "depth", "generic_depth"
    if re.search(r"\b(?:THREAD|TAP|UNC|UNF|NPT|BSP|BSW|ACME|TR)\b", text_u):
        return "thread", "generic_thread"
    return "linear", "generic_callout"


def parse_unknown_structure(
    raw: str,
    norm: str,
    *,
    default_unit: str = "mm",
    qty: int = 1,
    is_reference: bool = False,
) -> dict[str, Any] | None:
    """Future-proof structural fallback parser for novel/unseen 2D engineering callouts.

    Decomposes arbitrary structures into:
      [qty] [prefix_symbol/tag] <value | range> [±tol | +a/-b | MAX/MIN] [unit] [qualifiers]
    Only accepts strings with genuine structural engineering evidence (explicit symbol,
    tolerance, range, unit, or engineering keyword) so random prose/serial numbers stay rejected.
    """
    s = str(norm or "").strip()
    if not s or len(s) > 96:
        return None
    if _HARD_NON_DIM_RE.match(s):
        return None
    if not any(ch.isdigit() for ch in s):
        return None
    # Reject bare integers / pure codes without structural markers (those belong to noise filter)
    if re.fullmatch(r"[A-Za-z]{1,4}\d{1,5}(?:\s+[A-Za-z0-9]{1,3})?", s):
        return None
    if re.fullmatch(r"\d{4,}", s):
        return None
    # Reject ship/contract/drawing/plan/archive reference numbers (e.g. "THRU SS 416", "SS 522 THRU SS 529",
    # "N102s 36976", "BU. NO. 533828", "DRG. 150-409K", "AS ITEM 397", "150-408K", "1781-381")
    if re.search(
        r"\b(?:THRU\s+SS|SS\s*\d{2,4}\s*[-–]|N\d{2,4}[A-Z]?\s*\d{3,}|BU\.?\s*N[O0]\.?|DRG\.?\s*\d|"
        r"AS\s+ITEM\b|PLAN\s+N[O0]\.?|CONTRACT\s+N[O0]\.?|ORDER\s+N[O0]\.?)\b",
        s,
        re.I,
    ):
        return None
    if re.fullmatch(r"\d{2,4}\s*[-–.]\s*\d{2,4}[A-Z]", s, re.I):
        return None
    if re.fullmatch(r"\d{4}\s*[-–]\s*\d{3,4}", s):
        return None
    # Reject bare scale ratios ("1.5:1", "1:2"), mass/weight ("265 g", "1.781 kg"),
    # standalone quantity suffixes ("4 No.s"), and flat general tolerance ("±0.1 UNLESS STATED")
    if re.fullmatch(r"\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?", s):
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?\s*(?:kg|kgs|g|gm|gms|lb|lbs|oz)\b\.?", s, re.I):
        return None
    if re.fullmatch(r"\d+\s*no\.?'?s\.?", s, re.I):
        return None
    # Reject bare signed tolerance fragments (e.g. "+1°", "-0.5°", "+.005", "-0.2")
    if re.fullmatch(r"[+-]\s*(?:\d+(?:\.\d+)?|\.\d+)\s*°?", s):
        return None
    if re.match(r"^[±+\-]\s*(?:\d+(?:\.\d+)?|\.\d+)\s*UNLESS\s+(?:OTHERWISE\s+)?STATED\b", s, re.I):
        return None
    # Reject obvious sentences (>5 alpha words with no engineering keyword)
    words = re.findall(r"[A-Za-z]{3,}", s)
    if len(words) > 5 and not ENGINEERING_KEYWORD_RE.search(s):
        return None

    s_ml, ml_notes = normalize_multilang_qualifiers(s)
    # Preserve explicit '..' range separator if OCR normalizer collapsed it
    if ".." in raw and ".." not in s_ml:
        raw_rng = re.search(rf"({_NUM})\s*\.\.\s*({_NUM})", raw)
        if raw_rng:
            s_ml = re.sub(rf"{re.escape(raw_rng.group(1))}\.{re.escape(raw_rng.group(2))}", f"{raw_rng.group(1)}..{raw_rng.group(2)}", s_ml, count=1)
    text_u = s_ml.upper()

    # Check if there is at least one genuine engineering structural signal
    has_symbol = bool(re.search(r"[Øø⌀∅Φφ±°′″↓↧⌴⌵□⌒∩∠⊥∥⊕⌖○⌭▱△≤≥<>~≈]", s_ml))
    has_tol_word = bool(re.search(r"\b(?:MAX|MIN|TOL|NOM|BASIC|THEO|REF|TYP|APPROX)\b|\+/-|\+-", text_u))
    has_unit_word = bool(re.search(r"(?<=\d)\s*(?:mm|cm|in|inch|inches|ft|µm|um|μm|µin|uin|mil|thou|deg|rad)\b", s_ml, re.I))
    has_eng_kw = bool(ENGINEERING_KEYWORD_RE.search(s_ml))
    has_range = bool(re.search(rf"{_NUM}\s*(?:[-–—~]|\.\.|TO)\s*{_NUM}", text_u))
    has_explicit_qty = bool(re.search(r"\b(?:\d+\s*[xX×]|QTY\.?\s*\d+|\d+\s*PLACES?|\d+\s*NOS?)\b", s_ml, re.I))

    if not (has_symbol or has_tol_word or has_unit_word or has_eng_kw or has_range or has_explicit_qty):
        return None

    # Decompose structure
    work = s_ml
    q_cur = max(1, int(qty))
    m_ql = re.match(r"^(?:QTY\.?\s*)?(\d{1,3})\s*(?:[xX×]|-\s*OFF|NOS?\.?)\s+(.+)$", work, re.I)
    if m_ql and q_cur == 1:
        q_cur = int(m_ql.group(1))
        work = m_ql.group(2).strip()

    # Capture optional arbitrary prefix symbol / tag (e.g. "⟨K⟩", "Δ", "SØ", "CD", "OD", "ID", "PITCH", etc.)
    prefix_tag = ""
    m_num_start = re.search(rf"(?<![A-Za-z0-9])({_NUM})", work)
    if not m_num_start:
        return None
    # Handle embedded quantity after a prefix tag (e.g. "CUSTOM 5x 10.5-11.5 mm")
    m_mid_q = re.match(rf"^(.+?)\s+(\d{{1,3}})\s*[xX×]\s+({_NUM}.*)$", work)
    if m_mid_q and q_cur == 1:
        prefix_tag = m_mid_q.group(1).strip(" :=-—–•·")
        q_cur = int(m_mid_q.group(2))
        work = m_mid_q.group(3).strip()
        m_num_start = re.search(rf"(?<![A-Za-z0-9])({_NUM})", work)
        if not m_num_start:
            return None
    elif m_num_start.start() > 0:
        prefix_tag = work[:m_num_start.start()].strip(" :=-—–•·")
        if len(prefix_tag) > 24:
            return None

    val_s = m_num_start.group(1)
    nom = _to_float(val_s)
    dec = _count_decimals(val_s)
    rest = work[m_num_start.end():].strip()

    # Optional range ("a - b", "a..b", "a~b", "a to b")
    tol_plus: float | None = None
    tol_minus: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    m_rng = re.match(rf"^\s*(?:[-–—~]|\.\.|TO)\s*({_NUM})(.*)$", rest, re.I)
    if m_rng:
        v2 = _to_float(m_rng.group(1))
        lo, hi = min(nom, v2), max(nom, v2)
        if hi > 0 and (lo == hi or (lo >= 0 and (lo == 0 or hi / lo <= 10.0))):
            nom = _round_num((lo + hi) / 2.0)
            tol_plus = _round_num(hi - nom)
            tol_minus = _round_num(nom - lo)
            min_val = _round_num(lo)
            max_val = _round_num(hi)
            rest = (m_rng.group(2) or "").strip()

    # Optional tolerance ("±t", "+a/-b", "+a -b", "≤", "≥", "MAX", "MIN")
    if tol_plus is None and tol_minus is None and rest:
        m_pm = re.match(rf"^(?:±|\+\s*/?\s*-|\+-)\s*({_NUM})(.*)$", rest)
        m_st = re.match(rf"^({_ZERO_OR_SIGNED})\s*(?:/|\s)\s*({_ZERO_OR_SIGNED})(.*)$", rest)
        if m_pm:
            tv = _to_float(m_pm.group(1))
            tol_plus = tol_minus = _round_num(tv)
            min_val = _round_num(nom - tv)
            max_val = _round_num(nom + tv)
            rest = (m_pm.group(2) or "").strip()
        elif m_st:
            s1, s2 = _to_float(m_st.group(1)), _to_float(m_st.group(2))
            hi_t, lo_t = max(s1, s2), min(s1, s2)
            tol_plus = _round_num(hi_t)
            tol_minus = _round_num(-lo_t)
            min_val = _round_num(nom + lo_t)
            max_val = _round_num(nom + hi_t)
            rest = (m_st.group(3) or "").strip()
        elif re.search(r"\bMAX(?:IMUM)?\b", rest, re.I) or "≤" in prefix_tag or "<" in prefix_tag:
            tol_plus = 0.0
            tol_minus = _round_num(nom)
            min_val = 0.0
            max_val = _round_num(nom)
        elif re.search(r"\bMIN(?:IMUM)?\b", rest, re.I) or "≥" in prefix_tag or ">" in prefix_tag:
            tol_plus = None
            tol_minus = 0.0
            min_val = _round_num(nom)
            max_val = None

    # Detect explicit unit token anywhere immediately after number/tolerance
    unit = default_unit
    m_u = re.search(r"\b(mm|cm|m|in|inch|inches|ft|µm|um|μm|µin|uin|mil|thou|deg|degrees?|rad)\b|([°\"″])", rest, re.I)
    if m_u:
        u_tok = (m_u.group(1) or m_u.group(2) or "").lower()
        unit = _UNIT_CANON_MAP.get(u_tok, default_unit)
    elif "°" in work:
        unit = "deg"

    # Extract depth if present in tail
    dep: float | None = None
    m_dep = re.search(rf"(?:[↓↧]|DEEP|DEPTH|DP\.?)\s*[:=]?\s*({_NUM})", rest, re.I)
    if m_dep:
        dep = _to_float(m_dep.group(1))
    thru = bool(re.search(r"\bTHRU|THROUGH\b", rest, re.I))

    dim_type, sub_type = _infer_generic_type(prefix_tag, text_u, unit)
    notes = ["universal structural fallback — verify", *ml_notes]
    if prefix_tag:
        notes.append(f"prefix={prefix_tag}")
    if rest:
        notes.append(f"qualifiers={rest[:48]}")

    return _build_spec(
        raw=raw,
        dim_type=dim_type,
        sub_type=sub_type,
        prefix_tag=prefix_tag or None,
        pattern_family="universal_fallback",
        nominal=nom,
        unit=unit,
        qty=q_cur,
        tol_plus=tol_plus,
        tol_minus=tol_minus,
        min_val=min_val,
        max_val=max_val,
        is_reference=is_reference or bool(re.search(r"\bREF\b", text_u)),
        confidence=0.62 if (tol_plus is not None or min_val is not None) else 0.55,
        needs_review=True,
        decimals=dec,
        depth=dep,
        thru=thru,
        note="; ".join(notes),
    )


def parse_universal_callout(
    raw: str,
    norm: str,
    *,
    default_unit: str = "mm",
    qty: int = 1,
    is_reference: bool = False,
    allow_fallback: bool = True,
) -> dict[str, Any] | None:
    """Try all extended global engineering patterns, then optional universal structural fallback."""
    res = parse_extended_engineering_pattern(
        raw,
        norm,
        default_unit=default_unit,
        qty=qty,
        is_reference=is_reference,
    )
    if res is not None:
        return res
    if allow_fallback:
        return parse_unknown_structure(
            raw,
            norm,
            default_unit=default_unit,
            qty=qty,
            is_reference=is_reference,
        )
    return None


# Shared detection constants for inspection.detect (strictly additive)
GDT_LEAD_CHARS: frozenset[str] = frozenset("⊕⌖⌒⌢⌓⌣⏥▱⊥⟂∠∥‖⫽◎⌯↗⌰○◯⌭⎯⏤—□◻▫")

EXPLICIT_DEPTH_TOKEN_RE = re.compile(
    r"(?:[↓↧]|\bDEPTH\b|\bDEEP\b|\bDP\.?\b|\bTIEFE\b|\bTIEF\b|\bPROF(?:ONDEUR)?\.?\b|\bPROFUNDIDAD\b|\bPROFONDIT[AÀ]\b|深さ|深度)",
    re.I,
)

HOLE_CALLOUT_PREFIX_RE = re.compile(
    r"^(?:\d+\s*[xX×]\s*)?(?:"
    r"S?Ø|⌀|ø|∅|DIA\.?|S\.?DIA\.?|M[Jj]?\d+|Tr\d+|ACME|Rd\d+|Pg\d+|"
    r"CBORE|C/?BORE|CSK|CSINK|C/?SINK|SF|SPOT\s*FACE|⌴|⌵|"
    r"BSP[PF]?|BSW|BSF|BA|UNC|UNF|UNEF|UNS|UNJ|UNR|UNM|NPTF?|NPSC|NPSM|NPSL|"
    r"Rp|Rc|G\s*\d|#\s*\d{1,2}\s*[-–]\s*\d+"
    r")",
    re.I,
)

QTY_PREFIX_RE = re.compile(r"^(?:QTY\.?\s*\d+|\d+\s*(?:[xX×]|PLCS?\.?|NO\.?'?S\.?))$", re.I)

BARE_NOM_RE = re.compile(
    r"^(?:SØ|SR|CR|□|SQ\.?|HEX|⌒|[Ø⌀ø∅RC])?\s*(?:\d+(?:[.,]\d+)?(?:\s*-\s*\d+\s*/\s*\d+)?|\d+\s*/\s*\d+)\s*[°\"″]?$",
    re.I,
)

RC_PREFIX_RE = re.compile(r"^(S?R|CR|C)[O0o][.,]?$", re.I)

ROUGHNESS_PARAM_RE = re.compile(
    r"(Rmax|Rsm|Rmr|Rpk|Rvk|RMS|AA|Rk|R[aztqpmvkαΑ]|S[aqzpv]|Wt|Pt|Pa|Pq|N)",
    re.I,
)

ROUGHNESS_PROCESS_WORDS: frozenset[str] = frozenset(
    {
        "GRINDED",
        "GROUND",
        "LAPPED",
        "HONED",
        "POLISHED",
        "REAMED",
        "TURNED",
        "MILLED",
        "SUPERFINISHED",
        "BUFFED",
        "BROACHED",
        "SHOTBLASTED",
        "SANDBLASTED",
        "BEADBLASTED",
        "ANODIZED",
        "PLATED",
        "CAST",
        "FORGED",
        "MACHINED",
        "ROLLED",
        "EXTRUDED",
        "EDM",
        "WIRECUT",
        "LASERCUT",
        "WATERJET",
        "TUMBLED",
        "ETCHED",
        "BRUSHED",
        "KNURLED",
        "GESCHLIFFEN",
        "SCHLIFF",
        "RECTIFIE",
        "RECTIFIÉ",
    }
)

BOM_MATERIAL_TOKEN_RE = re.compile(
    r"\b(?:EN\d+\w*|SAE|ANSI|ASTM|AISI|DIN|JIS|GB|ISO|SS\d*|AL\s*\d{4}|304L?|316L?|BRASS|BRONZE|COPPER|NYLON|PTFE|DELRIN|PEEK|ABS|TITANIUM|TI-?6AL-?4V|0\.\d+)\b",
    re.I,
)

CONFIDENTIAL_NOTICE_RE = re.compile(
    r"(?:PROPRIETARY\s*NOTICE|PROPRIETARY\s+INFORMATION|PERMISSION\s+OF\s+HUTCHINSON"
    r"|REPRODUCED\s+OR\s+COPIED|SHALL\s+NOT\s+BE\s+COPIED|WITHOUT\s+(?:THE\s+)?(?:WRITTEN\s+)?PERMISSION"
    r"|CONFIDENTIAL\s+INFORMATION|DO\s+NOT\s+(?:COPY|DISTRIBUTE|REPRODUCE)|ALL\s+RIGHTS\s+RESERVED"
    r"|PROPERTY\s+OF|TRADE\s+SECRET|COPYRIGHT\s*©)",
    re.I,
)


def extract_surface_finish_info(text: str) -> dict[str, Any]:
    """Extract canonical surface finish parameter, numeric value, and unit (um vs uin)."""
    s = str(text or "")
    val_m = re.search(r"(\d+(?:[.,]\d+)?)", s)
    param_m = ROUGHNESS_PARAM_RE.search(s)
    val_sf = float(val_m.group(1).replace(",", ".")) if val_m else None
    param_lbl = param_m.group(1) if param_m else "Ra"
    if param_lbl in ("Rα", "RΑ"):
        param_lbl = "Ra"
    sf_unit = "uin" if re.search(r"µin|uin|RMS|AA|microinch", s, re.I) else "um"
    return {
        "parameter": param_lbl,
        "value": val_sf,
        "roughness_ra": val_sf if param_lbl.lower() == "ra" else None,
        "unit": sf_unit,
        "raw_text": s,
    }


# Shared detection constants for inspection.detect (end)
__all__ = [
    "BALLOON_CLASSIFICATION_TAG_RE",
    "BALLOON_ID_RE",
    "BARE_NOM_RE",
    "BOM_MATERIAL_TOKEN_RE",
    "CONFIDENTIAL_NOTICE_RE",
    "ENCLOSED_BALLOON_MAP",
    "ENGINEERING_KEYWORD_RE",
    "EXPLICIT_DEPTH_TOKEN_RE",
    "EXTENDED_GDT_MODIFIER_MAP",
    "EXTENDED_GDT_SPECS",
    "GDT_LEAD_CHARS",
    "GENERAL_TOL_STANDARD_PATTERNS",
    "HOLE_CALLOUT_PREFIX_RE",
    "QTY_PREFIX_RE",
    "RC_PREFIX_RE",
    "ROUGHNESS_PARAM_RE",
    "ROUGHNESS_PROCESS_WORDS",
    "SURFACE_FINISH_RE",
    "extract_surface_finish_info",
    "format_balloon_id",
    "normalize_multilang_qualifiers",
    "parse_extended_engineering_pattern",
    "parse_universal_callout",
    "parse_unknown_structure",
]
