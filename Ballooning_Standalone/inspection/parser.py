"""Pure-Python parser for manufacturing drawing dimensions, GD&T frames, and general tolerances.

Extends dimension and GD&T concepts from the existing drawing pipeline without any
image-processing dependencies (stdlib only). Designed to handle OCR confusions
(e.g. leading 'n' for Ø, 't'/'+-'/'+/-' for ±, comma decimals, stray spaces) and
to generalize across unseen metric and inch engineering drawings.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Symbol Maps
# ---------------------------------------------------------------------------

_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
_SIGNED_NUM = rf"[+-]\s*{_NUM}"
_ZERO_OR_SIGNED = rf"(?:[+-]\s*{_NUM}|0(?:\.0+)?)"

# Diameter symbols (including OCR confusions)
_DIA_CHARS = r"[ØøΦφ⌀∅@①②③の]"

# ISO 2768-1 Table 1: Permissible deviations for linear dimensions (mm)
# Format: (min_exclusive_mm_or_0_5, max_inclusive_mm, {"f": ..., "m": ..., "c": ..., "v": ...})
ISO_2768_LINEAR_TABLE: list[tuple[float, float, dict[str, float | None]]] = [
    (0.5, 3.0, {"f": 0.05, "m": 0.1, "c": 0.2, "v": None}),
    (3.0, 6.0, {"f": 0.05, "m": 0.1, "c": 0.3, "v": 0.5}),
    (6.0, 30.0, {"f": 0.1, "m": 0.2, "c": 0.5, "v": 1.0}),
    (30.0, 120.0, {"f": 0.15, "m": 0.3, "c": 0.8, "v": 1.5}),
    (120.0, 400.0, {"f": 0.2, "m": 0.5, "c": 1.2, "v": 2.5}),
    (400.0, 1000.0, {"f": 0.3, "m": 0.8, "c": 2.0, "v": 4.0}),
    (1000.0, 2000.0, {"f": 0.5, "m": 1.2, "c": 3.0, "v": 6.0}),
    (2000.0, 4000.0, {"f": None, "m": 2.0, "c": 4.0, "v": 8.0}),
]

# ISO 2768-1 Table 2: External radii and chamfer heights (mm)
ISO_2768_CHAMFER_TABLE: list[tuple[float, float, dict[str, float | None]]] = [
    (0.5, 3.0, {"f": 0.2, "m": 0.2, "c": 0.4, "v": 0.4}),
    (3.0, 6.0, {"f": 0.5, "m": 0.5, "c": 1.0, "v": 1.0}),
    (6.0, 4000.0, {"f": 1.0, "m": 1.0, "c": 2.0, "v": 2.0}),
]

ISO_2768_ANGULAR_DEFAULT: dict[str, float] = {
    "f": 1.0,
    "m": 1.0,
    "c": 1.5,
    "v": 3.0,
}

# GD&T symbol definitions: (canonical_symbol, characteristic_name, requires_datum, match_patterns)
_GDT_SPECS: list[tuple[str, str, bool | str, list[str]]] = [
    ("⊕", "position", True, [r"⊕", r"⌖", r"\(\+\)", r"\bPOSITION\b", r"\bPOS\b"]),
    ("⌰", "total_runout", True, [r"⌰", r"↗↗", r"↗\s*↗", r"\bTOTAL\s+RUNOUT\b"]),
    ("↗", "circular_runout", True, [r"↗", r"\bCIRCULAR\s+RUNOUT\b", r"\bRUNOUT\b"]),
    ("//", "parallelism", True, [r"//", r"∥", r"‖", r"\bPARALLELISM\b", r"\bPARALLEL\b"]),
    ("⊥", "perpendicularity", True, [r"⊥", r"⟂", r"_\|_", r"\bPERPENDICULARITY\b", r"\bPERPENDICULAR\b", r"\bPERP\b"]),
    ("▱", "flatness", False, [r"▱", r"⏥", r"\[_\]", r"\bFLATNESS\b", r"\bFLAT\b"]),
    ("—", "straightness", False, [r"⎯", r"\u2014", r"\bSTRAIGHTNESS\b"]),
    ("⌭", "cylindricity", False, [r"⌭", r"/O/", r"\bCYLINDRICITY\b"]),
    ("○", "circularity", False, [r"○", r"◯", r"\bCIRCULARITY\b", r"\bROUNDNESS\b"]),
    ("∠", "angularity", True, [r"∠", r"\bANGULARITY\b"]),
    ("◎", "concentricity", True, [r"◎", r"\(\(O\)\)", r"\bCONCENTRICITY\b", r"\bCOAXIALITY\b", r"\bCOAXIAL\b"]),
    ("⌯", "symmetry", True, [r"⌯", r"=\|=", r"\bSYMMETRY\b"]),
    ("⌒", "profile_of_line", "Optional", [r"⌒", r"\bPROFILE\s+OF\s+(?:A\s+)?LINE\b"]),
    ("⌓", "profile_of_surface", "Optional", [r"⌓", r"\bPROFILE\s+OF\s+(?:A\s+)?SURFACE\b"]),
]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DimensionSpec:
    """Structured representation of a parsed drawing dimension or reference callout."""

    qty: int
    type: str
    nominal: float
    tol_plus: float | None
    tol_minus: float | None
    min: float | None
    max: float | None
    unit: str
    is_reference: bool
    raw_text: str
    confidence: float
    needs_review: bool
    kind: str = "DIMENSION"
    note: str | None = None
    decimals: int = 0
    chamfer_angle: float | None = None
    depth: float | None = None
    is_thickness: bool = False
    thru: bool = False
    alt_value: float | None = None
    alt_unit: str | None = None
    thread_designation: str | None = None
    pitch: float | None = None
    pitch_circle_diameter: float | None = None
    hole_diameter: float | None = None
    thread_standard: str | None = None
    thread_class: str | None = None
    thread_type: str | None = None
    handedness: str = "unspecified"
    tpi: float | None = None
    normalized_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary representation."""
        return asdict(self)


@dataclass
class GDTFrame:
    """Structured representation of a parsed GD&T Feature Control Frame."""

    symbol: str
    characteristic: str
    value: float
    datums: list[str] = field(default_factory=list)
    modifiers: list[str] = field(default_factory=list)
    diameter_zone: bool = False
    material_condition: str | None = None
    raw_text: str = ""
    confidence: float = 0.95
    needs_review: bool = False
    kind: str = "GDT"
    note: str | None = None
    alt_value: float | None = None
    alt_unit: str | None = None

    def format_frame(self) -> str:
        """Format frame as 'symbol | value | datums | modifiers'."""
        val_str = f"Ø{self.value:g}" if self.diameter_zone else f"{self.value:g}"
        dat_str = " ".join(self.datums) if self.datums else "-"
        mod_str = ", ".join(self.modifiers) if self.modifiers else "-"
        return f"{self.symbol} | {val_str} | {dat_str} | {mod_str}"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary representation."""
        d = asdict(self)
        d["formatted"] = self.format_frame()
        return d


@dataclass
class GeneralToleranceLookup:
    """Lookup table for general title-block tolerances (place-decimal and/or ISO 2768)."""

    standard: str = ""
    iso_class: str | None = None
    place_tolerances: dict[int, float] = field(default_factory=dict)
    angular_tolerance: float | None = None
    raw_text: str = ""

    def get_general_tolerance(
        self,
        nominal: float,
        decimals: int | None = None,
        *,
        is_angle: bool = False,
        is_chamfer: bool = False,
    ) -> float | None:
        """Look up symmetric ± tolerance for a nominal size and decimal place count.

        Args:
            nominal: Nominal dimension magnitude.
            decimals: Number of decimal places present on the drawing callout.
            is_angle: True for angular dimensions.
            is_chamfer: True for chamfer/edge dimensions under ISO 2768.

        Returns:
            Symmetric tolerance magnitude (e.g. 0.25 for ±0.25), or None if undefined.
        """
        if is_angle:
            if self.angular_tolerance is not None:
                return self.angular_tolerance
            if self.iso_class in ISO_2768_ANGULAR_DEFAULT:
                return ISO_2768_ANGULAR_DEFAULT[self.iso_class]
            return None

        if decimals is not None and self.place_tolerances:
            if decimals in self.place_tolerances:
                return self.place_tolerances[decimals]
            max_defined = max(self.place_tolerances)
            if decimals > max_defined:
                return self.place_tolerances[max_defined]

        if self.iso_class:
            cls = self.iso_class.lower()
            val = abs(float(nominal))
            table = ISO_2768_CHAMFER_TABLE if is_chamfer else ISO_2768_LINEAR_TABLE
            for idx, (lo, hi, row) in enumerate(table):
                if idx == 0:
                    if 0.5 <= val <= hi:
                        return row.get(cls)
                elif lo < val <= hi:
                    return row.get(cls)
            return None

        return None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary representation."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Normalization Helpers
# ---------------------------------------------------------------------------

def _round_num(value: float) -> float:
    return round(float(value), 6)


def _count_decimals(num_str: str) -> int:
    s = num_str.strip()
    if "." not in s:
        return 0
    return len(s.split(".", 1)[1])


def _to_float(num_str: str) -> float:
    s = num_str.strip().replace(" ", "")
    if s.startswith("."):
        s = "0" + s
    elif s.startswith("+."):
        s = "+0" + s[1:]
    elif s.startswith("-."):
        s = "-0" + s[1:]
    return float(s)


def _normalize_ocr_text(raw: str) -> tuple[str, list[str], float]:
    """Normalize common OCR confusions in engineering callouts.

    Returns (normalized_text, normalization_notes, confidence_penalty).
    """
    notes: list[str] = []
    penalty = 0.0

    s = (raw or "").strip()
    if not s:
        return "", notes, 0.0

    # Translate fullwidth characters
    fw_map = str.maketrans("０１２３４５６７８９，．＋－（）［］", "0123456789,.+-()[]")
    s = s.translate(fw_map)

    # Collapse weird internal spaces
    orig_ws = s
    s = re.sub(r"\s+", " ", s).strip()

    # Strip stray pill/leader dash prefix directly before a quantity marker (e.g. "0—2× 3±0.1" -> "2× 3±0.1")
    s_lead = re.sub(r"^[0O]\s*[—–-]+\s*(?=\d+\s*[xX×])", "", s)
    if s_lead != s:
        notes.append("leading pill/leader noise stripped")
        penalty += 0.05
        s = s_lead

    # Strip trailing engineering footnote asterisks after parenthesized/numerical dimensions (e.g. "(R1,5)*" -> "(R1,5)")
    s_ast = re.sub(r"\)\s*\*+$", ")", s)
    if s_ast != s:
        notes.append("footnote '*' stripped")
        s = s_ast

    # Fix OCR 'RO.4' / 'RO, 4' -> 'R0.4' / 'R0,4', 'o,1' -> '0,1', 'I.80' -> '1.80', 'D 24,8' -> 'Ø24,8', '2X RI5' -> '2X R15', '.375-I6 UNC' -> '.375-16 UNC', 'Ra' from 'Rα'
    s_ro = re.sub(r"\bR[Oo](?=\s*[.,]?\s*\d)", "R0", s)
    s_ro = re.sub(r"(?:(?<=^)|(?<=[\s(])|(?<=\d[xX×])|(?<=\d[xX×]\s))R\s*([Il|]+)(\d*)(?=$|[\s.,±+\-/])", lambda m: "R" + ("1" * len(m.group(1))) + m.group(2), s_ro)
    s_ro = re.sub(r"(\d+(?:[.,]\d+)?\s*°\s*[/xX×]\s*)[Il|]+(?=$|[\s,;])", r"\g<1>1", s_ro)
    s_ro = re.sub(r"(?i)(\b(?:DP\.?|DEPTH|DEEP)\s*[:=]?\s*|[↓↧]\s*)([Il|]+)(?=\d)", lambda m: m.group(1) + ("1" * len(m.group(2))), s_ro)
    s_ro = re.sub(r"(?<=-)\s*[Il|](\d+\s+(?:UNC|UNF|UNEF|UNS|NPT|BSP))", r"1\1", s_ro, flags=re.IGNORECASE)
    s_ro = re.sub(r"\bR[αΑ]\s*(?=\d)", "Ra ", s_ro)
    s_ro = re.sub(r"(?<=[*±+\-/\s])o(?=[.,]\d)", "0", s_ro)
    s_ro = re.sub(r"^(?=[Dd]\s+\d+[.,]\d)[Dd]\s+", "Ø", s_ro)
    s_ro = re.sub(r"(?:^|(?<=\s))[Il|](?=[.,]\d+\b)", "1", s_ro)
    s_ro = re.sub(r"(?<=[\d°])\s*#\s*(?=\d+(?:[.,]\d+)?)", " ±", s_ro)
    if s_ro != s:
        notes.append("R0/0/Ø/± normalized from OCR")
        penalty += 0.05
        s = s_ro

    # Comma used as decimal point between/before digits (e.g. "17,5" -> "17.5", "12 , 5" -> "12.5", ",005" -> ".005")
    s_comma = re.sub(r"(?<=\d)\s*,\s*(?=\d)", ".", s)
    s_comma = re.sub(r"(^|[\s±+\-/(Øø⌀∅nN]),\s*(?=\d)", r"\1.", s_comma)
    s_comma = re.sub(r"[.,]{2,}", ".", s_comma)
    if s_comma != s:
        notes.append("comma decimal normalized")
        penalty += 0.05
        s = s_comma

    # Spaces inside decimal numbers (e.g. "17 . 5" -> "17.5", ". 250" -> ".250")
    s_sp_dec = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", s)
    s_sp_dec = re.sub(r"(^|[\s±+\-/(Øø⌀∅nN])\.\s+(?=\d)", r"\1.", s_sp_dec)
    if s_sp_dec != s:
        notes.append("split decimal spaces removed")
        penalty += 0.10
        s = s_sp_dec

    # Collapse OCR-split spaces between integer digits of a single number
    # (e.g. "6 8.1" -> "68.1", "6 4±0.1" -> "64±0.1", "3 4.4" -> "34.4", "1 2 0" -> "120")
    # Never merge after decimal fractions (e.g. "01.000 1.500") or after quantity markers ("2x 3").
    s_dig = s
    while True:
        s_next = re.sub(
            r"(?<![\d.])(\d{1,2})\s+(?=\d(?=[.,±°\s]|$))",
            r"\1",
            s_dig,
        )
        if s_next == s_dig:
            break
        s_dig = s_next
    if s_dig != s:
        notes.append("split digit spaces collapsed")
        penalty += 0.15
        s = s_dig

    # Strip stray trailing dash from extension-line OCR noise (e.g. "5.000-" -> "5.000", "45° typ-" -> "45° typ")
    s_dash = re.sub(r"(?<=[\d°A-Za-z])\s*-\s*$", "", s)
    if s_dash != s:
        notes.append("trailing line dash stripped")
        penalty += 0.05
        s = s_dash

    # Spaces inside brackets e.g. "( 42.15 )" -> "(42.15)"
    s_br = re.sub(r"\(\s+", "(", s)
    s_br = re.sub(r"\s+\)", ")", s_br)
    if s_br != s:
        penalty += 0.03
        s = s_br

    # Normalize OCR '*' as '±' when directly between a number and a small tolerance decimal (e.g. "15.8*0.1", "R0.4*0.1")
    s_star = re.sub(r"(?<=\d)\s*\*\s*(?=(?:0\.\d+|\.\d+))", " ±", s)
    if s_star != s:
        notes.append("± normalized from OCR '*'")
        penalty += 0.12
        s = s_star

    # Normalize "+/-", "+ / -", "+-" -> "±"
    s_pm = re.sub(r"\+\s*/?\s*-|\+\s*_", "±", s)
    if s_pm != s:
        notes.append("± normalized from +- / +/-")
        penalty += 0.03
        s = s_pm

    # Normalize lowercase 't' (or uppercase 'T' after '°' or before a sub-1.0 decimal tolerance) read by OCR for '±'.
    # Never treat uppercase 'T' after a diameter/digit as '±' when followed by a >=1.0 depth-scale value (e.g. "01.000 T 10.000").
    s_t = re.sub(
        r"(?<=°)\s*[tT]\s*(?=(?:\d|\.\d))|(?<=\d)\s*t\s*(?=(?:\d|\.\d))|(?<=\d)\s*T\s*(?=0?\.\d)",
        " ±",
        s,
    )
    if s_t != s:
        notes.append("± normalized from OCR 't'")
        penalty += 0.15
        s = s_t

    # Normalize leading 'n' read by OCR instead of 'Ø'
    # Match start of string, after whitespace, after '(', or after quantity '2x ' / '2x'
    s_n = re.sub(r"(?:(?<=^)|(?<=[\s(])|(?<=\d[xX×]))[nN]\s*(?=\d|\.\d)", "Ø", s)
    if s_n != s:
        notes.append("Ø normalized from OCR 'n'")
        penalty += 0.15
        s = s_n

    # Normalize OCR leading 'Q' or 'D' (before tol, decimal, or explicit hole qualifiers) as 'Ø'
    # e.g. "D24±0.2", "Q10.3+0.2/0", "2X Q85.41", "(Q11.8)", "2x D10 THRU"
    s_dq = re.sub(
        r"(?:(?<=^)|(?<=[\s(])|(?<=\d[xX×])|(?<=\d[xX×]\s))(?:Q\s*(?=\d+(?:\.\d+)?|\.\d+)|D\s*(?=\d+(?:\.\d+)?\s*(?:±|[+-]\s*[\d.]|(?i:(?:THRU|THROUGH|DP\.?|DEPTH|DEEP|SF|SPOT\s*FACE|CBORE|C/?BORE|CSK|C/?SINK)\b))))",
        "Ø",
        s,
    )
    if s_dq != s:
        notes.append("Ø normalized from OCR 'D'/'Q'")
        penalty += 0.15
        s = s_dq

    # Normalize other diameter OCR variants (@, ①, ②, ③, の, ⌀, ø, ∅, Φ, φ) -> Ø
    s_dia = re.sub(r"[⌀ø∅Φφ@①②③の]", "Ø", s)
    if re.search(r"[@①②③の]", s):
        notes.append("Ø normalized from OCR symbol")
        penalty += 0.12
    s = s_dia

    # Collapse multiple spaces and clean spaces after ± / + / - before numbers
    s = re.sub(r"±\s+", "±", s)
    s = re.sub(r"\s+", " ", s).strip()
    if orig_ws != s and not notes:
        penalty += 0.02

    return s, notes, penalty


# ---------------------------------------------------------------------------
# General Tolerance Parser & Lookup
# ---------------------------------------------------------------------------

def parse_general_tolerance(text: str) -> GeneralToleranceLookup:
    """Parse general tolerance title-block notes into a lookup object.

    Supports:
    - Decimal place rules: "0 PLACE ±1, 1 PLACE ±0.5, 2 PLACE ±0.25, ANGLE ±2°"
    - X-placeholder decimal rules: "X ±1, .X ±0.5, .XX ±0.25, .XXX ±0.005"
    - ISO 2768 classes: "ISO 2768-f / Toleranzklasse fein", "ISO 2768-mK", etc.
    """
    raw = text or ""
    norm = re.sub(r"(?<=\d),(?=\d)", ".", raw)  # decimal comma inside numbers only (e.g. 0,25 -> 0.25), keep ", 1 PLACE" intact
    norm = re.sub(r"\+\s*/?\s*-", "±", norm)
    norm_u = norm.upper()

    place_tolerances: dict[int, float] = {}
    angular_tol: float | None = None
    iso_class: str | None = None
    standards: list[str] = []

    # 1. N PLACE ±val (e.g. "0 PLACE ±1", "1 PLACE ±0.5", "2 PLACES ±0.25")
    for m in re.finditer(
        r"\b(\d+)\s*(?:PLACE|PLACES|DECIMAL|DECIMALS|DEC)\s*[:=]?\s*(?:±\s*)?(\d*(?:\.\d+)?)\b",
        norm_u,
    ):
        places = int(m.group(1))
        val_s = m.group(2)
        if val_s:
            place_tolerances[places] = _to_float(val_s)

    # 2. X / .X / X.XX style (e.g. "X.XX = ±0.010", "X.X = ±.030", ".XXX ±.005")
    for m in re.finditer(
        r"(?:^|[\s,;(|])(X(?:\.X+)?|\.X+)\s*[:=]?\s*(?:(?:±|t|\+/-|\+-)\s*)?(\.\d+|\d+(?:\.\d+)?)\b",
        norm_u,
    ):
        fmt = m.group(1)
        val_s = m.group(2)
        decimals = len(fmt.split(".", 1)[1]) if "." in fmt else 0
        if decimals not in place_tolerances:
            place_tolerances[decimals] = _to_float(val_s)

    # 2b. OCR-dropped-dot X-placeholder series (e.g. "XX=±.030 XXX=±0.010 XXXX=±0.005")
    raw_x_series = [
        (m.group(1), m.group(2))
        for m in re.finditer(
            r"(?:^|[\s,;(|])(X{2,5})\s*[:=]?\s*(?:(?:±|t|\+/-|\+-)\s*)?(\.\d+|\d+(?:\.\d+)?)\b",
            norm_u,
        )
    ]
    if len(raw_x_series) >= 2 and not place_tolerances:
        max_x_len = max(len(x) for x, _ in raw_x_series)
        has_xx = any(len(x) == 2 for x, _ in raw_x_series)
        for x_tok, val_s in raw_x_series:
            decimals = (len(x_tok) - 1) if (max_x_len >= 4 or has_xx) else len(x_tok)
            if val_s.isdigit() and val_s.startswith("0") and len(val_s) >= 3:
                val_num = _to_float("0." + val_s[1:])
            else:
                val_num = _to_float(val_s)
            if decimals not in place_tolerances:
                place_tolerances[decimals] = val_num

    if place_tolerances:
        standards.append("Decimal Place General Tolerance")

    # 3. Angle general tolerance (e.g. "ANGLE ±2°", "ANGULAR ±1°", "ANGLES=±1°")
    m_ang = re.search(
        r"\b(?:ANGULAR|ANGLES|ANGLE)\b\s*[:=]?\s*(?:(?:±|\+/-|\+-)\s*)?(\.\d+|\d+(?:\.\d+)?)\s*(?:°|DEG)?",
        norm_u,
    )
    if m_ang and m_ang.group(1):
        angular_tol = _to_float(m_ang.group(1))

    # 4. ISO 2768 class detection
    m_iso = re.search(r"\bISO\s*2768\s*[-–—:/\s]?\s*([FMCV])([HKLT])?\b", norm_u)
    if m_iso:
        iso_class = m_iso.group(1).lower()
        suffix = m_iso.group(2) or ""
        standards.append(f"ISO 2768-{iso_class}{suffix}")
    else:
        if re.search(r"TOLERANZKLASSE\s*FEIN|\bKLASSE\s*FEIN\b|\bISO\s*2768.*FEIN\b", norm_u):
            iso_class = "f"
            standards.append("ISO 2768-f")
        elif re.search(r"TOLERANZKLASSE\s*MITTEL|\bKLASSE\s*MITTEL\b", norm_u):
            iso_class = "m"
            standards.append("ISO 2768-m")
        elif re.search(r"TOLERANZKLASSE\s*SEHR\s*GROB", norm_u):
            iso_class = "v"
            standards.append("ISO 2768-v")
        elif re.search(r"TOLERANZKLASSE\s*GROB|\bKLASSE\s*GROB\b", norm_u):
            iso_class = "c"
            standards.append("ISO 2768-c")

    if iso_class and angular_tol is None:
        angular_tol = ISO_2768_ANGULAR_DEFAULT.get(iso_class)

    return GeneralToleranceLookup(
        standard=" / ".join(standards) if standards else "Unspecified",
        iso_class=iso_class,
        place_tolerances=place_tolerances,
        angular_tolerance=angular_tol,
        raw_text=raw,
    )


def get_general_tolerance(
    nominal: float,
    decimals: int | None = None,
    lookup: GeneralToleranceLookup | None = None,
    *,
    standard_text: str | None = None,
    is_angle: bool = False,
    is_chamfer: bool = False,
) -> float | None:
    """Module-level convenience helper to resolve general tolerance for a nominal value."""
    if lookup is None and standard_text:
        lookup = parse_general_tolerance(standard_text)
    if lookup is None:
        return None
    return lookup.get_general_tolerance(nominal, decimals, is_angle=is_angle, is_chamfer=is_chamfer)


# ---------------------------------------------------------------------------
# Dual-Dimensioning Helpers
# ---------------------------------------------------------------------------

_DUAL_NON_DIM_WORDS_RE = re.compile(
    r"\b(?:KS[1I]?|MPA|PSI|REV|NOTE|SEE|PCS|QTY|MATL|DWG|ISO|ASME|DIN|ASTM|UNC|UNF|NPT|MAX|MIN|TYP|REF)\b",
    re.I,
)


def parse_dual_token(
    text: str,
    primary_unit: str = "mm",
    *,
    require_bracket: bool = False,
) -> dict[str, Any] | None:
    """Parse a secondary-unit dual-dimension value (e.g. '[.039 +.039/-.019]', '[1.20]', '20]', '. 039+.039').

    Returns None for non-numeric tags such as '[KS1]', '[A]', or ISO fit notes.
    """
    raw = (text or "").strip()
    if not raw or not any(ch.isdigit() for ch in raw):
        return None

    fw_map = str.maketrans("０１２３４５６７８９，．＋－（）［］", "0123456789,.+-()[]")
    s = raw.translate(fw_map).strip()

    has_open = s.startswith("[")
    has_close = s.endswith("]")
    if has_open and has_close:
        bracket_kind = "wrapped"
        inner = s[1:-1].strip()
    elif has_close and not has_open and "[" not in s:
        bracket_kind = "trailing_close"
        inner = s[:-1].strip()
    elif has_open and not has_close and "]" not in s:
        bracket_kind = "leading_open"
        inner = s[1:].strip()
    else:
        bracket_kind = "none"
        inner = s

    if require_bracket and bracket_kind == "none":
        return None

    if not inner or _DUAL_NON_DIM_WORDS_RE.search(inner):
        return None

    # Normalize comma decimals & OCR spaces inside decimals/digits (preserve trailing units)
    inner = re.sub(r"\s+", " ", inner).strip()
    inner = re.sub(r"(?<=\d)\s*,\s*(?=\d)", ".", inner)
    inner = re.sub(r"(^|[\s±+\-/(Øø⌀∅R]),\s*(?=\d)", r"\1.", inner)
    inner = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", inner)
    inner = re.sub(r"(^|[\s±+\-/(Øø⌀∅R])\.\s+(?=\d)", r"\1.", inner)
    while True:
        inner_next = re.sub(r"(?<![\d.])(\d{1,2})\s+(?=\d(?=[.,±+\-/\s]|$))", r"\1", inner)
        if inner_next == inner:
            break
        inner = inner_next

    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", inner):
        return None

    # Strip optional leading diameter/radius glyph
    inner = re.sub(r"^(?:[Øø⌀∅Φφ]|DIA\.?|R|RAD\.?)\s*", "", inner, flags=re.I).strip()

    # Check explicit unit suffix inside dual text
    explicit_unit: str | None = None
    m_in = re.match(r"^(.*?)(?:(?<![A-Za-z])\s*(?:INCHES|INCH|IN\.?)|\s*\")\s*$", inner, re.I)
    m_mm = re.match(r"^(.*?)(?<![A-Za-z])\s*(?:MILLIMETERS|MILLIMETRES|MM\.?)\s*$", inner, re.I)
    m_cm = re.match(r"^(.*?)(?<![A-Za-z])\s*CM\.?\s*$", inner, re.I)
    if m_in and m_in.group(1).strip():
        inner = m_in.group(1).strip()
        explicit_unit = "in"
    elif m_mm and m_mm.group(1).strip():
        inner = m_mm.group(1).strip()
        explicit_unit = "mm"
    elif m_cm and m_cm.group(1).strip():
        inner = m_cm.group(1).strip()
        explicit_unit = "cm"

    # Reject if remaining string contains multi-letter alphabetic identifiers (e.g. 'H7', 'SEE', 'NOTE')
    if re.search(r"[A-Za-z]{2,}", inner) or re.search(r"[A-Za-z]\d|\d[A-Za-z]", inner):
        return None

    alt_min: float | None = None
    alt_max: float | None = None
    val: float | None = None
    decimals = 0

    # Handle limit form inside dual brackets e.g. ".127-.143"
    m_lim = re.fullmatch(rf"({_NUM})\s*(?:/|[-–—])\s*({_NUM})", inner)
    if m_lim:
        v1_s, v2_s = m_lim.groups()
        v1, v2 = _to_float(v1_s), _to_float(v2_s)
        lo, hi = min(v1, v2), max(v1, v2)
        if hi > 0 and (lo == hi or (lo > 0 and hi / lo <= 2.5)):
            val = _round_num((lo + hi) / 2.0)
            alt_min = _round_num(lo)
            alt_max = _round_num(hi)
            decimals = max(_count_decimals(v1_s), _count_decimals(v2_s))

    if val is None:
        m_val = re.match(rf"^({_NUM})(.*)$", inner)
        if not m_val:
            return None
        val_s, tail = m_val.group(1), m_val.group(2).strip()
        # Tail (if non-empty) must look like tolerance/OCR-tolerance noise, not arbitrary prose
        if tail and not re.match(r"^(?:[±+\-/*tT]|\d*\s*[tT±+\-])", tail):
            return None
        if re.search(r"[A-Za-z]", tail):
            return None
        val = _round_num(_to_float(val_s))
        decimals = _count_decimals(val_s)

    if val is None or val <= 0.0:
        return None

    if explicit_unit is not None:
        alt_unit = explicit_unit
    elif primary_unit == "in":
        alt_unit = "mm"
    elif primary_unit == "deg":
        alt_unit = "deg"
    else:
        alt_unit = "in"

    return {
        "alt_value": val,
        "alt_unit": alt_unit,
        "decimals": decimals,
        "alt_min": alt_min,
        "alt_max": alt_max,
        "bracket_kind": bracket_kind,
        "bracket_damaged": bracket_kind in ("trailing_close", "leading_open"),
        "raw_text": raw,
    }


def check_dual_unit_match(
    primary_val: float,
    primary_unit: str,
    primary_decimals: int,
    alt_val: float,
    alt_unit: str,
    alt_decimals: int = 2,
) -> tuple[bool, str | None]:
    """Cross-check primary vs secondary-unit value within rounding precision."""
    p_u = str(primary_unit or "mm").lower()
    a_u = str(alt_unit or "in").lower()
    if p_u == a_u:
        tol = max(0.6 * (10.0 ** (-max(1, primary_decimals))), 0.6 * (10.0 ** (-max(1, alt_decimals))))
        if abs(float(primary_val) - float(alt_val)) <= tol + 1e-9:
            return True, None
        return False, f"dual-unit mismatch ({primary_val:g} {p_u} != {alt_val:g} {a_u})"

    linear_units = {"mm", "cm", "in"}
    if p_u not in linear_units or a_u not in linear_units:
        return True, None

    def _to_mm(v: float, u: str) -> float:
        if u == "in":
            return float(v) * 25.4
        if u == "cm":
            return float(v) * 10.0
        return float(v)

    if p_u in ("mm", "cm") and a_u == "in":
        val_mm = _to_mm(primary_val, p_u)
        val_in = float(alt_val)
        diff_in = abs(val_mm / 25.4 - val_in)
        p_scale = 10.0 if p_u == "cm" else 1.0
        tol_alt_in = 0.6 * (10.0 ** (-alt_decimals)) if alt_decimals >= 1 else 0.05
        tol_pri_in = (0.55 * (10.0 ** (-primary_decimals)) * p_scale / 25.4) if primary_decimals >= 1 else 0.001
        if diff_in <= (tol_alt_in + tol_pri_in) + 1e-9:
            return True, None
        return False, f"dual-unit mismatch ({primary_val:g} {p_u} != {alt_val:g} {a_u})"

    if p_u == "in" and a_u in ("mm", "cm"):
        val_in = float(primary_val)
        val_mm = _to_mm(alt_val, a_u)
        diff_in = abs(val_mm / 25.4 - val_in)
        a_scale = 10.0 if a_u == "cm" else 1.0
        tol_alt_in = ((0.6 * (10.0 ** (-alt_decimals)) if alt_decimals >= 1 else 0.55) * a_scale) / 25.4
        tol_pri_in = 0.55 * (10.0 ** (-primary_decimals)) if primary_decimals >= 1 else 0.02
        if diff_in <= (tol_alt_in + tol_pri_in) + 1e-9:
            return True, None
        return False, f"dual-unit mismatch ({primary_val:g} {p_u} != {alt_val:g} {a_u})"

    # mm <-> cm
    diff_mm = abs(_to_mm(primary_val, p_u) - _to_mm(alt_val, a_u))
    if diff_mm <= 0.1 + 1e-9:
        return True, None
    return False, f"dual-unit mismatch ({primary_val:g} {p_u} != {alt_val:g} {a_u})"


def _split_inline_dual(norm: str) -> tuple[str, str | None]:
    """Split an inline '[...]' or damaged ' ...]' secondary-unit suffix from a primary callout."""
    # Case 1: complete inline square bracket containing digits e.g. "30.4 [1.20]" or "2X R1 +1.0/-0.5 [.039 +.039/-.019]"
    m_br = re.match(r"^(?P<head>.+?)\s*\[(?P<dual>[^\[\]]*\d[^\[\]]*)\]\s*(?P<tail>.*)$", norm)
    if m_br and m_br.group("head").strip():
        head = m_br.group("head").strip()
        tail = m_br.group("tail").strip()
        # Keep trailing qualifiers/tolerances attached to primary head, keep bracketed dual text
        combined_head = f"{head} {tail}".strip() if tail else head
        if re.search(r"\d", head):
            return combined_head, f"[{m_br.group('dual').strip()}]"

    # Case 2: opening '[' dropped, closing ']' kept after primary e.g. "30.4 20]" or "30.4 1.20]"
    m_dmg = re.match(
        r"^(?P<head>.+?(?:\d|°)(?:\s*(?:[±+\-/]\s*\S+))?)\s+(?P<dual>(?:Ø|R)?\s*(?:\d+(?:\.\d+)?|\.\d+)[^\[\]]*\])$",
        norm,
    )
    if m_dmg and m_dmg.group("head").strip():
        return m_dmg.group("head").strip(), m_dmg.group("dual").strip()

    return norm, None


# ---------------------------------------------------------------------------
# GD&T Feature Control Frame Parser
# ---------------------------------------------------------------------------

_UNRECOG_GDT_EXCLUDE_WORDS_RE = re.compile(
    r"\b(?:SECTION|DETAIL|VIEW|SCALE|SHEET|REV|REVISION|NOTE|NOTES|TYP|TYPICAL|MIN|MAX|"
    r"DEEP|DEPTH|THRU|THROUGH|THK|THICKNESS|REF|UNC|UNF|UNEF|NPT|ISO|ASME|DIN|ANSI|"
    r"ASTM|AISI|SAE|AWG|VAC|VDC|HZ|KW|RPM|MM|CM|INCH|INCHES|IN)\b",
    re.I,
)


def _extract_gdt_dual_and_clean(work: str) -> tuple[str, dict[str, Any] | None]:
    """Strip numeric dual-unit bracket '[...]' from GD&T text without touching '[_]'."""
    m = re.search(r"\[([^\[\]]*\d[^\[\]]*)\]", work)
    if not m:
        return work, None
    dual_raw = "[" + m.group(1).strip() + "]"
    dual_res = parse_dual_token(dual_raw, primary_unit="mm", require_bracket=True)
    cleaned = (work[:m.start()] + " " + work[m.end():]).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned, dual_res


def _parse_gdt_modifiers_and_datums(after_tol: str, raw: str, has_dia: bool) -> tuple[list[str], str | None, list[str], list[str]]:
    modifiers: list[str] = []
    if has_dia:
        modifiers.append("Ø")
    material_cond: str | None = None
    rem_clean = after_tol.replace("|", " ")
    tokens = [tok.strip() for tok in rem_clean.split() if tok.strip()]

    datums: list[str] = []
    extra_tokens: list[str] = []
    for tok in tokens:
        if "Ⓜ" in tok or re.fullmatch(r"\(?M\)?", tok, re.IGNORECASE):
            if "MMC" not in modifiers:
                modifiers.append("MMC")
            if material_cond is None:
                material_cond = "MMC"
            stripped = re.sub(r"Ⓜ|\(M\)", "", tok, flags=re.IGNORECASE).strip()
            if stripped and re.fullmatch(r"[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?", stripped) and stripped not in ("M", "L", "S", "P"):
                datums.append(stripped)
            continue
        if "Ⓛ" in tok or re.fullmatch(r"\(?L\)?", tok, re.IGNORECASE):
            if "LMC" not in modifiers:
                modifiers.append("LMC")
            if material_cond is None:
                material_cond = "LMC"
            stripped = re.sub(r"Ⓛ|\(L\)", "", tok, flags=re.IGNORECASE).strip()
            if stripped and re.fullmatch(r"[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?", stripped) and stripped not in ("M", "L", "S", "P"):
                datums.append(stripped)
            continue
        if "Ⓟ" in tok or re.fullmatch(r"\(?P\)?", tok, re.IGNORECASE):
            if "P" not in modifiers:
                modifiers.append("P")
            stripped = re.sub(r"Ⓟ|\(P\)", "", tok, flags=re.IGNORECASE).strip()
            if stripped and re.fullmatch(r"[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?", stripped) and stripped not in ("M", "L", "S", "P"):
                datums.append(stripped)
            continue
        if "Ⓢ" in tok or re.fullmatch(r"\(?S\)?", tok, re.IGNORECASE):
            if "RFS" not in modifiers:
                modifiers.append("RFS")
            if material_cond is None:
                material_cond = "RFS"
            continue

        tok_up = tok.upper()
        if tok == tok_up and re.fullmatch(r"[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?", tok_up):
            if tok_up not in datums:
                datums.append(tok_up)
        elif re.fullmatch(r"[A-Z](?:-[A-Z])?", tok_up) and tok_up not in ("I", "O", "Q") and tok == tok_up:
            if tok_up not in datums:
                datums.append(tok_up)
        else:
            extra_tokens.append(tok)

    if "Ⓜ" in raw and "MMC" not in modifiers:
        modifiers.append("MMC")
        material_cond = material_cond or "MMC"
    if "Ⓛ" in raw and "LMC" not in modifiers:
        modifiers.append("LMC")
        material_cond = material_cond or "LMC"
    if "Ⓟ" in raw and "P" not in modifiers:
        modifiers.append("P")
    return modifiers, material_cond, datums, extra_tokens


def _parse_unrecognized_symbol_gdt(
    raw: str,
    work_clean: str,
    dual_res: dict[str, Any] | None,
    *,
    default_unit: str = "mm",
) -> dict[str, Any] | None:
    """Detect a GD&T frame candidate whose leading symbol OCR could not recognise (e.g. '00,2 [.008] A')."""
    if any(ch in work_clean for ch in ("±", "°")) or "+/-" in work_clean or "+-" in work_clean:
        return None
    if _UNRECOG_GDT_EXCLUDE_WORDS_RE.search(work_clean):
        return None
    if re.match(r"^(?:\d+\s*[xX×]|[RCM]\s*\d)", work_clean.strip(), re.I):
        return None

    cand = work_clean.strip()
    cand_nopipe = re.sub(r"[|\[\]]", " ", cand)
    cand_nopipe = re.sub(r"\s+", " ", cand_nopipe).strip()
    if not cand_nopipe:
        return None

    # Allow optional unrecognized symbol prefix: punctuation/boxes, 'O'/'D'/'Q' before value
    m_tol = re.match(
        rf"^(?:(?P<garb>[?□▢▭◇▷#*~ODQ])\s*)?(?:(?P<dia>Ø)\s*)?(?P<val>{_NUM})(?P<after>(?:\s+|(?=[ⓂⓁⓅⓈ(A-Z])).*)$",
        cand_nopipe,
    )
    if not m_tol:
        return None

    val_s = m_tol.group("val")
    after_tol = m_tol.group("after") or ""
    tol_val = _to_float(val_s)
    if tol_val <= 0.0:
        return None
    has_dia = bool(m_tol.group("dia"))
    # OCR often glues vertical compartment divider '|' ('1') + 'Ø' ('0') onto '0.1' -> '100.1' or '10.1'
    m_glued_div = re.match(r"^(10|1)(0\.\d+)$", val_s)
    if m_glued_div:
        tol_val = _to_float(m_glued_div.group(2))
        val_s = m_glued_div.group(2)
        if m_glued_div.group(1) == "10":
            has_dia = True
    modifiers, material_cond, datums, extra_tokens = _parse_gdt_modifiers_and_datums(after_tol, raw, has_dia)
    if not datums or len(datums) > 3 or extra_tokens:
        return None

    # Require structural GD&T evidence so bare integers like "10 A" are never misclassified
    has_pipes = "|" in raw
    has_dual = dual_res is not None
    has_mat_cond = material_cond is not None
    has_garbled_lead = bool(m_tol.group("garb")) or bool(re.match(r"^0{2,}(?:\.|,)", re.sub(r"^[|\s]+", "", raw)))
    has_decimal_small_tol = ("." in val_s and tol_val < 10.0)
    if not (has_pipes or has_dual or has_mat_cond or has_garbled_lead or has_decimal_small_tol):
        return None

    notes: list[str] = ["GD&T symbol not recognised"]
    alt_val: float | None = None
    alt_unit: str | None = None
    if dual_res is not None:
        alt_val = dual_res["alt_value"]
        alt_unit = dual_res["alt_unit"]
        if dual_res.get("bracket_damaged"):
            notes.append("dual-dimension bracket partially OCR-damaged")
        ok_dual, mismatch_msg = check_dual_unit_match(
            tol_val,
            default_unit,
            _count_decimals(val_s),
            alt_val,
            alt_unit,
            dual_res["decimals"],
        )
        if not ok_dual and mismatch_msg:
            notes.append(mismatch_msg)

    frame = GDTFrame(
        symbol="?",
        characteristic="unknown",
        value=_round_num(tol_val),
        datums=datums,
        modifiers=modifiers,
        diameter_zone=has_dia,
        material_condition=material_cond,
        raw_text=raw,
        confidence=0.55,
        needs_review=True,
        note="; ".join(notes),
        alt_value=alt_val,
        alt_unit=alt_unit,
    )
    return frame.to_dict()


def parse_gdt_frame(text: str, default_unit: str = "mm") -> dict[str, Any] | None:
    """Parse a GD&T feature control frame into a structured dictionary.

    Supports formats such as:
    - "⊥ Ø0.1 Ⓜ B"
    - "// 0.2 B"
    - "▱ 0.1"
    - "⊕ Ø0.02 A"
    - "| ⊕ | Ø0.05 (M) | A | B | C |"
    - Missed-symbol candidates such as "00,2 [.008] A" (needs_review=True)
    """
    raw = (text or "").strip()
    if not raw:
        return None

    # Normalize OCR confusions minimally without breaking GD&T symbols
    work = raw
    if work.startswith("[") and work.endswith("]"):
        work = work[1:-1].strip()
    work = re.sub(r"(?<=\d)\s*,\s*(?=\d)", ".", work)
    work = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", work)
    work = re.sub(r"(^|[\s\[(|]),(?=\d)", r"\1.", work)
    work = re.sub(r"(^|[\s\[(|])\.\s+(?=\d)", r"\1.", work)
    work = re.sub(r"[⌀ø∅Φφ@]", "Ø", work)
    # Leading 'n' before tolerance float inside GD&T frame
    work = re.sub(r"(?<=[\s|])[nN]\s*(?=\d|\.\d)", "Ø", work)

    # Extract optional dual-unit bracket '[.008]' before datum matching
    work_clean, dual_res = _extract_gdt_dual_and_clean(work)

    matched_symbol: str | None = None
    matched_char: str | None = None
    sym_match_end = 0

    for canon_sym, char_name, _req_datum, patterns in _GDT_SPECS:
        for pat in patterns:
            m = re.search(pat, work_clean, re.IGNORECASE)
            if m:
                # Guard against false-positive em-dash in regular dimension range "10 — 20"
                if canon_sym == "—" and re.search(r"\d\s*\u2014\s*\d", work_clean):
                    continue
                matched_symbol = canon_sym
                matched_char = char_name
                sym_match_end = m.end()
                break
        if matched_symbol:
            break

    if not matched_symbol or not matched_char:
        return _parse_unrecognized_symbol_gdt(raw, work_clean, dual_res, default_unit=default_unit)

    # Tolerance value (after symbol, optionally preceded by Ø)
    tail = work_clean[sym_match_end:]
    tol_m = re.search(rf"(?:(Ø)\s*)?({_NUM})", tail)
    if not tol_m:
        # Try whole string if keyword was elsewhere
        tol_m = re.search(rf"(?:(Ø)\s*)?({_NUM})", work_clean)
        if not tol_m:
            return None
        after_tol = work_clean[tol_m.end():]
    else:
        after_tol = tail[tol_m.end():]

    has_dia = bool(tol_m.group(1))
    val_raw_s = tol_m.group(2)
    tol_val = _to_float(val_raw_s)
    m_glued_div2 = re.match(r"^(10|1)(0\.\d+)$", val_raw_s)
    if m_glued_div2:
        tol_val = _to_float(m_glued_div2.group(2))
        if m_glued_div2.group(1) == "10":
            has_dia = True
    modifiers, material_cond, datums, _ = _parse_gdt_modifiers_and_datums(after_tol, raw, has_dia)

    conf = 0.95
    needs_review = False
    notes: list[str] = []
    if "@" in raw or re.search(r"(?<=[\s|])[nN]\s*(?=\d|\.\d)", raw):
        conf = 0.80
        needs_review = True
        notes.append("OCR diameter symbol normalized in GD&T frame")

    alt_val: float | None = None
    alt_unit: str | None = None
    if dual_res is not None:
        alt_val = dual_res["alt_value"]
        alt_unit = dual_res["alt_unit"]
        ok_dual, mismatch_msg = check_dual_unit_match(
            tol_val,
            default_unit,
            _count_decimals(tol_m.group(2)),
            alt_val,
            alt_unit,
            dual_res["decimals"],
        )
        if not ok_dual and mismatch_msg:
            conf = min(conf, 0.70)
            needs_review = True
            notes.append(mismatch_msg)

    frame = GDTFrame(
        symbol=matched_symbol,
        characteristic=matched_char,
        value=_round_num(tol_val),
        datums=datums,
        modifiers=modifiers,
        diameter_zone=has_dia,
        material_condition=material_cond,
        raw_text=raw,
        confidence=conf,
        needs_review=needs_review,
        note="; ".join(notes) if notes else None,
        alt_value=alt_val,
        alt_unit=alt_unit,
    )
    return frame.to_dict()


# ---------------------------------------------------------------------------
# Dimension Parser
# ---------------------------------------------------------------------------

def _extract_tolerance_from_tail(
    tail: str,
    nominal: float,
) -> tuple[float | None, float | None, bool, str | None, bool]:
    """Parse tolerance specification from the suffix after the nominal number.

    Returns:
        (tol_plus, tol_minus, has_explicit_tol, extra_note, is_max_or_min)
    """
    t = tail.strip()
    if not t:
        return None, None, False, None, False

    # 1. Symmetric: ±0.2 or ±0.20°
    m_sym = re.match(rf"^±\s*({_NUM})\s*(?:°|DEG)?$", t, re.IGNORECASE)
    if m_sym:
        tv = _to_float(m_sym.group(1))
        return _round_num(tv), _round_num(tv), True, None, False

    # 2. Stacked bilateral/unilateral: +0.2/0, +0/-0.5, +0.2 -0.5, -0.1/-0.3, +0.3/+0.1
    m_stack = re.match(
        rf"^({_ZERO_OR_SIGNED})\s*(?:°|DEG)?\s*(?:/|\s)\s*({_ZERO_OR_SIGNED})\s*(?:°|DEG)?$",
        t,
        re.IGNORECASE,
    )
    if m_stack:
        s1_raw = m_stack.group(1).replace(" ", "")
        s2_raw = m_stack.group(2).replace(" ", "")
        s1 = _to_float(s1_raw)
        s2 = _to_float(s2_raw)
        upper = max(s1, s2)
        lower = min(s1, s2)
        return _round_num(upper), _round_num(-lower), True, None, False

    # 3. Single unilateral signed: +0.2 or -0.5
    m_single = re.match(rf"^({_SIGNED_NUM})\s*(?:°|DEG)?$", t, re.IGNORECASE)
    if m_single:
        s1 = _to_float(m_single.group(1).replace(" ", ""))
        upper = max(s1, 0.0)
        lower = min(s1, 0.0)
        return _round_num(upper), _round_num(-lower), True, None, False

    # 4. MAX / MIN only
    if re.fullmatch(r"MAX(?:IMUM)?\.?", t, re.IGNORECASE):
        return 0.0, _round_num(nominal), True, "MAX limit only (min=0)", True
    if re.fullmatch(r"MIN(?:IMUM)?\.?", t, re.IGNORECASE):
        return None, 0.0, True, "MIN limit only (upper unbounded)", True

    return None, None, False, None, False


_ISO_FIT_PAIR_RE = r"(?:[A-Za-z]{1,2}\d{1,2}\s*/\s*[A-Za-z]{1,2}\d{1,2})"
_ISO_FIT_SINGLE_RE = r"(?:[Hh](?:1[0-2]|[4-9])|[Gg][4-9]|[Ff][5-9]|[Ee][6-9]|[Dd][7-9]|[Jj][Ss]?[4-9]|[Kk][4-9]|[Mm][4-9]|[Nn][4-9]|[Pp][4-9]|[RrSs][5-8])"
_ISO_FIT_TAIL_RE = re.compile(
    rf"(?:\(\s*({_ISO_FIT_PAIR_RE}|[A-Za-z]{{1,2}}\d{{1,2}})\s*\)|\b({_ISO_FIT_PAIR_RE}|{_ISO_FIT_SINGLE_RE}))\s*$"
)
_ISO_286_SINGLE_CODE_RE = re.compile(r"^([A-Za-z]{1,2})(\d{1,2})$")


def _is_verified_iso_286_diameter_fit(
    fit_class: str | None,
    *,
    had_parens: bool = False,
    has_explicit_tol: bool = False,
) -> bool:
    """Return True only when an ISO 286 fit class provides solid evidence of a cylindrical fit."""
    if not fit_class:
        return False
    fc = re.sub(r"\s+", "", fit_class.strip())
    if "/" in fc:
        parts = fc.split("/")
        return len(parts) == 2 and all(
            bool(_ISO_286_SINGLE_CODE_RE.match(p)) and 4 <= int(_ISO_286_SINGLE_CODE_RE.match(p).group(2)) <= 11  # type: ignore[union-attr]
            for p in parts
        )
    m = _ISO_286_SINGLE_CODE_RE.match(fc)
    if not m:
        return False
    band, grade_s = m.group(1), m.group(2)
    grade = int(grade_s)
    if not (4 <= grade <= 11):
        return False
    # Cylindrical shaft/hole ISO 286 tolerance bands (precision IT4..IT8, or IT9 when explicitly paired/toleranced & parenthesized)
    cyl_bands = {"e", "f", "g", "h", "js", "k", "m", "n", "p", "r", "s", "E", "F", "G", "H", "JS", "K", "M"}
    if band not in cyl_bands:
        return False
    if grade <= 8:
        return True
    return had_parens and has_explicit_tol
_LEADING_DOT_NOMINAL_RE = re.compile(
    r"^(?:(?:BLIND\s+)?(?:Ø|DIA\.?|PHI\.?|R|RAD\.?|CHAMFER|CH|C|THICKNESS|THK|↓|↧)\s*)*\.\d+",
    re.IGNORECASE,
)


def _detect_unit(raw_clean: str, is_angle: bool, default_unit: str, force_unit: str | None) -> tuple[str, str]:
    """Detect explicit unit suffix or inch leading-dot nominal convention.

    Returns (text_without_unit_suffix, unit).
    """
    if is_angle:
        return raw_clean, "deg"

    # Strip explicit trailing unit words (require boundary so e.g. MIN is not split into M + IN)
    m_in = re.match(r"^(.*?)(?:(?<![A-Za-z])\s*(?:INCHES|INCH|IN\.?)|\s*\")\s*$", raw_clean, re.IGNORECASE)
    if m_in and m_in.group(1).strip():
        return m_in.group(1).strip(), "in"

    m_mm = re.match(r"^(.*?)(?<![A-Za-z])\s*(?:MILLIMETERS|MILLIMETRES|MM\.?)\s*$", raw_clean, re.IGNORECASE)
    if m_mm and m_mm.group(1).strip():
        return m_mm.group(1).strip(), "mm"

    m_cm = re.match(r"^(.*?)(?<![A-Za-z])\s*CM\.?\s*$", raw_clean, re.IGNORECASE)
    if m_cm and m_cm.group(1).strip():
        return m_cm.group(1).strip(), "cm"

    if force_unit:
        return raw_clean, force_unit

    # ASME Y14.5 inch convention: only an explicit leading-zero-less NOMINAL (e.g. ".250 ±.005", "Ø.500")
    # overrides a metric default_unit. Trailing leading-dot tolerance/fit text (e.g. "85 +.0013/+.0006 (m6)")
    # on a metric nominal must preserve default_unit instead of multiplying nominal by 25.4.
    if _LEADING_DOT_NOMINAL_RE.match(raw_clean.strip()):
        return raw_clean, "in"

    return raw_clean, default_unit


_PART_NUMBER_DASH_RE = re.compile(
    r"^(?:\d{5,}\s*[-–—]\s*\d+(?:\s*[-–—]\s*\d+)*|\d+\s*[-–—]\s*0\d+(?:\s*[-–—]\s*\d+)*|\d+(?:\s*[-–—]\s*\d+){2,})$"
)


def _try_split_depth_pair(body: str) -> tuple[str, float, str, str] | None:
    """Heuristically split hole/diameter callouts whose depth symbol was dropped or mangled by OCR.

    Handles forms such as:
    - "Ø2.000V2.000" / "Ø12.5 v 8.0" (depth symbol ↧ OCR'd as V)
    - "Ø1.000 1.500" / "Ø1.250 .250" (depth symbol ↧ dropped, space kept)
    - "Ø1.00010.000" / "Ø1.250.250" / "Ø1.0001.500" (concatenated decimal floats)
    Returns (main_part_str, depth_value, depth_raw_str, reason) or None.
    """
    b = body.strip()
    if any(sym in b for sym in ("±", "+", "/", "°")):
        return None
    if re.search(r"\b(?:MAX|MIN|DEEP|DEPTH|TYP|THRU|THROUGH)\b", b, re.IGNORECASE):
        return None

    # 1. Explicit OCR depth glyph confusion ('V'/'v'/'↓'/'↧') between two numeric values
    m_v = re.match(rf"^((?:Ø|R)?\s*{_NUM})\s*[Vv↓↧]\s*({_NUM})$", b)
    if m_v:
        depth_raw = m_v.group(2).strip()
        dval = _to_float(depth_raw)
        if dval > 0:
            return (
                m_v.group(1).strip(),
                _round_num(dval),
                depth_raw,
                f"hole/depth pair split at OCR depth separator (depth={_round_num(dval):g})",
            )

    # 2. Space-separated decimal pair (e.g. "Ø1.000 1.500" or "Ø1.250 .250")
    m_sp = re.match(r"^((?:Ø|R)?\s*(?:\d+\.\d+|\.\d+))\s+(\d*\.\d+)$", b)
    if m_sp:
        depth_raw = m_sp.group(2).strip()
        dval = _to_float(depth_raw)
        if dval > 0:
            return (
                m_sp.group(1).strip(),
                _round_num(dval),
                depth_raw,
                f"hole/depth pair split across whitespace (depth={_round_num(dval):g})",
            )

    # 3. Concatenated decimal floats (e.g. "Ø1.00010.000", "Ø1.0001.500", "Ø1.250.250")
    # Evaluate split points k=1..len(mid) uniformly (including k=len(mid) for leading-dot ".250")
    m_glue = re.match(r"^((?:Ø|R)?\s*\d+)\.(\d+)\.(\d+)$", b)
    if m_glue:
        head_pfx, mid, rfrac = m_glue.groups()
        best: tuple[tuple[int, int, int, int], str, float, str] | None = None
        for k in range(1, len(mid) + 1):
            lfrac = mid[:k]
            rint = mid[k:]
            # Disqualify zero-padded depth integers like "010" unless single digit "0"
            if len(rint) > 1 and rint.startswith("0"):
                continue
            depth_raw = f".{rfrac}" if rint == "" else f"{rint}.{rfrac}"
            dval = _to_float(depth_raw)
            if dval <= 0:
                continue
            eq_prec = 1 if len(lfrac) == len(rfrac) else 0
            common_prec = 1 if len(lfrac) in (2, 3) else 0
            has_rint = 1 if rint != "" else 0
            nonzero_rint = 1 if rint != "0" else 0
            score = (eq_prec, common_prec, nonzero_rint, has_rint)
            cand_main = f"{head_pfx}.{lfrac}"
            if best is None or score > best[0]:
                best = (score, cand_main, _round_num(dval), depth_raw)
        if best is not None:
            _, cand_main, dval, depth_raw = best
            return (
                cand_main,
                dval,
                depth_raw,
                f"concatenated hole/depth pair split heuristically (depth={dval:g})",
            )

    return None


def _extract_suffix_qualifiers(tail: str, qty: int) -> tuple[str, int, bool, list[str]]:
    """Strip recognized trailing CAD hole/callout qualifiers without discarding tolerance tails."""
    t = tail.strip()
    notes: list[str] = []
    thru = False
    new_qty = qty

    m_sq = re.search(r"\b(\d+)\s*[xX×]\b", t)
    if m_sq:
        if new_qty == 1:
            new_qty = int(m_sq.group(1))
        t = (t[:m_sq.start()] + " " + t[m_sq.end():]).strip()

    if re.search(r"\b(?:THRU|THROUGH)\b", t, re.IGNORECASE):
        thru = True
        notes.append("through")
        t = re.sub(r"\b(?:THRU|THROUGH)\b\.?", " ", t, flags=re.IGNORECASE).strip()

    if re.search(r"\bTYP(?:ICAL)?\b", t, re.IGNORECASE):
        notes.append("typical")
        t = re.sub(r"\bTYP(?:ICAL)?\b\.?", " ", t, flags=re.IGNORECASE).strip()

    # Compound spotface / counterbore / countersink trailing qualifiers (e.g. "⌴ Ø64 SF ↧ 3", "Q 64 SF 3")
    m_comp = re.match(
        r"^(?P<sym>[⌴⌵]|CBORE|C/?BORE|CSK|C/?SINK|SF|SPOT\s*FACE)?\s*"
        r"(?:[ØQ]|DIA\.?)?\s*(?P<dia>\d+(?:\.\d+)?)\s*"
        r"(?P<kw>SF|SPOT\s*FACE|CBORE|C/?BORE|CSK|C/?SINK)\s*"
        r"(?:(?:[↓↧]|DEPTH|DP\.?)\s*)?(?P<dep>\d+(?:\.\d+)?)?$"
        r"|^(?P<sym2>[⌴⌵])\s*(?:[ØQ]|DIA\.?)?\s*(?P<dia2>\d+(?:\.\d+)?)\s*"
        r"(?:(?:[↓↧]|DEPTH|DP\.?)\s*(?P<dep2>\d+(?:\.\d+)?))?$",
        t,
        re.IGNORECASE,
    )
    if m_comp:
        # Prefer the keyword (SF/CBORE/CSK) over the leading symbol (⌴/⌵) when both
        # appear, because "⌴ Ø64 SF ↧ 3" means the ⌴ symbol introduces the counterbore
        # diameter while SF explicitly names it as a spotface.
        kw_tag = (m_comp.group("kw") or "").upper()
        sym_tag = (kw_tag or m_comp.group("sym") or m_comp.group("sym2") or "").upper()
        dia_s = m_comp.group("dia") or m_comp.group("dia2")
        dep_s = m_comp.group("dep") or m_comp.group("dep2")
        feat_lbl = "countersink" if ("CSK" in sym_tag or "SINK" in sym_tag or "⌵" in sym_tag) else (
            "spotface" if ("SF" in sym_tag or "SPOT" in sym_tag) else "counterbore"
        )
        desc = f"{feat_lbl} Ø{dia_s}" + (f" depth {dep_s}" if dep_s else "")
        notes.append(desc)
        t = ""

    t = re.sub(r"\s+", " ", t).strip(" ,;")
    return t, new_qty, thru, notes


def parse_dimension(
    text: str,
    default_unit: str = "mm",
    general_tolerance: GeneralToleranceLookup | None = None,
    *,
    force_unit: str | None = None,
) -> dict[str, Any] | None:
    """Parse a single OCR/PDF dimension string into a structured dictionary.

    Handles quantities ('2x'), diameter OCR confusions ('n17.5', leading '0'->'Ø'),
    ± confusions ('t', '+-', '+/-'), stacked tolerances ('+0.2/0', '+0.2 -0.5'),
    limit forms ('10.3/10.5'), MAX/MIN, reference brackets ('(42.15)'), chamfers,
    depths, thickness callouts, concatenated hole+depth pairs, angles,
    leading-dot inch values ('.250 ±.005'), and general tolerance fallback.
    """
    raw = (text or "").strip()
    if not raw:
        return None

    # Do not accidentally parse a GD&T frame as a plain dimension
    if parse_gdt_frame(raw, default_unit=default_unit) is not None:
        return None

    norm, norm_notes, penalty = _normalize_ocr_text(raw)
    if not norm:
        return None

    # Reject dates (e.g. "04/02/12") and percentage expressions (e.g. "450%", "2X 38.2%") before numeric rules
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", norm) or re.fullmatch(r"(?:\d+\s*[xX×]\s*)?\d+(?:[.,]\d+)?\s*%", norm):
        return None

    # Check reference dimension in parentheses e.g. "(42.15)" or "(Ø20)"
    is_reference = False
    if norm.startswith("(") and norm.endswith(")"):
        is_reference = True
        norm = norm[1:-1].strip()
    elif re.search(r"\bREF\.?$", norm, re.IGNORECASE):
        is_reference = True
        norm = re.sub(r"\bREF\.?$", "", norm, flags=re.IGNORECASE).strip()

    if not norm:
        return None

    # Extract inline dual-dimension '[...]' (or damaged ' ...]') before primary unit detection
    norm, inline_dual_raw = _split_inline_dual(norm)

    # Reject dash-delimited drawing/part numbers (e.g. "5710157-01000", "9611104-01000")
    if _PART_NUMBER_DASH_RE.fullmatch(norm):
        return None

    # Prefix quantity: "2x", "4X", "2 x", "2×"
    qty = 1
    m_qty = re.match(r"^(\d+)\s*[xX×]\s*(.+)$", norm)
    if m_qty:
        qty = int(m_qty.group(1))
        norm = m_qty.group(2).strip()

    extra_notes = list(norm_notes)
    force_needs_review = False
    depth_val: float | None = None
    is_thickness = False
    thru = False

    # Heuristic OCR leading '0' directly before non-zero digit -> Ø (e.g. "08 4X THRU", "01.250", "020")
    if re.match(r"^0(?=[1-9])", norm):
        norm = "Ø" + norm[1:]
        penalty += 0.20
        force_needs_review = True
        extra_notes.append("leading '0' heuristically interpreted as Ø")

    # Check if angle
    is_angle_hint = "°" in norm or bool(re.search(r"\bDEG(?:REES?)?\b", norm, re.IGNORECASE))
    # Chamfers contain "°" AND a linear chamfer leg size -> unit is linear, not deg
    is_chamfer_hint = bool(
        re.match(rf"^(?:{_NUM})\s*°\s*[/xX×]\s*(?:{_NUM})", norm)
        or re.match(rf"^(?:{_NUM})\s*[xX×]\s*(?:{_NUM})\s*°", norm)
        or re.match(rf"^(?:CHAMFER|CH|C)\s*(?:{_NUM})", norm, re.IGNORECASE)
    )

    body, unit = _detect_unit(norm, is_angle_hint and not is_chamfer_hint, default_unit, force_unit)

    dim_type = "linear"
    nominal: float | None = None
    decimals = 0
    tol_plus: float | None = None
    tol_minus: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    has_tol = False
    chamfer_angle: float | None = None
    thread_designation: str | None = None
    pitch_val: float | None = None
    pitch_circle_diameter_val: float | None = None
    hole_diameter_val: float | None = None
    thread_standard_val: str | None = None
    thread_class_val: str | None = None
    thread_type_val: str | None = None
    handedness_val: str = "unspecified"
    tpi_val: float | None = None

    # -----------------------------------------------------------------------
    # Pattern 1: Chamfer (e.g. "45° / 0.5", "0.5 x 45°", "C2", "CHAMFER 0.5 x 45°")
    # -----------------------------------------------------------------------
    m_ch1 = re.match(rf"^(?:CHAMFER\s*)?({_NUM})\s*°\s*[/xX×]\s*({_NUM})(.*)$", body, re.IGNORECASE)
    m_ch2 = re.match(rf"^(?:CHAMFER\s*)?({_NUM})\s*[xX×]\s*(?:{_NUM})\s*°(.*)$", body, re.IGNORECASE)
    m_ch3 = re.match(rf"^(?:CHAMFER|CH|C)\s*({_NUM})(.*)$", body, re.IGNORECASE)

    if m_ch1:
        dim_type = "chamfer"
        chamfer_angle = _to_float(m_ch1.group(1))
        val_s = m_ch1.group(2)
        tail = m_ch1.group(3)
        nominal = _to_float(val_s)
        decimals = _count_decimals(val_s)
        extra_notes.append(f"chamfer {chamfer_angle:g}°")
    elif m_ch2:
        m_ch2_parts = re.match(rf"^(?:CHAMFER\s*)?({_NUM})\s*[xX×]\s*({_NUM})\s*°(.*)$", body, re.IGNORECASE)
        assert m_ch2_parts is not None
        dim_type = "chamfer"
        val_s = m_ch2_parts.group(1)
        chamfer_angle = _to_float(m_ch2_parts.group(2))
        tail = m_ch2_parts.group(3)
        nominal = _to_float(val_s)
        decimals = _count_decimals(val_s)
        extra_notes.append(f"chamfer {chamfer_angle:g}°")
    elif m_ch3 and not re.match(r"^CM\b", body, re.IGNORECASE):
        dim_type = "chamfer"
        val_s = m_ch3.group(1)
        tail = m_ch3.group(2)
        m_ang_t = re.match(rf"^\s*[xX×]\s*({_NUM})\s*°?(.*)$", tail)
        if m_ang_t:
            chamfer_angle = _to_float(m_ang_t.group(1))
            tail = m_ang_t.group(2)
            extra_notes.append(f"chamfer {chamfer_angle:g}°")
        nominal = _to_float(val_s)
        decimals = _count_decimals(val_s)
    else:
        tail = ""

    # -----------------------------------------------------------------------
    # Pattern 1b: Metric & Unified/Pipe Threads (e.g. "M10x1.5", ".375-16 UNC-2B")
    # -----------------------------------------------------------------------
    if nominal is None:
        m_bsp = re.match(
            rf"^[GgRrM]\s*(\d+(?:\.\d+)?|\d+\s*/\s*\d+)\s*(BSP[PF]?|BSP|G)\b(?:\s*[-–]\s*(LH|RH))?(.*)$",
            body,
            re.IGNORECASE,
        )
        if m_bsp:
            dia_s, standard_s, hand_s, th_tail = m_bsp.groups()
            if "/" in dia_s:
                n_s, d_s = [p.strip() for p in dia_s.split("/", 1)]
                nominal = _round_num(float(n_s) / float(d_s)) if float(d_s) > 0 else _to_float(n_s)
            else:
                nominal = _to_float(dia_s)
            dim_type = "thread"
            thread_standard_val = standard_s.upper()
            thread_class_val = None
            handedness_val = hand_s.upper() if hand_s else "unspecified"
            thread_type_val = "internal" if re.search(r"\b(?:INTERNAL|TAPPED|HOLE|THRU|BLIND)\b", th_tail or "", re.I) else "unspecified"
            pitch_val = None
            thread_designation = f"G{dia_s}" + (f" {standard_s.upper()}" if standard_s else "")
            has_tol = True
            tail = (th_tail or "").strip()
            extra_notes.append(f"thread {thread_designation}")
        m_mth = re.match(
            rf"^(M|m)\s*(?=\d)({_NUM})(?:\s*[xX×]\s*({_NUM}))?(?:\s*[-–]\s*([1-9][A-Za-z](?:[1-9][A-Za-z])?))?(?:\s+(.*)|$)$",
            body,
            re.IGNORECASE,
        )
        if m_mth and m_mth.group(1) == "m" and not (
            m_mth.group(3) is not None
            or m_mth.group(4) is not None
            or re.search(r"\b(?:TAP|THREAD|THRU|THROUGH|INTERNAL|EXTERNAL|LH|RH)\b", m_mth.group(5) or "", re.I)
        ):
            m_mth = None
        m_uth = re.match(
            rf"^(\d+\s*/\s*\d+|{_NUM})\s*[-–]\s*(\d+(?:\.\d+)?)\s*(UNC|UNF|UNEF|UNS|NPT|NPTF|BSP[PF]?|BSW)\b(?:\s*[-–]\s*([123][AB]\b|LH|RH))?(.*)$",
            body,
            re.IGNORECASE,
        )
        if m_mth and (_to_float(m_mth.group(2)) <= 200.0 or m_mth.group(3) is not None):
            _, d_s, p_s, cls_s, th_tail = m_mth.groups()
            dim_type = "thread"
            thread_standard_val = "metric"
            if cls_s and cls_s.upper() in ("LH", "RH"):
                thread_class_val = None
            else:
                thread_class_val = cls_s.upper() if cls_s else None
            thread_type_val = "internal" if re.search(r"\b(?:INTERNAL|TAPPED|HOLE|THRU|BLIND)\b", th_tail or "", re.I) else (
                "external" if re.search(r"\b(?:EXTERNAL|SHAFT|STUD|BOLT)\b", th_tail or "", re.I) else "unspecified"
            )
            handedness_val = "LH" if re.search(r"\b(?:LH|LEFT\s*HAND)\b", th_tail or "", re.I) else (
                "RH" if re.search(r"\b(?:RH|RIGHT\s*HAND)\b", th_tail or "", re.I) else "unspecified"
            )
            unit = force_unit or "mm"
            nominal = _to_float(d_s)
            decimals = _count_decimals(d_s)
            pitch_val = _to_float(p_s) if p_s else None
            thread_designation = f"M{d_s}" + (f"x{p_s}" if p_s else "") + (f"-{cls_s}" if cls_s else "")
            has_tol = True
            tail = (th_tail or "").strip()
            extra_notes.append(f"thread {thread_designation}")
        elif m_uth:
            dia_s, tpi_s, series_s, cls_s, th_tail = m_uth.groups()
            dim_type = "thread"
            series_upper = series_s.upper()
            thread_standard_val = series_upper
            if cls_s and cls_s.upper() in ("LH", "RH"):
                thread_class_val = None
            else:
                thread_class_val = cls_s.upper() if cls_s else None
            thread_type_val = "internal" if re.search(r"\b(?:INTERNAL|TAPPED|HOLE|THRU|BLIND)\b", th_tail or "", re.I) else (
                "external" if re.search(r"\b(?:EXTERNAL|SHAFT|STUD|BOLT)\b", th_tail or "", re.I) else "unspecified"
            )
            handedness_val = (
                "LH" if (cls_s and cls_s.upper() == "LH") or re.search(r"\b(?:LH|LEFT\s*HAND)\b", th_tail or "", re.I)
                else "RH" if re.search(r"\b(?:RH|RIGHT\s*HAND)\b", th_tail or "", re.I)
                else ("RH" if series_upper in ("UNC", "UNF", "UNEF", "UNS", "NPT", "NPTF", "BSW", "BSP", "BSPP", "BSPF") else "unspecified")
            )
            if "/" in dia_s:
                n_s, d_den = [p.strip() for p in dia_s.split("/", 1)]
                nominal = _round_num(float(n_s) / float(d_den)) if float(d_den) > 0 else _to_float(n_s)
                decimals = 4
            else:
                nominal = _to_float(dia_s)
                decimals = _count_decimals(dia_s)
            tpi_v = _to_float(tpi_s)
            pitch_val = _round_num(1.0 / tpi_v) if tpi_v and tpi_v > 0 else None
            tpi_val = tpi_v
            unit = force_unit or ("in" if ("/" in dia_s or "." in dia_s or nominal < 4.0) else default_unit)
            thread_designation = f"{dia_s}-{tpi_s} {series_s.upper()}" + (f"-{cls_s.upper()}" if cls_s else "")
            has_tol = True
            tail = (th_tail or "").strip()
            extra_notes.append(f"thread {thread_designation}")

    # -----------------------------------------------------------------------
    # Pattern 2: Depth & Thickness (e.g. "↓15", "15 DEEP", "THICKNESS 10")
    # -----------------------------------------------------------------------
    if nominal is None:
        m_dep1 = re.match(rf"^(?:[↓↧]|DEPTH\b|DP\b)\s*({_NUM})(.*)$", body, re.IGNORECASE)
        m_dep2 = re.match(rf"^({_NUM})\s*(?:DEEP|DEPTH)\b(.*)$", body, re.IGNORECASE)
        m_thk1 = re.match(rf"^(?:WALL\s+)?(?:THICKNESS|THK\.?)\s*[:=]?\s*({_NUM})(.*)$", body, re.IGNORECASE)
        m_thk2 = re.match(rf"^({_NUM})\s*(?:THICKNESS|THK\.?)\b(.*)$", body, re.IGNORECASE)
        if m_dep1 and not re.match(r"^\s*°", m_dep1.group(2) or ""):
            dim_type = "depth"
            val_s, tail = m_dep1.group(1), m_dep1.group(2)
            nominal = _to_float(val_s)
            decimals = _count_decimals(val_s)
        elif m_dep2:
            dim_type = "depth"
            val_s, tail = m_dep2.group(1), m_dep2.group(2)
            nominal = _to_float(val_s)
            decimals = _count_decimals(val_s)
        elif m_thk1:
            dim_type = "linear"
            is_thickness = True
            val_s, tail = m_thk1.group(1), m_thk1.group(2)
            nominal = _to_float(val_s)
            decimals = _count_decimals(val_s)
            extra_notes.append("thickness")
        elif m_thk2:
            dim_type = "linear"
            is_thickness = True
            val_s, tail = m_thk2.group(1), m_thk2.group(2)
            nominal = _to_float(val_s)
            decimals = _count_decimals(val_s)
            extra_notes.append("thickness")

    # -----------------------------------------------------------------------
    # Pattern 2b: Concatenated / OCR-split hole + depth pair (e.g. "Ø1.00010.000", "Ø1.250.250", "Ø2.000V2.000")
    # -----------------------------------------------------------------------
    if nominal is None:
        split_res = _try_split_depth_pair(body)
        if split_res is not None:
            body, depth_val, depth_raw, split_reason = split_res
            if depth_raw.startswith(".") and not force_unit and unit == "mm":
                unit = "in"
            penalty += 0.18
            force_needs_review = True
            extra_notes.append(split_reason)

    # -----------------------------------------------------------------------
    # Pattern 3: Limit form (e.g. "10.3/10.5", "Ø24.8/25.0", "10.3 - 10.5")
    # -----------------------------------------------------------------------
    if nominal is None:
        m_lim = re.match(
            rf"^(?:(Ø|DIA\.?|PHI\.?)|(R|RAD\.?))?\s*({_NUM})\s*(?:/|[-–—])\s*(?:Ø|DIA\.?|PHI\.?|R|RAD\.?)?\s*({_NUM})\s*(°|DEG)?$",
            body,
            re.IGNORECASE,
        )
        if m_lim:
            is_dia, is_rad, v1_s, v2_s, deg_s = m_lim.groups()
            v1, v2 = _to_float(v1_s), _to_float(v2_s)
            # Distinguish limit form from unrelated fractions or dates: bounds within reasonable factor
            lo, hi = min(v1, v2), max(v1, v2)
            if hi > 0 and (lo == hi or (lo > 0 and hi / lo <= 2.5)):
                if deg_s:
                    dim_type = "angle"
                    unit = "deg"
                elif is_dia:
                    dim_type = "diameter"
                elif is_rad:
                    dim_type = "radius"
                else:
                    dim_type = "linear"
                nominal = _round_num((lo + hi) / 2.0)
                decimals = max(_count_decimals(v1_s), _count_decimals(v2_s))
                tol_plus = _round_num(hi - nominal)
                tol_minus = _round_num(nominal - lo)
                min_val = _round_num(lo)
                max_val = _round_num(hi)
                has_tol = True
                extra_notes.append(f"limit form {lo:g}/{hi:g}")

    # -----------------------------------------------------------------------
    # Pattern 4b: Pitch circle diameter / bolt-circle pattern
    # -----------------------------------------------------------------------
    if nominal is None:
        m_pcd_a = re.match(
            rf"^(?:(?:Ø|DIA\.?|PHI\.?|Q)\s*)?({_NUM})\s*(?:ON\s*)?PCD\s*({_NUM})(.*)$",
            body,
            re.IGNORECASE,
        )
        m_pcd_b = re.match(
            rf"^PCD\s*({_NUM})\s*(?:(?:Ø|DIA\.?|PHI\.?|Q)\s*)?({_NUM})(.*)$",
            body,
            re.IGNORECASE,
        )
        if m_pcd_a:
            hole_s, pcd_s, tail = m_pcd_a.groups()
            hole_diameter_val = _to_float(hole_s)
            pitch_circle_diameter_val = _to_float(pcd_s)
            nominal = pitch_circle_diameter_val
            decimals = _count_decimals(pcd_s)
            dim_type = "pitch_circle_diameter"
            extra_notes.append(f"hole Ø{hole_s} on PCD Ø{pcd_s}")
        elif m_pcd_b:
            pcd_s, hole_s, tail = m_pcd_b.groups()
            pitch_circle_diameter_val = _to_float(pcd_s)
            hole_diameter_val = _to_float(hole_s)
            nominal = pitch_circle_diameter_val
            decimals = _count_decimals(pcd_s)
            dim_type = "pitch_circle_diameter"
            extra_notes.append(f"hole Ø{hole_s} on PCD Ø{pcd_s}")

    # -----------------------------------------------------------------------
    # Pattern 4: Angle (e.g. "26.57° ±0.20°", "45 DEG ±1 DEG")
    # -----------------------------------------------------------------------
    if nominal is None:
        m_ang = re.match(rf"^({_NUM})\s*(?:°|DEG(?:REES?)?)\s*(.*)$", body, re.IGNORECASE)
        if m_ang:
            dim_type = "angle"
            unit = "deg"
            val_s, tail = m_ang.group(1), m_ang.group(2)
            nominal = _to_float(val_s)
            decimals = _count_decimals(val_s)

    # -----------------------------------------------------------------------
    # Pattern 5: Diameter / Radius / Linear
    # -----------------------------------------------------------------------
    if nominal is None:
        m_blind_dia = re.match(rf"^BLIND\s+(?:Ø|DIA\.?|PHI\.?)\s*({_NUM})(.*)$", body, re.IGNORECASE)
        m_dia = re.match(rf"^(?:Ø|DIA\.?|PHI\.?)\s*({_NUM})(.*)$", body, re.IGNORECASE)
        m_rad = re.match(rf"^(?:R|RAD\.?)\s*({_NUM})(.*)$", body, re.IGNORECASE)
        m_lin = re.match(rf"^({_NUM})(.*)$", body)
        if m_blind_dia:
            dim_type = "diameter"
            val_s, tail = m_blind_dia.group(1), m_blind_dia.group(2)
            nominal = _to_float(val_s)
            decimals = _count_decimals(val_s)
            extra_notes.append("blind hole")
        elif m_dia:
            dim_type = "diameter"
            val_s, tail = m_dia.group(1), m_dia.group(2)
            nominal = _to_float(val_s)
            decimals = _count_decimals(val_s)
        elif m_rad:
            dim_type = "radius"
            val_s, tail = m_rad.group(1), m_rad.group(2)
            nominal = _to_float(val_s)
            decimals = _count_decimals(val_s)
        elif m_lin:
            dim_type = "linear"
            val_s, tail = m_lin.group(1), m_lin.group(2)
            nominal = _to_float(val_s)
            decimals = _count_decimals(val_s)

    if nominal is None:
        return None

    # Parse trailing callout qualifiers ("4X", "THRU", "TYP") cleanly before tolerance parsing
    if tail:
        tail, qty, thru, q_notes = _extract_suffix_qualifiers(tail, qty)
        extra_notes.extend(q_notes)
        if dim_type == "linear" and thru and any(
            k in " ".join(q_notes).lower() for k in ("spotface", "counterbore", "countersink")
        ):
            dim_type = "diameter"

    # Preserve explicit blind-hole depth callouts instead of treating depth text as
    # generic unparsed suffix noise. Only positive explicit depths are accepted.
    if tail:
        m_depth_tail = re.search(
            rf"\b(?:DP|DEPTH|DEEP|LENGTH|LEN)\s*[:=]?\s*({_NUM})(.*)$",
            tail,
            re.IGNORECASE,
        )
        if m_depth_tail:
            parsed_depth = _to_float(m_depth_tail.group(1))
            if parsed_depth is not None and parsed_depth > 0:
                depth_val = parsed_depth
                tail = re.sub(
                    rf"\b(?:DP|DEPTH|DEEP|LENGTH|LEN)\s*[:=]?\s*{re.escape(m_depth_tail.group(1))}",
                    "",
                    tail,
                    count=1,
                    flags=re.IGNORECASE,
                ).strip()
                extra_notes.append(f"blind depth {parsed_depth:g}")

    # Strip optional trailing ISO 286 fit class (e.g. "(m6)", "H7", "H7/g6") before tolerance parsing
    iso_fit_class: str | None = None
    fit_had_parens = False
    if tail:
        m_fit = _ISO_FIT_TAIL_RE.search(tail.strip())
        if m_fit:
            fit_had_parens = bool(m_fit.group(1))
            iso_fit_class = (m_fit.group(1) or m_fit.group(2) or "").strip()
            tail = tail.strip()[:m_fit.start()].strip()
            extra_notes.append(f"ISO fit {iso_fit_class}")

    # Parse tolerance tail if not already set by limit form
    is_max_or_min = False
    if not has_tol and tail:
        has_leading_dot_tol = bool(re.search(r"(?:^|[\s±+\-/])\.\d+", tail))
        if unit in ("mm", "cm") and has_leading_dot_tol:
            penalty += 0.15
            force_needs_review = True
            extra_notes.append(f"leading-dot tolerance ({tail.strip()}) on metric dimension requires review")
        else:
            tp, tm, ok_tol, tol_note, is_mm_lim = _extract_tolerance_from_tail(tail, nominal)
            if ok_tol:
                tol_plus, tol_minus, has_tol, is_max_or_min = tp, tm, True, is_mm_lim
                if tol_note:
                    extra_notes.append(tol_note)
            elif tail.strip():
                # Unparsed trailing text left over -> reject if clearly non-dimension garbage, else flag review
                clean_tail = tail.strip()
                allowed_tail_re = r"\b(?:TYP|REF|MAX|MIN|DEEP|THK|THRU|THROUGH|TAP|THREAD|LH|RH|DEPTH\s+SHOWN|TO\s+DEPTH(?:\s+SHOWN)?)\b"
                if re.search(r"[A-Za-z]{3,}", clean_tail) and not re.search(allowed_tail_re, clean_tail, re.I):
                    return None
                if dim_type != "thread" or not re.search(allowed_tail_re, clean_tail, re.I):
                    penalty += 0.15
                    extra_notes.append(f"unparsed suffix: {clean_tail}")

    normalized_text = norm if not m_qty else f"{qty}x {norm}"
    if dim_type == "linear" and iso_fit_class and _is_verified_iso_286_diameter_fit(
        iso_fit_class,
        had_parens=fit_had_parens,
        has_explicit_tol=has_tol,
    ):
        dim_type = "diameter"
        if "Ø" not in normalized_text:
            normalized_text = re.sub(r"^(\d+\s*[xX×]\s*)?", lambda m: f"{m.group(1) or ''}Ø", normalized_text, count=1)
        extra_notes.append(f"Ø recovered from verified ISO 286 fit ({iso_fit_class})")

    # Handle Reference vs Inspected Dimension & General Tolerance fallback
    if is_reference:
        kind = "REFERENCE"
        if has_tol:
            min_val = _round_num(nominal - tol_minus) if tol_minus is not None else None
            max_val = _round_num(nominal + tol_plus) if tol_plus is not None else None
        else:
            tol_plus = None
            tol_minus = None
            min_val = None
            max_val = None
        extra_notes.append("reference dimension - not inspected")
    else:
        kind = "DIMENSION"
        if not has_tol and dim_type != "thread" and general_tolerance is not None:
            gen_tol = general_tolerance.get_general_tolerance(
                nominal,
                decimals,
                is_angle=(dim_type == "angle"),
                is_chamfer=(dim_type == "chamfer"),
            )
            if gen_tol is not None:
                tol_plus = _round_num(gen_tol)
                tol_minus = _round_num(gen_tol)
                has_tol = True
                std_label = (general_tolerance.standard or "").strip()
                has_extracted_std = bool(
                    std_label
                    and std_label != "Unspecified"
                    and (
                        general_tolerance.iso_class
                        or general_tolerance.place_tolerances
                        or general_tolerance.angular_tolerance is not None
                    )
                )
                if has_extracted_std:
                    extra_notes.append(f"tolerance assumed from general tolerance ({std_label})")
                else:
                    penalty += 0.15
                    force_needs_review = True
                    extra_notes.append("tolerance assumed from general tolerance (unverified standard)")

        if not has_tol and dim_type != "thread":
            extra_notes.append("tolerance missing (no explicit or table tolerance found)")

        if has_tol:
            if is_max_or_min and tol_plus == 0.0 and tol_minus == _round_num(nominal):
                # MAX-only: min explicitly 0
                min_val = 0.0
                max_val = _round_num(nominal + tol_plus)
            else:
                min_val = _round_num(nominal - tol_minus) if tol_minus is not None else None
                max_val = _round_num(nominal + tol_plus) if tol_plus is not None else None

    alt_value: float | None = None
    alt_unit: str | None = None
    if inline_dual_raw:
        dual_parsed = parse_dual_token(inline_dual_raw, primary_unit=unit)
        if dual_parsed is not None:
            alt_value = dual_parsed["alt_value"]
            alt_unit = dual_parsed["alt_unit"]
            if dual_parsed.get("bracket_damaged"):
                penalty += 0.08
                force_needs_review = True
                extra_notes.append("dual-dimension bracket partially OCR-damaged")
            ok_dual, mismatch_msg = check_dual_unit_match(
                _round_num(nominal),
                unit,
                decimals,
                alt_value,
                alt_unit,
                dual_parsed["decimals"],
            )
            if not ok_dual and mismatch_msg:
                penalty += 0.20
                force_needs_review = True
                extra_notes.append(mismatch_msg)
        else:
            penalty += 0.12
            extra_notes.append(f"unparsed dual suffix: {inline_dual_raw}")

    confidence = round(max(0.1, min(1.0, 0.96 - penalty)), 2)
    needs_review = (
        force_needs_review
        or penalty >= 0.12
        or (not is_reference and not has_tol)
        or (tol_plus is None and not is_reference and is_max_or_min)
    )

    spec = DimensionSpec(
        qty=qty,
        type=dim_type,
        nominal=_round_num(nominal),
        tol_plus=tol_plus,
        tol_minus=tol_minus,
        min=min_val,
        max=max_val,
        unit=unit,
        is_reference=is_reference,
        raw_text=raw,
        confidence=confidence,
        needs_review=needs_review,
        kind=kind,
        note="; ".join(extra_notes) if extra_notes else None,
        decimals=decimals,
        chamfer_angle=chamfer_angle,
        depth=depth_val,
        is_thickness=is_thickness,
        thru=thru,
        alt_value=alt_value,
        alt_unit=alt_unit,
        thread_designation=thread_designation,
        pitch=pitch_val,
        pitch_circle_diameter=pitch_circle_diameter_val,
        hole_diameter=hole_diameter_val,
        thread_standard=thread_standard_val,
        thread_class=thread_class_val,
        thread_type=thread_type_val,
        handedness=handedness_val,
        tpi=tpi_val,
        normalized_text=normalized_text,
    )
    return spec.to_dict()


# ---------------------------------------------------------------------------
# Batch / Document Text Orchestration
# ---------------------------------------------------------------------------

def parse_text(
    texts: str | Sequence[str],
    default_unit: str = "mm",
    general_tolerance_text: str | None = None,
) -> dict[str, Any]:
    """Parse raw text or a sequence of OCR/PDF text strings into structured characteristics.

    Automatically detects general tolerance blocks (unless passed explicitly via
    ``general_tolerance_text``), parses GD&T frames, parses dimensions, and applies
    general tolerances to untoleranced non-reference dimensions.
    """
    lines = texts.splitlines() if isinstance(texts, str) else list(texts)
    clean_lines = [ln.strip() for ln in lines if ln and ln.strip()]

    # Detect general tolerance specification from text if not explicitly provided
    gen_source = general_tolerance_text or "\n".join(clean_lines)
    gen_lookup = parse_general_tolerance(gen_source)
    has_gen = bool(gen_lookup.iso_class or gen_lookup.place_tolerances or gen_lookup.angular_tolerance is not None)
    active_lookup = gen_lookup if has_gen else None

    dimensions: list[dict[str, Any]] = []
    gdt_frames: list[dict[str, Any]] = []
    unparsed: list[str] = []

    for ln in clean_lines:
        gdt = parse_gdt_frame(ln)
        if gdt is not None:
            gdt_frames.append(gdt)
            continue
        dim = parse_dimension(ln, default_unit=default_unit, general_tolerance=active_lookup)
        if dim is not None:
            dimensions.append(dim)
            continue
        unparsed.append(ln)

    logger.debug(
        "Parsed %d dimensions, %d GD&T frames, %d unparsed lines (general_tol=%s)",
        len(dimensions),
        len(gdt_frames),
        len(unparsed),
        gen_lookup.standard if has_gen else "none",
    )

    return {
        "dimensions": dimensions,
        "gdt_frames": gdt_frames,
        "general_tolerance": gen_lookup.to_dict() if has_gen else None,
        "unparsed": unparsed,
    }
