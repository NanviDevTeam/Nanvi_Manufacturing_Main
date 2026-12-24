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

from inspection.drawing_patterns import (
    EXTENDED_GDT_MODIFIER_MAP,
    EXTENDED_GDT_SPECS,
    GENERAL_TOL_STANDARD_PATTERNS,
    parse_extended_engineering_pattern,
    parse_unknown_structure,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Symbol Maps
# ---------------------------------------------------------------------------

_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
_SIGNED_NUM = rf"[+-]\s*{_NUM}"
_ZERO_OR_SIGNED = rf"(?:[+-]\s*{_NUM}|0(?:\.0+)?)"

# Diameter symbols (including OCR confusions)
_DIA_CHARS = r"[ØøΦφ⌀∅@①②③のβ]"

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
_GDT_SPECS: list[tuple[str, str, bool | str, list[str]]] = list(EXTENDED_GDT_SPECS)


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
    pcd_diameter: float | None = None
    hole_count: int | None = None
    start_angle_deg: float | None = None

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
    range_tolerances: list[tuple[float, float, float]] = field(default_factory=list)
    default_tolerance: float | None = None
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

        if self.range_tolerances:
            val = abs(float(nominal))
            for idx, (lo, hi, tol_v) in enumerate(self.range_tolerances):
                if (idx == 0 and lo <= val <= hi) or (lo < val <= hi):
                    return tol_v

        if self.default_tolerance is not None:
            return self.default_tolerance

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

    # Decode CAD symbol-font sequences (e.g. CourierStd '\x01#' -> '±', control shift codes)
    s = s.replace("\x01#", "±")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", s)

    # Translate fullwidth characters
    fw_map = str.maketrans("０１２３４５６７８９，．＋－（）［］", "0123456789,.+-()[]")
    s = s.translate(fw_map)

    # Collapse weird internal spaces
    orig_ws = s
    s = re.sub(r"\s+", " ", s).strip()
    # Flip trailing quantity marker: 'R0.5 (4X)' -> '4X R0.5'
    s = re.sub(r"^([^()]*\d[^()]*?)\s*\((\d+)\s*[xX×]\)$", r"\2X \1", s)
    # Normalize Pro/E CAD degree symbol '$' directly after a number (e.g. '4x45 $' -> '4x45°', '120 $' -> '120°')
    s = re.sub(r"(?<=\d)\s*\$(?=\s|$|[±+\-/#])", "°", s)
    # Fix superscript '+0'/'-0' misread as degree '°' before unilateral tolerance (e.g. '23°+0,1' -> '23 +0,1')
    s = re.sub(r"(\d+(?:[.,]\d+)?)\s*°\s*(?=[+-]\s*0(?:[.,]\d+)?(?:/|$|\s*[+-]))", r"\1 ", s)

    # Strip stray pill/leader dash prefix directly before a quantity marker (e.g. "0—2× 3±0.1" -> "2× 3±0.1")
    s_lead = re.sub(r"^[0O]\s*[—–-]+\s*(?=\d+\s*[xX×])", "", s)
    if s_lead != s:
        notes.append("leading pill/leader noise stripped")
        penalty += 0.05
        s = s_lead

    # Fix OCR 'RO.4' / 'RO, 4' -> 'R0.4' / 'R0,4', 'o,1' -> '0,1', 'I.80' -> '1.80', 'D 24,8' -> 'Ø24,8', '2X RI5' -> '2X R15', '.375-I6 UNC' -> '.375-16 UNC', 'Ra' from 'Rα'
    s_ro = re.sub(r"\bR[Oo](?=\s*[.,]?\s*\d)", "R0", s)
    s_ro = re.sub(r"(?:(?<=^)|(?<=[\s(])|(?<=\d[xX×])|(?<=\d[xX×]\s))R\s*([Il|]+)(\d*)(?=$|[\s.,±+\-/])", lambda m: "R" + ("1" * len(m.group(1))) + m.group(2), s_ro)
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
    s_comma = re.sub(r"(?<=\d)\s*,\s*(?=\d(?!\s*HOLES?\b))", ".", s)
    s_comma = re.sub(r"(^|[\s±+\-/(Øø⌀∅nN]),\s*(?=\d)", r"\1.", s_comma)
    s_comma = re.sub(r"[.,]{2,}", ".", s_comma)
    if s_comma != s:
        notes.append("comma decimal normalized")
        penalty += 0.05
        s = s_comma

    # Spaces inside decimal numbers (e.g. "17 . 5" -> "17.5", ". 250" -> ".250", "R. 125" -> "R.125")
    s_sp_dec = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", s)
    s_sp_dec = re.sub(r"(^|[\s±+\-/(Øø⌀∅nNRCrceL])\.\s+(?=\d)", r"\1.", s_sp_dec)
    if s_sp_dec != s:
        notes.append("split decimal spaces removed")
        penalty += 0.10
        s = s_sp_dec

    # Strip NIST-style CAD element IDs (e.g. "D14 (SR.500)" -> "SR.500", "D12-1 -L/ 0.40 ±.01 T.31 ±.02 D12-2" -> "L0.40 ±.01 ↧.31 ±.02")
    s_nid = re.sub(r"^\s*D\d{1,3}(?:-\d{1,2})?\s+(?=\(?\s*(?:S[RØ]|Ø|R|CR|L|⌴|⌵|[-–]?L/))", "", s)
    s_nid = re.sub(r"\s+D\d{1,3}(?:-\d{1,2})?\s*$", "", s_nid)
    s_nid = re.sub(r"^[-–]?\s*L/\s*(?=\d|\.\d)", "L", s_nid)
    if re.match(r"^L\s*\d", s_nid):
        s_nid = re.sub(r"(?<=[\d\s])[Tt]\s*(?=\.\d|\d+\.\d+)", " ↧ ", s_nid)
    if s_nid != s:
        notes.append("element-ID prefix stripped")
        s = s_nid

    # Normalize OCR spherical diameter 'S0' ('Ø' misread as '0', e.g. "2XS01.250±.008" -> "2X SØ1.250±.008", "S047" -> "SØ47")
    s_s0 = re.sub(r"(?:(?<=^)|(?<=[\s(]))S0(?=\d)", "SØ", s)
    s_s0 = re.sub(r"(\d+\s*[xX×])\s*S0(?=\d)", r"\1 SØ", s_s0)
    if s_s0 != s:
        notes.append("SØ normalized from OCR 'S0'")
        penalty += 0.08
        s = s_s0

    # Normalize CAD backtick depth glyph (e.g. "M6 ` 12" -> "M6 ↧ 12")
    s_bt = re.sub(r"(?<=[A-Za-z0-9Ø])\s*`\s*(?=\d|\.\d)", " ↧ ", s)
    if s_bt != s:
        notes.append("depth glyph normalized from backtick")
        s = s_bt

    # Strip leading arrow-line em-dash / en-dash / hyphen before positive numbers (e.g. "—27" -> "27", "-51" -> "51")
    # Never strip negative decimals like "-0.2", "-.005", or ISO 13715 edge-break ranges "-0.2/-0.5".
    s_ld = re.sub(r"^[—–-]\s*(?=[1-9]\d*(?:\.\d+)?(?:\s|$|±))", "", s)
    if s_ld != s:
        notes.append("leading arrow dash stripped")
        s = s_ld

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

    # Normalize 't' read by OCR instead of '±' between a number/unit/degree and a tolerance number
    # e.g. "17.5 t0.2", "24 t 0.2", "26.57° t0.20°" (do NOT touch "to", "thk", "total")
    s_t = re.sub(r"(?<=[\d°])\s*[tT]\s*(?=(?:\d|\.\d))", " ±", s)
    if s_t != s:
        notes.append("± normalized from OCR 't'")
        penalty += 0.15
        s = s_t

    # Normalize lowercase 'p' read by OCR instead of 'Ø' (e.g. "p72.40").
    s_p = re.sub(r"(?:(?<=^)|(?<=[\s(])|(?<=\d[xX×]))p\s*(?=\d|\.\d)", "Ø", s)
    if s_p != s:
        notes.append("Ø normalized from OCR 'p'")
        penalty += 0.15
        s = s_p

    # Normalize leading 'n' read by OCR instead of 'Ø'
    # Match start of string, after whitespace, after '(', or after quantity '2x ' / '2x'
    s_n = re.sub(r"(?:(?<=^)|(?<=[\s(])|(?<=\d[xX×]))[nN]\s*(?=\d|\.\d)", "Ø", s)
    if s_n != s:
        notes.append("Ø normalized from OCR 'n'")
        penalty += 0.15
        s = s_n

    # Strip stray leading '=' (e.g. '= 152 -0.08/-0.1' -> '152 -0.08/-0.1')
    s = re.sub(r"^=\s*(?=[Øø⌀R]?\s*\d|\.\d)", "", s)
    # Strip NIST-style CAD element IDs BEFORE 'D'->'Ø' OCR normalization (e.g. "D14 (SR.500)", "D12-1 -L/ 0.40 ±.01 T.31 ±.02 D12-2")
    s_nid = re.sub(r"^\s*D\d{1,3}(?:-\d{1,2})?\s+(?=\(?\s*(?:S[RØ]|Ø|R|CR|L|⌴|⌵|[-–]?L/))", "", s)
    s_nid = re.sub(r"\s+D\d{1,3}(?:-\d{1,2})?\s*$", "", s_nid)
    s_nid = re.sub(r"^[-–]?\s*L/\s*(?=\d|\.\d)", "L", s_nid)
    if re.match(r"^L\s*\d", s_nid):
        s_nid = re.sub(r"(?<=[\d\s])[Tt]\s*(?=\.\d|\d+\.\d+)", " ↧ ", s_nid)
    if s_nid != s:
        notes.append("element-ID prefix stripped")
        s = s_nid

    # Normalize OCR leading 'Q' or 'D' (before tol, decimal, 2+ digits with non-zero lead, OR after quantity like '4X D8') as 'Ø'
    # Never convert revision codes with leading zero like 'D01'..'D09' into 'Ø01'..'Ø09'.
    s_dq = re.sub(
        r"(?:(?<=^)|(?<=[\s(]))(?:Q\s*(?=\d+(?:\.\d+)?|\.\d+)|D\s*(?=\d+(?:\.\d+)?\s*(?:±|[+-]\s*[\d.])|[1-9]\d+(?:\.\d+)?|\d+\.\d+))"
        r"|(?:(?<=\d[xX×])|(?<=\d[xX×]\s))[DQ]\s*(?=\d+(?:\.\d+)?|\.\d+)",
        "Ø",
        s,
    )
    if s_dq != s:
        notes.append("Ø normalized from OCR 'D'/'Q'")
        penalty += 0.15
        s = s_dq

    # Normalize other diameter OCR variants (@, ①, ②, ③, の, β, ⌀, ø, ∅, Φ, φ) -> Ø
    # Never convert '@' to 'Ø' when it denotes quantity/location ("@6 PLACES", "@5 PLS").
    s_dia = re.sub(r"[⌀ø∅Φφ①②③のβ]|@(?!\s*\d+\s*PLACES?\b|\s*\d+\s*PLS\.?\b)", "Ø", s, flags=re.IGNORECASE)
    if re.search(r"[①②③のβ]|@(?!\s*\d+\s*PLACES?\b|\s*\d+\s*PLS\.?\b)", s, flags=re.IGNORECASE):
        notes.append("Ø normalized from OCR symbol")
        penalty += 0.12
    s = s_dia

    # Fix inverted quantity-diameter prefix (e.g. "Ø2X 70.0" -> "2X Ø70.0")
    s_inv = re.sub(r"^([Ø])\s*(\d+\s*[xX×])\s*(?=\d|\.\d)", r"\2 \1", s)
    if s_inv != s:
        s = s_inv
        notes.append("reordered Ø after qty prefix")
        penalty += 0.05

    # Collapse repeated degree symbols (e.g. "1.00 X 45°°" -> "1.00 X 45°")
    s = re.sub(r"°\s*°+", "°", s)

    # Collapse multiple spaces and clean spaces after ± / + / - before numbers
    s = re.sub(r"±\s+", "±", s)
    # Strip stray leading '-' read from a touching dimension arrow line before a positive toleranced callout (e.g. "-11.3±0.2")
    s_lead_dash = re.sub(r"^-\s*(?=\d+(?:\.\d+)?\s*(?:±|\+\s*\d))", "", s)
    if s_lead_dash != s:
        s = s_lead_dash
        penalty += 0.05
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
    # Normalize Pro/E CAD stroke-font symbols ('#' -> '±', '$' -> '°') and OCR ISO confusions ('1SO'/'1S0'/'IS0')
    norm = re.sub(r"#\s*(?=\.?\d)", "±", norm)
    norm = re.sub(r"(?<=\d)\s*\$", "°", norm)
    norm = re.sub(r"\b[I1l|][S5][O0]\s*(?=2768\b)", "ISO ", norm, flags=re.IGNORECASE)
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
            v_pl = _to_float(val_s)
            if 0.0 < v_pl <= 5.0:
                place_tolerances[places] = v_pl

    # 2. X / .X / X.XX style (e.g. "X.XX = ±0.010", "X.X = ±.030", ".XXX ±.005")
    # Require explicit separator (whitespace, ':', '=', '±', 't', '+/-', '+-') so OCR noise like '.X3' never matches.
    for m in re.finditer(
        r"(?:^|[\s,;(|])(X(?:\.X+)?|\.X+)(?:\s*[:=]\s*(?:(?:±|t|\+/-|\+-)\s*)?|\s*(?:±|\+/-|\+-)\s*|\s+(?:t\s*)?)(\.\d+|\d+(?:\.\d+)?)\b",
        norm_u,
    ):
        fmt = m.group(1)
        val_s = m.group(2)
        decimals = len(fmt.split(".", 1)[1]) if "." in fmt else 0
        v_pl = _to_float(val_s)
        if decimals not in place_tolerances and 0.0 < v_pl <= 5.0:
            place_tolerances[decimals] = v_pl

    # 2b. OCR-dropped-dot X-placeholder series (e.g. "XX=±.030 XXX=±0.010 XXXX=±0.005")
    raw_x_series = [
        (m.group(1), m.group(2))
        for m in re.finditer(
            r"(?:^|[\s,;(|])(X{2,5})(?:\s*[:=]\s*(?:(?:±|t|\+/-|\+-)\s*)?|\s*(?:±|\+/-|\+-)\s*|\s+(?:t\s*)?)(\.\d+|\d+(?:\.\d+)?)\b",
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
            if decimals not in place_tolerances and 0.0 < val_num <= 5.0:
                place_tolerances[decimals] = val_num

    if place_tolerances:
        standards.append("Decimal Place General Tolerance")

    # 3. Angle general tolerance (e.g. "ANGLE ±2°", "ANGULAR ±1°", "ANGLES=±1°")
    # Sanity-cap <= 10 deg so nearby title-block numbers (e.g. FSCM '81860') never parse as angular tolerance.
    m_ang = re.search(
        r"\b(?:ANGULAR|ANGLES|ANGLE)\b\s*[:=]?\s*(?:(?:±|\+/-|\+-)\s*)?(\.\d+|\d+(?:\.\d+)?)\s*(?:°|DEG)?",
        norm_u,
    )
    if m_ang and m_ang.group(1):
        cand_ang = _to_float(m_ang.group(1))
        if 0.0 < cand_ang <= 10.0:
            angular_tol = cand_ang

    # 4. General tolerance standard detection (ISO 2768 / ISO 22081 / DIN 7168 / JIS B 0405 / GB/T 1804 / GOST / IS / NF / BS / ASME)
    m_iso = re.search(r"\bISO\s*2768\s*[-–—:/\s]*([FMCV])([HKLT])?\b", norm_u)
    if m_iso:
        iso_class = m_iso.group(1).lower()
        suffix = m_iso.group(2) or ""
        standards.append(f"ISO 2768-{iso_class}{suffix}")
    else:
        matched_std = False
        for std_rx, std_fmt, cls_grp in GENERAL_TOL_STANDARD_PATTERNS:
            m_std = std_rx.search(norm_u)
            if not m_std:
                continue
            g1 = (m_std.group(1) if m_std.lastindex and m_std.lastindex >= 1 and m_std.group(1) else "")
            g2 = (m_std.group(2) if m_std.lastindex and m_std.lastindex >= 2 and m_std.group(2) else "")
            standards.append(std_fmt.format(g1=g1.lower(), g2=g2.upper()).strip("-"))
            if cls_grp and g1 and g1.lower() in ("f", "m", "c", "v"):
                iso_class = g1.lower()
            matched_std = True
            break
        if not matched_std:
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

    # 5. Range-based general tolerance table rows (e.g. "0-6 ±0.1", "6-30 ±0.2", "4000-8000 ±3.0")
    range_tols: list[tuple[float, float, float]] = []
    for m_rg in re.finditer(
        r"(?:^|[\s;|,])>?\s*(\d+(?:\.\d+)?)\s*(?:[-–—~]|TO)\s*(\d+(?:\.\d+)?)\s*[:=]?\s*±\s*(\d+(?:\.\d+)?|\.\d+)",
        norm_u,
    ):
        lo_r, hi_r, tv_r = _to_float(m_rg.group(1)), _to_float(m_rg.group(2)), _to_float(m_rg.group(3))
        if hi_r > lo_r and 0.0 < tv_r <= 25.0:
            range_tols.append((lo_r, hi_r, tv_r))
    if len(range_tols) >= 2:
        range_tols.sort(key=lambda r: (r[0], r[1]))
        standards.append("Range Table General Tolerance")
    else:
        range_tols = []

    # 6. Flat "±0.1 UNLESS STATED" / "±0.1 UNLESS OTHERWISE STATED" general tolerance
    default_tol: float | None = None
    m_flat = re.search(
        r"±\s*(\d+(?:\.\d+)?|\.\d+)\s*UNLESS\s+(?:OTHERWISE\s+)?STATED",
        norm_u,
    )
    if m_flat:
        cand_dt = _to_float(m_flat.group(1))
        if 0.0 < cand_dt <= 10.0:
            default_tol = cand_dt
            standards.append(f"Flat General Tolerance (±{cand_dt:g})")

    return GeneralToleranceLookup(
        standard=" / ".join(standards) if standards else "Unspecified",
        iso_class=iso_class,
        place_tolerances=place_tolerances,
        angular_tolerance=angular_tol,
        range_tolerances=range_tols,
        default_tolerance=default_tol,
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
        tol_pri_in = ((0.55 * (10.0 ** (-primary_decimals)) if primary_decimals >= 1 else 0.55) * p_scale) / 25.4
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
    """Strip numeric dual-unit bracket '[...]' from GD&T text without touching '[_]' or datum boxes."""
    m = re.search(r"\[([^\[\]]*\d[^\[\]]*)\]", work)
    if not m:
        return work, None
    inner = m.group(1).strip()
    # A bare single digit inside a datum compartment (notably '[8]' for datum 'B') is NOT a dual-unit inch value
    if re.fullmatch(r"\d", inner):
        rep = " B " if inner == "8" else f" {inner} "
        cleaned = re.sub(r"\s+", " ", (work[:m.start()] + rep + work[m.end():]).strip())
        return cleaned, None
    dual_raw = "[" + inner + "]"
    dual_res = parse_dual_token(dual_raw, primary_unit="mm", require_bracket=True)
    cleaned = (work[:m.start()] + " " + work[m.end():]).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned, dual_res


def _parse_gdt_modifiers_and_datums(after_tol: str, raw: str, has_dia: bool) -> tuple[list[str], str | None, list[str], list[str]]:
    modifiers: list[str] = []
    if has_dia:
        modifiers.append("Ø")
    material_cond: str | None = None
    rem_clean = re.sub(r"@1|©", " Ⓜ ", after_tol)
    rem_clean = re.sub(r"[\[\]|]+", " ", rem_clean)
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
        # OCR merged datum + MMC like "Cm" or "Am" or "Bm" (lowercase 'm' right after uppercase datum letter)
        m_dm = re.fullmatch(r"([A-HJ-NP-Z])[mM]", tok)
        if m_dm and m_dm.group(1) not in ("M", "L", "S", "P"):
            if "MMC" not in modifiers:
                modifiers.append("MMC")
            if material_cond is None:
                material_cond = "MMC"
            if m_dm.group(1) not in datums:
                datums.append(m_dm.group(1))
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
        if "Ⓢ" in tok or re.fullmatch(r"\(?S\)?", tok, re.IGNORECASE):
            if "RFS" not in modifiers:
                modifiers.append("RFS")
            if material_cond is None:
                material_cond = "RFS"
            stripped = re.sub(r"Ⓢ|\(S\)", "", tok, flags=re.IGNORECASE).strip()
            if stripped and re.fullmatch(r"[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?", stripped) and stripped not in ("M", "L", "S", "P"):
                datums.append(stripped)
            continue
        if "Ⓕ" in tok or re.fullmatch(r"\(?F\)?", tok, re.IGNORECASE):
            if "F" not in modifiers:
                modifiers.append("F")
            stripped = re.sub(r"Ⓕ|\(F\)", "", tok, flags=re.IGNORECASE).strip()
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
        # Extended ISO 1101 / ASME Y14.5-2018 modifiers (CZ, UZ, OZ, SZ, CF, ACS, ST, STAT, LD, MD, PD, SD, UF, Ⓣ, Ⓔ, Ⓤ, Ⓘ)
        tok_clean_mod = tok.strip("()<>⟨⟩").upper()
        if tok_clean_mod in EXTENDED_GDT_MODIFIER_MAP and tok_clean_mod not in ("M", "L", "S", "F", "P"):
            mod_lbl = EXTENDED_GDT_MODIFIER_MAP[tok_clean_mod]
            if mod_lbl not in modifiers:
                modifiers.append(mod_lbl)
            continue
        if "Ⓢ" in tok or re.fullmatch(r"\(?S\)?", tok, re.IGNORECASE):
            if "RFS" not in modifiers:
                modifiers.append("RFS")
            if material_cond is None:
                material_cond = "RFS"
            continue

        tok_up = tok.upper()
        if tok == tok_up and re.fullmatch(r"[A-HJ-NP-Z]{2,3}", tok_up):
            for ch in tok_up:
                if ch not in datums:
                    datums.append(ch)
        elif tok == tok_up and re.fullmatch(r"[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?", tok_up):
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
    is_bare_mod_tol = (not datums and material_cond is not None and not extra_tokens and tol_val < 5.0 and "." in val_s)
    if (not datums and not is_bare_mod_tol) or len(datums) > 3 or extra_tokens:
        return None

    # Require structural GD&T evidence so bare integers ("10 A") or OCR-glued single letters ("5.1B" from "5.18")
    # are never misclassified as unrecognized GD&T frames (while preserving multi-datum bracketed OCR like "0. 3A[8]")
    if (
        not is_bare_mod_tol
        and not after_tol[:1].isspace()
        and "|" not in raw
        and "[" not in raw
        and not re.match(r"^[ⓂⓁⓅⓈ(]", after_tol)
        and len(datums) < 2
    ):
        return None
    has_pipes = "|" in raw
    has_dual = dual_res is not None
    has_mat_cond = material_cond is not None
    has_garbled_lead = bool(m_tol.group("garb")) or bool(re.match(r"^0{2,}(?:\.|,)", re.sub(r"^[|\s]+", "", raw)))
    has_decimal_small_tol = ("." in val_s and tol_val < 5.0)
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


def normalize_gdt_frame_text(text: str) -> str:
    """Normalize PDF-font and OCR variants of GD&T zone (``Ø``) and circled modifiers (``Ⓜ``, ``Ⓛ``, ``Ⓢ``, ``Ⓟ``, ``Ⓕ``).

    Examples:
    - ``"⌖ Q0.25@A@"`` -> ``"⌖ Ø0.25Ⓜ AⓂ"``
    - ``"⌖ α0.13@ AM B"`` -> ``"⌖ Ø0.13Ⓜ AⓂ B"``
    - ``"⌖ 00.13@ AM B"`` -> ``"⌖ Ø0.13Ⓜ AⓂ B"``
    - ``"⌖ Ø0.25(M) A(M)"`` -> ``"⌖ Ø0.25Ⓜ AⓂ"``
    """
    s = (text or "").strip()
    if not s:
        return s
    # Circled modifiers encoded as '@', '@1', '©', '(M)/(L)/(S)/(P)/(F)' AFTER a tolerance digit or datum letter
    s = re.sub(r"(?<=\d)\s*(?:@1|@|©|\(M\))", "Ⓜ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=[A-HJ-NP-Z])\s*(?:@1|@|©|\(M\))", "Ⓜ", s)
    s = re.sub(r"(?<=\d)\s*\(L\)", "Ⓛ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=[A-HJ-NP-Z])\s*\(L\)", "Ⓛ", s)
    s = re.sub(r"(?<=\d)\s*\(S\)", "Ⓢ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=[A-HJ-NP-Z])\s*\(S\)", "Ⓢ", s)
    s = re.sub(r"(?<=\d)\s*\(P\)", "Ⓟ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d)\s*\(F\)", "Ⓕ", s, flags=re.IGNORECASE)
    # Separate glued datum letter right after a circled modifier or tolerance value (e.g. '0.25ⓂAⓂ' -> '0.25Ⓜ AⓂ')
    s = re.sub(r"([ⓂⓁⓈⓅⒻ])(?=[A-HJ-NP-Z])", r"\1 ", s)
    # Glued datum + MMC modifier ('AM' -> 'AⓂ', 'Am' -> 'AⓂ', 'BM' -> 'BⓂ')
    s = re.sub(r"\b([A-HJ-NP-Z])[mM]\b", lambda m: f"{m.group(1)}Ⓜ" if m.group(1) not in ("M", "L", "S", "P", "F") else m.group(0), s)
    # Leading diameter zone misreads before decimal tolerance ('Q0.25', 'α0.13', '00.13', '@0.25') -> 'Ø0.25'
    s = re.sub(r"[⌀ø∅Φφβ]", "Ø", s)
    s = re.sub(r"(^|[\s|⌖⊕⊥/▱↗◎⊙≡⌓⌒])[DQαa@]\s*(?=0?[.,]\d)", r"\1Ø", s)
    s = re.sub(r"(^|[\s|⌖⊕⊥/▱↗◎⊙≡⌓⌒])0(?=0[.,]\d)", r"\1Ø", s)
    s = re.sub(r"Ø\s+(?=0?[.,]\d)", "Ø", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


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
    m_pref_br = re.match(r"^\s*(?:[^\w\s\[\]]+|//|\|\|)\s*(\[.*\])\s*$", work)
    if m_pref_br:
        work = m_pref_br.group(1)
    if work.startswith("[") and work.endswith("]"):
        work = work[1:-1].strip()
    work = re.sub(r"^\s*\|\|(?=\s*[\d.Ø⌀ø∅])", "// ", work)
    work = re.sub(r"^\s*\|\|\s*\|", "// |", work)
    work = re.sub(r"(?<=\d)\s*,\s*(?=\d)", ".", work)
    work = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", work)
    work = re.sub(r"\b(0\.[0-9]+)\s+([0-9]+)\b", r"\1\2", work)
    work = re.sub(r"(^|[\s\[(|]),(?=\d)", r"\1.", work)
    work = re.sub(r"(^|[\s\[(|])\.\s+(?=\d)", r"\1.", work)
    work = normalize_gdt_frame_text(work)
    work = re.sub(r"Ø[pPdDoO]\s*(?=0?\.\d)", "Ø", work)
    # Leading 'n'/'D'/'Q'/'0' before decimal tolerance float inside GD&T frame
    # (e.g. D0.25 -> Ø0.25, Qo.1 -> Ø0.1, Q05 -> 0.05, '⌖ 0 0.1 M B M' -> '⌖ Ø0.1 M B M')
    work = re.sub(r"(^|[\s|])[DQ][oO](?=\.\d)", r"\1Ø0", work)
    work = re.sub(r"(?<=[\s|⌖⊕⊥/▱↗◎⊙≡⌓⌒])Q0(?=\d)", "0.0", work)
    work = re.sub(r"(?<=[\s|])[nNDQ]\s*(?=0?\.\d)", "Ø", work)
    work = re.sub(r"(?<=[\s|])[nN]\s*(?=\d)", "Ø", work)
    work = re.sub(r"(?<=[\s|⌖⊕⊥/▱↗◎⊙≡⌓⌒])\s*0\s+(?=0?\.\d)", " Ø", work)
    work = re.sub(r"^\s*0\s+(?=0?\.\d+\s*(?:Ⓜ|\(?M\)?|[A-HJ-NP-Z]))", "Ø", work)
    # Normalize OCR lowercase datum inside bracketed compartment like '[a|Cm' -> '| A | Cm'
    work = re.sub(r"\[([a-hj-np-z])\|", lambda m: f"| {m.group(1).upper()} |", work)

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
    # Reject bogus zero-value GD&T frames (e.g. OCR "// 00" or "— | 0")
    if tol_val <= 0.0:
        return None
    # Guard against Unicode arc-length callouts (e.g. "⌒25.4 ±0.3"), taper ratios ("∠ 1:20"),
    # and square section dimensions (e.g. "□20 ±0.1", "□25") matched as GD&T frames
    if matched_char == "profile_of_line" and ("±" in raw or "+/-" in raw or "+-" in raw or tol_val >= 5.0):
        return None
    if matched_char == "angularity" and re.search(r"\d\s*[:/]\s*\d", work_clean):
        return None
    if matched_char == "flatness" and re.match(r"^\s*[□◻▫]\s*\d", work_clean) and (
        "±" in raw or "+/-" in raw or "+-" in raw or re.search(r"\b(?:MAX|MIN|TYP|REF|SQ)\b", raw, re.I) or tol_val >= 5.0
    ):
        return None
    # Reject OCR-hallucinated straightness frames on non-FCF text with huge integer values (e.g. "(71 — |4", "— |4")
    if matched_char == "straightness" and tol_val >= 2.0 and not has_dia:
        return None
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


def _detect_unit(raw_clean: str, is_angle: bool, default_unit: str, force_unit: str | None) -> tuple[str, str]:
    """Detect explicit unit suffix or inch leading-dot convention.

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

    # ASME Y14.5 inch convention: leading-zero-less decimals (e.g. ".250 ±.005")
    if re.search(r"(?:^|[\s±+\-/ØR(])\.\d+", raw_clean):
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
    # Require mid len >= 2 so stacked unilateral tolerance OCR like "67.0.2" (67 +0/-0.2) is never misread as depth .2 in
    m_glue = re.match(r"^((?:Ø|R)?\s*\d+)\.(\d{2,})\.(\d+)$", b)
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

    m_nos = re.search(r"(?:\s*[-/,]\s*|\s+)(\d+)\s*N[O0](?:'?\s*S)?\.?\s*$", t, re.IGNORECASE)
    if m_nos:
        if new_qty == 1:
            new_qty = int(m_nos.group(1))
        t = t[:m_nos.start()].strip()

    # Trailing ISO hole/shaft fit grade after tolerance (e.g. "+0.021/0 H7")
    m_fit = re.search(r"(?:^|\s)([A-HJ-NP-Za-hj-np-z]{1,2}\d{1,2})\s*$", t)
    if m_fit:
        fit_code = m_fit.group(1)
        prefix_t = t[:m_fit.start()].strip()
        if prefix_t or re.match(r"^[HhGg]\d{1,2}$", fit_code):
            notes.append(f"fit {fit_code}")
            t = prefix_t

    m_pl = re.search(r"(?:^|\s)@\s*(\d+)\s*(?:PLACES?|PLS\.?)\b", t, re.IGNORECASE)
    if m_pl:
        if new_qty == 1:
            new_qty = int(m_pl.group(1))
        notes.append(f"{m_pl.group(1)} places")
        t = (t[:m_pl.start()] + " " + t[m_pl.end():]).strip()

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
        r"(?:(?:[↓↧]|DEPTH|DP\.?)\s*)?(?P<dep>\d+(?:\.\d+)?)?"
        r"(?:\s*(?P<angle>\d{2,3}(?:\.\d+)?)\s*(?:°|DEG(?:REES?)?))?$"
        r"|^(?P<sym2>[⌴⌵]|L(?=\s*[ØQ]?\s*\d))\s*(?:[ØQ]|DIA\.?)?\s*(?P<dia2>\d+(?:\.\d+)?)\s*"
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
        angle_s = m_comp.group("angle")
        feat_lbl = "countersink" if ("CSK" in sym_tag or "SINK" in sym_tag or "⌵" in sym_tag) else (
            "spotface" if ("SF" in sym_tag or "SPOT" in sym_tag) else "counterbore"
        )
        desc = f"{feat_lbl} Ø{dia_s}" + (f" depth {dep_s}" if dep_s else "") + (f" angle {angle_s}°" if angle_s else "")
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

    # Reject standalone quantity/location modifiers ("@6 PLACES"), CAD volume/area stamps ("2330568.185 mm^3"),
    # multilingual sheet counters ("1 de 1", "2 / 3", "1 sur 2"), and unprefixed ISO 2553 weld process strings ("3x40(40) 111")
    if re.fullmatch(r"@\s*\d{1,3}\s*(?:PLACES?|PLS\.?)", raw, re.IGNORECASE):
        return None
    if re.search(r"\b(?:mm|cm|m|in)\s*\^\s*[23]\b", raw, re.IGNORECASE):
        return None
    if re.fullmatch(r"\d{1,2}\s*(?:de|sur|von|of|van)\s*\d{1,2}", raw, re.IGNORECASE):
        return None
    if (
        not re.match(r"^(?:[azAZ]\s*\d|FILLET\b|WELD\b)", raw)
        and re.search(r"[:：]\s*[（(]\s*\d+\s*[)）]|\b\d+\s*[xX×]\s*\d+\s*[（(]\s*\d+\s*[)）]", raw)
    ):
        return None

    # Reject bare GD&T tolerance+modifier cell (e.g. "0.025M", ".015M") from plain dimensions
    if re.fullmatch(r"\s*(?:0?\.\d+)\s*[MLSP]\s*", raw):
        return None

    # Do not accidentally parse a GD&T frame as a plain dimension
    if parse_gdt_frame(raw, default_unit=default_unit) is not None:
        return None

    norm, norm_notes, penalty = _normalize_ocr_text(raw)
    if not norm:
        return None

    # Reject dates, timestamps, revision codes, part codes, bare percentages,
    # flat "±0.1 UNLESS STATED" notes, standalone "4 No.s", mass/weight ("265 g", "1.781 kg"), and bare scale ratios ("1.5:1")
    is_taper_ratio = bool(re.match(r"^(?:TAPER|SLOPE|CONE|∠|◺)\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?", norm, re.I))
    if (
        re.fullmatch(r"(?:0?[1-9]|[12]\d|3[01])([./-])(?:0?[1-9]|1[0-2])\1\d{2,4}", norm)
        or re.fullmatch(r"(?:0?[1-9]|1[0-2])([./-])(?:0?[1-9]|[12]\d|3[01])\1\d{2,4}", norm)
        or re.fullmatch(r"(?:19|20)\d{2}([./-])(?:0?[1-9]|1[0-2])\1(?:0?[1-9]|[12]\d|3[01])", norm)
        or (not is_taper_ratio and re.search(r"\b\d{1,2}:\d{2}(?::\d{2})?\b|[+-]\d{2}'\d{2}", norm))
        or (not is_taper_ratio and re.fullmatch(r"\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?", norm))
        or re.fullmatch(r"\d+(?:\.\d+)?\s*(?:kg|kgs|g|gm|gms|lb|lbs|oz)\b\.?", norm, re.I)
        or re.fullmatch(r"\d+\s*no\.?'?s\.?", norm, re.I)
        or re.match(r"^[±+\-]\s*(?:\d+(?:\.\d+)?|\.\d+)\s*UNLESS\s+(?:OTHERWISE\s+)?STATED\b", norm, re.I)
        or re.fullmatch(r"[A-HJ-Z]0\d(?:\s+[A-Z]\d{1,2})?|[A-Z]\d\s+[A-Z]\d|Ø0\d(?:\s+[A-Z]\d{1,2})?", norm, re.I)
        or re.fullmatch(r"\d{3,}[A-Za-z]{1,4}\d+(?:\s+[A-Za-z0-9]{1,3})?", norm)
        or re.fullmatch(r"\d+\s*%", norm)
    ):
        return None

    # Check reference dimension in parentheses e.g. "(42.15)" or "(Ø20)" or OCR-clipped "4.29)" / "(85"
    is_reference = False
    if norm.startswith("(") and norm.endswith(")"):
        is_reference = True
        norm = norm[1:-1].strip()
    elif norm.endswith(")") and "(" not in norm and re.match(r"^[ØR]?\s*\d", norm):
        is_reference = True
        norm = norm[:-1].strip()
    elif norm.startswith("(") and ")" not in norm and re.match(r"^\(\s*[ØR]?\s*\d+(?:\.\d+)?(?:\s*(?:±|[+-]\s*[\d.]))?\s*$", norm):
        is_reference = True
        norm = norm[1:].strip()
    elif re.search(r"\bREF\.?$", norm, re.IGNORECASE):
        is_reference = True
        norm = re.sub(r"\bREF\.?$", "", norm, flags=re.IGNORECASE).strip()

    if not norm:
        return None

    # Extract inline dual-dimension '[...]' (or damaged ' ...]') before primary unit detection
    norm, inline_dual_raw = _split_inline_dual(norm)

    # Preserve bolt-circle callouts while parsing the hole diameter as the main
    # dimension, e.g. "6X Ø8 ON PCD 50" or "Ø8, 6 HOLES, BCD 50".
    pcd_diameter: float | None = None
    pcd_re = re.compile(rf"\b(?:ON\s*)?(?:PCD|P\.?C\.?D\.?|BCD|B\.?C\.?D\.?|BOLT\s+CIRCLE)\s*[:=]?\s*(?:Ã˜|Ø)?\s*({_NUM})", re.IGNORECASE)
    pcd_match = pcd_re.search(norm)
    if pcd_match:
        pcd_diameter = _to_float(pcd_match.group(1))
        norm = pcd_re.sub("", norm).strip(" ,;:-")
        norm = re.sub(r"\b(?:ON|AT)\s*$", "", norm, flags=re.IGNORECASE).strip()

    # Normalize international / OCR dimension idioms before structural pattern matching
    extra_notes = list(norm_notes)
    # OCR doubled decimal/comma ("0.,5" -> "0.5"), OCR prime for degree ("8X 45'" -> "8X 45°", never in DMS like "12° 30'"),
    # circled ① before digit ("①4" -> "Ø4"), "@ 70" -> "Ø70", "D86" -> "Ø86"
    norm = re.sub(r"(\d)\.,(\d)", r"\1.\2", norm)
    if "°" not in norm:
        norm = re.sub(r"(?<=\d)\s*'(?=\s*$)", "°", norm)
    norm = re.sub(r"^①\s*(?=\d)", "Ø", norm)
    norm = re.sub(r"^@\s+(?=\d)", "Ø", norm)
    norm = re.sub(r"^D(?=\d{2,3}(?:\.\d+)?(?:\s|$|[±+\-/]))", "Ø", norm)
    # Compound labels: "12Hole-Ø20" -> "12X Ø20", "Ø50 Hole" -> "Ø50", "Center=100" -> "100", "R12 spherical" -> "SR12"
    norm = re.sub(r"^(\d+)\s*Holes?\s*[-–:]\s*", r"\1X ", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\s+Holes?\s*$", "", norm, flags=re.IGNORECASE)
    norm = re.sub(r"^Center\s*[:=]\s*", "", norm, flags=re.IGNORECASE)
    if re.search(r"\bspherical\b", norm, re.IGNORECASE):
        norm = re.sub(r"\bspherical\b", "", norm, flags=re.IGNORECASE).strip()
        extra_notes.append("spherical")
    # Prose hole patterns: "3 holes M8 depth 25", "8 holes M8 equidistant", "4 holes equally spaced on Ø40"
    m_prose_pcd = re.match(
        rf"^(\d+)\s*holes?\s+(?:equally\s+spaced|equidistant|eq\.?\s*sp\.?)\s+(?:on\s+)?(?:Ø|DIA\.?)?\s*({_NUM})(.*)$",
        norm,
        re.IGNORECASE,
    )
    if m_prose_pcd:
        norm = f"{m_prose_pcd.group(1)}X Ø{m_prose_pcd.group(2)} {m_prose_pcd.group(3)}".strip()
        extra_notes.append("equally spaced on PCD")
    m_prose_thr = re.match(
        r"^(\d+)\s*holes?\s+(M\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?)(.*)$",
        norm,
        re.IGNORECASE,
    )
    if m_prose_thr:
        tail_th = re.sub(r"\b(?:equidistant|equally\s+spaced)\b", "", m_prose_thr.group(3), flags=re.IGNORECASE).strip()
        norm = f"{m_prose_thr.group(1)}X {m_prose_thr.group(2)} {tail_th}".strip()
        if "equidistant" in m_prose_thr.group(3).lower():
            extra_notes.append("equidistant")
    # French chamfer ("10 à 45°") & prose chamfer ("Chamfer 5 at 45 deg.") & OCR "5x450" -> "5 x 45°"
    norm = re.sub(rf"^({_NUM})\s*[àa]\s*(45|30|60)\s*(?:°|deg\.?)?", r"\1 x \2°", norm, flags=re.IGNORECASE)
    norm = re.sub(rf"^CHAMFER\s+({_NUM})\s+at\s+({_NUM})\s*(?:deg\.?|°)", r"CHAMFER \1 x \2°", norm, flags=re.IGNORECASE)
    norm = re.sub(rf"^({_NUM})\s*[xX×]\s*450\s*$", r"\1 x 45°", norm)
    # Trailing "X<qty>" on radius (e.g. "R1.50X10" -> "10X R1.50")
    m_r_trail_q = re.fullmatch(rf"(R\s*{_NUM})\s*[xX×]\s*(\d{{1,2}})", norm, re.IGNORECASE)
    if m_r_trail_q:
        norm = f"{m_r_trail_q.group(2)}X {m_r_trail_q.group(1)}"

    # Preserve measurement-method qualifiers like "OVER Ø2.5 GAGE BALL" while keeping primary diameter nominal
    m_over = re.search(r"\s+\bOVER\s+(?:[Øgø⌀∅p]?\s*\d+(?:[.,]\d+)?(?:\s*[±+\-]\s*\d+(?:[.,]\d+)?)?)(?:\s+(?:GAU?GE\s*BALLS?|BALLS?|PINS?|WIRES?))?\s*$", norm, re.IGNORECASE)
    if m_over:
        extra_notes.append(m_over.group(0).strip())
        norm = norm[: m_over.start()].strip(" ,;:-")

    # Reject dash-delimited drawing/part numbers (e.g. "5710157-01000", "9611104-01000")
    if _PART_NUMBER_DASH_RE.fullmatch(norm):
        return None

    # Prefix quantity: "2x", "4X", "2 x", "2×"
    qty = 1
    m_qty = re.match(r"^(\d+)\s*[xX×]\s*(.+)$", norm)
    if m_qty:
        # Don't mistake chamfer "5x45°", "3x45", or "10 x 45° Typ" for qty=10 on angle 45,
        # while preserving bolt-circle angular spacing like "8X 45°" (qty=8, 45°).
        rhs_q = m_qty.group(2).strip()
        is_bolt_angle = bool(re.match(r"^\d+X\s+45\s*°$", norm))
        is_chamfer_tail = bool(re.fullmatch(r"45\s*°?(?:\s+(?:TYP(?:ICAL)?\.?|REF\.?|MAX\.?|MIN\.?))?", rhs_q, re.I))
        has_chamfer_qual = bool(re.search(r"\b(?:TYP(?:ICAL)?|REF|MAX|MIN)\b", rhs_q, re.I))
        if (is_bolt_angle and not has_chamfer_qual) or not is_chamfer_tail:
            qty = int(m_qty.group(1))
            norm = rhs_q
        else:
            norm = f"{m_qty.group(1)} x {rhs_q}"
    hole_count = qty if pcd_diameter is not None else None
    if pcd_diameter is not None:
        count_match = re.search(r"\b(\d+)\s*(?:HOLES?|HOLS?)\b", norm, re.IGNORECASE)
        if count_match:
            hole_count = int(count_match.group(1))
            qty = hole_count
            norm = (norm[:count_match.start()] + norm[count_match.end():]).strip(" ,;:-")
            norm = re.sub(r"\s*[,;]\s*[,;]+\s*", " ", norm).strip(" ,;:-")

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

    # Extended global 2D engineering drawing patterns (SØ/SR/CR/□/HEX/A/F, DMS angles,
    # arc/chord length, extended threads MJ/Tr/ACME/Rd/Pg/G/R/Rp/Rc/BSF/BA/UNJ/UNR/#10-32,
    # ISO 286 fits, fractional & feet-inches, taper/slope/Morse/draft, cbore/csk/sf,
    # slot/keyway/groove/undercut/knurl/DIN, ISO 13715 edge break, sheet metal bend,
    # ISO 2553 weld, hardness & case depth, multi-language qualifiers).
    ext_hit = parse_extended_engineering_pattern(
        raw,
        norm,
        default_unit=force_unit or default_unit,
        qty=qty,
        is_reference=is_reference,
    )
    if ext_hit is not None:
        if pcd_diameter is not None:
            ext_hit["pcd_diameter"] = pcd_diameter
            ext_hit["hole_count"] = hole_count
            ext_hit["start_angle_deg"] = 0.0
        if (
            not is_reference
            and ext_hit.get("tol_plus") is None
            and ext_hit.get("tol_minus") is None
            and ext_hit.get("type") != "thread"
            and ext_hit.get("sub_type") not in ("weld", "hardness", "iso_fit", "morse_taper", "sheet_metal_bend", "standard_feature")
            and general_tolerance is not None
        ):
            gen_tol_ext = general_tolerance.get_general_tolerance(
                float(ext_hit["nominal"]),
                int(ext_hit.get("decimals") or 0),
                is_angle=(ext_hit.get("type") == "angle"),
                is_chamfer=(ext_hit.get("type") == "chamfer"),
            )
            if gen_tol_ext is not None:
                ext_hit["tol_plus"] = _round_num(gen_tol_ext)
                ext_hit["tol_minus"] = _round_num(gen_tol_ext)
                ext_hit["min"] = _round_num(float(ext_hit["nominal"]) - gen_tol_ext)
                ext_hit["max"] = _round_num(float(ext_hit["nominal"]) + gen_tol_ext)
                std_lbl_ext = (general_tolerance.standard or "").strip()
                if std_lbl_ext and std_lbl_ext != "Unspecified":
                    ext_hit["needs_review"] = False
                    ext_hit["note"] = (
                        f"{ext_hit['note']}; tolerance assumed from general tolerance ({std_lbl_ext})"
                        if ext_hit.get("note")
                        else f"tolerance assumed from general tolerance ({std_lbl_ext})"
                    )
        return ext_hit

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
        m_mth = re.match(
            rf"^M\s*(?=\d)({_NUM})(?:\s*[xX×]\s*({_NUM}))?(?:\s*[-–]\s*([1-9][A-Za-z](?:[1-9][A-Za-z])?))?(?:\s+(.*)|$)$",
            body,
            re.IGNORECASE,
        )
        m_uth = re.match(
            rf"^(\d+\s*/\s*\d+|{_NUM})\s*[\"″]?\s*[-–]\s*(\d+(?:\.\d+)?)\s*(UNC|UNF|UNEF|UNS|NPT|NPTF|BSP[PF]?|BSW)\b(?:\s*[-–]\s*([123][AB]\b|LH|RH))?(.*)$",
            body,
            re.IGNORECASE,
        )
        if m_mth and (_to_float(m_mth.group(1)) <= 200.0 or m_mth.group(2) is not None):
            d_s, p_s, cls_s, th_tail = m_mth.groups()
            dim_type = "thread"
            unit = force_unit or "mm"
            nominal = _to_float(d_s)
            decimals = _count_decimals(d_s)
            pitch_val = _to_float(p_s) if p_s else None
            thread_designation = f"M{d_s}" + (f"x{p_s}" if p_s else "") + (f"-{cls_s}" if cls_s else "")
            has_tol = True
            tail = (th_tail or "").strip()
            m_th_dep = re.search(rf"(?:[↓↧]|DEPTH|DEEP|DP\.?)\s*[:=]?\s*({_NUM})", tail, re.I)
            if m_th_dep:
                depth_val = _to_float(m_th_dep.group(1))
                tail = (tail[:m_th_dep.start()] + " " + tail[m_th_dep.end():]).strip()
            extra_notes.append(f"thread {thread_designation}")
        elif m_uth:
            dia_s, tpi_s, series_s, cls_s, th_tail = m_uth.groups()
            dim_type = "thread"
            if "/" in dia_s:
                n_s, d_den = [p.strip() for p in dia_s.split("/", 1)]
                nominal = _round_num(float(n_s) / float(d_den)) if float(d_den) > 0 else _to_float(n_s)
                decimals = 4
            else:
                nominal = _to_float(dia_s)
                decimals = _count_decimals(dia_s)
            tpi_v = _to_float(tpi_s)
            pitch_val = _round_num(1.0 / tpi_v) if tpi_v and tpi_v > 0 else None
            unit = force_unit or ("in" if ("/" in dia_s or "." in dia_s or nominal < 4.0) else default_unit)
            thread_designation = f"{dia_s}-{tpi_s} {series_s.upper()}" + (f"-{cls_s.upper()}" if cls_s else "")
            has_tol = True
            tail = (th_tail or "").strip()
            extra_notes.append(f"thread {thread_designation}")

    # -----------------------------------------------------------------------
    # Pattern 2: Depth & Thickness (e.g. "↓15", "15 DEEP", "THICKNESS 10", "DEPTH 0.05mm-0.15mm")
    # -----------------------------------------------------------------------
    if nominal is None:
        m_dep_range = re.match(
            rf"^(?:[↓↧]|DEPTH\b|DP\b)\s*({_NUM})\s*(mm|cm|m|in)?\s*[-–~]\s*({_NUM})\s*(mm|cm|m|in)?(.*)$",
            body,
            re.IGNORECASE,
        )
        m_dep1 = re.match(rf"^(?:[↓↧]|DEPTH\b|DP\b)\s*({_NUM})(.*)$", body, re.IGNORECASE)
        m_dep2 = re.match(rf"^({_NUM})\s*(?:DEEP|DEPTH)\b(.*)$", body, re.IGNORECASE)
        m_thk1 = re.match(rf"^(?:WALL\s+)?(?:THICKNESS|THK\.?)\s*[:=]?\s*({_NUM})(.*)$", body, re.IGNORECASE)
        m_thk2 = re.match(rf"^({_NUM})\s*(?:THICKNESS|THK\.?)\b(.*)$", body, re.IGNORECASE)
        if m_dep_range:
            lo_v = _to_float(m_dep_range.group(1))
            hi_v = _to_float(m_dep_range.group(3))
            if lo_v is not None and hi_v is not None and hi_v >= lo_v:
                dim_type = "depth"
                min_v = _round_num(lo_v)
                max_v = _round_num(hi_v)
                nominal = _round_num((lo_v + hi_v) / 2.0)
                half_r = _round_num((hi_v - lo_v) / 2.0)
                tol_plus = half_r
                tol_minus = half_r
                has_tol = True
                decimals = max(_count_decimals(m_dep_range.group(1)), _count_decimals(m_dep_range.group(3)))
                u_dep = (m_dep_range.group(4) or m_dep_range.group(2) or "").lower()
                if u_dep:
                    force_unit = u_dep
                tail = (m_dep_range.group(5) or "").strip()
                extra_notes.append(f"range {m_dep_range.group(1)}-{m_dep_range.group(3)}")
        if nominal is None and m_dep1 and not re.match(r"^\s*°", m_dep1.group(2) or ""):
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

    # Pattern 2a: Stacked unilateral '0 / -0.x' collapsed by OCR into 'N.0.x' (e.g. '67.0.2' -> '67 +0/-0.2')
    if nominal is None:
        m_stk_z = re.fullmatch(r"((?:Ø|R)?\s*\d+)\.0\.(\d{1,2})", body.strip())
        if m_stk_z:
            body = f"{m_stk_z.group(1)} +0/-0.{m_stk_z.group(2)}"
            penalty += 0.12
            force_needs_review = True
            extra_notes.append("stacked unilateral 0/-tol recovered from OCR")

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
        m_dia = re.match(rf"^(?:Ø|DIA\.?|PHI\.?)\s*({_NUM})(.*)$", body, re.IGNORECASE)
        m_rad = re.match(rf"^(?:R|RAD\.?)\s*({_NUM})(.*)$", body, re.IGNORECASE)
        m_lin = re.match(rf"^({_NUM})(.*)$", body)
        if m_dia:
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
        # Future-proof universal structural fallback for unseen / novel 2D drawing callout structures
        return parse_unknown_structure(
            raw,
            norm,
            default_unit=force_unit or default_unit,
            qty=qty,
            is_reference=is_reference,
        )

    # Reject invalid zero/non-positive chamfer, radius, or diameter (e.g. OCR-clipped '2xC0.')
    if nominal <= 0.0 and dim_type in ("chamfer", "radius", "diameter"):
        return None

    # Parse trailing callout qualifiers ("4X", "THRU", "TYP", "KEY") cleanly before tolerance parsing
    if tail:
        tail_key_stripped = re.sub(r"\s*\bKEY(?:\s+CHARACTERISTIC)?\b\s*$", "", tail, flags=re.IGNORECASE).strip()
        if tail_key_stripped != tail.strip():
            tail = tail_key_stripped
            extra_notes.append("KEY characteristic")
    if tail:
        tail, qty, thru, q_notes = _extract_suffix_qualifiers(tail, qty)
        extra_notes.extend(q_notes)
        if dim_type == "linear" and thru and any(
            k in " ".join(q_notes).lower() for k in ("spotface", "counterbore", "countersink")
        ):
            dim_type = "diameter"

    # Parse tolerance tail if not already set by limit form
    is_max_or_min = False
    if not has_tol and tail:
        tp, tm, ok_tol, tol_note, is_mm_lim = _extract_tolerance_from_tail(tail, nominal)
        if ok_tol:
            tol_plus, tol_minus, has_tol, is_max_or_min = tp, tm, True, is_mm_lim
            if tol_note:
                extra_notes.append(tol_note)
        elif tail.strip():
            # Unparsed trailing text left over -> try universal structural fallback for novel engineering syntax
            clean_tail = tail.strip()
            allowed_tail_re = r"\b(?:TYP|REF|MAX|MIN|DEEP|THK|THRU|THROUGH|TAP|THREAD|LH|RH|KEY|DEPTH\s+SHOWN|TO\s+DEPTH(?:\s+SHOWN)?)\b"
            if re.search(r"[A-Za-z]{3,}", clean_tail) and not re.search(allowed_tail_re, clean_tail, re.I):
                fb_hit = parse_unknown_structure(
                    raw,
                    norm,
                    default_unit=force_unit or default_unit,
                    qty=qty,
                    is_reference=is_reference,
                )
                if fb_hit is not None:
                    return fb_hit
                return None
            if dim_type != "thread" or not re.search(allowed_tail_re, clean_tail, re.I):
                penalty += 0.15
                extra_notes.append(f"unparsed suffix: {clean_tail}")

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
        has_unread_tol_suffix = any(
            n.startswith("unparsed suffix:") and bool(re.search(r"[:\d]", n.split(":", 1)[1]))
            for n in extra_notes
        )
        if has_unread_tol_suffix:
            force_needs_review = True
        if not has_tol and not has_unread_tol_suffix and dim_type != "thread" and general_tolerance is not None:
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
        pcd_diameter=pcd_diameter,
        hole_count=hole_count,
        start_angle_deg=0.0 if pcd_diameter is not None else None,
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
