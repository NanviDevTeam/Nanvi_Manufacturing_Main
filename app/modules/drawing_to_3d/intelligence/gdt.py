"""Geometric Dimensioning and Tolerancing (GD&T) Module.
Implements:
1. The 5 GD&T Control Categories (Form, Orientation, Location, Profile, Runout)
2. Standards: ASME Y14.5, ISO 1101, ISO GPS
3. Material Condition Modifiers (MMC, LMC, RFS) & Dynamic Bonus Tolerance Calculations
4. Datum Reference Frame (DRF) & 6 Degrees of Freedom (DOF) Constraint Solver
"""
from __future__ import annotations

import re
from typing import Any

# 5 Core Categories with Standard References (ASME Y14.5 / ISO 1101 / ISO GPS)
GDT_CATEGORIES: dict[str, dict[str, Any]] = {
    "Form": {
        "description": "Controls the shape/form of a feature. Does not require a datum.",
        "controls": ["Straightness", "Flatness", "Circularity", "Cylindricity"],
        "requires_datum": False,
        "standards": ["ASME Y14.5", "ISO 1101"],
    },
    "Orientation": {
        "description": "Maintains angular relationship of a feature relative to one or more datums.",
        "controls": ["Parallelism", "Perpendicularity", "Angularity"],
        "requires_datum": True,
        "standards": ["ASME Y14.5", "ISO 1101"],
    },
    "Location": {
        "description": "Controls exact location of holes, pins, or features relative to a datum reference frame.",
        "controls": ["Position", "Concentricity", "Symmetry"],
        "requires_datum": True,
        "standards": ["ASME Y14.5", "ISO 1101", "ISO GPS"],
    },
    "Profile": {
        "description": "Controls 2D outline or complete 3D surface contour. Can be used with or without datums.",
        "controls": ["Profile of a Line", "Profile of a Surface"],
        "requires_datum": "Optional",
        "standards": ["ASME Y14.5", "ISO 1101"],
    },
    "Runout": {
        "description": "Controls surface variation during 360-degree rotation relative to a datum axis.",
        "controls": ["Circular Runout", "Total Runout"],
        "requires_datum": True,
        "standards": ["ASME Y14.5", "ISO 1101"],
    },
}

# Detailed metadata for every GD&T symbol
GDT_SYMBOLS: dict[str, dict[str, Any]] = {
    "straightness": {
        "symbol": "—",
        "unicode": "\u2014",
        "ascii": "-",
        "name": "Straightness",
        "category": "Form",
        "requires_datum": False,
        "definition": "Controls the straightness of a line element or derived median axis.",
        "application": "Shafts, guide rails, cylinder surfaces, dowel pins.",
        "inspection": "Surface plate + dial indicator or CMM.",
    },
    "flatness": {
        "symbol": "⏥",
        "unicode": "\u23E5",
        "ascii": "[_]",
        "name": "Flatness",
        "category": "Form",
        "requires_datum": False,
        "definition": "Controls flat surfaces such that all surface elements lie between two parallel planes.",
        "application": "Machine beds, mounting pads, sealing surfaces, base plates.",
        "inspection": "Precision surface plate + dial indicator, optical flat, or CMM.",
    },
    "circularity": {
        "symbol": "○",
        "unicode": "\u25CB",
        "ascii": "O",
        "name": "Circularity (Roundness)",
        "category": "Form",
        "requires_datum": False,
        "definition": "Controls roundness of cross-sectional circular features.",
        "application": "Bearings, journals, shafts, precision bores.",
        "inspection": "CMM, V-block + dial indicator, or roundness tester.",
    },
    "cylindricity": {
        "symbol": "⌭",
        "unicode": "\u232D",
        "ascii": "/O/",
        "name": "Cylindricity",
        "category": "Form",
        "requires_datum": False,
        "definition": "Controls the entire cylindrical surface (combined circularity, straightness, and taper).",
        "application": "Precision spindle shafts, hydraulic cylinders, precision bushings.",
        "inspection": "CMM or specialized roundness/cylindricity measuring instrument.",
    },
    "parallelism": {
        "symbol": "∥",
        "unicode": "\u2225",
        "ascii": "//",
        "name": "Parallelism",
        "category": "Orientation",
        "requires_datum": True,
        "definition": "Keeps a surface, center plane, or axis equidistant from a specified datum.",
        "application": "Sliding components, guide rails, mating plates.",
        "inspection": "Surface plate with dial indicator or CMM relative to datum plane.",
    },
    "perpendicularity": {
        "symbol": "⟂",
        "unicode": "\u27C2",
        "ascii": "_|_",
        "name": "Perpendicularity",
        "category": "Orientation",
        "requires_datum": True,
        "definition": "Maintains an exact 90-degree relationship relative to one or more datums.",
        "application": "Machine frames, mounting flanges, bore-to-face squareness.",
        "inspection": "Precision square + dial test indicator, or CMM.",
    },
    "angularity": {
        "symbol": "∠",
        "unicode": "\u2220",
        "ascii": "<",
        "name": "Angularity",
        "category": "Orientation",
        "requires_datum": True,
        "definition": "Controls any specified angle other than 90 degrees relative to a datum reference.",
        "application": "Chamfered faces, bevel faces, angular brackets, dovetails.",
        "inspection": "Sine bar, angle gauge blocks with indicator, or CMM.",
    },
    "position": {
        "symbol": "⌖",
        "unicode": "\u2316",
        "ascii": "(+)",
        "name": "Position",
        "category": "Location",
        "requires_datum": True,
        "definition": "Most widely used GD&T control. Defines theoretical exact position of hole or feature.",
        "application": "Bolt holes, dowel pin bores, mating boss locations.",
        "inspection": "CMM or functional Go/No-Go receiver gauge (especially at MMC).",
    },
    "concentricity": {
        "symbol": "◎",
        "unicode": "\u25CE",
        "ascii": "((O))",
        "name": "Concentricity / Coaxiality",
        "category": "Location",
        "requires_datum": True,
        "definition": "Ensures common central axis between features; controls median points of opposing elements.",
        "application": "High-speed rotating shafts, precision motor rotors, stepped pulleys.",
        "inspection": "CMM point cloud analysis or bench centers with opposed dial indicators.",
    },
    "symmetry": {
        "symbol": "⌯",
        "unicode": "\u232F",
        "ascii": "=|=",
        "name": "Symmetry",
        "category": "Location",
        "requires_datum": True,
        "definition": "Ensures equal bilateral distribution about a datum center plane.",
        "application": "Keyways, central slots, symmetrical lugs.",
        "inspection": "CMM or dial indicators referenced from datum plane.",
    },
    "profile_line": {
        "symbol": "⌒",
        "unicode": "\u2312",
        "ascii": "arc",
        "name": "Profile of a Line",
        "category": "Profile",
        "requires_datum": "Optional",
        "definition": "Controls a 2D cross-sectional line profile along any specified cutting plane.",
        "application": "Airfoil slices, stamped contours, extrusion dies.",
        "inspection": "Optical comparator, vision system, or CMM scanning.",
    },
    "profile_surface": {
        "symbol": "⌓",
        "unicode": "\u2313",
        "ascii": "[arc]",
        "name": "Profile of a Surface",
        "category": "Profile",
        "requires_datum": "Optional",
        "definition": "Controls the complete 3D surface boundary against CAD nominal geometry.",
        "application": "Turbine blades, cast housings, automotive body panels, molded parts.",
        "inspection": "3D laser scanner or continuous CMM surface probing.",
    },
    "circular_runout": {
        "symbol": "↗",
        "unicode": "\u2197",
        "ascii": "->",
        "name": "Circular Runout",
        "category": "Runout",
        "requires_datum": True,
        "definition": "Controls 2D circular variation at each individual cross-section during rotation.",
        "application": "Rotating shafts, pulley journals, coupling flanges.",
        "inspection": "V-blocks or lathe centers + dial test indicator (DTI).",
    },
    "total_runout": {
        "symbol": "⌰",
        "unicode": "\u2330",
        "ascii": "->->",
        "name": "Total Runout",
        "category": "Runout",
        "requires_datum": True,
        "definition": "Controls entire 3D surface simultaneously (axial wobble + radial runout + taper).",
        "application": "High-precision spindle shafts, turbine rotors, bearing seats.",
        "inspection": "Turned on centers with traversing dial indicator across entire length.",
    },
}

# Material Condition Modifiers
MATERIAL_CONDITIONS: dict[str, dict[str, Any]] = {
    "MMC": {
        "symbol": "Ⓜ",
        "name": "Maximum Material Condition",
        "description": "Feature contains the maximum amount of material within dimensional limits.",
        "hole": "Smallest permissible diameter (maximum metal)",
        "shaft": "Largest permissible diameter (maximum metal)",
        "bonus_tolerance": True,
        "application": "Clearance fits, assembly clearance, functional Go/No-Go plug and ring gauging.",
    },
    "LMC": {
        "symbol": "Ⓛ",
        "name": "Least Material Condition",
        "description": "Feature contains the minimum amount of material within dimensional limits.",
        "hole": "Largest permissible diameter (minimum metal)",
        "shaft": "Smallest permissible diameter (minimum metal)",
        "bonus_tolerance": True,
        "application": "Preserving minimum wall thickness, edge distance, and structural strength.",
    },
    "RFS": {
        "symbol": "Ⓢ",
        "name": "Regardless of Feature Size",
        "description": "Geometric tolerance applies strictly as specified, regardless of actual feature size.",
        "hole": "Tolerance does not change with size",
        "shaft": "Tolerance does not change with size",
        "bonus_tolerance": False,
        "application": "High-precision centering, interference press fits, dynamic balance.",
    },
}

# 7 Standard Datum Feature Types and Constrained Degrees of Freedom (Image 5)
DATUM_DOF_MAP: dict[str, dict[str, Any]] = {
    "planar_surface": {
        "feature_type": "Planar Surface (a)",
        "datum_entity": "Plane",
        "constrained_translations": 1,
        "constrained_rotations": 2,
        "total_constrained_dof": 3,
        "free_dof": 3,
        "constrained_axes": ["Tz", "Rx", "Ry"],
        "free_axes": ["Tx", "Ty", "Rz"],
        "notes": "Constrains 1 translation (perpendicular) and 2 rotations (pitch and roll).",
    },
    "width": {
        "feature_type": "Width (b)",
        "datum_entity": "Center Plane",
        "constrained_translations": 1,
        "constrained_rotations": 2,
        "total_constrained_dof": 3,
        "free_dof": 3,
        "constrained_axes": ["Ty", "Rx", "Rz"],
        "free_axes": ["Tx", "Tz", "Ry"],
        "notes": "Center plane of two parallel surfaces; constrains 1 translation and 2 rotations.",
    },
    "cylindrical": {
        "feature_type": "Cylindrical (c)",
        "datum_entity": "Axis",
        "constrained_translations": 2,
        "constrained_rotations": 2,
        "total_constrained_dof": 4,
        "free_dof": 2,
        "constrained_axes": ["Tx", "Ty", "Rx", "Ry"],
        "free_axes": ["Tz", "Rz"],
        "notes": "Axis of pin or bore; constrains 2 radial translations and 2 tilt rotations.",
    },
    "spherical": {
        "feature_type": "Spherical (d)",
        "datum_entity": "Point (Center)",
        "constrained_translations": 3,
        "constrained_rotations": 0,
        "total_constrained_dof": 3,
        "free_dof": 3,
        "constrained_axes": ["Tx", "Ty", "Tz"],
        "free_axes": ["Rx", "Ry", "Rz"],
        "notes": "Sphere center locks all 3 translations; all 3 rotations remain unconstrained.",
    },
    "conical": {
        "feature_type": "Conical (e)",
        "datum_entity": "Axis & Gauge Plane",
        "constrained_translations": 3,
        "constrained_rotations": 2,
        "total_constrained_dof": 5,
        "free_dof": 1,
        "constrained_axes": ["Tx", "Ty", "Tz", "Rx", "Ry"],
        "free_axes": ["Rz"],
        "notes": "Taper axis and stop plane constrain 3 translations and 2 rotations. 1 rotation free.",
    },
    "linear_extrusion": {
        "feature_type": "Linear Extrusion (f)",
        "datum_entity": "2 Planes (Intersection Axis)",
        "constrained_translations": 2,
        "constrained_rotations": 3,
        "total_constrained_dof": 5,
        "free_dof": 1,
        "constrained_axes": ["Tx", "Ty", "Rx", "Ry", "Rz"],
        "free_axes": ["Tz"],
        "notes": "Elongated slot or extruded shape locks 2 translations and 3 rotations. 1 translation along axis free.",
    },
    "complex": {
        "feature_type": "Complex / 3-Plane DRF (g)",
        "datum_entity": "3 Planes (Datum Reference Frame A|B|C)",
        "constrained_translations": 3,
        "constrained_rotations": 3,
        "total_constrained_dof": 6,
        "free_dof": 0,
        "constrained_axes": ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"],
        "free_axes": [],
        "notes": "Primary + Secondary + Tertiary datums fully constrain all 6 degrees of freedom.",
    },
}


# Canonical ASME Y14.5 / ISO 1101 GD&T validation sets
VALID_GDT_CATEGORIES: frozenset[str] = frozenset(GDT_CATEGORIES.keys())
VALID_GDT_CONTROL_KEYS: frozenset[str] = frozenset(GDT_SYMBOLS.keys())

# Official Unicode symbols (and standard typography variants) for the 14 GD&T controls ONLY
GDT_SYMBOL_VARIANTS: dict[str, tuple[str, ...]] = {
    "straightness": ("⎯", "⏤", "—"),
    "flatness": ("⏥",),
    "circularity": ("○", "◯"),
    "cylindricity": ("⌭",),
    "parallelism": ("∥", "⫽"),
    "perpendicularity": ("⟂", "⊥"),
    "angularity": ("∠",),
    "position": ("⌖",),
    "concentricity": ("◎",),
    "symmetry": ("⌯",),
    "profile_line": ("⌒",),
    "profile_surface": ("⌓",),
    "total_runout": ("⌰", "↗↗"),
    "circular_runout": ("↗",),
}

GDT_ALLOWED_SYMBOLS: frozenset[str] = frozenset(
    sym for syms in GDT_SYMBOL_VARIANTS.values() for sym in syms
)

# Explicit non-GD&T drawing symbols that must NEVER be accepted in the GD&T section
NON_GDT_REJECT_SYMBOLS: tuple[str, ...] = ("↔", "↕", "↧", "↓", "√", "⌴", "⌵")


def normalize_gdt_control_key(key: str | None) -> str:
    """Normalize a GD&T characteristic key (e.g. 'gdt:circular_runout' -> 'circular_runout')."""
    k = str(key or "").strip().lower()
    if k.startswith("gdt:"):
        k = k[4:]
    elif k.startswith("gdt_"):
        k = k[4:]
    aliases = {
        "pos": "position",
        "true_position": "position",
        "perp": "perpendicularity",
        "perpendicular": "perpendicularity",
        "parallel": "parallelism",
        "roundness": "circularity",
        "coaxiality": "concentricity",
        "coaxial": "concentricity",
        "runout": "circular_runout",
        "profile_of_a_line": "profile_line",
        "line_profile": "profile_line",
        "profile_of_a_surface": "profile_surface",
        "surface_profile": "profile_surface",
    }
    return aliases.get(k, k)


def is_valid_gdt_control(
    *,
    control_key: str | None = None,
    category: str | None = None,
    symbol: str | None = None,
    raw: str | None = None,
) -> bool:
    """Return True ONLY for genuine ASME Y14.5 / ISO 1101 GD&T geometric controls (never linear/size/roughness)."""
    raw_s = str(raw or "").strip()
    if raw_s and any(bad in raw_s for bad in NON_GDT_REJECT_SYMBOLS):
        return False
    if category is not None and str(category).strip() not in VALID_GDT_CATEGORIES:
        return False
    if symbol is not None and str(symbol).strip() not in GDT_ALLOWED_SYMBOLS:
        return False
    if control_key is not None:
        nk = normalize_gdt_control_key(control_key)
        if nk not in VALID_GDT_CONTROL_KEYS:
            return False
    return True


def parse_feature_control_frame(text: str) -> dict[str, Any] | None:
    """Parse a strict GD&T Feature Control Frame string (e.g. '[⌖|Ø0.3Ⓜ|A|B|C]' or '⊥ 0.02 A').

    Strictly accepts ONLY the 14 ASME Y14.5 / ISO 1101 geometric characteristic symbols/controls.
    Rejects non-GD&T linear dimensions, diameter/bore sizes, radii, chamfers, threads, and surface finish.
    """
    if not text:
        return None
    raw_orig = str(text).strip()
    if not raw_orig:
        return None

    # Immediately reject explicit non-GD&T symbols (linear ↔/↕/↧, roughness √, counterbore ⌴, countersink ⌵)
    if any(bad in raw_orig for bad in NON_GDT_REJECT_SYMBOLS):
        return None

    # Reject surface roughness (Ra/Rz/Rp/Rt) and plain ± bilateral size tolerances
    if re.search(r"\b(?:ra|rz|rp|rt)\s*[≤<=]?\s*\d", raw_orig, re.IGNORECASE):
        return None
    if "±" in raw_orig:
        return None

    raw = raw_orig.strip("[]|").strip()
    if not raw:
        return None

    # Match strict GD&T symbol or keyword (order matters: total_runout before circular_runout; profile_surface before profile_line)
    ordered_keys = [
        "total_runout",
        "circular_runout",
        "profile_surface",
        "profile_line",
        "perpendicularity",
        "parallelism",
        "angularity",
        "position",
        "concentricity",
        "symmetry",
        "flatness",
        "cylindricity",
        "circularity",
        "straightness",
    ]

    control_key = None
    sym_matched = None
    for k in ordered_keys:
        v = GDT_SYMBOLS[k]
        patterns: list[str] = []
        if k == "straightness":
            # Match ⎯ / ⏤ anywhere; match em-dash — ONLY at start of FCF followed by separator/number
            patterns.extend([
                re.escape("⎯"),
                re.escape("⏤"),
                r"^\s*—\s*(?:\|\s*|\s+)(?:[Ø⌀@]\s*)?\d",
                r"\bstraightness\b",
            ])
        elif k == "flatness":
            patterns.extend([re.escape("⏥"), r"\[_\]", r"\bflatness\b"])
        elif k == "circularity":
            patterns.extend([re.escape("○"), re.escape("◯"), r"\bcircularity\b", r"\broundness\b"])
        elif k == "cylindricity":
            patterns.extend([re.escape("⌭"), r"/O/", r"\bcylindricity\b"])
        elif k == "parallelism":
            patterns.extend([re.escape("∥"), re.escape("⫽"), r"(?<![:\w])//(?![/\w])", r"\bparallelism\b", r"\bparallel\b"])
        elif k == "perpendicularity":
            patterns.extend([re.escape("⟂"), re.escape("⊥"), r"_\|_", r"\bperpendicularity\b", r"\bperpendicular\b", r"\bperp\b"])
        elif k == "angularity":
            # Reject plain degree angles/chamfers like "45°" or "2x45°" unless framed as an FCF
            if "°" in raw_orig and "|" not in raw_orig and not re.search(r"\bangularity\b", raw, re.IGNORECASE):
                continue
            patterns.extend([re.escape("∠"), r"\bangularity\b"])
        elif k == "position":
            patterns.extend([re.escape("⌖"), r"\(\+\)", r"\btrue\s+position\b", r"\bposition\b", r"\bpos\b"])
        elif k == "concentricity":
            patterns.extend([re.escape("◎"), r"\(\(O\)\)", r"\bconcentricity\b", r"\bcoaxiality\b", r"\bcoaxial\b"])
        elif k == "symmetry":
            patterns.extend([re.escape("⌯"), r"=\|=", r"\bsymmetry\b"])
        elif k == "profile_line":
            patterns.extend([re.escape("⌒"), r"\bprofile\s+of\s+a\s+line\b", r"\bline\s+profile\b", r"\bprofile_line\b"])
        elif k == "profile_surface":
            patterns.extend([re.escape("⌓"), r"\bprofile\s+of\s+a\s+surface\b", r"\bsurface\s+profile\b", r"\bprofile_surface\b"])
        elif k == "total_runout":
            patterns.extend([re.escape("⌰"), re.escape("↗↗"), r"\btotal\s+runout\b", r"\btotal_runout\b"])
        elif k == "circular_runout":
            patterns.extend([re.escape("↗"), r"\bcircular\s+runout\b", r"\bcircular_runout\b", r"(?<!total\s)\brunout\b"])

        for pat in patterns:
            if re.search(pat, raw, re.IGNORECASE):
                control_key = k
                sym_matched = v["symbol"]
                break
        if control_key:
            break

    if not control_key:
        return None

    meta = GDT_SYMBOLS[control_key]

    # Diameter zone symbol (Ø or ⌀)
    has_dia = bool(re.search(r"[Ø⌀@]", raw))

    # Tolerance value
    tol_m = re.search(r"(?:[Ø⌀@]\s*)?(\d+(?:\.\d+)?|\.\d+)", raw)
    tol_val = float(tol_m.group(1)) if tol_m else None

    # Modifier: MMC (Ⓜ/M), LMC (Ⓛ/L), RFS (Ⓢ/S)
    modifier = "RFS"
    if "Ⓜ" in raw or re.search(r"(?:\bM\b|\(M\)|M(?=[|\]\s]))", raw):
        modifier = "MMC"
    elif "Ⓛ" in raw or re.search(r"(?:\bL\b|\(L\)|L(?=[|\]\s]))", raw):
        modifier = "LMC"

    # Datums (e.g. A, B, C) — extract tokens that appear after tolerance or pipe
    datums: list[str] = []
    # Strip the control keyword words first so single letters in words never confuse datum parsing
    datum_search_area = raw[tol_m.end():] if tol_m else raw
    datum_matches = re.findall(r"(?:^|[\s|\[\]])([A-Z])(?=[ⓂⓁⓈ\s|\]\-]|$)", datum_search_area)
    for d in datum_matches:
        if d not in ("M", "L", "S") and d not in datums:
            datums.append(d)

    return {
        "raw": raw_orig,
        "control_key": control_key,
        "name": meta["name"],
        "symbol": sym_matched,
        "category": meta["category"],
        "requires_datum": meta["requires_datum"],
        "diameter_zone": has_dia,
        "tolerance": tol_val,
        "modifier": modifier,
        "modifier_symbol": MATERIAL_CONDITIONS[modifier]["symbol"],
        "datums": datums,
        "inspection": meta["inspection"],
        "definition": meta["definition"],
    }


def calculate_bonus_tolerance(
    feature_type: str,
    nominal_size: float,
    tol_plus: float,
    tol_minus: float,
    base_gdt_tolerance: float,
    modifier: str = "MMC",
    actual_produced_size: float | None = None,
) -> dict[str, Any]:
    """Calculate MMC / LMC bonus tolerance and total allowable tolerance.
    Follows ASME Y14.5 / ISO 1101 rules:
    - Hole at MMC = Smallest size (Nominal - tol_minus)
    - Hole at LMC = Largest size (Nominal + tol_plus)
    - Shaft at MMC = Largest size (Nominal + tol_plus)
    - Shaft at LMC = Smallest size (Nominal - tol_minus)
    - Bonus tolerance = Departure from specified material condition
    """
    ft = "hole" if "hole" in feature_type.lower() or "bore" in feature_type.lower() or "internal" in feature_type.lower() else "shaft"
    mod = modifier.upper()
    if mod not in ("MMC", "LMC", "RFS"):
        mod = "RFS"

    # Calculate limits of size
    tol_plus = abs(float(tol_plus))
    tol_minus = abs(float(tol_minus))
    nominal = float(nominal_size)

    if ft == "hole":
        mmc_size = round(nominal - tol_minus, 4)
        lmc_size = round(nominal + tol_plus, 4)
    else:  # shaft
        mmc_size = round(nominal + tol_plus, 4)
        lmc_size = round(nominal - tol_minus, 4)

    min_size = min(mmc_size, lmc_size)
    max_size = max(mmc_size, lmc_size)

    # Actual size defaults to nominal if not specified
    actual = float(actual_produced_size) if actual_produced_size is not None else nominal

    # Check size tolerance
    in_size_tolerance = (min_size - 1e-6) <= actual <= (max_size + 1e-6)

    bonus_tolerance = 0.0
    formula_desc = ""

    if mod == "MMC":
        if ft == "hole":
            # For a hole, departure from MMC is when the hole is larger than minimum hole
            bonus_tolerance = max(0.0, actual - mmc_size)
            formula_desc = f"Bonus = Actual Size ({actual:.3f}) - MMC Size ({mmc_size:.3f}) = {bonus_tolerance:.3f} mm"
        else:
            # For a shaft, departure from MMC is when shaft is smaller than maximum shaft
            bonus_tolerance = max(0.0, mmc_size - actual)
            formula_desc = f"Bonus = MMC Size ({mmc_size:.3f}) - Actual Size ({actual:.3f}) = {bonus_tolerance:.3f} mm"
    elif mod == "LMC":
        if ft == "hole":
            # For hole at LMC, departure from LMC is when hole is smaller than maximum hole
            bonus_tolerance = max(0.0, lmc_size - actual)
            formula_desc = f"Bonus = LMC Size ({lmc_size:.3f}) - Actual Size ({actual:.3f}) = {bonus_tolerance:.3f} mm"
        else:
            # For shaft at LMC, departure from LMC is when shaft is larger than minimum shaft
            bonus_tolerance = max(0.0, actual - lmc_size)
            formula_desc = f"Bonus = Actual Size ({actual:.3f}) - LMC Size ({lmc_size:.3f}) = {bonus_tolerance:.3f} mm"
    else:  # RFS
        bonus_tolerance = 0.0
        formula_desc = "Regardless of Feature Size (RFS): Bonus tolerance is 0.000 mm"

    total_allowable_tolerance = round(base_gdt_tolerance + bonus_tolerance, 4)

    return {
        "feature_type": ft,
        "nominal_size": nominal,
        "upper_limit": max_size,
        "lower_limit": min_size,
        "mmc_size": mmc_size,
        "lmc_size": lmc_size,
        "modifier": mod,
        "modifier_symbol": MATERIAL_CONDITIONS[mod]["symbol"],
        "actual_size": actual,
        "in_size_tolerance": in_size_tolerance,
        "base_gdt_tolerance": base_gdt_tolerance,
        "bonus_tolerance": round(bonus_tolerance, 4),
        "total_allowable_tolerance": total_allowable_tolerance,
        "formula": formula_desc,
        "summary": (
            f"Under {mod}, actual size {actual:.3f}mm yields a bonus tolerance of "
            f"+{bonus_tolerance:.3f}mm, giving total allowable tolerance of Ø{total_allowable_tolerance:.3f}mm."
        ),
    }


def analyze_datum_dofs(datums: list[str | dict]) -> dict[str, Any]:
    """Analyze constrained vs free Degrees of Freedom (DOF) for a given datum reference frame.
    Solves rigid body 6 DOFs:
    Translations: Tx (X-axis), Ty (Y-axis), Tz (Z-axis)
    Rotations: Rx (roll), Ry (pitch), Rz (yaw)
    """
    total_dofs = {"Tx": False, "Ty": False, "Tz": False, "Rx": False, "Ry": False, "Rz": False}
    breakdown = []

    # Map typical 3-datum reference framework (Primary A, Secondary B, Tertiary C)
    for idx, datum_item in enumerate(datums):
        d_name = datum_item if isinstance(datum_item, str) else datum_item.get("name", f"Datum_{idx+1}")
        d_type = datum_item.get("type", "planar_surface") if isinstance(datum_item, dict) else ("planar_surface" if idx == 0 else ("linear_extrusion" if idx == 1 else "width"))

        feature_info = DATUM_DOF_MAP.get(d_type, DATUM_DOF_MAP["planar_surface"])

        # Determine which DOFs are locked by this step
        locked_by_this = []
        if idx == 0:  # Primary Datum (e.g. Planar base)
            # Locks 1 translation (Tz) and 2 rotations (Rx, Ry)
            for axis in ["Tz", "Rx", "Ry"]:
                if not total_dofs[axis]:
                    total_dofs[axis] = True
                    locked_by_this.append(axis)
            role = "Primary Datum (Establishes orientation & normal plane)"
        elif idx == 1:  # Secondary Datum (e.g. Side edge or cylinder axis)
            # Locks 1 translation (Ty) and 1 rotation (Rz)
            for axis in ["Ty", "Rz"]:
                if not total_dofs[axis]:
                    total_dofs[axis] = True
                    locked_by_this.append(axis)
            role = "Secondary Datum (Establishes origin axis & angular orientation)"
        elif idx == 2:  # Tertiary Datum (e.g. End stop)
            # Locks remaining translation (Tx)
            for axis in ["Tx"]:
                if not total_dofs[axis]:
                    total_dofs[axis] = True
                    locked_by_this.append(axis)
            role = "Tertiary Datum (Establishes final coordinate origin stop)"
        else:
            role = "Auxiliary Datum"

        breakdown.append({
            "datum": d_name,
            "role": role,
            "feature_type": feature_info["feature_type"],
            "constrained_axes": locked_by_this,
        })

    constrained_count = sum(1 for v in total_dofs.values() if v)
    free_count = 6 - constrained_count

    return {
        "dof_status": total_dofs,
        "constrained_count": constrained_count,
        "free_count": free_count,
        "is_fully_constrained": constrained_count == 6,
        "datum_chain": breakdown,
        "free_axes": [k for k, v in total_dofs.items() if not v],
        "constrained_axes": [k for k, v in total_dofs.items() if v],
        "summary": (
            f"Datum Reference Frame constrains {constrained_count}/6 DOFs. "
            f"{'Part is fully constrained (0 DOF free).' if constrained_count == 6 else f'{free_count} DOF(s) remain free: ' + ', '.join([k for k, v in total_dofs.items() if not v])}"
        ),
    }


def extract_gdt_from_drawing_data(text: str, dimensions: list[dict] | None = None) -> list[dict[str, Any]]:
    """Scan drawing text and dimension list to extract ONLY genuine GD&T feature control frames."""
    results: list[dict[str, Any]] = []
    seen = set()

    # Regex to detect bracketed or formatted GD&T feature control frames (ASME Y14.5 / ISO 1101 symbols only)
    patterns = [
        r"\[([⌖∥⫽⟂⊥∠⏥⎯⏤—○◯⌭◎⌯⌒⌓↗⌰]|position|parallelism|perpendicularity|angularity|flatness|straightness|circularity|roundness|cylindricity|concentricity|symmetry|profile\s+of\s+a\s+(?:line|surface)|(?:circular|total)\s+runout|runout)[^\]]+\]",
        r"(?:(?:⌖|∥|⫽|⟂|⊥|∠|⏥|⎯|⏤|○|◯|⌭|◎|⌯|⌒|⌓|↗|⌰)|(?:true\s+position|position|perp(?:endicularity)?|parallel(?:ism)?|angularity|flatness|straightness|circularity|cylindricity|concentricity|symmetry|(?:circular|total)\s+runout|runout))\s+(?:[Ø⌀@]\s*)?\d+(?:\.\d+)?(?:\s*[ⓂⓁⓈML])?(?:\s+[A-Z])*",
    ]

    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            raw = m.group(0).strip()
            parsed = parse_feature_control_frame(raw)
            if (
                parsed
                and parsed.get("tolerance") is not None
                and is_valid_gdt_control(
                    control_key=parsed.get("control_key"),
                    category=parsed.get("category"),
                    symbol=parsed.get("symbol"),
                    raw=parsed.get("raw"),
                )
                and parsed["raw"] not in seen
            ):
                seen.add(parsed["raw"])
                results.append(parsed)

    # Also scan dimensions list for genuine GD&T FCFs only
    if dimensions:
        for d in dimensions:
            note = str(d.get("original_text") or d.get("name") or "").strip()
            if not note:
                continue
            parsed = parse_feature_control_frame(note)
            if (
                parsed
                and parsed.get("tolerance") is not None
                and is_valid_gdt_control(
                    control_key=parsed.get("control_key"),
                    category=parsed.get("category"),
                    symbol=parsed.get("symbol"),
                    raw=parsed.get("raw"),
                )
                and parsed["raw"] not in seen
            ):
                seen.add(parsed["raw"])
                results.append(parsed)

    return results


def evaluate_gdt_characteristic_feasibility(
    control: dict[str, Any],
    *,
    material_name: str = "",
    geom_type: str = "prismatic_milled",
    part_envelope_mm: float | None = None,
    has_machine_records: bool = True,
) -> dict[str, Any]:
    """Evaluate realistic manufacturing achievability of a GD&T control.

    Evaluates tolerance tightness, datum constraint availability, machining accuracy,
    material machinability, tooling deflection, workholding rigidity, and metrology capability.
    Never rubber-stamps every tolerance as achievable; flags 'Verification Required' when
    context is missing and 'No' with concrete reasons when exceeding process capability.
    """
    ctrl_key = str(control.get("control_key") or control.get("characteristic") or "position").lower()
    cat = str(control.get("category") or GDT_SYMBOLS.get(ctrl_key, {}).get("category", "Location"))
    tol_raw = control.get("tolerance", control.get("value"))
    tol_mm = float(tol_raw) if tol_raw is not None else None
    modifier = str(control.get("modifier") or "RFS").upper()
    datums = list(control.get("datums") or [])
    if not datums and control.get("datum_primary"):
        for k in ("datum_primary", "datum_secondary", "datum_tertiary"):
            if control.get(k):
                datums.append(str(control[k]))

    mat_low = (material_name or "").lower()
    is_tough_alloy = any(k in mat_low for k in ("stainless", "316", "304", "titanium", "inconel", "hardened", "tool steel"))
    is_rotational = "turn" in (geom_type or "").lower()

    # Select realistic process, machine capability, tooling & inspection plan
    if tol_mm is not None and tol_mm <= 0.012:
        rec_process = "Cylindrical / Surface Grinding & Precision Honing" if is_rotational or ctrl_key in ("flatness", "cylindricity", "circularity", "circular_runout", "total_runout") else "Jig Boring / Precision Grinding"
        machine_cap = "Precision Grinding (±0.002–0.005 mm) | Standard CNC Mill/Lathe (±0.010–0.015 mm)"
    elif is_rotational or ctrl_key in ("circularity", "cylindricity", "concentricity", "circular_runout", "total_runout"):
        rec_process = "CNC Turning Center (Single-Setup Between Centers / Collet)"
        machine_cap = "CNC Lathe (±0.010 mm radial / ±0.015 mm runout); Grinding needed < 0.010 mm"
    else:
        rec_process = "3-Axis / 4-Axis CNC Machining Center"
        machine_cap = "CNC Machining Center (±0.010–0.015 mm repeatability; boring bar ±0.008 mm)"

    tooling_notes = (
        "Dedicated rigid fixture locking Datums A|B|C in single setup; minimize tool overhang (L/D <= 3)."
        if datums
        else "Surface clamping on precision ground parallels without part distortion."
    )
    if is_tough_alloy:
        tooling_notes += " Hard/work-hardening alloy requires carbide finish passes, coolant, and thermal dwell."

    insp_inst = str(control.get("inspection") or GDT_SYMBOLS.get(ctrl_key, {}).get("inspection") or "CMM / Dial Indicator")
    if tol_mm is not None and tol_mm <= 0.015 and "CMM" not in insp_inst:
        insp_inst = f"Temperature-Controlled CMM / Air Gauge (<= {tol_mm / 5.0:.4f} mm repeatability)"

    reasons: list[str] = []
    status = "Yes"

    # Rule 1: Missing critical manufacturing inputs -> Verification Required
    if tol_mm is None or tol_mm <= 0:
        status = "Verification Required"
        reasons.append("GD&T tolerance value could not be parsed cleanly — engineering verification required.")
    elif not has_machine_records:
        status = "Verification Required"
        reasons.append("Shop-floor machine capability and inspection gauge records unavailable — engineering verification required.")

    # Rule 2: Required datum reference missing on orientation/location/runout
    req_datum = GDT_SYMBOLS.get(ctrl_key, {}).get("requires_datum", cat in ("Orientation", "Location", "Runout"))
    if req_datum is True and not datums:
        status = "No"
        reasons.append(f"{cat} control ({control.get('name', ctrl_key)}) lacks a Datum Reference Frame; fixturing and CMM datum alignment are undefined.")

    # Rule 3: Machine envelope exceeded
    if part_envelope_mm is not None and part_envelope_mm > 500.0:
        status = "No"
        reasons.append(f"Part dimension ({part_envelope_mm:g} mm) exceeds standard CNC machine travel (500 mm); requires large-bed equipment verification.")

    # Rule 4: Evaluate tolerance tightness against real machining capabilities
    if tol_mm is not None and tol_mm > 0 and status != "No":
        if tol_mm <= 0.005:
            status = "No"
            reasons.append(
                f"Tolerance {tol_mm:g} mm (<= 5 um) exceeds standard CNC Turning/Milling capability (±0.010–0.015 mm). "
                "Thermal drift, spindle TIR, and 10:1 metrology gage uncertainty make this unachievable without precision grinding/lapping & lab CMM."
            )
        elif tol_mm <= 0.012:
            if ctrl_key in ("concentricity", "cylindricity", "total_runout", "symmetry") or is_tough_alloy or len(datums) >= 2:
                status = "No" if is_tough_alloy and tol_mm <= 0.008 else "Verification Required"
                reasons.append(
                    f"Tight geometric tolerance ({tol_mm:g} mm) approaches standard CNC repeatability limit (±0.010 mm)"
                    + (" in work-hardening stainless/hard alloy" if is_tough_alloy else "")
                    + "; verify grinding/boring capability, zero-clamping fixture rigidity, and gage R&R (< 10%)."
                )
            else:
                status = "Verification Required"
                reasons.append(
                    f"Precision tolerance {tol_mm:g} mm requires finish grinding or single-setup precision boring and calibrated CMM verification."
                )
        elif tol_mm <= 0.025:
            if not material_name:
                status = "Verification Required"
                reasons.append(
                    f"Tolerance {tol_mm:g} mm is achievable on CNC only under rigid datum fixturing; drawing material unconfirmed so cutting deflection requires engineer verification."
                )
            elif is_tough_alloy and modifier == "RFS":
                status = "Verification Required"
                reasons.append(
                    f"Tight RFS tolerance ({tol_mm:g} mm) on tough alloy offers zero bonus tolerance; verify tool wear compensation and fixture clamping."
                )
            else:
                reasons.append(
                    f"Achievable via {rec_process} under {modifier} modifier with rigid datum A|B|C setup and {insp_inst}."
                )
        else:
            if status == "Yes":
                mod_note = " (MMC bonus tolerance provides additional assembly margin)" if modifier == "MMC" else ""
                reasons.append(f"Within standard CNC capability (±0.015 mm){mod_note}; verify fixture seating and inspect via {insp_inst}.")

    if not reasons:
        reasons.append("Requires engineering review of machine capability and metrology gauge resolution.")

    return {
        "system_achievable": status,
        "system_reason": " ".join(reasons),
        "recommended_process": rec_process,
        "machine_capability": machine_cap,
        "tooling_fixture_notes": tooling_notes,
        "inspection_instrument": insp_inst,
    }
