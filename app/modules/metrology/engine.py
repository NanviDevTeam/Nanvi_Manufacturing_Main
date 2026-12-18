"""Nanvi Manufacturing AI — Measurement Calculation Engine.

Decimal-safe, versioned, auditable metrology calculation core implementing:
  - Drawing tolerance & deviation checks (bilateral magnitude & signed unilateral)
  - Direct & comparative instruments (Vernier, Micrometer, Height Gauge, Bore/Depth/Comparator, Dial Indicator/TIR)
  - CMM & coordinate geometry (2D/3D distance, midpoint, vector angle, 3-point circle fit, plane flatness, CSV batch)
  - Common engineering geometry (circumference, circle area, cylinder volume, taper angle/ratio, chord-sagitta, Pythagoras)
  - Simplified GD&T true position with optional MMC/LMC bonus tolerance & datum guardrails
  - Measurement uncertainty budget (u_c, expanded U = k*u_c) & ISO 14253-1 / guard-band conformity decision rules
  - Statistical Process Control (Mean, sample std dev, Range, Cp, Cpk, Yield %, Defect Rate %, histogram)
  - Explicit unit conversion service (exact Decimal factors, never silently mixes incompatible units)
  - Drawing characteristic auto-extractor (maps Nanvi DrawingParameter & GdtFeasibilityRecord into metrology inputs)

Engineering governance note:
  These calculations are deterministic building blocks. Final conformity depends on the applicable
  drawing standard (ISO GPS / ASME Y14.5), calibrated instrument traceability, datum alignment,
  measurement uncertainty budget, and customer-approved decision rule.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, getcontext
from math import acos, atan, degrees, pi, radians, sqrt
import re
from statistics import mean, stdev
from typing import Any

getcontext().prec = 28

ENGINE_VERSION = "1.0.0"

# Exact Decimal conversion factors to canonical length unit (mm)
LENGTH_TO_MM: dict[str, Decimal] = {
    "mm": Decimal("1"),
    "cm": Decimal("10"),
    "m": Decimal("1000"),
    "um": Decimal("0.001"),
    "µm": Decimal("0.001"),
    "micron": Decimal("0.001"),
    "in": Decimal("25.4"),
    "inch": Decimal("25.4"),
    "inches": Decimal("25.4"),
    '"': Decimal("25.4"),
}

ANGLE_TO_DEG: dict[str, Decimal] = {
    "deg": Decimal("1"),
    "°": Decimal("1"),
    "degree": Decimal("1"),
    "degrees": Decimal("1"),
    "rad": Decimal("180") / Decimal(str(pi)),
    "radian": Decimal("180") / Decimal(str(pi)),
    "radians": Decimal("180") / Decimal(str(pi)),
}

# ISO 2768-1 linear general tolerance table (mm) — suggested reference ONLY (requires human confirmation!)
ISO_2768_LINEAR: dict[str, list[tuple[float, float, float]]] = {
    "f": [(0.5, 3, 0.05), (3, 6, 0.05), (6, 30, 0.1), (30, 120, 0.15), (120, 400, 0.2), (400, 1000, 0.3), (1000, 2000, 0.5)],
    "m": [(0.5, 3, 0.1), (3, 6, 0.1), (6, 30, 0.2), (30, 120, 0.3), (120, 400, 0.5), (400, 1000, 0.8), (1000, 2000, 1.2)],
    "c": [(0.5, 3, 0.2), (3, 6, 0.3), (6, 30, 0.5), (30, 120, 0.8), (120, 400, 1.2), (400, 1000, 2.0), (1000, 2000, 3.0)],
    "v": [(0.5, 3, 0.5), (3, 6, 0.5), (6, 30, 1.0), (30, 120, 1.5), (120, 400, 2.5), (400, 1000, 4.0), (1000, 2000, 6.0)],
}


def dec(x: Any, name: str = "value") -> Decimal:
    """Convert input to Decimal without binary floating-point drift."""
    if isinstance(x, Decimal):
        return x
    if x is None or (isinstance(x, str) and not x.strip()):
        raise ValueError(f"Missing required numeric input: {name}")
    try:
        s = str(x).strip().replace(",", "")
        d = Decimal(s)
        if not d.is_finite():
            raise ValueError(f"{name} must be a finite number")
        return d
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {name}: {x!r}") from exc


def positive(x: Any, name: str, zero_ok: bool = False) -> Decimal:
    v = dec(x, name)
    if v < 0 or (v == 0 and not zero_ok):
        raise ValueError(f"{name} must be {'non-negative' if zero_ok else 'positive'}")
    return v


def fmt_dec(val: Decimal | float | None, decimals: int = 4) -> str | None:
    """Apply rounding ONLY at display/report boundaries; never mutate intermediate values."""
    if val is None:
        return None
    d = val if isinstance(val, Decimal) else dec(val)
    q = Decimal(10) ** (-decimals)
    return str(d.quantize(q, rounding=ROUND_HALF_UP))


def normalize_unit(unit: str | None, default: str = "mm") -> str:
    raw = str(unit or "").strip().lower()
    if not raw or raw == "unspecified":
        return default
    aliases = {
        "millimeter": "mm",
        "millimeters": "mm",
        "millimetre": "mm",
        "millimetres": "mm",
        "inch": "in",
        "inches": "in",
        '"': "in",
        "µm": "um",
        "micron": "um",
        "microns": "um",
        "°": "deg",
        "degree": "deg",
        "degrees": "deg",
        "radian": "rad",
        "radians": "rad",
    }
    return aliases.get(raw, raw)


def convert_unit(value: Any, from_unit: str, to_unit: str) -> dict[str, Any]:
    """Explicitly convert a value between compatible units and log conversion factor."""
    v = dec(value, "value")
    fu = normalize_unit(from_unit)
    tu = normalize_unit(to_unit)
    if fu == tu:
        return {
            "formula_id": "CALC-UNIT-001",
            "formula_version": ENGINE_VERSION,
            "input_value": str(v),
            "from_unit": fu,
            "to_unit": tu,
            "factor": "1",
            "converted_value": str(v),
            "display_value": fmt_dec(v, 4),
        }
    if fu in LENGTH_TO_MM and tu in LENGTH_TO_MM:
        factor = LENGTH_TO_MM[fu] / LENGTH_TO_MM[tu]
        converted = v * factor
        return {
            "formula_id": "CALC-UNIT-001",
            "formula_version": ENGINE_VERSION,
            "input_value": str(v),
            "from_unit": fu,
            "to_unit": tu,
            "factor": str(factor),
            "converted_value": str(converted),
            "display_value": fmt_dec(converted, 4),
        }
    if fu in ANGLE_TO_DEG and tu in ANGLE_TO_DEG:
        factor = ANGLE_TO_DEG[fu] / ANGLE_TO_DEG[tu]
        converted = v * factor
        return {
            "formula_id": "CALC-UNIT-001",
            "formula_version": ENGINE_VERSION,
            "input_value": str(v),
            "from_unit": fu,
            "to_unit": tu,
            "factor": str(factor),
            "converted_value": str(converted),
            "display_value": fmt_dec(converted, 4),
        }
    raise ValueError(f"Incompatible unit conversion requested: {from_unit!r} -> {to_unit!r}")


def _ensure_same_unit_or_convert(val: Decimal, val_unit: str | None, target_unit: str, allow_convert: bool = False) -> tuple[Decimal, dict[str, Any] | None]:
    vu = normalize_unit(val_unit, default=target_unit)
    tu = normalize_unit(target_unit)
    if vu == tu:
        return val, None
    if not allow_convert:
        raise ValueError(
            f"Mixed units rejected ({vu} vs {tu}). Convert units explicitly before calculating."
        )
    conv = convert_unit(val, vu, tu)
    return Decimal(conv["converted_value"]), conv


# =============================================================================
# 1. Drawing Tolerance & Deviation
# =============================================================================

def tolerance_check(
    nominal: Any,
    upper_tol: Any,
    lower_tol: Any,
    actual: Any,
    *,
    signed_mode: bool = False,
    unit: str = "mm",
    actual_unit: str | None = None,
    allow_unit_conversion: bool = False,
    display_decimals: int = 4,
) -> dict[str, Any]:
    """Evaluate drawing specification limits and deviation.

    - signed_mode=False (magnitude mode, default matching reference engine):
        upper_tol >= 0, lower_tol >= 0 -> USL = nominal + upper_tol, LSL = nominal - lower_tol.
    - signed_mode=True (SRS 6.1 signed deviations, supports unilateral +0.05/+0.02 or -0.01/-0.04):
        USL = nominal + upper_tol, LSL = nominal + lower_tol (requires USL >= LSL).
    """
    tu = normalize_unit(unit)
    n = dec(nominal, "nominal")
    ut = dec(upper_tol, "upper_tol")
    lt = dec(lower_tol, "lower_tol")
    a_raw = dec(actual, "actual")
    a, unit_log = _ensure_same_unit_or_convert(a_raw, actual_unit, tu, allow_convert=allow_unit_conversion)

    if signed_mode:
        usl = n + ut
        lsl = n + lt
        if lsl > usl:
            raise ValueError(f"Lower limit ({lsl}) cannot exceed upper limit ({usl})")
    else:
        positive(ut, "upper_tol", zero_ok=True)
        positive(lt, "lower_tol", zero_ok=True)
        usl = n + ut
        lsl = n - lt

    deviation = a - n
    tol_width = usl - lsl
    upper_margin = usl - a
    lower_margin = a - lsl
    pct_dev = (deviation / n * Decimal("100")) if n != 0 else None
    within = lsl <= a <= usl

    return {
        "formula_id": "CALC-TOL-001",
        "formula_version": ENGINE_VERSION,
        "unit": tu,
        "signed_mode": signed_mode,
        "nominal": str(n),
        "upper_tol": str(ut),
        "lower_tol": str(lt),
        "lsl": str(lsl),
        "usl": str(usl),
        "actual": str(a),
        "deviation": str(deviation),
        "percent_deviation": fmt_dec(pct_dev, 3) if pct_dev is not None else None,
        "tolerance_width": str(tol_width),
        "upper_limit_margin": str(upper_margin),
        "lower_limit_margin": str(lower_margin),
        "within_limits": within,
        "limit_check_status": "WITHIN_LIMITS" if within else "OUT_OF_LIMITS",
        "display": {
            "nominal": fmt_dec(n, display_decimals),
            "lsl": fmt_dec(lsl, display_decimals),
            "usl": fmt_dec(usl, display_decimals),
            "actual": fmt_dec(a, display_decimals),
            "deviation": f"{'+' if deviation > 0 else ''}{fmt_dec(deviation, display_decimals)}",
            "tolerance_width": fmt_dec(tol_width, display_decimals),
            "upper_limit_margin": fmt_dec(upper_margin, display_decimals),
            "lower_limit_margin": fmt_dec(lower_margin, display_decimals),
        },
        "unit_conversion": unit_log,
        "note": "Basic limit check only (LSL <= Actual <= USL). Apply uncertainty & decision rule for final conformity.",
    }


# =============================================================================
# 2. Direct & Comparative Instrument Calculations
# =============================================================================

def vernier_reading(
    main_scale: Any,
    aligned_divisions: Any,
    least_count: Any,
    zero_error: Any = 0,
    calibration_correction: Any = 0,
    *,
    unit: str = "mm",
    digital_reading: Any | None = None,
) -> dict[str, Any]:
    """Vernier / digital caliper calculation preserving raw reading and separate corrections."""
    tu = normalize_unit(unit)
    ze = dec(zero_error, "zero_error")
    cc = dec(calibration_correction, "calibration_correction")

    if digital_reading is not None and str(digital_reading).strip() != "":
        observed = dec(digital_reading, "digital_reading")
        lc = positive(least_count, "least_count") if least_count not in (None, "") else Decimal("0.01")
        raw_snapshot = {"mode": "digital", "digital_reading": str(observed), "least_count": str(lc)}
    else:
        ms = dec(main_scale, "main_scale")
        divs = dec(aligned_divisions, "aligned_divisions")
        lc = positive(least_count, "least_count")
        if divs < 0:
            raise ValueError("aligned_divisions must be non-negative")
        observed = ms + divs * lc
        raw_snapshot = {
            "mode": "vernier_scale",
            "main_scale": str(ms),
            "aligned_divisions": str(divs),
            "least_count": str(lc),
        }

    # Positive zero error is subtracted; calibration correction is added. Never double-apply.
    corrected = observed - ze + cc
    return {
        "formula_id": "CALC-INS-VERNIER",
        "formula_version": ENGINE_VERSION,
        "instrument_method": "vernier_caliper",
        "unit": tu,
        "raw_inputs": raw_snapshot,
        "corrections": {"zero_error": str(ze), "zero_correction": str(-ze), "calibration_correction": str(cc)},
        "observed": str(observed),
        "corrected": str(corrected),
        "display_observed": fmt_dec(observed, 4),
        "display_corrected": fmt_dec(corrected, 4),
        "warning": "Positive zero error is subtracted (-zero_error). Do not double-apply zero and calibration corrections.",
    }


def micrometer_reading(
    sleeve: Any,
    thimble_divisions: Any,
    least_count: Any,
    zero_error: Any = 0,
    calibration_correction: Any = 0,
    *,
    unit: str = "mm",
    digital_reading: Any | None = None,
) -> dict[str, Any]:
    """Outside / inside micrometer calculation preserving raw inputs and corrections."""
    tu = normalize_unit(unit)
    ze = dec(zero_error, "zero_error")
    cc = dec(calibration_correction, "calibration_correction")

    if digital_reading is not None and str(digital_reading).strip() != "":
        observed = dec(digital_reading, "digital_reading")
        lc = positive(least_count, "least_count") if least_count not in (None, "") else Decimal("0.001")
        raw_snapshot = {"mode": "digital", "digital_reading": str(observed), "least_count": str(lc)}
    else:
        s = dec(sleeve, "sleeve")
        td = dec(thimble_divisions, "thimble_divisions")
        lc = positive(least_count, "least_count")
        if td < 0:
            raise ValueError("thimble_divisions must be non-negative")
        observed = s + td * lc
        raw_snapshot = {
            "mode": "micrometer_scale",
            "sleeve": str(s),
            "thimble_divisions": str(td),
            "least_count": str(lc),
        }

    corrected = observed - ze + cc
    return {
        "formula_id": "CALC-INS-MICRO",
        "formula_version": ENGINE_VERSION,
        "instrument_method": "micrometer",
        "unit": tu,
        "raw_inputs": raw_snapshot,
        "corrections": {"zero_error": str(ze), "zero_correction": str(-ze), "calibration_correction": str(cc)},
        "observed": str(observed),
        "corrected": str(corrected),
        "display_observed": fmt_dec(observed, 4),
        "display_corrected": fmt_dec(corrected, 4),
    }


def height_gauge_reading(
    indicated_height: Any,
    correction: Any = 0,
    *,
    mode: str = "direct",
    reference_height: Any | None = None,
    reference_reading: Any | None = None,
    master_value: Any | None = None,
    instrument_master_value: Any | None = None,
    unit: str = "mm",
) -> dict[str, Any]:
    """Height gauge / surface plate calculation (direct, difference method, or gauge-block setting)."""
    tu = normalize_unit(unit)
    ind = dec(indicated_height, "indicated_height")
    corr = dec(correction, "correction")
    m = (mode or "direct").strip().lower()

    if m == "direct":
        corrected = ind + corr
        raw_snap = {"mode": "direct", "indicated_height": str(ind)}
        corr_snap = {"correction": str(corr)}
    elif m == "difference":
        ref_h = dec(reference_height, "reference_height")
        ref_r = dec(reference_reading, "reference_reading")
        delta = ind - ref_r
        corrected = ref_h + delta + corr
        raw_snap = {
            "mode": "difference",
            "reference_height": str(ref_h),
            "feature_reading": str(ind),
            "reference_reading": str(ref_r),
            "delta": str(delta),
        }
        corr_snap = {"correction": str(corr)}
    elif m == "gauge_block":
        mv = dec(master_value, "master_value")
        imv = dec(instrument_master_value, "instrument_master_value")
        offset = mv - imv
        corrected = ind + offset + corr
        raw_snap = {
            "mode": "gauge_block",
            "indicated_height": str(ind),
            "certified_master_value": str(mv),
            "instrument_master_value": str(imv),
        }
        corr_snap = {"gauge_block_offset": str(offset), "correction": str(corr)}
    else:
        raise ValueError("Height gauge mode must be 'direct', 'difference', or 'gauge_block'")

    return {
        "formula_id": "CALC-INS-HEIGHT",
        "formula_version": ENGINE_VERSION,
        "instrument_method": f"height_gauge_{m}",
        "unit": tu,
        "raw_inputs": raw_snap,
        "corrections": corr_snap,
        "observed": str(ind),
        "corrected": str(corrected),
        "display_observed": fmt_dec(ind, 4),
        "display_corrected": fmt_dec(corrected, 4),
    }


def comparative_size_reading(
    master_size: Any,
    master_indication: Any,
    workpiece_indication: Any,
    *,
    sign_convention: int = 1,
    calibration_correction: Any = 0,
    instrument_type: str = "bore_gauge",
    unit: str = "mm",
) -> dict[str, Any]:
    """Bore gauge / comparator differential measurement against certified master."""
    if sign_convention not in (1, -1):
        raise ValueError("sign_convention must be +1 or -1")
    tu = normalize_unit(unit)
    ms = positive(master_size, "master_size")
    mi = dec(master_indication, "master_indication")
    wi = dec(workpiece_indication, "workpiece_indication")
    cc = dec(calibration_correction, "calibration_correction")
    delta = (wi - mi) * Decimal(sign_convention)
    observed = ms + delta
    corrected = observed + cc
    return {
        "formula_id": "CALC-INS-BORE",
        "formula_version": ENGINE_VERSION,
        "instrument_method": instrument_type,
        "unit": tu,
        "raw_inputs": {
            "master_size": str(ms),
            "master_indication": str(mi),
            "workpiece_indication": str(wi),
            "sign_convention": sign_convention,
        },
        "corrections": {"signed_delta": str(delta), "calibration_correction": str(cc)},
        "observed": str(observed),
        "corrected": str(corrected),
        "display_observed": fmt_dec(observed, 4),
        "display_corrected": fmt_dec(corrected, 4),
        "warning": "Verify bore/comparator sign convention and ensure master and workpiece share identical setup.",
    }


def depth_gauge_reading(indicated_depth: Any, correction: Any = 0, *, unit: str = "mm") -> dict[str, Any]:
    tu = normalize_unit(unit)
    ind = dec(indicated_depth, "indicated_depth")
    cc = dec(correction, "correction")
    corrected = ind + cc
    return {
        "formula_id": "CALC-INS-DEPTH",
        "formula_version": ENGINE_VERSION,
        "instrument_method": "depth_gauge",
        "unit": tu,
        "raw_inputs": {"indicated_depth": str(ind)},
        "corrections": {"correction": str(cc)},
        "observed": str(ind),
        "corrected": str(corrected),
        "display_observed": fmt_dec(ind, 4),
        "display_corrected": fmt_dec(corrected, 4),
    }


def dial_indicator_and_repeats(
    readings: list[Any],
    *,
    reference_reading: Any | None = None,
    calibration_correction: Any = 0,
    unit: str = "mm",
) -> dict[str, Any]:
    """Dial indicator TIR / peak-to-peak and repeated readings mean & range.
    Always retains every individual raw reading."""
    tu = normalize_unit(unit)
    if not readings:
        raise ValueError("At least one reading is required")
    vals = [dec(x, f"reading[{i+1}]") for i, x in enumerate(readings)]
    cc = dec(calibration_correction, "calibration_correction")
    corrected_vals = [v + cc for v in vals]
    avg_raw = sum(vals, Decimal("0")) / Decimal(len(vals))
    avg_corr = sum(corrected_vals, Decimal("0")) / Decimal(len(corrected_vals))
    vmin, vmax = min(vals), max(vals)
    tir_val = (vmax - vmin) if len(vals) >= 2 else Decimal("0")
    displacement = None
    if reference_reading is not None and str(reference_reading).strip() != "":
        ref = dec(reference_reading, "reference_reading")
        displacement = str(avg_raw - ref)
    return {
        "formula_id": "CALC-INS-DIAL",
        "formula_version": ENGINE_VERSION,
        "instrument_method": "dial_indicator",
        "unit": tu,
        "count": len(vals),
        "raw_readings": [str(v) for v in vals],
        "corrected_readings": [str(v) for v in corrected_vals],
        "corrections": {"calibration_correction": str(cc)},
        "min": str(vmin),
        "max": str(vmax),
        "tir": str(tir_val) if len(vals) >= 2 else None,
        "range": str(tir_val) if len(vals) >= 2 else None,
        "mean_raw": str(avg_raw),
        "mean_corrected": str(avg_corr),
        "displacement_from_reference": displacement,
        "display_tir": fmt_dec(tir_val, 4) if len(vals) >= 2 else None,
        "display_mean_corrected": fmt_dec(avg_corr, 4),
        "warning": "TIR is not automatically equal to eccentricity or geometric error; document setup, datum axis and scan path.",
    }


# =============================================================================
# 3. CMM & Coordinate Geometry
# =============================================================================

def cmm_distance_2d(p1: list[Any], p2: list[Any], *, unit: str = "mm") -> dict[str, Any]:
    if len(p1) != 2 or len(p2) != 2:
        raise ValueError("Provide two 2D points [x, y]")
    a = [dec(c, f"p1[{i}]") for i, c in enumerate(p1)]
    b = [dec(c, f"p2[{i}]") for i, c in enumerate(p2)]
    dx, dy = b[0] - a[0], b[1] - a[1]
    dist = (dx * dx + dy * dy).sqrt()
    return {
        "formula_id": "CALC-CMM-2D",
        "formula_version": ENGINE_VERSION,
        "value_origin": "DERIVED",
        "unit": normalize_unit(unit),
        "p1": [str(x) for x in a],
        "p2": [str(x) for x in b],
        "dx": str(dx),
        "dy": str(dy),
        "distance": str(dist),
        "display_distance": fmt_dec(dist, 4),
        "warning": "Coordinates must share the same aligned coordinate system and unit. Point-to-point distance is not automatically a feature size.",
    }


def cmm_distance_3d(p1: list[Any], p2: list[Any], *, unit: str = "mm") -> dict[str, Any]:
    if len(p1) != 3 or len(p2) != 3:
        raise ValueError("Provide two 3D points [x, y, z]")
    a = [dec(c, f"p1[{i}]") for i, c in enumerate(p1)]
    b = [dec(c, f"p2[{i}]") for i, c in enumerate(p2)]
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    dist = (dx * dx + dy * dy + dz * dz).sqrt()
    mid = [(a[i] + b[i]) / Decimal("2") for i in range(3)]
    return {
        "formula_id": "CALC-CMM-3D",
        "formula_version": ENGINE_VERSION,
        "value_origin": "DERIVED",
        "unit": normalize_unit(unit),
        "p1": [str(x) for x in a],
        "p2": [str(x) for x in b],
        "dx": str(dx),
        "dy": str(dy),
        "dz": str(dz),
        "distance": str(dist),
        "midpoint": [str(m) for m in mid],
        "display_distance": fmt_dec(dist, 4),
        "display_midpoint": [fmt_dec(m, 4) for m in mid],
        "warning": "Use transformed coordinates after documented datum alignment.",
    }


def angle_between_vectors(v1: list[Any], v2: list[Any]) -> dict[str, Any]:
    if len(v1) != len(v2) or len(v1) not in (2, 3):
        raise ValueError("Vectors must both be 2D or both be 3D")
    a = [float(dec(x, f"v1[{i}]")) for i, x in enumerate(v1)]
    b = [float(dec(x, f"v2[{i}]")) for i, x in enumerate(v2)]
    ma = sqrt(sum(x * x for x in a))
    mb = sqrt(sum(x * x for x in b))
    if ma == 0 or mb == 0:
        raise ValueError("Zero-length vector is not allowed")
    cosine = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (ma * mb)))
    rad = acos(cosine)
    deg = degrees(rad)
    return {
        "formula_id": "CALC-CMM-ANGLE",
        "formula_version": ENGINE_VERSION,
        "value_origin": "DERIVED",
        "angle_degrees": fmt_dec(deg, 4),
        "angle_radians": fmt_dec(rad, 6),
        "cosine_clamped": round(cosine, 8),
    }


def circle_from_3_points(p1: list[Any], p2: list[Any], p3: list[Any], *, unit: str = "mm") -> dict[str, Any]:
    """Solve 2D circumcircle through 3 non-collinear points (SRS 6.3)."""
    if len(p1) != 2 or len(p2) != 2 or len(p3) != 2:
        raise ValueError("Provide three 2D points [x, y]")
    x1, y1 = dec(p1[0], "x1"), dec(p1[1], "y1")
    x2, y2 = dec(p2[0], "x2"), dec(p2[1], "y2")
    x3, y3 = dec(p3[0], "x3"), dec(p3[1], "y3")
    d = Decimal("2") * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < Decimal("1e-12"):
        raise ValueError("Points are collinear — cannot fit a unique circle")
    s1 = x1 * x1 + y1 * y1
    s2 = x2 * x2 + y2 * y2
    s3 = x3 * x3 + y3 * y3
    ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    radius = ((x1 - ux) ** 2 + (y1 - uy) ** 2).sqrt()
    diameter = radius * Decimal("2")
    return {
        "formula_id": "CALC-CMM-CIRC3",
        "formula_version": ENGINE_VERSION,
        "value_origin": "FITTED",
        "unit": normalize_unit(unit),
        "center": [str(ux), str(uy)],
        "radius": str(radius),
        "diameter": str(diameter),
        "display_center": [fmt_dec(ux, 4), fmt_dec(uy, 4)],
        "display_radius": fmt_dec(radius, 4),
        "display_diameter": fmt_dec(diameter, 4),
        "warning": "Exact 3-point circumcircle only; production CMM inspection requires multi-point least-squares/minimum-zone fitting.",
    }


def plane_flatness_signed(signed_distances: list[Any], *, unit: str = "mm") -> dict[str, Any]:
    """Basic point-set flatness zone = max(signed) - min(signed) (Spec 5)."""
    if len(signed_distances) < 3:
        raise ValueError("Plane flatness requires at least 3 signed point distances")
    vals = [dec(x, f"d[{i+1}]") for i, x in enumerate(signed_distances)]
    dmax, dmin = max(vals), min(vals)
    zone = dmax - dmin
    return {
        "formula_id": "CALC-CMM-FLAT",
        "formula_version": ENGINE_VERSION,
        "value_origin": "FITTED",
        "unit": normalize_unit(unit),
        "point_count": len(vals),
        "max_signed_distance": str(dmax),
        "min_signed_distance": str(dmin),
        "flatness_zone": str(zone),
        "display_flatness_zone": fmt_dec(zone, 4),
        "warning": "Basic max-minus-min signed distance to reference plane. Confirm minimum-zone vs least-squares fitting per drawing standard.",
    }


def parse_cmm_csv_points(csv_text: str, *, unit: str = "mm") -> dict[str, Any]:
    """Parse pasted CSV/TSV CMM coordinate rows (id,x,y[,z] or x,y[,z]) and compute summary metrics."""
    lines = [ln.strip() for ln in (csv_text or "").splitlines() if ln.strip()]
    points: list[dict[str, Any]] = []
    for idx, ln in enumerate(lines, 1):
        parts = [p.strip() for p in re.split(r"[,;\t]+", ln) if p.strip()]
        if len(parts) < 2:
            continue
        # Skip header line if non-numeric
        try:
            dec(parts[0])
            pid = f"P{len(points)+1}"
            nums = parts
        except ValueError:
            if len(parts) >= 3:
                try:
                    dec(parts[1])
                    pid = parts[0]
                    nums = parts[1:]
                except ValueError:
                    continue
            else:
                continue
        if len(nums) == 2:
            x, y = dec(nums[0]), dec(nums[1])
            points.append({"id": pid, "x": str(x), "y": str(y), "z": "0", "dim": 2})
        elif len(nums) >= 3:
            x, y, z = dec(nums[0]), dec(nums[1]), dec(nums[2])
            points.append({"id": pid, "x": str(x), "y": str(y), "z": str(z), "dim": 3})
    if len(points) < 2:
        raise ValueError("Provide at least 2 valid coordinate rows (e.g., P1,0,0,0 or 0,0,0)")

    # Pairwise consecutive segment distances + centroid + span
    xs = [Decimal(p["x"]) for p in points]
    ys = [Decimal(p["y"]) for p in points]
    zs = [Decimal(p["z"]) for p in points]
    n = Decimal(len(points))
    centroid = [sum(xs, Decimal("0")) / n, sum(ys, Decimal("0")) / n, sum(zs, Decimal("0")) / n]
    segments = []
    total_path = Decimal("0")
    for i in range(len(points) - 1):
        p_a, p_b = points[i], points[i + 1]
        d3 = cmm_distance_3d([p_a["x"], p_a["y"], p_a["z"]], [p_b["x"], p_b["y"], p_b["z"]], unit=unit)
        total_path += Decimal(d3["distance"])
        segments.append({"from": p_a["id"], "to": p_b["id"], "distance": d3["display_distance"]})

    # Optional 3-point circle fit on first 3 points if non-collinear
    circ3 = None
    if len(points) >= 3:
        try:
            circ3 = circle_from_3_points(
                [points[0]["x"], points[0]["y"]],
                [points[1]["x"], points[1]["y"]],
                [points[2]["x"], points[2]["y"]],
                unit=unit,
            )
        except ValueError:
            circ3 = None

    return {
        "formula_id": "CALC-CMM-BATCH",
        "formula_version": ENGINE_VERSION,
        "value_origin": "DERIVED",
        "unit": normalize_unit(unit),
        "point_count": len(points),
        "points": points,
        "centroid": [fmt_dec(c, 4) for c in centroid],
        "x_span": fmt_dec(max(xs) - min(xs), 4),
        "y_span": fmt_dec(max(ys) - min(ys), 4),
        "z_span": fmt_dec(max(zs) - min(zs), 4),
        "segments": segments,
        "total_path_length": fmt_dec(total_path, 4),
        "circle_fit_first_3_xy": circ3,
    }


# =============================================================================
# 4. Common Geometry Calculations
# =============================================================================

def geometry_calculate(kind: str, params: dict[str, Any], *, unit: str = "mm") -> dict[str, Any]:
    """Compute common engineering geometry formulas with explicit DERIVED origin tag."""
    k = (kind or "").strip().lower()
    tu = normalize_unit(unit)
    PI = Decimal(str(pi))

    if k == "circumference":
        d = positive(params.get("diameter"), "diameter")
        c = PI * d
        return {
            "formula_id": "CALC-GEO-CIRC",
            "formula_version": ENGINE_VERSION,
            "value_origin": "DERIVED",
            "unit": tu,
            "result": str(c),
            "display_result": fmt_dec(c, 4),
            "label": "Circumference (C = πD)",
        }
    if k == "circle_area":
        r = positive(params.get("radius"), "radius")
        area = PI * r * r
        return {
            "formula_id": "CALC-GEO-AREA",
            "formula_version": ENGINE_VERSION,
            "value_origin": "DERIVED",
            "unit": f"{tu}²",
            "result": str(area),
            "display_result": fmt_dec(area, 4),
            "label": "Circle Area (A = πr²)",
        }
    if k == "cylinder_volume":
        r = positive(params.get("radius"), "radius")
        h = positive(params.get("height"), "height")
        vol = PI * r * r * h
        return {
            "formula_id": "CALC-GEO-VOL",
            "formula_version": ENGINE_VERSION,
            "value_origin": "DERIVED",
            "unit": f"{tu}³",
            "result": str(vol),
            "display_result": fmt_dec(vol, 4),
            "label": "Cylinder Volume (V = πr²h)",
        }
    if k == "taper":
        big = positive(params.get("large_diameter"), "large_diameter")
        small = positive(params.get("small_diameter"), "small_diameter")
        length = positive(params.get("length"), "length")
        if big < small:
            raise ValueError("large_diameter must be >= small_diameter")
        per_side_rad = atan(float((big - small) / (Decimal("2") * length)))
        per_side_deg = degrees(per_side_rad)
        included_deg = per_side_deg * 2.0
        taper_ratio = (big - small) / length  # diametral taper per unit length
        return {
            "formula_id": "CALC-GEO-TAPER",
            "formula_version": ENGINE_VERSION,
            "value_origin": "DERIVED",
            "unit": "deg",
            "per_side_angle_deg": fmt_dec(per_side_deg, 4),
            "included_angle_deg": fmt_dec(included_deg, 4),
            "diametral_taper_per_unit_length": fmt_dec(taper_ratio, 6),
            "taper_ratio_convention": "Diametral change (D - d) / L",
            "label": "Taper Angle (per side) & Diametral Taper Ratio",
        }
    if k == "chord_sagitta":
        c = positive(params.get("chord"), "chord")
        s = positive(params.get("sagitta"), "sagitta")
        r = (c * c) / (Decimal("8") * s) + s / Decimal("2")
        return {
            "formula_id": "CALC-GEO-ARC",
            "formula_version": ENGINE_VERSION,
            "value_origin": "DERIVED",
            "unit": tu,
            "radius": str(r),
            "diameter": str(r * Decimal("2")),
            "display_radius": fmt_dec(r, 4),
            "display_diameter": fmt_dec(r * Decimal("2"), 4),
            "label": "Arc Radius from Chord & Sagitta",
        }
    if k == "pythagorean":
        a = positive(params.get("a"), "a", zero_ok=True)
        b = positive(params.get("b"), "b", zero_ok=True)
        hyp = (a * a + b * b).sqrt()
        return {
            "formula_id": "CALC-GEO-PYTH",
            "formula_version": ENGINE_VERSION,
            "value_origin": "DERIVED",
            "unit": tu,
            "hypotenuse": str(hyp),
            "display_hypotenuse": fmt_dec(hyp, 4),
            "label": "Pythagorean Distance c = √(a² + b²)",
        }
    raise ValueError(f"Unsupported geometry calculation kind: {kind!r}")


# =============================================================================
# 5. Simplified GD&T Position & Bonus Tolerance (with Governance Guardrails)
# =============================================================================

def gdt_true_position_2d(
    dx: Any,
    dy: Any,
    *,
    position_tolerance: Any | None = None,
    modifier: str = "RFS",
    feature_type: str = "hole",
    actual_feature_size: Any | None = None,
    mmc_size: Any | None = None,
    lmc_size: Any | None = None,
    datum_reference_frame: str = "",
    standard_profile: str = "ASME_Y14_5",
    unit: str = "mm",
) -> dict[str, Any]:
    """2D diametrical position calculation with optional MMC/LMC bonus tolerance.
    Per SRS T-10 & Spec 7: never silently claims standards-compliant PASS if datum frame is missing."""
    tu = normalize_unit(unit)
    x = dec(dx, "dx")
    y = dec(dy, "dy")
    radial_dev = (x * x + y * y).sqrt()
    diam_pos = Decimal("2") * radial_dev

    mod = (modifier or "RFS").strip().upper()
    if mod not in ("RFS", "MMC", "LMC"):
        raise ValueError("modifier must be RFS, MMC, or LMC")

    bonus = Decimal("0")
    bonus_note = "No bonus tolerance (RFS)."
    if mod in ("MMC", "LMC") and actual_feature_size not in (None, ""):
        act_sz = dec(actual_feature_size, "actual_feature_size")
        ftype = (feature_type or "hole").strip().lower()
        if mod == "MMC" and mmc_size not in (None, ""):
            mmc = dec(mmc_size, "mmc_size")
            raw_bonus = (act_sz - mmc) if ftype == "hole" else (mmc - act_sz)
            if raw_bonus < 0:
                bonus_note = "Feature violates MMC size boundary — bonus cannot be negative; part requires NCR review."
            else:
                bonus = raw_bonus
                bonus_note = f"MMC bonus tolerance applied ({fmt_dec(bonus, 4)} {tu})."
        elif mod == "LMC" and lmc_size not in (None, ""):
            lmc = dec(lmc_size, "lmc_size")
            raw_bonus = (lmc - act_sz) if ftype == "hole" else (act_sz - lmc)
            if raw_bonus < 0:
                bonus_note = "Feature violates LMC size boundary — bonus cannot be negative; part requires NCR review."
            else:
                bonus = raw_bonus
                bonus_note = f"LMC bonus tolerance applied ({fmt_dec(bonus, 4)} {tu})."

    has_drf = bool((datum_reference_frame or "").strip())
    allowable = None
    status = "REVIEW_REQUIRED"
    warnings = [
        "Simplified 2D diametrical position calculation (2 × √(Δx² + Δy²)); not a full 3D CMM GD&T evaluator."
    ]
    if not has_drf:
        warnings.append("Datum Reference Frame (DRF) not specified — routed to REVIEW_REQUIRED per GD&T governance rule (T-10).")

    if position_tolerance not in (None, ""):
        base_tol = positive(position_tolerance, "position_tolerance")
        allowable = base_tol + bonus
        if has_drf:
            status = "WITHIN_ZONE_SCREENING" if diam_pos <= allowable else "OUT_OF_ZONE"
        else:
            status = "REVIEW_REQUIRED"

    return {
        "formula_id": "CALC-GDT-POS2D",
        "formula_version": ENGINE_VERSION,
        "value_origin": "DERIVED",
        "unit": tu,
        "standard_profile": standard_profile,
        "datum_reference_frame": datum_reference_frame or "UNSPECIFIED",
        "modifier": mod,
        "dx": str(x),
        "dy": str(y),
        "radial_deviation": str(radial_dev),
        "diametrical_position": str(diam_pos),
        "bonus_tolerance": str(bonus),
        "total_allowable_zone": str(allowable) if allowable is not None else None,
        "display_position": fmt_dec(diam_pos, 4),
        "display_bonus": fmt_dec(bonus, 4),
        "display_allowable_zone": fmt_dec(allowable, 4) if allowable is not None else None,
        "status": status,
        "bonus_note": bonus_note,
        "warnings": warnings,
    }


# =============================================================================
# 6. Measurement Uncertainty & Conformity Decision Rules
# =============================================================================

def uncertainty_budget(
    components: list[Any],
    coverage_factor: Any = 2,
    *,
    basis: str = "k=2 (~95% confidence level, normal distribution per JCGM 100 GUM)",
    unit: str = "mm",
) -> dict[str, Any]:
    """Compute combined standard uncertainty u_c and expanded uncertainty U = k * u_c."""
    if not components:
        raise ValueError("Provide at least one non-negative uncertainty component")
    parsed: list[Decimal] = []
    named: list[dict[str, str]] = []
    for idx, item in enumerate(components):
        if isinstance(item, dict):
            lbl = str(item.get("name") or f"u_{idx+1}")
            val = positive(item.get("value"), lbl, zero_ok=True)
            parsed.append(val)
            named.append({"name": lbl, "value": str(val)})
        else:
            val = positive(item, f"u_{idx+1}", zero_ok=True)
            parsed.append(val)
            named.append({"name": f"u_{idx+1}", "value": str(val)})

    k = positive(coverage_factor, "coverage_factor")
    uc = sum((x * x for x in parsed), Decimal("0")).sqrt()
    u_exp = uc * k
    return {
        "formula_id": "CALC-UNC-001",
        "formula_version": ENGINE_VERSION,
        "unit": normalize_unit(unit),
        "components": named,
        "combined_standard_uncertainty": str(uc),
        "coverage_factor": str(k),
        "basis": basis,
        "expanded_uncertainty": str(u_exp),
        "display_uc": fmt_dec(uc, 5),
        "display_U": fmt_dec(u_exp, 4),
        "warning": "Do not treat instrument resolution alone as complete measurement uncertainty.",
    }


def conformity_decision(
    actual: Any,
    lsl: Any,
    usl: Any,
    expanded_u: Any = 0,
    rule: str = "guard_band",
    *,
    guard_band_multiplier: Any = 1,
    calibration_status: str = "Calibrated",
    characteristic_verified: bool = True,
    unit: str = "mm",
) -> dict[str, Any]:
    """Evaluate conformity decision separately from basic limit screening.

    Rules:
      - 'simple': PASS if LSL <= y <= USL else FAIL (screening / simple acceptance)
      - 'guard_band': Conservative ISO 14253-1 rule with guard band w = U:
          * PASS if (y - U >= LSL) and (y + U <= USL)
          * FAIL if (y + U < LSL) or (y - U > USL)
          * REVIEW_REQUIRED (Indeterminate) if [y - U, y + U] overlaps LSL or USL!
      - 'custom_guard_band': Same as guard_band with w = guard_band_multiplier * U.

    Governance gates:
      - Missing/expired calibration status -> routes PASS to REVIEW_REQUIRED (SRS T-07).
      - Unverified AI-extracted characteristic -> flags warning & routes to REVIEW_REQUIRED (SRS T-09).
    """
    y = dec(actual, "actual")
    low = dec(lsl, "lsl")
    high = dec(usl, "usl")
    if low > high:
        raise ValueError("LSL cannot exceed USL")
    u = positive(expanded_u, "expanded_u", zero_ok=True)
    gm = positive(guard_band_multiplier, "guard_band_multiplier", zero_ok=True)
    r = (rule or "simple").strip().lower()

    within_limits = low <= y <= high
    limit_check_status = "WITHIN_LIMITS" if within_limits else "OUT_OF_LIMITS"
    reasons: list[str] = []

    if r == "simple":
        status = "PASS" if within_limits else "FAIL"
        w = Decimal("0")
        if u > 0 and ((y - u < low) or (y + u > high)):
            reasons.append("Simple rule applied; note uncertainty interval crosses specification boundary.")
    elif r in ("guard_band", "custom_guard_band"):
        w = u if r == "guard_band" else (u * gm)
        if u == 0:
            # Missing uncertainty input when guard band rule is required -> REVIEW_REQUIRED per SRS 7
            status = "REVIEW_REQUIRED" if within_limits else "FAIL"
            reasons.append("Guard-band decision rule selected with U = 0; enter validated uncertainty budget to confirm acceptance.")
        elif (y - w >= low) and (y + w <= high):
            status = "PASS"
        elif (y + w < low) or (y - w > high):
            status = "FAIL"
        else:
            status = "REVIEW_REQUIRED"
            reasons.append("Measurement uncertainty interval [y - w, y + w] overlaps specification boundary (ISO 14253-1 indeterminate zone).")
    else:
        raise ValueError("rule must be 'simple', 'guard_band', or 'custom_guard_band'")

    cal_norm = (calibration_status or "").strip().lower()
    if cal_norm in ("expired", "missing", "overdue", "uncalibrated", "out_of_calibration", ""):
        if status == "PASS":
            status = "REVIEW_REQUIRED"
        reasons.append(f"Instrument calibration status is '{calibration_status or 'Missing'}' — cannot issue silent PASS (SRS T-07).")

    if not characteristic_verified:
        if status == "PASS":
            status = "REVIEW_REQUIRED"
        reasons.append("Characteristic specification has not been engineer-verified (SRS T-09).")

    return {
        "formula_id": "CALC-DEC-001",
        "formula_version": ENGINE_VERSION,
        "unit": normalize_unit(unit),
        "rule": r,
        "actual": str(y),
        "lsl": str(low),
        "usl": str(high),
        "expanded_uncertainty": str(u),
        "guard_band_width": str(w),
        "interval_low": str(y - u),
        "interval_high": str(y + u),
        "limit_check_status": limit_check_status,
        "status": status,
        "conformity_status": status,
        "reasons": reasons,
        "display_interval": f"{fmt_dec(y, 4)} ± {fmt_dec(u, 4)} {normalize_unit(unit)}",
    }


# =============================================================================
# 7. Statistical Process Control (SPC) & Lot Quality Analytics
# =============================================================================

def spc_statistics(
    readings: list[Any],
    usl: Any,
    lsl: Any,
    *,
    unit: str = "mm",
    bins: int = 8,
) -> dict[str, Any]:
    """Compute SPC metrics (Mean, sample std dev, Range, Cp, Cpk, Yield %, Defect Rate %)."""
    if len(readings) < 2:
        raise ValueError("At least two readings are required for SPC statistics")
    x_dec = [dec(v, f"reading[{i+1}]") for i, v in enumerate(readings)]
    upper_dec = dec(usl, "usl")
    lower_dec = dec(lsl, "lsl")
    if upper_dec <= lower_dec:
        raise ValueError("USL must be greater than LSL")

    x = [float(v) for v in x_dec]
    upper, lower = float(upper_dec), float(lower_dec)
    n = len(x)
    xbar = mean(x)
    sigma = stdev(x)  # sample standard deviation (ddof=1)
    xmin, xmax = min(x), max(x)
    rng = xmax - xmin

    accepted = sum(1 for v in x_dec if lower_dec <= v <= upper_dec)
    defective = n - accepted
    yield_pct = (accepted / n) * 100.0
    defect_rate_pct = (defective / n) * 100.0

    if sigma == 0:
        cp_val = None
        cpk_val = None
        cp_display = "INF"
        cpk_display = "INF" if lower < xbar < upper else "-INF"
        capability_grade = "Zero Variation (verify instrument resolution)"
    else:
        cp_val = (upper - lower) / (6.0 * sigma)
        cpk_val = min((upper - xbar) / (3.0 * sigma), (xbar - lower) / (3.0 * sigma))
        cp_display = f"{cp_val:.3f}"
        cpk_display = f"{cpk_val:.3f}"
        if cpk_val >= 1.67:
            capability_grade = "Excellent (Cpk ≥ 1.67)"
        elif cpk_val >= 1.33:
            capability_grade = "Capable (Cpk ≥ 1.33)"
        elif cpk_val >= 1.00:
            capability_grade = "Marginal (1.00 ≤ Cpk < 1.33)"
        else:
            capability_grade = "Not Capable (Cpk < 1.00)"

    # Build lightweight histogram buckets for UI chart
    hist_bins = []
    num_bins = max(3, min(15, int(bins or 8)))
    lo_edge = min(xmin, lower)
    hi_edge = max(xmax, upper)
    span = hi_edge - lo_edge
    if span <= 0:
        hist_bins.append({"from": round(lo_edge, 4), "to": round(hi_edge, 4), "count": n})
    else:
        step = span / num_bins
        for bi in range(num_bins):
            b0 = lo_edge + bi * step
            b1 = hi_edge if bi == num_bins - 1 else (lo_edge + (bi + 1) * step)
            cnt = sum(1 for v in x if (b0 <= v <= b1 if bi == num_bins - 1 else b0 <= v < b1))
            hist_bins.append({"from": round(b0, 4), "to": round(b1, 4), "count": cnt})

    warnings = ["Use Cp/Cpk only with a statistically stable process and suitable subgrouping."]
    if n < 30:
        warnings.append(f"Sample size n={n} is below 30; treat Cp/Cpk as preliminary screening only, not formal capability evidence.")
    if sigma == 0:
        warnings.append("Sample standard deviation is 0 — check gauge resolution or duplicate inputs.")

    return {
        "formula_id": "CALC-SPC-001",
        "formula_version": ENGINE_VERSION,
        "unit": normalize_unit(unit),
        "count": n,
        "lsl": str(lower_dec),
        "usl": str(upper_dec),
        "mean": round(xbar, 6),
        "sample_std_dev": round(sigma, 6),
        "min": round(xmin, 6),
        "max": round(xmax, 6),
        "range": round(rng, 6),
        "cp": round(cp_val, 4) if cp_val is not None else None,
        "cpk": round(cpk_val, 4) if cpk_val is not None else None,
        "cp_display": cp_display,
        "cpk_display": cpk_display,
        "capability_grade": capability_grade,
        "accepted_count": accepted,
        "defective_count": defective,
        "yield_pct": round(yield_pct, 2),
        "defect_rate_pct": round(defect_rate_pct, 2),
        "histogram": hist_bins,
        "readings": x,
        "warnings": warnings,
    }


# =============================================================================
# 8. Drawing Characteristic Auto-Mapper (Finds Applicable Values in Nanvi)
# =============================================================================

_TOL_BILATERAL_RE = re.compile(r"([+-]?)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-|\+\/-)\s*([0-9]+(?:\.[0-9]+)?)")
_TOL_UNILATERAL_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*([+-]?)\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*([+-]?)\s*([0-9]+(?:\.[0-9]+)?)"
)
_TOL_SINGLE_UNILATERAL_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s+([+-])\s*([0-9]+(?:\.[0-9]+)?)(?!\s*/)"
)
_NUM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")
_FILLET_OR_PATTERN_RE = re.compile(
    r"(?:\b\d+\s*[xX×]\s*R\s*[0-9lI]|\bR\s*[0-9lI](?:\.[0-9]+)?|\bC\s*[0-9]|\b\d+\s*[xX×]\s*[0-9]|°|\bdeg\b|\bmax\b|\bmin\b|\bchamfer\b|\bfillet\b|\bthread\b|\bM\d+)",
    re.IGNORECASE,
)


def halved_center_tolerance_check(
    full_nominal: Any,
    full_upper_tol: Any,
    full_lower_tol: Any,
    *,
    signed_mode: bool = True,
    split_factor: Any = 2,
    proposed_half_nominal: Any | None = None,
    proposed_half_upper_tol: Any | None = None,
    proposed_half_lower_tol: Any | None = None,
    measured_half: Any | None = None,
    measured_left: Any | None = None,
    measured_right: Any | None = None,
    unit: str = "mm",
) -> dict[str, Any]:
    """Calculate consistent halved / center-distance limits and verify doubled worst-case safety.

    Prevents the classic shop-floor error where a full unilateral/asymmetric dimension
    (e.g. 24.44 -0.5 -> [23.94, 24.44]) is halved to 12.22 or 12.2 with ±0.10, causing
    doubled values (24.60) to exceed the full drawing USL (24.44).
    """
    tu = normalize_unit(unit)
    n = dec(full_nominal, "full_nominal")
    ut = dec(full_upper_tol, "full_upper_tol")
    lt = dec(full_lower_tol, "full_lower_tol")
    k = positive(split_factor, "split_factor")

    if signed_mode:
        full_usl = n + ut
        full_lsl = n + lt
        if full_lsl > full_usl:
            raise ValueError(f"Full LSL ({full_lsl}) cannot exceed Full USL ({full_usl})")
    else:
        positive(ut, "full_upper_tol", zero_ok=True)
        positive(lt, "full_lower_tol", zero_ok=True)
        full_usl = n + ut
        full_lsl = n - lt

    full_width = full_usl - full_lsl
    full_mid = (full_lsl + full_usl) / Decimal("2")
    full_sym_tol = full_width / Decimal("2")

    # Exact scaled (halved) limits
    half_nom = n / k
    half_lsl = full_lsl / k
    half_usl = full_usl / k
    half_u_dev = half_usl - half_nom
    half_l_dev = half_lsl - half_nom
    half_width = half_usl - half_lsl
    half_mid = (half_lsl + half_usl) / Decimal("2")
    half_sym_tol = half_width / Decimal("2")

    # Compute practical shop-floor rounded centered target with adaptive decimal precision
    # so tight tolerances (e.g. ±0.005 mm) never collapse to ±0.00 mm!
    if half_sym_tol >= Decimal("0.05"):
        dp, scale, quant = 2, Decimal("100"), Decimal("0.01")
    elif half_sym_tol >= Decimal("0.005"):
        dp, scale, quant = 3, Decimal("1000"), Decimal("0.001")
    else:
        dp, scale, quant = 4, Decimal("10000"), Decimal("0.0001")

    rounded_mid = half_mid.quantize(quant, rounding=ROUND_HALF_UP)
    max_safe_at_rounded = min(half_usl - rounded_mid, rounded_mid - half_lsl)
    if max_safe_at_rounded < 0:
        rounded_mid = half_mid
        max_safe_at_rounded = half_sym_tol
    safe_sym = (max_safe_at_rounded * scale).to_integral_value(rounding="ROUND_FLOOR") / scale
    if safe_sym <= 0 and half_sym_tol > 0:
        dp = 4
        rounded_mid = half_mid.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        safe_sym = max(Decimal("0"), min(half_usl - rounded_mid, rounded_mid - half_lsl)).quantize(Decimal("0.0001"), rounding="ROUND_FLOOR")
    shop_doubled_lsl = (rounded_mid - safe_sym) * k
    shop_doubled_usl = (rounded_mid + safe_sym) * k

    # Optional consistency check for an engineer's proposed half target (e.g. 12.10 ± 0.12 or 12.20 ± 0.10)
    proposed_check = None
    if proposed_half_nominal not in (None, ""):
        pn = dec(proposed_half_nominal, "proposed_half_nominal")
        pu = dec(proposed_half_upper_tol, "proposed_half_upper_tol") if proposed_half_upper_tol not in (None, "") else Decimal("0")
        pl = dec(proposed_half_lower_tol, "proposed_half_lower_tol") if proposed_half_lower_tol not in (None, "") else -abs(pu)
        # If user passed a positive magnitude for lower tol while upper is positive (symmetric ±), interpret lower as -abs
        if pl > 0 and pu > 0 and proposed_half_lower_tol == proposed_half_upper_tol:
            pl = -pl
        p_lsl = pn + pl if pl <= 0 else pn - pl
        p_usl = pn + pu
        if p_lsl > p_usl:
            raise ValueError("Proposed half LSL cannot exceed proposed half USL")
        d_lsl = p_lsl * k
        d_usl = p_usl * k
        low_viol = max(Decimal("0"), full_lsl - d_lsl)
        high_viol = max(Decimal("0"), d_usl - full_usl)
        is_safe = (d_lsl >= full_lsl) and (d_usl <= full_usl)
        max_sym_here = min(half_usl - pn, pn - half_lsl)
        reason = (
            f"Doubled worst-case range [{fmt_dec(d_lsl, 4)}, {fmt_dec(d_usl, 4)}] {tu} stays 100% within full drawing limits [{fmt_dec(full_lsl, 4)}, {fmt_dec(full_usl, 4)}] {tu}."
            if is_safe
            else f"UNSAFE: Doubled range [{fmt_dec(d_lsl, 4)}, {fmt_dec(d_usl, 4)}] {tu} violates full limits [{fmt_dec(full_lsl, 4)}, {fmt_dec(full_usl, 4)}] {tu}"
            + (f" (exceeds USL by +{fmt_dec(high_viol, 4)} {tu})" if high_viol > 0 else "")
            + (f" (below LSL by -{fmt_dec(low_viol, 4)} {tu})" if low_viol > 0 else "")
            + (
                f". At target {fmt_dec(pn, 4)}, max safe symmetric tol is ±{fmt_dec(max_sym_here, 4)} {tu}; recommended centered target is {fmt_dec(rounded_mid, dp)} ± {fmt_dec(safe_sym, dp)} {tu}."
                if max_sym_here >= 0
                else f". Target {fmt_dec(pn, 4)} is outside allowable half range [{fmt_dec(half_lsl, 4)}, {fmt_dec(half_usl, 4)}]."
            )
        )
        proposed_check = {
            "proposed_half_nominal": fmt_dec(pn, 4),
            "proposed_half_lsl": fmt_dec(p_lsl, 4),
            "proposed_half_usl": fmt_dec(p_usl, 4),
            "doubled_lsl": fmt_dec(d_lsl, 4),
            "doubled_usl": fmt_dec(d_usl, 4),
            "lower_violation": fmt_dec(low_viol, 4),
            "upper_violation": fmt_dec(high_viol, 4),
            "max_safe_symmetric_tol_at_target": fmt_dec(max_sym_here, 4) if max_sym_here >= 0 else "0.0000",
            "is_consistent": is_safe,
            "status": "SAFE_WITHIN_FULL_LIMITS" if is_safe else "UNSAFE_EXCEEDS_FULL_LIMITS",
            "explanation": reason,
        }

    # Optional actual measurement check (single half/center reading OR left + right split readings)
    measurement_check = None
    if measured_left not in (None, "") and measured_right not in (None, ""):
        yl = dec(measured_left, "measured_left")
        yr = dec(measured_right, "measured_right")
        reconstructed = yl + yr
        asymmetry = abs(yl - yr)
        center_shift = (yr - yl) / Decimal("2")
        left_ok = half_lsl <= yl <= half_usl
        right_ok = half_lsl <= yr <= half_usl
        full_ok = full_lsl <= reconstructed <= full_usl
        measurement_check = {
            "mode": "split_left_right",
            "measured_left": fmt_dec(yl, 4),
            "measured_right": fmt_dec(yr, 4),
            "reconstructed_full": fmt_dec(reconstructed, 4),
            "asymmetry": fmt_dec(asymmetry, 4),
            "center_shift": fmt_dec(center_shift, 4),
            "left_within_half_limits": left_ok,
            "right_within_half_limits": right_ok,
            "full_within_limits": full_ok,
            "status": "PASS" if (left_ok and right_ok and full_ok) else ("REVIEW_REQUIRED" if full_ok else "FAIL"),
            "note": (
                "Both halves and summed full dimension are within limits."
                if (left_ok and right_ok and full_ok)
                else ("Full sum is within limits, but one side exceeds half-symmetry limit — check centerline offset!" if full_ok else "Reconstructed full dimension is OUT OF LIMITS.")
            ),
        }
    elif measured_half not in (None, ""):
        yh = dec(measured_half, "measured_half")
        doubled_y = yh * k
        half_ok = half_lsl <= yh <= half_usl
        full_ok = full_lsl <= doubled_y <= full_usl
        measurement_check = {
            "mode": "single_half_doubled",
            "measured_half": fmt_dec(yh, 4),
            "doubled_full": fmt_dec(doubled_y, 4),
            "deviation_from_half_nominal": fmt_dec(yh - half_nom, 4),
            "deviation_from_half_midpoint": fmt_dec(yh - half_mid, 4),
            "half_within_limits": half_ok,
            "full_within_limits": full_ok,
            "status": "PASS" if (half_ok and full_ok) else "FAIL",
            "note": (
                f"Measured half {fmt_dec(yh, 4)} {tu} (×{fmt_dec(k, 2)} = {fmt_dec(doubled_y, 4)} {tu}) is within both half and full drawing limits."
                if (half_ok and full_ok)
                else f"Measured half {fmt_dec(yh, 4)} {tu} (×{fmt_dec(k, 2)} = {fmt_dec(doubled_y, 4)} {tu}) is OUT OF LIMITS."
            ),
        }

    return {
        "formula_id": "CALC-HALF-001",
        "formula_version": ENGINE_VERSION,
        "value_origin": "DERIVED",
        "unit": tu,
        "split_factor": str(k),
        "full": {
            "nominal": fmt_dec(n, 4),
            "lsl": fmt_dec(full_lsl, 4),
            "usl": fmt_dec(full_usl, 4),
            "midpoint": fmt_dec(full_mid, 4),
            "tolerance_width": fmt_dec(full_width, 4),
            "centered_spec": f"{fmt_dec(full_mid, 4)} ± {fmt_dec(full_sym_tol, 4)} {tu}",
        },
        "half_exact": {
            "nominal": fmt_dec(half_nom, 4),
            "upper_dev": fmt_dec(half_u_dev, 4),
            "lower_dev": fmt_dec(half_l_dev, 4),
            "lsl": fmt_dec(half_lsl, 4),
            "usl": fmt_dec(half_usl, 4),
            "midpoint": fmt_dec(half_mid, 4),
            "tolerance_width": fmt_dec(half_width, 4),
            "exact_symmetric_tol": fmt_dec(half_sym_tol, 4),
            "centered_spec": f"{fmt_dec(half_mid, 4)} ± {fmt_dec(half_sym_tol, 4)} {tu}",
        },
        "shop_floor_safe_target": {
            "target_nominal": fmt_dec(rounded_mid, dp),
            "safe_symmetric_tol": fmt_dec(safe_sym, dp),
            "spec_label": f"{fmt_dec(rounded_mid, dp)} ± {fmt_dec(safe_sym, dp)} {tu}",
            "half_range": f"{fmt_dec(rounded_mid - safe_sym, 4)} .. {fmt_dec(rounded_mid + safe_sym, 4)} {tu}",
            "doubled_range": f"{fmt_dec(shop_doubled_lsl, 4)} .. {fmt_dec(shop_doubled_usl, 4)} {tu}",
            "guaranteed_within_full": (shop_doubled_lsl >= full_lsl) and (shop_doubled_usl <= full_usl),
        },
        "proposed_check": proposed_check,
        "measurement_check": measurement_check,
    }


def _clean_feature_label(ch: dict[str, Any]) -> str:
    """Replace ugly internal boc_det_xxxx keys with clean human-readable feature descriptions."""
    raw_name = str(ch.get("feature_name") or "").strip()
    cat = str(ch.get("category") or "linear").lower()
    spec = str(ch.get("original_value") or "").strip()
    if raw_name and not raw_name.lower().startswith(("boc_", "dim_")):
        return raw_name
    if cat == "diameter" or "ø" in spec.lower() or spec.upper().startswith("Ø"):
        return "Diameter"
    if cat == "radius" or re.match(r"^\d*\s*[xX×]?\s*R", spec):
        return "Radius"
    return "Linear Dimension"


def analyze_drawing_halved_candidates(characteristics: list[dict[str, Any]]) -> dict[str, Any]:
    """Scan drawing characteristics with strict engineering filters (no fillets, chamfers, angles,
    or repeated pitch counts) to surface ONLY clean, genuine halved/center-distance findings:
      1. Full <-> Half pairs (linear-to-linear or diameter-to-radius) with tight match window.
      2. Unilateral / Asymmetric linear/diameter specs where midpoint != nominal.
      3. Key diameters (Ø) converted to consistent radial/centerline limits.
    """
    valid: list[dict[str, Any]] = []
    for ch in characteristics or []:
        if ch.get("nominal") is None or ch.get("upper_deviation") is None or ch.get("lower_deviation") is None:
            continue
        cat = str(ch.get("category") or "linear").lower()
        raw_spec = str(ch.get("original_value") or "").strip()
        if cat in ("angle", "thread", "surface_finish", "note", "datum", "chamfer", "fillet") or cat.startswith("gdt"):
            continue
        # Exclude fillets/radii/chamfers/angles/pattern counts (e.g. 4XR0.5MAX, 2XR0.25, 4xR1.0, 3X3.56, 2X45.00)
        is_radius_cat = cat == "radius" or bool(re.search(r"(?:^|\s)R\s*[0-9lI]", raw_spec))
        is_excluded_pattern = bool(_FILLET_OR_PATTERN_RE.search(raw_spec)) and not is_radius_cat
        # Detect OCR-split 90° angles like "9 0"
        if re.match(r"^\s*9\s+0\s*$", raw_spec):
            continue
        if is_excluded_pattern:
            continue
        try:
            nom_d = dec(ch["nominal"])
            ut_d = dec(ch["upper_deviation"])
            lt_d = dec(ch["lower_deviation"])
            if nom_d <= 0:
                continue
            if lt_d > ut_d:
                lt_d, ut_d = ut_d, lt_d
            is_diameter = (cat == "diameter") or ("ø" in raw_spec.lower()) or ("dia" in str(ch.get("feature_name") or "").lower()) or ("bore" in str(ch.get("feature_name") or "").lower())
            # Skip tiny non-diameter features (< 4 mm) that are usually grooves/fillets/chamfers
            if nom_d < Decimal("4") and not is_diameter:
                continue
            # Also skip single-radius items < 5 mm (corner fillets, not half-diameter radii)
            if is_radius_cat and nom_d < Decimal("5"):
                continue
            has_explicit_tol = not bool(ch.get("requires_engineer_confirmation", False))
            valid.append({
                "ch": ch,
                "label": _clean_feature_label(ch),
                "raw_spec": raw_spec,
                "nom": nom_d,
                "ut": ut_d,
                "lt": lt_d,
                "unit": normalize_unit(ch.get("unit") or "mm"),
                "cat": cat,
                "is_diameter": is_diameter,
                "is_radius": is_radius_cat,
                "has_explicit_tol": has_explicit_tol,
            })
        except ValueError:
            continue

    findings: list[dict[str, Any]] = []
    used_as_full: set[str] = set()
    used_as_half: set[str] = set()

    # Sort largest nominal first so true Full dimensions claim their Half before smaller dims chain-match
    valid_desc = sorted(valid, key=lambda x: x["nom"], reverse=True)

    # Rule 1: Genuine Full <-> Half pairs (Linear<->Linear OR Diameter<->Radius/Linear; NEVER Radius as Full!)
    for a in valid_desc:
        if a["is_radius"] or str(a["ch"]["id"]) in used_as_half:
            continue
        full_half_nom = a["nom"] / Decimal("2")
        full_mid_half = ((a["nom"] + a["lt"]) + (a["nom"] + a["ut"])) / Decimal("4")
        full_tol_band = abs((a["nom"] + a["ut"]) - (a["nom"] + a["lt"]))
        # Tight engineering match window: max 0.15 mm (eliminates loose coincidences like 12.5 <-> 6!)
        tol_match = min(Decimal("0.15"), max(Decimal("0.02"), full_tol_band / Decimal("2")))
        best_b = None
        best_err = None
        for b in valid_desc:
            bid = str(b["ch"]["id"])
            if bid == str(a["ch"]["id"]) or bid in used_as_half or bid in used_as_full:
                continue
            if b["unit"] != a["unit"]:
                continue
            # Physical compatibility: Diameter pairs with Radius or Linear; Linear pairs ONLY with Linear
            if not a["is_diameter"] and (b["is_radius"] or b["is_diameter"]):
                continue
            # Require at least one side to carry an explicit drawing tolerance
            if not (a["has_explicit_tol"] or b["has_explicit_tol"]):
                continue
            err = min(abs(b["nom"] - full_half_nom), abs(b["nom"] - full_mid_half))
            if err <= tol_match:
                if best_err is None or err < best_err:
                    best_err = err
                    best_b = b

        if best_b is not None:
            used_as_full.add(str(a["ch"]["id"]))
            used_as_half.add(str(best_b["ch"]["id"]))
            try:
                res = halved_center_tolerance_check(
                    full_nominal=a["nom"],
                    full_upper_tol=a["ut"],
                    full_lower_tol=a["lt"],
                    signed_mode=True,
                    split_factor=2,
                    proposed_half_nominal=best_b["nom"],
                    proposed_half_upper_tol=best_b["ut"],
                    proposed_half_lower_tol=best_b["lt"],
                    unit=a["unit"],
                )
            except ValueError:
                continue
            pchk = res["proposed_check"] or {}
            is_ok = bool(pchk.get("is_consistent", False))
            # Only scream red Conflict when BOTH tolerances are explicit OR full spec is explicit and clearly violated
            both_explicit = a["has_explicit_tol"] and best_b["has_explicit_tol"]
            if is_ok:
                det_type, det_lbl, sev, prio = "CONSISTENT_PAIR", "Consistent Pair", "ok", 3
            elif both_explicit:
                det_type, det_lbl, sev, prio = "PAIR_CONFLICT", "Tolerance Conflict", "bad", 1
            else:
                det_type, det_lbl, sev, prio = "PAIR_CONFLICT", "Verify Half Tolerance", "warn", 2
            findings.append({
                "finding_id": f"pair_{a['ch']['id']}_{best_b['ch']['id']}",
                "priority": prio,
                "detection_type": det_type,
                "detection_label": det_lbl,
                "severity": sev,
                "full_id": a["ch"]["id"],
                "full_balloon": a["ch"].get("balloon_number") or "",
                "full_feature": a["label"],
                "full_original_spec": a["raw_spec"],
                "full_nominal": str(a["nom"]),
                "full_upper_dev": str(a["ut"]),
                "full_lower_dev": str(a["lt"]),
                "unit": a["unit"],
                "paired_half_id": best_b["ch"]["id"],
                "paired_half_balloon": best_b["ch"].get("balloon_number") or "",
                "paired_half_spec": best_b["raw_spec"],
                "paired_half_nominal": str(best_b["nom"]),
                "paired_half_upper_dev": str(best_b["ut"]),
                "paired_half_lower_dev": str(best_b["lt"]),
                "full_limits": f"{res['full']['lsl']} .. {res['full']['usl']}",
                "exact_half_limits": f"{res['half_exact']['lsl']} .. {res['half_exact']['usl']}",
                "exact_half_centered": res["half_exact"]["centered_spec"],
                "naive_half_nominal": res["half_exact"]["nominal"],
                "safe_shop_target": res["shop_floor_safe_target"]["spec_label"],
                "safe_doubled_range": res["shop_floor_safe_target"]["doubled_range"],
                "proposed_doubled_range": f"{pchk.get('doubled_lsl', '')} .. {pchk.get('doubled_usl', '')}",
                "violation_summary": pchk.get("explanation") or "",
                "requires_confirmation": not both_explicit,
                "calculation": res,
            })

    # Rule 2 & 3: Unilateral / Asymmetric explicit specs + Key Diameters (Ø -> Radius)
    for a in valid_desc:
        cid = str(a["ch"]["id"])
        if cid in used_as_full or cid in used_as_half or a["is_radius"]:
            continue
        is_unilateral = a["has_explicit_tol"] and abs(a["ut"] + a["lt"]) > Decimal("0.00001")
        if not (is_unilateral or a["is_diameter"]):
            continue
        try:
            res = halved_center_tolerance_check(
                full_nominal=a["nom"],
                full_upper_tol=a["ut"],
                full_lower_tol=a["lt"],
                signed_mode=True,
                split_factor=2,
                unit=a["unit"],
            )
        except ValueError:
            continue
        shop = res["shop_floor_safe_target"]
        if is_unilateral:
            det_type, det_lbl, sev, prio = "UNILATERAL_SHIFT_RISK", "Unilateral Shift", "warn", 2
            msg = f"Midpoint shifted from N÷2 ({res['half_exact']['nominal']}). Use {shop['spec_label']} so ×2 stays inside {res['full']['lsl']} .. {res['full']['usl']} {a['unit']}."
        else:
            det_type, det_lbl, sev, prio = "DIAMETER_TO_RADIUS", "Diameter → Radius", "info", 4
            msg = f"Radial target {shop['spec_label']} keeps full diameter inside {res['full']['lsl']} .. {res['full']['usl']} {a['unit']}."
        findings.append({
            "finding_id": f"auto_{cid}",
            "priority": prio,
            "detection_type": det_type,
            "detection_label": det_lbl,
            "severity": sev,
            "full_id": a["ch"]["id"],
            "full_balloon": a["ch"].get("balloon_number") or "",
            "full_feature": a["label"],
            "full_original_spec": a["raw_spec"],
            "full_nominal": str(a["nom"]),
            "full_upper_dev": str(a["ut"]),
            "full_lower_dev": str(a["lt"]),
            "unit": a["unit"],
            "paired_half_id": "",
            "paired_half_balloon": "",
            "paired_half_spec": "",
            "paired_half_nominal": shop["target_nominal"],
            "paired_half_upper_dev": shop["safe_symmetric_tol"],
            "paired_half_lower_dev": f"-{shop['safe_symmetric_tol']}",
            "full_limits": f"{res['full']['lsl']} .. {res['full']['usl']}",
            "exact_half_limits": f"{res['half_exact']['lsl']} .. {res['half_exact']['usl']}",
            "exact_half_centered": res["half_exact"]["centered_spec"],
            "naive_half_nominal": res["half_exact"]["nominal"],
            "safe_shop_target": shop["spec_label"],
            "safe_doubled_range": shop["doubled_range"],
            "proposed_doubled_range": shop["doubled_range"],
            "violation_summary": msg,
            "requires_confirmation": not a["has_explicit_tol"],
            "calculation": res,
        })

    findings.sort(key=lambda f: (f["priority"], str(f["full_balloon"])))
    summary = {
        "total_scanned": len(valid),
        "total_findings": len(findings),
        "pair_conflicts": sum(1 for f in findings if f["detection_type"] == "PAIR_CONFLICT"),
        "consistent_pairs": sum(1 for f in findings if f["detection_type"] == "CONSISTENT_PAIR"),
        "unilateral_shift_risks": sum(1 for f in findings if f["detection_type"] == "UNILATERAL_SHIFT_RISK"),
        "diameter_to_radius": sum(1 for f in findings if f["detection_type"] == "DIAMETER_TO_RADIUS"),
        "symmetric_spans": 0,
    }
    return {"summary": summary, "findings": findings}


def suggest_iso_2768_tolerance(nominal: float, tol_class: str = "m") -> float | None:
    """Return suggested ISO 2768-1 linear bilateral tolerance (mm) for a nominal size."""
    cls = (tol_class or "m").strip().lower()[:1]
    table = ISO_2768_LINEAR.get(cls) or ISO_2768_LINEAR["m"]
    for lo, hi, tol in table:
        if lo <= nominal <= hi:
            return tol
    return None


def map_instrument_to_method(instrument_name: str, category: str = "linear") -> str:
    """Map Nanvi's Measurement Feasibility instrument text to Step 10 calculator method."""
    s = f"{instrument_name or ''} {category or ''}".lower()
    if any(k in s for k in ("cmm", "coordinate", "3d scan", "optical", "profile")):
        return "cmm"
    if any(k in s for k in ("bore", "internal micro", "three-point", "air gauge", "plug")):
        return "bore_gauge"
    if any(k in s for k in ("micrometer", "outside micro")):
        return "micrometer"
    if any(k in s for k in ("height", "surface plate")):
        return "height_gauge"
    if any(k in s for k in ("dial", "runout", "dti", "indicator", "concentricity", "flatness", "roundness")):
        return "dial_indicator"
    if any(k in s for k in ("depth",)):
        return "depth_gauge"
    if any(k in s for k in ("vernier", "caliper")):
        return "vernier_caliper"
    return "vernier_caliper"


def parse_spec_for_metrology(
    original_value: str,
    interpreted: dict[str, Any] | None = None,
    *,
    default_unit: str = "mm",
    general_tol_class: str | None = None,
) -> dict[str, Any]:
    """Extract metrology-applicable values (nominal, signed upper/lower dev, LSL, USL, unit)
    from a Nanvi DrawingParameter without ever mutating original_value."""
    interp = interpreted if isinstance(interpreted, dict) else {}
    raw = str(original_value or "").strip()
    unit = normalize_unit(interp.get("unit") or default_unit)

    nominal = interp.get("nominal")
    tol_plus = interp.get("tol_plus")
    tol_minus = interp.get("tol_minus")
    signed_mode = False
    tol_source = "explicit_drawing"
    needs_confirmation = False

    # Always parse immutable original_value first so corrupted upstream OCR interpreted_value cannot override clear specs (e.g. "24.44 -0.5")
    raw_nominal = None
    raw_tp = None
    raw_tm = None
    m_uni = _TOL_UNILATERAL_RE.search(raw)
    m_bi = _TOL_BILATERAL_RE.search(raw)
    m_single = _TOL_SINGLE_UNILATERAL_RE.search(raw)
    if m_uni and (m_uni.group(2) in ("+", "-") or m_uni.group(4) in ("+", "-")):
        raw_nominal = float(m_uni.group(1))
        s1 = -1.0 if m_uni.group(2) == "-" else 1.0
        s2 = -1.0 if m_uni.group(4) == "-" else 1.0
        v1 = s1 * float(m_uni.group(3))
        v2 = s2 * float(m_uni.group(5))
        raw_tp = max(v1, v2)
        raw_tm = min(v1, v2)
    elif m_bi:
        raw_nominal = float(m_bi.group(2))
        t = float(m_bi.group(3))
        raw_tp = t
        raw_tm = -t
    elif m_single:
        raw_nominal = float(m_single.group(1))
        sgn = m_single.group(2)
        val = float(m_single.group(3))
        if sgn == "-":
            raw_tp = 0.0
            raw_tm = -val
        else:
            raw_tp = val
            raw_tm = 0.0

    if raw_nominal is not None and raw_tp is not None and raw_tm is not None:
        nominal = raw_nominal
        tol_plus = raw_tp
        tol_minus = raw_tm
        signed_mode = True
    elif nominal is None:
        m_num = _NUM_RE.search(raw)
        if m_num:
            nominal = float(m_num.group(1))
    else:
        # Normalize tol_plus / tol_minus sign conventions from existing Nanvi rows
        if tol_plus is not None or tol_minus is not None:
            tp = float(tol_plus or 0.0)
            tm = float(tol_minus or 0.0)
            imin, imax = interp.get("min"), interp.get("max")
            # Nanvi inspection rows often store tol_minus as a positive magnitude (e.g., 4XR0.5MAX -> min=0, max=0.5, tol_minus=0.5)
            if tm > 0:
                if imin is not None and abs((float(nominal) - tm) - float(imin)) <= 1e-4:
                    tm = -tm
                elif "max" in raw.lower() and tp == 0.0:
                    tm = -tm
                elif ("-" in raw or "±" in raw or "+/-" in raw) and f"+{tm:g}/+" not in raw:
                    tm = -tm
                elif tm > tp:
                    tm = -tm
            tol_plus = tp
            tol_minus = tm
            signed_mode = True

    # If tolerances still missing, check min/max in interpreted_value
    if nominal is not None and tol_plus is None and tol_minus is None:
        imin, imax = interp.get("min"), interp.get("max")
        if imin is not None and imax is not None:
            tol_plus = round(float(imax) - float(nominal), 6)
            tol_minus = round(float(imin) - float(nominal), 6)
            signed_mode = True

    # If still no tolerance, provide ISO 2768 general tolerance suggestion flagged as REQUIRES CONFIRMATION!
    if nominal is not None and tol_plus is None and tol_minus is None:
        suggested = suggest_iso_2768_tolerance(float(nominal), general_tol_class or "m")
        if suggested is not None:
            if unit == "in":
                suggested = round(suggested / 25.4, 4)
            tol_plus = suggested
            tol_minus = -suggested
            signed_mode = True
            tol_source = f"suggested_iso_2768_{general_tol_class or 'm'}"
            needs_confirmation = True
        else:
            tol_source = "missing_tolerance"
            needs_confirmation = True

    lsl = None
    usl = None
    tol_width = None
    req_resolution = None
    if nominal is not None and tol_plus is not None and tol_minus is not None:
        n_d = dec(nominal)
        tp_d = dec(tol_plus)
        tm_d = dec(tol_minus)
        usl_d = n_d + tp_d
        lsl_d = (n_d + tm_d) if signed_mode else (n_d - abs(tm_d))
        if lsl_d > usl_d:
            lsl_d, usl_d = usl_d, lsl_d
            tol_plus = float(usl_d - n_d)
            tol_minus = float(lsl_d - n_d)
        lsl = fmt_dec(lsl_d, 4)
        usl = fmt_dec(usl_d, 4)
        tw_d = usl_d - lsl_d
        tol_width = fmt_dec(tw_d, 4)
        req_resolution = fmt_dec(tw_d / Decimal("10"), 4)

    return {
        "nominal": fmt_dec(nominal, 4) if nominal is not None else None,
        "upper_deviation": fmt_dec(tol_plus, 4) if tol_plus is not None else None,
        "lower_deviation": fmt_dec(tol_minus, 4) if tol_minus is not None else None,
        "signed_mode": True,
        "lsl": lsl,
        "usl": usl,
        "tolerance_width": tol_width,
        "required_gauge_resolution_10to1": req_resolution,
        "unit": unit,
        "tolerance_source": tol_source,
        "requires_engineer_confirmation": needs_confirmation,
    }
