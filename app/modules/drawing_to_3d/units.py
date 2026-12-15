"""Unit handling. Everything internal is millimetres; pixels are NEVER treated as mm."""
TO_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4, "inch": 25.4}
VALID_UNITS = ("mm", "cm", "in")


def norm_unit(u: str | None) -> str:
    u = (u or "").strip().lower()
    if u in ("inch", "inches", '"'):
        return "in"
    return u


def to_mm(value: float, unit: str) -> float:
    unit = norm_unit(unit)
    if unit not in VALID_UNITS:
        raise ValueError(f"Unit '{unit}' is not set. Choose mm, cm or in - units are never assumed.")
    return float(value) * TO_MM[unit]


def convert(value: float, src: str, dst: str) -> float:
    return to_mm(value, src) / TO_MM[norm_unit(dst)]
