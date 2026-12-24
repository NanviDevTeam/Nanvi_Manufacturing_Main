"""Dimension model and the rule for the value a dimension is built at.

Parsing of dimension text is M2; this module only fixes the data shape and the
single function that decides which value a builder uses.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class DimKind(str, Enum):
    LINEAR = "linear"
    DIAMETER = "diameter"
    RADIUS = "radius"
    SPHERICAL_RADIUS = "spherical_radius"
    ANGLE = "angle"
    CHAMFER = "chamfer"
    THREAD = "thread"
    UNKNOWN = "unknown"


def nominal_for_build(base: float, upper: float | None, lower: float | None) -> float:
    """Return the value to build at: the printed value whenever the sheet prints one.

    ``upper``/``lower`` are absolute limits (not deviations).  "24.44 0/-0.5" is built at 24.44, as
    written and drawn.  Only when the printed value is itself outside the limits ("25 +0.3/+0.1") is
    the middle of the band used.  Limit pairs (54.98/54.96) print no value: their middle is the base.
    """
    if upper is None or lower is None or lower - 1e-9 <= base <= upper + 1e-9:
        return base
    return (upper + lower) / 2.0


class Dimension(BaseModel):
    id: str
    raw_text: str
    kind: DimKind = DimKind.UNKNOWN
    value: float | None = None  # base value as written
    upper: float | None = None  # absolute upper limit
    lower: float | None = None  # absolute lower limit
    tol_text: str = ""
    multiplier: int = 1  # "4X"
    is_reference: bool = False  # "(10.5)"
    is_basic: bool = False  # boxed
    limit_kind: str | None = None  # "MIN" | "MAX"
    source_view: str | None = None
    page: int = 0
    bbox: tuple[float, float, float, float] | None = None
    confidence: float = 0.0
    user_confirmed: bool = False
    used_by: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)

    @property
    def nominal(self) -> float | None:
        if self.value is None:
            return None
        return nominal_for_build(self.value, self.upper, self.lower)
