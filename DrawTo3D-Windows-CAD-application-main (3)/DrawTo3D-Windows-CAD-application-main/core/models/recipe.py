"""Part Recipe: the single source of truth for building a solid.

M1 fixes the top-level shape and file format (``.d3d.json``). The family-specific
bodies are filled in by M3 (revolved) and M5 (prismatic).
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from core.models.dimension import Dimension
from core.models.drawing import TitleBlock
from core.models.view import View

RECIPE_SCHEMA_VERSION = 1


class PartFamily(str, Enum):
    REVOLVED = "revolved"
    PRISMATIC = "prismatic"
    SHEET_METAL = "sheet_metal"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class ProfileSegment(BaseModel):
    """One side of the closed half-profile, in mm. ``z`` = axial, ``r`` = radius."""

    kind: Literal["line", "arc"]
    start: tuple[float, float]  # (z, r)
    end: tuple[float, float]
    mid: tuple[float, float] | None = None  # a point on the arc (arcs only)
    center: tuple[float, float] | None = None  # arcs only
    radius: float | None = None  # arcs only
    face: str = ""  # cylinder | plane | cone | torus (what the revolve produces)
    note: str = ""


class ScaleReference(BaseModel):
    """How drawing units were converted to mm (a wireframe picture carries no dimensions)."""

    kind: Literal["max_diameter", "overall_length", "drawing_scale"]
    value_mm: float
    drawing_units_per_mm: float
    user_confirmed: bool = False


class Cut(BaseModel):
    """A straight hole or pocket along the axis, beside it or on it."""

    shape: Literal["round", "hexagon"] = "round"
    size: float  # Ø, or width across flats
    x: float = 0.0
    y: float = 0.0
    end: Literal["left", "right"] = "left"  # the end it is measured from
    start: float = 0.0  # distance from that end
    depth: float = 0.0  # 0 = through


class RevolvedPart(BaseModel):
    """Family A: profile revolved 360° about the Z axis."""

    segments: list[ProfileSegment]
    scale: ScaleReference | None = None
    symmetric: bool = False
    source: str = ""  # e.g. "isometric wireframe"
    notes: list[str] = Field(default_factory=list)  # things the user must review
    info: list[str] = Field(default_factory=list)  # how the profile was derived (no action needed)
    bore: RevolvedPart | None = None  # a bore with an axis of its own, cut out of the body
    bore_offset: float = 0.0  # distance of the two axes
    cuts: list[Cut] = Field(default_factory=list)


class PartRecipe(BaseModel):
    schema_version: int = RECIPE_SCHEMA_VERSION
    family: PartFamily = PartFamily.UNKNOWN
    source_drawing: str | None = None
    title_block: TitleBlock | None = None
    views: list[View] = Field(default_factory=list)
    dimensions: list[Dimension] = Field(default_factory=list)
    revolved: RevolvedPart | None = None
    material: str | None = None
    body: dict = Field(default_factory=dict)  # other families, typed in M5

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PartRecipe:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
