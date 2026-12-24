"""Raw drawing data, as extracted by an importer, before any interpretation.

Coordinate convention: every importer converts to **sheet millimetres** with the
origin at the top-left of the sheet and **y pointing down** (the same convention
as PDF/Qt). DXF model space (y up) is flipped on import.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class SegmentKind(str, Enum):
    LINE = "line"
    ARC = "arc"
    CIRCLE = "circle"
    BEZIER = "bezier"
    POLYLINE = "polyline"


class Segment(BaseModel):
    """One piece of vector geometry.

    ``points`` always holds a polyline approximation that can be drawn directly.
    Arcs and circles additionally keep their exact parameters.
    """

    kind: SegmentKind
    points: list[tuple[float, float]]
    center: tuple[float, float] | None = None
    radius: float | None = None
    start_angle: float | None = None  # degrees, counter-clockwise in y-up space
    end_angle: float | None = None
    width: float = 0.0  # stroke width in mm (0 = hairline)
    dashed: bool = False
    color: tuple[float, float, float] | None = None
    layer: str | None = None


class TextSpan(BaseModel):
    """A run of text with its exact position."""

    text: str
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in sheet mm
    origin: tuple[float, float]
    angle: float = 0.0  # degrees, 0 = horizontal, left-to-right
    size: float = 0.0  # font height in mm
    font: str = ""
    doubt: str = ""  # text read from a picture: why it should be looked at ("" = read twice, same result)

    enclosed: bool = False  # scans: inside a balloon, frame or table cell

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2


class SourceDimension(BaseModel):
    """A dimension stored as an entity in the source file (DXF DIMENSION)."""

    measurement: float | None = None
    text_override: str = ""
    dim_type: str = ""
    position: tuple[float, float] | None = None
    layer: str | None = None


class Page(BaseModel):
    index: int
    width_mm: float
    height_mm: float
    segments: list[Segment] = Field(default_factory=list)
    texts: list[TextSpan] = Field(default_factory=list)
    source_dimensions: list[SourceDimension] = Field(default_factory=list)
    rotation: int = 0  # quarter turns (degrees) at which the PDF page is upright
    scanned: bool = False  # lines and text were recovered from a picture


class SourceKind(str, Enum):
    PDF_VECTOR = "pdf_vector"
    DXF = "dxf"
    RASTER = "raster"


class Units(str, Enum):
    MM = "mm"
    INCH = "inch"
    UNKNOWN = "unknown"


class Projection(str, Enum):
    FIRST_ANGLE = "first_angle"
    THIRD_ANGLE = "third_angle"
    UNKNOWN = "unknown"


class GeneralTolerances(BaseModel):
    """Title-block general tolerances. Keys are decimal places (0, 1, 2, 3)."""

    linear: dict[int, float] = Field(default_factory=dict)
    angular_deg: float | None = None
    text: list[str] = Field(default_factory=list)


class Flag(BaseModel):
    """Something the user must look at. Never silently ignored."""

    level: str  # "info" | "warning" | "question"
    message: str
    field: str | None = None


class TitleBlock(BaseModel):
    title: str | None = None
    drawing_number: str | None = None
    revision: str | None = None
    sheet_scale: tuple[float, float] | None = None  # (drawing, real), e.g. 1:2 -> (1, 2)
    units: Units = Units.UNKNOWN
    projection: Projection = Projection.UNKNOWN
    general_tolerances: GeneralTolerances = Field(default_factory=GeneralTolerances)
    material: str | None = None
    finish: str | None = None
    mass_kg: float | None = None
    confidential: bool = False
    confidential_words: list[str] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)


class DrawingDocument(BaseModel):
    source_path: str
    source_kind: SourceKind
    pages: list[Page]
    title_block: TitleBlock | None = None
    import_warnings: list[str] = Field(default_factory=list)
