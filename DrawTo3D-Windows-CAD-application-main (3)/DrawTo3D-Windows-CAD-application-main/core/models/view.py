"""Drawing views (front, section, detail...). Detection is implemented in M2."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class ViewRole(str, Enum):
    FRONT = "front"
    TOP = "top"
    RIGHT = "right"
    LEFT = "left"
    BOTTOM = "bottom"
    REAR = "rear"
    SECTION = "section"
    DETAIL = "detail"
    ISOMETRIC = "isometric"
    UNKNOWN = "unknown"


class View(BaseModel):
    id: str
    page: int = 0
    label: str | None = None  # e.g. "SECTION A-A"
    role: ViewRole = ViewRole.UNKNOWN
    bbox: tuple[float, float, float, float]  # sheet mm
    scale: tuple[float, float] | None = None  # (drawing, real)
    to_scale: bool = True
    confidence: float = 0.0
