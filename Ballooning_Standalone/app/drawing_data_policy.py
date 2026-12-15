"""Privacy policy shared by drawing ingestion and assistant integrations."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


DRAWING_DATA_LOCAL_ONLY = True


def contains_drawing_data(state: Mapping[str, Any]) -> bool:
    if state.get("drawing_context"):
        return True

    documents = state.get("documents") or []
    for document in documents:
        if not isinstance(document, Mapping):
            continue
        if document.get("engineering_records"):
            return True
        if str(document.get("document_type") or "").lower() in {
            "engineering_drawing",
            "mixed",
            "searchable_pdf",
            "scanned_pdf",
        }:
            return True
        suffix = Path(str(document.get("name") or "")).suffix.lower()
        if suffix in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
            return True
    return False
