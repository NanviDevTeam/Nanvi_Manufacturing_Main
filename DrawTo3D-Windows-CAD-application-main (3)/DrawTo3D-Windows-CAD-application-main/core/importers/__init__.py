"""Importer dispatch by file extension."""

from __future__ import annotations

from pathlib import Path

from core.models.drawing import DrawingDocument, SourceKind

RASTER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SUPPORTED_EXTENSIONS = {".pdf", ".dxf", ".dwg"} | RASTER_EXTENSIONS


_last_scan: tuple | None = None  # ((file, size, time), document): reading a scan takes many seconds


def load_drawing(path: str | Path, progress=None, cancelled=None) -> DrawingDocument:
    """Import a drawing and parse its title block.  The last scan is kept, so converting it does not read it again."""
    global _last_scan
    path = Path(path)
    state = path.stat() if path.exists() else None
    key = (str(path.resolve()), state.st_size, state.st_mtime_ns) if state else None
    if key and _last_scan and _last_scan[0] == key:
        return _last_scan[1].model_copy(deep=True)
    doc = _load(path, progress, cancelled)
    if key and doc.source_kind == SourceKind.RASTER:
        _last_scan = (key, doc.model_copy(deep=True))
    return doc


def _load(path: Path, progress, cancelled) -> DrawingDocument:
    from core.analysis.titleblock import parse_title_block

    ext = path.suffix.lower()
    if ext == ".pdf":
        from core.importers.pdf_vector import import_pdf

        doc = import_pdf(path, progress, cancelled)
    elif ext in (".dxf", ".dwg"):
        from core.importers.dxf import import_dxf

        doc = import_dxf(path, progress, cancelled)
    elif ext in RASTER_EXTENSIONS:
        from core.importers.scan_file import import_picture

        doc = import_picture(path, progress, cancelled)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    if doc.pages:
        doc.title_block = parse_title_block(doc.pages[0])
    return doc
