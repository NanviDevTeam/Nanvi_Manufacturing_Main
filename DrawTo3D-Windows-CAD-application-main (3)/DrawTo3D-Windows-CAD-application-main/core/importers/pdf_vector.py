"""Vector PDF importer (PyMuPDF).

Extracts every stroked/filled path (lines, beziers, rectangles, quads) and every
text span with its exact position, rotation and size. All coordinates are
converted from PDF points to sheet millimetres (y down).

Merging of collinear segments, snapping and arc recovery are M2 work and live in
``core.analysis``; this importer stays a faithful copy of the file.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import pymupdf as fitz

from core.importers import scan_file
from core.models.drawing import DrawingDocument, Page, Segment, SegmentKind, SourceKind, TextSpan

log = logging.getLogger(__name__)

PT_TO_MM = 25.4 / 72.0
BEZIER_SAMPLES = 12


class ImportCancelled(Exception):
    pass


def _bezier(p0, p1, p2, p3, n: int = BEZIER_SAMPLES) -> list[tuple[float, float]]:
    pts = []
    for i in range(n + 1):
        t = i / n
        mt = 1 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _segments_from_path(path: dict, mat: fitz.Matrix) -> list[Segment]:
    a, b, c, d, e, f = mat.a, mat.b, mat.c, mat.d, mat.e, mat.f

    def tp(p) -> tuple[float, float]:  # plain arithmetic: ~10x faster than Point * Matrix
        x, y = p[0], p[1]
        return ((x * a + y * c + e) * PT_TO_MM, (x * b + y * d + f) * PT_TO_MM)

    width = (path.get("width") or 0.0) * PT_TO_MM
    dashes = path.get("dashes") or ""
    dashed = bool(dashes) and not dashes.strip().startswith("[]")
    color = path.get("color") or path.get("fill")
    common = {"width": width, "dashed": dashed, "color": tuple(color) if color else None}

    out: list[Segment] = []
    run: list[tuple[float, float]] = []  # connected straight pieces of this path

    def flush() -> None:
        if len(run) == 2:
            out.append(Segment(kind=SegmentKind.LINE, points=list(run), **common))
        elif len(run) > 2:
            out.append(Segment(kind=SegmentKind.POLYLINE, points=list(run), **common))
        run.clear()

    for item in path.get("items", []):
        op = item[0]
        if op != "l":
            flush()
        if op == "l":
            p1, p2 = tp(item[1]), tp(item[2])
            if run and math.dist(run[-1], p1) > 1e-9:
                flush()
            if not run:
                run.append(p1)
            run.append(p2)
        elif op == "c":
            pts = _bezier(tp(item[1]), tp(item[2]), tp(item[3]), tp(item[4]))
            out.append(Segment(kind=SegmentKind.BEZIER, points=pts, **common))
        elif op == "re":
            r = item[1]
            corners = [tp(r.tl), tp(r.tr), tp(r.br), tp(r.bl), tp(r.tl)]
            out.append(Segment(kind=SegmentKind.POLYLINE, points=corners, **common))
        elif op == "qu":
            q = item[1]
            corners = [tp(q.ul), tp(q.ur), tp(q.lr), tp(q.ll), tp(q.ul)]
            out.append(Segment(kind=SegmentKind.POLYLINE, points=corners, **common))
    flush()
    return out


def _texts_from_page(page: fitz.Page, mat: fitz.Matrix) -> list[TextSpan]:
    spans: list[TextSpan] = []
    raw = page.get_text("rawdict")
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            cos, sin = line.get("dir", (1.0, 0.0))
            # PDF y is down, so a visually counter-clockwise rotation has negative sin
            angle = round(math.degrees(math.atan2(-sin, cos)), 3) + 0.0
            for span in line.get("spans", []):
                text = "".join(ch.get("c", "") for ch in span.get("chars", []))
                if not text.strip():
                    continue
                r = fitz.Rect(span["bbox"]) * mat
                o = fitz.Point(span["origin"]) * mat
                spans.append(
                    TextSpan(
                        text=text,
                        bbox=(r.x0 * PT_TO_MM, r.y0 * PT_TO_MM, r.x1 * PT_TO_MM, r.y1 * PT_TO_MM),
                        origin=(o.x * PT_TO_MM, o.y * PT_TO_MM),
                        angle=angle,
                        size=span.get("size", 0.0) * PT_TO_MM,
                        font=span.get("font", ""),
                    )
                )
    return spans


def import_pdf(path: str | Path, progress=None, cancelled=None) -> DrawingDocument:
    """Import a vector PDF. ``progress(int)`` and ``cancelled() -> bool`` are optional."""
    path = Path(path)
    doc = fitz.open(path)
    pages: list[Page] = []
    warnings: list[str] = []
    scanned = False
    try:
        for i, page in enumerate(doc):
            if cancelled and cancelled():
                raise ImportCancelled()
            mat = page.rotation_matrix  # identity when the page is not rotated
            if page.rotation:
                warnings.append(f"Page {i + 1} is rotated {page.rotation}°; coordinates were rotated to match.")
            segments: list[Segment] = []
            for p in page.get_drawings():
                segments.extend(_segments_from_path(p, mat))
            texts = _texts_from_page(page, mat)
            picture = scan_file.is_scan(page, len(segments))
            if (picture or (not texts and len(segments) > 60)) and scan_file.turn_upright(page):
                warnings.append(scan_file.TURNED)
                mat = page.rotation_matrix
                segments = [s for p in page.get_drawings() for s in _segments_from_path(p, mat)]
            if picture:
                got, more = scan_file.read_pdf_page(page, i, cancelled or (lambda: False))
                pages.append(got)
                warnings += more
                scanned = True
                if progress:
                    progress(int(100 * (i + 1) / len(doc)))
                continue
            if segments and not texts and len(segments) > 60:
                texts = _outlined_text(page, i, warnings)
            pasted = scan_file.pasted_picture(page, len(segments))
            if pasted:  # the sheet as it looks, frame and picture together
                warnings.append(pasted)
                stop = cancelled or (lambda: False)
                got, more = scan_file.read_pasted_sheet(page, i, stop) or scan_file.read_pdf_page(page, i, stop)
                pages.append(got)
                warnings += more
                scanned = True
                continue
            rect = page.rect  # already the rotated (displayed) size
            pages.append(
                Page(
                    index=i,
                    width_mm=rect.width * PT_TO_MM,
                    height_mm=rect.height * PT_TO_MM,
                    segments=segments,
                    texts=texts,
                )
            )
            if not segments and not texts:
                warnings.append(f"Page {i + 1} is empty.")
            elif not texts:
                warnings.append(f"Page {i + 1} has lines but no readable text, so no dimensions were found.")
            if progress:
                progress(int(100 * (i + 1) / len(doc)))
            log.info("PDF page %d: %d segments, %d text spans", i + 1, len(segments), len(texts))
        for shown, page in zip(pages, doc, strict=False):
            shown.rotation = page.rotation
    finally:
        doc.close()
    kind = SourceKind.RASTER if scanned else SourceKind.PDF_VECTOR
    return DrawingDocument(source_path=str(path), source_kind=kind, pages=pages, import_warnings=warnings)


def _outlined_text(page: fitz.Page, index: int, warnings: list[str]) -> list[TextSpan]:
    from core.importers.ocr import OcrUnavailable

    try:
        texts = scan_file.read_pdf_text(page, index)
    except OcrUnavailable as exc:
        warnings.append(str(exc))
        return []
    if texts:
        warnings.append(
            f"The lettering on page {index + 1} is drawn as lines; it was read from the picture. "
            "Compare the numbers with the sheet."
        )
    return texts


def render_page_png(
    path: str | Path, page_index: int = 0, dpi: int = 200, rotation: int | None = None, most: int = 4000
) -> bytes:
    """Render a page to PNG bytes, at most ``most`` pixels wide or high."""
    with fitz.open(path) as doc:
        page = doc[page_index]
        if rotation is not None:
            page.set_rotation(rotation)
        pix = page.get_pixmap(dpi=int(min(dpi, most * 72 / max(page.rect.width, page.rect.height))))
        return pix.tobytes("png")
