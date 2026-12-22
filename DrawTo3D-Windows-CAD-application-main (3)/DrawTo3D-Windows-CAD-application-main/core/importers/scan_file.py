"""Scanned sheets: pictures inside a PDF, and picture files."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, UnidentifiedImageError

from core.models.drawing import DrawingDocument, Page, SourceKind

log = logging.getLogger(__name__)
MAX_PX = 13000  # keeps the memory needed for a large sheet below about 2 GB
BEST_DPI = 400
PASTED_DPI = 300  # a small picture enlarged further only gets blurred
SCAN_NOTE = (
    "This is a scanned drawing: its lines and numbers were recovered from the picture. "
    "Compare the numbers in the list with the sheet before you use the model."
)


def is_scan(page: pymupdf.Page, n_segments: int) -> bool:
    """A picture fills the sheet and (almost) nothing is drawn on top of it."""
    if n_segments > 60:
        return False
    area = abs(page.rect)
    covered = sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    return covered > 0.4 * area


PASTED = "The drawing on this page is a picture pasted into the PDF"


def pasted_picture(page: pymupdf.Page, n_segments: int) -> str | None:
    """A note when a drawing sits as a picture inside a sheet whose frame and title block are real lines."""
    if n_segments <= 60:
        return None
    area = abs(page.rect)
    pictures = [i for i in page.get_image_info() if i["width"] * i["height"] > 10000]
    boxes = [pymupdf.Rect(i["bbox"]) for i in pictures]  # some programs cut a picture into strips
    if sum(abs(b & page.rect) for b in boxes) > 0.25 * area:
        i, box = max(zip(pictures, boxes, strict=True), key=lambda p: abs(p[1]))
        return f"{PASTED} ({72 * i['width'] / max(box.width, 1):.0f} dpi). Its sizes may be misread; compare them with the sheet."
    return None


def _gray(page: pymupdf.Page, dpi: float) -> np.ndarray:
    pix = page.get_pixmap(dpi=int(dpi), colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, : pix.width].copy()


def _dpi(page: pymupdf.Page) -> int:
    return int(min(BEST_DPI, MAX_PX * 72 / max(page.rect.width, page.rect.height)))


def quarter_turns(gray: np.ndarray) -> int:
    """How many quarter turns counter-clockwise (np.rot90) bring the lettering of a sheet upright."""
    from core.importers import ocr

    f = max(1, round(max(gray.shape) / 3000))
    small = np.asarray(Image.fromarray(gray).reduce(f)) if f > 1 else gray

    def lettering(k: int) -> int:
        return sum(bool(re.search(r"[A-Za-z]{4,}", w.text)) for w in ocr.read_words(np.rot90(small, k).copy()))

    try:
        n = {0: lettering(0)}
        if n[0] >= 12:
            return 0
        n |= {1: lettering(1), 3: lettering(3)}
    except ocr.OcrUnavailable:
        return 0
    best = max(n, key=n.get)
    return best if n[best] >= 8 and n[best] > 2 * n[0] else 0


TURNED = "The sheet lies on its side; it was turned upright."


def turn_upright(page: pymupdf.Page) -> bool:
    """Turn a page whose lettering runs sideways.  True if it was turned."""
    k = quarter_turns(_gray(page, 3000 * 72 / max(page.rect.width, page.rect.height)))
    if k:
        page.set_rotation((page.rotation - 90 * k) % 360)
    return bool(k)


def _true_dpi(page: pymupdf.Page) -> float | None:
    """Resolution of a scan whose PDF states a far too large sheet: its pixels fill an ISO sheet at a usual one."""
    for i in page.get_image_info():
        box = pymupdf.Rect(i["bbox"])
        if abs(box & page.rect) < 0.9 * abs(page.rect) or 72 * i["width"] / max(box.width, 1) > 110:
            continue
        long, short = max(i["width"], i["height"]), min(i["width"], i["height"])
        for side in (297, 420, 594, 841, 1189):
            for dpi in (200, 300, 400, 600):
                if abs(long * 25.4 / dpi - side) < 0.01 * side and abs(short * 25.4 / dpi - side / 2**0.5) < 0.01 * side:
                    return dpi
    return None


def read_pdf_page(page: pymupdf.Page, index: int, cancelled=lambda: False) -> tuple[Page, list[str]]:
    from core.importers.raster import read_page

    true = _true_dpi(page)
    if true:  # as many dots as the picture has
        best = max(72 * i["width"] / max(pymupdf.Rect(i["bbox"]).width, 1) for i in page.get_image_info())
        got, warnings = read_page(_gray(page, round(best)), 25.4 / true, index, cancelled=cancelled)
        return got, [SCAN_NOTE, f"The PDF gives a wrong sheet size; the scan was read at {true} dpi.", *warnings]
    dpi = _dpi(page)
    got, warnings = read_page(_gray(page, dpi), 25.4 / dpi, index, cancelled=cancelled)
    return got, [SCAN_NOTE, *_sharpness(page), *warnings]


def pasted_sheet(page: pymupdf.Page) -> pymupdf.Rect | None:
    """Where a whole sheet was shrunk onto the page as a picture: it has its own ISO proportions."""
    info = [i for i in page.get_image_info() if i["width"] * i["height"] > 10000]
    if not info:
        return None
    box = pymupdf.Rect(info[0]["bbox"])
    for i in info[1:]:  # some programs cut a picture into strips
        box |= pymupdf.Rect(i["bbox"])
    box &= page.rect
    long, short = max(box.width, box.height), min(box.width, box.height)
    whole = abs(box) > 0.92 * abs(page.rect)
    return box if short > 0 and abs(long / short - 2**0.5) < 0.012 and not whole else None


def _own_dots(page: pymupdf.Page) -> np.ndarray | None:
    """The dots of the one upright picture on the page as they are stored: drawing the page would blur them."""
    info = [i for i in page.get_image_info(xrefs=True) if i["width"] * i["height"] > 10000]
    if len(info) != 1 or not info[0].get("xref") or page.rotation:
        return None
    a, b, c, d, *_ = info[0]["transform"]
    if not (a > 0 and d > 0 and abs(b) + abs(c) < 1e-3 * a):
        return None
    pix = pymupdf.Pixmap(page.parent, info[0]["xref"])
    if pix.colorspace is None or pix.alpha:
        return None
    if pix.n != 1:
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]


def read_pasted_sheet(page: pymupdf.Page, index: int, cancelled=lambda: False) -> tuple[Page, list[str]] | None:
    """Read the pasted sheet by itself at the size it was drawn (that of the paper it was pasted on)."""
    from core.importers.raster import read_page

    box = pasted_sheet(page)
    if box is None:
        return None
    long = max(page.rect.width, page.rect.height) * 25.4 / 72
    paper = min((297, 420, 594, 841, 1189), key=lambda s: abs(s - long))
    if abs(paper - long) > 0.02 * paper:
        return None
    gray = _own_dots(page)
    if gray is None:
        dots = max(i["width"] * 72 / max(pymupdf.Rect(i["bbox"]).width, 1) for i in page.get_image_info())
        pix = page.get_pixmap(dpi=round(dots), colorspace=pymupdf.csGRAY, clip=box)
        gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]
    px = max(gray.shape) / paper  # dots per mm of the sheet itself
    f = int(np.clip(round(PASTED_DPI / 25.4 / px), 1, max(1, MAX_PX // max(gray.shape))))
    if f > 1:
        gray = np.asarray(Image.fromarray(gray).resize((gray.shape[1] * f, gray.shape[0] * f), Image.BICUBIC))
    got, warnings = read_page(gray.copy(), 1 / (px * f), index, cancelled=cancelled)
    got.texts += _sideways(gray, 1 / (px * f), got.texts)
    note = f"A whole sheet is pasted into the PDF as a picture ({px * 25.4:.0f} dpi at its true size); it was read by itself."
    return got, [SCAN_NOTE, note, *warnings]


_SIZE = re.compile(r"[ØR]?\d{1,3}(\.\d{1,3})?(±\d?\.?\d+)?°?")


def _sideways(gray: np.ndarray, mm: float, known: list) -> list:
    """Numbers that run up the sheet."""
    from core.importers.raster import read_page

    h = gray.shape[0] * mm
    out = []
    for t in read_page(np.rot90(gray, -1).copy(), mm, text_only=True)[0].texts:
        x0, y0, x1, y1 = t.bbox
        box = (y0, h - x1, y1, h - x0)
        if not _SIZE.fullmatch(t.text.replace(" ", "")) or not re.search(r"\d{2}|\.", t.text):
            continue
        if any(
            min(box[2], k.bbox[2]) > max(box[0], k.bbox[0]) and min(box[3], k.bbox[3]) > max(box[1], k.bbox[1]) for k in known
        ):
            continue
        out.append(t.model_copy(update={"bbox": box, "origin": (y1, h - x0), "angle": 90.0}))
    return out


def read_pdf_text(page: pymupdf.Page, index: int) -> list:
    """Text of a vector sheet whose lettering is drawn as lines."""
    from core.importers.raster import read_page

    dpi = _dpi(page)
    return read_page(_gray(page, dpi), 25.4 / dpi, index, text_only=True)[0].texts


def _sharpness(page: pymupdf.Page) -> list[str]:
    best = max((72 * i["width"] / max(pymupdf.Rect(i["bbox"]).width, 1) for i in page.get_image_info()), default=0)
    return _too_coarse(best)


def _too_coarse(dpi: float) -> list[str]:
    if dpi >= 190:
        return []
    return [f"The scan is coarse ({dpi:.0f} dpi). Numbers may be misread; 300 dpi or more is recommended."]


def import_picture(path: str | Path, progress=None, cancelled=None) -> DrawingDocument:
    from core.importers.raster import read_page

    Image.MAX_IMAGE_PIXELS = 400_000_000
    try:
        opened = Image.open(path)
    except UnidentifiedImageError as exc:
        raise ValueError(f"{Path(path).name} is not a picture, or it is damaged.") from exc
    with opened as im:
        dpi = im.info.get("dpi", (0, 0))[0]
        im = im.convert("RGBA") if im.mode in ("P", "LA", "PA") else im
        if im.mode == "RGBA":  # transparent means paper
            paper = Image.new("RGBA", im.size, "white")
            im = Image.alpha_composite(paper, im)
        im = im.convert("L")
        warnings = [SCAN_NOTE]
        dpi = float(dpi or 0)
        if not 70 <= dpi <= 2400:
            dpi = 300.0
            warnings.append("The picture does not say its resolution; 300 dpi was assumed. The printed sizes set the scale.")
        else:
            warnings += _too_coarse(dpi)
        f = min(1.0, MAX_PX / max(im.size), BEST_DPI / dpi if dpi > 1.4 * BEST_DPI else 1.0)
        if dpi < 250:
            f = min(300 / dpi, MAX_PX / max(im.size))
        if f != 1.0:
            im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS if f > 1 else Image.BICUBIC)
        gray = np.asarray(im).copy()
    turns = quarter_turns(gray)
    if turns:
        gray = np.rot90(gray, turns).copy()
        warnings.append(TURNED)
    if progress:
        progress(20)
    page, more = read_page(gray, 25.4 / (dpi * f), 0, cancelled=cancelled or (lambda: False))
    if progress:
        progress(100)
    return DrawingDocument(source_path=str(path), source_kind=SourceKind.RASTER, pages=[page], import_warnings=warnings + more)
