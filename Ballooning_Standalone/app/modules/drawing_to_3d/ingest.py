"""Stage 1-2: file validation, PDF -> image, DXF reading/rendering, DWG conversion route."""
import math, shutil, subprocess, tempfile
from pathlib import Path
import cv2, numpy as np

MAX_BYTES = 50 * 1024 * 1024
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ALLOWED = IMAGE_EXT | {".pdf", ".dxf", ".dwg"}
INSUNITS = {0: "unspecified", 1: "in", 4: "mm", 5: "cm", 6: "m"}


class IngestError(ValueError):
    pass


def validate_upload(filename: str, size: int) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED:
        raise IngestError(f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED))}")
    if size <= 0:
        raise IngestError("File is empty")
    if size > MAX_BYTES:
        raise IngestError(f"File too large ({size/1e6:.1f} MB). Limit is {MAX_BYTES/1e6:.0f} MB")
    return ext


def _pdf_with_pymupdf(pdf_path, out_dir, dpi, max_pages):
    try:
        import pymupdf as fitz          # current name of the package
    except ImportError:
        import fitz                     # older name
    doc = fitz.open(str(pdf_path))
    paths = []
    r0 = doc[0].rect; dpi = min(dpi, 2600 / (max(r0.width, r0.height) / 72))
    info = {"pages": len(doc), "has_text_layer": False, "vector_paths": 0, "engine": "pymupdf"}
    for i, page in enumerate(doc):
        if max_pages is not None and i >= max_pages:
            break
        if page.get_text().strip():
            info["has_text_layer"] = True
        info["vector_paths"] += len(page.get_drawings())
        p = out_dir / f"page_{i+1}.png"
        page.get_pixmap(dpi=dpi).save(str(p))
        paths.append(p)
    return paths, info


def _pdf_with_pdfium(pdf_path, out_dir, dpi, max_pages):
    import pypdfium2 as pdfium          # free fallback, installs everywhere
    pdf = pdfium.PdfDocument(str(pdf_path))
    paths = []
    w0, h0 = pdf[0].get_size(); dpi = min(dpi, 2600 / (max(w0, h0) / 72))
    info = {"pages": len(pdf), "has_text_layer": False, "vector_paths": 0, "engine": "pypdfium2"}
    page_count = len(pdf) if max_pages is None else min(len(pdf), max_pages)
    for i in range(page_count):
        page = pdf[i]
        try:
            if page.get_textpage().get_text_range().strip():
                info["has_text_layer"] = True
        except Exception:
            pass
        p = out_dir / f"page_{i+1}.png"
        page.render(scale=dpi / 72).to_pil().convert("RGB").save(str(p))
        paths.append(p)
    return paths, info


def pdf_to_images(pdf_path: Path, out_dir: Path, dpi=200, max_pages: int | None = 5):
    """PDF -> PNG pages. Tries PyMuPDF first; if it is missing/broken on this PC, falls back to pypdfium2."""
    errors = []
    for fn in (_pdf_with_pymupdf, _pdf_with_pdfium):
        try:
            paths, info = fn(pdf_path, out_dir, dpi, max_pages)
            if paths:
                return paths, info
        except Exception as e:  # ImportError, broken install, corrupt file ...
            errors.append(f"{fn.__name__}: {e}")
    raise IngestError("The PDF could not be opened. Install a PDF reader with:  pip install pymupdf pypdfium2   (details: " + " | ".join(errors) + ")")


def tiff_to_images(tiff_path: Path, out_dir: Path) -> list[Path]:
    """Convert every TIFF frame to a separately addressable PNG sheet."""
    from PIL import Image, ImageSequence

    paths = []
    with Image.open(tiff_path) as source:
        for frame_num, frame in enumerate(ImageSequence.Iterator(source), 1):
            page_path = out_dir / f"page_{frame_num}.png"
            frame.convert("RGB").save(page_path)
            paths.append(page_path)
    if not paths:
        raise IngestError("The TIFF contains no readable frames")
    return paths


def dwg_to_dxf(dwg_path: Path, out_dir: Path) -> Path:
    """External free converters: LibreDWG 'dwg2dxf' or ODA File Converter (free download)."""
    exe = shutil.which("dwg2dxf")
    if exe:
        out = out_dir / (dwg_path.stem + ".dxf")
        subprocess.run([exe, "-y", "-o", str(out), str(dwg_path)], check=True, timeout=120)
        if out.exists():
            return out
    oda = shutil.which("ODAFileConverter")
    if oda:
        subprocess.run([oda, str(dwg_path.parent), str(out_dir), "ACAD2018", "DXF", "0", "1", dwg_path.name], check=True, timeout=180)
        out = out_dir / (dwg_path.stem + ".dxf")
        if out.exists():
            return out
    raise IngestError("DWG needs a free external converter. Install LibreDWG (dwg2dxf) or ODA File Converter, "
                      "or export the drawing as DXF from your CAD software and upload the DXF.")


def read_dxf(dxf_path: Path):
    import ezdxf
    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()
    units = INSUNITS.get(int(doc.header.get("$INSUNITS", 0)), "unspecified")
    counts, circles, dims, texts, lines, arcs, polys = {}, [], [], [], [], [], []
    for e in msp:
        t = e.dxftype(); counts[t] = counts.get(t, 0) + 1
        if t == "CIRCLE":
            circles.append({"cx": e.dxf.center.x, "cy": e.dxf.center.y, "diameter": 2 * e.dxf.radius})
        elif t == "LINE":
            lines.append(((e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)))
        elif t == "ARC":
            arcs.append((e.dxf.center.x, e.dxf.center.y, e.dxf.radius, e.dxf.start_angle, e.dxf.end_angle))
        elif t in ("LWPOLYLINE",):
            polys.append([(p[0], p[1]) for p in e.get_points()] + ([] if not e.closed else [(e.get_points()[0][0], e.get_points()[0][1])]))
        elif t == "DIMENSION":
            try:
                dims.append({"measurement": float(e.dxf.actual_measurement), "type": int(e.dxf.dimtype) & 7,
                             "text": e.dxf.text})
            except Exception:
                pass
        elif t in ("TEXT", "MTEXT"):
            texts.append(e.dxf.text if t == "TEXT" else e.text)
    pts = [p for l in lines for p in l] + [p for pl in polys for p in pl] + [(c["cx"] - c["diameter"] / 2, c["cy"] - c["diameter"] / 2) for c in circles] + [(c["cx"] + c["diameter"] / 2, c["cy"] + c["diameter"] / 2) for c in circles]
    extents = None
    if pts:
        xs, ys = zip(*pts); extents = [min(xs), min(ys), max(xs), max(ys)]
    return {"units": units, "entity_counts": counts, "circles": circles, "dimensions": dims, "texts": texts,
            "lines": lines, "arcs": arcs, "polylines": polys, "extents": extents}


def render_dxf(data, out_png: Path, size=1400):
    ext = data["extents"]
    if not ext:
        raise IngestError("DXF contains no drawable geometry")
    x0, y0, x1, y1 = ext
    w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    pad = 60; s = (size - 2 * pad) / max(w, h)
    W, H = int(w * s + 2 * pad), int(h * s + 2 * pad)
    img = np.full((H, W, 3), 255, np.uint8)
    P = lambda x, y: (int(pad + (x - x0) * s), int(H - pad - (y - y0) * s))
    for a, b in data["lines"]:
        cv2.line(img, P(*a), P(*b), (0, 0, 0), 2, cv2.LINE_AA)
    for pl in data["polylines"]:
        for a, b in zip(pl, pl[1:]):
            cv2.line(img, P(*a), P(*b), (0, 0, 0), 2, cv2.LINE_AA)
    for c in data["circles"]:
        cv2.circle(img, P(c["cx"], c["cy"]), int(c["diameter"] / 2 * s), (0, 0, 0), 2, cv2.LINE_AA)
    for cx, cy, r, sa, ea in data["arcs"]:
        cv2.ellipse(img, P(cx, cy), (int(r * s), int(r * s)), 0, -ea, -sa, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_png), img)
    return out_png
