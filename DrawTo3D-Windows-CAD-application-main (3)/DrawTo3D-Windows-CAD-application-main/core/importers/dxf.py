"""DXF importer (ezdxf), with DWG support through the ODA File Converter if installed.

Model-space coordinates are converted to millimetres using ``$INSUNITS`` and
flipped to the y-down sheet convention. DIMENSION entities are kept as
``SourceDimension`` records (stored measurement + text override): per the spec,
their stored values are preferred over anything re-measured.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import ezdxf
from ezdxf.entities import DXFGraphic

from core.models.drawing import (
    DrawingDocument,
    Page,
    Segment,
    SegmentKind,
    SourceDimension,
    SourceKind,
    TextSpan,
)

log = logging.getLogger(__name__)

# $INSUNITS code -> millimetres per unit
INSUNITS_TO_MM = {1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0, 8: 25.4e-6, 9: 25.4e-3, 13: 1e-3, 14: 0.1}
ARC_STEP_DEG = 5.0
MARGIN_MM = 5.0
MAX_INSERT_DEPTH = 8


class DwgConverterMissing(RuntimeError):
    pass


def find_oda_converter() -> str | None:
    exe = shutil.which("ODAFileConverter")
    if exe:
        return exe
    for root in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", "")):
        if not root:
            continue
        hits = sorted(glob.glob(os.path.join(root, "ODA", "ODAFileConverter*", "ODAFileConverter.exe")))
        if hits:
            return hits[-1]
    return None


def convert_dwg_to_dxf(path: Path) -> Path:
    exe = find_oda_converter()
    if not exe:
        raise DwgConverterMissing(
            "DWG files need the free ODA File Converter, which was not found. "
            "Install it, or export the drawing as DXF from your CAD system."
        )
    out_dir = Path(tempfile.mkdtemp(prefix="drawto3d_dwg_"))
    # Arguments: in_dir out_dir version type recurse audit filter
    subprocess.run(
        [exe, str(path.parent), str(out_dir), "ACAD2018", "DXF", "0", "1", path.name],
        check=True,
        timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    result = out_dir / (path.stem + ".dxf")
    if not result.exists():
        raise RuntimeError(f"ODA File Converter produced no output for {path.name}")
    return result


def _arc_points(cx, cy, r, a0, a1) -> list[tuple[float, float]]:
    if a1 <= a0:
        a1 += 360.0
    n = max(2, int(math.ceil((a1 - a0) / ARC_STEP_DEG)))
    return [
        (cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n)))
        for i in range(n + 1)
    ]


def _is_dashed(e: DXFGraphic) -> bool:
    lt = (e.dxf.get("linetype", "BYLAYER") or "BYLAYER").upper()
    if lt == "BYLAYER" and e.doc is not None:
        layer = e.doc.layers.get(e.dxf.get("layer", "0"))
        if layer is not None:
            lt = (layer.dxf.get("linetype", "CONTINUOUS") or "CONTINUOUS").upper()
    return lt not in ("BYLAYER", "BYBLOCK", "CONTINUOUS")


class _Collector:
    def __init__(self) -> None:
        self.segments: list[Segment] = []
        self.texts: list[TextSpan] = []  # model coordinates until finalised
        self.dims: list[SourceDimension] = []
        self.skipped: dict[str, int] = {}

    def add(self, e: DXFGraphic, depth: int = 0) -> None:
        t = e.dxftype()
        layer = e.dxf.get("layer", None)
        try:
            if t == "LINE":
                s, en = e.dxf.start, e.dxf.end
                self.segments.append(
                    Segment(kind=SegmentKind.LINE, points=[(s.x, s.y), (en.x, en.y)], dashed=_is_dashed(e), layer=layer)
                )
            elif t in ("ARC", "CIRCLE"):
                c, r = e.dxf.center, e.dxf.radius
                a0, a1 = (e.dxf.start_angle, e.dxf.end_angle) if t == "ARC" else (0.0, 360.0)
                self.segments.append(
                    Segment(
                        kind=SegmentKind.ARC if t == "ARC" else SegmentKind.CIRCLE,
                        points=_arc_points(c.x, c.y, r, a0, a1),
                        center=(c.x, c.y),
                        radius=r,
                        start_angle=a0,
                        end_angle=a1,
                        dashed=_is_dashed(e),
                        layer=layer,
                    )
                )
            elif t in ("LWPOLYLINE", "POLYLINE"):
                for sub in e.virtual_entities():
                    self.add(sub, depth)
            elif t in ("SPLINE", "ELLIPSE"):
                pts = [(v.x, v.y) for v in e.flattening(0.01)]
                self.segments.append(Segment(kind=SegmentKind.POLYLINE, points=pts, dashed=_is_dashed(e), layer=layer))
            elif t == "TEXT":
                h, v = e.dxf.get("halign", 0), e.dxf.get("valign", 0)
                anchor = e.dxf.align_point if (h or v) and e.dxf.hasattr("align_point") and h not in (3, 5) else e.dxf.insert
                fx = {1: 0.5, 2: 1.0, 4: 0.5}.get(h, 0.0)
                fy = 0.5 if h == 4 else {2: 0.5, 3: 1.0}.get(v, 0.0)
                self._text(e.dxf.text, anchor, e.dxf.get("height", 2.5), e.dxf.get("rotation", 0.0), fx, fy)
            elif t == "MTEXT":
                ap = e.dxf.get("attachment_point", 1)
                fx = ((ap - 1) % 3) / 2.0
                fy = {0: 1.0, 1: 0.5, 2: 0.0}[(ap - 1) // 3]
                self._text(e.plain_text(), e.dxf.insert, e.dxf.get("char_height", 2.5), e.dxf.get("rotation", 0.0), fx, fy)
            elif t == "DIMENSION":
                try:
                    meas = float(e.get_measurement()) if e.dimtype in (0, 1, 3, 4) else None
                except Exception:  # angular measurements return vectors etc.
                    meas = None
                tp = e.dxf.get("text_midpoint", None)
                self.dims.append(
                    SourceDimension(
                        measurement=meas,
                        text_override=e.dxf.get("text", ""),
                        dim_type=str(e.dimtype),
                        position=(tp.x, tp.y) if tp is not None else None,
                        layer=layer,
                    )
                )
                # Render the dimension's block (arrows, lines and its text).
                if depth < MAX_INSERT_DEPTH:
                    for sub in e.virtual_entities():
                        self.add(sub, depth + 1)
            elif t == "INSERT":
                if depth < MAX_INSERT_DEPTH:
                    for sub in e.virtual_entities():
                        self.add(sub, depth + 1)
                for attrib in e.attribs:
                    self._text(attrib.dxf.text, attrib.dxf.insert, attrib.dxf.get("height", 2.5), attrib.dxf.get("rotation", 0.0))
            elif t == "POINT" and depth > 0:
                pass  # dimension definition points: not geometry
            else:
                self.skipped[t] = self.skipped.get(t, 0) + 1
        except Exception as exc:  # never let one bad entity kill the import
            log.warning("Skipped %s entity: %s", t, exc)
            self.skipped[t] = self.skipped.get(t, 0) + 1

    def _text(self, text: str, insert, height: float, rotation: float, fx: float = 0.0, fy: float = 0.0) -> None:
        """Add a text. ``insert`` is the anchor point; (fx, fy) is where that anchor sits in
        the text box as fractions (0, 0 = bottom-left baseline, 0.5, 0.5 = centre, 1, 1 = top-right).
        """
        text = " ".join(text.split())
        if not text:
            return
        w = 0.6 * height * len(text)  # estimate: DXF stores no text extents
        a = math.radians(rotation)
        ca, sa = math.cos(a), math.sin(a)

        def world(lx: float, ly: float) -> tuple[float, float]:  # local text frame -> model space
            lx -= fx * w
            ly -= fy * height
            return (insert.x + lx * ca - ly * sa, insert.y + lx * sa + ly * ca)

        corners = [world(0, 0), world(w, 0), world(w, height), world(0, height)]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        self.texts.append(
            TextSpan(
                text=text,
                bbox=(min(xs), min(ys), max(xs), max(ys)),  # model space, y up
                origin=world(0, 0),
                angle=rotation,
                size=height,
            )
        )


def import_dxf(path: str | Path, progress=None, cancelled=None) -> DrawingDocument:
    path = Path(path)
    warnings: list[str] = []
    if path.suffix.lower() == ".dwg":
        path_dxf = convert_dwg_to_dxf(path)
        warnings.append("Converted from DWG using the ODA File Converter.")
    else:
        path_dxf = path
    doc = ezdxf.readfile(path_dxf)
    insunits = int(doc.header.get("$INSUNITS", 0))
    to_mm = INSUNITS_TO_MM.get(insunits)
    if to_mm is None:
        to_mm = 1.0
        warnings.append(f"DXF units not set ($INSUNITS={insunits}); assuming millimetres. Please confirm.")

    col = _Collector()
    entities = list(doc.modelspace())
    for i, e in enumerate(entities):
        if cancelled and cancelled():
            from core.importers.pdf_vector import ImportCancelled

            raise ImportCancelled()
        col.add(e)
        if progress and i % 200 == 0:
            progress(int(90 * i / max(1, len(entities))))
    if col.skipped:
        warnings.append("Ignored entities: " + ", ".join(f"{k}×{v}" for k, v in sorted(col.skipped.items())))

    xs = [p[0] for s in col.segments for p in s.points] + [t.bbox[0] for t in col.texts] + [t.bbox[2] for t in col.texts]
    ys = [p[1] for s in col.segments for p in s.points] + [t.bbox[1] for t in col.texts] + [t.bbox[3] for t in col.texts]
    if not xs:
        raise ValueError("The DXF model space contains no drawable entities.")
    minx, maxy = min(xs), max(ys)
    width = (max(xs) - minx) * to_mm + 2 * MARGIN_MM
    height = (maxy - min(ys)) * to_mm + 2 * MARGIN_MM

    def tx(x: float, y: float) -> tuple[float, float]:
        return ((x - minx) * to_mm + MARGIN_MM, (maxy - y) * to_mm + MARGIN_MM)

    segments = []
    for s in col.segments:
        upd = {"points": [tx(*p) for p in s.points]}
        if s.center is not None:
            upd["center"] = tx(*s.center)
            upd["radius"] = s.radius * to_mm
        segments.append(s.model_copy(update=upd))
    texts = []
    for t in col.texts:
        x0, y0 = tx(t.bbox[0], t.bbox[3])
        x1, y1 = tx(t.bbox[2], t.bbox[1])
        texts.append(t.model_copy(update={"bbox": (x0, y0, x1, y1), "origin": tx(*t.origin), "size": t.size * to_mm}))
    dims = []
    for d in col.dims:
        upd = {"position": tx(*d.position) if d.position else None}
        if d.measurement is not None and d.dim_type in ("0", "1", "3", "4"):
            upd["measurement"] = d.measurement * to_mm
        dims.append(d.model_copy(update=upd))

    page = Page(index=0, width_mm=width, height_mm=height, segments=segments, texts=texts, source_dimensions=dims)
    log.info("DXF: %d segments, %d texts, %d dimensions (units ×%g mm)", len(segments), len(texts), len(dims), to_mm)
    if progress:
        progress(100)
    return DrawingDocument(source_path=str(path), source_kind=SourceKind.DXF, pages=[page], import_warnings=warnings)
