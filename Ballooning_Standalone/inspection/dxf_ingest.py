"""Vector DXF/DWG ingestion for the inspection pipeline."""

from __future__ import annotations

import math
import re
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.modules.drawing_to_3d.ingest import INSUNITS, IngestError, dwg_to_dxf

_MTEXT_CTRL_RE = re.compile(r"\\[A-Za-z][^;]*;")
_STACK_RE = re.compile(r"\\S([^;^]*)\^([^;]*);")


def clean_dxf_text(raw: str) -> str:
    """Strip AutoCAD MTEXT formatting codes and normalize DXF glyphs."""
    if not raw:
        return ""
    s = str(raw)
    s = s.replace("%%c", "Ø").replace("%%C", "Ø")
    s = s.replace("%%p", "±").replace("%%P", "±")
    s = s.replace("%%d", "°").replace("%%D", "°")
    s = s.replace("\\P", " ").replace("\\~", " ")
    s = _STACK_RE.sub(lambda m: f"{m.group(1).strip()}/{m.group(2).strip()}", s)
    s = _MTEXT_CTRL_RE.sub("", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _fmt_num(val: float) -> str:
    rounded = round(float(val), 4)
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:g}"


def _sample_arc_points(
    cx: float,
    cy: float,
    r: float,
    start_deg: float,
    end_deg: float,
    steps: int = 36,
) -> list[tuple[float, float]]:
    sweep = (float(end_deg) - float(start_deg)) % 360.0
    if sweep <= 1e-6:
        sweep = 360.0
    n = max(8, int(round(steps * sweep / 360.0)))
    pts: list[tuple[float, float]] = []
    for i in range(n + 1):
        ang = math.radians(float(start_deg) + sweep * (i / n))
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _is_layer_visible(doc: Any, entity: Any) -> bool:
    try:
        layer_name = getattr(entity.dxf, "layer", None)
        if not layer_name or not hasattr(doc, "layers"):
            return True
        layer = doc.layers.get(layer_name)
        if hasattr(layer, "is_on") and not layer.is_on():
            return False
        if hasattr(layer, "is_frozen") and layer.is_frozen():
            return False
    except Exception:
        return True
    return True


def _collect_dxf_entities(
    doc: Any,
    entities: Any,
    polylines: list[tuple[list[tuple[float, float]], bool]],
    circles: list[tuple[float, float, float]],
    texts: list[tuple[str, tuple[float, float]]],
    depth: int = 0,
) -> None:
    if depth > 4:
        return
    for e in entities:
        if not _is_layer_visible(doc, e):
            continue
        etype = e.dxftype()
        if etype == "INSERT":
            try:
                _collect_dxf_entities(
                    doc,
                    e.virtual_entities(),
                    polylines,
                    circles,
                    texts,
                    depth=depth + 1,
                )
            except Exception:
                continue
        elif etype == "LINE":
            s = e.dxf.start
            t = e.dxf.end
            polylines.append(([(float(s.x), float(s.y)), (float(t.x), float(t.y))], False))
        elif etype == "LWPOLYLINE":
            if getattr(e, "has_arc", False) and hasattr(e, "flattening"):
                pts = [(float(p[0]), float(p[1])) for p in e.flattening(distance=0.25)]
            else:
                pts = [(float(p[0]), float(p[1])) for p in e.get_points("xy")]
            if len(pts) >= 2:
                polylines.append((pts, bool(e.closed)))
        elif etype == "POLYLINE":
            try:
                pts = [(float(p[0]), float(p[1])) for p in e.points()]
            except Exception:
                pts = []
            if len(pts) >= 2:
                polylines.append((pts, bool(getattr(e, "is_closed", False))))
        elif etype == "CIRCLE":
            c = e.dxf.center
            r = float(e.dxf.radius)
            if r > 0:
                circles.append((float(c.x), float(c.y), r))
        elif etype == "ARC":
            c = e.dxf.center
            r = float(e.dxf.radius)
            if r > 0:
                pts = _sample_arc_points(
                    float(c.x),
                    float(c.y),
                    r,
                    float(e.dxf.start_angle),
                    float(e.dxf.end_angle),
                )
                polylines.append((pts, False))
        elif etype in ("SPLINE", "ELLIPSE"):
            try:
                pts = [(float(p[0]), float(p[1])) for p in e.flattening(distance=0.5)]
                if len(pts) >= 2:
                    polylines.append((pts, bool(getattr(e, "closed", False))))
            except Exception:
                pass
        elif etype == "TEXT":
            txt = clean_dxf_text(getattr(e.dxf, "text", ""))
            ins = getattr(e.dxf, "insert", None)
            if txt and ins is not None:
                texts.append((txt, (float(ins.x), float(ins.y))))
        elif etype == "MTEXT":
            raw = e.plain_text() if hasattr(e, "plain_text") else getattr(e, "text", "")
            txt = clean_dxf_text(raw)
            ins = getattr(e.dxf, "insert", None)
            if txt and ins is not None:
                texts.append((txt, (float(ins.x), float(ins.y))))
        elif etype == "DIMENSION":
            raw = str(getattr(e.dxf, "text", "") or "").strip()
            meas = getattr(e.dxf, "actual_measurement", None)
            dimtype = int(getattr(e.dxf, "dimtype", 0) or 0) & 0x0F
            meas_txt = _fmt_num(float(meas)) if meas is not None else ""
            if raw == "" or raw == "<>":
                txt = meas_txt
            elif "<>" in raw and meas_txt:
                txt = clean_dxf_text(raw.replace("<>", meas_txt))
            else:
                txt = clean_dxf_text(raw)
            if txt:
                if dimtype == 3 and not any(ch in txt for ch in ("Ø", "ø", "⌀", "DIA")):
                    txt = f"Ø{txt}"
                elif dimtype == 4 and not txt.upper().startswith("R"):
                    txt = f"R{txt}"
                pos = getattr(e.dxf, "text_midpoint", None) or getattr(e.dxf, "defpoint", None)
                px = (float(pos.x), float(pos.y)) if pos is not None else (0.0, 0.0)
                texts.append((txt, px))


def _resolve_dxf_source(path: Path, tmp_dir: Path) -> Path:
    """Return a readable DXF path for either a .dxf or .dwg input."""
    ext = path.suffix.lower()
    if ext == ".dxf":
        return path
    if ext == ".dwg":
        sibling_dxf = path.with_suffix(".dxf")
        if sibling_dxf.exists() and sibling_dxf.is_file():
            return sibling_dxf
        return dwg_to_dxf(path, tmp_dir)
    raise IngestError(f"Unsupported CAD format: {ext}")


def _token_has_number(tokens_text: list[str], value: float) -> bool:
    tol = max(0.25, 0.02 * abs(value))
    for txt in tokens_text:
        for m in re.finditer(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?", txt):
            try:
                num = float(m.group(0))
            except ValueError:
                continue
            if abs(num - value) <= tol:
                return True
    return False


def ingest_dxf_or_dwg(
    file_path: str | Path,
    max_pages: int | None = None,
) -> list[Any]:
    """Ingest a vector DXF (or DWG via converter) into IngestPageResult(s)."""
    import ezdxf
    from inspection.ingest import IngestPageResult, Token

    _ = max_pages
    t0 = time.perf_counter()
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Drawing file not found: {path}")

    polylines: list[tuple[list[tuple[float, float]], bool]] = []
    circles: list[tuple[float, float, float]] = []
    texts: list[tuple[str, tuple[float, float]]] = []
    unit_label = "unspecified"

    with tempfile.TemporaryDirectory() as tmp:
        dxf_path = _resolve_dxf_source(path, Path(tmp))
        try:
            doc = ezdxf.readfile(str(dxf_path))
        except Exception as exc:
            raise IngestError(f"Failed to read DXF file '{path.name}': {exc}") from exc

        insunits = int(doc.header.get("$INSUNITS", 0) or 0)
        unit_label = INSUNITS.get(insunits, "unspecified")
        _collect_dxf_entities(doc, doc.modelspace(), polylines, circles, texts)

    if not polylines and not circles:
        raise IngestError(f"No drawable 2D CAD geometry found in '{path.name}'.")

    xs: list[float] = []
    ys: list[float] = []
    for pts, _ in polylines:
        for x, y in pts:
            xs.append(x)
            ys.append(y)
    for cx, cy, r in circles:
        xs.extend([cx - r, cx + r])
        ys.extend([cy - r, cy + r])

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)

    width, height = 1600, 1100
    pad_l, pad_r, pad_t, pad_b = 240, 320, 180, 240
    avail_w = width - pad_l - pad_r
    avail_h = height - pad_t - pad_b
    scale = min(avail_w / span_x, avail_h / span_y)

    drawn_w = span_x * scale
    drawn_h = span_y * scale
    ox = pad_l + (avail_w - drawn_w) * 0.5
    oy = pad_t + (avail_h - drawn_h) * 0.5

    def to_px(x: float, y: float) -> tuple[int, int]:
        px = int(round(ox + (x - min_x) * scale))
        py = int(round(oy + (max_y - y) * scale))
        return px, py

    gray = np.full((height, width), 255, dtype=np.uint8)
    for pts, closed in polylines:
        if len(pts) < 2:
            continue
        px_pts = np.array([to_px(x, y) for x, y in pts], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(gray, [px_pts], isClosed=bool(closed), color=0, thickness=2, lineType=cv2.LINE_8)
    for cx, cy, r in circles:
        c_px = to_px(cx, cy)
        r_px = max(2, int(round(r * scale)))
        cv2.circle(gray, c_px, r_px, 0, thickness=2, lineType=cv2.LINE_8)

    geom_left = int(round(ox))
    geom_top = int(round(oy))
    geom_right = int(round(ox + drawn_w))
    geom_bottom = int(round(oy + drawn_h))

    tokens: list[dict[str, Any]] = []
    existing_texts: list[str] = []
    for txt, (tx, ty) in texts:
        px, py = to_px(tx, ty)
        bw = max(36, min(240, len(txt) * 14 + 12))
        bh = 26
        bx = max(20, min(width - bw - 16, px))
        by = max(20, min(height - bh - 14, py))
        tokens.append(
            asdict(
                Token(
                    text=txt,
                    bbox=[bx, by, bw, bh],
                    confidence=1.0,
                    source="dxf",
                    page=1,
                )
            )
        )
        existing_texts.append(txt)

    # Detect whether outer boundary is purely a circle matching the full span.
    max_circle_d = max((2.0 * r for _, _, r in circles), default=0.0)
    is_outer_circle_only = (
        not polylines
        and len(circles) >= 1
        and abs(span_x - span_y) <= max(0.05, 0.01 * span_x)
        and abs(max_circle_d - span_x) <= max(0.05, 0.01 * span_x)
    )

    if not is_outer_circle_only:
        if span_x > 1e-3 and not _token_has_number(existing_texts, span_x):
            sx_txt = _fmt_num(span_x)
            tokens.append(
                asdict(
                    Token(
                        text=sx_txt,
                        bbox=[
                            max(20, (geom_left + geom_right) // 2 - 36),
                            min(height - 90, geom_bottom + 42),
                            max(44, len(sx_txt) * 16 + 14),
                            26,
                        ],
                        confidence=1.0,
                        source="dxf",
                        page=1,
                    )
                )
            )
        if span_y > 1e-3 and not _token_has_number(existing_texts, span_y):
            sy_txt = _fmt_num(span_y)
            tokens.append(
                asdict(
                    Token(
                        text=sy_txt,
                        bbox=[
                            min(width - 140, geom_right + 36),
                            max(30, (geom_top + geom_bottom) // 2 - 13),
                            max(44, len(sy_txt) * 16 + 14),
                            26,
                        ],
                        confidence=1.0,
                        source="dxf",
                        page=1,
                    )
                )
            )

    # Group circles by diameter and emit hole/outer circle tokens if not already annotated.
    diam_groups: dict[float, list[tuple[float, float]]] = {}
    for cx, cy, r in circles:
        d_key = round(2.0 * r, 3)
        diam_groups.setdefault(d_key, []).append((cx, cy))

    callout_y = max(40, geom_top + 10)
    for d_val in sorted(diam_groups.keys(), reverse=True):
        if _token_has_number(existing_texts, d_val):
            continue
        pts = diam_groups[d_val]
        qty = len(pts)
        label = f"{qty}x Ø{_fmt_num(d_val)}" if qty > 1 else f"Ø{_fmt_num(d_val)}"
        tokens.append(
            asdict(
                Token(
                    text=label,
                    bbox=[
                        min(width - 240, geom_right + 36),
                        min(height - 100, callout_y),
                        max(60, len(label) * 15 + 16),
                        26,
                    ],
                    confidence=1.0,
                    source="dxf",
                    page=1,
                )
            )
        )
        callout_y += 52

    has_unit_text = any(
        re.search(r"\b(mm|millimeters?|inches|inch|cm|units)\b", t, re.IGNORECASE)
        for t in existing_texts
    )
    if unit_label in ("mm", "in", "cm", "m") and not has_unit_text:
        unit_txt = f"UNITS: {unit_label}"
        tokens.append(
            asdict(
                Token(
                    text=unit_txt,
                    bbox=[width - 230, height - 56, 170, 26],
                    confidence=1.0,
                    source="dxf",
                    page=1,
                )
            )
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return [
        IngestPageResult(
            page=1,
            width=width,
            height=height,
            dpi=150,
            has_text_layer=True,
            deskew_angle=0.0,
            ocr_engine="ezdxf",
            tokens=tokens,
            callouts=[],
            gray_image=gray,
            ocr_timings={"dxf_parse": elapsed_ms},
            page_kind="VECTOR",
            embedded_images=[],
            embedded_image_coverage=0.0,
            ocr_image_callout_count=0,
        )
    ]
