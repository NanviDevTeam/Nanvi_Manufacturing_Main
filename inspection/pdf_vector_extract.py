"""Exact vector PDF text, rotation, CAD symbol-font, and drawn-symbol extractor.

Inspired by DrawTo3D's ``core/importers/pdf_vector.py`` & ``core/analysis/dim_parse.py``:
- Reads ``page.get_text("rawdict")`` with ``page.rotation_matrix`` so every token
  keeps its exact position, origin, rotation angle, font size, and font name.
- Decodes CAD symbol-font encodings (``\\x01#`` -> ``±``, ``(?<=\\d)$`` -> ``°``,
  ``[\\x00-\\x08]`` shift codes, ``⌀/ø/Φ/φ`` -> ``Ø``, trailing ``(4X)`` -> ``4X``).
- Extracts all vector paths (lines, rectangles, quads, cubic beziers) with
  stroke widths & dash flags.
- Recovers vector-drawn ``Ø`` (circle+slash), ``±`` (plus over minus), ``°``
  (degree circle), ``[basic]`` framing boxes, surface-finish checkmarks, and
  rounded balloons directly from ``page.get_drawings()`` using vectorized NumPy
  bounding-box queries — zero slow OCR needed on vector PDFs.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np

PT_TO_MM = 25.4 / 72.0
_BEZIER_SAMPLES = 10


def decode_cad_symbol_text(text: str) -> str:
    """Decode common CAD/Pro-E/AutoCAD symbol-font artifacts cleanly."""
    if not text:
        return ""
    t = text.replace("\x01#", "±")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", t)
    t = t.replace("⌀", "Ø").replace("ø", "Ø").replace("Φ", "Ø").replace("φ", "Ø").replace("∅", "Ø")
    t = t.replace("−", "-").replace("–", "-")
    t = re.sub(r"(?<=\d)\s*\$", "°", t)
    t = re.sub(r"(?<=\d)\s*DEG\b", "°", t, flags=re.IGNORECASE)
    t = re.sub(r"°\s*[$°]+", "°", t)
    # CAD backtick depth glyph (e.g. "M6 ` 12" -> "M6 ↧ 12")
    t = re.sub(r"(?<=[A-Za-z0-9Ø])\s*`\s*(?=\d|\.\d)", " ↧ ", t)
    t = re.sub(r"^([^()]*\d[^()]*?)\s*\((\d+)\s*[xX×]\)$", r"\2X \1", t.strip())
    return t


def _sample_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    n: int = _BEZIER_SAMPLES,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(n + 1):
        t = i / n
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _extract_vector_paths_pt(page: Any, mat: Any) -> list[dict[str, Any]]:
    """Extract normalized vector segments in rotated PDF point space."""
    a, b, c, d, e, f = float(mat.a), float(mat.b), float(mat.c), float(mat.d), float(mat.e), float(mat.f)

    def tp(p: Any) -> tuple[float, float]:
        x, y = float(p[0]), float(p[1])
        return (x * a + y * c + e, x * b + y * d + f)

    paths_out: list[dict[str, Any]] = []
    for path in page.get_drawings() or []:
        width = float(path.get("width") or 0.0)
        dashes = str(path.get("dashes") or "").strip()
        dashed = bool(dashes) and not dashes.startswith("[]")
        run: list[tuple[float, float]] = []

        def flush_run() -> None:
            if len(run) >= 2:
                xs = [p[0] for p in run]
                ys = [p[1] for p in run]
                paths_out.append({
                    "kind": "line" if len(run) == 2 else "polyline",
                    "points": list(run),
                    "bbox": (min(xs), min(ys), max(xs), max(ys)),
                    "width": width,
                    "dashed": dashed,
                })
            run.clear()

        for item in path.get("items") or []:
            op = item[0]
            if op != "l":
                flush_run()
            if op == "l":
                p1, p2 = tp(item[1]), tp(item[2])
                if run and math.hypot(run[-1][0] - p1[0], run[-1][1] - p1[1]) > 1e-6:
                    flush_run()
                if not run:
                    run.append(p1)
                run.append(p2)
            elif op == "c":
                pts = _sample_bezier(tp(item[1]), tp(item[2]), tp(item[3]), tp(item[4]))
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                paths_out.append({
                    "kind": "bezier",
                    "points": pts,
                    "bbox": (min(xs), min(ys), max(xs), max(ys)),
                    "width": width,
                    "dashed": dashed,
                })
            elif op == "re":
                r = item[1]
                corners = [tp(r.tl), tp(r.tr), tp(r.br), tp(r.bl), tp(r.tl)]
                xs = [p[0] for p in corners]
                ys = [p[1] for p in corners]
                paths_out.append({
                    "kind": "polyline",
                    "points": corners,
                    "bbox": (min(xs), min(ys), max(xs), max(ys)),
                    "width": width,
                    "dashed": dashed,
                })
            elif op == "qu":
                q = item[1]
                corners = [tp(q.ul), tp(q.ur), tp(q.lr), tp(q.ll), tp(q.ul)]
                xs = [p[0] for p in corners]
                ys = [p[1] for p in corners]
                paths_out.append({
                    "kind": "polyline",
                    "points": corners,
                    "bbox": (min(xs), min(ys), max(xs), max(ys)),
                    "width": width,
                    "dashed": dashed,
                })
        flush_run()
    return paths_out


class _VectorSymbolDetector:
    """Fast vectorized NumPy spatial lookup for drawn CAD symbols around text boxes."""

    def __init__(self, paths: Sequence[dict[str, Any]]) -> None:
        self.paths = list(paths)
        if self.paths:
            self.boxes = np.asarray([p["bbox"] for p in self.paths], dtype=np.float64)
        else:
            self.boxes = np.zeros((0, 4), dtype=np.float64)

    def _query_inside(self, x0: float, y0: float, x1: float, y1: float) -> list[dict[str, Any]]:
        if len(self.boxes) == 0:
            return []
        b = self.boxes
        mask = (b[:, 0] >= x0) & (b[:, 1] >= y0) & (b[:, 2] <= x1) & (b[:, 3] <= y1)
        return [self.paths[int(i)] for i in np.flatnonzero(mask)]

    def _query_overlap(self, x0: float, y0: float, x1: float, y1: float) -> list[dict[str, Any]]:
        if len(self.boxes) == 0:
            return []
        b = self.boxes
        mask = (b[:, 2] >= x0) & (b[:, 0] <= x1) & (b[:, 3] >= y0) & (b[:, 1] <= y1)
        return [self.paths[int(i)] for i in np.flatnonzero(mask)]

    @staticmethod
    def _is_closed_loop(seg: dict[str, Any], tol: float = 0.3) -> bool:
        pts = seg["points"]
        return len(pts) > 4 and abs(pts[0][0] - pts[-1][0]) < tol and abs(pts[0][1] - pts[-1][1]) < tol

    def has_vector_diameter(self, bb: tuple[float, float, float, float], size: float) -> bool:
        """Detect Ø drawn as a small closed circle + DIAGONAL slash crossing the circle (never pill endcaps!)."""
        s = max(size, 2.0)
        # Never mistake a balloon pill's rounded endcaps or vertical divider for a Ø symbol!
        if self.is_balloon(bb, s):
            return False
        loops: list[tuple[float, float, float, float]] = []
        slashes: list[tuple[float, float, float, float]] = []
        arc_xs: list[float] = []
        arc_ys: list[float] = []
        for seg in self._query_inside(bb[0] - 1.7 * s, bb[1] - 0.35 * s, bb[0] + 0.35 * s, bb[3] + 0.35 * s):
            x0, y0, x1, y1 = seg["bbox"]
            w, h = x1 - x0, y1 - y0
            if self._is_closed_loop(seg) and 0.35 * s < w < 1.25 * s and 0.35 * s < h < 1.25 * s:
                # Reject stadium/pill rectangles that are much wider than tall
                if 0.65 <= (w / max(1e-6, h)) <= 1.45:
                    loops.append((x0, y0, x1, y1))
            elif seg["kind"] == "bezier":
                if 0.35 * s < w < 1.25 * s and 0.35 * s < h < 1.25 * s and 0.65 <= (w / max(1e-6, h)) <= 1.45:
                    loops.append((x0, y0, x1, y1))
                elif w < 1.25 * s and h < 1.25 * s:
                    arc_xs.extend((x0, x1))
                    arc_ys.extend((y0, y1))
            if seg["kind"] in ("line", "polyline"):
                pts = seg["points"]
                for k in range(len(pts) - 1):
                    dx = pts[k + 1][0] - pts[k][0]
                    dy = pts[k + 1][1] - pts[k][1]
                    sw, sh = abs(dx), abs(dy)
                    # Require a true diagonal slash (approx 20°..72° from horizontal), NOT a vertical pill bar!
                    if sw > 0.25 * s and sh > 0.45 * s and 0.32 <= (sh / max(1e-6, sw)) <= 3.5:
                        slashes.append((min(pts[k][0], pts[k + 1][0]), min(pts[k][1], pts[k + 1][1]), max(pts[k][0], pts[k + 1][0]), max(pts[k][1], pts[k + 1][1])))
        if not loops and arc_xs:
            ax0, ax1 = min(arc_xs), max(arc_xs)
            ay0, ay1 = min(arc_ys), max(arc_ys)
            aw, ah = ax1 - ax0, ay1 - ay0
            if 0.35 * s < aw < 1.25 * s and 0.35 * s < ah < 1.25 * s and 0.65 <= (aw / max(1e-6, ah)) <= 1.45:
                loops.append((ax0, ay0, ax1, ay1))
        # Verify the diagonal slash actually crosses near the center of the circle!
        for lx0, ly0, lx1, ly1 in loops:
            lcx, lcy = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
            lrx, lry = 0.65 * (lx1 - lx0), 0.65 * (ly1 - ly0)
            for sx0, sy0, sx1, sy1 in slashes:
                scx, scy = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
                if abs(scx - lcx) <= lrx and abs(scy - lcy) <= lry:
                    return True
        return False

    def has_vector_degree(self, bb: tuple[float, float, float, float], size: float) -> bool:
        """Detect ° drawn as a small circle at top-right of a number (never a balloon pill endcap!)."""
        s = max(size, 2.0)
        if self.is_balloon(bb, s):
            return False
        for seg in self._query_inside(bb[2] - 0.1 * s, bb[1] - 0.45 * s, bb[2] + 0.95 * s, bb[1] + 0.65 * s):
            x0, y0, x1, y1 = seg["bbox"]
            w, h = x1 - x0, y1 - y0
            if (self._is_closed_loop(seg) or seg["kind"] == "bezier") and 0.10 * s < w < 0.60 * s and 0.10 * s < h < 0.60 * s:
                if 0.60 <= (w / max(1e-6, h)) <= 1.65:
                    return True
        return False

    @staticmethod
    def _iter_subsegments(seg: dict[str, Any]):
        """Yield consecutive 2-point straight segments from a `line` or `polyline` path."""
        if seg["kind"] not in ("line", "polyline"):
            return
        pts = seg["points"]
        for k in range(len(pts) - 1):
            p0, p1 = pts[k], pts[k + 1]
            yield (p0, p1, min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))

    def has_vector_pm_between(
        self,
        left_bb: tuple[float, float, float, float],
        right_bb: tuple[float, float, float, float],
        size: float,
    ) -> bool:
        """Detect ± drawn as vertical bar + two horizontal bars between two adjacent numeric tokens."""
        s = max(size, 2.0)
        x0, x1 = left_bb[2] - 0.5 * s, right_bb[0] + 0.5 * s
        y0, y1 = min(left_bb[1], right_bb[1]) - 0.25 * s, max(left_bb[3], right_bb[3]) + 0.25 * s
        ups: list[float] = []
        bars: list[tuple[float, float, float]] = []
        for seg in self._query_overlap(x0 - s, y0, x1 + s, y1):
            for _, _, sx0, sy0, sx1, sy1 in self._iter_subsegments(seg):
                w, h = sx1 - sx0, sy1 - sy0
                if w < 0.25 and 0.3 * s < h < 1.15 * s and x0 <= sx0 <= x1:
                    ups.append(sx0)
                elif h < 0.25 and 0.2 * s < w < 1.15 * s and sy0 >= y0 and sy1 <= y1:
                    bars.append((sx0, sx1, sy0))
        for ux in ups:
            ys = {round(by, 0) for bx0, bx1, by in bars if bx0 - 0.25 <= ux <= bx1 + 0.25}
            if len(ys) >= 2:
                return True
        return False

    def has_basic_box(self, bb: tuple[float, float, float, float], size: float) -> bool:
        """Detect basic/theoretically-exact dimension framed tightly by a rectangle."""
        s = max(size, 2.0)
        pad = 0.85 * s
        bw = bb[2] - bb[0]
        bh = bb[3] - bb[1]
        hs = vs = 0
        for seg in self._query_inside(bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad):
            sx0, sy0, sx1, sy1 = seg["bbox"]
            w, h = sx1 - sx0, sy1 - sy0
            if seg["kind"] == "polyline" and self._is_closed_loop(seg) and len(seg["points"]) == 5:
                if w >= 0.9 * bw and h >= 0.9 * bh:
                    return True
            for _, _, ax0, ay0, ax1, ay1 in self._iter_subsegments(seg):
                sw, sh = ax1 - ax0, ay1 - ay0
                if sh < 0.25 and sw > 0.9 * bw:
                    hs += 1
                if sw < 0.25 and sh > 0.9 * bh:
                    vs += 1
        return hs >= 2 and vs >= 2

    def is_surface_finish(self, bb: tuple[float, float, float, float], size: float) -> bool:
        """Detect roughness value resting on a V-shaped checkmark."""
        s = max(size, 2.0)
        ends: list[tuple[float, float]] = []
        for seg in self._query_overlap(bb[0] - s, bb[1] - 0.2 * s, bb[2] + 2.0 * s, bb[3] + 2.2 * s):
            for p0, p1, sx0, sy0, sx1, sy1 in self._iter_subsegments(seg):
                if (sy1 - sy0) > 0.5 * s and (sx1 - sx0) > 0.25 * s:
                    ends.append(p0 if p0[1] >= p1[1] else p1)
        for i in range(len(ends)):
            for j in range(i + 1, len(ends)):
                if abs(ends[i][0] - ends[j][0]) < 0.35 and abs(ends[i][1] - ends[j][1]) < 0.35:
                    return True
        return False

    def is_balloon(self, bb: tuple[float, float, float, float], size: float) -> bool:
        """Detect callout balloon via curved/bezier arcs flanking both sides of an integer."""
        s = max(size, 2.0)
        cy = 0.5 * (bb[1] + bb[3])
        left = right = False
        for seg in self._query_overlap(bb[0] - 3.6 * s, bb[1] - 2.0 * s, bb[2] + 3.6 * s, bb[3] + 2.0 * s):
            if seg["kind"] != "bezier" and not self._is_closed_loop(seg):
                continue
            sx0, sy0, sx1, sy1 = seg["bbox"]
            if not (sy0 - 2.0 <= cy <= sy1 + 2.0) or (sy1 - sy0) > 4.2 * s:
                continue
            if bb[0] - 3.5 * s <= sx1 <= bb[0] + 1.5:
                left = True
            if bb[2] - 1.5 <= sx0 <= bb[2] + 3.5 * s:
                right = True
            if left and right:
                return True
        return False


def _split_span_into_words(
    chars: Sequence[dict[str, Any]],
    mat: Any,
    *,
    angle_deg: float,
    size_pt: float,
    font: str,
) -> list[dict[str, Any]]:
    """Split a PyMuPDF ``rawdict`` span's char list into exact word-level tokens."""
    import pymupdf as fitz  # type: ignore

    words: list[dict[str, Any]] = []
    cur_chars: list[dict[str, Any]] = []

    def flush() -> None:
        if not cur_chars:
            return
        raw_text = "".join(str(c.get("c") or "") for c in cur_chars)
        text = decode_cad_symbol_text(raw_text).strip()
        if not text:
            cur_chars.clear()
            return
        rects = [fitz.Rect(c["bbox"]) * mat for c in cur_chars if "bbox" in c]
        if not rects:
            cur_chars.clear()
            return
        x0 = min(r.x0 for r in rects)
        y0 = min(r.y0 for r in rects)
        x1 = max(r.x1 for r in rects)
        y1 = max(r.y1 for r in rects)
        words.append({
            "text": text,
            "bbox_pt": (float(x0), float(y0), float(x1), float(y1)),
            "angle": angle_deg,
            "size_pt": size_pt,
            "font": font,
        })
        cur_chars.clear()

    for ch in chars:
        c_str = str(ch.get("c") or "")
        if not c_str or c_str.isspace():
            flush()
        else:
            cur_chars.append(ch)
    flush()
    return words


def extract_pdf_vector_data(
    page: Any,
    *,
    dpi_scale: float,
    page_num: int = 1,
    max_img_dim: int | None = None,
) -> tuple[list[dict[str, Any]], list[list[int]], dict[str, Any]]:
    """Extract exact ``rawdict`` tokens, vector segments, and drawn CAD symbols from a PDF page.

    Returns ``(tokens, vector_segments_px, meta)``.
    Each token matches the existing ``Token.to_dict()`` contract (``text``, ``bbox``,
    ``confidence``, ``source``, ``page``) and adds optional metadata fields
    (``angle``, ``font_size_pt``, ``font``, ``is_basic``, ``is_surface_finish``,
    ``is_balloon_vec``) when detected.
    """
    mat = page.rotation_matrix
    raw = page.get_text("rawdict") or {}
    paths = _extract_vector_paths_pt(page, mat)
    sym_det = _VectorSymbolDetector(paths)

    raw_words: list[dict[str, Any]] = []
    for block in raw.get("blocks") or []:
        if block.get("type") != 0:
            continue
        for line in block.get("lines") or []:
            cos_v, sin_v = line.get("dir", (1.0, 0.0))
            angle_deg = round(math.degrees(math.atan2(-float(sin_v), float(cos_v))), 2) + 0.0
            for span in line.get("spans") or []:
                chars = span.get("chars") or []
                if not chars:
                    continue
                size_pt = float(span.get("size") or 0.0)
                font = str(span.get("font") or "")
                raw_words.extend(
                    _split_span_into_words(chars, mat, angle_deg=angle_deg, size_pt=size_pt, font=font)
                )

    # Sort reading order slightly for ± gap check across adjacent horizontal words
    raw_words.sort(key=lambda w: (round(w["bbox_pt"][1], 1), w["bbox_pt"][0]))

    vec_dia_count = 0
    vec_deg_count = 0
    vec_pm_count = 0
    basic_count = 0
    sf_count = 0

    tokens: list[dict[str, Any]] = []
    n_words = len(raw_words)
    for i, w in enumerate(raw_words):
        text = w["text"]
        bb = w["bbox_pt"]
        sz = max(w["size_pt"], 2.0)
        is_horiz = abs(w["angle"]) < 1.5
        has_digit = any(ch.isdigit() for ch in text)

        if is_horiz and has_digit and paths:
            # Recover vector-drawn Ø ONLY on genuine numeric dimensions (never balloon IDs like 4, 7A, 24A or qty like 2X!)
            is_ball_id = bool(re.fullmatch(r"\d{1,3}[A-Z]?", text) and sym_det.is_balloon(bb, sz))
            is_qty_tok = bool(re.fullmatch(r"\d+[xX×]", text))
            if (
                re.match(r"^\d", text)
                and not text.startswith("Ø")
                and not is_ball_id
                and not is_qty_tok
                and sym_det.has_vector_diameter(bb, sz)
            ):
                text = f"Ø{text}"
                vec_dia_count += 1
            # Recover vector-drawn ° right of trailing digit (never on balloon IDs like '12-1', '6-2', '16-2'!)
            is_sub_balloon_id = bool(re.fullmatch(r"\d{1,3}-\d{1,2}", text))
            if (
                re.search(r"\d$", text)
                and not text.endswith("°")
                and not is_ball_id
                and not is_sub_balloon_id
                and sym_det.has_vector_degree(bb, sz)
            ):
                text = f"{text}°"
                vec_deg_count += 1

        px0 = max(0, int(round(bb[0] * dpi_scale)))
        py0 = max(0, int(round(bb[1] * dpi_scale)))
        px1 = max(px0 + 1, int(round(bb[2] * dpi_scale)))
        py1 = max(py0 + 1, int(round(bb[3] * dpi_scale)))

        tok: dict[str, Any] = {
            "text": text,
            "bbox": [px0, py0, px1 - px0, py1 - py0],
            "confidence": 1.0,
            "source": "pymupdf",
            "page": page_num,
            "angle": w["angle"],
            "font_size_pt": round(w["size_pt"], 2),
            "font": w["font"],
        }

        if is_horiz and has_digit and paths:
            if sym_det.has_basic_box(bb, sz):
                tok["is_basic"] = True
                basic_count += 1
            if sym_det.is_surface_finish(bb, sz):
                tok["is_surface_finish"] = True
                sf_count += 1
            if re.fullmatch(r"\d{1,3}", text) and sym_det.is_balloon(bb, sz):
                tok["is_balloon_vec"] = True

        tokens.append(tok)

        # Recover vector-drawn ± sitting between two adjacent horizontal numeric tokens
        if (
            is_horiz
            and paths
            and i + 1 < n_words
            and abs(raw_words[i + 1]["angle"]) < 1.5
            and re.search(r"\d$", text)
            and re.match(r"^\d", raw_words[i + 1]["text"])
        ):
            nxt_bb = raw_words[i + 1]["bbox_pt"]
            cy_a = 0.5 * (bb[1] + bb[3])
            cy_b = 0.5 * (nxt_bb[1] + nxt_bb[3])
            gap_pt = nxt_bb[0] - bb[2]
            if abs(cy_a - cy_b) <= 0.45 * sz and 0.1 * sz <= gap_pt <= 1.8 * sz:
                if sym_det.has_vector_pm_between(bb, nxt_bb, sz):
                    pm_x0 = int(round(bb[2] * dpi_scale))
                    pm_x1 = max(pm_x0 + 1, int(round(nxt_bb[0] * dpi_scale)))
                    tokens.append({
                        "text": "±",
                        "bbox": [pm_x0, py0, pm_x1 - pm_x0, py1 - py0],
                        "confidence": 1.0,
                        "source": "pymupdf",
                        "page": page_num,
                        "angle": w["angle"],
                        "font_size_pt": round(w["size_pt"], 2),
                        "font": "vector",
                    })
                    vec_pm_count += 1

    # Convert vector line segments to pixel coordinates (preserving same contract as ingest.py)
    vec_segs_px: list[list[int]] = []
    max_dim_px = float(max_img_dim) if max_img_dim else float(max(page.rect.width, page.rect.height, 1.0) * dpi_scale)
    for seg in paths:
        pts = seg["points"]
        for k in range(len(pts) - 1):
            p0, p1 = pts[k], pts[k + 1]
            sx0, sy0 = int(round(p0[0] * dpi_scale)), int(round(p0[1] * dpi_scale))
            sx1, sy1 = int(round(p1[0] * dpi_scale)), int(round(p1[1] * dpi_scale))
            seg_len = math.hypot(sx1 - sx0, sy1 - sy0)
            if 1.5 <= seg_len <= 0.65 * max_dim_px:
                vec_segs_px.append([sx0, sy0, sx1, sy1])

    meta = {
        "vector_path_count": len(paths),
        "page_rotation": int(getattr(page, "rotation", 0) or 0),
        "vector_diameter_recovered": vec_dia_count,
        "vector_degree_recovered": vec_deg_count,
        "vector_pm_recovered": vec_pm_count,
        "basic_box_count": basic_count,
        "surface_finish_count": sf_count,
    }
    return tokens, vec_segs_px, meta


__all__ = [
    "PT_TO_MM",
    "decode_cad_symbol_text",
    "extract_pdf_vector_data",
]
