"""Generic vector-PDF ground-truth extractor for ballooned CAD engineering drawings.

Extracts numbered inspection balloons (pills), their classification (KEY/SC/CC/None),
vector GD&T frames, vector symbols (diameter, plus-minus), direction-aware text lines/notes,
and pairs them geometrically via leader traces and clear-path clustering.
Cross-checks non-note callout crops with RapidOCR and renders verification overlays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from rapidocr_onnxruntime import RapidOCR

_OCR_SINGLETON: RapidOCR | None = None


def _get_ocr() -> RapidOCR:
    global _OCR_SINGLETON
    if _OCR_SINGLETON is None:
        _OCR_SINGLETON = RapidOCR()
    return _OCR_SINGLETON


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _balloon_sort_key(bid: str) -> tuple[int, int, str]:
    parts = bid.split("-", 1)
    major = int(parts[0]) if parts[0].isdigit() else 9999
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return (major, minor, bid)


def _rect_iou(
    a: tuple[float, float, float, float] | list[float] | pymupdf.Rect,
    b: tuple[float, float, float, float] | list[float] | pymupdf.Rect,
) -> float:
    ax0, ay0, ax1, ay1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx0, by0, bx1, by1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _bbox_xywh_iou(a: list[float], b: list[float]) -> float:
    return _rect_iou((a[0], a[1], a[0] + a[2], a[1] + a[3]), (b[0], b[1], b[0] + b[2], b[1] + b[3]))


def _dedup_page_words(page: pymupdf.Page) -> list[tuple]:
    """Extract and de-duplicate words/spans overlapping at IoU > 0.85 so double-struck text is not doubled."""
    raw_words = page.get_text("words")
    # Also inspect raw spans from get_text('dict') in case PyMuPDF merged two overlapping spans into one doubled word
    d = page.get_text("dict")
    unique_spans: list[tuple[tuple[float, float, float, float], str]] = []
    for blk in d.get("blocks", []):
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                st = str(sp.get("text", "")).strip()
                if not st:
                    continue
                sb = tuple(float(v) for v in sp["bbox"][:4])
                if any(_rect_iou(sb, usb) > 0.85 and st == ust for usb, ust in unique_spans):
                    continue
                unique_spans.append((sb, st))

    deduped: list[tuple] = []
    for w in raw_words:
        wb = (float(w[0]), float(w[1]), float(w[2]), float(w[3]))
        wt = str(w[4]).strip()
        if not wt:
            continue
        # If PyMuPDF concatenated a doubled span into a single word (e.g. '5'+'5'->'55', '12'+'12'->'1212'), restore single span text
        if len(wt) >= 2 and len(wt) % 2 == 0:
            half = wt[: len(wt) // 2]
            if half + half == wt and any(_rect_iou(wb, usb) > 0.85 and ust == half for usb, ust in unique_spans):
                w = (w[0], w[1], w[2], w[3], half, *w[5:])
                wt = half
        if any(_rect_iou(wb, (float(kw[0]), float(kw[1]), float(kw[2]), float(kw[3]))) > 0.85 and wt == str(kw[4]).strip() for kw in deduped):
            continue
        deduped.append(w)
    return deduped


def detect_vector_balloons(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Detect closed pill capsules containing balloon IDs (^\\d+(?:-\\d+)?$)."""
    drs = page.get_drawings()
    arcs: list[pymupdf.Rect] = []
    single_rects: list[pymupdf.Rect] = []
    for d in drs:
        ops = "".join(it[0] for it in d["items"])
        r = d["rect"]
        if "c" in ops and 3.0 <= r.width <= 24.0 and 8.0 <= r.height <= 36.0:
            arcs.append(r)
        elif ops.count("c") >= 2 and 24.0 <= r.width <= 130.0 and 10.0 <= r.height <= 36.0:
            single_rects.append(r)

    capsules: list[pymupdf.Rect] = []
    used: set[int] = set()
    for i in range(len(arcs)):
        if i in used:
            continue
        ra = arcs[i]
        best_j = -1
        best_dx = 1e9
        for j in range(i + 1, len(arcs)):
            if j in used:
                continue
            rb = arcs[j]
            dx = abs(ra.x0 - rb.x0)
            dy = abs(ra.y0 - rb.y0)
            dh = abs(ra.height - rb.height)
            if 10.0 <= dx <= 120.0 and dy <= 4.0 and dh <= 4.0 and dx < best_dx:
                best_j = j
                best_dx = dx
        if best_j >= 0:
            rb = arcs[best_j]
            used.add(i)
            used.add(best_j)
            capsules.append(
                pymupdf.Rect(min(ra.x0, rb.x0), min(ra.y0, rb.y0), max(ra.x1, rb.x1), max(ra.y1, rb.y1))
            )

    for r in single_rects:
        if not any(abs(r.x0 - p.x0) < 5 and abs(r.y0 - p.y0) < 5 for p in capsules):
            capsules.append(pymupdf.Rect(r))

    # De-duplicate overlapping pill capsule rects (IoU > 0.85)
    uniq_capsules: list[pymupdf.Rect] = []
    for r in capsules:
        if any(_rect_iou(r, ur) > 0.85 for ur in uniq_capsules):
            continue
        uniq_capsules.append(r)
    capsules = uniq_capsules

    words = _dedup_page_words(page)
    balloons: list[dict[str, Any]] = []
    for r in capsules:
        in_words_raw = [
            w for w in words
            if r.x0 + 2.0 <= (w[0] + w[2]) / 2.0 <= r.x1 - 2.0
            and r.y0 - 3.5 <= (w[1] + w[3]) / 2.0 <= r.y1 + 3.5
        ]
        in_words_raw.sort(key=lambda w: w[0])
        in_words: list[tuple] = []
        for w in in_words_raw:
            if any(_rect_iou(w[:4], kw[:4]) > 0.85 for kw in in_words):
                continue
            in_words.append(w)
        txt = "".join(w[4] for w in in_words).strip()
        if not re.fullmatch(r"\d+(?:-\d+)?", txt):
            continue

        classification: str | None = None
        ym = (r.y0 + r.y1) / 2.0
        for w in words:
            wt = w[4].strip().upper()
            if wt not in ("KEY", "SC", "CC"):
                continue
            wy = (w[1] + w[3]) / 2.0
            wx = (w[0] + w[2]) / 2.0
            if abs(wy - ym) <= 8.0 and (r.x0 - 65.0 <= wx <= r.x1 + 65.0):
                line_words = [
                    ow[4].upper() for ow in words
                    if abs((ow[1] + ow[3]) / 2.0 - wy) <= 6.0 and abs(ow[0] - w[0]) <= 120.0
                ]
                if "CHARACTERISTIC" in line_words or "CHARACTERISTICS" in line_words:
                    continue
                classification = wt
                break

        bid: int | str = int(txt) if txt.isdigit() else txt
        if any(
            _rect_iou(r, eb["rect"]) > 0.85
            or (eb["balloon_id_str"] == txt and _rect_iou(r, eb["rect"]) > 0.35)
            for eb in balloons
        ):
            continue
        balloons.append({
            "balloon_number": bid,
            "balloon_id_str": txt,
            "rect": r,
            "classification": classification,
        })

    balloons.sort(key=lambda b: _balloon_sort_key(b["balloon_id_str"]))
    return balloons


def _extract_segments(page: pymupdf.Page) -> tuple[list[tuple[float, float, float, float]], list[dict[str, Any]]]:
    drs = page.get_drawings()
    segs: list[tuple[float, float, float, float]] = []
    for d in drs:
        for it in d["items"]:
            if it[0] == "l":
                p1, p2 = it[1], it[2]
                segs.append((p1.x, p1.y, p2.x, p2.y))
    return segs, drs


def _classify_gdt_symbol_box(
    box: pymupdf.Rect,
    drs: list[dict[str, Any]],
    segs: list[tuple[float, float, float, float]],
) -> str:
    """Classify the GD&T geometric symbol drawn in compartment C0."""
    x0, y0, x1, y1 = box.x0 + 1.5, box.y0 + 1.5, box.x1 - 1.5, box.y1 - 1.5
    inside_dr = [
        d for d in drs
        if d["rect"].x0 >= box.x0 - 0.5 and d["rect"].x1 <= box.x1 + 0.5
        and d["rect"].y0 >= box.y0 - 0.5 and d["rect"].y1 <= box.y1 + 0.5
        and not (abs(d["rect"].height - box.height) < 1.5 and d["rect"].width < 1.5)
        and not (abs(d["rect"].width - box.width) < 1.5 and d["rect"].height < 1.5)
    ]
    inside_segs = [
        s for s in segs
        if min(s[0], s[2]) >= x0 and max(s[0], s[2]) <= x1
        and min(s[1], s[3]) >= y0 and max(s[1], s[3]) <= y1
    ]

    for d in inside_dr:
        ops = "".join(it[0] for it in d["items"])
        if "qu" in ops and d["rect"].width >= 6 and d["rect"].height >= 4:
            return "▱"

    h_segs = [s for s in inside_segs if abs(s[1] - s[3]) <= 0.8 and abs(s[0] - s[2]) >= 4.0]
    v_segs = [s for s in inside_segs if abs(s[0] - s[2]) <= 0.8 and abs(s[1] - s[3]) >= 4.0]
    diag_segs = [
        s for s in inside_segs
        if abs(s[0] - s[2]) >= 2.0 and abs(s[1] - s[3]) >= 4.0
        and math.hypot(s[2] - s[0], s[3] - s[1]) >= 5.0
    ]

    for d in inside_dr:
        ops = "".join(it[0] for it in d["items"])
        r = d["rect"]
        if ops == "llll" and r.width >= 6.0 and r.height >= 6.0:
            return "▱"
        if ops.count("l") >= 6 and r.width >= 1.35 * max(r.height, 1.0) and r.width >= 14.0:
            return "⌓"

    if len(h_segs) == 3 and len(v_segs) == 0:
        return "⌯"

    loops = [
        d for d in inside_dr
        if d["rect"].width >= 5.0 and d["rect"].height >= 5.0
        and abs(d["rect"].width - d["rect"].height) <= 3.5
        and ("".join(it[0] for it in d["items"]).count("l") >= 8 or "c" in "".join(it[0] for it in d["items"]))
    ]
    if len(loops) >= 2:
        return "◎"
    if len(loops) == 1:
        if len(h_segs) >= 1 and len(v_segs) >= 1:
            return "⊕"
        if 1 <= len(diag_segs) <= 2:
            return "⌭"
        return "○"

    if len(diag_segs) >= 2 and len(h_segs) == 0 and len(v_segs) == 0:
        slopes = []
        for s in diag_segs:
            dx, dy = s[2] - s[0], s[3] - s[1]
            if dx < 0:
                dx, dy = -dx, -dy
            slopes.append(dy / max(dx, 1e-6))
        if all(sl < 0 for sl in slopes) or all(sl > 0 for sl in slopes):
            return "//"

    if len(h_segs) >= 1 and len(v_segs) >= 1:
        hs = max(h_segs, key=lambda s: abs(s[2] - s[0]))
        vs = max(v_segs, key=lambda s: abs(s[3] - s[1]))
        hym = (hs[1] + hs[3]) / 2.0
        if hym >= (vs[1] + vs[3]) / 2.0 - 1.0:
            return "⊥"
        return "+"

    if len(h_segs) == 2 and len(diag_segs) == 2:
        return "▱"
    if len(h_segs) == 1 and len(diag_segs) == 1:
        return "∠"
    if len(h_segs) == 1 and len(v_segs) == 0 and len(diag_segs) == 0:
        return "—"

    return "?"


def detect_vector_fcfs(
    page: pymupdf.Page,
    segs: list[tuple[float, float, float, float]],
    drs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect Feature Control Frames (GD&T boxes) from parallel H-rails + V dividers."""
    hlines = [
        (min(s[0], s[2]), max(s[0], s[2]), (s[1] + s[3]) / 2.0)
        for s in segs
        if abs(s[1] - s[3]) <= 0.8 and 14.0 <= abs(s[2] - s[0]) <= 450.0
    ]
    vlines = [
        ((s[0] + s[2]) / 2.0, min(s[1], s[3]), max(s[1], s[3]))
        for s in segs
        if abs(s[0] - s[2]) <= 0.8 and 13.0 <= abs(s[3] - s[1]) <= 40.0
    ]

    by_y: dict[float, list[tuple[float, float]]] = {}
    for x0, x1, y in hlines:
        matched_y = next((ky for ky in by_y if abs(ky - y) <= 0.8), None)
        if matched_y is None:
            by_y[y] = [(x0, x1)]
        else:
            by_y[matched_y].append((x0, x1))

    merged_rails: list[tuple[float, float, float]] = []
    for y, spans in by_y.items():
        spans.sort()
        cx0, cx1 = spans[0]
        for nx0, nx1 in spans[1:]:
            if nx0 <= cx1 + 1.5:
                cx1 = max(cx1, nx1)
            else:
                if cx1 - cx0 >= 32.0:
                    merged_rails.append((cx0, cx1, y))
                cx0, cx1 = nx0, nx1
        if cx1 - cx0 >= 32.0:
            merged_rails.append((cx0, cx1, y))

    fcfs: list[dict[str, Any]] = []
    used_rails: set[int] = set()
    merged_rails.sort(key=lambda r: (r[2], r[0]))
    for i in range(len(merged_rails)):
        if i in used_rails:
            continue
        x0a, x1a, ya = merged_rails[i]
        for j in range(i + 1, len(merged_rails)):
            if j in used_rails:
                continue
            x0b, x1b, yb = merged_rails[j]
            h = yb - ya
            if h < 13.0 or h > 40.0 or abs(x0a - x0b) > 2.5 or abs(x1a - x1b) > 2.5:
                continue
            fx0, fx1 = min(x0a, x0b), max(x1a, x1b)
            if fx1 - fx0 > 320.0:
                continue
            vbars = sorted({
                round(vx, 1)
                for vx, vy0, vy1 in vlines
                if fx0 - 1.5 <= vx <= fx1 + 1.5 and abs(vy0 - ya) <= 1.8 and abs(vy1 - yb) <= 1.8
            })
            clean_vbars: list[float] = []
            for vx in vbars:
                if not clean_vbars or abs(vx - clean_vbars[-1]) > 2.0:
                    clean_vbars.append(vx)
            if len(clean_vbars) < 3:
                continue
            used_rails.add(i)
            used_rails.add(j)
            comps = [pymupdf.Rect(clean_vbars[k], ya, clean_vbars[k + 1], yb) for k in range(len(clean_vbars) - 1)]
            sym = _classify_gdt_symbol_box(comps[0], drs, segs)
            fcfs.append({
                "rect": pymupdf.Rect(fx0, ya, fx1, yb),
                "compartments": comps,
                "symbol": sym,
            })
            break
    return fcfs


def detect_vector_symbols(
    drs: list[dict[str, Any]],
    segs: list[tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    """Detect standalone vector-stroked Ø (diameter) and ± (plus-minus) glyphs."""
    symbols: list[dict[str, Any]] = []

    h_small = [s for s in segs if abs(s[1] - s[3]) <= 0.8 and 5.0 <= abs(s[2] - s[0]) <= 18.0]
    v_small = [s for s in segs if abs(s[0] - s[2]) <= 0.8 and 5.0 <= abs(s[3] - s[1]) <= 18.0]
    for hs in h_small:
        hx0, hx1 = min(hs[0], hs[2]), max(hs[0], hs[2])
        hy = (hs[1] + hs[3]) / 2.0
        hxc = (hx0 + hx1) / 2.0
        w = hx1 - hx0
        match_v = None
        for vs in v_small:
            vx = (vs[0] + vs[2]) / 2.0
            vy0, vy1 = min(vs[1], vs[3]), max(vs[1], vs[3])
            vyc = (vy0 + vy1) / 2.0
            if abs(vx - hxc) <= 2.0 and abs(vyc - hy) <= 2.0 and abs((vy1 - vy0) - w) <= 3.0:
                match_v = (vx, vy0, vy1)
                break
        if not match_v:
            continue
        for hb in h_small:
            bx0, bx1 = min(hb[0], hb[2]), max(hb[0], hb[2])
            by = (hb[1] + hb[3]) / 2.0
            if abs(bx0 - hx0) <= 2.0 and abs(bx1 - hx1) <= 2.0 and 2.5 <= (by - hy) <= 10.0:
                symbols.append({
                    "sym": "±",
                    "rect": pymupdf.Rect(hx0, min(match_v[1], hy), hx1, max(match_v[2], by)),
                })
                break

    loops = [
        d["rect"] for d in drs
        if 6.0 <= d["rect"].width <= 18.0 and 6.0 <= d["rect"].height <= 18.0
        and abs(d["rect"].width - d["rect"].height) <= 3.0
        and ("".join(it[0] for it in d["items"]).count("l") >= 8 or "c" in "".join(it[0] for it in d["items"]))
    ]
    diag_slash = [
        s for s in segs
        if 4.0 <= abs(s[2] - s[0]) <= 18.0 and 8.0 <= abs(s[3] - s[1]) <= 24.0
        and (s[2] - s[0]) * (s[3] - s[1]) < 0
    ]
    for lr in loops:
        lcx = (lr.x0 + lr.x1) / 2.0
        lcy = (lr.y0 + lr.y1) / 2.0
        for sl in diag_slash:
            scx = (sl[0] + sl[2]) / 2.0
            scy = (sl[1] + sl[3]) / 2.0
            if abs(lcx - scx) <= 2.5 and abs(lcy - scy) <= 2.5:
                symbols.append({
                    "sym": "Ø",
                    "rect": pymupdf.Rect(
                        min(lr.x0, sl[0], sl[2]),
                        min(lr.y0, sl[1], sl[3]),
                        max(lr.x1, sl[0], sl[2]),
                        max(lr.y1, sl[1], sl[3]),
                    ),
                })
                break

    return symbols


def _decode_stroked_fcf_value(
    c1r: pymupdf.Rect,
    drs: list[dict[str, Any]],
    symbols: list[dict[str, Any]],
    mod_circles: list[pymupdf.Rect],
) -> str:
    """Decode CAD vector-stroked decimal value inside an FCF compartment when PDF text is omitted."""
    # Filter drawings inside c1r excluding outer frame bars, Ø symbol, and (M) modifier
    skip_rects = [
        sy["rect"] for sy in symbols
        if sy["sym"] == "Ø" and c1r.x0 <= (sy["rect"].x0 + sy["rect"].x1) / 2.0 <= c1r.x1
        and c1r.y0 <= (sy["rect"].y0 + sy["rect"].y1) / 2.0 <= c1r.y1
    ] + mod_circles

    glyphs: list[tuple[float, str]] = []
    for d in drs:
        r = d["rect"]
        if r.x0 < c1r.x0 + 2.0 or r.x1 > c1r.x1 - 2.0 or r.y0 < c1r.y0 + 1.0 or r.y1 > c1r.y1 - 1.0:
            continue
        # Ignore full-height border bars or modifier M inside circle
        if r.height >= c1r.height - 2.5:
            continue
        cx, cy = (r.x0 + r.x1) / 2.0, (r.y0 + r.y1) / 2.0
        if any(sr.x0 - 1.5 <= cx <= sr.x1 + 1.5 and sr.y0 - 1.5 <= cy <= sr.y1 + 1.5 for sr in skip_rects):
            continue
        ops = "".join(it[0] for it in d["items"])
        # Decimal point: tiny triangle/dot near baseline bottom half of compartment
        if r.width <= 2.2 and r.height <= 2.2 and cy >= (c1r.y0 + c1r.y1) / 2.0:
            glyphs.append((cx, "."))
        # Digit '1': vertical single stroke width <= 1.2, height 7..15
        elif ops == "l" and r.width <= 1.2 and 7.0 <= r.height <= 15.0:
            glyphs.append((cx, "1"))
        # Digit '0': tall narrow rounded loop (width 3..7, height 8..15, >=8 segs)
        elif ops.count("l") >= 10 and 3.0 <= r.width <= 7.0 and 8.0 <= r.height <= 15.0:
            glyphs.append((cx, "0"))

    glyphs.sort(key=lambda g: g[0])
    s = "".join(ch for _, ch in glyphs)
    if re.fullmatch(r"\d+\.\d+", s):
        return s
    return ""


def _ocr_crop(page: pymupdf.Page, rect: pymupdf.Rect, mask_rects: list[pymupdf.Rect] | None = None, dpi: int = 380) -> str:
    if rect.width < 2 or rect.height < 2:
        return ""
    pix = page.get_pixmap(clip=rect, dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    if pix.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if mask_rects:
        sx = pix.width / max(rect.width, 1e-6)
        sy = pix.height / max(rect.height, 1e-6)
        for mr in mask_rects:
            x0 = max(0, int((mr.x0 - rect.x0) * sx) - 2)
            y0 = max(0, int((mr.y0 - rect.y0) * sy) - 2)
            x1 = min(pix.width, int((mr.x1 - rect.x0) * sx) + 2)
            y1 = min(pix.height, int((mr.y1 - rect.y0) * sy) + 2)
            if x1 > x0 and y1 > y0:
                img[y0:y1, x0:x1] = 255
    img = cv2.copyMakeBorder(img, 36, 36, 36, 36, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    res, _ = _get_ocr()(img)
    if not res:
        return ""
    res_sorted = sorted(res, key=lambda r: (min(pt[1] for pt in r[0]), min(pt[0] for pt in r[0])))
    return " ".join(r[1].strip() for r in res_sorted if r[1].strip())


def _is_border_point(cx: float, cy: float, W: float, H: float) -> bool:
    return cx < 26.0 or cx > W - 26.0 or cy < 36.0 or cy > H - 36.0


def _extract_dict_lines(
    page: pymupdf.Page,
    pill_rects: list[pymupdf.Rect],
    fcfs: list[dict[str, Any]],
    W: float,
    H: float,
) -> list[dict[str, Any]]:
    """Extract direction-aware text lines from get_text('dict'), skipping border, pill & FCF interiors."""
    d = page.get_text("dict")
    lines: list[dict[str, Any]] = []
    for blk in d.get("blocks", []):
        for ln in blk.get("lines", []):
            x0, y0, x1, y1 = ln["bbox"]
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            if _is_border_point(cx, cy, W, H):
                continue
            if any(pr.x0 <= cx <= pr.x1 and pr.y0 - 2.0 <= cy <= pr.y1 + 2.0 for pr in pill_rects):
                continue
            if any(fcf["rect"].x0 - 2.0 <= cx <= fcf["rect"].x1 + 2.0 and fcf["rect"].y0 - 2.0 <= cy <= fcf["rect"].y1 + 2.0 for fcf in fcfs):
                continue
            dedup_spans: list[dict[str, Any]] = []
            for s in ln.get("spans", []):
                st = str(s.get("text", ""))
                if not st:
                    continue
                sb = s.get("bbox")
                if st.strip() and sb and any(
                    ds.get("bbox")
                    and str(ds.get("text", "")).strip()
                    and _rect_iou(sb, ds["bbox"]) > 0.85
                    and st.strip() == str(ds.get("text", "")).strip()
                    for ds in dedup_spans
                ):
                    continue
                dedup_spans.append(s)
            raw_txt = "".join(s.get("text", "") for s in dedup_spans).strip()
            if not raw_txt:
                continue
            tu = raw_txt.upper()
            if tu in ("KEY", "SC", "CC", "SPC", "ISOMETRIC VIEW", "ISOMETRIC", "VIEW") or tu.startswith(("SCALE:", "SECTION-", "DETAIL ")):
                continue
            dr = tuple(float(v) for v in ln.get("dir", (1.0, 0.0)))
            l_rect = pymupdf.Rect(x0, y0, x1, y1)
            if any(_rect_iou(l_rect, el["rect"]) > 0.85 and el["raw"] == raw_txt for el in lines):
                continue
            lines.append({
                "rect": l_rect,
                "dir": dr,
                "raw": raw_txt,
                "cx": cx,
                "cy": cy,
            })
    return lines


def _trace_pill_leader_target(
    pill: dict[str, Any],
    segs: list[tuple[float, float, float, float]],
    lines: list[dict[str, Any]],
    fcfs: list[dict[str, Any]],
) -> tuple[str, tuple[float, float] | None]:
    """Return ('L'|'R', optional traced endpoint when leader extends beyond 14pt stub)."""
    r: pymupdf.Rect = pill["rect"]
    ym = (r.y0 + r.y1) / 2.0

    side = ""
    frontier: list[tuple[float, float]] = []
    visited: set[int] = set()

    for idx, s in enumerate(segs):
        if min(s[0], s[2]) < r.x0 - 2.0 and ((abs(s[0] - r.x0) <= 5.5 and abs(s[1] - ym) <= 7.0) or (abs(s[2] - r.x0) <= 5.5 and abs(s[3] - ym) <= 7.0)):
            side = side or "L"
            end = (s[2], s[3]) if s[0] > s[2] else (s[0], s[1])
            frontier.append(end)
            visited.add(idx)
        elif max(s[0], s[2]) > r.x1 + 2.0 and ((abs(s[0] - r.x1) <= 5.5 and abs(s[1] - ym) <= 7.0) or (abs(s[2] - r.x1) <= 5.5 and abs(s[3] - ym) <= 7.0)):
            side = side or "R"
            end = (s[2], s[3]) if s[0] < s[2] else (s[0], s[1])
            frontier.append(end)
            visited.add(idx)

    if not frontier:
        return ("", None)

    def hits_callout(px: float, py: float) -> bool:
        for fcf in fcfs:
            fr = fcf["rect"]
            if fr.x0 - 25.0 <= px <= fr.x1 + 25.0 and fr.y0 - 14.0 <= py <= fr.y1 + 14.0:
                return True
        for ln in lines:
            lr = ln["rect"]
            if lr.x0 - 38.0 <= px <= lr.x1 + 38.0 and lr.y0 - 16.0 <= py <= lr.y1 + 16.0:
                return True
        return False

    # First check direct alignment right at pill's same row (no multi-hop jumping if row already has FCF/dim!)
    for fx, fy in frontier:
        if hits_callout(fx, fy):
            return (side, (fx, fy))

    # Trace connected leader up to 3 hops ONLY when immediate stub didn't touch a callout
    pts = list(frontier)
    for _ in range(3):
        next_f: list[tuple[float, float]] = []
        for fx, fy in frontier:
            branches: list[tuple[int, tuple[float, float]]] = []
            for idx, s in enumerate(segs):
                if idx in visited:
                    continue
                if math.hypot(s[0] - fx, s[1] - fy) < 2.2:
                    branches.append((idx, (s[2], s[3])))
                elif math.hypot(s[2] - fx, s[3] - fy) < 2.2:
                    branches.append((idx, (s[0], s[1])))
            if 1 <= len(branches) <= 2:
                for idx, npt in branches:
                    visited.add(idx)
                    next_f.append(npt)
                    pts.append(npt)
                    if hits_callout(npt[0], npt[1]):
                        return (side, npt)
        frontier = next_f
        if not frontier:
            break
    return (side, pts[-1] if len(pts) > 1 else None)


def _normalize_cad_text(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"[\x01\x02]+", "", s)
    s = re.sub(r"[\x00-\x1f]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(?<=\d)\s*\$", "°", s)
    s = re.sub(r"\$\s*(?=\d)", "° ", s)
    s = re.sub(r"(\d+(?:[.,]\d+)?)\s*°\s*(?=\d)", r"\1°±", s)
    s = re.sub(r"(?:(?<=^)|(?<=[\sxX×]))[n](?=\s*[Ø]?\s*\d)", "Ø", s)
    s = s.replace("ØØ", "Ø")
    s = re.sub(r"Ø\s+", "Ø", s)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    s = re.sub(r"(Ø|\b)0+(0\.\d+)", r"\1\2", s)
    s = re.sub(r"\s*±\s*", "±", s)
    return s.strip()


def _classify_kind(text_norm: str, is_note: bool, is_gdt: bool) -> str:
    if is_note:
        return "note"
    if is_gdt:
        return "gdt"
    tl = text_norm.lower()
    if re.search(r"(?:\bra\s*\d|\brz\s*\d)", tl):
        return "surface_finish"
    if re.search(r"(?:\bM\d+(?:\.\d+)?\s*[x×]|\bUNC\b|\bUNF\b|\bG\d)", text_norm):
        return "thread"
    if re.search(r"(?:x\s*\d+\s*°|45°|chamfer)", tl):
        return "chamfer"
    if "°" in text_norm:
        return "angle"
    if "Ø" in text_norm or "dia" in tl:
        return "diameter"
    if re.match(r"^(?:\d+\s*[xX×]\s*)?R\s*\d", text_norm, re.I):
        return "radius"
    if "depth" in tl or "dp" in tl:
        return "depth"
    if re.fullmatch(r"[-A-Z]", text_norm.strip()):
        return "datum"
    return "linear"


def _parse_callout_fields(text_norm: str, kind: str, gdt_info: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "qty": None,
        "nominal": None,
        "tol_plus": None,
        "tol_minus": None,
        "unit": None,
        "gdt": gdt_info,
    }
    if kind == "note":
        return out
    out["unit"] = "mm"
    if kind == "gdt" and gdt_info is not None:
        out["qty"] = 1
        out["nominal"] = gdt_info.get("value")
        return out

    s = _normalize_cad_text(text_norm)
    qty = 1
    mq = re.match(r"^\s*(\d+)\s*[xX×]\s*(.+)$", s)
    if mq:
        qty = int(mq.group(1))
        s = mq.group(2).strip()

    m_pm = re.search(r"(\d+(?:\.\d+)?)\s*°?\s*±\s*(\d+(?:\.\d+)?)", s)
    m_asym_slash = re.search(r"(\d+(?:\.\d+)?)\s*°?\s*([+-]\d+(?:\.\d+)?|0)\s*°?\s*/\s*([+-]\d+(?:\.\d+)?|0)", s)
    m_asym_space = re.search(r"(\d+(?:\.\d+)?)\s*°?\s*([+-]\d+(?:\.\d+)?)\s+([+-]\d+(?:\.\d+)?|0)\b", s)
    m_asym_zero_first = re.search(r"(\d+(?:\.\d+)?)\s+(0)\s+([+-]\d+(?:\.\d+)?)\b", s)
    if m_pm:
        out["qty"] = qty
        out["nominal"] = float(m_pm.group(1))
        t = float(m_pm.group(2))
        out["tol_plus"] = t
        out["tol_minus"] = -t
    elif m_asym_slash:
        out["qty"] = qty
        out["nominal"] = float(m_asym_slash.group(1))
        v1, v2 = float(m_asym_slash.group(2)), float(m_asym_slash.group(3))
        out["tol_plus"] = max(v1, v2)
        out["tol_minus"] = min(v1, v2)
    elif m_asym_space:
        out["qty"] = qty
        out["nominal"] = float(m_asym_space.group(1))
        v1, v2 = float(m_asym_space.group(2)), float(m_asym_space.group(3))
        out["tol_plus"] = max(v1, v2)
        out["tol_minus"] = min(v1, v2)
    elif m_asym_zero_first:
        out["qty"] = qty
        out["nominal"] = float(m_asym_zero_first.group(1))
        v1, v2 = float(m_asym_zero_first.group(2)), float(m_asym_zero_first.group(3))
        out["tol_plus"] = max(v1, v2)
        out["tol_minus"] = min(v1, v2)
    else:
        nums = [float(x) for x in re.findall(r"(?:^|(?<=[\s×xXRØn]))(\d+(?:\.\d+)?)", s)]
        out["qty"] = qty
        if nums:
            out["nominal"] = nums[0]
    return out


def _assemble_line_cluster(
    cluster_lines: list[dict[str, Any]],
    symbols: list[dict[str, Any]],
) -> tuple[str, pymupdf.Rect]:
    """Assemble main dimension line + optional stacked tolerance lines & vector Ø/± glyphs."""
    rx0 = min(l["rect"].x0 for l in cluster_lines)
    ry0 = min(l["rect"].y0 for l in cluster_lines)
    rx1 = max(l["rect"].x1 for l in cluster_lines)
    ry1 = max(l["rect"].y1 for l in cluster_lines)

    rel_syms = [
        sy for sy in symbols
        if rx0 - 24.0 <= (sy["rect"].x0 + sy["rect"].x1) / 2.0 <= rx1 + 10.0
        and ry0 - 8.0 <= (sy["rect"].y0 + sy["rect"].y1) / 2.0 <= ry1 + 8.0
    ]
    for sy in rel_syms:
        if sy["sym"] == "Ø" and sy["rect"].x0 < rx0:
            rx0 = min(rx0, sy["rect"].x0)

    dr = cluster_lines[0]["dir"]
    horizontal = abs(dr[0]) >= abs(dr[1])
    has_pm_sym = any(sy["sym"] == "±" for sy in rel_syms)

    if len(cluster_lines) == 1:
        ln = cluster_lines[0]
        parts_txt = ln["raw"]
        if horizontal:
            has_dia_sym = any(sy["sym"] == "Ø" and sy["rect"].x1 <= ln["rect"].x0 + 6.0 for sy in rel_syms)
            if has_pm_sym and "±" not in parts_txt:
                toks = parts_txt.split()
                if len(toks) >= 2:
                    parts_txt = " ".join(toks[:-1]) + "±" + toks[-1]
            if has_dia_sym and not parts_txt.lstrip().startswith(("Ø", "n")):
                parts_txt = f"Ø{parts_txt}"
            elif any(sy["sym"] == "Ø" for sy in rel_syms):
                if re.match(r"^\d+\s*[xX×]\s+(?!Ø|n)", parts_txt):
                    parts_txt = re.sub(r"^(\d+\s*[xX×]\s+)", r"\1Ø", parts_txt)
        return parts_txt, pymupdf.Rect(rx0, ry0, rx1, ry1)

    if horizontal:
        # Sort top-to-bottom for stacked tolerance, or left-to-right when same y-baseline
        y_span = max(l["cy"] for l in cluster_lines) - min(l["cy"] for l in cluster_lines)
        if y_span <= 6.5:
            cluster_lines.sort(key=lambda l: l["rect"].x0)
        else:
            cluster_lines.sort(key=lambda l: (round(l["rect"].y0 / 6.0), l["rect"].x0))
    else:
        cluster_lines.sort(key=lambda l: (l["rect"].x0, l["rect"].y0))

    prefix = ""
    if any(sy["sym"] == "Ø" and sy["rect"].x1 <= min(l["rect"].x0 for l in cluster_lines) + 8.0 for sy in rel_syms):
        prefix = "Ø"

    texts = [l["raw"].strip() for l in cluster_lines if l["raw"].strip()]
    if len(texts) == 2:
        t0, t1 = texts[0], texts[1]
        # Check if t0 and t1 sit horizontally beside a vector ± glyph
        if horizontal and has_pm_sym and max(l["cy"] for l in cluster_lines) - min(l["cy"] for l in cluster_lines) <= 6.5:
            if re.match(r"^\d+\s*[xX×]\s+", t0) and any(
                sy["sym"] == "Ø" and cluster_lines[0]["rect"].x0 < sy["rect"].x0 < cluster_lines[0]["rect"].x1
                for sy in rel_syms
            ) and "n" not in t0 and "Ø" not in t0:
                t0 = re.sub(r"^(\d+\s*[xX×]\s+)", r"\1Ø", t0)
            combined = f"{t0}±{t1}"
        elif re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?°?", t1) and not re.search(r"/\s*$", t0):
            # Stacked asymmetric tolerance (unless main line ends with ±)
            if "+" in t0 or "-" in t0 or "0" == t1:
                combined = f"{t0}/{t1}"
            else:
                combined = f"{t0} {t1}"
        else:
            combined = f"{t0} {t1}"
    elif len(texts) == 3:
        combined = f"{texts[0]} {texts[1]}/{texts[2]}"
    else:
        combined = " ".join(texts)

    if prefix and not combined.lstrip().startswith(("Ø", "n")):
        combined = f"{prefix}{combined}"
    elif any(sy["sym"] == "Ø" for sy in rel_syms) and "Ø" not in combined and "n" not in combined:
        if re.match(r"^\d+\s*[xX×]\s+", combined):
            combined = re.sub(r"^(\d+\s*[xX×]\s+)", r"\1Ø", combined)

    return combined, pymupdf.Rect(rx0, ry0, rx1, ry1)


def _cluster_lines_near_anchor(
    lines: list[dict[str, Any]],
    seed_line: dict[str, Any],
    symbols: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Bidirectionally collect seed_line + directly paired tolerance/prefix segments on same baseline."""
    cluster = [seed_line]
    sr: pymupdf.Rect = seed_line["rect"]
    sdr = seed_line["dir"]
    is_horiz = abs(sdr[0]) >= abs(sdr[1])

    if is_horiz:
        changed = True
        while changed:
            changed = False
            cx0 = min(l["rect"].x0 for l in cluster)
            cx1 = max(l["rect"].x1 for l in cluster)
            cy_avg = sum(l["cy"] for l in cluster) / len(cluster)
            for ln in lines:
                if ln in cluster:
                    continue
                if sdr[0] * ln["dir"][0] + sdr[1] * ln["dir"][1] < 0.85:
                    continue
                lr = ln["rect"]
                if abs(ln["cy"] - cy_avg) <= 6.5:
                    hgap = max(0.0, lr.x0 - cx1, cx0 - lr.x1)
                    if hgap <= 26.0:
                        # If gap >= 10pt, merge only if joined by ± glyph or short continuation (not two separate callouts!)
                        cur_joined = " ".join(l["raw"] for l in cluster)
                        if hgap >= 10.0 and symbols is not None:
                            gap_x0 = min(lr.x1, cx1) - 2.0
                            gap_x1 = max(lr.x0, cx0) + 2.0
                            has_sym_in_gap = any(
                                sy["sym"] == "±"
                                and gap_x0 <= (sy["rect"].x0 + sy["rect"].x1) / 2.0 <= gap_x1
                                and abs((sy["rect"].y0 + sy["rect"].y1) / 2.0 - cy_avg) <= 12.0
                                for sy in symbols
                            )
                            is_deg_or_small_tok = bool(re.fullmatch(r"[$°±]|0|0\.\d+|[+-]\d.*", ln["raw"].strip()))
                            if not has_sym_in_gap and not is_deg_or_small_tok:
                                continue
                            # Do not merge a second standalone callout that has its own ± or multiple tokens
                            if re.search(r"±|\+\d.*-", cur_joined) and len(ln["raw"].split()) >= 2:
                                continue
                        cluster.append(ln)
                        changed = True

    # Step 2: add stacked upper/lower tolerance lines closely above/below
    cx0 = min(l["rect"].x0 for l in cluster)
    cx1 = max(l["rect"].x1 for l in cluster)
    cy0 = min(l["rect"].y0 for l in cluster)
    cy1 = max(l["rect"].y1 for l in cluster)
    for ln in lines:
        if ln in cluster:
            continue
        if sdr[0] * ln["dir"][0] + sdr[1] * ln["dir"][1] < 0.85:
            continue
        lr = ln["rect"]
        txt = ln["raw"].strip()
        is_signed_tol = bool(re.fullmatch(r"[+-]\d+(?:[.,]\d+)?(?:\s*[$\x01\x02°])?", txt))
        is_zero_tol = txt == "0"
        if is_horiz:
            y_dist = max(0.0, lr.y0 - cy1, cy0 - lr.y1)
            # Tight vertical stack within 5pt of seed box and aligned in x with tolerance side (x0 >= cx0 + 18 or overlapping cx1 - 24)
            if y_dist <= 5.0 and (is_signed_tol or is_zero_tol) and lr.x0 >= cx0 + 12.0 and lr.x0 <= cx1 + 12.0:
                cluster.append(ln)
        else:
            x_gap = abs(ln["cx"] - seed_line["cx"])
            y_overlap = min(lr.y1, sr.y1 + 24.0) - max(lr.y0, sr.y0 - 24.0)
            if x_gap <= 16.0 and y_overlap >= -10.0 and (is_signed_tol or is_zero_tol):
                cluster.append(ln)

    return cluster


def build_gt_for_pdf(pdf_path: Path, overlay_dir: Path | None = None) -> dict[str, Any]:
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    W, H = float(page.rect.width), float(page.rect.height)
    words = _dedup_page_words(page)
    segs, drs = _extract_segments(page)
    balloons = detect_vector_balloons(page)
    pill_rects = [b["rect"] for b in balloons]
    fcfs = detect_vector_fcfs(page, segs, drs)
    symbols = detect_vector_symbols(drs, segs)
    lines = _extract_dict_lines(page, pill_rects, fcfs, W, H)

    notes_anchor: tuple[float, float] | None = None
    note_cands = [
        (float(w[0]), float(w[1]), w[4].strip().upper())
        for w in words
        if w[4].strip().upper().rstrip(":") in ("NOTES", "NOTE") and float(w[0]) < 0.72 * W
    ]
    if note_cands:
        note_cands.sort(key=lambda c: (0 if c[2].endswith(":") else 1, c[0]))
        notes_anchor = (note_cands[0][0], note_cands[0][1])

    page_text_upper = " ".join(w[4].upper() for w in words)
    unit = "inch" if "IN INCHES" in page_text_upper else "mm"

    for b in balloons:
        r: pymupdf.Rect = b["rect"]
        ym = (r.y0 + r.y1) / 2.0
        leader_side, target_pt = _trace_pill_leader_target(b, segs, lines, fcfs)
        if leader_side:
            b["side"] = leader_side
            b["target_pt"] = target_pt
        else:
            b["target_pt"] = None
            if notes_anchor is not None and r.x0 < notes_anchor[0] and (notes_anchor[0] - r.x1) <= 95.0 and r.y0 >= notes_anchor[1] - 6.0:
                b["side"] = "R"
            else:
                def side_gap(sd: str) -> float:
                    bx = None
                    for op in balloons:
                        if op is b:
                            continue
                        orr = op["rect"]
                        if abs((orr.y0 + orr.y1) / 2.0 - ym) <= 28.0:
                            if sd == "R" and orr.x0 >= r.x1 - 5.0:
                                bx = orr.x0 if bx is None else min(bx, orr.x0)
                            elif sd == "L" and orr.x1 <= r.x0 + 5.0:
                                bx = orr.x1 if bx is None else max(bx, orr.x1)
                    best = 1e9
                    for fcf in fcfs:
                        fr = fcf["rect"]
                        if abs((fr.y0 + fr.y1) / 2.0 - ym) <= 18.0:
                            if sd == "R" and fr.x0 >= r.x1 - 5.0 and (bx is None or fr.x0 < bx):
                                best = min(best, max(0.0, fr.x0 - r.x1))
                            elif sd == "L" and fr.x1 <= r.x0 + 5.0 and (bx is None or fr.x1 > bx):
                                best = min(best, max(0.0, r.x0 - fr.x1))
                    for ln in lines:
                        lr = ln["rect"]
                        if abs(ln["cy"] - ym) > 18.0:
                            continue
                        if sd == "R" and lr.x0 >= r.x1 - 2.0 and (bx is None or lr.x0 < bx):
                            best = min(best, max(0.0, lr.x0 - r.x1))
                        elif sd == "L" and lr.x1 <= r.x0 + 2.0 and (bx is None or lr.x1 > bx):
                            best = min(best, max(0.0, r.x0 - lr.x1))
                    return best

                gl, gr = side_gap("L"), side_gap("R")
                b["side"] = "L" if gl + 6.0 < gr else ("R" if gr < 1e8 else "L")

        is_note = False
        if notes_anchor is not None and b["side"] == "R" and r.x0 < notes_anchor[0] <= r.x1 + 95.0 and r.y0 >= notes_anchor[1] - 4.0:
            intervening_r = [
                op for op in balloons
                if op is not b and r.x1 < op["rect"].x0 < notes_anchor[0] + 10.0 and abs((op["rect"].y0 + op["rect"].y1) / 2.0 - ym) <= 22.0
            ]
            if not intervening_r:
                near_txt = " ".join(
                    w[4] for w in words
                    if r.x1 + 2.0 <= w[0] <= notes_anchor[0] + 220.0 and r.y0 - 6.0 <= (w[1] + w[3]) / 2.0 <= r.y1 + 6.0
                )
                if re.search(r"[A-Za-z]{3,}", near_txt):
                    is_note = True
        b["is_note"] = is_note

    note_pills = sorted([b for b in balloons if b["is_note"]], key=lambda b: b["rect"].y0)

    out_balloons: list[dict[str, Any]] = []
    ocr_disagreements = 0
    disagreement_details: list[str] = []

    for b in balloons:
        r: pymupdf.Rect = b["rect"]
        ym = (r.y0 + r.y1) / 2.0
        side = b["side"]

        if b["is_note"]:
            idx = note_pills.index(b)
            ny0 = r.y0 - 6.0
            ny1 = note_pills[idx + 1]["rect"].y0 - 4.0 if idx + 1 < len(note_pills) else min(H - 40.0, r.y1 + 50.0)
            ny1 = min(ny1, ny0 + 70.0)
            note_words = [
                w for w in words
                if not _is_border_point((w[0] + w[2]) / 2.0, (w[1] + w[3]) / 2.0, W, H)
                and w[0] >= (notes_anchor[0] - 12.0 if notes_anchor else r.x1 + 2.0)
                and w[0] <= r.x1 + 650.0
                and ny0 <= (w[1] + w[3]) / 2.0 <= ny1
                and not any(pr.x0 <= (w[0] + w[2]) / 2.0 <= pr.x1 and pr.y0 - 2 <= (w[1] + w[3]) / 2.0 <= pr.y1 + 2 for pr in pill_rects)
                and w[4].upper() not in ("CHARACTERISTIC", "CHARACTERISTICS", "MINOR", "TOOLING", "SIGNIFICANT", "CRITICAL", "NOTES:", "NOTE:")
            ]
            note_words.sort(key=lambda w: (round((w[1] + w[3]) / 16.0), w[0]))
            kept_words: list[tuple] = []
            prev_y: float | None = None
            for w in note_words:
                wy = (w[1] + w[3]) / 2.0
                if prev_y is not None and wy - prev_y > 26.0:
                    break
                if len(kept_words) > 0 and w[4].upper() in ("KEY", "SC", "CC") and wy > 0.72 * H:
                    break
                kept_words.append(w)
                prev_y = wy
            raw_txt = " ".join(w[4] for w in kept_words).strip()
            norm_txt = _normalize_cad_text(raw_txt)
            bbox = (
                [
                    round(min(w[0] for w in kept_words), 2),
                    round(min(w[1] for w in kept_words), 2),
                    round(max(w[2] for w in kept_words) - min(w[0] for w in kept_words), 2),
                    round(max(w[3] for w in kept_words) - min(w[1] for w in kept_words), 2),
                ]
                if kept_words
                else [round(r.x1 + 5.0, 2), round(r.y0, 2), 120.0, round(r.height, 2)]
            )
            out_balloons.append({
                "balloon_number": b["balloon_number"],
                "classification": b["classification"],
                "kind": "note",
                "text_raw": raw_txt,
                "text_normalized": norm_txt,
                "bbox_pt": bbox,
                "parsed": _parse_callout_fields(norm_txt, "note"),
                "source": "auto",
            })
            continue

        limit_x = None
        for op in balloons:
            if op is b:
                continue
            orr = op["rect"]
            if abs((orr.y0 + orr.y1) / 2.0 - ym) <= 28.0:
                if side == "R" and orr.x0 >= r.x1 - 5.0:
                    limit_x = orr.x0 if limit_x is None else min(limit_x, orr.x0)
                elif side == "L" and orr.x1 <= r.x0 + 5.0:
                    limit_x = orr.x1 if limit_x is None else max(limit_x, orr.x1)

        target_pt = b["target_pt"]
        ax, ay = target_pt if target_pt is not None else ((r.x1 if side == "R" else r.x0), ym)

        matched_fcf = None
        best_fcf_dist = 1e9
        for fcf in fcfs:
            fr = fcf["rect"]
            dy = min(abs((fr.y0 + fr.y1) / 2.0 - ay), abs((fr.y0 + fr.y1) / 2.0 - ym))
            if dy > 20.0:
                continue
            if side == "R" and fr.x0 >= r.x1 - 8.0 and (limit_x is None or fr.x1 <= limit_x + 4.0):
                dist = math.hypot(max(0.0, fr.x0 - ax), (fr.y0 + fr.y1) / 2.0 - ay)
            elif side == "L" and fr.x1 <= r.x0 + 8.0 and (limit_x is None or fr.x0 >= limit_x - 4.0):
                dist = math.hypot(max(0.0, ax - fr.x1), (fr.y0 + fr.y1) / 2.0 - ay)
            else:
                continue
            if dist <= 80.0 and dist < best_fcf_dist:
                matched_fcf = fcf
                best_fcf_dist = dist

        if matched_fcf is not None:
            fr = matched_fcf["rect"]
            comps = matched_fcf["compartments"]
            sym = matched_fcf["symbol"]
            c1_txt = ""
            datums: list[str] = []
            mods: list[str] = []
            if len(comps) >= 2:
                c1r = comps[1]
                c1_words = [w for w in words if c1r.x0 <= (w[0] + w[2]) / 2.0 <= c1r.x1 and c1r.y0 - 3 <= (w[1] + w[3]) / 2.0 <= c1r.y1 + 3]
                c1_words.sort(key=lambda w: w[0])
                dia_syms = [
                    sy for sy in symbols
                    if sy["sym"] == "Ø" and c1r.x0 <= (sy["rect"].x0 + sy["rect"].x1) / 2.0 <= c1r.x1
                    and c1r.y0 <= (sy["rect"].y0 + sy["rect"].y1) / 2.0 <= c1r.y1
                ]
                has_dia = bool(dia_syms)
                c1_txt = " ".join(w[4] for w in c1_words).strip()

                mod_circles = [
                    d["rect"] for d in drs
                    if d["rect"].x0 >= c1r.x0 + 10.0 and d["rect"].x1 <= c1r.x1 - 1.0
                    and d["rect"].y0 >= c1r.y0 and d["rect"].y1 <= c1r.y1
                    and 10.0 <= d["rect"].width <= 20.0 and abs(d["rect"].width - d["rect"].height) <= 2.5
                ]

                if not re.search(r"\d", c1_txt):
                    # First try geometric CAD vector glyph decode ('0', '.', '1', ...)
                    vec_val = _decode_stroked_fcf_value(c1r, drs, symbols, mod_circles)
                    if vec_val:
                        c1_txt = vec_val
                    else:
                        mask_in_c1 = [sy["rect"] for sy in dia_syms] + mod_circles
                        inner = pymupdf.Rect(c1r.x0 + 2.5, c1r.y0 + 2.5, c1r.x1 - 2.5, c1r.y1 - 2.5)
                        ocr_c1 = _ocr_crop(page, inner, mask_rects=mask_in_c1, dpi=450)
                        ocr_c1_clean = re.sub(r"^\.\s*(\d+)", r"0.\1", ocr_c1.strip())
                        m_val = re.search(r"(\d+(?:[.,]\d+)?)", ocr_c1_clean)
                        if m_val:
                            c1_txt = m_val.group(1).replace(",", ".")
                if mod_circles:
                    mods.append("M")
                if has_dia and not c1_txt.startswith("Ø"):
                    c1_txt = f"Ø{c1_txt}"

            for dc in comps[2:]:
                dw = [w for w in words if dc.x0 - 2 <= (w[0] + w[2]) / 2.0 <= dc.x1 + 2 and dc.y0 - 3 <= (w[1] + w[3]) / 2.0 <= dc.y1 + 3]
                if dw:
                    datums.extend(w[4].strip() for w in sorted(dw, key=lambda w: w[0]))
                else:
                    inner_d = pymupdf.Rect(dc.x0 + 2.5, dc.y0 + 2.5, dc.x1 - 2.5, dc.y1 - 2.5)
                    odt = _ocr_crop(page, inner_d, dpi=400).strip()
                    if re.fullmatch(r"[A-Z]", odt):
                        datums.append(odt)

            mod_str = " " + " ".join(f"({m})" for m in mods) if mods else ""
            dat_str = " " + " ".join(datums) if datums else ""
            raw_txt = f"{sym} {c1_txt}{mod_str}{dat_str}".strip()
            norm_txt = _normalize_cad_text(raw_txt)
            m_val = re.search(r"(\d+(?:\.\d+)?)", norm_txt)
            gdt_info = {
                "symbol": sym,
                "value": float(m_val.group(1)) if m_val else None,
                "datums": datums,
                "modifiers": mods,
            }
            out_balloons.append({
                "balloon_number": b["balloon_number"],
                "classification": b["classification"],
                "kind": "gdt",
                "text_raw": raw_txt,
                "text_normalized": norm_txt,
                "bbox_pt": [round(fr.x0, 2), round(fr.y0, 2), round(fr.width, 2), round(fr.height, 2)],
                "parsed": _parse_callout_fields(norm_txt, "gdt", gdt_info),
                "source": "auto",
            })
            continue

        cand_lines: list[tuple[float, dict[str, Any]]] = []
        for ln in lines:
            lr: pymupdf.Rect = ln["rect"]
            if target_pt is not None and math.hypot(ax - (r.x0 + r.x1) / 2.0, ay - ym) > 60.0:
                dx = max(0.0, lr.x0 - ax, ax - lr.x1)
                dy = max(0.0, lr.y0 - ay, ay - lr.y1)
                dist = math.hypot(dx, dy)
                if dist <= 75.0:
                    cand_lines.append((dist, ln))
            else:
                if side == "R" and lr.x0 >= r.x1 - 5.0 and (limit_x is None or lr.x0 <= limit_x + 4.0):
                    dx = max(0.0, lr.x0 - r.x1)
                    dy = abs(ln["cy"] - ym)
                    if dy <= 24.0 and dx <= 240.0:
                        cand_lines.append((dx + 2.5 * dy, ln))
                elif side == "L" and lr.x1 <= r.x0 + 5.0 and (limit_x is None or lr.x1 >= limit_x - 4.0):
                    dx = max(0.0, r.x0 - lr.x1)
                    dy = abs(ln["cy"] - ym)
                    if dy <= 24.0 and dx <= 240.0:
                        cand_lines.append((dx + 2.5 * dy, ln))

        if not cand_lines:
            if target_pt is not None and math.hypot(ax - (r.x0 + r.x1) / 2.0, ay - ym) > 60.0:
                clip = pymupdf.Rect(max(0, ax - 70), max(0, ay - 28), min(W, ax + 70), min(H, ay + 28))
            elif side == "R":
                clip = pymupdf.Rect(r.x1 + 4, r.y0 - 14, min(W, r.x1 + 140), r.y1 + 14)
            else:
                clip = pymupdf.Rect(max(0, r.x0 - 140), r.y0 - 14, r.x0 - 4, r.y1 + 14)
            ocr_txt = _normalize_cad_text(_ocr_crop(page, clip, mask_rects=pill_rects))
            kind = _classify_kind(ocr_txt, False, False)
            out_balloons.append({
                "balloon_number": b["balloon_number"],
                "classification": b["classification"],
                "kind": kind,
                "text_raw": ocr_txt,
                "text_normalized": ocr_txt,
                "bbox_pt": [round(clip.x0, 2), round(clip.y0, 2), round(clip.width, 2), round(clip.height, 2)],
                "parsed": _parse_callout_fields(ocr_txt, kind),
                "source": "auto",
            })
            continue

        cand_lines.sort(key=lambda pair: pair[0])
        seed_line = cand_lines[0][1]
        cluster = _cluster_lines_near_anchor(lines, seed_line, symbols=symbols)
        raw_txt, crect = _assemble_line_cluster(cluster, symbols)
        norm_txt = _normalize_cad_text(raw_txt)
        kind = _classify_kind(norm_txt, False, False)
        parsed = _parse_callout_fields(norm_txt, kind)

        if abs(seed_line["dir"][0]) >= 0.9:
            pad_clip = pymupdf.Rect(max(0, crect.x0 - 4), max(0, crect.y0 - 4), min(W, crect.x1 + 4), min(H, crect.y1 + 4))
            ocr_check = _ocr_crop(page, pad_clip, mask_rects=pill_rects)
            ocr_nums = {float(m.replace(",", ".")) for m in re.findall(r"\d+(?:[.,]\d+)?", ocr_check)}
            vec_nom = parsed.get("nominal")
            if vec_nom is not None and ocr_nums:
                if not any(abs(v - vec_nom) <= 0.05 for v in ocr_nums):
                    ocr_disagreements += 1
                    disagreement_details.append(f"#{b['balloon_number']}: vec='{norm_txt}' ({vec_nom}) vs crop_ocr='{ocr_check}' ({sorted(ocr_nums)})")

        out_balloons.append({
            "balloon_number": b["balloon_number"],
            "classification": b["classification"],
            "kind": kind,
            "text_raw": raw_txt,
            "text_normalized": norm_txt,
            "bbox_pt": [round(crect.x0, 2), round(crect.y0, 2), round(crect.width, 2), round(crect.height, 2)],
            "parsed": parsed,
            "source": "auto",
        })

    # Final guard: ensure duplicate GT rows are never emitted
    uniq_out_balloons: list[dict[str, Any]] = []
    for ob in out_balloons:
        if any(
            str(ob["balloon_number"]) == str(eb["balloon_number"])
            and (
                _bbox_xywh_iou(ob["bbox_pt"], eb["bbox_pt"]) > 0.85
                or (ob["kind"] == eb["kind"] and ob["text_normalized"] == eb["text_normalized"])
            )
            for eb in uniq_out_balloons
        ):
            continue
        uniq_out_balloons.append(ob)
    out_balloons = uniq_out_balloons

    gt = {
        "drawing_file": pdf_path.name,
        "md5": _md5_file(pdf_path),
        "family": "nsk_customer",
        "page_size_pt": [round(W, 2), round(H, 2)],
        "unit": unit,
        "part_class": "machined_component",
        "ocr_disagreement_count": ocr_disagreements,
        "ocr_disagreements": disagreement_details,
        "balloons": out_balloons,
    }

    if overlay_dir is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)
        dpi = 150
        scale = dpi / 72.0
        pix = page.get_pixmap(dpi=dpi)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
        if pix.n == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        b_map = {str(b["balloon_id_str"]): b for b in balloons}
        for item in out_balloons:
            bid = str(item["balloon_number"])
            bx, by, bw, bh = item["bbox_pt"]
            x0, y0, x1, y1 = int(bx * scale), int(by * scale), int((bx + bw) * scale), int((by + bh) * scale)
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 80, 0), 2)
            pb = b_map.get(bid)
            if pb:
                pr = pb["rect"]
                px0, py0, px1, py1 = int(pr.x0 * scale), int(pr.y0 * scale), int(pr.x1 * scale), int(pr.y1 * scale)
                cv2.rectangle(img, (px0, py0), (px1, py1), (0, 170, 0), 2)
                cv2.line(img, ((px0 + px1) // 2, (py0 + py1) // 2), ((x0 + x1) // 2, (y0 + y1) // 2), (0, 140, 255), 1)
            lbl = f"#{bid} {item['kind']}: {item['text_normalized'][:32]}"
            cv2.putText(img, lbl, (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 30, 30), 1, cv2.LINE_AA)
        out_img = overlay_dir / f"{pdf_path.stem}_gt_overlay.png"
        cv2.imwrite(str(out_img), img)

    return gt


def main() -> None:
    parser = argparse.ArgumentParser(description="Build auto ground-truth JSONs from private customer vector PDFs.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/NSKManufacturing"))
    parser.add_argument("--ids-file", type=Path, default=Path("training/ground_truth_ids.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("tests/ground_truth"))
    parser.add_argument("--overlay-dir", type=Path, default=Path("training/reports/overlays"))
    args = parser.parse_args()

    ids = [ln.strip() for ln in args.ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for fname in ids:
        pdf_path = args.raw_dir / fname
        if not pdf_path.exists():
            print(f"[SKIP] Missing: {pdf_path}")
            continue
        gt = build_gt_for_pdf(pdf_path, overlay_dir=args.overlay_dir)
        out_json = args.out_dir / f"{pdf_path.stem}.json"
        out_json.write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] {fname} -> {len(gt['balloons'])} balloons, ocr_disagreements={gt['ocr_disagreement_count']}")
        for d in gt["ocr_disagreements"]:
            print("     disagree:", d)


if __name__ == "__main__":
    main()
