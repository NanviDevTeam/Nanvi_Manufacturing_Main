"""Stage 2 Drawing Layout & Title Block Analyzer.

Uses OpenCV ruled-grid/contour analysis, spatial token clustering, text-label
classification, and optional YOLO detections (as an extra signal only) to
dynamically segment unseen engineering drawings without hard-coded coordinates:
- Title Block (+ metadata extraction & Stage 1 general tolerance parsing)
- Revision Table
- Notes Area + numbered NOTES extraction
- Orthographic / Section / Detail / Isometric Views (isometric flagged to ignore)
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from .parser import parse_general_tolerance

logger = logging.getLogger(__name__)

# Keywords used for structural block scoring (completely general across standards)
_TITLE_BLOCK_KEYWORDS = (
    "TITLE", "SCALE", "DRAWN", "CHECKED", "APPROVED", "MATERIAL", "MATL", "MAT'L",
    "FINISH", "COATING", "DWG", "DRAWING", "PART", "WEIGHT", "MASS", "UNIT", "UNITS",
    "THIRD ANGLE", "FIRST ANGLE", "PROJECTION", "SHEET", "TOLERANCE", "UNLESS",
    "SIZE", "DATE", "DO NOT SCALE", "SOLIDWORKS", "AUTOCAD", "INVENTOR", "CREO",
    "BENENNUNG", "TEIL-NR", "PART-NR", "BLATT", "MASZSTAB", "GEWICHT", "WERKSTOFF",
    "ALLGEMEINTOLERANZEN", "ANSICHTEN", "ISO-E", "ISO-A", "NICHT ABMESSEN", "DATEINAME",
)
_REVISION_KEYWORDS = (
    "REVISION", "REVISIONS", "REV", "ECN", "ECO", "ECR", "DESCRIPTION", "ZONE", "CHG",
    "RELEASE", "RELEASED", "BY", "DATE", "APPROVED", "APPD", "CHK", "DRN", "ISSUED",
    "OBSOLETE", "ALTERATION", "SIGN", "PREPARED",
)
_LEGEND_KEYWORDS = (
    "KEY CHARACTERISTIC", "CRITICAL CHARACTERISTIC", "SIGNIFICANT CHARACTERISTIC",
    "SPECIAL CHARACTERISTIC", "MINOR CHARACTERISTIC", "MAJOR CHARACTERISTIC",
    "TOOLING CHARACTERISTIC", "SAFETY CHARACTERISTIC",
)
_PART_TABLE_KEYWORDS = (
    "PART NO", "PART NUMBER", "PARTS LIST", "BILL OF MATERIALS", "BOM",
    "COMMENTS", "ITEM NO", "QTY", "DESCRIPTION", "THREAD",
)
_NOTES_KEYWORDS = (
    "NOTES", "GENERAL NOTES", "UNLESS OTHERWISE SPECIFIED", "MATERIAL",
    "REMOVE ALL BURRS", "BREAK SHARP EDGES", "SURFACE FINISH", "HEAT TREAT",
    "ISO 2768", "TOLERANZKLASSE", "PLACE", "ANGULAR",
)


@dataclass
class TitleBlockMetadata:
    """Metadata fields extracted from title block and general notes."""

    material: str | None = None
    finish: str | None = None
    scale: str | None = None
    projection: str | None = None
    units: str | None = None
    drawing_number: str | None = None
    revision: str | None = None
    weight: str | None = None
    general_tolerance_text: str | None = None
    general_tolerance: dict[str, Any] | None = None
    general_tolerance_status: str = "none"  # applied | class_missing | none

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LayoutView:
    """Detected drawing view region and classification."""

    id: int
    view_type: str  # front | side | top | bottom | section | detail | isometric | view
    label: str
    bbox: list[int]
    ignore_for_inspection: bool = False
    source: str = "contour_rules"
    oblique_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Geometry & Ruled-Table Helpers
# ---------------------------------------------------------------------------

def _bbox_center(b: list[int]) -> tuple[float, float]:
    return b[0] + b[2] / 2.0, b[1] + b[3] / 2.0


def _pt_in_bbox(cx: float, cy: float, b: list[int], pad: int = 0) -> bool:
    return (b[0] - pad) <= cx <= (b[0] + b[2] + pad) and (b[1] - pad) <= cy <= (b[1] + b[3] + pad)


def _iou(a: list[int], b: list[int]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[0] + a[2], b[0] + b[2])
    y1 = min(a[1] + a[3], b[1] + b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / float(max(union, 1))


def _union_boxes(boxes: list[list[int]]) -> list[int]:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]


def _group_tokens_into_lines(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group word/callout tokens into ordered horizontal lines without altering token texts."""
    if not tokens:
        return []
    sorted_toks = sorted(tokens, key=lambda t: (t["bbox"][1], t["bbox"][0]))
    lines: list[dict[str, Any]] = []
    for tok in sorted_toks:
        txt = str(tok.get("text", "")).strip()
        if not txt:
            continue
        bx, by, bw, bh = tok["bbox"]
        cy = by + bh / 2.0
        placed = False
        for ln in reversed(lines):
            lx, ly, lw, lh = ln["bbox"]
            lcy = ly + lh / 2.0
            if abs(cy - lcy) <= max(6.0, 0.50 * min(bh, lh)):
                # Same visual row — tight word spacing so we never jump across columns, border ticks, or pills
                gap = bx - (lx + lw)
                if -0.4 * min(bh, lh, 40) <= gap <= max(36, int(1.15 * min(bh, lh, 38))):
                    ln["tokens"].append(tok)
                    ln["bbox"] = _union_boxes([ln["bbox"], [bx, by, bw, bh]])
                    placed = True
                    break
        if not placed:
            lines.append({"tokens": [tok], "bbox": [bx, by, bw, bh]})

    for ln in lines:
        ln["tokens"].sort(key=lambda t: t["bbox"][0])
        ln["text"] = " ".join(str(t["text"]).strip() for t in ln["tokens"])
    lines.sort(key=lambda ln: (ln["bbox"][1], ln["bbox"][0]))
    return lines


def _detect_sheet_and_tables(gray: np.ndarray) -> tuple[list[int], list[list[int]]]:
    """Detect outer drawing frame border and rectangular ruled table boxes via OpenCV morphology."""
    H, W = gray.shape[:2]
    sc = min(1.0, 1600.0 / max(H, W))
    work = gray if sc >= 0.96 else cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    wh, ww = work.shape[:2]

    binary = cv2.adaptiveThreshold(
        work, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )

    h_len = max(25, ww // 28)
    v_len = max(25, wh // 28)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))

    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    # First locate full-sheet frame contours on the raw line union
    full_grid = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    frame_cnts, _ = cv2.findContours(full_grid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    inv_sc = 1.0 / sc

    sheet_border: list[int] | None = None
    best_inner_area = 1e18
    for c in frame_cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        area_ratio = (bw * bh) / float(max(ww * wh, 1))
        if area_ratio >= 0.65 and bw > 0.72 * ww and bh > 0.68 * wh:
            # Prefer innermost page frame so border zone ruler ticks are trimmed out
            if bw * bh < best_inner_area:
                best_inner_area = bw * bh
                sheet_border = [
                    int(round(x * inv_sc)),
                    int(round(y * inv_sc)),
                    int(round(bw * inv_sc)),
                    int(round(bh * inv_sc)),
                ]

    # Strip sheet-spanning outer border lines (>65% width/height) so corner tables separate cleanly
    h_frame_only = cv2.morphologyEx(h_lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(50, int(0.62 * ww)), 1)))
    v_frame_only = cv2.morphologyEx(v_lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(50, int(0.62 * wh)))))
    h_tbl = cv2.subtract(h_lines, cv2.dilate(h_frame_only, np.ones((5, 5), np.uint8)))
    v_tbl = cv2.subtract(v_lines, cv2.dilate(v_frame_only, np.ones((5, 5), np.uint8)))
    tbl_grid = cv2.dilate(cv2.bitwise_or(h_tbl, v_tbl), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    cnts, _ = cv2.findContours(tbl_grid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # Also include RETR_CCOMP / inner cells from full_grid so corner tables attached to frame still appear
    cnts2, _ = cv2.findContours(full_grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    tables: list[list[int]] = []
    for c in list(cnts) + list(cnts2):
        x, y, bw, bh = cv2.boundingRect(c)
        area_ratio = (bw * bh) / float(max(ww * wh, 1))
        if (
            0.003 <= area_ratio <= 0.28
            and bw >= 0.05 * ww
            and bh >= 0.02 * wh
            and not (bw > 0.42 * ww and bh > 0.42 * wh)
        ):
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.03 * peri, True)
            if len(approx) <= 10:
                tables.append([
                    int(round(x * inv_sc)),
                    int(round(y * inv_sc)),
                    int(round(bw * inv_sc)),
                    int(round(bh * inv_sc)),
                ])

    if sheet_border is None:
        sheet_border = [0, 0, int(W), int(H)]

    # Group nearby/touching table cells into composite table blocks without fusing distant view frames
    merged_tables = _cluster_touching_boxes(
        tables,
        gap=max(6, int(0.004 * max(W, H))),
        max_w=int(0.62 * W),
        max_h=int(0.42 * H),
    )
    return sheet_border, merged_tables


def _cluster_touching_boxes(
    boxes: list[list[int]],
    gap: int,
    max_w: int | None = None,
    max_h: int | None = None,
) -> list[list[int]]:
    """Merge boxes that overlap or sit within `gap` pixels (groups multi-cell tables)."""
    if not boxes:
        return []
    # Deduplicate near-identical boxes first
    unique: list[list[int]] = []
    for b in sorted(boxes, key=lambda r: -(r[2] * r[3])):
        if not any(_iou(b, u) > 0.85 for u in unique):
            unique.append(b)

    clusters = list(unique)
    changed = True
    while changed:
        changed = False
        new_clusters: list[list[int]] = []
        used = [False] * len(clusters)
        for i in range(len(clusters)):
            if used[i]:
                continue
            cur = list(clusters[i])
            used[i] = True
            for j in range(i + 1, len(clusters)):
                if used[j]:
                    continue
                other = clusters[j]
                if (
                    cur[0] - gap <= other[0] + other[2]
                    and other[0] - gap <= cur[0] + cur[2]
                    and cur[1] - gap <= other[1] + other[3]
                    and other[1] - gap <= cur[1] + cur[3]
                ):
                    # Avoid merging two large distant containers into half the sheet
                    cand = _union_boxes([cur, other])
                    size_ok = (max_w is None or cand[2] <= max_w) and (max_h is None or cand[3] <= max_h)
                    if size_ok and cand[2] * cand[3] <= 1.8 * (cur[2] * cur[3] + other[2] * other[3]):
                        cur = cand
                        used[j] = True
                        changed = True
            new_clusters.append(cur)
        clusters = new_clusters
    return clusters


# ---------------------------------------------------------------------------
# Region Identification: Title Block, Revision Table, Notes Area
# ---------------------------------------------------------------------------

def _score_tokens_in_box(
    box: list[int],
    tokens: list[dict[str, Any]],
    keywords: tuple[str, ...],
) -> tuple[int, list[dict[str, Any]]]:
    inside = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), box, pad=6)]
    blob = " ".join(str(t["text"]).upper() for t in inside)
    hits = sum(1 for kw in keywords if kw in blob)
    return hits, inside


def _detect_title_block(
    W: int,
    H: int,
    tables: list[list[int]],
    tokens: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    yolo_detections: list[dict[str, Any]] | None = None,
    excluded_inner_boxes: list[list[int]] | None = None,
) -> tuple[list[int] | None, list[dict[str, Any]]]:
    """Locate the Title Block via ruled table scoring, keyword density, or YOLO signal."""
    best_score = -1.0
    best_box: list[int] | None = None
    best_tokens: list[dict[str, Any]] = []
    inner_excl = excluded_inner_boxes or []
    has_outer_pymupdf = any(
        t.get("source") in ("pymupdf", "dxf") and not any(_pt_in_bbox(*_bbox_center(t["bbox"]), eb, pad=2) for eb in inner_excl)
        for t in tokens
    )

    yolo_tb_boxes = [
        [int(d["box"][0]), int(d["box"][1]), int(d["box"][2] - d["box"][0]), int(d["box"][3] - d["box"][1])]
        for d in (yolo_detections or [])
        if any(k in str(d.get("class", "")).lower() for k in ("title", "block")) and len(d.get("box", [])) == 4
    ]

    for tbl in tables:
        area_frac = (tbl[2] * tbl[3]) / float(max(W * H, 1))
        if area_frac > 0.28 or (tbl[3] > 0.45 * H and tbl[2] > 0.42 * W):
            continue
        # Never pick a sub-table strictly inside a nested/embedded image region as the outer title block
        if inner_excl and any(
            _pt_in_bbox(*_bbox_center(tbl), eb, pad=4) and tbl[2] <= eb[2] + 16 and tbl[3] <= eb[3] + 16
            for eb in inner_excl
        ):
            continue
        hits, inside = _score_tokens_in_box(tbl, tokens, _TITLE_BLOCK_KEYWORDS)
        has_yolo = any(_iou(tbl, yb) > 0.3 for yb in yolo_tb_boxes)
        if hits == 0 and not has_yolo:
            continue
        blob_u = " ".join(str(t["text"]).upper() for t in inside)
        # Skip standalone PART NO. / COMMENTS / BOM variant tables so they do not pose as title blocks
        if (
            not has_yolo
            and re.search(r"\b(?:PART\s*NO\.?|COMMENTS|ITEM\s*NO\.?|QTY)\b", blob_u)
            and hits < 3
            and not any(k in blob_u for k in ("SCALE", "MATERIAL", "PROJECTION", "TOLERANCE", "DRAWN", "FINISH"))
        ):
            continue
        if hits < 2 and not has_yolo:
            continue
        cx, cy = _bbox_center(tbl)
        # Prefer tables anchored near bottom or right perimeter (soft prior, never fixed box)
        edge_bonus = 0.0
        if cy > 0.55 * H:
            edge_bonus += 1.5
        if cx > 0.45 * W:
            edge_bonus += 1.5
        pymupdf_bonus = 2.0 if (has_outer_pymupdf and any(t.get("source") in ("pymupdf", "dxf") for t in inside)) else 0.0
        yolo_bonus = 3.0 if any(_iou(tbl, yb) > 0.25 for yb in yolo_tb_boxes) else 0.0
        score = hits * 2.5 + min(3.0, len(inside) * 0.12) + edge_bonus + pymupdf_bonus + yolo_bonus
        if score > best_score:
            best_score = score
            best_box = tbl
            best_tokens = inside

    # Expand best_box to include any directly adjacent/overlapping ruled cells of the same title-block grid
    if best_box is not None:
        gap = max(16, int(0.018 * max(W, H)))
        _tb_spec_up_rx = re.compile(
            r"\b(?:GENERAL\s+TOLERANC|ALLGEMEINTOLERANZ|ISO\s*2768|MATERIAL|WERKSTOFF|MAT['’]?L|WEIGHT|GEWICHT|MASS|FINISH|DO\s+NOT\s+SCALE|NICHT\s+ABMESSEN|THIRD\s+ANGLE|FIRST\s+ANGLE|ISO-[EA])\b",
            re.I,
        )
        _tb_rev_stop_rx = re.compile(
            r"\b(?:REVISIONS?|MODIFICATION|ÄNDERUNG|AENDERUNG|OBSOLETE|EC[RNO]#?|UPDATED|ADDED|REMOVED|WAS|DIM#|ALT|SERIAL\s+PRODUCTION\s+RELEASE)\b",
            re.I,
        )
        _tb_strong_cell_rx = re.compile(
            r"\b(?:TEIL[\s\-]*NR|PART[\s\-]*NR|BENENNUNG|BLATT|SHEET|MASZSTAB|SCALE|GEWICHT|WEIGHT|WERKSTOFF|MATERIAL|DATEINAME|FILE\s*NAME|ALLGEMEINTOLERANZ|GENERAL\s+TOLERANC|ISO-[EA]|DO\s+NOT\s+SCALE|NICHT\s+ABMESSEN|POWER\s+TRANSMISSION|CAD\b)\b",
            re.I,
        )
        expanded = list(best_box)
        changed = True
        while changed:
            changed = False
            for tbl in tables:
                if inner_excl and any(
                    _pt_in_bbox(*_bbox_center(tbl), eb, pad=4) and tbl[2] <= eb[2] + 16 and tbl[3] <= eb[3] + 16
                    for eb in inner_excl
                ):
                    continue
                if (
                    expanded[0] - gap <= tbl[0] + tbl[2]
                    and tbl[0] - gap <= expanded[0] + expanded[2]
                    and expanded[1] - gap <= tbl[1] + tbl[3]
                    and tbl[1] - gap <= expanded[1] + expanded[3]
                ):
                    cand = _union_boxes([expanded, tbl])
                    if (
                        (cand[2] * cand[3]) / float(max(W * H, 1)) <= 0.28
                        and cand[3] <= 0.45 * H
                        and cand != expanded
                    ):
                        # Absorb adjacent cells in the lower/right TB corner, or column-aligned TB spec rows immediately above/below
                        h_cell, inside_c = _score_tokens_in_box(tbl, tokens, _TITLE_BLOCK_KEYWORDS)
                        c_blob = " ".join(str(t.get("text", "")).upper() for t in inside_c)
                        if not inside_c and tbl[3] > 0.22 * H:
                            # Do not swallow large blank approval/form grids above the title block
                            continue
                        if re.search(r"\bAPPROVAL\b", c_blob) and not _tb_strong_cell_rx.search(c_blob):
                            continue
                        aligned_above = (
                            tbl[1] < expanded[1]
                            and tbl[1] + tbl[3] >= expanded[1] - gap
                            and tbl[0] >= expanded[0] - max(28, int(0.018 * W))
                            and (tbl[0] + tbl[2]) <= (expanded[0] + expanded[2]) + max(28, int(0.018 * W))
                            and bool(_tb_spec_up_rx.search(c_blob) or re.search(r"\b(?:DO\s+NOT\s+SCALE|NICHT\s+ABMESSEN|POWER\s+TRANSMISSION|PROPRIETARY|FILE\s+NAME|DATEINAME)\b", c_blob))
                            and not _tb_rev_stop_rx.search(c_blob)
                        )
                        aligned_below = (
                            tbl[1] >= expanded[1] + expanded[3] - 6
                            and tbl[1] <= expanded[1] + expanded[3] + gap
                            and tbl[0] >= expanded[0] - max(28, int(0.018 * W))
                            and (tbl[0] + tbl[2]) <= (expanded[0] + expanded[2]) + max(28, int(0.018 * W))
                            and bool(h_cell >= 2 or _tb_strong_cell_rx.search(c_blob))
                        )
                        if (h_cell >= 2 and not _tb_rev_stop_rx.search(c_blob)) or aligned_above or aligned_below or (
                            tbl[1] >= expanded[1] - gap and tbl[0] >= expanded[0] - gap and tbl[1] + tbl[3] <= expanded[1] + expanded[3] + gap
                        ):
                            expanded = cand
                            changed = True
        # Second pass: absorb borderless/split TB metadata rows (WEIGHT, GENERAL TOLERANCES, SCALE, MATERIAL, DO NOT SCALE)
        # and aligned header boxes directly above `expanded` inside the same X column, stopping cleanly before revision rows.
        x_pad_tb = max(28, int(0.018 * W))
        col_x0_tb = expanded[0] - x_pad_tb
        col_x1_tb = expanded[0] + expanded[2] + x_pad_tb
        max_up_gap = max(65, int(0.055 * H))
        max_total_up = max(140, int(0.16 * H))
        orig_y0 = expanded[1]
        up_rows = sorted(
            [
                ln
                for ln in lines
                if ln["bbox"][1] + ln["bbox"][3] <= expanded[1] + 6
                and ln["bbox"][1] >= expanded[1] - max_total_up
                and ln["bbox"][0] >= col_x0_tb
                and (ln["bbox"][0] + ln["bbox"][2]) <= col_x1_tb
            ],
            key=lambda r: -(r["bbox"][1] + r["bbox"][3]),
        )
        # Include column-aligned tables directly above (even across open ruled spec cells)
        up_blocks: list[tuple[int, int, list[int], str]] = []
        for ln in up_rows:
            up_blocks.append((ln["bbox"][1], ln["bbox"][1] + ln["bbox"][3], list(ln["bbox"]), str(ln.get("text", ""))))
        for tbl in tables:
            if (
                tbl[1] + tbl[3] <= expanded[1] + 6
                and tbl[1] >= expanded[1] - max_total_up
                and tbl[0] >= col_x0_tb
                and (tbl[0] + tbl[2]) <= col_x1_tb
            ):
                _, t_toks = _score_tokens_in_box(tbl, tokens, _TITLE_BLOCK_KEYWORDS)
                t_blob = " ".join(str(t.get("text", "")) for t in t_toks)
                up_blocks.append((tbl[1], tbl[1] + tbl[3], list(tbl), t_blob))
        up_blocks.sort(key=lambda it: -it[1])

        tb_extra_stop_rx = re.compile(
            r"\b(?:MODIFICATION|REV(?:ISION)?\.?|ECR|ECN|ALTERATION|CHANGE\s+NOTE|CHAMFER\s+UPDATED|PRODUCTION\s+RELEASE)\b",
            re.I,
        )
        tb_spec_extra_rx = re.compile(
            r"\b(?:WEIGHT|GENERAL\s+TOLERANCE|DIN\s+ISO|ISO\s+2768|SCALE|MATERIAL|FILE\s+NAME|DO\s+NOT\s+SCALE|CAD\b|POWER\s+TRANSMISSION|DIVISION\b|PROJECTION|ANGLE\s+PROJECTION)\b",
            re.I,
        )
        # Scan contiguous vertical rows upward
        row_buckets: dict[int, list[tuple[int, int, list[int], str]]] = {}
        for by0, by1, bbx, btxt in up_blocks:
            row_buckets.setdefault(int(round(by0 / 16.0)), []).append((by0, by1, bbx, btxt))
        for bkey in sorted(row_buckets.keys(), reverse=True):
            grp = row_buckets[bkey]
            gy0 = min(g[0] for g in grp)
            gy1 = max(g[1] for g in grp)
            if gy0 >= expanded[1] - 4:
                continue
            if expanded[1] - gy1 > max_up_gap:
                break
            if orig_y0 - gy0 > max_total_up:
                break
            grp_blob = " ".join(g[3] for g in grp)
            if _tb_rev_stop_rx.search(grp_blob) or tb_extra_stop_rx.search(grp_blob):
                break
            has_tb_cue = bool(_tb_spec_up_rx.search(grp_blob) or tb_spec_extra_rx.search(grp_blob))
            has_rev_num_row = bool(re.search(r"\b\d{2}\.\d{2}\.\d{2}\b", grp_blob))
            if has_rev_num_row and not has_tb_cue:
                break
            if has_tb_cue:
                cand_u = _union_boxes([expanded] + [g[2] for g in grp])
                if (cand_u[2] * cand_u[3]) / float(max(W * H, 1)) <= 0.28 and cand_u[3] <= 0.45 * H:
                    expanded = cand_u
        # If the top of `expanded` fused with revision-log rows (e.g. MODIFICATION / ÄNDERUNG / SERIAL PRODUCTION RELEASE)
        # sitting directly above CAD/Company/Scale/Material TB rows, trim the top edge down to the TB boundary.
        _split_rev_rx = re.compile(
            r"\b(?:REVISIONS?|MODIFICATION|ÄNDERUNG|AENDERUNG|EC[RNO]\s*#?|SERIAL\s+PRODUCTION\s+RELEASE)\b",
            re.I,
        )
        _split_tb_rx = re.compile(
            r"\b(?:CAD\b|DO\s+NOT\s+SCALE|NICHT\s+ABMESSEN|POWER\s+TRANSMISSION|MASZSTAB|SCALE\b|GEWICHT|WEIGHT\b|"
            r"WERKSTOFF|MATERIAL\b|DATEINAME|FILE\s*NAME|TEIL[\s\-]*NR|PART[\s\-]*NR|BENENNUNG|BLATT|SHEET|ISO-[EA])\b",
            re.I,
        )
        exp_lines = [ln for ln in lines if _pt_in_bbox(*_bbox_center(ln["bbox"]), expanded, pad=4)]
        rev_top_ys = [ln["bbox"][1] + ln["bbox"][3] for ln in exp_lines if _split_rev_rx.search(ln["text"]) and not _split_tb_rx.search(ln["text"])]
        tb_spec_ys = [ln["bbox"][1] for ln in exp_lines if _split_tb_rx.search(ln["text"]) and not _split_rev_rx.search(ln["text"])]
        if rev_top_ys and tb_spec_ys:
            max_rev_hdr_y1 = max(rev_top_ys)
            min_tb_spec_y0 = min((y for y in tb_spec_ys if y > max_rev_hdr_y1), default=None)
            if min_tb_spec_y0 is not None and min_tb_spec_y0 > expanded[1] + 20:
                split_y = max(expanded[1], min_tb_spec_y0 - 8)
                new_h = (expanded[1] + expanded[3]) - split_y
                if new_h >= 80:
                    expanded = [expanded[0], split_y, expanded[2], new_h]

        best_box = expanded
        best_tokens = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), best_box, pad=6)]

    # Fallback for borderless drawings: cluster lines in bottom margin band or distinctly title-block fields
    # (never grab middle-sheet NOTES blocks that happen to contain MATERIAL/FINISH/TOLERANCE/WEIGHT)
    if best_box is None:
        _strict_tb_kws = (
            "TITLE", "SCALE", "DRAWN", "CHECKED", "APPROVED", "DWG NO", "DRAWING NUMBER",
            "THIRD ANGLE", "FIRST ANGLE", "PROJECTION", "SHEET", "DO NOT SCALE",
            "SOLIDWORKS", "AUTOCAD", "INVENTOR", "CREO",
        )
        tb_lines = [
            ln for ln in lines
            if (
                (_bbox_center(ln["bbox"])[1] > 0.74 * H and sum(1 for kw in _TITLE_BLOCK_KEYWORDS if kw in ln["text"].upper()) >= 1)
                or (_bbox_center(ln["bbox"])[1] > 0.65 * H and sum(1 for kw in _strict_tb_kws if kw in ln["text"].upper()) >= 1)
            )
            and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), eb, pad=2) for eb in inner_excl)
            and not re.match(r"^(?:GENERAL\s+)?NOTES\s*[:.]?$", ln["text"].strip(), re.I)
            and not re.match(r"^[ODQ]?WEIGHT\s*[:.].*\bAPPROX\b", ln["text"].strip(), re.I)
        ]
        if len(tb_lines) >= 2:
            best_box = _union_boxes([ln["bbox"] for ln in tb_lines])
            pad = max(10, int(0.01 * max(W, H)))
            best_box = [
                max(0, best_box[0] - pad),
                max(0, best_box[1] - pad),
                min(W - max(0, best_box[0] - pad), best_box[2] + 2 * pad),
                min(H - max(0, best_box[1] - pad), best_box[3] + 2 * pad),
            ]
            best_tokens = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), best_box, pad=6)]

    return best_box, best_tokens


def _refine_revision_box_to_ruled_grid(
    box: list[int],
    gray: np.ndarray,
    W: int,
    H: int,
    tokens: list[dict[str, Any]],
) -> list[int]:
    """Shrink a candidate revision/approval table box strictly to its dense ruled horizontal+vertical grid."""
    bx, by, bw, bh = [int(v) for v in box[:4]]
    x0, y0 = max(0, bx), max(0, by)
    x1, y1 = min(W, bx + bw), min(H, by + bh)
    if x1 - x0 < 60 or y1 - y0 < 40:
        return [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]

    sub = gray[y0:y1, x0:x1]
    _, bin_sub = cv2.threshold(sub, 212, 255, cv2.THRESH_BINARY_INV)
    h_klen = max(55, min(int(0.28 * (x1 - x0)), int(0.06 * W)))
    h_mask = cv2.morphologyEx(bin_sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_klen, 1)))

    # Detect individual horizontal row lines (rows with wide ink coverage)
    row_sum = np.sum(h_mask > 0, axis=1)
    min_line_px = max(55, int(0.20 * (x1 - x0)))
    line_ys: list[int] = []
    cur_band: list[int] = []
    for ri in range(len(row_sum)):
        if row_sum[ri] >= min_line_px:
            cur_band.append(ri)
        elif cur_band:
            line_ys.append(int(round(sum(cur_band) / len(cur_band))))
            cur_band = []
    if cur_band:
        line_ys.append(int(round(sum(cur_band) / len(cur_band))))

    if len(line_ys) < 3:
        return [x0, y0, x1 - x0, y1 - y0]

    # Count how many distinct horizontal grid lines pass over each column dx
    h_count = np.zeros(x1 - x0, dtype=np.int32)
    for ly in line_ys:
        band = h_mask[max(0, ly - 2) : min(y1 - y0, ly + 3), :]
        if band.size > 0:
            h_count += (np.max(band, axis=0) > 0).astype(np.int32)

    peak_h = int(np.max(h_count))
    if peak_h < 3:
        return [x0, y0, x1 - x0, y1 - y0]

    grid_thresh = max(3, int(round(0.45 * peak_h)))
    # Find contiguous x-intervals having dense parallel horizontal rows
    dense_runs: list[tuple[int, int]] = []
    start_dx: int | None = None
    gap_tol = 6
    last_on = -100
    for dx in range(len(h_count)):
        if h_count[dx] >= grid_thresh:
            if start_dx is None:
                start_dx = dx
            last_on = dx
        elif start_dx is not None and (dx - last_on) > gap_tol:
            if last_on - start_dx >= max(80, int(0.06 * W)):
                dense_runs.append((start_dx, last_on + 1))
            start_dx = None
    if start_dx is not None and last_on - start_dx >= max(80, int(0.06 * W)):
        dense_runs.append((start_dx, last_on + 1))

    if not dense_runs:
        return [x0, y0, x1 - x0, y1 - y0]

    # Score each dense grid run by revision keyword tokens inside it (and prefer right-side grid)
    best_run = dense_runs[0]
    best_r_score = -1.0
    for rx0, rx1 in dense_runs:
        abs_box = [x0 + rx0, y0, rx1 - rx0, y1 - y0]
        hits_r, in_r = _score_tokens_in_box(abs_box, tokens, _REVISION_KEYWORDS)
        r_score = hits_r * 3.0 + (rx1 - rx0) * 0.002 + (2.0 if (x0 + rx1) >= 0.72 * W else 0.0)
        if r_score > best_r_score:
            best_r_score = r_score
            best_run = (rx0, rx1)

    gx0 = x0 + best_run[0]
    gx1 = x0 + best_run[1]
    gw_dense = max(1, gx1 - gx0)

    # Tighten y-extent to horizontal ruled lines that actually span >= 55% of the dense grid column width
    span_ys: list[int] = []
    for ly in line_ys:
        band = h_mask[max(0, ly - 2) : min(y1 - y0, ly + 3), best_run[0] : best_run[1]]
        if band.size > 0:
            cov = float(np.mean(np.max(band, axis=0) > 0))
            if cov >= 0.55:
                span_ys.append(ly)

    if len(span_ys) >= 2:
        gy0 = y0 + max(0, span_ys[0] - 4)
        gy1 = min(H, y0 + span_ys[-1] + 4)
    else:
        gy0, gy1 = y0, y1

    # Check if dimension callouts / pill numbers sit in an un-gridded margin (e.g. if grid shrunk or callout sits outside)
    # Exclude thin protrusion left of a vertical column divider if it carries isolated callouts/pills
    v_klen = max(45, min(int(0.22 * max(1, gy1 - gy0)), int(0.045 * H)))
    v_mask = cv2.morphologyEx(bin_sub[max(0, gy0 - y0) : max(1, gy1 - y0), best_run[0] : best_run[1]], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_klen)))
    v_cols = np.where(np.sum(v_mask > 0, axis=0) >= max(45, int(0.28 * max(1, gy1 - gy0))))[0]
    if len(v_cols) > 0:
        # Snap left border to first structural vertical wall near best_run[0]
        left_v = int(v_cols[0])
        if 0 <= left_v <= int(0.10 * gw_dense):
            gx0 = max(0, gx0 + left_v - 2)

    return [int(gx0), int(gy0), max(1, int(gx1 - gx0)), max(1, int(gy1 - gy0))]


def _revision_box_overlaps_callouts_or_pills(
    box: list[int],
    gray: np.ndarray,
    tokens: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Find dimension callouts or balloon-like pill tokens inside `box` that sit outside dense table structure."""
    bx, by, bw, bh = [int(v) for v in box[:4]]
    inside = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), box, pad=2)]
    suspicious: list[dict[str, Any]] = []
    # Dimension symbols / chamfer patterns that do not look like table change log lines
    dim_call_rx = re.compile(r"(?:^[ØR]\s*\d|^\d+(?:\.\d+)?\s*[±]\s*0?\.\d|^C\s*\d+(?:\.\d+)?\s*[xX×]\s*\d)", re.I)
    for t in inside:
        s = str(t.get("text", "")).strip()
        if not s:
            continue
        if dim_call_rx.match(s):
            suspicious.append(t)
    return suspicious


def _detect_revision_table(
    W: int,
    H: int,
    gray: np.ndarray,
    tables: list[list[int]],
    tokens: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    title_block_box: list[int] | None,
    excluded_inner_boxes: list[list[int]] | None = None,
) -> dict[str, Any] | None:
    """Detect the Revision/Approval Table from its ruled grid + headers, never invading view callouts/pills."""
    best_score = 0.0
    best_box: list[int] | None = None
    best_tokens: list[dict[str, Any]] = []
    inner_excl = excluded_inner_boxes or []

    _tb_only_rx = re.compile(
        r"\b(?:TEIL[\s\-]*NR|PART[\s\-]*NR|BENENNUNG|BLATT/SHEET|ANSICHTEN|ISO-[EA]|"
        r"DRAWING\s*(?:NO|NUMBER)|DWG\s*NO|TITLE|MASZSTAB|GEWICHT|WERKSTOFF|ALLGEMEINTOLERANZ)\b",
        re.I,
    )
    _explicit_rev_rx = re.compile(
        r"\b(?:REVISIONS?|EC[RNO]\s*#?|MODIFICATION|ÄNDERUNG|AENDERUNG|SERIAL\s+PRODUCTION\s+RELEASE|OBSOLETE)\b",
        re.I,
    )
    _stamp_noise_rx = re.compile(
        r"\b(?:FOR\s+INFORMATION\s+ONLY|NOT\s+UPDATED\s+AUTOMATICALLY|NUR\s+ZUR\s+INFORMATION|UNTERLIEGT\s+NICHT)\b",
        re.I,
    )

    for tbl in tables:
        if title_block_box and (_iou(tbl, title_block_box) > 0.30 or _pt_in_bbox(*_bbox_center(tbl), title_block_box, pad=2)):
            continue
        if inner_excl and any(
            _pt_in_bbox(*_bbox_center(tbl), eb, pad=4) and tbl[2] <= eb[2] + 16 and tbl[3] <= eb[3] + 16
            for eb in inner_excl
        ):
            continue
        # Reject huge wide boxes (>44% sheet width) unless genuinely narrow/right-hand grid
        if tbl[2] > int(0.54 * W) and tbl[3] > int(0.45 * H):
            continue
        hits, inside = _score_tokens_in_box(tbl, tokens, _REVISION_KEYWORDS)
        blob = " ".join(str(t["text"]).upper() for t in inside)
        if _stamp_noise_rx.search(blob):
            continue
        if tbl[3] > 0.35 * H and len(inside) <= 10:
            # Skip tall mostly-empty approval/form grids (they are excluded separately as approval grids)
            continue
        has_explicit_rev = bool(_explicit_rev_rx.search(blob))
        if _tb_only_rx.search(blob) and not has_explicit_rev:
            continue
        has_rev_header = bool(re.search(r"\bREVISIONS?\b|\bEC[RNO]#?|\bRELEASED\b|\bOBSOLETE\b|\bMODIFICATION\b|\bÄNDERUNG\b|\bAPPR(?:OVED)?\b", blob))
        has_rev_entries = bool(
            re.search(r"\d{2}[./-]\d{2}[./-]\d{2,4}", blob)
            and re.search(r"\b(?:ECR|ECN|ECO|WAS|UPDATED|ADDED|NOTE|REV|CHK|DRN|APPD|CHKD|MODIFICATION|ÄNDERUNG)\b", blob)
            and (tbl[0] >= 0.45 * W or tbl[1] <= 0.28 * H)
        )
        is_top_right_grid = (
            tbl[0] + tbl[2] >= 0.70 * W
            and tbl[1] <= 0.20 * H
            and tbl[2] >= 0.12 * W
            and tbl[3] <= 0.45 * H
            and hits >= 1
        )
        if has_rev_header or has_rev_entries or is_top_right_grid or (hits >= 3 and not _tb_only_rx.search(blob)):
            corner_bonus = 3.0 if (tbl[0] + tbl[2] >= 0.70 * W and tbl[1] <= 0.22 * H) else 0.0
            score = hits * 2.0 + (4.0 if has_rev_header else 0.0) + (2.5 if has_rev_entries else 0.0) + corner_bonus
            if score > best_score:
                best_score = score
                best_box = tbl
                best_tokens = inside

    # Refine initial seed table strictly to its dense parallel-row ruled grid before expanding vertically
    if best_box is not None:
        best_box = _refine_revision_box_to_ruled_grid(best_box, gray, W, H, tokens)
        rev_boxes = [list(best_box)]
        gap_r = max(16, int(0.015 * max(W, H)))
        col_x0, col_x1 = best_box[0], best_box[0] + best_box[2]

        changed_r = True
        while changed_r:
            changed_r = False
            cur_u = _union_boxes(rev_boxes)
            for tbl in tables:
                if tbl in rev_boxes:
                    continue
                if title_block_box and (_iou(tbl, title_block_box) > 0.25 or tbl[1] + tbl[3] > title_block_box[1] + 24):
                    continue
                # Must stay aligned with the revision column width (never swallow a view extending left)
                same_span = abs(tbl[0] - col_x0) <= max(75, int(0.035 * W)) and abs((tbl[0] + tbl[2]) - col_x1) <= max(75, int(0.035 * W))
                touches_cur = (
                    cur_u[0] - gap_r <= tbl[0] + tbl[2]
                    and tbl[0] - gap_r <= cur_u[0] + cur_u[2]
                    and cur_u[1] - gap_r <= tbl[1] + tbl[3]
                    and tbl[1] - gap_r <= cur_u[1] + cur_u[3]
                )
                if (touches_cur or same_span) and tbl[0] >= col_x0 - max(90, int(0.04 * W)) and tbl[2] <= max(best_box[2] + 140, int(0.42 * W)):
                    hits_t, inside_t = _score_tokens_in_box(tbl, tokens, _REVISION_KEYWORDS)
                    blob_t = " ".join(str(t["text"]).upper() for t in inside_t)
                    in_top_right = (tbl[0] + tbl[2] >= 0.68 * W and tbl[1] + tbl[3] <= 0.42 * H and touches_cur and tbl[0] >= col_x0 - 40)
                    if (
                        hits_t >= 1
                        or in_top_right
                        or re.search(r"\bEC[RNO]#?|\bREVISIONS?\b|\bRELEASED\b|\bWAS\b|\bOBSOLETE\b|\bMODIFICATION\b|\bCHK\b|\bDRN\b|\bAPPD\b", blob_t)
                        or re.search(r"\d{2}[./-]\d{2}[./-]\d{2,4}", blob_t)
                    ):
                        cand_u = _union_boxes(rev_boxes + [list(tbl)])
                        if cand_u[2] <= int(0.44 * W) and cand_u[3] <= int(0.72 * H):
                            rev_boxes.append(list(tbl))
                            changed_r = True

        # Sweep aligned revision/alteration rows BOTH ABOVE and BELOW `cand_col_box` before large gaps or TB
        cand_col_box = _union_boxes(rev_boxes)
        tb_horiz_overlaps = bool(
            title_block_box
            and title_block_box[0] <= cand_col_box[0] + cand_col_box[2]
            and title_block_box[0] + title_block_box[2] >= cand_col_box[0]
        )
        max_rev_y = (title_block_box[1] - 4) if tb_horiz_overlaps else H
        rev_row_rx = re.compile(
            r"\b(?:EC[RNO]#?|REVISIONS?|RELEASED|WAS|ADDED|REMOVED|UPDATED|MODIFICATION|OBSOLETE|ALT)\b|"
            r"^\s*[BC]\d+\b|"
            r"\d{2}[./-]\d{2}[./-]\d{2,4}",
            re.I,
        )
        # Below anchor
        cur_y1 = cand_col_box[1] + cand_col_box[3]
        for ln in sorted(lines, key=lambda l: l["bbox"][1]):
            lx, ly, lw, lh = ln["bbox"]
            if ly < cand_col_box[1] - 6 or (ly + lh) > max_rev_y:
                continue
            if lx >= cand_col_box[0] - 40 and (lx + lw) <= max(cand_col_box[0] + cand_col_box[2] + 50, W):
                if ly - cur_y1 <= max(55, int(0.055 * H)) and rev_row_rx.search(ln["text"]):
                    rev_boxes.append(list(ln["bbox"]))
                    cur_y1 = max(cur_y1, ly + lh)
        # Above anchor (stacked change rows directly above revision header, stopped at large whitespace gap)
        cur_y0 = cand_col_box[1]
        for ln in sorted(lines, key=lambda l: -(l["bbox"][1] + l["bbox"][3])):
            lx, ly, lw, lh = ln["bbox"]
            if ly + lh > cand_col_box[1] + 6:
                continue
            if lx >= cand_col_box[0] - 40 and (lx + lw) <= max(cand_col_box[0] + cand_col_box[2] + 50, W):
                if (cur_y0 - (ly + lh)) <= max(55, int(0.045 * H)) and rev_row_rx.search(ln["text"]):
                    # Do not climb into unrelated notes or legend blocks
                    if re.search(r"\b(?:NOTES|MATERIAL|CHARACTERISTICS)\b", ln["text"].upper()):
                        continue
                    rev_boxes.append(list(ln["bbox"]))
                    cur_y0 = min(cur_y0, ly)

        # Follow continuous parallel horizontal ruled rows inside `[col_x0, col_x1]` down to `max_rev_y`
        cand_now = _union_boxes(rev_boxes)
        grid_x0 = max(0, col_x0 - 16)
        grid_x1 = min(W, col_x1 + 16)
        if grid_x1 - grid_x0 >= 60 and max_rev_y > cand_now[1] + 20:
            col_crop = gray[cand_now[1] : max_rev_y, grid_x0:grid_x1]
            if col_crop.size > 0:
                _, col_bin = cv2.threshold(col_crop, 212, 255, cv2.THRESH_BINARY_INV)
                hk = max(50, int(0.42 * (grid_x1 - grid_x0)))
                hm = cv2.morphologyEx(col_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)))
                r_sums = np.sum(hm > 0, axis=1)
                min_cov = max(50, int(0.42 * (grid_x1 - grid_x0)))
                grid_ys: list[int] = []
                in_run = False
                for r_idx, r_val in enumerate(r_sums):
                    if r_val >= min_cov:
                        if not in_run:
                            grid_ys.append(cand_now[1] + r_idx)
                            in_run = True
                    else:
                        in_run = False
                if grid_ys:
                    last_grid_y = cand_now[1] + cand_now[3]
                    # Compute local row step so downward grid walk does not jump across blank margin onto an unrelated block
                    grid_steps = [
                        grid_ys[idx] - grid_ys[idx - 1]
                        for idx in range(1, len(grid_ys))
                        if 14 <= (grid_ys[idx] - grid_ys[idx - 1]) <= max(110, int(0.055 * H))
                    ]
                    if len(grid_steps) >= 2:
                        med_step = float(np.median(grid_steps))
                        max_row_gap = max(80, min(max(125, int(0.068 * H)), int(round(2.75 * med_step))))
                    else:
                        max_row_gap = max(125, int(0.068 * H))
                    tb_boundary_rx = re.compile(
                        r"\b(?:SCALE\s*:|WEIGHT\b|GENERAL\s+TOLERANCE|DIN\s+ISO|ISO\s+2768|MATERIAL\s*:|FILE\s+NAME|DO\s+NOT\s+SCALE|CAD\s*:|POWER\s+TRANSMISSION|THIRD\s+ANGLE|FIRST\s+ANGLE)\b",
                        re.I,
                    )
                    for gy in grid_ys:
                        if gy <= last_grid_y + 2:
                            continue
                        if gy - last_grid_y <= max_row_gap:
                            # Stop before extending into title-block / company / spec metadata rows
                            row_toks = [
                                t.get("text", "")
                                for t in tokens
                                if (col_x0 - 16) <= _bbox_center(t["bbox"])[0] <= (col_x1 + 16)
                                and (last_grid_y - 2) <= _bbox_center(t["bbox"])[1] <= (gy + 2)
                            ]
                            row_blob = " ".join(str(x) for x in row_toks)
                            if tb_boundary_rx.search(row_blob):
                                break
                            last_grid_y = gy
                        else:
                            break
                    if last_grid_y > cand_now[1] + cand_now[3] + 12:
                        rev_boxes.append([col_x0, cand_now[1], col_x1 - col_x0, last_grid_y - cand_now[1]])

        best_box = _refine_revision_box_to_ruled_grid(_union_boxes(rev_boxes), gray, W, H, tokens)
        # Never let a merged box drop below `cur_y0..cur_y1` revision text lines aligned in column, nor invade callouts outside grid
        callouts_inside = _revision_box_overlaps_callouts_or_pills(best_box, gray, tokens)
        if callouts_inside:
            # Shrink strictly horizontally to clear leftmost outside callout if grid starts right of it
            outside_right = max((c["bbox"][0] + c["bbox"][2]) for c in callouts_inside)
            if outside_right + 12 < best_box[0] + int(0.45 * best_box[2]):
                shift = (outside_right + 12) - best_box[0]
                best_box = [best_box[0] + shift, best_box[1], max(1, best_box[2] - shift), best_box[3]]
                best_box = _refine_revision_box_to_ruled_grid(best_box, gray, W, H, tokens)

        # Ensure aligned swept lines stay covered inside column `[best_box[0]..best_box[0]+best_box[2]]`
        col_x0_f, col_x1_f = best_box[0], best_box[0] + best_box[2]
        for rb in rev_boxes:
            if rb[0] >= col_x0_f - 40 and rb[0] + rb[2] <= col_x1_f + 40:
                new_y0 = max(0, min(best_box[1], rb[1] - 6))
                new_y1 = min(max_rev_y, max(best_box[1] + best_box[3], rb[1] + rb[3] + 6))
                if new_y1 - new_y0 >= 16:
                    best_box = [best_box[0], new_y0, best_box[2], new_y1 - new_y0]

        if best_box[3] < 16 or best_box[2] < 30 or (title_block_box and _iou(best_box, title_block_box) > 0.35):
            best_box = None
        else:
            best_tokens = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), best_box, pad=6)]

    # Fallback borderless revision block anchored by "REVISIONS", "ECR", or "MODIFICATION / ÄNDERUNG" header
    if best_box is None:
        rev_headers = [
            ln for ln in lines
            if re.search(r"\b(?:REVISIONS?|EC[RNO]\s*#?|MODIFICATION|ÄNDERUNG)\b", ln["text"].upper())
            and (not title_block_box or not _pt_in_bbox(*_bbox_center(ln["bbox"]), title_block_box, pad=4))
            and not _stamp_noise_rx.search(ln["text"].upper())
        ]
        if rev_headers:
            hdr = rev_headers[0]
            hx, hy, hw, hh = hdr["bbox"]
            col_min_x = title_block_box[0] - 20 if title_block_box else hx - max(280, int(0.12 * W))
            col_max_x = (title_block_box[0] + title_block_box[2] + 20) if title_block_box else hx + max(480, int(0.35 * W))
            max_y_lim = (title_block_box[1] - 4) if title_block_box else H
            # Gather nearby rows around/above/beneath the header before large whitespace gap (never invade main views left of TB)
            cand_lines = [ln for ln in lines if ln is hdr]
            # Walk downward to title block
            cur_y1 = hy + hh
            for ln in sorted(lines, key=lambda l: l["bbox"][1]):
                lx, ly, lw, lh = ln["bbox"]
                if ly < hy - 8 or ln is hdr or (ly + lh) > max_y_lim:
                    continue
                if title_block_box and _pt_in_bbox(*_bbox_center(ln["bbox"]), title_block_box):
                    continue
                if lx >= col_min_x and (lx + lw) <= col_max_x and ly - cur_y1 <= max(55, int(0.06 * H)):
                    if not _stamp_noise_rx.search(ln["text"]):
                        cand_lines.append(ln)
                        cur_y1 = max(cur_y1, ly + lh)
            # Walk upward across stacked ECR/revision rows
            cur_y0 = hy
            for ln in sorted(lines, key=lambda l: -(l["bbox"][1] + l["bbox"][3])):
                lx, ly, lw, lh = ln["bbox"]
                if ly + lh > hy + 6 or ln in cand_lines:
                    continue
                if lx >= col_min_x and (lx + lw) <= col_max_x and (cur_y0 - (ly + lh)) <= max(55, int(0.05 * H)):
                    if _stamp_noise_rx.search(ln["text"]) or re.search(r"\bAPPROVAL\b", ln["text"], re.I):
                        continue
                    if re.search(r"\b(?:EC[RNO]\s*#?|SERIAL\s+PRODUCTION|WAS\b|RELEASE|\d{2}[./-]\d{2}[./-]\d{2,4})\b", ln["text"], re.I) or (
                        re.search(r"^(?:ALL|NR|\d{1,2})\b", ln["text"].strip(), re.I) and ly >= hy - max(180, int(0.10 * H))
                    ):
                        cand_lines.append(ln)
                        cur_y0 = min(cur_y0, ly)
            if len(cand_lines) >= 2:
                ub = _union_boxes([l["bbox"] for l in cand_lines])
                pad_r = 8
                best_box = [
                    max(0, min(ub[0], title_block_box[0]) if title_block_box else ub[0] - pad_r),
                    max(0, ub[1] - pad_r),
                    min(W, (title_block_box[0] + title_block_box[2]) if title_block_box else ub[0] + ub[2] + pad_r) - max(0, min(ub[0], title_block_box[0]) if title_block_box else ub[0] - pad_r),
                    min(max_y_lim, ub[1] + ub[3] + 4) - max(0, ub[1] - pad_r),
                ]
                best_tokens = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), best_box, pad=6)]

    if best_box is None:
        return None

    rev_lines = _group_tokens_into_lines(best_tokens)
    rows = [ln["text"] for ln in rev_lines]
    latest_rev = None
    revision_markers_map: dict[str, str] = {}
    for row in rows:
        if re.search(r"\bREVISIONS?\b|\bDESCRIPTION\b|\bZONE\b|\bMODIFICATION\b", row.upper()):
            continue
        m_rev = re.match(r"^\s*(?:([A-Z]|\d{1,2})\b)", row.strip())
        if m_rev:
            latest_rev = m_rev.group(1)
        for m_mk in re.finditer(r"\b([A-HJ-NP-Z][1-9]\d?)\b", row.upper()):
            revision_markers_map.setdefault(m_mk.group(1), row)

    return {
        "bbox": best_box,
        "label": "REVISION / APPROVAL TABLE",
        "rows": rows,
        "latest_revision": latest_rev,
        "marker_rows": revision_markers_map,
    }


def _carve_subbox_from_title_block(
    tb_box: list[int],
    sub_box: list[int],
    tb_tokens: list[dict[str, Any]],
) -> list[int]:
    """Carve `sub_box` (e.g. an embedded legend cell) out of `tb_box`, returning a disjoint title-block bbox."""
    if not _boxes_overlap(tb_box, sub_box, pad=0):
        return tb_box
    tx, ty, tw, th = [int(v) for v in tb_box[:4]]
    tx1, ty1 = tx + tw, ty + th
    sx, sy, sw, sh = [int(v) for v in sub_box[:4]]
    sx1, sy1 = sx + sw, sy + sh

    candidates: list[list[int]] = []
    if tx1 - sx1 >= 80:
        candidates.append([max(tx, sx1), ty, tx1 - max(tx, sx1), th])
    if ty1 - sy1 >= 50:
        candidates.append([tx, max(ty, sy1), tw, ty1 - max(ty, sy1)])
    if sx - tx >= 80:
        candidates.append([tx, ty, min(tx1, sx) - tx, th])
    if sy - ty >= 50:
        candidates.append([tx, ty, tw, min(ty1, sy) - ty])

    if not candidates:
        return tb_box

    best_cand = candidates[0]
    best_score = -1.0
    tb_area = float(max(1, tw * th))
    for cand in candidates:
        hits, inside = _score_tokens_in_box(cand, tb_tokens, _TITLE_BLOCK_KEYWORDS)
        area_frac = (cand[2] * cand[3]) / tb_area
        score = hits * 10.0 + len(inside) * 0.5 + area_frac * 2.0
        if score > best_score:
            best_score = score
            best_cand = cand
    return [int(v) for v in best_cand]


def _detect_legend_area(
    W: int,
    H: int,
    gray: np.ndarray,
    tables: list[list[int]],
    tokens: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    excluded_boxes: list[list[int] | None],
    title_block_box: list[int] | None = None,
) -> dict[str, Any] | None:
    """Detect Characteristic Legend block (KEY / MINOR / TOOLING / SC / CC CHARACTERISTIC) and map pill fill styles."""
    excl = [b for b in excluded_boxes if b is not None]
    hard_excl = [b for b in excl if b != title_block_box]
    legend_rx = re.compile(
        r"\b(?:KEY|CRITICAL|SIGNIFICANT|SPECIAL|MINOR|MAJOR|TOOLING|SAFETY)\s*CHARACTERISTICS?\b"
        r"|\bCHARACTERISTIC\s+CONTROL\s+NO\.?\b"
        r"|\bCONTROL\s+CHARACTERISTICS?\b",
        re.I,
    )
    matched_lines: list[dict[str, Any]] = []
    for ln in lines:
        cx, cy = _bbox_center(ln["bbox"])
        if any(_pt_in_bbox(cx, cy, eb, pad=2) for eb in excl):
            continue
        if ln["bbox"][2] > int(0.35 * W):
            continue
        if legend_rx.search(ln["text"]):
            matched_lines.append(ln)

    if not matched_lines:
        # Fallback: split-line legend header "CHARACTERISTIC(S)" with nearby "KEY" / "MINOR" / "TOOLING" / "SC" / "CC" rows
        hdr_cands = [
            ln for ln in lines
            if re.search(r"\bCHARACTERISTICS?\b", ln["text"], re.I)
            and ln["bbox"][2] <= int(0.28 * W)
            and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), eb, pad=2) for eb in excl)
        ]
        sub_rx = re.compile(r"\b(?:KEY|CRITICAL|SIGNIFICANT|SPECIAL|MINOR|TOOLING|SC|CC|CONTROL\s+NO)\b", re.I)
        for hdr in hdr_cands:
            hx, hy, hw, hh = hdr["bbox"]
            adj = [
                ln for ln in lines
                if abs(ln["bbox"][1] - (hy + hh)) <= max(120, int(0.11 * H))
                and abs(ln["bbox"][0] - hx) <= max(200, int(0.14 * W))
                and ln["bbox"][2] <= int(0.28 * W)
                and sub_rx.search(ln["text"])
                and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), eb, pad=2) for eb in excl)
            ]
            if len(adj) >= 2:
                matched_lines = [hdr] + adj
                break

    # Fallback inside title-block sub-cells when at least two of KEY / MINOR / TOOLING CHARACTERISTIC or CONTROL No. match
    if not matched_lines and title_block_box is not None:
        tb_legend_cands: list[dict[str, Any]] = []
        for ln in lines:
            cx, cy = _bbox_center(ln["bbox"])
            if not _pt_in_bbox(cx, cy, title_block_box, pad=4):
                continue
            if any(_pt_in_bbox(cx, cy, eb, pad=2) for eb in hard_excl):
                continue
            if ln["bbox"][2] > int(0.35 * W):
                continue
            if legend_rx.search(ln["text"]):
                tb_legend_cands.append(ln)

        if not tb_legend_cands:
            hdr_tb = [
                ln for ln in lines
                if re.search(r"\bCHARACTERISTICS?\b", ln["text"], re.I)
                and ln["bbox"][2] <= int(0.28 * W)
                and _pt_in_bbox(*_bbox_center(ln["bbox"]), title_block_box, pad=4)
                and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), eb, pad=2) for eb in hard_excl)
            ]
            sub_tb_rx = re.compile(r"\b(?:KEY|MINOR|TOOLING|CONTROL\s+NO)\b", re.I)
            for hdr in hdr_tb:
                hx, hy, hw, hh = hdr["bbox"]
                adj = [
                    ln for ln in lines
                    if abs(ln["bbox"][1] - (hy + hh)) <= max(120, int(0.11 * H))
                    and abs(ln["bbox"][0] - hx) <= max(200, int(0.14 * W))
                    and ln["bbox"][2] <= int(0.28 * W)
                    and sub_tb_rx.search(ln["text"])
                    and _pt_in_bbox(*_bbox_center(ln["bbox"]), title_block_box, pad=4)
                    and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), eb, pad=2) for eb in hard_excl)
                ]
                if len(adj) >= 2:
                    tb_legend_cands = [hdr] + adj
                    break

        if tb_legend_cands:
            tb_legend_cands.sort(key=lambda l: l["bbox"][1])
            tb_cluster = [tb_legend_cands[0]]
            for ln in tb_legend_cands[1:]:
                prev_b = tb_cluster[-1]["bbox"]
                if (ln["bbox"][1] - (prev_b[1] + prev_b[3])) <= max(90, int(0.08 * H)) and abs(ln["bbox"][0] - prev_b[0]) <= max(220, int(0.16 * W)):
                    tb_cluster.append(ln)
            blob_tb = " ".join(l["text"].upper() for l in tb_cluster)
            kmt_hits = sum(1 for kw in ("KEY", "MINOR", "TOOLING") if re.search(rf"\b{kw}\b", blob_tb))
            has_ctrl = bool(re.search(r"\bCHARACTERISTIC\s+CONTROL\s+NO\.?", blob_tb))
            if (kmt_hits >= 2 and re.search(r"\bCHARACTERISTICS?\b", blob_tb)) or has_ctrl:
                matched_lines = tb_cluster

    if not matched_lines:
        return None

    # Group spatially coherent legend lines (avoid merging an unrelated note line far away)
    matched_lines.sort(key=lambda l: l["bbox"][1])
    cluster = [matched_lines[0]]
    for ln in matched_lines[1:]:
        prev_b = cluster[-1]["bbox"]
        if (ln["bbox"][1] - (prev_b[1] + prev_b[3])) <= max(90, int(0.08 * H)) and abs(ln["bbox"][0] - prev_b[0]) <= max(220, int(0.16 * W)):
            cluster.append(ln)

    ub = _union_boxes([l["bbox"] for l in cluster])
    # Expand left/right to cover sample pill graphics next to the legend text
    pad_left = max(95, int(0.062 * W))
    pad_right = max(30, int(0.02 * W))
    pad_y = max(14, int(0.012 * H))
    x0 = max(0, ub[0] - pad_left)
    y0 = max(0, ub[1] - pad_y)
    x1 = min(W, ub[0] + ub[2] + pad_right)
    y1 = min(H, ub[1] + ub[3] + pad_y)
    legend_box = [int(x0), int(y0), max(1, int(x1 - x0)), max(1, int(y1 - y0))]

    # If a compact ruled table encloses this legend cluster, snap to it
    for tbl in tables:
        if any(_iou(tbl, eb) > 0.25 for eb in excl):
            continue
        if _iou(tbl, legend_box) > 0.25 and tbl[2] <= 0.28 * W and tbl[3] <= 0.22 * H:
            legend_box = _union_boxes([legend_box, tbl])

    # Inspect pill fill style next to each legend row (filled dark pill vs filled endcaps vs hollow outlined pill)
    style_map: dict[str, str] = {}
    rows_out: list[str] = []
    for ln in cluster:
        txt_u = ln["text"].upper()
        rows_out.append(ln["text"])
        cls_code: str | None = None
        if "KEY" in txt_u or "CRITICAL" in txt_u:
            cls_code = "KEY"
        elif "SIGNIFICANT" in txt_u or "SPECIAL" in txt_u or re.search(r"\bSC\b", txt_u):
            cls_code = "SC"
        elif re.search(r"\bCC\b", txt_u):
            cls_code = "CC"
        elif "MINOR" in txt_u:
            cls_code = "MINOR"
        elif "TOOLING" in txt_u:
            cls_code = "TOOLING"
        if not cls_code:
            continue
        lx, ly, lw, lh = [int(v) for v in ln["bbox"][:4]]
        px0 = max(0, lx - pad_left)
        px1 = max(px0 + 4, lx - 2)
        py0 = max(0, ly - 4)
        py1 = min(H, ly + lh + 4)
        patch = gray[py0:py1, px0:px1]
        if patch.size > 0 and patch.shape[0] >= 6 and patch.shape[1] >= 12:
            ph_p, pw_p = patch.shape[:2]
            y_mid = patch[max(1, int(0.25 * ph_p)) : max(2, int(0.75 * ph_p)), :]
            # Find columns that contain pill ink (skip isolated <=3px table border walls at far left)
            col_has_ink = np.mean(patch < 150, axis=0) >= 0.12
            # Zero out thin vertical table line near left boundary of patch
            runs: list[tuple[int, int]] = []
            r_start: int | None = None
            for ci, val_c in enumerate(col_has_ink):
                if val_c:
                    if r_start is None:
                        r_start = ci
                elif r_start is not None:
                    if (ci - r_start) > 4 or r_start > int(0.25 * pw_p):
                        runs.append((r_start, ci - 1))
                    r_start = None
            if r_start is not None and ((pw_p - r_start) > 4 or r_start > int(0.25 * pw_p)):
                runs.append((r_start, pw_p - 1))
            if runs:
                c0_p, c1_p = runs[0][0], runs[-1][1] + 1
            else:
                c0_p, c1_p = 0, pw_p
            span_w = max(1, c1_p - c0_p)
            if span_w >= 10 and y_mid.size > 0:
                mid_span = y_mid[:, c0_p:c1_p]
                mid_center = mid_span[:, int(0.30 * span_w) : max(int(0.30 * span_w) + 1, int(0.70 * span_w))]
                mid_left = mid_span[:, : max(2, int(0.28 * span_w))]
                mid_right = mid_span[:, min(span_w - 2, int(0.72 * span_w)) :]
                center_dark = float(np.mean(mid_center < 140)) if mid_center.size > 0 else 0.0
                left_dark = float(np.mean(mid_left < 140)) if mid_left.size > 0 else 0.0
                right_dark = float(np.mean(mid_right < 140)) if mid_right.size > 0 else 0.0
                if center_dark >= 0.50:
                    style_map.setdefault("filled", cls_code)
                elif left_dark >= 0.32 and right_dark >= 0.32:
                    style_map.setdefault("filled_endcaps", cls_code)
                else:
                    style_map.setdefault("hollow", cls_code)
            else:
                dark_ratio = float(np.mean(patch < 128))
                if dark_ratio >= 0.20:
                    style_map.setdefault("filled", cls_code)
                elif dark_ratio >= 0.10:
                    style_map.setdefault("filled_endcaps", cls_code)
                else:
                    style_map.setdefault("hollow", cls_code)

    if "KEY" in " ".join(rows_out).upper() and "filled" not in style_map:
        style_map["filled"] = "KEY"

    return {
        "bbox": legend_box,
        "label": "CHARACTERISTIC LEGEND",
        "rows": rows_out,
        "style_map": style_map,
    }


def _detect_part_table(
    W: int,
    H: int,
    tables: list[list[int]],
    tokens: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    title_block_box: list[int] | None,
    rev_box: list[int] | None,
) -> dict[str, Any] | None:
    """Detect PART NO. / variant / parts-list table outside title block & revision table."""
    excluded = [b for b in (title_block_box, rev_box) if b is not None]

    def _overlaps_excl(b: list[int]) -> bool:
        return any(_iou(b, eb) > 0.25 or _pt_in_bbox(*_bbox_center(b), eb, pad=4) for eb in excluded)

    part_hdr_rx = re.compile(
        r"\b(?:PART\s*NO\.?|PART\s*NUMBER|PARTS\s*LIST|BILL\s*OF\s*MATERIALS|BOM|ITEM\s*NO\.?)\b",
        re.I,
    )
    variant_code_rx = re.compile(r"\b[A-Z0-9]{4,}\s*[-–]\s*\d{3,}\b")

    best_score = 0.0
    best_box: list[int] | None = None
    best_tokens: list[dict[str, Any]] = []

    for tbl in tables:
        if _overlaps_excl(tbl):
            continue
        area_frac = (tbl[2] * tbl[3]) / float(max(W * H, 1))
        if area_frac > 0.16:
            continue
        hits, inside = _score_tokens_in_box(tbl, tokens, _PART_TABLE_KEYWORDS)
        blob = " ".join(str(t["text"]).upper() for t in inside)
        has_hdr = bool(part_hdr_rx.search(blob))
        has_variant = bool(variant_code_rx.search(blob))
        has_comments = "COMMENTS" in blob or "DESCRIPTION" in blob
        if has_hdr and (has_variant or has_comments or hits >= 2):
            score = hits * 2.0 + (3.0 if has_variant else 0.0) + (2.0 if has_comments else 0.0)
            if score > best_score:
                best_score = score
                best_box = tbl
                best_tokens = inside

    # Borderless fallback: when corner table shares sheet border lines, anchor via "PART NO." header
    if best_box is None:
        hdr_lines = [
            ln for ln in lines
            if part_hdr_rx.search(ln["text"])
            and not _overlaps_excl(ln["bbox"])
        ]
        for hdr in hdr_lines:
            hx, hy, hw, hh = hdr["bbox"]
            # Look for sibling header tokens (e.g. "COMMENTS") on the same horizontal band
            row_band = [
                ln for ln in lines
                if not _overlaps_excl(ln["bbox"])
                and abs(_bbox_center(ln["bbox"])[1] - (hy + hh / 2.0)) <= max(18, int(1.3 * hh))
                and ln["bbox"][0] >= hx - 20
                and ln["bbox"][0] <= hx + max(320, int(0.32 * W))
            ]
            cand_lines = list(row_band) if row_band else [hdr]
            band_box = _union_boxes([l["bbox"] for l in cand_lines])
            cur_y1 = band_box[1] + band_box[3]
            max_row_gap = max(36, int(0.045 * H))
            for ln in sorted(lines, key=lambda l: l["bbox"][1]):
                if ln in cand_lines or _overlaps_excl(ln["bbox"]):
                    continue
                lx, ly, lw, lh = ln["bbox"]
                if ly < hy - 4:
                    continue
                if ly - cur_y1 <= max_row_gap and lx <= band_box[0] + band_box[2] + max(180, int(0.18 * W)) and lx + lw >= band_box[0] - 40:
                    txt_u = ln["text"].upper()
                    if variant_code_rx.search(txt_u) or any(k in txt_u for k in ("THREAD", "HAND", "FINISH", "DASH", "QTY", "COMMENT", "STD", "CLASS")) or len(re.findall(r"[A-Za-z]{3,}", txt_u)) >= 2:
                        cand_lines.append(ln)
                        cur_y1 = max(cur_y1, ly + lh)
            cand_blob = " ".join(l["text"].upper() for l in cand_lines)
            if len(cand_lines) >= 2 and (variant_code_rx.search(cand_blob) or "COMMENTS" in cand_blob or "PARTS LIST" in cand_blob):
                ub = _union_boxes([l["bbox"] for l in cand_lines])
                pad_x = max(16, int(0.015 * W))
                pad_y = max(12, int(0.012 * H))
                x0 = max(0, ub[0] - pad_x)
                y0 = max(0, ub[1] - pad_y)
                x1 = min(W, ub[0] + ub[2] + pad_x)
                y1 = min(H, ub[1] + ub[3] + pad_y)
                best_box = [int(x0), int(y0), max(1, int(x1 - x0)), max(1, int(y1 - y0))]
                best_tokens = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), best_box, pad=6)]
                break

    if best_box is None:
        return None

    pt_lines = _group_tokens_into_lines(best_tokens)
    return {
        "bbox": best_box,
        "rows": [ln["text"] for ln in pt_lines],
    }


def _detect_notes_and_numbered_items(
    W: int,
    H: int,
    tokens: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    title_block_box: list[int] | None,
    rev_table_box: list[int] | None,
    extra_excluded_boxes: list[list[int]] | None = None,
    tables: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Locate the general notes area and extract numbered & unnumbered NOTES items."""
    hard_excluded_boxes = [b for b in (rev_table_box, *(extra_excluded_boxes or ())) if b is not None]
    all_excluded_boxes = [b for b in (title_block_box, *hard_excluded_boxes) if b is not None]

    def _in_box_list(b: list[int], box_list: list[list[int]]) -> bool:
        cx, cy = _bbox_center(b)
        return any(_pt_in_bbox(cx, cy, eb, pad=4) for eb in box_list)

    explicit_hdr_rx = re.compile(r"^\s*(?:GENERAL\s+)?NOTES?\s*[:.]?(?:\s+\d{1,2}\s*[.):\-].*)?$", re.I)
    tb_field_rx = re.compile(
        r"\b(?:DRAWN|CHECKED|APPROVED|CAD\s*SYSTEM|PRO\s*E|CATIA|SOLIDWORKS|AUTOCAD|DO\s*NOT\s*SCALE|KEY\s*CHARACTERISTIC|THIRD\s*ANGLE|FIRST\s*ANGLE|PROJECTION|CHARACTERISTICS|WEKSTOFF|MASZSTAB|TEIL-NR|FILE\s*NAME|SEE\s*NOTES?|GENERAL\s+TOLERANC)\b",
        re.I,
    )
    # Score external NOTES headers (prefer explicit "NOTES" header outside TB/rev followed by numbered/pill note lines, never "SEE NOTES")
    def _trim_line_crossing_tb(ln: dict[str, Any]) -> dict[str, Any]:
        if not title_block_box:
            return ln
        tb_x0, tb_y0, tb_w, tb_h = title_block_box
        lx, ly, lw, lh = ln["bbox"]
        if lx >= tb_x0 - 20 or (lx + lw) <= tb_x0 + 20:
            return ln
        toks = ln.get("tokens") or []
        if not toks:
            return ln
        # Keep note tokens originating left of the TB boundary; drop trailing TB-cell tokens (e.g. names/dates)
        kept = []
        max_h = max((t["bbox"][3] for t in toks if _bbox_center(t["bbox"])[0] < tb_x0), default=lh)
        for t in toks:
            tcx, tcy = _bbox_center(t["bbox"])
            in_tb_tok = (tb_x0 - 2) <= tcx <= (tb_x0 + tb_w + 4) and (tb_y0 - 4) <= tcy <= (tb_y0 + tb_h + 4)
            if in_tb_tok and (tcx >= tb_x0 + 170 or t["bbox"][3] <= 0.78 * max_h):
                continue
            kept.append(t)
        if not kept or len(kept) == len(toks):
            return ln
        kept.sort(key=lambda t: t["bbox"][0])
        return {
            "tokens": kept,
            "bbox": _union_boxes([t["bbox"] for t in kept]),
            "text": " ".join(str(t["text"]).strip() for t in kept),
        }

    def _in_outer_border_zone(box: list[int]) -> bool:
        cx_b, cy_b = _bbox_center(box)
        return cx_b < 0.03 * W or cx_b > 0.97 * W or cy_b < 0.03 * H or cy_b > 0.96 * H

    candidate_lines = [
        _trim_line_crossing_tb(ln)
        for ln in lines
        if not _in_box_list(ln["bbox"], hard_excluded_boxes) and not _in_outer_border_zone(ln["bbox"])
    ]
    explicit_hdrs: list[tuple[float, dict[str, Any]]] = []
    for ln in candidate_lines:
        txt_l = ln["text"].strip()
        if tb_field_rx.search(txt_l) or not explicit_hdr_rx.match(txt_l):
            continue
        in_tb_hdr = title_block_box is not None and _in_box_list(ln["bbox"], [title_block_box])
        hx, hy, hw, hh = ln["bbox"]
        row_pts = 0
        for nxt in candidate_lines:
            nx, ny, nw, nh = nxt["bbox"]
            if hy < ny <= hy + max(420, int(0.45 * H)) and abs(nx - hx) <= max(220, int(0.16 * W)):
                nt_u = nxt["text"].strip()
                if re.match(r"^\s*\d{1,2}\s*[.):\-]\s*[A-Za-z]", nt_u):
                    row_pts += 20
                elif len(re.findall(r"[A-Za-z]{3,}", nt_u)) >= 2 and not tb_field_rx.search(nt_u):
                    row_pts += 8
        # Count left-aligned note pills directly left of rows below this header
        pill_pts = 0
        for tk in tokens:
            ts = str(tk.get("text", "")).strip()
            if re.fullmatch(r"\d{1,2}(?:-\d{1,2})?", ts):
                tx, ty, tw, th = tk["bbox"]
                if hy < ty <= hy + max(420, int(0.45 * H)) and max(0, hx - (tx + tw)) <= max(210, int(0.11 * W)):
                    pill_pts += 12
        score_h = (0.0 if in_tb_hdr else 200.0) + row_pts + pill_pts
        explicit_hdrs.append((score_h, ln))

    has_explicit_notes = bool(explicit_hdrs)
    best_hdr_box = max(explicit_hdrs, key=lambda x: x[0])[1]["bbox"] if explicit_hdrs else None
    min_pill_anchor_y = max(0, best_hdr_box[1] - 12) if (best_hdr_box and len(explicit_hdrs) > 1) else 0

    # Identify anchor lines: "NOTES:", "UNLESS OTHERWISE SPECIFIED", or numbered note items "1. MATERIAL..." / "3.T.S.C.=..."
    numbered_rx = re.compile(r"^\s*(\d{1,2})\s*[.):\-]\s*(?!\d)([A-Za-z].+)$")
    note_header_rx = re.compile(
        r"^(?:GENERAL\s+)?NOTES?\s*[:.]?$|\b(?:GENERAL\s+)?NOTES?\b[:.]|\bUNLESS\s*OTHERWISE\s*SPECIF[I1]ED\b",
        re.I,
    )
    view_title_rx = re.compile(r"^(?:SECTION|SEC\.?|DETAIL|FRONT|TOP|SIDE|ISOMETRIC|ISO\s+VIEW)\b", re.I)
    notes_kw_rx = re.compile(
        r"(?:MATERIAL|MAT'?L|FINISH|FIN1SH|PLATING|COATING|DACROMET|GEOMET|TOLERANCE|TOLERANZ|ISO\s*\d+|DIN\s*(?:\d+|ISO)|ASTM|AISI|SAE|MPA|KSI|YIELD|TENSILE|ROUGHNESS|RA\s*\d|BURR|SHARP\s*EDGE|SHARP\s*CORNER|T\.?S\.?C\.?|RANGE|UP\s*TO|±\s*0\.\d|EQUIVALENT|ACCORDING\s*TO|UNLESS\s*OTHERWISE|D[I1]MENS[I1][O0]NS?|GAGE|NITROCARBUR|WHITE\s*LAYER|OXIDE|COLD\s*FORGED|DIRECTIVE|END\s+OF\s+LIFE|DRY\s+CONDITION|NATURAL\s+FLOW|EDGES)",
        re.I,
    )

    numbered_notes: list[dict[str, Any]] = []
    notes_region_boxes: list[list[int]] = []
    used_pill_idxs: set[int] = set()
    in_notes_section = False
    notes_anchor_x: int | None = None
    last_note_y1: int | None = None
    deferred_note_suffixes: list[dict[str, Any]] = []

    def _x_overlaps_notes(bx: int, bw: int) -> bool:
        if notes_anchor_x is not None and (
            bx < notes_anchor_x - max(130, int(0.04 * W))
            or bx > notes_anchor_x + max(220, int(0.18 * W))
        ):
            return False
        if not notes_region_boxes:
            return notes_anchor_x is None or (notes_anchor_x - max(130, int(0.04 * W)) <= bx <= notes_anchor_x + max(220, int(0.18 * W)))
        ub = _union_boxes(notes_region_boxes)
        margin = max(100, int(0.06 * W))
        return (bx <= ub[0] + ub[2] + margin) and (bx + bw >= ub[0] - margin)

    for idx_ln, ln in enumerate(candidate_lines):
        txt = ln["text"].strip()
        bx, by, bw, bh = ln["bbox"]
        in_tb = title_block_box is not None and _in_box_list(ln["bbox"], [title_block_box])

        # Vertical gap ends an active notes block (do NOT cancel just because another column sits at the same Y!)
        if in_notes_section and last_note_y1 is not None:
            if (by - last_note_y1) > max(70, int(0.085 * H)):
                in_notes_section = False

        if in_tb:
            allow_tb_continuation = (
                in_notes_section
                and notes_anchor_x is not None
                and abs(bx - notes_anchor_x) <= max(180, int(0.08 * W))
                and last_note_y1 is not None
                and (by - last_note_y1) <= max(75, int(0.065 * H))
                and not tb_field_rx.search(txt)
            )
            if not allow_tb_continuation:
                continue

        is_best_exp_hdr = (
            best_hdr_box is not None
            and _iou(ln["bbox"], best_hdr_box) > 0.65
        )
        is_exp_hdr = bool(explicit_hdr_rx.match(txt)) and not tb_field_rx.search(txt) and (best_hdr_box is None or is_best_exp_hdr)
        is_fallback_hdr = (not in_notes_section and not has_explicit_notes and bool(note_header_rx.search(txt)) and not tb_field_rx.search(txt))
        if is_exp_hdr or is_fallback_hdr:
            if is_exp_hdr and not numbered_notes:
                notes_region_boxes = [ln["bbox"]]
            elif numbered_notes and notes_anchor_x is not None and abs(bx - notes_anchor_x) > max(220, int(0.18 * W)):
                # Never let a distant secondary label hijack an already-active NOTES anchor
                continue
            else:
                notes_region_boxes.append(ln["bbox"])
            in_notes_section = True
            notes_anchor_x = bx
            last_note_y1 = by + bh
            # Also catch inline note e.g. "NOTES: 1. REMOVE ALL BURRS"
            m_inline = re.search(r"\bNOTES?\s*[:.]?\s*(\d{1,2})\s*[.):\-]\s*(?!\d)([A-Za-z].+)$", txt, re.I)
            if m_inline and re.search(r"[A-Za-z]{3,}", m_inline.group(2)):
                numbered_notes.append({
                    "number": int(m_inline.group(1)),
                    "text": m_inline.group(2).strip(),
                    "bbox": list(ln["bbox"]),
                })
            continue

        # Reject date strings in title-block approval rows like "19.FEB.09 M. SCHWARZ"
        if re.search(r"\b\d{1,2}\.(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\b", txt, re.I):
            continue

        m_num = numbered_rx.match(txt)
        if m_num:
            body = m_num.group(2).strip()
            num_val = int(m_num.group(1))
            alpha_words = re.findall(r"[A-Za-z]{2,}", body)
            is_unit_only = bool(re.fullmatch(r"\d*(?:[.,]\d+)?\s*(?:MIN|MAX|M1N|MM|CM|IN|DEG|THRU)\.?", body, re.I))
            # Constrain strictly to the extent of numbered note rows in the same column
            col_ok = (notes_anchor_x is None) or (abs(bx - notes_anchor_x) <= max(180, int(0.12 * W)))
            # Ensure numbered note is sequential (1..30) and contains real prose words, not split decimals like "76. 95 MIN"
            if (
                col_ok
                and 1 <= num_val <= 30
                and not is_unit_only
                and (len(alpha_words) >= 2 or (in_notes_section and len(alpha_words) >= 1))
                and (in_notes_section or num_val <= 12)
            ):
                numbered_notes.append({
                    "number": num_val,
                    "text": body,
                    "bbox": list(ln["bbox"]),
                })
                notes_region_boxes.append(ln["bbox"])
                in_notes_section = True
                if notes_anchor_x is None:
                    notes_anchor_x = bx
                last_note_y1 = by + bh
                continue

        # Inside NOTES section: skip standalone pill digits sitting in the left pill gutter
        m_left_digit = re.fullmatch(r"(\d{1,2})(?:-\d{1,2})?", txt)
        if in_notes_section and m_left_digit and 1 <= int(m_left_digit.group(1)) <= 50:
            if notes_anchor_x is not None and bx < notes_anchor_x - 30:
                continue

        # Inside NOTES section: absorb continuation lines AND unnumbered prose/material/finish/spec-table rows
        def _match_left_pill(line_bx: int, line_by: int, line_bh: int) -> tuple[int | None, int | str | None]:
            best_idx: int | None = None
            best_num: int | str | None = None
            best_dy = float("inf")
            lcy_m = line_by + line_bh / 2.0
            for tidx, tk in enumerate(tokens):
                if tidx in used_pill_idxs:
                    continue
                ttxt = re.sub(r"\s*-\s*", "-", str(tk.get("text", "")).strip())
                m_pk = re.fullmatch(r"(\d{1,2})(?:-(\d{1,2}))?", ttxt)
                if m_pk and 1 <= int(m_pk.group(1)) <= 50:
                    tbx, tby, tbw, tbh = tk["bbox"]
                    if _in_outer_border_zone(tk["bbox"]):
                        continue
                    tcy = tby + tbh / 2.0
                    gap_l = line_bx - (tbx + tbw)
                    anchor_gap = (notes_anchor_x - (tbx + tbw)) if notes_anchor_x is not None else gap_l
                    dy_row = abs(tcy - lcy_m)
                    if 6 <= gap_l <= max(220, int(6.2 * line_bh)) and -35 <= anchor_gap <= max(195, int(4.8 * line_bh)) and dy_row <= max(14.0, 0.60 * line_bh):
                        if dy_row < best_dy:
                            best_dy = dy_row
                            best_idx = tidx
                            best_num = f"{int(m_pk.group(1))}-{int(m_pk.group(2))}" if m_pk.group(2) else int(m_pk.group(1))
            return best_idx, best_num

        # Defer standalone symbol value (e.g. '6.3' above '- ROUGHNESS UNLESS SPECIFIED' or '-0,5' above '- EDGES')
        if (
            in_notes_section
            and notes_anchor_x is not None
            and bx >= notes_anchor_x + 40
            and re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", txt)
            and _x_overlaps_notes(bx, bw)
        ):
            next_starts_note = False
            for nxt_ln in candidate_lines[idx_ln + 1 : idx_ln + 8]:
                ntxt = nxt_ln["text"].strip()
                if title_block_box is not None and _in_box_list(nxt_ln["bbox"], [title_block_box]) and not _x_overlaps_notes(nxt_ln["bbox"][0], nxt_ln["bbox"][2]):
                    continue
                if not _x_overlaps_notes(nxt_ln["bbox"][0], nxt_ln["bbox"][2]):
                    continue
                if re.fullmatch(r"\d{1,2}(?:-\d{1,2})?", ntxt) and nxt_ln["bbox"][0] < notes_anchor_x - 30:
                    continue
                if 0 < nxt_ln["bbox"][1] - by <= max(50, int(0.04 * H)):
                    p_idx, p_num = _match_left_pill(nxt_ln["bbox"][0], nxt_ln["bbox"][1], nxt_ln["bbox"][3])
                    if p_num is not None or numbered_rx.match(ntxt):
                        next_starts_note = True
                break
            if next_starts_note:
                deferred_note_suffixes.append(ln)
                notes_region_boxes.append(ln["bbox"])
                last_note_y1 = max(last_note_y1 or 0, by + bh)
                continue

        if in_notes_section and last_note_y1 is not None and not view_title_rx.match(txt) and not tb_field_rx.search(txt):
            alpha_words = re.findall(r"[A-Za-z]{3,}", txt)
            alpha_words_2 = re.findall(r"[A-Za-z]{2,}", txt)
            probe_pill_idx, probe_pill_num = _match_left_pill(bx, by, bh)
            looks_like_note_line = (
                bool(notes_kw_rx.search(txt))
                or len(alpha_words) >= 2
                or probe_pill_num is not None
                or (bool(numbered_notes) and (by - last_note_y1) <= max(45, int(0.04 * H)) and (len(alpha_words_2) >= 2 or bool(re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", txt))))
            )
            looks_like_spec_table_row = bool(
                re.search(r"±\s*0\.\d", txt) or re.search(r"\[\s*\d+\.\d+\s*\]\s+\d+\s*\[", txt)
            )
            if (by - last_note_y1) <= max(65, int(0.065 * H)) and _x_overlaps_notes(bx, bw) and (looks_like_note_line or looks_like_spec_table_row):
                notes_region_boxes.append(ln["bbox"])
                last_note_y1 = max(last_note_y1, by + bh)
                m_ps = re.match(
                    r"^(?:([I1l|]?\d{1,2}(?:-\d{1,2})?)\s+)?(?:[ODQ]?FIN[I1]SH(?:/COATING)?|COATING|MATERIAL|MAT'?L|SURFACE\s*(?:TREATMENT|ROUGHNESS)|"
                    r"NO\s*BURRS?|D[I1]MENS[I1][O0]NS?\s*ARE|[ODQ]?UNLESS\s*OTHERWISE(?:\s*SPECIF[I1]ED)?|(?:(?:\d+\s*PLACE\s+)?(?:[ODQ]?CALCULATED\s+)?WEIGHT\s*:)|RADII\b|"
                    r"HEAT\s*TREAT|ACCORDING\s*TO|AT\s*NO\s*TIME|FOR\s*EACH|PULLEY\s*BORE|REFER\s*3D)\b",
                    txt,
                    re.I,
                )
                is_para_start = bool(m_ps)
                raw_inl = m_ps.group(1) if (m_ps and m_ps.group(1)) else None
                inline_num_str = re.sub(r"^[I1l|](?=\d)", "1", raw_inl) if raw_inl else None
                best_pill_idx, left_pill_num = (probe_pill_idx, probe_pill_num)

                if best_pill_idx is not None and (is_para_start or inline_num_str is None):
                    used_pill_idxs.add(best_pill_idx)
                    notes_region_boxes.append(list(tokens[best_pill_idx]["bbox"]))

                if is_para_start or left_pill_num is not None:
                    if inline_num_str is not None:
                        num_assigned: int | str = inline_num_str if "-" in inline_num_str else int(inline_num_str)
                        clean_note_txt = txt[len(raw_inl or "") :].strip()
                    elif left_pill_num is not None:
                        num_assigned = left_pill_num
                        clean_note_txt = txt
                    else:
                        prev_num = numbered_notes[-1]["number"] if numbered_notes else None
                        if isinstance(prev_num, int):
                            num_assigned = prev_num + 1
                        elif isinstance(prev_num, str) and "-" in prev_num:
                            try:
                                num_assigned = int(prev_num.split("-")[0]) + 1
                            except ValueError:
                                num_assigned = 1
                        else:
                            num_assigned = 1
                        clean_note_txt = txt
                    clean_note_txt = clean_note_txt
                    note_bbox_new = list(ln["bbox"])
                    if deferred_note_suffixes:
                        for ds in deferred_note_suffixes:
                            clean_note_txt = f"{clean_note_txt} {ds['text'].strip()}".strip()
                            note_bbox_new = _union_boxes([note_bbox_new, ds["bbox"]])
                        deferred_note_suffixes.clear()
                    numbered_notes.append({
                        "number": num_assigned,
                        "text": clean_note_txt,
                        "bbox": note_bbox_new,
                    })
                elif (
                    numbered_notes
                    and (by - numbered_notes[-1]["bbox"][1] - numbered_notes[-1]["bbox"][3]) <= max(38, int(2.6 * bh))
                    and (len(alpha_words) >= 1 or len(alpha_words_2) >= 2 or bool(re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", txt)))
                    and not re.match(r"^(?:TOLERANCES?|DIMENSION\s+RANGE)\b", txt, re.I)
                ):
                    prev = numbered_notes[-1]
                    prev["text"] = f"{prev['text']} {txt}".strip()
                    prev["bbox"] = _union_boxes([prev["bbox"], ln["bbox"]])
                continue

        # General tolerance / material prose lines even before explicit "NOTES:" header (only when sheet has no explicit NOTES:)
        # Require substantive multi-line note prose (avoid swallowing isolated view callouts like "NO BURRS OR SHARP EDGES")
        if not in_notes_section and not has_explicit_notes and not notes_region_boxes and notes_kw_rx.search(txt) and not view_title_rx.match(txt) and re.search(r"[A-Za-z]{4,}", txt):
            if not re.match(r"^(?:Ø|R|M\d|[.\d]+)\b", txt) and not re.fullmatch(r"NO\s+BURRS?(?:\s+OR\s+SHARP\s*EDGES?)?(?:\s+DETRIMENTAL)?", txt, re.I):
                notes_region_boxes.append(ln["bbox"])
                in_notes_section = True
                if notes_anchor_x is None:
                    notes_anchor_x = bx
                last_note_y1 = by + bh
                start_pill_idx, start_pill_num = _match_left_pill(bx, by, bh)
                if start_pill_idx is not None and start_pill_num is not None:
                    used_pill_idxs.add(start_pill_idx)
                    notes_region_boxes.append(list(tokens[start_pill_idx]["bbox"]))
                    numbered_notes.append({
                        "number": start_pill_num,
                        "text": txt,
                        "bbox": list(ln["bbox"]),
                    })

    # If a small ruled spec/ISO table sits inside/under the notes region, absorb its compact box so grid lines aren't treated as a view
    if notes_region_boxes and tables:
        nb_init = _union_boxes(notes_region_boxes)
        for tbl in tables:
            if _in_box_list(tbl, all_excluded_boxes):
                continue
            area_frac = (tbl[2] * tbl[3]) / float(max(W * H, 1))
            if area_frac <= 0.05 and tbl[2] <= 0.25 * W and tbl[3] <= 0.16 * H:
                tbl_toks = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), tbl, pad=4)]
                tbl_blob = " ".join(str(t.get("text", "")).upper() for t in tbl_toks)
                if any(k in tbl_blob for k in ("TOLERANCE", "ISO", "RANGE", "YIELD", "TENSILE", "MPA", "KSI", "FINISH", "MATERIAL")) and (
                    _iou(tbl, nb_init) > 0.10
                    or (
                        tbl[0] >= nb_init[0] - 40
                        and tbl[0] + tbl[2] <= nb_init[0] + max(nb_init[2], int(0.28 * W)) + 40
                        and tbl[1] >= nb_init[1] - 20
                        and tbl[1] <= nb_init[1] + nb_init[3] + max(45, int(0.05 * H))
                    )
                ):
                    notes_region_boxes.append(tbl)

    notes_bbox = _union_boxes(notes_region_boxes) if notes_region_boxes else None
    if notes_bbox is not None:
        # Expand notes_bbox leftwards to enclose numbered note pills sitting immediately left of note lines
        pad_l = max(135, int(0.068 * W)) if used_pill_idxs else (max(72, int(0.045 * W)) if notes_anchor_x is not None else 24)
        nx0 = max(0, notes_bbox[0] - pad_l)
        ny0 = max(0, notes_bbox[1] - 8)
        nx1 = min(W, notes_bbox[0] + notes_bbox[2] + 12)
        ny1 = min(H, notes_bbox[1] + notes_bbox[3] + 8)
        if (
            title_block_box is not None
            and notes_anchor_x is not None
            and notes_anchor_x < title_block_box[0] - 40
            and ny1 > title_block_box[1] - 20
            and ny0 < title_block_box[1] + title_block_box[3] + 20
        ):
            nx1 = min(nx1, max(nx0 + 20, title_block_box[0] - 2))
        notes_bbox = [int(nx0), int(ny0), max(1, int(nx1 - nx0)), max(1, int(ny1 - ny0))]
    raw_note_lines = [
        ln["text"] for ln in candidate_lines
        if notes_bbox is not None and _pt_in_bbox(*_bbox_center(ln["bbox"]), notes_bbox, pad=8)
    ]

    return {
        "bbox": notes_bbox,
        "label": "NOTES BLOCK",
        "numbered_notes": numbered_notes,
        "raw_lines": raw_note_lines,
    }


def _detect_copyright_legal_blocks(
    W: int,
    H: int,
    lines: list[dict[str, Any]],
    excluded_boxes: list[list[int] | None],
    tables: list[list[int]] | None = None,
) -> list[dict[str, Any]]:
    """Detect copyright, confidentiality, and legal disclaimer text blocks so they are never classified as views."""
    excl = [b for b in excluded_boxes if b is not None]
    legal_kw_rx = re.compile(
        r"\b(?:COPYING\s+OF\s+THIS\s+DOCUMENT|FORBIDDEN\s+WITHOUT|EXPRESS\s+AUTHORITY|"
        r"OFFENDERS\s+ARE\s+LIABLE|PAYMENT\s+OF\s+DAMAGES|ALL\s+RIGHTS\s+(?:ARE\s+)?RESERVED|"
        r"GRANT\s+OF\s+A\s+PATENT|UTILITY\s+MODEL\s+OR\s+DESIGN|PROPRIETARY\s+AND\s+CONFIDENTIAL|"
        r"DO\s+NOT\s+REPRODUCE|SHALL\s+NOT\s+BE\s+COPIED|REPRODUCTION\s+PROHIBITED)\b",
        re.I,
    )
    matched: list[dict[str, Any]] = []
    for ln in lines:
        cx, cy = _bbox_center(ln["bbox"])
        if any(_pt_in_bbox(cx, cy, eb, pad=4) for eb in excl):
            continue
        if legal_kw_rx.search(ln["text"]):
            matched.append(ln)
    if not matched:
        return []

    matched.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))
    clusters: list[list[dict[str, Any]]] = []
    for ln in matched:
        placed = False
        lx, ly, lw, lh = ln["bbox"]
        for cl in clusters:
            ux, uy, uw, uh = _union_boxes([x["bbox"] for x in cl])
            h_ov = min(ux + uw, lx + lw) - max(ux, lx)
            v_gap = max(0, ly - (uy + uh))
            if h_ov >= -max(80, int(0.05 * W)) and v_gap <= max(55, int(0.045 * H)):
                cl.append(ln)
                placed = True
                break
        if not placed:
            clusters.append([ln])

    blocks: list[dict[str, Any]] = []
    pad_x = max(14, int(0.008 * W))
    pad_y = max(10, int(0.008 * H))
    for cl in clusters:
        blob = " ".join(l["text"] for l in cl)
        kw_hits = len(legal_kw_rx.findall(blob))
        if len(cl) >= 2 or kw_hits >= 2:
            ub = _union_boxes([l["bbox"] for l in cl])
            x0 = max(0, ub[0] - pad_x)
            y0 = max(0, ub[1] - pad_y)
            x1 = min(W, ub[0] + ub[2] + pad_x)
            y1 = min(H, ub[1] + ub[3] + pad_y)
            c_box = [int(x0), int(y0), max(1, int(x1 - x0)), max(1, int(y1 - y0))]
            ucx, ucy = _bbox_center(ub)
            for tbl in tables or ():
                if (tbl[2] * tbl[3]) <= 0.16 * W * H and _pt_in_bbox(ucx, ucy, tbl, pad=6) and not any(_iou(tbl, eb) > 0.25 for eb in excl):
                    c_box = _union_boxes([c_box, tbl])
            blocks.append({
                "bbox": c_box,
                "label": "COPYRIGHT / LEGAL BLOCK",
                "lines": [l["text"] for l in cl],
            })
    return blocks


def _detect_stamps_and_approval_grids(
    W: int,
    H: int,
    gray: np.ndarray,
    tables: list[list[int]],
    tokens: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    excluded_boxes: list[list[int] | None],
) -> list[dict[str, Any]]:
    """Detect rotated information-only stamps, watermarks, and empty approval sign-off grids."""
    excl = [b for b in excluded_boxes if b is not None]
    blocks: list[dict[str, Any]] = []

    # 1. Rotated / horizontal stamp & watermark phrases (match individual tokens too for rotated text)
    stamp_tok_rx = re.compile(
        r"^(?:FOR|INFORMATION|ONLY|NOT|UPDATED|AUTOMATICALLY|AUTOMATIC|NUR|ZUR|UNTERLIEGT|"
        r"NICHT|DEM|ÄNDERUNGSDIENST|AENDERUNGSDIENST|UNCONTROLLED|CONTROLLED|PRELIMINARY|"
        r"OBSOLETE|CONFIDENTIAL|VOID|DRAFT)$",
        re.I,
    )
    strong_stamp_rx = re.compile(
        r"\b(?:FOR\s+INFORMATION\s+ONLY|NOT\s+UPDATED\s+AUTOMATICALLY|NUR\s+ZUR\s+INFORMATION|"
        r"UNTERLIEGT\s+NICHT|ÄNDERUNGSDIENST|UNCONTROLLED\s+COPY|DO\s+NOT\s+USE\s+FOR\s+PRODUCTION|"
        r"PRELIMINARY\s+RELEASE)\b",
        re.I,
    )
    dim_evidence_rx = re.compile(r"(?:[Ø±°]|\bR\s*\d+(?:[.,]\d+)?\b|\d+[.,]\d{2,})", re.I)

    stamp_toks: list[dict[str, Any]] = []
    for tk in tokens:
        cx, cy = _bbox_center(tk["bbox"])
        if any(_pt_in_bbox(cx, cy, eb, pad=2) for eb in excl):
            continue
        ts = str(tk.get("text", "")).strip()
        ts_alpha = re.sub(r"[^A-Za-zÄÖÜäöüß]", "", ts)
        if not ts_alpha:
            continue
        if strong_stamp_rx.search(ts) or stamp_tok_rx.fullmatch(ts_alpha) or (
            len(ts_alpha) >= 6 and any(w in ts_alpha.upper() for w in ("INFORMAT", "AUTOMAT", "UNTERLIEGT", "ANDERUNG", "ÄNDERUNG"))
        ):
            stamp_toks.append(tk)

    if stamp_toks:
        # Cluster nearby stamp tokens (including OCR fragments like 'zur o', 'And')
        pts = list(stamp_toks)
        clusters: list[list[dict[str, Any]]] = []
        used = [False] * len(pts)
        max_dx = max(260, int(0.18 * W))
        max_dy = max(220, int(0.16 * H))
        for i in range(len(pts)):
            if used[i]:
                continue
            used[i] = True
            cl = [pts[i]]
            changed = True
            while changed:
                changed = False
                ub = _union_boxes([t["bbox"] for t in cl])
                for j in range(len(pts)):
                    if used[j]:
                        continue
                    tx, ty, tw, th = pts[j]["bbox"]
                    if (
                        tx <= ub[0] + ub[2] + max_dx
                        and tx + tw >= ub[0] - max_dx
                        and ty <= ub[1] + ub[3] + max_dy
                        and ty + th >= ub[1] - max_dy
                    ):
                        cl.append(pts[j])
                        used[j] = True
                        changed = True
            clusters.append(cl)

        for cl in clusters:
            blob_u = " ".join(str(t.get("text", "")).upper() for t in cl)
            distinct_strong = sum(
                1 for kw in ("INFORMATION", "NOT", "UPDATED", "AUTOMATIC", "NUR", "UNTERLIEGT", "NICHT", "UNCONTROLLED", "PRELIMINARY", "OBSOLETE", "VOID")
                if kw in blob_u
            )
            if distinct_strong >= 3 or strong_stamp_rx.search(blob_u):
                ub = _union_boxes([t["bbox"] for t in cl])
                # Expand slightly to cover rotated double-border stamp frame
                pad_s = max(55, int(0.035 * max(W, H)))
                sx0 = max(0, ub[0] - pad_s)
                sy0 = max(0, ub[1] - pad_s)
                sx1 = min(W, ub[0] + ub[2] + pad_s)
                sy1 = min(H, ub[1] + ub[3] + pad_s)
                # Clamp away from any excluded title block / rev table / view callouts
                sbox = [int(sx0), int(sy0), max(1, int(sx1 - sx0)), max(1, int(sy1 - sy0))]
                blocks.append({
                    "bbox": sbox,
                    "label": "INFORMATION STAMP",
                    "kind": "stamp",
                    "text": " ".join(str(t.get("text", "")).strip() for t in cl),
                })

    # 2. Approval / empty ruled sign-off grids (e.g. APPROVAL table above revision table) with zero mechanical dims
    for tbl in tables:
        if any(_iou(tbl, eb) > 0.25 or _pt_in_bbox(*_bbox_center(tbl), eb, pad=4) for eb in excl):
            continue
        tx, ty, tw, th = tbl
        if (tw * th) < 0.015 * (W * H) or tw > 0.55 * W:
            continue
        inside = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), tbl, pad=4)]
        blob_u = " ".join(str(t.get("text", "")).upper() for t in inside)
        has_dim = any(dim_evidence_rx.search(str(t.get("text", ""))) for t in inside)
        if has_dim:
            continue
        has_approval_hdr = bool(re.search(r"\bAPPROVAL\b|\bSIGN[\s\-]*OFF\b", blob_u))
        overlaps_stamp = any(_boxes_overlap(tbl, sb["bbox"]) for sb in blocks)
        if has_approval_hdr or (overlaps_stamp and (tx + tw) >= 0.65 * W):
            blocks.append({
                "bbox": [int(tx), int(ty), int(tw), int(th)],
                "label": "APPROVAL / STAMP GRID",
                "kind": "approval_grid",
                "text": blob_u[:120],
            })

    return blocks


_CJK_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


def contains_cjk_text(text: str | None) -> bool:
    """Return True if string contains CJK ideographs or kana characters."""
    return bool(_CJK_CHAR_RE.search(text or ""))


def _detect_inner_frame_boxes(
    W: int,
    H: int,
    gray: np.ndarray,
    tables: list[list[int]],
    outer_sheet_border: list[int],
    outer_excluded: list[list[int]],
    embedded_images: list[dict[str, Any]] | None = None,
) -> list[list[int]]:
    """Detect inner rectangular frame bounds (e.g. embedded drawing bitmaps or nested CAD frames)."""
    frames: list[list[int]] = []
    sheet_area = float(max(W * H, 1))
    obx, oby, obw, obh = outer_sheet_border

    # 1. Explicit embedded raster image regions (>= 5% of page) act directly as candidate inner frames
    for emb in embedded_images or ():
        cov = float(emb.get("coverage", 0.0))
        bx = emb.get("bbox_px")
        if cov >= 0.05 and isinstance(bx, (list, tuple)) and len(bx) >= 4:
            rx, ry, rw, rh = [int(v) for v in bx[:4]]
            if rw >= 0.15 * W and rh >= 0.15 * H:
                frames.append([rx, ry, rw, rh])

    # 2. Check large rectangular ruled frames strictly inset inside outer sheet border
    for tbl in tables:
        tx, ty, tw, th = [int(v) for v in tbl[:4]]
        area = tw * th
        if area < 0.22 * sheet_area or tw < 0.38 * obw or th < 0.35 * obh or area > 0.90 * (obw * obh):
            continue
        if any(_iou(tbl, ex) > 0.45 for ex in outer_excluded):
            continue
        inset_ok = (
            tx >= obx - 12
            and ty >= oby - 12
            and tx + tw <= obx + obw + 12
            and ty + th <= oby + obh + 12
        )
        if not inset_ok:
            continue
        if not any(_iou(tbl, f) > 0.72 for f in frames):
            frames.append([tx, ty, tw, th])

    return frames


def _detect_tables_inside_frame(
    gray: np.ndarray,
    frame_box: list[int],
) -> list[list[int]]:
    """Detect ruled sub-tables strictly inside `frame_box` by morphology on its crop."""
    H, W = gray.shape[:2]
    fx, fy, fw, fh = [int(v) for v in frame_box[:4]]
    fx0, fy0 = max(0, fx), max(0, fy)
    fx1, fy1 = min(W, fx + fw), min(H, fy + fh)
    if fx1 - fx0 < 40 or fy1 - fy0 < 40:
        return []
    sub = gray[fy0:fy1, fx0:fx1]
    _, bin_sub = cv2.threshold(sub, 200, 255, cv2.THRESH_BINARY_INV)
    hk = max(25, (fx1 - fx0) // 20)
    vk = max(25, (fy1 - fy0) // 20)
    h_mask = cv2.morphologyEx(bin_sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)))
    v_mask = cv2.morphologyEx(bin_sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk)))
    grid = cv2.bitwise_or(h_mask, v_mask)
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    out: list[list[int]] = []
    f_area = float(max((fx1 - fx0) * (fy1 - fy0), 1))
    for c in cnts:
        cx, cy, cw, ch = cv2.boundingRect(c)
        if cw < 40 or ch < 20:
            continue
        c_area = cw * ch
        if c_area >= 0.65 * f_area or c_area < 0.004 * f_area:
            continue
        out.append([fx0 + cx, fy0 + cy, cw, ch])
    return out


def _detect_nested_inner_regions(
    W: int,
    H: int,
    gray: np.ndarray,
    tables: list[list[int]],
    tokens: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    outer_sheet_border: list[int],
    outer_tb_box: list[int] | None,
    outer_rev_box: list[int] | None,
    outer_legend_box: list[int] | None,
    outer_notes_box: list[int] | None,
    outer_part_box: list[int] | None,
    embedded_images: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generic detection of inner_title_block, inner_revision, inner_legend, and inner_notes inside inner frames."""
    outer_excl = [b for b in (outer_tb_box, outer_rev_box, outer_legend_box, outer_notes_box, outer_part_box) if b is not None]
    inner_frames = _detect_inner_frame_boxes(
        W, H, gray, tables, outer_sheet_border, outer_excl, embedded_images=embedded_images
    )
    if not inner_frames:
        return {
            "inner_frames": [],
            "inner_title_block": None,
            "inner_revision": None,
            "inner_legend": None,
            "inner_notes": None,
            "border_strips": [],
        }

    inner_tb_kw = re.compile(
        r"\b(?:DRAWN|DRN|DESIGNED|CHECKED|CHK|CHKD|APPROVED|APP|APPD|SCALE|MATERIAL|MAT['’]?L|"
        r"DWG\.?\s*NO|DRAWING\s*NO|PART\s*NO|TITLE|NAME|DATE|SIZE|SHEET|UNIT|TOLERANCE|"
        r"THIRD\s*ANGLE|FIRST\s*ANGLE|FINISH|SURFACE|PROJECTION|WEIGHT|MASS)\b"
        r"|(?:作成|検図|承認|尺度|材質|図番|名称|日付|三角法|表面粗さ)",
        re.I,
    )
    inner_rev_kw = re.compile(
        r"\b(?:REV(?:ISION)?S?|EC[RNO]#?|SYM(?:BOL)?|DATE|DRN|CHK|APP|MODIFICATION|"
        r"DESCRIPTION|REVISED|HISTORY|CHANGE|LTR|ALTERATION)\b"
        r"|(?:改訂|履歴|記事|訂正)",
        re.I,
    )
    legend_kw = re.compile(
        r"\b(?:KEY|MINOR|TOOLING|SC|CC|CRITICAL|SPECIAL)\s*CHARACTERISTICS?\b"
        r"|\bCHARACTERISTIC\s+CONTROL\s+NO\.?\b",
        re.I,
    )

    inner_tb: dict[str, Any] | None = None
    inner_rev: dict[str, Any] | None = None
    inner_legend: dict[str, Any] | None = None
    inner_notes: dict[str, Any] | None = None
    verified_frames: list[list[int]] = []
    border_strips: list[list[int]] = []

    for fbox in inner_frames:
        prev_has_sub = (inner_tb, inner_rev, inner_legend, inner_notes)
        fx, fy, fw, fh = fbox
        inner_tables = _detect_tables_inside_frame(gray, fbox)
        cand_tables = inner_tables + [
            t for t in tables
            if _pt_in_bbox(*_bbox_center(t), fbox, pad=2)
            and (t[2] * t[3]) < 0.55 * (fw * fh)
            and not any(_iou(t, ob) > 0.35 for ob in outer_excl)
        ]

        # Score inner title block candidates (ruled grid + TB labels)
        best_itb_box: list[int] | None = None
        best_itb_score = 0.0
        for tbl in cand_tables:
            tx, ty, tw, th = tbl
            if (tw * th) > 0.30 * (fw * fh) or tw > 0.90 * fw or th > 0.45 * fh:
                continue
            if any(_iou(tbl, ob) > 0.25 for ob in outer_excl):
                continue
            inside = [
                tk for tk in tokens
                if _pt_in_bbox(*_bbox_center(tk["bbox"]), tbl, pad=2)
                and not any(_pt_in_bbox(*_bbox_center(tk["bbox"]), ob, pad=2) for ob in outer_excl)
            ]
            if not inside:
                continue
            blob = " ".join(str(t.get("text", "")) for t in inside)
            hits = len(inner_tb_kw.findall(blob))
            is_corner = ((tx + tw) >= (fx + 0.52 * fw)) or ((ty + th) >= (fy + 0.65 * fh))
            if hits >= 2 or (hits >= 1 and is_corner and len(inside) >= 5 and tw >= 0.14 * fw):
                sc = hits * 3.0 + (2.5 if is_corner else 0.0) + min(len(inside), 20) * 0.25
                if sc > best_itb_score:
                    best_itb_score = sc
                    best_itb_box = list(tbl)

        if best_itb_box is not None:
            # Absorb touching aligned corner TB cells belonging to the same inner TB band,
            # while stopping cleanly before revision rows or characteristic legend headers.
            itb_cells = [best_itb_box]
            gap_t = max(14, int(0.015 * max(fw, fh)))
            _itb_rev_stop_rx = re.compile(
                r"\b(?:REVISION\s+RECORD|REV(?:ISION)?\.?\s*NO|EC[RNO]#?|MODIFICATION)\b"
                r"|(?:改即|改訂|履歴|記事|X-\d{2})",
                re.I,
            )
            changed = True
            while changed:
                changed = False
                u = _union_boxes(itb_cells)
                for tbl in cand_tables:
                    if tbl in itb_cells or any(_iou(tbl, ob) > 0.25 for ob in outer_excl):
                        continue
                    touches = (
                        u[0] - gap_t <= tbl[0] + tbl[2]
                        and tbl[0] - gap_t <= u[0] + u[2]
                        and u[1] - gap_t <= tbl[1] + tbl[3]
                        and tbl[1] - gap_t <= u[1] + u[3]
                    )
                    if not touches:
                        continue
                    inside_c = [tk for tk in tokens if _pt_in_bbox(*_bbox_center(tk["bbox"]), tbl, pad=2)]
                    blob_c = " ".join(str(t.get("text", "")) for t in inside_c)
                    if _itb_rev_stop_rx.search(blob_c) or legend_kw.search(blob_c):
                        continue
                    # Don't expand upward into stacked revision rows containing only CJK/dates without TB labels
                    is_strictly_above = (tbl[1] + tbl[3]) <= u[1] + 4
                    if is_strictly_above and not inner_tb_kw.search(blob_c):
                        continue
                    if inner_tb_kw.search(blob_c) or contains_cjk_text(blob_c) or re.search(r"\bSCALE\b|\bDWG\b", blob_c, re.I):
                        cand_u = _union_boxes(itb_cells + [tbl])
                        if cand_u[2] <= 0.72 * fw and cand_u[3] <= 0.42 * fh:
                            itb_cells.append(tbl)
                            changed = True
            best_itb_box = _union_boxes(itb_cells)
            itb_toks = [tk for tk in tokens if _pt_in_bbox(*_bbox_center(tk["bbox"]), best_itb_box, pad=2)]
            if inner_tb is None or (best_itb_box[2] * best_itb_box[3]) > (inner_tb["bbox"][2] * inner_tb["bbox"][3]):
                inner_tb = {
                    "bbox": best_itb_box,
                    "label": "INNER TITLE BLOCK",
                    "kind": "inner_title_block",
                    "lines": [ln["text"] for ln in _group_tokens_into_lines(itb_toks)],
                }

        itb_box_cur = inner_tb["bbox"] if inner_tb is not None else None
        excl_so_far = [b for b in (*outer_excl, itb_box_cur) if b is not None]

        # Score inner revision table candidates (ruled grid at top-right OR stacked directly above inner TB)
        best_irev_box: list[int] | None = None
        best_irev_score = 0.0
        for tbl in cand_tables:
            tx, ty, tw, th = tbl
            if any(_iou(tbl, eb) > 0.25 or _pt_in_bbox(*_bbox_center(tbl), eb, pad=2) for eb in excl_so_far):
                continue
            if tw > 0.55 * fw or th > 0.55 * fh:
                continue
            inside = [tk for tk in tokens if _pt_in_bbox(*_bbox_center(tk["bbox"]), tbl, pad=2)]
            blob = " ".join(str(t.get("text", "")) for t in inside)
            hits = len(inner_rev_kw.findall(blob))
            has_dates = bool(re.search(r"\d{2,4}[./,-]\d{1,2}[./,-]\d{1,4}", blob))
            has_rev_tag = bool(re.search(r"\bREVISION\s+RECORD\b|\bREV[.,]?\s*NO|\bX-\d{2}\b|改即|改訂", blob, re.I))
            top_or_right_col = ty <= fy + 0.28 * fh or (tx + tw) >= fx + 0.58 * fw
            if (hits >= 2 or (hits >= 1 and has_dates) or has_rev_tag) and top_or_right_col:
                sc = hits * 3.0 + (2.5 if has_dates else 0.0) + (3.5 if has_rev_tag else 0.0) + (1.5 if top_or_right_col else 0.0)
                if sc > best_irev_score:
                    best_irev_score = sc
                    best_irev_box = list(tbl)

        if best_irev_box is None and inner_rev is None:
            # Text-line fallback for lightly ruled / stacked inner revision tables (e.g. above inner TB)
            ir_anchor_x0 = itb_box_cur[0] if itb_box_cur else (fx + int(0.55 * fw))
            ir_anchor_x1 = (itb_box_cur[0] + itb_box_cur[2]) if itb_box_cur else (fx + fw)
            ir_max_y = itb_box_cur[1] if itb_box_cur else (fy + int(0.50 * fh))
            ir_lines = [
                ln for ln in lines
                if _pt_in_bbox(*_bbox_center(ln["bbox"]), fbox, pad=2)
                and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), eb, pad=2) for eb in excl_so_far)
                and ln["bbox"][0] >= ir_anchor_x0 - 30
                and (ln["bbox"][0] + ln["bbox"][2]) <= ir_anchor_x1 + 30
                and (ln["bbox"][1] + ln["bbox"][3]) <= ir_max_y + 16
                and (
                    re.search(r"\bREVISION\s+RECORD\b|\bREV[.,]?\s*NO|\bX-\d{2}\b|改即|改訂|履歴", ln["text"], re.I)
                    or (
                        len(inner_rev_kw.findall(ln["text"])) >= 1
                        and re.search(r"\d{2,4}[./,-]\d{1,2}[./,-]\d{1,4}", ln["text"])
                    )
                )
            ]
            if ir_lines:
                best_irev_box = _union_boxes([ln["bbox"] for ln in ir_lines])
                best_irev_box[0] = max(fx, min(best_irev_box[0], ir_anchor_x0))
                best_irev_box[2] = max(best_irev_box[2], ir_anchor_x1 - best_irev_box[0])

        if best_irev_box is not None and inner_rev is None:
            # Also absorb touching revision rows aligned in the same column above/below best_irev_box
            irev_cells = [best_irev_box]
            gap_r = max(14, int(0.015 * max(fw, fh)))
            ch_ir = True
            while ch_ir:
                ch_ir = False
                ur = _union_boxes(irev_cells)
                for tbl in cand_tables:
                    if tbl in irev_cells or any(_iou(tbl, eb) > 0.25 or _pt_in_bbox(*_bbox_center(tbl), eb, pad=2) for eb in excl_so_far):
                        continue
                    touches_r = (
                        ur[0] - gap_r <= tbl[0] + tbl[2]
                        and tbl[0] - gap_r <= ur[0] + ur[2]
                        and ur[1] - gap_r <= tbl[1] + tbl[3]
                        and tbl[1] - gap_r <= ur[1] + ur[3]
                    )
                    if not touches_r or abs(tbl[0] - ur[0]) > 0.15 * fw:
                        continue
                    in_c = [tk for tk in tokens if _pt_in_bbox(*_bbox_center(tk["bbox"]), tbl, pad=2)]
                    bl_c = " ".join(str(t.get("text", "")) for t in in_c)
                    if inner_rev_kw.search(bl_c) or re.search(r"\d{2,4}[./,-]\d{1,2}[./,-]\d{1,4}|\bX-\d{2}\b|改即|改訂", bl_c, re.I):
                        irev_cells.append(tbl)
                        ch_ir = True
            best_irev_box = _union_boxes(irev_cells)
            irev_toks = [tk for tk in tokens if _pt_in_bbox(*_bbox_center(tk["bbox"]), best_irev_box, pad=2)]
            inner_rev = {
                "bbox": best_irev_box,
                "label": "INNER REVISION TABLE",
                "kind": "inner_revision",
                "rows": [ln["text"] for ln in _group_tokens_into_lines(irev_toks)],
            }
            excl_so_far.append(best_irev_box)

        # Inner legend / Characteristic Control No. legend pills inside inner frame
        leg_lines_in: list[dict[str, Any]] = []
        for ln in lines:
            cx, cy = _bbox_center(ln["bbox"])
            if not _pt_in_bbox(cx, cy, fbox, pad=2):
                continue
            if any(_pt_in_bbox(cx, cy, ob, pad=2) for ob in outer_excl):
                continue
            if legend_kw.search(ln["text"]):
                leg_lines_in.append(ln)
        if leg_lines_in and inner_legend is None:
            leg_u = _union_boxes([l["bbox"] for l in leg_lines_in])
            lx0 = max(fx, leg_u[0] - max(60, int(0.05 * fw)))
            ly0 = max(fy, leg_u[1] - 12)
            lx1 = min(fx + fw, leg_u[0] + leg_u[2] + max(60, int(0.05 * fw)))
            ly1 = min(fy + fh, leg_u[1] + leg_u[3] + max(44, int(0.05 * fh)))
            inner_legend = {
                "bbox": [int(lx0), int(ly0), max(1, int(lx1 - lx0)), max(1, int(ly1 - ly0))],
                "label": "INNER CHARACTERISTIC LEGEND",
                "kind": "inner_legend",
                "rows": [l["text"] for l in leg_lines_in],
            }

        # Inner notes (numbered NOTE pills / NOTE header / CJK note blocks inside inner frame)
        notes_in_frame = _detect_notes_and_numbered_items(
            W,
            H,
            tokens,
            [ln for ln in lines if _pt_in_bbox(*_bbox_center(ln["bbox"]), fbox, pad=4)],
            itb_box_cur or outer_tb_box,
            (inner_rev["bbox"] if inner_rev else outer_rev_box),
            extra_excluded_boxes=[b for b in (*outer_excl, inner_legend["bbox"] if inner_legend else None) if b is not None],
            tables=cand_tables,
        )
        cjk_lines_in = [
            ln for ln in lines
            if _pt_in_bbox(*_bbox_center(ln["bbox"]), fbox, pad=2)
            and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), eb, pad=2) for eb in excl_so_far)
            and contains_cjk_text(ln["text"])
            and not re.search(r"SECTION|DETAIL|VIEW", ln["text"], re.I)
        ]
        note_boxes_all: list[list[int]] = []
        if notes_in_frame.get("bbox"):
            note_boxes_all.append(notes_in_frame["bbox"])
        cjk_note_entries: list[dict[str, Any]] = []
        # Cluster vertically adjacent CJK lines (note block inside inner frame) without merging distant view labels
        if cjk_lines_in:
            cjk_lines_in.sort(key=lambda l: (l["bbox"][0] // max(80, int(0.12 * fw)), l["bbox"][1]))
            clusters_cjk: list[list[dict[str, Any]]] = []
            for cl in cjk_lines_in:
                placed = False
                for clst in clusters_cjk:
                    last = clst[-1]["bbox"]
                    dx_c = abs(cl["bbox"][0] - last[0])
                    dy_c = abs(cl["bbox"][1] - (last[1] + last[3]))
                    if dx_c <= max(140, int(0.14 * fw)) and dy_c <= max(45, int(0.055 * fh)):
                        clst.append(cl)
                        placed = True
                        break
                if not placed:
                    clusters_cjk.append([cl])
            for clst in clusters_cjk:
                if len(clst) >= 2 or notes_in_frame.get("bbox"):
                    ub_c = _union_boxes([c["bbox"] for c in clst])
                    if len(clst) >= 2:
                        note_boxes_all.append(ub_c)
                    for idx_c, cl in enumerate(clst, start=1):
                        cjk_note_entries.append({
                            "number": f"cjk_{idx_c}",
                            "text": cl["text"],
                            "bbox": list(cl["bbox"]),
                        })

        if (note_boxes_all or notes_in_frame.get("numbered_notes") or cjk_note_entries) and inner_notes is None:
            merged_nb = _union_boxes(note_boxes_all) if note_boxes_all else None
            raw_in_lines = list(notes_in_frame.get("raw_lines") or [])
            for cl in cjk_lines_in:
                if cl["text"] not in raw_in_lines:
                    raw_in_lines.append(cl["text"])
            inner_notes = {
                "bbox": merged_nb,
                "label": "INNER NOTES",
                "kind": "inner_notes",
                "numbered_notes": list(notes_in_frame.get("numbered_notes") or []),
                "cjk_notes": cjk_note_entries,
                "raw_lines": raw_in_lines,
            }

        from_emb = any(
            float(e.get("coverage", 0.0)) >= 0.05
            and isinstance(e.get("bbox_px"), (list, tuple))
            and _iou(fbox, e["bbox_px"]) > 0.72
            for e in (embedded_images or ())
        )
        has_nested_sub = (
            (inner_tb, inner_rev, inner_legend, inner_notes) != prev_has_sub
            or any(
                sub is not None
                and isinstance(sub.get("bbox"), (list, tuple))
                and len(sub["bbox"]) >= 4
                and _pt_in_bbox(*_bbox_center(sub["bbox"]), fbox, pad=4)
                for sub in (inner_tb, inner_rev, inner_legend, inner_notes)
            )
        )
        if not (from_emb or has_nested_sub):
            continue

        verified_frames.append(fbox)
        # Record thin border margins along inner frame edges (inner grid zone band)
        strip_t = max(8, min(28, int(round(0.018 * min(fw, fh)))))
        border_strips.extend([
            [fx, fy, fw, strip_t],
            [fx, fy + fh - strip_t, fw, strip_t],
            [fx, fy, strip_t, fh],
            [fx + fw - strip_t, fy, strip_t, fh],
        ])

    return {
        "inner_frames": verified_frames,
        "inner_title_block": inner_tb,
        "inner_revision": inner_rev,
        "inner_legend": inner_legend,
        "inner_notes": inner_notes,
        "border_strips": border_strips,
    }


# ---------------------------------------------------------------------------
# Title Block Metadata Extraction
# ---------------------------------------------------------------------------

def _extract_title_block_metadata(
    tb_tokens: list[dict[str, Any]],
    notes_lines: list[str],
    all_lines: list[dict[str, Any]],
    all_tokens: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract material, finish, scale, projection, units, drawing no., rev, weight & general tolerance."""
    tb_lines = _group_tokens_into_lines(tb_tokens)
    tb_text = "\n".join(ln["text"] for ln in tb_lines)
    notes_text = "\n".join(notes_lines)
    full_text = "\n".join(ln["text"] for ln in all_lines)

    combined_spec_text = "\n".join(part for part in (tb_text, notes_text, full_text) if part)

    # 1. Material (check NOTES first for full material specs, then same-line title block label, then alloy regex)
    material: str | None = None
    _mat_noise_rx = re.compile(
        r"^(?:MATER\s*IAL|MATERIAL|FINISH|SCALE|REV|DATE|NO|NONE|SPEC|ENG(?:INEER(?:ING)?)?|ENGINEERINGREVIE[W]?|D[I1N]{1,3}ENS[I1]ONS?\s*ARE|D[I1]M?NS[I1]ONS?|DEC[I1]MALS?|TOLERANCES?|UNLESS|DIMENSIONS|DRAFT|CHECKED|DRAWN|APPROVED)\b",
        re.I,
    )
    # Match "MATERIAL:" on same line, or directly beneath header line in notes_text (prefer spaced lines over glued OCR duplicates)
    def _clean_mat_cand(raw_val: str) -> str | None:
        cand = re.split(
            r"\b(?:FINISH|FIN1SH|SCALE|DRAWN|DATE|REV|WEIGHT|MASS|TOLERANCE|QTY|SHEET|DETERMINED|CHARACTERISTICS)\b",
            raw_val,
            flags=re.I,
        )[0].strip(" :;,-.")
        if (
            len(cand) >= 3
            and not _mat_noise_rx.match(cand)
            and not re.match(r"^(?:MATER[I1]AL|ER1AL|TOLERANCES)\b", cand, re.I)
            and not re.search(r"NOTESPEC|SEE\s+NOTE|/NOTE|PER\s+NOTES|SOLV[EI]|PROPERTY", cand, re.I)
        ):
            return cand
        return None

    _mat_hdr_rx = re.compile(r"\b(?:MATER[I1]AL|MAT['’]?L|MAT\.)\b[ \t]*[:=\-]?[ \t]*(.*)$", re.I)
    if notes_text:
        n_lines = [ln.strip() for ln in notes_text.splitlines() if ln.strip()]
        note_mat_cands: list[str] = []
        for idx, nline in enumerate(n_lines):
            mm = _mat_hdr_rx.search(nline)
            if not mm:
                continue
            c_same = _clean_mat_cand(mm.group(1))
            if c_same:
                note_mat_cands.append(c_same)
                continue
            for nxt in n_lines[idx + 1 : idx + 4]:
                if re.fullmatch(r"(?:MATER[I1]AL|MAT['’]?L|MAT\.)[ \t]*[:=\-]?", nxt, re.I):
                    continue
                if re.match(r"^(?:FIN[I1]SH|UNLESS|TOLERANCES|ISO\s*2768|NOTE|HEAT\s+TREAT)\b", nxt, re.I):
                    break
                c_nxt = _clean_mat_cand(nxt)
                if c_nxt:
                    note_mat_cands.append(c_nxt)
                    if " " in c_nxt and not re.match(r"^(?:SHALL|DETERMINED|PROPERTIES)\b", c_nxt, re.I):
                        break
        if note_mat_cands:
            # Prefer spaced OCR read (e.g. "CARBON STEEL ...") over glued fallback
            spaced = [c for c in note_mat_cands if " " in c]
            material = spaced[0] if spaced else note_mat_cands[0]

    if not material:
        for tline in tb_text.splitlines():
            mm = _mat_hdr_rx.search(tline)
            if mm:
                c_tb = _clean_mat_cand(mm.group(1))
                if c_tb:
                    material = c_tb
                    break
    if not material:
        m_alloy = re.search(
            r"\b((?:AISI|ASTM|SAE|DIN|EN|ISO)(?:\s+[A-Z]*\d[A-Z0-9\-]*|[A-Z\-]*\d+[A-Z0-9\-]*)(?:\s+GRADE\s+\d+)?|S355(?:J2)?|HARDWARE\s+STEEL[^\n,.]{0,35}|CARBON\s+STEEL(?:\s+PER\s+[^\n.;]{3,50})?|STEEL\s+WITH\s+MINIMUM\s+YIELD[^\n.;]{3,45}|ALUMIN(?:UM|IUM)\s*\d{4}(?:-T\d+)?|STAINLESS\s+STEEL(?:\s*\d{3}[L]?)?|SS\s*3(?:04|16)[L]?|6061-T6|7075-T6|304L?|316L?|BRASS|COPPER|TITANIUM|DELRIN|POM|ABS)\b",
            notes_text + "\n" + tb_text + "\n" + full_text,
            re.IGNORECASE,
        )
        if m_alloy:
            material = m_alloy.group(1).strip()

    # 2. Finish / Coating (prefer notes_text, same-line match in title block)
    finish: str | None = None
    _fin_noise_rx = re.compile(
        r"^(?:DIMENSIONS|TOLERANCES|UNLESS|SPECIFIED|DRAWING|THIRD|FIRST|NONE|REPARED|PREPARED|CHECKED|DRAWN|APPROVED|ANGLE|PRO[JUE1]*ECT|AND\s+COATING\s+MUST|MUST\s+MEET)\b",
        re.I,
    )
    for src_fin in (notes_text, tb_text):
        if finish:
            break
        for m_fin in re.finditer(
            r"\b(?:SURFACE\s+FINISH|FIN[I1]SH|COATING|PLATING|TREATMENT)[ \t]*[:=\-]?[ \t]*([^\n]{2,80})",
            src_fin,
            re.IGNORECASE,
        ):
            cand = re.split(r"\b(?:MATERIAL|SCALE|DRAWN|DATE|REV|WEIGHT|MASS|SHEET|TOLERANCE|THIRD|FIRST)\b", m_fin.group(1), flags=re.I)[0]
            cand = cand.strip(" :;,-.")
            if len(cand) >= 2 and not _fin_noise_rx.match(cand):
                finish = cand
                break
    if not finish:
        m_surf = re.search(
            r"\b(Ra\s*\d+(?:[.,]\d+)?\s*(?:µm|um|μm)?|DACROMET\s*\d*|GEOMET\s*\d*[^\n,.;]{0,20}|PLATING\s+A3C[^\n;]{0,30}|GALVANIZ(?:ED|ING)|PHOSPHAT(?:ED|ING|E)|CADMIUM\s+PLAT(?:ED|ING)|ANODIZ(?:ED|ING)|ZINC\s+PLAT(?:ED|ING)|POWDER\s+COAT(?:ED|ING)?|BLACK\s+OXIDE|PASSIVAT(?:ED|ION)|CHROMAT(?:E|ED)|NICKEL\s+PLAT(?:ED|ING))\b",
            notes_text + "\n" + tb_text + "\n" + full_text,
            re.IGNORECASE,
        )
        if m_surf:
            finish = m_surf.group(1).replace(",", ".").strip()

    # 3. Scale (handles "SCALE 1:5", "2024SCALE 1:5", "SCALE2,000", and split "SCALE 2" + adjacent "000" token)
    scale: str | None = None
    tb_plus_full = tb_text + "\n" + full_text
    m_sc = re.search(
        r"(?<![A-Z])SCALE[ \t]*[:=\-]?[ \t]*(\d+(?:[ \t]*[.,][ \t]*\d+)?[ \t]*[:/][ \t]*\d+(?:[ \t]*[.,][ \t]*\d+)?|\d+[ \t]*[.,][ \t]*\d+|NTS|NONE)\b",
        tb_plus_full,
        re.IGNORECASE,
    )
    if m_sc:
        scale = re.sub(r"\s+", "", m_sc.group(1)).replace(",", ".")
    else:
        # Check for split "SCALE <int>" + nearby "000" fractional token in tb_tokens (without hallucinating missing leading digits)
        for st in tb_tokens:
            st_u = str(st.get("text", "")).upper()
            if "SCALE" not in st_u:
                continue
            sx, sy, sw, sh = st["bbox"]
            scy = sy + sh / 2.0
            near = sorted(
                (
                    t for t in tb_tokens
                    if t is not st
                    and t["bbox"][0] >= sx - 10
                    and t["bbox"][0] <= sx + max(280, 14 * sh)
                    and abs((t["bbox"][1] + t["bbox"][3] / 2.0) - scy) <= max(14, 0.55 * max(sh, t["bbox"][3]))
                ),
                key=lambda t: t["bbox"][0],
            )
            m_inline_int = re.search(r"(?<![A-Z])SCALE[ \t]*[:=\-]?[ \t]*(\d{1,2})\b", st_u)
            num_toks: list[str] = [m_inline_int.group(1)] if m_inline_int else []
            for nt in near:
                nt_s = str(nt.get("text", "")).strip()
                if not nt_s:
                    continue
                if re.search(r"\b(?:WE[I1]GH[TI]|SHEET|SHECT|OF|DATE|REV|NONE)\b", nt_s, re.I):
                    break
                if re.fullmatch(r"\d+(?:[.,]\d+)?(?::\d+)?", nt_s):
                    num_toks.append(nt_s.replace(",", "."))
                elif re.fullmatch(r"[:=\-]", nt_s):
                    continue
                else:
                    break
            if len(num_toks) >= 2 and re.fullmatch(r"\d{1,2}", num_toks[0]) and re.fullmatch(r"\d{3}", num_toks[1]) and int(num_toks[0]) > 0:
                scale = f"{int(num_toks[0])}.{num_toks[1]}"
                break
            elif any(":" in nt_s for nt_s in num_toks):
                scale = next(nt_s for nt_s in num_toks if ":" in nt_s)
                break
            elif num_toks and re.fullmatch(r"\d{1,2}", num_toks[0]) and 1 <= int(num_toks[0]) <= 50:
                scale = num_toks[0]
                break

    # 4. Projection (First / Third angle, including ISO-E / ISO-A and OCR typos)
    projection: str | None = None
    if re.search(r"\b(?:THIRD|3RD|KIRD|TH1RD)\s*ANGLE(?:\s*PRO[JUE1]*[CE]*[CT]*[I10]*[O0]*N?)?|\bISO[\s\-]*A\b", combined_spec_text, re.IGNORECASE):
        projection = "third_angle"
    elif re.search(r"\b(?:FIRST|1ST|F1RST)\s*ANGLE(?:\s*PRO[JUE1]*[CE]*[CT]*[I10]*[O0]*N?)?|\bISO[\s\-]*E\b", combined_spec_text, re.IGNORECASE):
        projection = "first_angle"

    # 5. Units (mm / in / cm) — prefer title-block + notes phrasing including OCR "NINCHES" / "DINIENSIONSARE"
    units: str | None = None
    src_tb_notes = (tb_text + "\n" + notes_text).upper()
    src_u = (tb_text + "\n" + notes_text + "\n" + full_text).upper()
    m_dim_are = re.search(
        r"(?:D[I1]M?[EI1N]{1,3}NS[I1]ONS?\s*(?:ARE\s*)?(?:IN\s*)?|ALL\s+DIMENSIONS\s+IN\s+)(MM|MILLIMET(?:ER|RE)S?|N?INCH(?:ES)?)\b",
        src_u,
    )
    if m_dim_are:
        phrase = m_dim_are.group(1)
        if "MM" in phrase or "MILLIMET" in phrase:
            units = "mm"
        elif "INCH" in phrase:
            units = "in"
    if not units:
        has_mm_tbn = bool(re.search(r"\bMM\b|MILLIMET|ISO\s*2768|TOLERANZKLASSE", src_tb_notes))
        has_in_tbn = bool(re.search(r"(?:^|\b)(?:IN\s*)?N?INCH(?:ES)?\b|\bUNITS?\s*[:=]?\s*IN(?:CH(?:ES)?)?\b", src_tb_notes))
        if has_in_tbn and not has_mm_tbn:
            units = "in"
        elif has_mm_tbn and not has_in_tbn:
            units = "mm"
        elif has_mm_tbn and has_in_tbn:
            units = "mm" if "ISO" in src_tb_notes else None
    if not units:
        has_mm = bool(re.search(r"\bMM\b|MILLIMET|ISO\s*2768|TOLERANZKLASSE", src_u))
        has_in = bool(re.search(r"(?:^|\b)(?:IN\s*)?N?INCH(?:ES)?\b|\bUNITS?\s*[:=]?\s*IN(?:CH(?:ES)?)?\b", src_u))
        if has_mm and not has_in:
            units = "mm"
        elif has_in and not has_mm:
            units = "in"
        elif has_mm and has_in:
            units = "mm" if "ISO" in src_u else None

    # 6. Drawing number (anchor-based, same line, must not match OCR 1-for-I words like "REVIS1ONS")
    drawing_number: str | None = None
    _dwg_noise_rx = re.compile(r"(?:REV[I1]S[I10]*NS?|D[I1]MENS[I10]*NS?|DESCR[I1]PT[I10]*N|SPEC[I1]F[I1]ED|PRO[JUE1]*ECT|NUMBER|SHEET)", re.I)
    for m_dwg in re.finditer(
        r"\b(?:DWG\.?[ \t]*NO\.?|DRAWING[ \t]*(?:NO\.?|NUMBER)|(?:TEIL|PART)[\s\-]*NR\.?|PART[ \t]*NO\.?|P/N|DRG\.?[ \t]*NO\.?|(?:DATEINAME|FILE[ \t]*NAME))[ \t]*(?:/[ \t]*(?:PART|TEIL)[\s\-]*NR\.?)?[ \t]*[:=\-#]?[ \t]*([A-Z0-9][A-Z0-9\-_.]{2,24})\b",
        tb_text + "\n" + full_text,
        re.IGNORECASE,
    ):
        cand = m_dwg.group(1).strip()
        digit_cnt = len(re.findall(r"\d", cand))
        if (
            digit_cnt >= 2
            and not _dwg_noise_rx.search(cand)
            and not re.fullmatch(r"(?:NO|NUMBER|REV|DATE|SCALE|SHEET|TITLE|SIZE|PROPRIETARY)", cand, re.I)
        ):
            drawing_number = cand
            break
    if drawing_number is None and tb_tokens:
        for dt in tb_tokens:
            dt_u = str(dt.get("text", "")).upper()
            if not re.search(r"(?:TEIL[\s\-]*NR|PART[\s\-]*NR|DWG\.?\s*NO|FILE\s*NAME|DATEINAME)", dt_u):
                continue
            dx, dy, dw, dh = dt["bbox"]
            for nt in tb_tokens:
                if nt is dt:
                    continue
                nx, ny, nw, nh = nt["bbox"]
                if nx >= dx - 20 and nx <= dx + max(420, int(10 * dh)) and ny >= dy - 10 and ny <= dy + dh + max(90, int(3.0 * dh)):
                    cand = re.sub(r"A[0-4]$", "", str(nt.get("text", "")).strip()) if re.search(r"-[A-Z0-9]+A[0-4]$", str(nt.get("text", "")).strip()) else str(nt.get("text", "")).strip()
                    if len(re.findall(r"\d", cand)) >= 2 and re.fullmatch(r"[A-Z0-9][A-Z0-9\-_.]{3,24}", cand, re.I) and not _dwg_noise_rx.search(cand):
                        drawing_number = cand
                        break
            if drawing_number:
                break

    # 7. Revision
    revision: str | None = None
    m_rev = re.search(r"\bREV(?:ISION)?\.?[ \t]*[:=\-]?[ \t]*([A-Z]|\d{1,2})\b", tb_text, re.IGNORECASE)
    if m_rev and not re.fullmatch(r"(?:NO|BY|DATE|ZONE|DESC)", m_rev.group(1), re.I):
        revision = m_rev.group(1).upper()

    # 8. Weight / Mass (handles OCR "WE1GHT(REFERENCE)= 0 . 72 KGSHECT", "WE1GHT (REFERENCE1:0,1 KG", without inventing ambiguous digits after '|')
    weight: str | None = None
    m_wt = re.search(
        r"\b(?:WE[I1]GH[TI]|MASS|WT\.?)(?:[ \t]*\([^)\n]{0,28}?(?:\)|(?=[ \t]*[:=])))?[ \t]*[:=\-)]*[ \t]*(\d+(?:[ \t]*[.,][ \t]*\d+)?)[ \t]*(kg|g|lbs?|oz)(?=\b|sheet|shect|sme+t|seet|[^a-z]|$)",
        tb_text + "\n" + notes_text,
        re.IGNORECASE,
    )
    if m_wt and re.search(r"\d", m_wt.group(1)):
        num_clean = re.sub(r"\s+", "", m_wt.group(1)).replace(",", ".")
        unit_clean = m_wt.group(2).lower()
        weight = f"{num_clean} {unit_clean}"
    else:
        m_wt_hdr = re.search(
            r"\b(?:WE[I1]GH[TI]|MASS|WT\.?)[ \t]*\([ \t]*(GR|GRAMS?|G|KG|KGS|LBS?|OZ)[ \t]*\)[ \t]*[:=\-]*[ \t]*(\d+(?:[ \t]*[.,][ \t]*\d+)?)\b",
            tb_text + "\n" + notes_text,
            re.IGNORECASE,
        )
        if m_wt_hdr and re.search(r"\d", m_wt_hdr.group(2)):
            num_clean = re.sub(r"\s+", "", m_wt_hdr.group(2)).replace(",", ".")
            u_raw = m_wt_hdr.group(1).lower()
            unit_clean = "g" if u_raw in ("gr", "gram", "grams", "g") else ("kg" if u_raw in ("kg", "kgs") else u_raw)
            weight = f"{num_clean} {unit_clean}"
    if weight is None and tb_tokens:
        for hdr_tok in tb_tokens:
            htxt = str(hdr_tok.get("text") or "").strip()
            m_hdr = re.match(
                r"^(?:WE[I1]GH[TI]|MASS|WT\.?)(?:[ \t]*\([ \t]*(GR|GRAMS?|G|KG|KGS|LBS?|OZ)[ \t]*\))?[ \t]*[:=\-]*$",
                htxt,
                re.IGNORECASE,
            )
            if not m_hdr:
                continue
            hx, hy, hw, hh = [float(v) for v in hdr_tok["bbox"][:4]]
            hcy = hy + 0.5 * hh
            row_cands = []
            for nt in tb_tokens:
                if nt is hdr_tok:
                    continue
                nx, ny, nw, nh = [float(v) for v in nt["bbox"][:4]]
                ncy = ny + 0.5 * nh
                if abs(ncy - hcy) <= max(16.0, max(hh, nh)) and (hx + hw - 4.0) <= nx <= (hx + hw + 280.0):
                    m_val_tok = re.match(r"^\s*(\d+(?:[.,]\d+)?)\s*(kg|g|lbs?|oz)?\s*$", str(nt.get("text") or ""), re.I)
                    if m_val_tok:
                        row_cands.append((nx - (hx + hw), m_val_tok))
            if row_cands:
                row_cands.sort(key=lambda it: it[0])
                m_vt = row_cands[0][1]
                num_clean = m_vt.group(1).replace(",", ".")
                u_tok = (m_vt.group(2) or m_hdr.group(1) or "").lower()
                if u_tok in ("gr", "gram", "grams", "g"):
                    weight = f"{num_clean} g"
                elif u_tok in ("kg", "kgs"):
                    weight = f"{num_clean} kg"
                elif u_tok:
                    weight = f"{num_clean} {u_tok}"
                if weight:
                    break

    # 9. General Tolerance (passed to Stage 1 parser; capture XX=/XXX=/XXXX=/ANGLES= and clean ISO/PLACE clauses)
    gen_tol_clauses: list[str] = []
    _tol_clause_rx = re.compile(
        r"(?:\bPLACE\b|ISO\s*2768|TOLERANZKLASSE|(?:\.?X+|X+\.X+)\s*[=:±]\s*[±+\-]?\s*\.?\d+|\bX{2,5}\s*[=:±]|\bANGLES?\s*[=:±]|\bANGLE\s*±|\bFRACTIONS?\s*=|UNLESS\s+OTHERWISE\s+SPECIF[I1]ED[^\n]{0,80}(?:ISO|2768|DIN|ASME|DECIMAL|TOLERANCE|PER\b))",
        re.I,
    )
    _iso_missing_cls_rx = re.compile(r"\bISO\s*2768\s*[-–—:/\s]*$", re.I)
    _iso_cls_tok_rx = re.compile(r"^[-–—:/\s]*([fmcvFMCV](?:[hkltHKLT])?)$")
    search_toks = list(tb_tokens)
    if all_tokens:
        seen_tb_ids = {id(t) for t in tb_tokens}
        for t in all_tokens:
            if id(t) not in seen_tb_ids:
                search_toks.append(t)

    _tol_hdr_words = {"MATERIAL", "FINISH", "SCALE", "DRAWN", "CHKD", "APPR", "DATE", "NAME", "SHEET", "SIZE", "REV"}
    for ln_obj in (tb_lines + [l for l in all_lines if l not in tb_lines and _iso_missing_cls_rx.search(l["text"])]):
        t = ln_obj["text"]
        if re.search(r"\b(?:WE[I1]GH[TI]|KGSHECT|KGSMEET|PERMISSIONKG)\b", t, re.I) and "TOLER" not in t.upper() and "ISO" not in t.upper() and "X=" not in t.upper():
            continue
        if _tol_clause_rx.search(t):
            cand_clause = t
            # If ISO 2768 ends with "-" or has no class letter yet, look RIGHT and BELOW in adjacent cells for class (m/f/c/v/mK...)
            if _iso_missing_cls_rx.search(t.strip()) and isinstance(ln_obj.get("bbox"), (list, tuple)) and len(ln_obj["bbox"]) >= 4:
                ax, ay, aw, ah = [float(v) for v in ln_obj["bbox"][:4]]
                acy = ay + ah / 2.0
                # Narrow anchor near end of ISO 2768- if multi-word line
                iso_sub_toks = [
                    tk for tk in search_toks
                    if "2768" in str(tk.get("text", ""))
                    and (ax - 10.0) <= tk["bbox"][0] <= (ax + aw + 10.0)
                    and abs((tk["bbox"][1] + tk["bbox"][3] / 2.0) - acy) <= max(16.0, ah)
                ]
                if iso_sub_toks:
                    itk = iso_sub_toks[0]["bbox"]
                    ax_anchor, ay_anchor, aw_anchor, ah_anchor = float(itk[0]), float(itk[1]), float(itk[2]), float(itk[3])
                else:
                    ax_anchor, ay_anchor, aw_anchor, ah_anchor = ax, ay, aw, ah
                acy_a = ay_anchor + ah_anchor / 2.0
                right_cands: list[tuple[float, str]] = []
                below_cands: list[tuple[float, str]] = []
                for tk in search_toks:
                    ts = str(tk.get("text", "")).strip()
                    if not ts or ts.upper() in _tol_hdr_words:
                        continue
                    mc = _iso_cls_tok_rx.fullmatch(ts)
                    if not mc:
                        continue
                    cls_cand = mc.group(1)
                    tx, ty, tw, th = [float(v) for v in tk["bbox"][:4]]
                    tcy = ty + th / 2.0
                    tcx = tx + tw / 2.0
                    # Right neighbor on same row
                    if abs(tcy - acy_a) <= max(20.0, 1.5 * ah_anchor) and -4.0 <= (tx - (ax_anchor + aw_anchor)) <= max(220.0, 5.0 * ah_anchor):
                        right_cands.append((tx - (ax_anchor + aw_anchor), cls_cand))
                    # Cell directly below ISO 2768-
                    elif 0.0 < (ty - (ay_anchor + ah_anchor)) <= max(48.0, 2.6 * ah_anchor) and (
                        (ax - 12.0 <= tcx <= ax + aw + 12.0) or abs(tcx - (ax_anchor + aw_anchor / 2.0)) <= max(110.0, 2.5 * ah_anchor)
                    ):
                        below_cands.append((ty - (ay_anchor + ah_anchor), cls_cand))
                chosen_cls = None
                if right_cands:
                    right_cands.sort(key=lambda pair: pair[0])
                    chosen_cls = right_cands[0][1]
                elif below_cands:
                    below_cands.sort(key=lambda pair: pair[0])
                    chosen_cls = below_cands[0][1]
                if chosen_cls:
                    cand_clause = f"{t.strip()}{chosen_cls}" if t.strip().endswith("-") else f"{t.strip()}-{chosen_cls}"
            gen_tol_clauses.append(cand_clause)

    for s_n in notes_lines:
        if re.search(r"\b(?:WE[I1]GH[TI]|KGSHECT|KGSMEET|PERMISSIONKG)\b", s_n, re.I) and "TOLER" not in s_n.upper() and "ISO" not in s_n.upper() and "X=" not in s_n.upper():
            continue
        if _tol_clause_rx.search(s_n):
            gen_tol_clauses.append(s_n)

    gen_tol_text = " ; ".join(dict.fromkeys(gen_tol_clauses)) if gen_tol_clauses else None
    gen_tol_obj = parse_general_tolerance(gen_tol_text) if gen_tol_text else None
    if gen_tol_obj is not None and not (gen_tol_obj.iso_class or gen_tol_obj.place_tolerances or gen_tol_obj.angular_tolerance is not None):
        gen_tol_obj = None

    if gen_tol_obj is not None:
        gen_tol_status = "applied"
    elif gen_tol_text and re.search(r"\b(?:ISO\s*2768|GENERAL\s+TOLERANC)\b", gen_tol_text, re.I):
        gen_tol_status = "class_missing"
    else:
        gen_tol_status = "none"

    return TitleBlockMetadata(
        material=material,
        finish=finish,
        scale=scale,
        projection=projection,
        units=units,
        drawing_number=drawing_number,
        revision=revision,
        weight=weight,
        general_tolerance_text=gen_tol_text,
        general_tolerance=gen_tol_obj.to_dict() if gen_tol_obj else None,
        general_tolerance_status=gen_tol_status,
    ).to_dict()


# ---------------------------------------------------------------------------
# View Segmentation & Isometric Detection
# ---------------------------------------------------------------------------

def _measure_oblique_line_ratio(gray_crop: np.ndarray) -> float:
    """Measure fraction of straight line length at ~30 deg / oblique isometric angles vs orthogonal 0/90."""
    if gray_crop.size == 0 or min(gray_crop.shape[:2]) < 30:
        return 0.0
    h, w = gray_crop.shape[:2]
    sc = min(1.0, 600.0 / max(h, w))
    work = gray_crop if sc >= 0.95 else cv2.resize(gray_crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(work, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=35, minLineLength=max(16, min(work.shape) // 10), maxLineGap=6)
    if lines is None or len(lines) == 0:
        return 0.0

    ortho_len = 0.0
    oblique_len = 0.0
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        ang = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))) % 180.0
        # Orthogonal: within +-6 deg of 0, 90, 180
        if ang <= 6.0 or ang >= 174.0 or abs(ang - 90.0) <= 6.0:
            ortho_len += length
        elif 20.0 <= ang <= 42.0 or 138.0 <= ang <= 160.0 or abs(ang - 60.0) <= 8.0 or abs(ang - 120.0) <= 8.0:
            oblique_len += length

    total = ortho_len + oblique_len
    if total <= 1e-3:
        return 0.0
    return round(oblique_len / total, 3)


def _has_circular_face(crop: np.ndarray) -> bool:
    """Return True if crop contains prominent 2D orthographic circular contour(s), not isometric ellipses."""
    if crop.size == 0 or min(crop.shape[:2]) < 30:
        return False
    h, w = crop.shape[:2]
    _, bin_inv = cv2.threshold(crop, 215, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(bin_inv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_r_c = min(h, w) * 0.15
    for c in cnts:
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        area = cv2.contourArea(c)
        if area < 45.0:
            continue
        circ = 4.0 * math.pi * area / (peri * peri)
        if circ >= 0.80:
            _, (cw, ch), _ = cv2.minAreaRect(c)
            if min(cw, ch) >= min_r_c and (min(cw, ch) / max(1.0, max(cw, ch))) >= 0.85:
                return True
    return False


def _tighten_box_to_mask(box: list[int], mask: np.ndarray) -> list[int] | None:
    """Shrink `[x, y, w, h]` to the bounding rectangle of non-zero pixels in `mask`."""
    H, W = mask.shape[:2]
    x0 = max(0, int(box[0]))
    y0 = max(0, int(box[1]))
    x1 = min(W, int(box[0] + box[2]))
    y1 = min(H, int(box[1] + box[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    sub = mask[y0:y1, x0:x1]
    ys, xs = np.nonzero(sub)
    if len(xs) < 25:
        return None
    nx0 = x0 + int(np.min(xs))
    ny0 = y0 + int(np.min(ys))
    nx1 = x0 + int(np.max(xs)) + 1
    ny1 = y0 + int(np.max(ys)) + 1
    return [nx0, ny0, max(1, nx1 - nx0), max(1, ny1 - ny0)]


def _boxes_overlap(a: list[int], b: list[int], pad: int = 0) -> bool:
    return (
        a[0] - pad < b[0] + b[2]
        and b[0] - pad < a[0] + a[2]
        and a[1] - pad < b[1] + b[3]
        and b[1] - pad < a[1] + a[3]
    )


def _clip_box_away_from_excluded(
    box: list[int],
    excluded_boxes: list[list[int]],
    mask: np.ndarray,
) -> list[int] | None:
    """Ensure a view box never overlaps any masked region (title block, revision table, legend, notes)."""
    cur = _tighten_box_to_mask(box, mask)
    if cur is None:
        return None
    for eb in excluded_boxes:
        if not _boxes_overlap(cur, eb):
            continue
        x0, y0, bw, bh = cur
        x1, y1 = x0 + bw, y0 + bh
        ex0, ey0, ew, eh = eb
        ex1, ey1 = ex0 + ew, ey0 + eh

        # Carve away the overlapping edge along whichever side leaves the larger non-overlapping sub-rectangle
        candidates: list[list[int]] = []
        if ex0 > x0 + 20:
            candidates.append([x0, y0, ex0 - x0 - 2, bh])
        if ex1 < x1 - 20:
            candidates.append([ex1 + 2, y0, x1 - (ex1 + 2), bh])
        if ey0 > y0 + 20:
            candidates.append([x0, y0, bw, ey0 - y0 - 2])
        if ey1 < y1 - 20:
            candidates.append([x0, ey1 + 2, bw, y1 - (ey1 + 2)])
        if not candidates:
            return None
        # Score each candidate by actual ink pixel count inside mask
        best_cand = None
        best_ink = -1
        for c in candidates:
            t_c = _tighten_box_to_mask(c, mask)
            if t_c is None:
                continue
            ink_cnt = int(np.count_nonzero(mask[t_c[1] : t_c[1] + t_c[3], t_c[0] : t_c[0] + t_c[2]]))
            if ink_cnt > best_ink:
                best_ink = ink_cnt
                best_cand = t_c
        if best_cand is None:
            return None
        cur = best_cand
    return _tighten_box_to_mask(cur, mask)


def _strip_inner_frame_lines(
    mask: np.ndarray,
    inner_frames: list[list[int]] | None,
) -> np.ndarray:
    """Strip ONLY thin straight perimeter/span rules of detected inner frames from unfilled `mask`.

    Never operates on filled contours (so thick or solid-filled shapes are preserved intact),
    and no-ops when `inner_frames` is empty.
    """
    if not inner_frames:
        return mask
    H, W = mask.shape[:2]
    work = mask.copy()
    thick_v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 13))
    thick_h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1))
    for fb in inner_frames:
        fx, fy, fw, fh = [int(v) for v in fb[:4]]
        x0, y0 = max(0, fx - 6), max(0, fy - 6)
        x1, y1 = min(W, fx + fw + 6), min(H, fy + fh + 6)
        rw, rh = x1 - x0, y1 - y0
        if rw < 80 or rh < 80:
            continue
        sub = (work[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
        hk_edge = max(40, int(0.55 * rw))
        vk_edge = max(40, int(0.55 * rh))
        hk_full = max(60, int(0.85 * rw))
        vk_full = max(60, int(0.85 * rh))

        h_edge = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk_edge, 1)))
        v_edge = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_edge)))
        h_full = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk_full, 1)))
        v_full = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_full)))

        # Exclude pixels belonging to thick filled blocks (>= 13 px thick)
        solid_h_thick = cv2.morphologyEx(sub, cv2.MORPH_OPEN, thick_v_kern)
        solid_v_thick = cv2.morphologyEx(sub, cv2.MORPH_OPEN, thick_h_kern)
        thin_h_edge = cv2.subtract(h_edge, solid_h_thick)
        thin_v_edge = cv2.subtract(v_edge, solid_v_thick)
        thin_h_full = cv2.subtract(h_full, solid_h_thick)
        thin_v_full = cv2.subtract(v_full, solid_v_thick)

        in_margin = np.zeros_like(sub)
        mx = max(14, int(0.065 * rw))
        my = max(14, int(0.065 * rh))
        in_margin[:my, :] = 255
        in_margin[max(0, rh - my) :, :] = 255
        in_margin[:, :mx] = 255
        in_margin[:, max(0, rw - mx) :] = 255

        rules = cv2.bitwise_or(
            cv2.bitwise_or(thin_h_full, thin_v_full),
            cv2.bitwise_and(cv2.bitwise_or(thin_h_edge, thin_v_edge), in_margin),
        )
        rules = cv2.dilate(rules, np.ones((5, 5), np.uint8), iterations=1)
        work[y0:y1, x0:x1][rules > 0] = 0
    return work


def _split_merged_view_cluster(
    box: list[int],
    mask: np.ndarray,
    excluded_boxes: list[list[int]],
    W: int,
    H: int,
    depth: int = 0,
) -> list[list[int]]:
    """Split a view cluster box if it contains separate views separated by an empty/white-space band."""
    tight = _tighten_box_to_mask(box, mask)
    if tight is None:
        return []
    bx, by, bw, bh = tight
    if depth >= 5 or (bw < 0.14 * W and bh < 0.14 * H):
        clipped = _clip_box_away_from_excluded(tight, excluded_boxes, mask)
        return [clipped] if clipped is not None else []

    sub = (mask[by : by + bh, bx : bx + bw] > 0).astype(np.float32)
    min_gap_x = max(14, int(0.012 * W))
    min_gap_y = max(14, int(0.014 * H))
    min_side_w = max(24, int(0.020 * W))
    min_side_h = max(24, int(0.020 * H))

    best_split: tuple[str, int, int, float] | None = None  # (axis, gap_start, gap_end, score)

    # 1. Check vertical split (left view vs right view separated by a low-ink column band)
    if bw >= 0.18 * W and bw > 2 * min_side_w + min_gap_x:
        col_density = np.mean(sub, axis=0)
        if len(col_density) >= 5:
            col_density = np.convolve(col_density, np.ones(3) / 3.0, mode="same")
        low_cols = col_density <= 0.008
        c_start: int | None = None
        for ci in range(min_side_w, bw - min_side_w):
            if low_cols[ci]:
                if c_start is None:
                    c_start = ci
            else:
                if c_start is not None:
                    gap_len = ci - c_start
                    if gap_len >= min_gap_x:
                        l_ink = int(np.sum(sub[:, :c_start]))
                        r_ink = int(np.sum(sub[:, ci:]))
                        if l_ink >= 160 and r_ink >= 160:
                            sc = float(gap_len) / float(max(min_gap_x, 1))
                            if best_split is None or sc > best_split[3]:
                                best_split = ("x", c_start, ci, sc)
                    c_start = None
        if c_start is not None:
            gap_len = (bw - min_side_w) - c_start
            if gap_len >= min_gap_x:
                l_ink = int(np.sum(sub[:, :c_start]))
                r_ink = int(np.sum(sub[:, bw - min_side_w :]))
                if l_ink >= 160 and r_ink >= 160:
                    sc = float(gap_len) / float(max(min_gap_x, 1))
                    if best_split is None or sc > best_split[3]:
                        best_split = ("x", c_start, bw - min_side_w, sc)
        # Fallback for oversized multi-view clusters bridged only by thin 1-4px leader lines
        if best_split is None and bw >= 0.25 * W:
            sub_u8 = (sub > 0).astype(np.uint8) * 255
            struct_v = cv2.erode(sub_u8, np.ones((5, 1), dtype=np.uint8))
            struct_density = np.mean(struct_v > 0, axis=0)
            if len(struct_density) >= 5:
                struct_density = np.convolve(struct_density, np.ones(3) / 3.0, mode="same")
            low_struct = (struct_density <= 0.002) & (col_density <= 0.018)
            min_gap_thin = max(24, int(0.011 * W))
            c_start = None
            for ci in range(min_side_w, bw - min_side_w):
                if low_struct[ci]:
                    if c_start is None:
                        c_start = ci
                else:
                    if c_start is not None:
                        gap_len = ci - c_start
                        if gap_len >= min_gap_thin:
                            l_ink = int(np.sum(struct_v[:, :c_start] > 0))
                            r_ink = int(np.sum(struct_v[:, ci:] > 0))
                            if l_ink >= 240 and r_ink >= 240:
                                sc = float(gap_len) / float(max(min_gap_thin, 1))
                                if best_split is None or sc > best_split[3]:
                                    best_split = ("x", c_start, ci, sc)
                        c_start = None

    # 2. Check horizontal split (top view vs bottom view separated by a low-ink row band)
    if bh >= 0.16 * H and bh > 2 * min_side_h + min_gap_y:
        row_density = np.mean(sub, axis=1)
        if len(row_density) >= 5:
            row_density = np.convolve(row_density, np.ones(3) / 3.0, mode="same")
        low_rows = row_density <= 0.008
        r_start: int | None = None
        for ri in range(min_side_h, bh - min_side_h):
            if low_rows[ri]:
                if r_start is None:
                    r_start = ri
            else:
                if r_start is not None:
                    gap_len = ri - r_start
                    if gap_len >= min_gap_y:
                        t_ink = int(np.sum(sub[:r_start, :]))
                        b_ink = int(np.sum(sub[ri:, :]))
                        if t_ink >= 160 and b_ink >= 160:
                            sc = float(gap_len) / float(max(min_gap_y, 1))
                            if best_split is None or sc > best_split[3]:
                                best_split = ("y", r_start, ri, sc)
                    r_start = None
        if r_start is not None:
            gap_len = (bh - min_side_h) - r_start
            if gap_len >= min_gap_y:
                t_ink = int(np.sum(sub[:r_start, :]))
                b_ink = int(np.sum(sub[bh - min_side_h :, :]))
                if t_ink >= 160 and b_ink >= 160:
                    sc = float(gap_len) / float(max(min_gap_y, 1))
                    if best_split is None or sc > best_split[3]:
                        best_split = ("y", r_start, bh - min_side_h, sc)

    if best_split is not None:
        axis, g0, g1, _ = best_split
        if axis == "x":
            b1 = [bx, by, g0, bh]
            b2 = [bx + g1, by, bw - g1, bh]
        else:
            b1 = [bx, by, bw, g0]
            b2 = [bx, by + g1, bw, bh - g1]
        return (
            _split_merged_view_cluster(b1, mask, excluded_boxes, W, H, depth + 1)
            + _split_merged_view_cluster(b2, mask, excluded_boxes, W, H, depth + 1)
        )

    clipped = _clip_box_away_from_excluded(tight, excluded_boxes, mask)
    return [clipped] if clipped is not None else []


_VIEW_LABEL_ONLY_RE = re.compile(
    r"^\s*(?:SECTION\s*[-–]?\s*[A-Z]\s*[-–]?\s*[A-Z]|SEC\.?\s+[A-Z]\s*[-–]?\s*[A-Z]|DETAIL\s*[-–]?\s*[A-Z]|"
    r"ISOMETRIC(?:\s+VIEW)?|ISO\s+VIEW|3D\s+VIEW|PICTORIAL|FRONT\s+VIEW|SIDE\s+VIEW|TOP\s+VIEW|PLAN\s+VIEW|"
    r"SCALE\s*[:=]?\s*\d+(?:[.,]\d+)?(?:\s*:\s*\d+(?:[.,]\d+)?)?)"
    r"(?:\s+SCALE\s*[:=]?\s*\d+(?:[.,]\d+)?(?:\s*:\s*\d+(?:[.,]\d+)?)?)?\s*$",
    re.I,
)


def _is_label_only_view_cluster(
    vb: list[int],
    mask: np.ndarray,
    tokens: list[dict[str, Any]],
    W: int,
    H: int,
) -> tuple[bool, str]:
    """Return `(True, label_text)` if `vb` is only a view label (e.g. 'SECTION A-A') without real part geometry."""
    vx, vy, vw, vh = [int(v) for v in vb[:4]]
    inside_toks = [t for t in tokens if _pt_in_bbox(*_bbox_center(t["bbox"]), vb, pad=12)]
    inside_txt = " ".join(str(t.get("text", "")).strip() for t in sorted(inside_toks, key=lambda t: (t["bbox"][1], t["bbox"][0]))).strip()

    sub = mask[max(0, vy) : min(H, vy + vh), max(0, vx) : min(W, vx + vw)].copy()
    if sub.size == 0:
        return True, inside_txt
    tot_ink = int(np.count_nonzero(sub))
    for t in inside_toks:
        tx, ty, tw, th = [int(v) for v in t["bbox"][:4]]
        lx0 = max(0, tx - vx - 6)
        ly0 = max(0, ty - vy - 6)
        lx1 = min(sub.shape[1], tx - vx + tw + 6)
        ly1 = min(sub.shape[0], ty - vy + th + 6)
        if lx1 > lx0 and ly1 > ly0:
            sub[ly0:ly1, lx0:lx1] = 0
    geom_ink = int(np.count_nonzero(sub))

    # Check if text inside is purely a view label like "SECTION A-A", "DETAIL B", "ISOMETRIC VIEW"
    has_label_match = bool(
        _VIEW_LABEL_ONLY_RE.match(inside_txt)
        or re.search(r"\b(?:SECTION\s*[-–]?\s*[A-Z]\s*[-–]?\s*[A-Z]|DETAIL\s*[-–]?\s*[A-Z]|ISOMETRIC(?:\s+VIEW)?|ISO\s+VIEW)\b", inside_txt, re.I)
    )
    dim_toks = [
        t for t in inside_toks
        if re.search(r"\d", str(t.get("text", "")))
        and not re.search(r"\bSCALE\b|\d+\s*:\s*\d+", str(t.get("text", "")), re.I)
    ]

    # Case 1: Explicitly matches view label text and lacks substantial non-text geometry
    if has_label_match and len(dim_toks) == 0 and (vh <= 0.11 * H or geom_ink < max(260, int(0.32 * tot_ink))):
        return True, inside_txt

    # Case 2: Any short text-only cluster where >75% of ink is text tokens and remaining geometry has no closed part contour
    if inside_toks and (vh <= 0.075 * H or vw <= 0.075 * W) and geom_ink < max(160, int(0.25 * tot_ink)):
        return True, inside_txt

    return False, inside_txt


def _find_detail_title_anchors(
    lines: list[dict[str, Any]],
    tokens: list[dict[str, Any]],
    excluded_boxes: list[list[int]],
    W: int,
    H: int,
) -> list[dict[str, Any]]:
    """Detect explicit detail view titles: 'DETAIL B' or standalone '<LETTER>' paired with a scale ratio like '2:1'."""
    anchors: list[dict[str, Any]] = []
    seen_letters: set[str] = set()

    def _in_excl(box: list[int]) -> bool:
        cx, cy = _bbox_center(box)
        return any(_pt_in_bbox(cx, cy, eb, pad=4) for eb in excluded_boxes)

    # 1. Explicit "DETAIL <LETTER>" lines
    for ln in lines:
        txt = ln["text"].strip()
        if "SEE DETAIL" in txt.upper() or _in_excl(ln["bbox"]):
            continue
        m_d = re.search(r"\bDETAIL\s*[-–]?\s*([A-HJ-NP-Z])\b", txt, re.I)
        if not m_d:
            continue
        let = m_d.group(1).upper()
        m_sc = re.search(r"(\d+(?:[.,]\d+)?\s*:\s*\d+(?:[.,]\d+)?)", txt)
        sc_str = re.sub(r"\s+", "", m_sc.group(1)) if m_sc else ""
        ub = list(ln["bbox"])
        if not sc_str:
            for nxt in lines:
                if nxt is ln or _in_excl(nxt["bbox"]):
                    continue
                if abs(_bbox_center(nxt["bbox"])[0] - _bbox_center(ub)[0]) <= max(60, int(0.05 * W)) and 0 <= nxt["bbox"][1] - (ub[1] + ub[3]) <= max(50, int(0.04 * H)):
                    m_sc2 = re.search(r"(\d+(?:[.,]\d+)?\s*:\s*\d+(?:[.,]\d+)?)", nxt["text"])
                    if m_sc2:
                        sc_str = re.sub(r"\s+", "", m_sc2.group(1))
                        ub = _union_boxes([ub, nxt["bbox"]])
                        break
        seen_letters.add(let)
        anchors.append({
            "letter": let,
            "scale": sc_str or None,
            "bbox": ub,
            "label": f"DETAIL {let} SCALE {sc_str}" if sc_str else f"DETAIL {let}",
        })

    # 2. Standalone single-letter detail title directly above/beside a magnification/reduction scale ratio (e.g. "Y" above "2:1", "Z" above "2:1")
    scale_toks = [
        tk for tk in tokens
        if not _in_excl(tk["bbox"])
        and re.fullmatch(r"(?:SCALE\s*[:=]?\s*)?(\d+)\s*:\s*(\d+)", str(tk.get("text", "")).strip(), re.I)
    ]
    for st in scale_toks:
        m_sr = re.fullmatch(r"(?:SCALE\s*[:=]?\s*)?(\d+)\s*:\s*(\d+)", str(st.get("text", "")).strip(), re.I)
        if not m_sr:
            continue
        num_s, den_s = int(m_sr.group(1)), int(m_sr.group(2))
        if den_s <= 0 or num_s == den_s:
            continue
        sc_str = f"{num_s}:{den_s}"
        scx, scy = _bbox_center(st["bbox"])
        sx, sy, sw, sh = st["bbox"]
        # Find a standalone single-letter token right above or directly left of `st`
        best_lt: dict[str, Any] | None = None
        best_d = float("inf")
        for tk in tokens:
            if tk is st or _in_excl(tk["bbox"]):
                continue
            ts = str(tk.get("text", "")).strip()
            if not re.fullmatch(r"[A-HJ-NP-Z]", ts):
                continue
            lx, ly, lw, lh = tk["bbox"]
            lcx, lcy = _bbox_center(tk["bbox"])
            # Exclude outer sheet-border zone letters
            if lcx < 0.03 * W or lcx > 0.97 * W or lcy < 0.03 * H or lcy > 0.97 * H:
                continue
            above_ok = (
                abs(lcx - scx) <= max(48, 1.0 * max(lw, sw))
                and ly < sy
                and 0 < (scy - lcy) <= max(95, 1.8 * max(lh, sh))
            )
            if above_ok:
                d = math.hypot(lcx - scx, (ly + lh) - sy)
                if d < best_d:
                    best_d = d
                    best_lt = tk
        if best_lt is not None:
            let = str(best_lt["text"]).strip().upper()
            if let not in seen_letters:
                seen_letters.add(let)
                anchors.append({
                    "letter": let,
                    "scale": sc_str,
                    "bbox": _union_boxes([best_lt["bbox"], st["bbox"]]),
                    "label": f"DETAIL {let} SCALE {sc_str}",
                })

    return anchors


def _detect_and_classify_views(
    gray: np.ndarray,
    sheet_border: list[int],
    excluded_boxes: list[list[int]],
    tokens: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    yolo_detections: list[dict[str, Any]] | None = None,
    projection: str | None = None,
    inner_frames: list[list[int]] | None = None,
    embedded_images: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Segment drawing canvas into individual views and classify front/side/top/section/detail/isometric."""
    H, W = gray.shape[:2]
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14)

    # Identify embedded raster isometric images paired with an ISOMETRIC VIEW label so they never merge into adjacent views
    iso_emb_boxes: list[list[int]] = []
    iso_title_lines = [
        ln for ln in lines
        if re.search(r"\b(?:ISOMETRIC(?:\s+VIEW)?|ISO\s+VIEW|3D\s+VIEW|PICTORIAL)\b", ln["text"], re.I)
        and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), eb, pad=4) for eb in excluded_boxes)
    ]
    for emb in embedded_images or ():
        cov = float(emb.get("coverage", 0.0))
        ebx = emb.get("bbox_px")
        if not isinstance(ebx, (list, tuple)) or len(ebx) < 4:
            continue
        rx, ry, rw, rh = [int(v) for v in ebx[:4]]
        if cov >= 0.05 or rw >= 0.35 * W or rh >= 0.35 * H:
            continue
        if any(_boxes_overlap([rx, ry, rw, rh], eb) for eb in excluded_boxes):
            continue
        for iln in iso_title_lines:
            ix, iy, iw, ih = iln["bbox"]
            dx = max(0, rx - (ix + iw), ix - (rx + rw))
            dy = max(0, ry - (iy + ih), iy - (ry + rh))
            if math.hypot(dx, dy) <= max(140, 0.08 * max(W, H)):
                ub = _union_boxes([[rx, ry, rw, rh], [ix, iy, iw, ih]])
                iso_emb_boxes.append([max(0, ub[0] - 6), max(0, ub[1] - 6), min(W - max(0, ub[0] - 6), ub[2] + 12), min(H - max(0, ub[1] - 6), ub[3] + 12)])
                break

    detail_anchors = _find_detail_title_anchors(lines, tokens, excluded_boxes, W, H)

    mask = binary.copy()
    # Mask outside detected sheet border + small frame margin
    bx, by, bw, bh = sheet_border
    trim_x = max(4, int(0.015 * bw))
    trim_y = max(4, int(0.015 * bh))
    mask[: by + trim_y, :] = 0
    mask[by + bh - trim_y :, :] = 0
    mask[:, : bx + trim_x] = 0
    mask[:, bx + bw - trim_x :] = 0

    for eb in excluded_boxes:
        ex, ey, ew, eh = eb
        mask[max(0, ey - 10) : min(H, ey + eh + 10), max(0, ex - 10) : min(W, ex + ew + 10)] = 0
    for ieb in iso_emb_boxes:
        ex, ey, ew, eh = ieb
        mask[max(0, ey - 6) : min(H, ey + eh + 6), max(0, ex - 6) : min(W, ex + ew + 6)] = 0

    # Strip outer sheet frame lines only near outer margins or spanning >= 82% of sheet (never erase internal part edges)
    h_long = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(50, int(0.82 * W)), 1)))
    v_long = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(50, int(0.82 * H)))))
    h_margin_cand = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(50, int(0.55 * W)), 1)))
    v_margin_cand = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(50, int(0.55 * H)))))
    margin_mask = np.zeros_like(mask)
    m_y = max(8, int(0.08 * bh))
    m_x = max(8, int(0.08 * bw))
    margin_mask[: by + m_y, :] = 255
    margin_mask[by + bh - m_y :, :] = 255
    margin_mask[:, : bx + m_x] = 255
    margin_mask[:, bx + bw - m_x :] = 255
    frame_union = cv2.dilate(
        cv2.bitwise_or(
            cv2.bitwise_or(h_long, v_long),
            cv2.bitwise_and(cv2.bitwise_or(h_margin_cand, v_margin_cand), margin_mask),
        ),
        np.ones((7, 7), np.uint8),
    )
    mask = cv2.subtract(mask, frame_union)

    # Re-apply excluded_boxes mask so nothing inside title block / rev table / legend / notes survives
    for eb in excluded_boxes:
        ex, ey, ew, eh = eb
        mask[max(0, ey - 10) : min(H, ey + eh + 10), max(0, ex - 10) : min(W, ex + ew + 10)] = 0

    # Strip thin inner-frame border rules BEFORE contour-fill cohesion so nested frames
    # never fuse internal views or turn into one whole-frame block.
    if inner_frames:
        mask = _strip_inner_frame_lines(mask, inner_frames)

    # Contour-fill cohesion: fill genuine closed part outlines (plates, blocks, rings, shafts)
    # so internal holes and wide blank interiors do not shatter one view into fragments
    closed_for_fill = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    ext_cnts, _ = cv2.findContours(closed_for_fill, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    grouped_mask = mask.copy()
    for fc in ext_cnts:
        fx, fy, fw, fh = cv2.boundingRect(fc)
        if not (0.035 * W <= fw <= 0.85 * W and 0.035 * H <= fh <= 0.85 * H):
            continue
        c_area = float(cv2.contourArea(fc))
        box_area = float(max(fw * fh, 1))
        if c_area <= 0.72 * W * H and (c_area / box_area) >= 0.28:
            cv2.drawContours(grouped_mask, [fc], -1, 255, thickness=cv2.FILLED)

    # Moderate morphological dilation to group each view + attached leaders without fusing separate views
    kx = max(18, int(W * 0.018))
    ky = max(18, int(H * 0.018))
    dil = cv2.dilate(grouped_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky)))
    for eb in excluded_boxes:
        ex, ey, ew, eh = eb
        dil[max(0, ey - 6) : min(H, ey + eh + 6), max(0, ex - 6) : min(W, ex + ew + 6)] = 0
    for ieb in iso_emb_boxes:
        ex, ey, ew, eh = ieb
        dil[max(0, ey - 4) : min(H, ey + eh + 4), max(0, ex - 4) : min(W, ex + ew + 4)] = 0
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    init_boxes: list[list[int]] = []
    small_fragments: list[list[int]] = []
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area > 0.92 * W * H:
            continue
        # Ignore thin leftover frame strips
        if (cw / max(ch, 1) > 8.0 and (y < 0.08 * H or y + ch > 0.92 * H)) or (ch / max(cw, 1) > 8.0 and (x < 0.08 * W or x + cw > 0.92 * W)):
            continue
        if area < 0.004 * W * H or cw < 0.025 * W or ch < 0.022 * H:
            if area >= 0.0008 * W * H and cw >= 16 and ch >= 12:
                small_fragments.append([int(x), int(y), int(cw), int(ch)])
            continue
        init_boxes.append([int(x), int(y), int(cw), int(ch)])

    # Split any cluster that contains two separate views with an empty gap, and clip away from excluded zones
    split_boxes: list[list[int]] = []
    all_clip_excl = excluded_boxes + iso_emb_boxes
    for ib in init_boxes:
        for sb in _split_merged_view_cluster(ib, grouped_mask, all_clip_excl, W, H):
            if sb[2] * sb[3] >= 0.004 * W * H and sb[2] >= 0.028 * W and sb[3] >= 0.025 * H:
                split_boxes.append(sb)
            elif sb[2] * sb[3] >= 0.0008 * W * H:
                small_fragments.append(sb)

    # Separate real geometry views from label-only clusters (e.g. "SECTION A-A", "DETAIL B", "ISOMETRIC VIEW")
    raw_boxes: list[list[int]] = []
    detached_labels: list[tuple[list[int], str]] = []
    for sb in split_boxes:
        is_lbl_only, lbl_txt = _is_label_only_view_cluster(sb, mask, tokens, W, H)
        if is_lbl_only:
            if lbl_txt:
                detached_labels.append((sb, lbl_txt))
        else:
            raw_boxes.append(sb)

    # Merge thin callout/dimension strips hanging directly above/below a parent view (prevents duplicate strip above SECTION A-A)
    raw_boxes.sort(key=lambda r: -(r[2] * r[3]))
    merged_strips = True
    while merged_strips:
        merged_strips = False
        next_boxes: list[list[int]] = []
        absorbed = [False] * len(raw_boxes)
        for i in range(len(raw_boxes)):
            if absorbed[i]:
                continue
            pa = list(raw_boxes[i])
            for j in range(len(raw_boxes)):
                if i == j or absorbed[j]:
                    continue
                sb = raw_boxes[j]
                if sb[3] > max(135, int(0.058 * H)) or (sb[2] * sb[3]) > 0.32 * (pa[2] * pa[3]):
                    continue
                h_ov = min(pa[0] + pa[2], sb[0] + sb[2]) - max(pa[0], sb[0])
                if h_ov < 0.40 * sb[2]:
                    continue
                v_gap = max(0, max(pa[1] - (sb[1] + sb[3]), sb[1] - (pa[1] + pa[3])))
                if v_gap <= max(125, int(0.065 * H)):
                    cand = _union_boxes([pa, sb])
                    if not any(_boxes_overlap(cand, eb) for eb in excluded_boxes):
                        pa = cand
                        absorbed[j] = True
                        merged_strips = True
            next_boxes.append(pa)
        raw_boxes = next_boxes

    # Also collect any view-title lines ("SECTION A-A", "SECTION", "DETAIL B", "ISOMETRIC VIEW") outside raw_boxes
    title_line_rx = re.compile(
        r"\b(SECTION\s*[-–]?\s*[A-Z]\s*[-–]?\s*[A-Z]|SEC\.?\s+[A-Z]\s*[-–]?\s*[A-Z]|DETAIL\s*[-–]?\s*[A-Z]|"
        r"ISOMETRIC(?:\s+VIEW)?|ISO\s+VIEW|3D\s+VIEW|PICTORIAL|FRONT\s+VIEW|SIDE\s+VIEW|TOP\s+VIEW)\b|"
        r"^\s*(SECTION|SEC\.?)\s*$",
        re.I,
    )
    for ln in lines:
        if "SEE DETAIL" in ln["text"].upper():
            continue
        if title_line_rx.search(ln["text"]):
            lcx, lcy = _bbox_center(ln["bbox"])
            if any(_pt_in_bbox(lcx, lcy, eb, pad=4) for eb in excluded_boxes):
                continue
            l_txt = ln["text"].strip()
            l_box = list(ln["bbox"])
            # If bare "SECTION" has vector-stroked "A-A" immediately to its right, read the full title strip via OCR
            if re.fullmatch(r"(?:SECTION|SEC\.?)", l_txt, re.I):
                try:
                    from inspection.ingest import _run_rapidocr
                    sx0 = max(0, l_box[0] - 8)
                    sy0 = max(0, l_box[1] - 8)
                    sx1 = min(W, l_box[0] + l_box[2] + max(130, int(1.8 * l_box[2])))
                    sy1 = min(H, l_box[1] + l_box[3] + 8)
                    scrop = gray[sy0:sy1, sx0:sx1]
                    if scrop.size > 0 and scrop.shape[0] >= 10:
                        sup = cv2.resize(scrop, None, fx=2.4, fy=2.4, interpolation=cv2.INTER_CUBIC)
                        sup = cv2.copyMakeBorder(sup, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
                        sres = _run_rapidocr(cv2.cvtColor(sup, cv2.COLOR_GRAY2BGR), page=1)
                        joined = " ".join(str(r.get("text", "")).strip() for r in sres if str(r.get("text", "")).strip())
                        m_full = re.search(r"\b(SECTION\s*[-–]?\s*[A-Z]\s*[-–]?\s*[A-Z]|SECTION)\b", joined, re.I)
                        if m_full:
                            l_txt = m_full.group(1).strip()
                except Exception:
                    pass
            if not any(_pt_in_bbox(lcx, lcy, rb, pad=8) for rb in raw_boxes):
                detached_labels.append((l_box, l_txt))

    # Incorporate YOLO view/feature boxes as extra grouping/refinement signal if available
    for yd in (yolo_detections or []):
        cls_name = str(yd.get("class", "")).lower()
        box = yd.get("box")
        if not box or len(box) != 4:
            continue
        yb = [int(box[0]), int(box[1]), max(1, int(box[2] - box[0])), max(1, int(box[3] - box[1]))]
        if any(k in cls_name for k in ("view", "section", "detail", "iso")):
            if not any(_iou(yb, rb) > 0.2 for rb in raw_boxes) and not any(_boxes_overlap(yb, eb) for eb in excluded_boxes):
                is_lbl, _ = _is_label_only_view_cluster(yb, mask, tokens, W, H)
                if not is_lbl:
                    raw_boxes.append(yb)

    raw_boxes.sort(key=lambda r: (r[1] // max(1, int(0.15 * H)), r[0]))

    # Attach each detached view label (SECTION A-A, DETAIL B, ISOMETRIC VIEW) to the nearest geometry cluster
    attached_titles: dict[int, list[str]] = {i: [] for i in range(len(raw_boxes))}
    claimed_detached_boxes: dict[int, list[list[int]]] = {i: [] for i in range(len(raw_boxes))}
    for lbox, ltxt in detached_labels:
        if not raw_boxes:
            continue
        lcx, lcy = _bbox_center(lbox)
        best_i: int | None = None
        best_dist = float("inf")
        for i, rb in enumerate(raw_boxes):
            rx, ry, rw, rh = rb
            dx = max(0.0, max(rx - (lbox[0] + lbox[2]), lbox[0] - (rx + rw)))
            dy = max(0.0, max(ry - (lbox[1] + lbox[3]), lbox[1] - (ry + rh)))
            d = float(np.hypot(dx, dy))
            # View titles usually sit directly below or above the view they label; penalize cross-column matches
            horiz_aligned = (rx - 0.25 * rw) <= lcx <= (rx + 1.25 * rw)
            max_d = max(360.0, 0.28 * max(W, H)) if horiz_aligned else max(220.0, 0.18 * max(W, H))
            score = d + (0.0 if horiz_aligned else 140.0)
            if d <= max_d and score < best_dist:
                best_dist = score
                best_i = i
        if best_i is not None:
            attached_titles[best_i].append(ltxt)
            claimed_detached_boxes[best_i].append(lbox)

    # Classify each detected view using attached labels + nearby text labels + geometry line-angle analysis
    views: list[LayoutView] = []
    pad_lbl = max(28, int(0.035 * max(W, H)))

    for idx_zero, vb in enumerate(raw_boxes):
        idx = idx_zero + 1
        vx, vy, vw, vh = vb
        other_claimed_lbls = [
            cb for j, cbs in claimed_detached_boxes.items() if j != idx_zero for cb in cbs
        ]
        inside_lines = [
            ln["text"].strip()
            for ln in lines
            if _pt_in_bbox(*_bbox_center(ln["bbox"]), vb, pad=12)
            and "SEE DETAIL" not in ln["text"].upper()
            and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), cb, pad=4) for cb in other_claimed_lbls)
        ]
        near_lines = list(attached_titles.get(idx_zero, [])) + inside_lines
        if not near_lines:
            search_box = [max(0, vx - pad_lbl // 2), max(0, vy - pad_lbl // 2), min(W, vw + pad_lbl), min(H, vh + pad_lbl)]
            near_lines = [
                ln["text"].strip()
                for ln in lines
                if _pt_in_bbox(*_bbox_center(ln["bbox"]), search_box)
                and "SEE DETAIL" not in ln["text"].upper()
                and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), ob, pad=4) for j, ob in enumerate(raw_boxes) if j != idx_zero)
                and not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), cb, pad=4) for cb in other_claimed_lbls)
            ]
        near_blob = " ".join(near_lines).upper()

        crop = gray[vy : vy + vh, vx : vx + vw]
        oblique_ratio = _measure_oblique_line_ratio(crop)

        dim_tok_count = sum(
            1 for t in tokens
            if _pt_in_bbox(*_bbox_center(t["bbox"]), vb, pad=max(24, int(0.025 * max(W, H))))
            and not any(_pt_in_bbox(*_bbox_center(t["bbox"]), eb, pad=2) for eb in excluded_boxes)
            and not any(_pt_in_bbox(*_bbox_center(t["bbox"]), ob, pad=4) for j, ob in enumerate(raw_boxes) if j != idx_zero)
            and re.search(r"\d", str(t["text"]))
            and not re.search(r"\b(?:SCALE|SHEET|REV|DATE|DWG|PART)\b|\d+\s*:\s*\d+", str(t["text"]), re.I)
        )

        view_type = "view"
        label = f"View {idx}"
        ignore = False
        src = "contour_rules"

        m_sec = re.search(r"\b(SECTION\s*[-–]?\s*[A-Z]\s*[-–]?\s*[A-Z]|SEC\.?\s+[A-Z]\s*[-–]\s*[A-Z])\b", near_blob)
        has_bare_sec = bool(re.search(r"(?:^|\b)SECTION\b", near_blob))
        m_det = re.search(r"\b(DETAIL\s*[-–]?\s*[A-Z])\b", near_blob)
        m_iso = re.search(r"\b(ISOMETRIC(?:\s+VIEW)?|ISO\s+VIEW|3D\s+VIEW|PICTORIAL)\b", near_blob)
        is_large_or_multi_view = (vw * vh) > 0.24 * W * H or dim_tok_count >= 2 or bool(m_sec or has_bare_sec or m_det)

        # Also check standalone detail title anchors (e.g. "Y" / "2:1", "Z" / "2:1")
        matched_detail_anchor = None
        for da in detail_anchors:
            dcx, dcy = _bbox_center(da["bbox"])
            if _boxes_overlap(da["bbox"], vb, pad=max(32, int(0.035 * max(W, H)))):
                # Only claim anchor if no other non-iso view tightly encloses it better
                if not any(
                    j != idx_zero and _pt_in_bbox(dcx, dcy, ob, pad=4) and (ob[2] * ob[3]) < (vw * vh)
                    for j, ob in enumerate(raw_boxes)
                ):
                    matched_detail_anchor = da
                    break

        if m_iso and not is_large_or_multi_view:
            view_type = "isometric"
            label = m_iso.group(1).title()
            ignore = True
        elif m_sec:
            view_type = "section"
            label = re.sub(
                r"^SEC(?:TION)?\.?\s*[-–]?\s*([A-Z])\s*[-–]?\s*([A-Z])$",
                r"SECTION \1-\2",
                re.sub(r"\s+", " ", m_sec.group(1)).strip().upper(),
            )
        elif has_bare_sec:
            view_type = "section"
            label = "Section View"
        elif m_det:
            view_type = "detail"
            label = re.sub(
                r"^DETAIL\s*[-–]?\s*([A-Z])$",
                r"DETAIL \1",
                re.sub(r"\s+", " ", m_det.group(1)).strip().upper(),
            )
        elif matched_detail_anchor is not None and not ((vw * vh) > 0.24 * W * H):
            view_type = "detail"
            label = matched_detail_anchor["label"]
        elif re.search(r"\bFRONT\s+VIEW\b", near_blob):
            view_type = "front"
            label = "Front View"
        elif re.search(r"\b(?:SIDE|RIGHT|LEFT|END)\s+VIEW\b", near_blob):
            view_type = "side"
            label = "Side View"
        elif re.search(r"\b(?:TOP|PLAN)\s+VIEW\b", near_blob):
            view_type = "top"
            label = "Top View"
        elif oblique_ratio >= 0.42 and dim_tok_count == 0 and (vw * vh) <= 0.22 * W * H and not _has_circular_face(crop):
            # Undimensioned oblique pictorial view -> isometric (never if it carries dimension callouts!)
            view_type = "isometric"
            label = "Isometric View (auto-detected)"
            ignore = True

        # Check if YOLO explicitly tagged this region (never ignore a view carrying >= 2 callouts!)
        for yd in (yolo_detections or []):
            box = yd.get("box")
            if box and len(box) == 4:
                yb = [int(box[0]), int(box[1]), max(1, int(box[2] - box[0])), max(1, int(box[3] - box[1]))]
                if _iou(vb, yb) > 0.25:
                    src = "contour_rules+yolo"
                    cls_l = str(yd.get("class", "")).lower()
                    if "iso" in cls_l and dim_tok_count < 2:
                        view_type = "isometric"
                        ignore = True

        # Ensure an isometric view box covers the whole isometric (merge nearby undimensioned fragments)
        if view_type == "isometric":
            iso_box = list(vb)
            iso_margin = max(65, int(0.055 * max(W, H)))
            for frag in small_fragments:
                if _boxes_overlap(iso_box, frag, pad=iso_margin):
                    cand_iso = _union_boxes([iso_box, frag])
                    if not any(_boxes_overlap(cand_iso, eb) for eb in excluded_boxes) and not any(
                        j != idx_zero and _boxes_overlap(cand_iso, ob) for j, ob in enumerate(raw_boxes)
                    ):
                        iso_box = cand_iso
            vb = iso_box

        views.append(
            LayoutView(
                id=idx,
                view_type=view_type,
                label=label,
                bbox=vb,
                ignore_for_inspection=ignore,
                source=src,
                oblique_ratio=oblique_ratio,
            )
        )

    for ieb in iso_emb_boxes:
        if not any(_iou(ieb, v.bbox) > 0.30 for v in views):
            views.append(
                LayoutView(
                    id=len(views) + 1,
                    view_type="isometric",
                    label="Isometric View",
                    bbox=list(ieb),
                    ignore_for_inspection=True,
                    source="embedded_image+label",
                    oblique_ratio=0.0,
                )
            )
    views.sort(key=lambda v: (v.bbox[1] // max(1, int(0.15 * H)), v.bbox[0]))
    for new_idx, v in enumerate(views, 1):
        v.id = new_idx

    # Merge any second adjacent undimensioned isometric fragment into the primary isometric view so the box covers the whole isometric
    iso_views = [v for v in views if v.view_type == "isometric"]
    non_iso_views = [v for v in views if v.view_type != "isometric"]
    if len(iso_views) >= 2:
        merged_isos: list[LayoutView] = []
        used_iso: set[int] = set()
        for i, iv1 in enumerate(iso_views):
            if i in used_iso:
                continue
            cur_box = list(iv1.bbox)
            used_iso.add(i)
            for j in range(i + 1, len(iso_views)):
                if j in used_iso:
                    continue
                iv2 = iso_views[j]
                if _boxes_overlap(cur_box, iv2.bbox, pad=max(90, int(0.075 * max(W, H)))):
                    cand = _union_boxes([cur_box, iv2.bbox])
                    if not any(_boxes_overlap(cand, eb) for eb in excluded_boxes) and not any(_boxes_overlap(cand, nv.bbox) for nv in non_iso_views):
                        cur_box = cand
                        used_iso.add(j)
            iv1.bbox = cur_box
            merged_isos.append(iv1)
        views = non_iso_views + merged_isos
        views.sort(key=lambda v: (v.bbox[1] // max(1, int(0.15 * H)), v.bbox[0]))
        for new_idx, v in enumerate(views, 1):
            v.id = new_idx

    _assign_view_names(views, lines, excluded_boxes, W, H, projection=projection, tokens=tokens)
    return [v.to_dict() for v in views]


_EXPLICIT_VIEW_LABEL_RE = re.compile(
    r"\b(?:SECTION\s+([A-Z]\s*[-–]?\s*[A-Z])|SEC\.?\s+([A-Z]\s*[-–]?\s*[A-Z])|DETAIL\s+([A-Z])|SCALE\s*[:=]?\s*(\d+(?:[.,]\d+)?\s*:\s*\d+(?:[.,]\d+)?))\b"
    r"|(?:断面\s*([A-Z]\s*[-–]?\s*[A-Z])|([A-Z]\s*[-–]?\s*[A-Z])\s*断面|詳細\s*([A-Z])|尺度\s*[:=]?\s*(\d+\s*:\s*\d+))",
    re.I,
)


def _match_explicit_view_label(
    vb: list[int],
    lines: list[dict[str, Any]],
    excluded_boxes: list[list[int]],
    W: int,
    H: int,
) -> tuple[str | None, str | None]:
    """Return `(view_type, label)` only when an explicit view title sits in or right adjacent to `vb`."""
    vx, vy, vw, vh = [int(x) for x in vb[:4]]
    search_pad_x = max(24, int(0.03 * W))
    search_pad_y = max(38, int(0.055 * H))
    search_box = [max(0, vx - search_pad_x), max(0, vy - search_pad_y), vw + 2 * search_pad_x, vh + 2 * search_pad_y]
    for ln in lines:
        lx, ly, lw, lh = ln["bbox"]
        lcx, lcy = lx + lw / 2.0, ly + lh / 2.0
        if not _pt_in_bbox(lcx, lcy, search_box, pad=0):
            continue
        if any(_pt_in_bbox(lcx, lcy, eb, pad=2) for eb in excluded_boxes):
            continue
        txt = str(ln.get("text", "")).strip()
        if not txt or lw > max(vw + 80, int(0.40 * W)):
            continue
        m = _EXPLICIT_VIEW_LABEL_RE.search(txt)
        if not m:
            continue
        sec_g = m.group(1) or m.group(2) or m.group(5) or m.group(6)
        det_g = m.group(3) or m.group(7)
        sc_g = m.group(4) or m.group(8)
        sc_clean = re.sub(r"\s+", "", sc_g) if sc_g else ""
        if sec_g:
            norm_s = re.sub(r"\s+", "", sec_g).upper()
            if len(norm_s) == 2:
                norm_s = f"{norm_s[0]}-{norm_s[1]}"
            lbl = f"SECTION {norm_s}"
            if sc_clean:
                lbl = f"{lbl} SCALE {sc_clean}"
            return "section", lbl
        if det_g:
            lbl = f"DETAIL {det_g.upper()}"
            if sc_clean:
                lbl = f"{lbl} SCALE {sc_clean}"
            return "detail", lbl
        if sc_clean:
            return "view", f"SCALE {sc_clean}"
    return None, None


def _is_whole_frame_box(
    vb: list[int],
    frame_boxes: list[list[int]],
    W: int,
    H: int,
) -> bool:
    """Return True if `vb` spans most of an embedded image or inner frame."""
    vx, vy, vw, vh = [int(x) for x in vb[:4]]
    v_area = float(max(vw * vh, 1))
    for fb in frame_boxes:
        fx, fy, fw, fh = [int(x) for x in fb[:4]]
        f_area = float(max(fw * fh, 1))
        if _iou(vb, fb) >= 0.55 or (v_area >= 0.60 * f_area and _pt_in_bbox(vx + vw / 2.0, vy + vh / 2.0, fb, pad=16)):
            return True
    if frame_boxes and v_area >= 0.52 * float(max(W * H, 1)):
        return True
    return False


def _assign_view_names(
    views: list[LayoutView],
    lines: list[dict[str, Any]],
    excluded_boxes: list[list[int]],
    W: int,
    H: int,
    projection: str | None = None,
    frame_boxes: list[list[int]] | None = None,
    tokens: list[dict[str, Any]] | None = None,
) -> None:
    """Name views strictly from explicit labels or verified projection layout; never positional guesswork."""
    frames = frame_boxes or []
    explicit_ids: set[int] = set()
    detail_anchors = _find_detail_title_anchors(lines, tokens or [], excluded_boxes, W, H) if tokens else []

    # Preserve already explicit non-generic views (SECTION / DETAIL / explicit labels) and match missing explicit labels
    for v in views:
        if v.ignore_for_inspection:
            continue
        if v.view_type in ("section", "detail") or re.search(r"^(?:SECTION|DETAIL|SCALE)\b", v.label, re.I):
            explicit_ids.add(v.id)
            continue
        exp_t, exp_lbl = _match_explicit_view_label(v.bbox, lines, excluded_boxes, W, H)
        if exp_lbl:
            v.view_type = exp_t or v.view_type
            v.label = exp_lbl
            explicit_ids.add(v.id)
            continue
        for da in detail_anchors:
            if _boxes_overlap(da["bbox"], v.bbox, pad=max(32, int(0.035 * max(W, H)))) and (v.bbox[2] * v.bbox[3]) <= 0.24 * W * H:
                v.view_type = "detail"
                v.label = da["label"]
                explicit_ids.add(v.id)
                break

    unlabeled = [
        v for v in views
        if not v.ignore_for_inspection and v.view_type == "view" and v.id not in explicit_ids
    ]
    if not unlabeled:
        return

    # Single unlabeled view: name "Front View" ONLY if it is not an unsplit whole-image / inner-frame box
    if len(unlabeled) == 1:
        only_v = unlabeled[0]
        if _is_whole_frame_box(only_v.bbox, frames, W, H):
            only_v.view_type = "view"
            only_v.label = f"View {only_v.id}"
        else:
            only_v.view_type = "front"
            only_v.label = "Front View"
        return

    # Multi-view cluster: never assign duplicate/positional Top/Bottom/Side names unless layout is a verified 1-to-1 projection
    for v in unlabeled:
        v.view_type = "view"
        v.label = f"View {v.id}"

    # Inside hybrid/nested inner frames, require an explicit projection standard and clean 1-to-1 alignment;
    # otherwise leave as View 1..View n rather than guessing view directions in a multi-view cluster.
    has_nested = bool(frames)
    has_proj = str(projection or "").lower() in ("first_angle", "third_angle")
    if has_nested and not has_proj:
        return
    if len(unlabeled) > 4:
        return

    main_v = max(unlabeled, key=lambda v: v.bbox[2] * v.bbox[3])
    if _is_whole_frame_box(main_v.bbox, frames, W, H):
        return

    mx0, my0, mw, mh = main_v.bbox
    mcx, mcy = _bbox_center(main_v.bbox)
    is_first_angle = str(projection or "").lower() == "first_angle"

    slot_assignments: dict[str, LayoutView] = {"front": main_v}
    collision = False
    for v in unlabeled:
        if v is main_v:
            continue
        vx0, vy0, vw, vh = v.bbox
        vcx, vcy = _bbox_center(v.bbox)
        x_ov = max(0, min(mx0 + mw, vx0 + vw) - max(mx0, vx0))
        y_ov = max(0, min(my0 + mh, vy0 + vh) - max(my0, vy0))
        horiz_aligned = (
            y_ov >= 0.45 * min(mh, vh)
            and abs(vcy - mcy) <= 0.35 * max(mh, vh)
            and (vx0 >= mx0 + mw - 10 or vx0 + vw <= mx0 + 10)
        )
        vert_aligned = (
            x_ov >= 0.45 * min(mw, vw)
            and abs(vcx - mcx) <= 0.35 * max(mw, vw)
            and (vy0 >= my0 + mh - 10 or vy0 + vh <= my0 + 10)
        )
        if horiz_aligned and not vert_aligned:
            slot = "side_right" if vcx > mcx else "side_left"
        elif vert_aligned and not horiz_aligned:
            above = vcy < mcy
            slot = ("bottom" if above else "top") if is_first_angle else ("top" if above else "bottom")
        else:
            collision = True
            break
        # Do not pair across an intervening view (e.g. a SECTION A-A sitting horizontally between two views)
        corridor_x0, corridor_x1 = min(mcx, vcx), max(mcx, vcx)
        corridor_y0, corridor_y1 = min(mcy, vcy), max(mcy, vcy)
        blocked_between = False
        for ov in views:
            if ov is main_v or ov is v:
                continue
            ox0, oy0, ow, oh = ov.bbox
            if horiz_aligned:
                if (ox0 + 0.15 * ow) > corridor_x0 and (ox0 + 0.85 * ow) < corridor_x1 and (oy0 < corridor_y1 + 0.4 * mh and oy0 + oh > corridor_y0 - 0.4 * mh):
                    blocked_between = True
                    break
            elif vert_aligned:
                if (oy0 + 0.15 * oh) > corridor_y0 and (oy0 + 0.85 * oh) < corridor_y1 and (ox0 < corridor_x1 + 0.4 * mw and ox0 + ow > corridor_x0 - 0.4 * mw):
                    blocked_between = True
                    break
        if blocked_between:
            collision = True
            break
        if slot in slot_assignments:
            collision = True
            break
        slot_assignments[slot] = v

    # Allow 2-view aligned projection pairs cleanly (legacy vector/raster drawings) or verified projection multi-view
    if not collision and len(slot_assignments) == len(unlabeled) and (has_proj or len(unlabeled) == 2):
        main_v.view_type = "front"
        main_v.label = "Front View"
        for slot, v in slot_assignments.items():
            if slot == "front":
                continue
            if slot in ("side_left", "side_right"):
                v.view_type = "side"
                v.label = "Side View"
            elif slot == "top":
                v.view_type = "top"
                v.label = "Top View"
            elif slot == "bottom":
                v.view_type = "bottom"
                v.label = "Bottom View"


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def analyze_layout(
    gray: np.ndarray,
    tokens: list[dict[str, Any]],
    callouts: list[dict[str, Any]] | None = None,
    yolo_detections: list[dict[str, Any]] | None = None,
    embedded_images: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Analyze a drawing page into title block, nested frames/tables, metadata, notes, and views."""
    H, W = gray.shape[:2]
    active_tokens = tokens or (callouts or [])
    lines = _group_tokens_into_lines(active_tokens)

    sheet_border, tables = _detect_sheet_and_tables(gray)
    nested_emb_regions: list[list[int]] = []
    for emb in embedded_images or ():
        cov = float(emb.get("coverage", 0.0))
        bx = emb.get("bbox_px")
        if cov >= 0.05 and isinstance(bx, (list, tuple)) and len(bx) >= 4:
            rx, ry, rw, rh = [int(v) for v in bx[:4]]
            if rw >= 0.15 * W and rh >= 0.15 * H and (rw * rh) < 0.88 * float(max(W * H, 1)):
                nested_emb_regions.append([rx, ry, rw, rh])

    tb_box, tb_tokens = _detect_title_block(
        W,
        H,
        tables,
        active_tokens,
        lines,
        yolo_detections=yolo_detections,
        excluded_inner_boxes=nested_emb_regions,
    )
    rev_table = _detect_revision_table(
        W,
        H,
        gray,
        tables,
        active_tokens,
        lines,
        tb_box,
        excluded_inner_boxes=nested_emb_regions,
    )
    rev_box = rev_table["bbox"] if rev_table else None
    part_table = _detect_part_table(W, H, tables, active_tokens, lines, tb_box, rev_box)
    part_box = part_table["bbox"] if part_table else None
    legend_area = _detect_legend_area(
        W,
        H,
        gray,
        tables,
        active_tokens,
        lines,
        [tb_box, rev_box, part_box, *nested_emb_regions],
        title_block_box=tb_box,
    )
    legend_box = legend_area["bbox"] if legend_area else None
    if tb_box is not None and legend_box is not None and _boxes_overlap(tb_box, legend_box, pad=0):
        tb_tokens = [t for t in tb_tokens if not _pt_in_bbox(*_bbox_center(t["bbox"]), legend_box, pad=2)]
        tb_box = _carve_subbox_from_title_block(tb_box, legend_box, tb_tokens)

    extra_excl = [b for b in (part_box, legend_box, *nested_emb_regions) if b is not None]
    notes_info = _detect_notes_and_numbered_items(
        W,
        H,
        active_tokens,
        lines,
        tb_box,
        rev_box,
        extra_excluded_boxes=extra_excl if extra_excl else None,
        tables=tables,
    )
    notes_box = notes_info["bbox"]

    inner_res = _detect_nested_inner_regions(
        W,
        H,
        gray,
        tables,
        active_tokens,
        lines,
        sheet_border,
        tb_box,
        rev_box,
        legend_box,
        notes_box,
        part_box,
        embedded_images=embedded_images,
    )
    inner_frames = inner_res["inner_frames"]
    inner_tb = inner_res["inner_title_block"]
    inner_rev = inner_res["inner_revision"]
    inner_legend = inner_res["inner_legend"]
    inner_notes = inner_res["inner_notes"]
    inner_excl = [
        b
        for b in (
            inner_tb["bbox"] if inner_tb else None,
            inner_rev["bbox"] if inner_rev else None,
            inner_legend["bbox"] if inner_legend else None,
            inner_notes["bbox"] if inner_notes else None,
            *(inner_res.get("border_strips") or ()),
        )
        if b is not None
    ]

    # Keep outer title-block metadata clean by filtering out inner title-block / inner revision tokens
    inner_meta_excl = [
        b
        for b in (
            inner_tb["bbox"] if inner_tb else None,
            inner_rev["bbox"] if inner_rev else None,
            inner_legend["bbox"] if inner_legend else None,
        )
        if b is not None
    ]
    outer_lines_only = [
        ln for ln in lines
        if not any(_pt_in_bbox(*_bbox_center(ln["bbox"]), ib, pad=2) for ib in inner_meta_excl)
    ]
    outer_tokens_only = [
        tk for tk in active_tokens
        if not any(_pt_in_bbox(*_bbox_center(tk["bbox"]), ib, pad=2) for ib in inner_meta_excl)
    ]
    # Also filter tb_tokens to exclude inner title-block tokens and overflowing left notes prose
    note_boxes_excl = [
        n["bbox"] for n in (notes_info.get("numbered_notes") or [])
        if isinstance(n.get("bbox"), (list, tuple)) and len(n["bbox"]) >= 4
    ]
    outer_tb_tokens = [
        tk for tk in tb_tokens
        if not any(_pt_in_bbox(*_bbox_center(tk["bbox"]), ib, pad=2) for ib in inner_meta_excl)
        and not any(_pt_in_bbox(*_bbox_center(tk["bbox"]), nb, pad=2) for nb in note_boxes_excl)
    ]

    metadata = _extract_title_block_metadata(
        outer_tb_tokens,
        notes_info["raw_lines"],
        outer_lines_only,
        all_tokens=outer_tokens_only,
    )
    if rev_table and not metadata.get("revision") and rev_table.get("latest_revision"):
        metadata["revision"] = rev_table["latest_revision"]

    copyright_blocks = _detect_copyright_legal_blocks(
        W,
        H,
        lines,
        [tb_box, rev_box, part_box, legend_box, notes_box, *nested_emb_regions],
        tables=tables,
    )
    stamp_blocks = _detect_stamps_and_approval_grids(
        W,
        H,
        gray,
        tables,
        active_tokens,
        lines,
        [tb_box, rev_box, part_box, legend_box, notes_box, *nested_emb_regions, *(cb["bbox"] for cb in copyright_blocks)],
    )
    non_view_exclusions = [cb["bbox"] for cb in copyright_blocks] + [sb["bbox"] for sb in stamp_blocks]

    excluded = [b for b in (tb_box, rev_box, part_box, legend_box, notes_box, *inner_excl, *non_view_exclusions) if b is not None]
    view_dicts = _detect_and_classify_views(
        gray,
        sheet_border,
        excluded,
        active_tokens,
        lines,
        yolo_detections=yolo_detections,
        projection=metadata.get("projection"),
        inner_frames=inner_frames,
        embedded_images=embedded_images,
    )
    view_objs = [
        LayoutView(
            id=int(vd.get("id", idx)),
            view_type=str(vd.get("view_type", "view")),
            label=str(vd.get("label", f"View {idx}")),
            bbox=list(vd.get("bbox", [0, 0, 1, 1])),
            ignore_for_inspection=bool(vd.get("ignore_for_inspection", False)),
            source=str(vd.get("source", "contour")),
            oblique_ratio=vd.get("oblique_ratio"),
        )
        for idx, vd in enumerate(view_dicts, start=1)
    ]
    frame_boxes_for_views = list(inner_frames)
    for emb in embedded_images or ():
        if float(emb.get("coverage", 0.0)) >= 0.05 and isinstance(emb.get("bbox_px"), (list, tuple)):
            bx = [int(v) for v in emb["bbox_px"][:4]]
            if not any(_iou(bx, fb) > 0.72 for fb in frame_boxes_for_views):
                frame_boxes_for_views.append(bx)
    _assign_view_names(
        view_objs,
        lines,
        excluded,
        W,
        H,
        projection=metadata.get("projection"),
        frame_boxes=frame_boxes_for_views,
        tokens=active_tokens,
    )
    views = [v.to_dict() for v in view_objs]

    logger.info(
        "Layout analyzed (%dx%d): title_block=%s, rev_table=%s, part_table=%s, legend=%s, inner_tb=%s, inner_rev=%s, inner_notes=%s, notes=%d, views=%d (ignored_iso=%d)",
        W,
        H,
        tb_box is not None,
        rev_table is not None,
        part_table is not None,
        legend_area is not None,
        inner_tb is not None,
        inner_rev is not None,
        inner_notes is not None,
        len(notes_info["numbered_notes"]),
        len(views),
        sum(1 for v in views if v["ignore_for_inspection"]),
    )

    return {
        "sheet_size": [int(W), int(H)],
        "sheet_border": sheet_border,
        "title_block": {
            "bbox": tb_box,
            "label": "TITLE BLOCK",
            "metadata": metadata,
            "lines": [ln["text"] for ln in _group_tokens_into_lines(tb_tokens)],
        },
        "revision_table": rev_table,
        "part_table": part_table,
        "legend": legend_area,
        "notes_area": notes_info,
        "copyright_blocks": copyright_blocks,
        "stamp_blocks": stamp_blocks,
        "non_view_exclusions": non_view_exclusions,
        "inner_frames": inner_frames,
        "inner_title_block": inner_tb,
        "inner_revision": inner_rev,
        "inner_legend": inner_legend,
        "inner_notes": inner_notes,
        "embedded_images": list(embedded_images or []),
        "views": views,
        "yolo_signals_used": len(yolo_detections or []),
    }
