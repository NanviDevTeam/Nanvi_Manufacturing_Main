"""Classify PDF pages as VECTOR, RASTER, or HYBRID using PyMuPDF page structure.

Signals computed per page:
- word_count: number of words from `page.get_text("words")`
- per-region word density: 4x4 grid active-region coverage, peak cell density
  (words per 10,000 pt^2), plus word density inside vs outside embedded image
  rectangles
- embedded image coverage: union area of embedded images from
  `page.get_image_info(xrefs=True)`, mapped using each entry's `transform`
  and clipped to `page.rect`
- vector_path_count: number of vector drawing paths (`page.get_drawings()`)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import pymupdf


SIGNIFICANT_IMAGE_COVERAGE = 0.05  # 5% of page area


@dataclass
class EmbeddedImageSpan:
    xref: int
    width_px: int
    height_px: int
    bbox_pt: list[float]
    transform: list[float]
    clipped_area_pt2: float
    coverage: float


@dataclass
class PageKindReport:
    file: str
    page: int
    width_pt: float
    height_pt: float
    kind: str  # VECTOR | RASTER | HYBRID
    word_count: int
    words_inside_images: int
    words_outside_images: int
    active_grid_regions: int
    total_grid_regions: int
    region_word_coverage: float
    max_region_density_per_10k_pt2: float
    inside_img_density_per_10k_pt2: float
    outside_img_density_per_10k_pt2: float
    image_count: int
    image_coverage: float
    max_single_image_coverage: float
    vector_path_count: int
    reason: str
    images: list[EmbeddedImageSpan] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _rect_from_image_info(info: dict[str, Any], page_rect: pymupdf.Rect) -> pymupdf.Rect | None:
    """Compute image bounding rectangle on page from its affine transform and clip to page_rect."""
    transform = info.get("transform")
    if transform and len(transform) >= 6:
        a, b, c, d, e, f = [float(v) for v in transform[:6]]
        # Map unit square [0, 1] x [0, 1] through the PyMuPDF image matrix
        corners = [
            (e, f),
            (a + e, b + f),
            (c + e, d + f),
            (a + c + e, b + d + f),
        ]
        xs = [pt[0] for pt in corners]
        ys = [pt[1] for pt in corners]
        raw_rect = pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))
    elif info.get("bbox") and len(info["bbox"]) >= 4:
        raw_rect = pymupdf.Rect(info["bbox"][:4])
    else:
        return None

    clipped = raw_rect & page_rect
    if clipped.is_empty or clipped.width <= 0.0 or clipped.height <= 0.0:
        return None
    return clipped


def _union_rects_area(rects: Sequence[pymupdf.Rect]) -> float:
    """Exact area of the union of axis-aligned rectangles via vertical sweep line."""
    if not rects:
        return 0.0
    events: list[tuple[float, int, float, float]] = []
    for r in rects:
        if r.x1 > r.x0 and r.y1 > r.y0:
            events.append((r.x0, 1, r.y0, r.y1))
            events.append((r.x1, -1, r.y0, r.y1))
    if not events:
        return 0.0
    events.sort(key=lambda ev: ev[0])

    active: list[tuple[float, float]] = []
    total_area = 0.0
    prev_x = events[0][0]

    def _merged_y_len(intervals: list[tuple[float, float]]) -> float:
        if not intervals:
            return 0.0
        ordered = sorted(intervals)
        cur_s, cur_e = ordered[0]
        total = 0.0
        for s, e in ordered[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                total += cur_e - cur_s
                cur_s, cur_e = s, e
        total += cur_e - cur_s
        return total

    i = 0
    n = len(events)
    while i < n:
        x = events[i][0]
        if x > prev_x and active:
            total_area += (x - prev_x) * _merged_y_len(active)
        while i < n and events[i][0] == x:
            _, kind, y0, y1 = events[i]
            if kind == 1:
                active.append((y0, y1))
            else:
                active.remove((y0, y1))
            i += 1
        prev_x = x
    return total_area


def _has_only_invisible_ocr_text(page: pymupdf.Page) -> bool:
    """Return True if all text spans on the page use PDF render mode 3 (invisible OCR overlay)."""
    try:
        raw = page.get_text("rawdict", flags=0)
    except Exception:
        return False
    saw_span = False
    for blk in raw.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            for span in line.get("spans", []):
                # PyMuPDF exposes span flags; invisible OCR text also has char/opacity or render mode
                # Check if any character exists
                chars = span.get("chars") or []
                txt = "".join(str(c.get("c", "")) for c in chars).strip()
                if not txt:
                    continue
                saw_span = True
                # In PyMuPDF rawdict, render mode isn't always directly exposed; flag bit 0x0 or alpha==0
                # Fall back to False unless color/opacity proves invisible.
                if span.get("alpha", 255) > 0:
                    return False
    return saw_span


def classify_pdf_page(
    page: pymupdf.Page,
    *,
    file_label: str = "",
    page_num: int = 1,
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> PageKindReport:
    """Classify a single PyMuPDF page as VECTOR, RASTER, or HYBRID."""
    page_rect = page.rect
    page_w = max(float(page_rect.width), 1.0)
    page_h = max(float(page_rect.height), 1.0)
    page_area = page_w * page_h

    raw_words = page.get_text("words") or []
    word_count = len(raw_words)

    raw_drawings = page.get_drawings() or []
    vector_path_count = len(raw_drawings)

    image_infos = page.get_image_info(xrefs=True) or []
    clipped_rects: list[pymupdf.Rect] = []
    image_spans: list[EmbeddedImageSpan] = []
    max_single_cov = 0.0

    for info in image_infos:
        clipped = _rect_from_image_info(info, page_rect)
        if clipped is None:
            continue
        w_px = int(info.get("width") or 0)
        h_px = int(info.get("height") or 0)
        area = float(clipped.width * clipped.height)
        cov = area / page_area
        if cov <= 0.0:
            continue
        clipped_rects.append(clipped)
        max_single_cov = max(max_single_cov, cov)
        transform = [round(float(v), 4) for v in (info.get("transform") or [])[:6]]
        image_spans.append(
            EmbeddedImageSpan(
                xref=int(info.get("xref") or 0),
                width_px=w_px,
                height_px=h_px,
                bbox_pt=[round(float(clipped.x0), 2), round(float(clipped.y0), 2), round(float(clipped.x1), 2), round(float(clipped.y1), 2)],
                transform=transform,
                clipped_area_pt2=round(area, 2),
                coverage=round(cov, 4),
            )
        )

    union_img_area = _union_rects_area(clipped_rects)
    image_coverage = min(1.0, union_img_area / page_area)
    non_img_area = max(page_area - union_img_area, 0.0)

    # Per-region word density over a (grid_rows x grid_cols) spatial grid
    cell_counts = [[0] * grid_cols for _ in range(grid_rows)]
    cell_area = page_area / float(grid_rows * grid_cols)
    words_inside_images = 0
    words_outside_images = 0

    for w in raw_words:
        x0, y0, x1, y1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        col = min(grid_cols - 1, max(0, int(((cx - page_rect.x0) / page_w) * grid_cols)))
        row = min(grid_rows - 1, max(0, int(((cy - page_rect.y0) / page_h) * grid_rows)))
        cell_counts[row][col] += 1

        pt = pymupdf.Point(cx, cy)
        if any(r.contains(pt) for r in clipped_rects):
            words_inside_images += 1
        else:
            words_outside_images += 1

    active_regions = sum(1 for r in cell_counts for c in r if c > 0)
    total_regions = grid_rows * grid_cols
    region_coverage = active_regions / float(total_regions)
    max_cell_words = max((c for r in cell_counts for c in r), default=0)
    max_region_density = (max_cell_words / cell_area) * 10000.0
    inside_density = (words_inside_images / union_img_area) * 10000.0 if union_img_area > 1.0 else 0.0
    outside_density = (words_outside_images / non_img_area) * 10000.0 if non_img_area > 1.0 else 0.0

    # Classification rules combining all 4 metrics
    has_sig_image = image_coverage >= SIGNIFICANT_IMAGE_COVERAGE or max_single_cov >= SIGNIFICANT_IMAGE_COVERAGE
    invisible_ocr = _has_only_invisible_ocr_text(page) if (has_sig_image and word_count > 0) else False

    if not has_sig_image:
        if word_count == 0 and vector_path_count == 0:
            kind = "RASTER"
            reason = "no vector text, no vector paths, minimal/no embedded image"
        elif word_count == 0 and vector_path_count > 0:
            kind = "VECTOR"
            reason = f"vector-stroked paths ({vector_path_count}), image coverage {image_coverage:.1%} < 5%"
        else:
            kind = "VECTOR"
            reason = f"native text ({word_count} words, {active_regions}/{total_regions} regions) + {vector_path_count} paths, image coverage {image_coverage:.1%} < 5%"
    else:
        if (word_count < 5 and vector_path_count < 25) or (
            invisible_ocr and image_coverage >= 0.80 and vector_path_count < 25
        ):
            kind = "RASTER"
            reason = f"embedded raster ({image_coverage:.1%}) with no meaningful vector text/geometry (words={word_count}, paths={vector_path_count})"
        elif words_outside_images >= 5 or vector_path_count >= 25 or image_coverage < 0.85:
            kind = "HYBRID"
            reason = (
                f"embedded image ({image_coverage:.1%}) + vector frame/text "
                f"(words={word_count}: out={words_outside_images}, in={words_inside_images}; "
                f"regions={active_regions}/{total_regions}; paths={vector_path_count})"
            )
        else:
            kind = "RASTER"
            reason = f"full-sheet embedded image ({image_coverage:.1%}) with sparse/embedded OCR words ({word_count})"

    return PageKindReport(
        file=file_label,
        page=page_num,
        width_pt=round(page_w, 1),
        height_pt=round(page_h, 1),
        kind=kind,
        word_count=word_count,
        words_inside_images=words_inside_images,
        words_outside_images=words_outside_images,
        active_grid_regions=active_regions,
        total_grid_regions=total_regions,
        region_word_coverage=round(region_coverage, 4),
        max_region_density_per_10k_pt2=round(max_region_density, 3),
        inside_img_density_per_10k_pt2=round(inside_density, 3),
        outside_img_density_per_10k_pt2=round(outside_density, 3),
        image_count=len(image_spans),
        image_coverage=round(image_coverage, 4),
        max_single_image_coverage=round(max_single_cov, 4),
        vector_path_count=vector_path_count,
        reason=reason,
        images=image_spans,
    )


def inspect_pdf_paths(paths: Iterable[Path], *, root: Path | None = None) -> list[PageKindReport]:
    """Scan all PDF files under `paths` and return per-page PageKindReport entries."""
    pdf_files: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() == ".pdf":
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                pdf_files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*.pdf")):
                rp = child.resolve()
                if rp not in seen:
                    seen.add(rp)
                    pdf_files.append(child)

    reports: list[PageKindReport] = []
    for pdf_path in pdf_files:
        label = str(pdf_path.relative_to(root)) if (root and pdf_path.is_relative_to(root)) else str(pdf_path)
        doc = pymupdf.open(str(pdf_path))
        try:
            for idx, page in enumerate(doc, start=1):
                reports.append(classify_pdf_page(page, file_label=label, page_num=idx))
        finally:
            doc.close()
    return reports


def format_table(reports: Sequence[PageKindReport]) -> str:
    """Format PageKindReport list as an aligned ASCII table."""
    if not reports:
        return "(no PDF pages found)"
    headers = (
        "File",
        "Pg",
        "Kind",
        "Words",
        "In/Out",
        "Reg",
        "MaxDens",
        "InDens",
        "OutDens",
        "Imgs",
        "ImgCov%",
        "Paths",
    )
    rows = []
    for r in reports:
        rows.append((
            r.file,
            str(r.page),
            r.kind,
            str(r.word_count),
            f"{r.words_inside_images}/{r.words_outside_images}",
            f"{r.active_grid_regions}/{r.total_grid_regions}",
            f"{r.max_region_density_per_10k_pt2:.2f}",
            f"{r.inside_img_density_per_10k_pt2:.2f}",
            f"{r.outside_img_density_per_10k_pt2:.2f}",
            str(r.image_count),
            f"{r.image_coverage * 100.0:.1f}%",
            str(r.vector_path_count),
        ))
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    sep = " | "
    lines = [
        sep.join(headers[i].ljust(widths[i]) for i in range(len(headers))),
        "-+-".join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in rows:
        lines.append(sep.join(row[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify PDF pages as VECTOR, RASTER, or HYBRID.")
    parser.add_argument("paths", nargs="*", help="PDF files or directories to scan (defaults to data/raw/NSKManufacturing and samples)")
    parser.add_argument("--json", action="store_true", help="Print JSON output instead of ASCII table")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    if args.paths:
        targets = [Path(p) for p in args.paths]
    else:
        targets = [
            repo_root / "data" / "raw" / "NSKManufacturing",
            repo_root / "samples",
        ]
        for t in targets:
            if not t.exists():
                print(f"[note] Directory not found: {t}", file=sys.stderr)

    reports = inspect_pdf_paths(targets, root=repo_root)
    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        print(format_table(reports))
        counts: dict[str, int] = {"VECTOR": 0, "RASTER": 0, "HYBRID": 0}
        for r in reports:
            counts[r.kind] = counts.get(r.kind, 0) + 1
        print(f"\nSummary ({len(reports)} page(s)): VECTOR={counts['VECTOR']}, RASTER={counts['RASTER']}, HYBRID={counts['HYBRID']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
