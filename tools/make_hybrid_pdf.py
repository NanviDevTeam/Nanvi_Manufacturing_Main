"""Synthetic Hybrid PDF Generator & Pure Vector / Pure Raster / Hybrid Evaluator.

Takes a vector engineering drawing PDF (with optional ground-truth JSON inside ``data/raw``),
renders only its interior drawing area to a 150 DPI bitmap, inserts it via
``page.insert_image`` into a PDF page that preserves the outer frame and title block as
vector text/paths, and writes the generated hybrid PDF under a git-ignored ``training/``
subfolder (``training/augmented/`` or ``training/reports/``).

Also provides helpers to evaluate recall, precision, value accuracy, and balloon-number
accuracy across Pure Vector, Pure Raster, and Hybrid modes against ground truth without
committing any customer drawing data to git.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pymupdf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class EvalMetrics:
    mode: str
    gt_count: int
    pred_count: int
    matched: int
    recall: float
    precision: float
    value_accuracy: float
    balloon_accuracy: float
    completeness_status: str
    overall_confidence_pct: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_val_str(val: Any) -> str:
    s = str(val or "").strip().upper()
    s = s.replace("⌀", "Ø").replace("∅", "Ø").replace("ø", "Ø")
    s = re.sub(r"\s+", "", s)
    return s


def _extract_numeric_tokens(text: str) -> list[float]:
    nums: list[float] = []
    for m in re.finditer(r"(?:\d+\.\d+|\.\d+|\d+)", text or ""):
        try:
            nums.append(float(m.group(0)))
        except ValueError:
            pass
    return nums


def _bbox_pt_to_px(bbox_pt: Sequence[float], dpi: float) -> list[int]:
    sc = dpi / 72.0
    x, y, w, h = [float(v) for v in bbox_pt[:4]]
    return [int(round(x * sc)), int(round(y * sc)), max(1, int(round(w * sc))), max(1, int(round(h * sc)))]


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, aw, ah = [float(v) for v in a[:4]]
    bx0, by0, bw, bh = [float(v) for v in b[:4]]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-6, aw * ah + bw * bh - inter)


def _center_dist(a: Sequence[float], b: Sequence[float]) -> float:
    acx, acy = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bcx, bcy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    return math.hypot(acx - bcx, acy - bcy)


def _compute_drawing_region_pt(page: pymupdf.Page) -> pymupdf.Rect:
    """Identify the interior drawing region to rasterize while preserving outer frame/title block."""
    from inspection.ingest import merge_nearby_tokens
    from inspection.layout import analyze_layout

    page_rect = page.rect
    dpi = 150.0
    scale = dpi / 72.0
    pix = page.get_pixmap(dpi=int(dpi), colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    del pix

    raw_words = page.get_text("words") or []
    tokens = []
    for x0, y0, x1, y1, word, *_ in raw_words:
        ws = str(word).strip()
        if not ws:
            continue
        px0, py0 = int(round(x0 * scale)), int(round(y0 * scale))
        px1, py1 = max(px0 + 1, int(round(x1 * scale))), max(py0 + 1, int(round(y1 * scale)))
        tokens.append({"text": ws, "bbox": [px0, py0, px1 - px0, py1 - py0], "confidence": 1.0, "source": "pymupdf"})

    lay = analyze_layout(gray, tokens, merge_nearby_tokens(tokens))
    views = [v for v in (lay.get("views") or []) if v.get("bbox")]
    tb = (lay.get("title_block") or {}).get("bbox")
    rev = (lay.get("revision_table") or {}).get("bbox") if isinstance(lay.get("revision_table"), dict) else None
    leg = (lay.get("legend") or {}).get("bbox") if isinstance(lay.get("legend"), dict) else None
    sb = lay.get("sheet_border")

    if views:
        vx0 = min(v["bbox"][0] for v in views) / scale
        vy0 = min(v["bbox"][1] for v in views) / scale
        vx1 = max(v["bbox"][0] + v["bbox"][2] for v in views) / scale
        vy1 = max(v["bbox"][1] + v["bbox"][3] for v in views) / scale
        # Expand slightly to enclose all outer dimension leaders around views while avoiding outer TB
        pad_x = 0.04 * page_rect.width
        pad_y = 0.04 * page_rect.height
        x0 = max(page_rect.x0 + 24.0, vx0 - pad_x)
        y0 = max(page_rect.y0 + 24.0, vy0 - pad_y)
        x1 = min(page_rect.x1 - 24.0, vx1 + pad_x)
        y1 = min(page_rect.y1 - 24.0, vy1 + pad_y)
        for ex in (tb, rev, leg):
            if ex and len(ex) >= 4:
                ex0, ey0, ex1, ey1 = ex[0] / scale, ex[1] / scale, (ex[0] + ex[2]) / scale, (ex[1] + ex[3]) / scale
                if ex0 > x0 + 80.0 and ey1 > y0 + 80.0 and ex0 < x1 and ey0 < y1:
                    if (ex0 - x0) >= (ey0 - y0):
                        x1 = min(x1, ex0 - 4.0)
                    else:
                        y1 = min(y1, ey0 - 4.0)
        if (x1 - x0) >= 0.25 * page_rect.width and (y1 - y0) >= 0.25 * page_rect.height:
            return pymupdf.Rect(x0, y0, x1, y1) & page_rect

    # Safe interior box keeping bottom/right frame & title-block zone intact
    if tb and len(tb) >= 4:
        tb_y0 = tb[1] / scale
        tb_x0 = tb[0] / scale
        y1_lim = max(page_rect.y0 + 0.50 * page_rect.height, min(page_rect.y1 - 36.0, tb_y0 - 6.0))
        x1_lim = max(page_rect.x0 + 0.55 * page_rect.width, min(page_rect.x1 - 36.0, tb_x0 - 6.0 if tb_x0 > 0.45 * page_rect.width else page_rect.x1 - 36.0))
        return pymupdf.Rect(page_rect.x0 + 36.0, page_rect.y0 + 36.0, x1_lim, y1_lim) & page_rect

    return pymupdf.Rect(
        page_rect.x0 + 0.05 * page_rect.width,
        page_rect.y0 + 0.05 * page_rect.height,
        page_rect.x0 + 0.72 * page_rect.width,
        page_rect.y0 + 0.78 * page_rect.height,
    )


def create_hybrid_pdf(
    src_pdf: str | Path,
    out_pdf: str | Path,
    *,
    bitmap_dpi: int = 150,
    draw_rect_pt: Sequence[float] | None = None,
    page_index: int = 0,
) -> dict[str, Any]:
    """Convert a vector PDF page into a hybrid PDF: rasterized drawing region + vector frame/title-block."""
    src_path = Path(src_pdf)
    out_path = Path(out_pdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(str(src_path))
    try:
        src_page = doc[page_index]
        page_rect = src_page.rect
        if draw_rect_pt is not None and len(draw_rect_pt) >= 4:
            clip_rect = pymupdf.Rect(draw_rect_pt[:4]) & page_rect
        else:
            clip_rect = _compute_drawing_region_pt(src_page)

        # Render only the interior drawing area at `bitmap_dpi` (default 150 DPI)
        pix = src_page.get_pixmap(clip=clip_rect, dpi=int(bitmap_dpi), colorspace=pymupdf.csRGB)
        png_bytes = pix.tobytes("png")
        bm_w, bm_h = pix.width, pix.height
        del pix

        # Build output page: copy frame/title-block bands OUTSIDE clip_rect (preserving vector text & paths)
        # while avoiding leaving duplicate invisible/underlying vector text inside clip_rect.
        out_doc = pymupdf.open()
        out_page = out_doc.new_page(width=page_rect.width, height=page_rect.height)

        strips = [
            pymupdf.Rect(page_rect.x0, page_rect.y0, page_rect.x1, clip_rect.y0),                  # top frame
            pymupdf.Rect(page_rect.x0, clip_rect.y1, page_rect.x1, page_rect.y1),                  # bottom frame/TB
            pymupdf.Rect(page_rect.x0, clip_rect.y0, clip_rect.x0, clip_rect.y1),                  # left margin
            pymupdf.Rect(clip_rect.x1, clip_rect.y0, page_rect.x1, clip_rect.y1),                  # right frame/TB
        ]
        for st in strips:
            if st.width > 0.5 and st.height > 0.5:
                out_page.show_pdf_page(st, doc, page_index, clip=st)

        # Redact any partial word that crossed the clip boundary onto the white interior
        for wd in out_page.get_text("words") or []:
            wbox = pymupdf.Rect(wd[:4])
            if (wbox & clip_rect).get_area() > 0.35 * max(wbox.get_area(), 1e-6):
                out_page.add_redact_annot(wbox, fill=(1, 1, 1))
        out_page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)

        # Insert the rasterized drawing bitmap cleanly via page.insert_image
        out_page.insert_image(clip_rect, stream=png_bytes, keep_proportion=False)
        out_doc.save(str(out_path))
        words_after = len(out_page.get_text("words") or [])
        imgs_after = len(out_page.get_image_info(xrefs=True) or [])
        out_doc.close()

        cov = float(clip_rect.get_area()) / max(float(page_rect.get_area()), 1.0)
        return {
            "source_pdf": str(src_path),
            "output_pdf": str(out_path),
            "bitmap_dpi": int(bitmap_dpi),
            "bitmap_px": [bm_w, bm_h],
            "draw_rect_pt": [round(float(clip_rect.x0), 2), round(float(clip_rect.y0), 2), round(float(clip_rect.x1), 2), round(float(clip_rect.y1), 2)],
            "coverage": round(cov, 4),
            "text_words_kept": words_after,
            "embedded_images": imgs_after,
        }
    finally:
        doc.close()


def create_pure_raster_pdf(
    src_pdf: str | Path,
    out_pdf: str | Path,
    *,
    bitmap_dpi: int = 150,
    page_index: int = 0,
) -> Path:
    """Render an entire vector page to a single 150 DPI bitmap PDF (zero text layer)."""
    src_path = Path(src_pdf)
    out_path = Path(out_pdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(src_path))
    try:
        pg = doc[page_index]
        rect = pg.rect
        pix = pg.get_pixmap(dpi=int(bitmap_dpi), colorspace=pymupdf.csRGB)
        png_bytes = pix.tobytes("png")
        del pix
        out_doc = pymupdf.open()
        out_pg = out_doc.new_page(width=rect.width, height=rect.height)
        out_pg.insert_image(rect, stream=png_bytes, keep_proportion=False)
        out_doc.save(str(out_path))
        out_doc.close()
        return out_path
    finally:
        doc.close()


def evaluate_pdf_against_gt(
    pdf_path: str | Path,
    gt_payload: dict[str, Any],
    *,
    mode_label: str,
    simulate_skip_image_ocr: bool = False,
) -> EvalMetrics:
    """Run Stages 1-4 on `pdf_path` and compare recall, precision, value accuracy, and balloon accuracy against GT."""
    from inspection.associate import associate_characteristics
    from inspection.detect import compute_completeness_summary, detect_items
    from inspection.ingest import IngestPageResult, ingest_drawing, merge_nearby_tokens
    from inspection.layout import analyze_layout
    from inspection.validate import validate_items

    p = Path(pdf_path)
    if simulate_skip_image_ocr:
        # Simulate pre-fix bug behavior: read ONLY page.get_text("words"), skipping embedded image OCR
        doc = pymupdf.open(str(p))
        try:
            page = doc[0]
            dpi = 150.0
            scale = dpi / 72.0
            pix = page.get_pixmap(dpi=int(dpi), colorspace=pymupdf.csGRAY)
            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
            del pix
            pm_tokens = [
                {
                    "text": str(wd[4]).strip(),
                    "bbox": [int(round(wd[0] * scale)), int(round(wd[1] * scale)), max(1, int(round((wd[2] - wd[0]) * scale))), max(1, int(round((wd[3] - wd[1]) * scale)))],
                    "confidence": 1.0,
                    "source": "pymupdf",
                    "page": 1,
                }
                for wd in (page.get_text("words") or [])
                if str(wd[4]).strip()
            ]
            from inspection.ingest import _extract_embedded_images_info

            emb_imgs, emb_cov, _ = _extract_embedded_images_info(page, scale, gray.shape[1], gray.shape[0])
            pg = IngestPageResult(
                page=1,
                width=gray.shape[1],
                height=gray.shape[0],
                dpi=dpi,
                has_text_layer=bool(pm_tokens),
                deskew_angle=0.0,
                ocr_engine=None,
                tokens=pm_tokens,
                callouts=merge_nearby_tokens(pm_tokens),
                gray_image=gray,
                page_kind="HYBRID" if emb_cov >= 0.05 else "VECTOR",
                embedded_images=emb_imgs,
                embedded_image_coverage=emb_cov,
                ocr_image_callout_count=0,
            )
        finally:
            doc.close()
    else:
        pg = ingest_drawing(p, max_pages=1)[0]

    lay = analyze_layout(pg.gray_image, pg.tokens, pg.callouts, embedded_images=pg.embedded_images)
    det = detect_items(pg.gray_image, pg.tokens, pg.callouts, lay, embedded_images=pg.embedded_images)
    assoc = associate_characteristics(
        pg.gray_image,
        det["items"],
        lay,
        completeness=det["completeness"],
        unballooned_dimensions="auto_add",
    )
    val = validate_items(assoc, lay, completeness=det["completeness"], tokens=pg.tokens)

    gt_balloons = [
        b for b in (gt_payload.get("balloons") or [])
        if str(b.get("kind") or "").lower() != "note"
    ]
    preds = [
        c for c in (val.get("characteristics") or [])
        if c.get("cls") not in ("balloon", "note", "datum_label") and not c.get("in_ignored_view")
    ]

    eval_dpi = float(pg.dpi or 150.0)
    used_pred: set[int] = set()
    matched = 0
    val_ok = 0
    bal_ok = 0

    for gt in gt_balloons:
        gb_px = _bbox_pt_to_px(gt["bbox_pt"], eval_dpi)
        gt_nom = (gt.get("parsed") or {}).get("nominal")
        gt_norm = _norm_val_str(gt.get("text_normalized") or gt.get("text_raw"))
        gt_bnum = gt.get("balloon_number")

        best_idx = None
        best_score = -1.0
        for pi, pr in enumerate(preds):
            if pi in used_pred:
                continue
            pb = pr["bbox"]
            iou = _bbox_iou(gb_px, pb)
            cd = _center_dist(gb_px, pb)
            pr_nums = _extract_numeric_tokens(str(pr.get("text") or ""))
            nom_match = (gt_nom is not None and any(abs(float(x) - float(gt_nom)) <= 0.15 for x in pr_nums))
            if iou >= 0.12 or cd <= max(90.0, 1.8 * max(gb_px[2], gb_px[3])):
                sc = iou * 3.0 + (2.0 if nom_match else 0.0) - cd * 0.005
                if sc > best_score:
                    best_score = sc
                    best_idx = pi

        if best_idx is not None:
            used_pred.add(best_idx)
            matched += 1
            pr = preds[best_idx]
            pr_parsed = pr.get("parsed") or {}
            pr_nom = pr_parsed.get("value") if pr.get("cls") == "gdt_frame" else pr_parsed.get("nominal")
            pr_norm = _norm_val_str(pr.get("text"))
            if gt_nom is not None and pr_nom is not None and abs(float(pr_nom) - float(gt_nom)) <= 0.08:
                val_ok += 1
            elif gt_norm and pr_norm and (gt_norm in pr_norm or pr_norm in gt_norm):
                val_ok += 1

            p_bnums = pr.get("balloon_numbers") or ([pr.get("balloon_number")] if pr.get("balloon_number") is not None else [])
            if gt_bnum is not None and any(str(x) == str(gt_bnum) for x in p_bnums):
                bal_ok += 1

    gt_n = len(gt_balloons)
    pr_n = len(preds)
    recall = round(matched / float(gt_n), 4) if gt_n else 0.0
    precision = round(matched / float(pr_n), 4) if pr_n else 0.0
    val_acc = round(val_ok / float(gt_n), 4) if gt_n else 0.0
    bal_acc = round(bal_ok / float(gt_n), 4) if gt_n else 0.0
    comp = val.get("completeness") or det.get("completeness") or {}
    vs = val.get("validation_summary") or {}
    return EvalMetrics(
        mode=mode_label,
        gt_count=gt_n,
        pred_count=pr_n,
        matched=matched,
        recall=recall,
        precision=precision,
        value_accuracy=val_acc,
        balloon_accuracy=bal_acc,
        completeness_status=str(comp.get("status") or "unknown"),
        overall_confidence_pct=int(vs.get("overall_confidence_pct") or 0),
    )


def build_synthetic_dev_vector_and_gt(out_pdf: Path) -> tuple[Path, dict[str, Any]]:
    """Build a zero-customer-data synthetic vector PDF + ground truth JSON for self-contained testing."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=1191, height=842)

    # Outer border + title block text (vector)
    page.draw_rect(pymupdf.Rect(24, 24, 1167, 818), width=1.5)
    tb_rect = pymupdf.Rect(760, 650, 1167, 818)
    page.draw_rect(tb_rect, width=1.5)
    page.draw_line((760, 710), (1167, 710), width=1.0)
    page.draw_line((760, 765), (1167, 765), width=1.0)
    page.insert_text((780, 682), "DWG NO: SYNTH-DEV-001", fontsize=11)
    page.insert_text((780, 700), "MATERIAL: STEEL AISI 1045", fontsize=10)
    page.insert_text((780, 735), "SCALE: 1:1   UNITS: MM", fontsize=10)
    page.insert_text((780, 755), "UNLESS OTHERWISE SPECIFIED ISO 2768-m", fontsize=9)
    page.insert_text((780, 790), "DRAWN BY: DEV   REV: A", fontsize=10)

    # Interior drawing region (part geometry + dimensions + printed balloons)
    draw_rect = [90.0, 90.0, 680.0, 600.0]
    page.draw_rect(pymupdf.Rect(160, 190, 560, 440), width=2.0)
    page.draw_circle((360, 315), 75, width=1.8)

    callouts_gt = [
        (1, "linear", "80.0±0.1", 80.0, (290, 165), [280, 148, 95, 22]),
        (2, "diameter", "Ø42±0.05", 42.0, (290, 318), [280, 300, 95, 22]),
        (3, "linear", "50.0±0.2", 50.0, (575, 320), [568, 302, 95, 22]),
        (4, "linear", "25±0.1", 25.0, (290, 480), [282, 462, 85, 22]),
    ]
    gt_balloons: list[dict[str, Any]] = []
    for bnum, kind, txt, nom, pt, box_pt in callouts_gt:
        cx = box_pt[0] - 32
        cy = box_pt[1] + 11
        page.draw_circle((cx, cy), 12, width=1.2)
        page.insert_text((cx - 4, cy + 4), str(bnum), fontsize=10)
        page.draw_line((cx + 12, cy), (box_pt[0], cy), width=1.0)
        page.insert_text(pt, txt, fontsize=13)
        gt_balloons.append({
            "balloon_number": bnum,
            "kind": kind,
            "text_raw": txt,
            "text_normalized": txt,
            "bbox_pt": box_pt,
            "parsed": {"nominal": nom, "unit": "mm"},
        })

    doc.save(str(out_pdf))
    doc.close()

    gt_payload = {
        "drawing_file": out_pdf.name,
        "page_size_pt": [1191.0, 842.0],
        "unit": "mm",
        "draw_rect_pt": draw_rect,
        "balloons": gt_balloons,
    }
    return out_pdf, gt_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a synthetic 150 DPI hybrid PDF from a vector drawing and evaluate.")
    parser.add_argument("--input", type=Path, default=None, help="Source vector PDF path (typically inside data/raw)")
    parser.add_argument("--gt", type=Path, default=None, help="Ground-truth JSON path matching the source drawing")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "training" / "augmented", help="Git-ignored output directory under training/")
    parser.add_argument("--dpi", type=int, default=150, help="Rasterization DPI for the drawing area (default: 150)")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.input and args.input.is_file():
        vec_pdf = args.input
        gt_data = json.loads(args.gt.read_text(encoding="utf-8")) if (args.gt and args.gt.is_file()) else None
        stem = vec_pdf.stem
    else:
        stem = "synthetic_dev_part"
        vec_pdf = args.out_dir / f"{stem}_vector.pdf"
        vec_pdf, gt_data = build_synthetic_dev_vector_and_gt(vec_pdf)

    draw_rect_pt = gt_data.get("draw_rect_pt") if gt_data else None
    hybrid_pdf = args.out_dir / f"{stem}_hybrid_{args.dpi}dpi.pdf"
    raster_pdf = args.out_dir / f"{stem}_raster_{args.dpi}dpi.pdf"

    info = create_hybrid_pdf(vec_pdf, hybrid_pdf, bitmap_dpi=args.dpi, draw_rect_pt=draw_rect_pt)
    create_pure_raster_pdf(vec_pdf, raster_pdf, bitmap_dpi=args.dpi)
    print(json.dumps(info, indent=2))

    if gt_data:
        rows = [
            evaluate_pdf_against_gt(vec_pdf, gt_data, mode_label="PURE_VECTOR"),
            evaluate_pdf_against_gt(raster_pdf, gt_data, mode_label="PURE_RASTER"),
            evaluate_pdf_against_gt(hybrid_pdf, gt_data, mode_label="HYBRID_BEFORE", simulate_skip_image_ocr=True),
            evaluate_pdf_against_gt(hybrid_pdf, gt_data, mode_label="HYBRID_AFTER", simulate_skip_image_ocr=False),
        ]
        print("\nMode          | GT | Pred | Match | Recall | Prec  | ValAcc | BalAcc | Completeness            | Conf")
        print("--------------+----+------+-------+--------+-------+--------+--------+-------------------------+-----")
        for r in rows:
            print(
                f"{r.mode:<13} | {r.gt_count:>2} | {r.pred_count:>4} | {r.matched:>5} | "
                f"{r.recall:>6.2f} | {r.precision:>5.2f} | {r.value_accuracy:>6.2f} | "
                f"{r.balloon_accuracy:>6.2f} | {r.completeness_status:<23} | {r.overall_confidence_pct:>3}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
