"""Run the extracted inspection ballooning pipeline on one drawing."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inspection.associate import associate_characteristics
from inspection.detect import compute_completeness_summary, detect_items
from inspection.ingest import ingest_drawing
from inspection.layout import analyze_layout
from inspection.report import generate_inspection_reports
from inspection.validate import render_debug_overlay, validate_items


def run(input_path: Path, output_dir: Path, *, model_path: str | None = None,
        numbering_order: str = "reading", unballooned_dimensions: str = "suggest",
        force_ocr: bool = False, max_pages: int | None = 5) -> list[dict]:
    pages = ingest_drawing(input_path, max_pages=max_pages, force_ocr=force_ocr)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for page in pages:
        layout = analyze_layout(page.gray_image, page.tokens, page.callouts,
                                embedded_images=page.embedded_images)
        detected = detect_items(page.gray_image, page.tokens, page.callouts, layout,
                                model_path=model_path, embedded_images=page.embedded_images)
        completeness = compute_completeness_summary(
            detected.get("items", []), page.tokens, layout,
            claimed_bboxes=[i.get("bbox", []) for i in detected.get("items", [])],
            ignored_items=detected.get("ignored_items", []), gray=page.gray_image,
            embedded_images=page.embedded_images)
        associated = associate_characteristics(
            page.gray_image, detected.get("items", []), layout,
            completeness=completeness, numbering_order=numbering_order,
            unballooned_dimensions=unballooned_dimensions)
        associated["completeness"] = completeness
        associated["yolo_status"] = detected.get("yolo_status", {})
        associated["detection_counts"] = detected.get("counts_by_class", {})
        validated = validate_items(associated, layout, completeness=completeness,
                                   tokens=page.tokens)
        stem = f"{input_path.stem}_page_{page.page}"
        overlay_path = output_dir / f"{stem}_overlay.png"
        render_debug_overlay(page.gray_image, validated, layout, out_path=overlay_path)
        report = generate_inspection_reports(
            validated, layout, output_dir=output_dir, stem=stem,
            overlay_image=overlay_path, gray_image=page.gray_image,
            drawing_name=input_path.name, drawing_info={
                "page": page.page, "dpi": page.dpi,
                "has_text_layer": page.has_text_layer,
                "ocr_engine": page.ocr_engine,
            }, run_libreoffice=False)
        results.append({"page": page.page, "report": report,
                        "overlay": str(overlay_path),
                        "yolo_status": detected.get("yolo_status", {})})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="PDF, PNG, JPG, WEBP, BMP, TIFF, DXF, or DWG")
    parser.add_argument("--output", type=Path, default=Path("ballooning_output"))
    parser.add_argument("--model", help="Optional YOLO .pt model path")
    parser.add_argument("--numbering-order", choices=("reading", "clockwise"), default="reading")
    parser.add_argument("--unballooned", choices=("suggest", "auto_add"), default="suggest")
    parser.add_argument("--force-ocr", action="store_true")
    parser.add_argument("--max-pages", type=int, default=5)
    args = parser.parse_args()
    for result in run(args.input, args.output, model_path=args.model,
                      numbering_order=args.numbering_order,
                      unballooned_dimensions=args.unballooned,
                      force_ocr=args.force_ocr, max_pages=args.max_pages):
        paths = result["report"]
        print(f"Page {result['page']}: JSON={paths['json_path']} XLSX={paths['xlsx_path']} PDF={paths['pdf_path']}")
        status = result["yolo_status"]
        print(f"YOLO backend={status.get('backend') or 'none'}; fallback={status.get('used_fallback_rules')}; {status.get('message', '')}")


if __name__ == "__main__":
    main()
