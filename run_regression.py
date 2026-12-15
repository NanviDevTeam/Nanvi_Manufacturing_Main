"""Batch regression runner across all 2D drawing samples in `/samples/`.

Runs Stages 1 -> 8 end-to-end on every supported drawing in `samples/` and prints
a summary table: sample, #items, #needs_review, part_class, build ok, weight check, bbox check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any

SUPPORTED_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _status_str(check: dict[str, Any] | None) -> str:
    if not isinstance(check, dict):
        return "ERR"
    passed = check.get("passed")
    if passed is True:
        return "PASS"
    if passed is False:
        return "FAIL"
    return "SKIP"


def _status_counts(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    return {
        status: sum(1 for row in rows if row.get(field) == status)
        for status in ("PASS", "FAIL", "SKIP", "ERR")
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_all_samples(
    samples_dir: Path,
    *,
    output_dir: Path | None = None,
    recursive: bool = False,
    deduplicate: bool = True,
) -> list[dict[str, Any]]:
    from inspection.associate import associate_characteristics
    from inspection.build3d import build_solid_from_features
    from inspection.detect import detect_items
    from inspection.features import extract_features
    from inspection.ingest import ingest_drawing
    from inspection.layout import analyze_layout
    from inspection.validate import render_debug_overlay, validate_items
    from inspection.validate3d import validate_3d_model
    from inspection.views import analyze_views

    file_iter = samples_dir.rglob("*") if recursive else samples_dir.iterdir()
    files = sorted(p for p in file_iter if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
    grouped_files: dict[str, list[Path]] = {}
    for path in files:
        grouped_files.setdefault(_file_sha256(path), []).append(path)
    work = [
        (group[0], digest, [path.name for path in group[1:]])
        for digest, group in grouped_files.items()
    ] if deduplicate else [
        (path, _file_sha256(path), []) for path in files
    ]
    rows: list[dict[str, Any]] = []

    if output_dir is None:
        output_context = tempfile.TemporaryDirectory(prefix="drawing_regression_")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_context = nullcontext(str(output_dir.resolve()))

    with output_context as tmp:
        tmp_dir = Path(tmp)
        for index, (sample_path, file_digest, duplicate_copies) in enumerate(work, start=1):
            stage = "ingest"
            print(f"[{index}/{len(work)}] {sample_path.name}", flush=True)
            try:
                pg = ingest_drawing(sample_path, max_pages=1)[0]
                stage = "layout"
                layout = analyze_layout(
                    pg.gray_image,
                    pg.tokens,
                    pg.callouts,
                    embedded_images=pg.embedded_images,
                )
                stage = "detection"
                det = detect_items(
                    pg.gray_image,
                    pg.tokens,
                    pg.callouts,
                    layout,
                    embedded_images=pg.embedded_images,
                )
                comp = det.get("completeness") or {}
                stage = "balloon association"
                assoc = associate_characteristics(pg.gray_image, det["items"], layout, completeness=comp)
                stage = "validation"
                val = validate_items(assoc, layout, completeness=comp, tokens=pg.tokens)

                chars = val.get("characteristics") or []
                stage = "view analysis"
                views_res = analyze_views(val, layout=layout, gray=pg.gray_image, tokens=pg.tokens)
                part_cls_info = views_res.get("part_classification") or {}
                part_cls = str(part_cls_info.get("part_class") or "UNKNOWN")

                stage = "feature extraction"
                feats = extract_features(
                    views_res,
                    chars,
                    layout=layout,
                    gray=pg.gray_image,
                    drawing_name=sample_path.name,
                )
                safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_path.stem).strip("._") or "drawing"
                out_sub = tmp_dir / f"{safe_stem}_{file_digest[:10]}"
                stage = "CAD build"
                b3d = build_solid_from_features(feats, out_dir=out_sub, stem=sample_path.stem)
                stage = "3D validation"
                v3d = validate_3d_model(
                    b3d,
                    feats,
                    views_result=views_res,
                    layout=layout,
                    gray=pg.gray_image,
                    out_dir=out_sub,
                    stem=sample_path.stem,
                )
                overlay_path = None
                if output_dir is not None:
                    stage = "balloon overlay"
                    overlay = out_sub / f"{safe_stem}_balloons_overlay.png"
                    render_debug_overlay(pg.gray_image, val, layout=layout, out_path=overlay)
                    overlay_path = str(overlay.resolve())

                completeness = det.get("completeness") or {}
                if output_dir is None:
                    step_path = None
                    stl_path = None
                else:
                    step_path = b3d.get("step_path")
                    stl_path = b3d.get("stl_path")

                rows.append({
                    "sample": sample_path.name,
                    "sha256": file_digest,
                    "duplicate_copies": duplicate_copies,
                    "items": len(chars),
                    "balloons_detected": sum(1 for item in det.get("items") or [] if item.get("cls") == "balloon"),
                    "characteristics_numbered": sum(1 for item in chars if item.get("balloon_number") is not None),
                    "numbering_gaps": list(val.get("missing_balloons") or []),
                    "needs_review": sum(1 for item in chars if item.get("needs_review")),
                    "unlinked_characteristics": sum(1 for item in chars if item.get("association_method") == "unlinked"),
                    "unclaimed_digit_tokens": completeness.get("unclaimed_digit_tokens", 0),
                    "digit_tokens_total": completeness.get("digit_tokens_total", 0),
                    "unclaimed_ratio": float(completeness.get("unclaimed_ratio", 0.0) or 0.0),
                    "completeness": str(completeness.get("status") or "unknown"),
                    "part_class": part_cls,
                    "features": feats.get("features") or [],
                    "model_pattern": (feats.get("model_pattern") or {}).get("key"),
                    "build_ok": bool(b3d.get("ok")),
                    "solid_valid": bool(b3d.get("solid_valid")),
                    "build_warnings": list(b3d.get("build_warnings") or []),
                    "feature_warnings": list(feats.get("build_warnings") or []),
                    "bounding_box_mm": b3d.get("bounding_box_mm"),
                    "volume_mm3": b3d.get("volume_mm3"),
                    "weight_check": _status_str(v3d.get("weight")),
                    "weight_validation": v3d.get("weight"),
                    "bbox_check": _status_str(v3d.get("bounding_box")),
                    "bbox_validation": v3d.get("bounding_box"),
                    "step_path": step_path,
                    "stl_path": stl_path,
                    "overlay_path": overlay_path,
                    "error": None,
                })
            except Exception as exc:
                print(f"  ERROR at {stage}: {type(exc).__name__}: {exc}", flush=True)
                rows.append({
                    "sample": sample_path.name,
                    "sha256": file_digest,
                    "duplicate_copies": duplicate_copies,
                    "items": 0,
                    "balloons_detected": 0,
                    "characteristics_numbered": 0,
                    "numbering_gaps": [],
                    "needs_review": 0,
                    "unlinked_characteristics": 0,
                    "unclaimed_digit_tokens": 0,
                    "digit_tokens_total": 0,
                    "unclaimed_ratio": 0.0,
                    "completeness": "err",
                    "part_class": f"ERR({type(exc).__name__})",
                    "features": [],
                    "model_pattern": None,
                    "build_ok": False,
                    "solid_valid": False,
                    "build_warnings": [],
                    "feature_warnings": [],
                    "bounding_box_mm": None,
                    "volume_mm3": None,
                    "weight_check": "ERR",
                    "weight_validation": None,
                    "bbox_check": "ERR",
                    "bbox_validation": None,
                    "step_path": None,
                    "stl_path": None,
                    "overlay_path": None,
                    "error": f"{stage}: {type(exc).__name__}: {exc}",
                })
    return rows


def format_table(rows: list[dict[str, Any]]) -> str:
    headers = (
        "sample", "#dims", "#numbered", "gaps", "unclaimed ratio",
        "completeness", "part_class", "build", "solid", "#warnings", "error",
    )
    str_rows = [
        (
            r["sample"],
            str(r["items"]),
            str(r["characteristics_numbered"]),
            str(len(r["numbering_gaps"])),
            f"{r['unclaimed_digit_tokens']}/{r['digit_tokens_total']} ({r['unclaimed_ratio']:.2f})",
            str(r["completeness"]),
            str(r["part_class"]),
            "OK" if r["build_ok"] else "NO",
            "YES" if r["solid_valid"] else "NO",
            str(len(r["feature_warnings"]) + len(r["build_warnings"])),
            str(r["error"] or ""),
        )
        for r in rows
    ]
    widths = [
        max([len(h)] + [len(sr[i]) for sr in str_rows])
        for i, h in enumerate(headers)
    ]
    sep = " | ".join("-" * w for w in widths)
    lines = [
        " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))),
        sep,
    ]
    for sr in str_rows:
        lines.append(" | ".join(sr[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stages 1-8 against a drawing dataset.")
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "samples",
        help="Directory containing drawing files",
    )
    parser.add_argument("--recursive", action="store_true", help="Include drawings in nested directories")
    parser.add_argument("--keep-duplicates", action="store_true", help="Process byte-identical copies separately")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Retain generated STEP/STL files and balloon overlays under this directory",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        help="Write detailed per-drawing metrics and feature data to this JSON file",
    )
    args = parser.parse_args()
    if not args.samples_dir.is_dir():
        print(f"Samples directory not found: {args.samples_dir}", file=sys.stderr)
        return 1

    rows = run_all_samples(
        args.samples_dir,
        output_dir=args.output_dir,
        recursive=args.recursive,
        deduplicate=not args.keep_duplicates,
    )
    print(format_table(rows))
    skipped_duplicates = sum(len(row.get("duplicate_copies") or []) for row in rows)
    errors = sum(1 for row in rows if row.get("error"))
    report = {
        "source_directory": str(args.samples_dir.resolve()),
        "input_files": len(rows) + skipped_duplicates,
        "processed_drawings": len(rows),
        "exact_duplicates_skipped": skipped_duplicates,
        "pipeline_errors": errors,
        "cad_builds_succeeded": sum(1 for row in rows if row.get("build_ok")),
        "valid_solids": sum(1 for row in rows if row.get("solid_valid")),
        "drawings_with_review_warnings": sum(
            1 for row in rows if row.get("feature_warnings") or row.get("build_warnings")
        ),
        "bounding_box_status_counts": _status_counts(rows, "bbox_check"),
        "weight_status_counts": _status_counts(rows, "weight_check"),
        "balloon_ground_truth_available": False,
        "balloon_recall": None,
        "balloon_recall_note": "Recall cannot be measured without verified per-drawing balloon annotations.",
        "rows": rows,
    }
    report_path = args.report_json
    if report_path is None and args.output_dir is not None:
        report_path = args.output_dir / "dataset_report.json"
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"Detailed report: {report_path.resolve()}")
    print(
        f"SUMMARY processed={len(rows)} duplicates_skipped={skipped_duplicates} "
        f"errors={errors} cad_built={report['cad_builds_succeeded']} "
        f"valid_solids={report['valid_solids']} "
        f"review_warnings={report['drawings_with_review_warnings']} "
        f"bbox={report['bounding_box_status_counts']} "
        f"weight={report['weight_status_counts']}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
