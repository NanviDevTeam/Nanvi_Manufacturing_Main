"""Stage 1-3 detection and completeness evaluator across `/samples/`.

Reports for every drawing in `samples/`:
- items detected
- digit-bearing OCR tokens total vs not claimed by any item
- unclaimed ratio
- dual-dimension items attached / mismatched
- GD&T frames (including missed-symbol candidates)
- completeness flag (`possibly incomplete` vs `ok`)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

SUPPORTED_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _fallback_completeness(det: dict[str, Any], tokens: list[dict[str, Any]], layout: dict[str, Any]) -> dict[str, Any]:
    items = det.get("items") or []
    ignored = det.get("ignored_items") or []
    boxes = [list(it["bbox"][:4]) for it in items if isinstance(it.get("bbox"), (list, tuple)) and len(it["bbox"]) >= 4]
    boxes.extend(list(it["bbox"][:4]) for it in ignored if isinstance(it.get("bbox"), (list, tuple)) and len(it["bbox"]) >= 4)
    dig_toks = [t for t in tokens if re.search(r"\d", str(t.get("text", "")))]
    # Fallback computes body metrics directly
    excl = []
    for k in ("title_block", "revision_table", "part_table", "notes_area"):
        r = layout.get(k)
        if isinstance(r, dict) and isinstance(r.get("bbox"), (list, tuple)) and len(r["bbox"]) >= 4:
            excl.append(r["bbox"])
    body_toks = [
        t for t in dig_toks
        if not any(
            (ex[0] - 2.0) <= (t["bbox"][0] + t["bbox"][2] / 2.0) <= (ex[0] + ex[2] + 2.0)
            and (ex[1] - 2.0) <= (t["bbox"][1] + t["bbox"][3] / 2.0) <= (ex[1] + ex[3] + 2.0)
            for ex in excl
        )
    ]

    def _claimed(tok: dict[str, Any]) -> bool:
        tb = tok.get("bbox") or [0, 0, 0, 0]
        cx = tb[0] + tb[2] / 2.0
        cy = tb[1] + tb[3] / 2.0
        return any(
            (bx - 4.0) <= cx <= (bx + bw + 4.0) and (by - 4.0) <= cy <= (by + bh + 4.0)
            for bx, by, bw, bh in boxes
        )

    claimed = sum(1 for t in body_toks if _claimed(t))
    total = len(body_toks)
    unclaimed = total - claimed
    ratio = round(unclaimed / float(total), 4) if total > 0 else 0.0
    n_items = len(items)
    poss = (total >= 3 and n_items == 0) or (n_items <= 6 and ratio >= 0.65 and unclaimed >= 8) or (n_items <= 8 and ratio >= 0.75 and unclaimed >= 15)
    return {
        "items_detected": n_items,
        "body_digit_tokens": total,
        "body_unclaimed": unclaimed,
        "ratio": ratio,
        "digit_tokens_total": total,
        "digit_tokens_claimed": claimed,
        "unclaimed_digit_tokens": unclaimed,
        "unclaimed_ratio": ratio,
        "possibly_incomplete": poss,
        "status": "possibly incomplete" if poss else "ok",
    }


def evaluate_samples(samples_dir: Path) -> list[dict[str, Any]]:
    from inspection.associate import associate_characteristics
    from inspection.detect import detect_items
    from inspection.ingest import ingest_drawing
    from inspection.layout import analyze_layout
    from inspection.validate import validate_items

    files = sorted(
        p for p in samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    rows: list[dict[str, Any]] = []
    for sample_path in files:
        pg = ingest_drawing(sample_path, max_pages=1)[0]
        layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
        det = detect_items(pg.gray_image, pg.tokens, pg.callouts, layout)
        comp = det.get("completeness") or _fallback_completeness(det, pg.tokens, layout)
        assoc = associate_characteristics(pg.gray_image, det["items"], layout)
        val = validate_items(assoc, layout)

        items = det.get("items") or []
        chars = val.get("characteristics") or []
        dual_attached = sum(1 for it in items if (it.get("parsed") or {}).get("alt_value") is not None)
        dual_mismatch = sum(
            1 for it in items
            if "dual_unit_mismatch" in (it.get("validation_flags") or [])
            or "dual-unit mismatch" in str((it.get("parsed") or {}).get("note") or "").lower()
        )
        gdt_unrecog = sum(
            1 for it in items
            if it.get("cls") == "gdt_frame"
            and "symbol not recognised" in str((it.get("parsed") or {}).get("note") or "").lower()
        )
        b_tot = comp.get("body_digit_tokens", comp.get("body_digit_tokens_total", comp.get("digit_tokens_total", 0)))
        b_unc = comp.get("body_unclaimed", comp.get("body_unclaimed_digit_tokens", comp.get("unclaimed_digit_tokens", 0)))
        b_rat = comp.get("ratio", comp.get("body_unclaimed_ratio", comp.get("unclaimed_ratio", 0.0)))
        rows.append({
            "sample": sample_path.name,
            "items_detected": comp["items_detected"],
            "body_unclaimed": b_unc,
            "body_digit_tokens": b_tot,
            "ratio": b_rat,
            "dual_attached": dual_attached,
            "dual_mismatch": dual_mismatch,
            "gdt_unrecog": gdt_unrecog,
            "needs_review": sum(1 for c in chars if c.get("needs_review")),
            "completeness": comp["status"],
        })
    return rows


def format_table(rows: list[dict[str, Any]]) -> str:
    headers = (
        "sample",
        "items detected",
        "body_unclaimed / body_dig",
        "ratio",
        "dual (mismatch)",
        "gdt unrecog",
        "#needs_review",
        "completeness",
    )
    str_rows = [
        (
            r["sample"],
            str(r["items_detected"]),
            f"{r['body_unclaimed']} / {r['body_digit_tokens']}",
            f"{r['ratio']:.2f}",
            f"{r['dual_attached']} ({r['dual_mismatch']})",
            str(r["gdt_unrecog"]),
            str(r["needs_review"]),
            str(r["completeness"]),
        )
        for r in rows
    ]
    widths = [max([len(h)] + [len(sr[i]) for sr in str_rows]) for i, h in enumerate(headers)]
    sep = " | ".join("-" * w for w in widths)
    lines = [" | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))), sep]
    for sr in str_rows:
        lines.append(" | ".join(sr[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Stage 1-3 detection and completeness on /samples/.")
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "samples",
        help="Path to sample drawings directory",
    )
    args = parser.parse_args()
    if not args.samples_dir.is_dir():
        print(f"Samples directory not found: {args.samples_dir}", file=sys.stderr)
        return 1
    rows = evaluate_samples(args.samples_dir)
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
