"""Emit deterministic stage outputs for a source-versus-copy comparison."""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

root = Path(sys.argv[1]).resolve()
image_path = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(root))

from inspection.associate import associate_characteristics
from inspection.detect import compute_completeness_summary, detect_items
from inspection.ingest import ingest_drawing
from inspection.layout import analyze_layout
from inspection.validate import validate_items

pages_out = []
for page in ingest_drawing(image_path):
    layout = analyze_layout(page.gray_image, page.tokens, page.callouts,
                            embedded_images=page.embedded_images)
    detected = detect_items(page.gray_image, page.tokens, page.callouts, layout,
                            embedded_images=page.embedded_images)
    completeness = compute_completeness_summary(
        detected.get("items", []), page.tokens, layout,
        claimed_bboxes=[item.get("bbox", []) for item in detected.get("items", [])],
        ignored_items=detected.get("ignored_items", []), gray=page.gray_image,
        embedded_images=page.embedded_images)
    associated = associate_characteristics(
        page.gray_image, detected.get("items", []), layout,
        completeness=completeness, numbering_order="reading",
        unballooned_dimensions="suggest")
    associated["completeness"] = completeness
    validated = validate_items(associated, layout, completeness=completeness,
                               tokens=page.tokens)
    pages_out.append({"page": page.page, "tokens": page.tokens,
                      "callouts": page.callouts, "layout": layout,
                      "detections": detected, "association": associated,
                      "validated": validated})
print(json.dumps(pages_out, sort_keys=True, ensure_ascii=False, default=str))
