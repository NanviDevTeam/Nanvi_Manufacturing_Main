"""Build the active drawing context shared by engineering agents."""
from __future__ import annotations

import re
from typing import Any

from . import engineering
from .document_pipeline import validate_records


def build_context(documents: list[dict[str, Any]], folder_name: str = "") -> dict[str, Any]:
    records = [
        record
        for document in documents
        for record in document.get("engineering_records", [])
    ]
    text = "\n".join(document.get("text", "") for document in documents)
    extracted = engineering.regex_extract(text, records)
    dimensions = list(extracted.get("dimensions", []))
    overall_dimensions = []
    match = re.search(
        r"(?P<a>\d+(?:\.\d+)?)\s*(?:mm\s*)?[x×]\s*"
        r"(?P<b>\d+(?:\.\d+)?)\s*(?:mm\s*)?[x×]\s*"
        r"(?P<c>\d+(?:\.\d+)?)\s*(?:mm\b)?",
        text,
        re.IGNORECASE,
    )
    if match:
        page_number = _page_for_text(documents, match.group(0))
        overall_dimensions = [
            {
                "value_mm": float(value),
                "original_text": match.group(0),
                "page_number": page_number,
                "source_reference": f"{documents[0].get('name', 'drawing')}:page:{page_number}"
                if page_number else None,
            }
            for value in match.groups()
        ]
        existing = {(item.get("value_mm"), item.get("original_text")) for item in dimensions}
        dimensions.extend(
            item for item in overall_dimensions
            if (item["value_mm"], item["original_text"]) not in existing
        )
    materials = [
        record for record in records
        if record.get("feature_category") == "material"
    ]
    standards = [
        record for record in records
        if record.get("feature_category") == "standard"
    ]
    threads = [
        record for record in records
        if record.get("feature_category") == "thread"
    ]
    weights = [
        record for record in records
        if record.get("feature_category") == "reference_weight"
    ]
    if not weights and extracted.get("reference_weight"):
        weights = [extracted["reference_weight"]]
    mechanical_properties = []
    for match in re.finditer(r"Minimum Yield Strength\s*=\s*([^;)\n]+)", text, re.IGNORECASE):
        mechanical_properties.append({
            "property": "minimum_yield_strength",
            "value": match.group(1).strip(),
            "original_text": match.group(0),
            "source_page": _page_for_text(documents, match.group(0)),
        })
    missing = []
    if not dimensions and not overall_dimensions:
        missing.append("dimensions")
    if not materials and not extracted.get("material"):
        missing.append("material")
    if not weights:
        missing.append("reference weight")
    if not threads and not extracted.get("thread_specs"):
        missing.append("thread specification")
    conflicts = validate_records(records)
    envelope_max = max((d["value_mm"] for d in overall_dimensions if d.get("value_mm")), default=None)
    ambiguous: list[dict[str, Any]] = []
    seen_ambig: set[str] = set()

    def _add_ambig(page: int | None, orig: str, reason: str, raw_text: str | None = None):
        key = f"{page}:{orig.strip()}"
        if not orig.strip() or key in seen_ambig:
            return
        seen_ambig.add(key)
        ambiguous.append({
            "page": page,
            "original_text": orig.strip(),
            "raw_text": (raw_text or orig).strip(),
            "reason": reason,
        })

    for record in records:
        orig = record.get("original_text", "")
        cat = record.get("feature_category")
        page = record.get("page_number")
        if cat in {"tolerance", "thread", "iso_fit"} and (
            bool(re.search(r"(?:^|\s)[@Oo]\s*\d|(?:^|\s)0\d+(?:\.\d+)?", orig))
            or record.get("extraction_confidence", 1.0) < 0.75
        ):
            _add_ambig(page, orig, "OCR callout contains ambiguous symbol (@/O/leading-zero) or low OCR confidence — verify raw drawing region")
        if cat == "tolerance" and envelope_max and record.get("nominal_value"):
            nom = float(record["nominal_value"])
            if nom > envelope_max * 1.5:
                _add_ambig(page, orig, f"Dimension {nom:g} exceeds part envelope ({envelope_max:g} mm) — possible OCR corruption (raw preserved; verify on drawing)")
        if cat == "thread":
            tm = re.match(r"M(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)", orig, re.I)
            if tm:
                d_val, p_val = float(tm.group(1)), float(tm.group(2))
                if p_val >= d_val or p_val > 6.0:
                    _add_ambig(page, orig, f"Corrupted or non-standard thread pitch '{tm.group(2)}' for M{tm.group(1)} — verify against drawing")

    for cm in re.finditer(r"\b\d+\+\d+\s*(?:in|inch|inches|°)?\b", text, re.I):
        _add_ambig(_page_for_text(documents, cm.group(0)), cm.group(0), "Unclear callout (possible chamfer/angle OCR artifact) — cannot safely reconstruct without drawing")

    for fit in (extracted.get("cad_annotations") or {}).get("iso_fits", []):
        if fit.get("verification_required"):
            _add_ambig(None, fit.get("original_text", fit.get("fit_code", "")), fit.get("verification_note") or "ISO fit callout requires drawing verification")

    drawing_confirmed: list[dict[str, Any]] = []
    parsed_records: list[dict[str, Any]] = []
    ambig_texts = {a["original_text"] for a in ambiguous}
    for r in records:
        orig = (r.get("original_text") or "").strip()
        is_native_clean = (
            r.get("extraction_method") == "native"
            and r.get("extraction_confidence", 0.0) >= 0.9
            and orig not in ambig_texts
        )
        entry = {
            "category": r.get("feature_category"),
            "raw_text": orig,
            "normalised_value": r.get("normalised_value"),
            "nominal_value": r.get("nominal_value"),
            "tolerance_type": r.get("tolerance_type"),
            "page": r.get("page_number"),
            "method": r.get("extraction_method"),
            "confidence": r.get("extraction_confidence"),
        }
        parsed_records.append(entry)
        if is_native_clean:
            drawing_confirmed.append(entry)

    return {
        "folder_name": folder_name,
        "document_ids": [document.get("document_id") or document.get("name") for document in documents],
        "documents": [
            {"document_id": document.get("document_id") or document.get("name"), "name": document.get("name")}
            for document in documents
        ],
        "overall_dimensions": overall_dimensions,
        "dimensions": dimensions,
        "tolerances": [record for record in records if record.get("feature_category") == "tolerance"] or extracted.get("tolerances", []),
        "threads": threads or extracted.get("thread_specs", []),
        "material": materials or ([{"original_text": extracted["material"]}] if extracted.get("material") else []),
        "mechanical_properties": mechanical_properties,
        "standards": standards,
        "reference_weight": weights,
        "extraction_records": records,
        "evidence_levels": {
            "level_1_drawing_confirmed": drawing_confirmed,
            "level_2_parsed": parsed_records,
            "level_4_unresolved": ambiguous,
        },
        "cad_annotations": extracted.get("cad_annotations", {}),
        "cad_geometry": extracted.get("cad_geometry", {}),
        "missing_fields": missing,
        "ambiguous_fields": ambiguous,
        "conflicts": conflicts,
        "extraction_confidence": min(
            (record.get("extraction_confidence", 1.0) for record in records),
            default=1.0 if (dimensions or overall_dimensions or extracted.get("material")) else 0.0,
        ),
        "verification_status": (
            "NEEDS_REVIEW" if conflicts or ambiguous else
            ("EXTRACTED" if (records or dimensions or overall_dimensions or extracted.get("material")) else "MISSING")
        ),
    }


def _page_for_text(documents: list[dict[str, Any]], value: str) -> int | None:
    for document in documents:
        for page in document.get("pages", []):
            if value.casefold() in page.get("text", "").casefold():
                return page.get("page_number")
    return None
