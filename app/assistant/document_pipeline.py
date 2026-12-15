"""Page-aware engineering document extraction with optional OCR."""
from __future__ import annotations

import io
import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from langsmith_monitor import trace_stage


@dataclass
class EngineeringRecord:
    document_id: str
    page_number: int
    section: str | None
    feature_name: str | None
    feature_category: str
    original_text: str
    normalised_value: str | None
    nominal_value: float | None
    upper_deviation: float | None
    lower_deviation: float | None
    maximum_limit: float | None
    minimum_limit: float | None
    unit: str | None
    tolerance_type: str | None
    applicable_standard: str | None
    datum_reference: str | None
    bounding_box: dict[str, float] | None
    extraction_method: str
    extraction_confidence: float
    verification_status: str
    source_reference: str


@dataclass
class PageResult:
    page_number: int
    text: str
    document_type: str
    extraction_method: str
    extraction_confidence: float
    ocr_status: str
    tables: list[dict[str, Any]]
    warnings: list[str]


def _configure_tesseract(pytesseract: Any) -> str | None:
    candidates = [
        os.getenv("TESSERACT_CMD", ""),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        shutil.which("tesseract") or "",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return candidate
    return None


def ocr_executable() -> str | None:
    try:
        import pytesseract
    except ImportError:
        return None
    return _configure_tesseract(pytesseract)


def _clean(text: str) -> str:
    return re.sub(r"[ \t]+\n", "\n", re.sub(r"[ \t]+", " ", text or "")).strip()


def _ocr_image_bytes(image_bytes: bytes) -> tuple[str, float, str, list[str]]:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return "", 0.0, "unavailable", ["OCR requires optional pytesseract and Pillow packages."]
    try:
        if not _configure_tesseract(pytesseract):
            return "", 0.0, "unavailable", ["Tesseract executable is not installed or not configured."]
        image = Image.open(io.BytesIO(image_bytes))
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        words = [word for word in data.get("text", []) if word and word.strip()]
        confidences = [
            float(value) for value in data.get("conf", [])
            if str(value).strip() not in {"", "-1"}
        ]
        confidence = round(sum(confidences) / len(confidences) / 100, 4) if confidences else 0.0
        return " ".join(words).strip(), confidence, "completed", []
    except Exception as exc:
        return "", 0.0, "failed", [f"OCR failed: {exc}"]


CAD_FONT_GLYPHS = {
    "j": "⌖", "b": "⟂", "f": "∥", "c": "⏥", "g": "⌭", "r": "◎",
    "h": "↗", "t": "⌰", "a": "∠", "k": "⌒", "d": "⌓", "e": "○",
    "n": "Ø", "m": "Ⓜ", "l": "Ⓛ", "s": "Ⓢ",
}
_CAD_FONT_RE = re.compile(r"(gdt|amgdt|y14\.5|swgdt|isocp|symbol|aigdt)", re.I)

_VISION_PROMPT = (
    "You are reading an engineering CAD drawing page. Extract ONLY what is visibly printed on this page. "
    "Return ONE JSON object with keys: "
    '{"part_name":"","drawing_number":"","units":"mm|in","projection":"First Angle|Third Angle|",'
    '"overall_envelope":"","summary_text":"verbatim transcription of title block, views, notes, dimensions, tolerances",'
    '"gdt_frames":[{"symbol":"","tolerance":"","datums":"","feature":""}],'
    '"dimensions":[{"text":"","value_mm":0}],'
    '"tolerances":[""],"iso_fits":[""],"threads":[""],"chamfers_radii":[""],'
    '"material":"","yield_strength":"","general_tolerance_standard":"","reference_weight":""}. '
    "Use Unicode GD&T symbols (⌖, ⟂, ∥, ⏥, ⌭, ◎, ↗, ⌰, Ø) where visible. "
    "For cylindrical parts give overall_envelope as e.g. 'Ø65 x 135 mm'."
)


def _extract_pdf_page_text(page: Any) -> str:
    """Extract PDF page text while translating CAD GD&T symbol font spans into Unicode."""
    try:
        info = page.get_text("dict")
    except Exception:
        return _clean(page.get_text("text"))
    lines_out: list[str] = []
    for block in info.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            chunks: list[str] = []
            for span in line.get("spans", []):
                txt = span.get("text", "")
                font = span.get("font", "")
                if txt and _CAD_FONT_RE.search(font):
                    txt = "".join(CAD_FONT_GLYPHS.get(ch, ch) for ch in txt)
                chunks.append(txt)
            joined = "".join(chunks).strip()
            if joined:
                lines_out.append(joined)
    return _clean("\n".join(lines_out)) if lines_out else _clean(page.get_text("text"))


def _vision_cad_page(image_bytes: bytes, mime_type: str = "image/png") -> tuple[str, float, str, list[str]]:
    from . import llm
    if not llm.enabled():
        return "", 0.0, "unavailable", []
    try:
        data, _model = llm.complete_vision_json_sync(image_bytes, _VISION_PROMPT, mime_type=mime_type)
        parts: list[str] = []
        if data.get("part_name") or data.get("drawing_number"):
            parts.append(f"Part: {data.get('part_name', '')} | DWG NO: {data.get('drawing_number', '')}".strip(" |"))
        if data.get("projection"):
            parts.append(f"Projection: {data['projection']}")
        if data.get("overall_envelope"):
            parts.append(f"Overall size: {data['overall_envelope']}")
        if data.get("general_tolerance_standard"):
            parts.append(f"General tolerances: {data['general_tolerance_standard']}")
        if data.get("summary_text"):
            parts.append(str(data["summary_text"]))
        for d in data.get("dimensions") or []:
            if isinstance(d, dict) and d.get("text"):
                parts.append(str(d["text"]))
        for t in data.get("tolerances") or []:
            if t:
                parts.append(str(t))
        for frame in data.get("gdt_frames") or []:
            sym = frame.get("symbol", "")
            tol = frame.get("tolerance", "")
            dat = frame.get("datums", "")
            feat = frame.get("feature", "")
            if sym or tol:
                parts.append(f"[{sym} {tol} {dat}] {feat}".strip())
        for fit in data.get("iso_fits") or []:
            if fit:
                parts.append(str(fit))
        for th in data.get("threads") or []:
            if th:
                parts.append(str(th))
        for cr in data.get("chamfers_radii") or []:
            if cr:
                parts.append(str(cr))
        if data.get("material"):
            parts.append(f"Material: {data['material']}")
        if data.get("yield_strength"):
            parts.append(f"Minimum Yield Strength = {data['yield_strength']}")
        if data.get("reference_weight"):
            parts.append(f"Weight: {data['reference_weight']}")
        text = _clean("\n".join(parts))
        return text, (0.85 if text else 0.0), ("completed" if text else "failed"), []
    except Exception as exc:
        return "", 0.0, "failed", [f"Vision CAD inspection failed: {exc}"]


def _ocr_page(page: Any) -> tuple[str, float, str, list[str]]:
    try:
        pixmap = page.get_pixmap(dpi=300, alpha=False)
        return _ocr_image_bytes(pixmap.tobytes("png"))
    except Exception as exc:
        return "", 0.0, "failed", [f"OCR failed: {exc}"]


def _tables(text: str) -> list[dict[str, Any]]:
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    matched_lines = []
    table_rows = []
    for row in rows:
        cells = [cell.strip() for cell in re.split(r"\s{2,}|\t|\|", row) if cell.strip()]
        if len(cells) >= 2:
            matched_lines.append(row)
            table_rows.append(cells)
    if len(table_rows) < 2:
        return []
    return [{"headers": table_rows[0], "rows": table_rows[1:], "original_text": "\n".join(matched_lines)}]


def _record(document_id: str, page_number: int, text: str, method: str, confidence: float) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    patterns = [
        ("tolerance", r"(?P<nominal>\d+(?:\.\d+)?)\s*(?:(?P<unit>mm|in)\s*)?(?:±|\+/-|\+\/-)\s*(?P<tol>\d+(?:\.\d+)?)\s*(?P<tol_unit>mm|in)?"),
        ("tolerance", r"(?P<nominal>\d+(?:\.\d+)?)\s*(?:(?P<unit>mm|in)\s*)?(?P<upper>\+\d+(?:\.\d+)?)\s*/\s*(?P<lower>(?:0|-\d+(?:\.\d+)?))"),
        ("tolerance", r"(?P<prefix>[Ø⌀@Oo])?\s*(?P<nominal>\d+(?:\.\d+)?)\s*(?:\(\s*(?P<upper>[+\-]?\d+(?:\.\d+)?)\s*/\s*(?P<lower>[+\-]?\d+(?:\.\d+)?)\s*\)|(?P<plus>[+\-]\s*\d+\.\d+)\s*(?P<plus_unit>mm|in))\s*(?P<unit>mm|in)?"),
        ("thread", r"\b(?P<thread>M\d+(?:\s*[xX×]\s*\d+(?:\.\d+)?)?(?:\s*-\s*[46][gGhH])?)\b"),
        ("iso_fit", r"(?P<fit_nom>[Ø⌀@Oo]?\s*(?<![./])\d+(?:\.\d+)?)\s*(?:\([^)]*?\b(?P<fit_code_in>(?:H[6-9]|H1[01]|[ghf][6-9]|[kmnps]6))\b[^)]*\)|(?:\([^)]+\)\s*|\s*[+\-]\d+(?:\.\d+)?\s*/\s*(?:0|[+\-]?\d+(?:\.\d+)?)\s*)?(?:\(\s*)?\b(?P<fit_code>(?:H[6-9]|H1[01]|[ghf][6-9]|[kmnps]6))\b(?:\s*\))?)"),
        ("gdt", r"(?P<gdt_sym>[⌖⟂∥⏥⌭○⌒⌓↗⌰∠◎])\s*(?P<gdt_tol>[Ø⌀]?\s*\d+(?:\.\d+)?)(?:\s*(?P<gdt_datum>(?:\|?[A-Z]\b)+))?"),
        ("gdt", r"\b(?P<gdt_word>(?:True\s+Position|Perpendicularity|Parallelism|Flatness|Cylindricity|Concentricity|Coaxial(?:ity)?|Total\s+Runout|Runout))\b(?:\s*(?P<gdt_wtol>\d+(?:\.\d+)?))?"),
        ("standard", r"\b(?P<standard>(?:ISO\s+(?:2768|286|1101)(?:-[mMkKcCfF])?|ASME\s+Y14\.5|IS\s+2062|DIN\s+\d+))\b"),
        ("surface_finish", r"\b(?P<roughness>Ra\s*\d+(?:\.\d+)?(?:\s*(?:µm|um))?)\b"),
        ("material", r"\b(?P<material>(?:Carbon\s+Steel\s+ASTM\s+\w+(?:\s+or\s+Equivalent)?|Mild\s+Steel(?:\s+IS\s*\d+)?|Stainless\s+Steel\s*(?:304|316L?|316)?|Alumin(?:i)?um\s*(?:6061(?:-T6)?|7075(?:-T6)?)|ASTM\s+A?\d+|AISI\s+\d+|EN\s*(?:8|19|24|31)))\b"),
        ("reference_weight", r"\b(?:Reference\s+Part\s+)?Weight(?:\s*\(\s*Reference\s*\))?\s*:?\s*(?P<weight>\d+(?:\.\d+)?)\s*(?P<weight_unit>kg|g)\b"),
    ]
    seen: set[tuple[str, str, int]] = set()
    for category, pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            original = match.group(0).strip()
            dedup_key = (category, original.casefold(), page_number)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            groups = match.groupdict()
            nominal = float(groups["nominal"]) if groups.get("nominal") else None
            plus_val = float(groups["plus"].replace(" ", "")) if groups.get("plus") else None
            tolerance = float(groups["tol"]) if groups.get("tol") else (
                plus_val if plus_val is not None and plus_val >= 0 else None
            )
            upper = float(groups["upper"]) if groups.get("upper") else (
                tolerance if tolerance is not None else (0.0 if plus_val is not None and plus_val < 0 else None)
            )
            lower = (
                0.0 if (plus_val is not None and plus_val >= 0)
                else (
                    plus_val if (plus_val is not None and plus_val < 0)
                    else (-tolerance if tolerance is not None else (float(groups["lower"]) if groups.get("lower") else None))
                )
            )
            if groups.get("material") or groups.get("thread") or groups.get("standard") or groups.get("roughness") or groups.get("fit_code") or groups.get("fit_code_in") or groups.get("gdt_sym") or groups.get("gdt_word"):
                category = "thread" if groups.get("thread") else (
                    "standard" if groups.get("standard") else (
                        "surface_finish" if groups.get("roughness") else (
                            "iso_fit" if (groups.get("fit_code") or groups.get("fit_code_in")) else (
                                "gdt" if (groups.get("gdt_sym") or groups.get("gdt_word")) else "material"
                            )
                        )
                    )
                )
            elif groups.get("weight"):
                category = "reference_weight"
            if groups.get("lower") and groups["lower"].startswith("+"):
                lower = float(groups["lower"])
            normalised = groups["weight"] if groups.get("weight") else original
            datum_ref = (groups.get("gdt_datum") or "").strip() or None
            records.append(asdict(EngineeringRecord(
                document_id=document_id,
                page_number=page_number,
                section=None,
                feature_name=None,
                feature_category=category,
                original_text=original,
                normalised_value=normalised,
                nominal_value=nominal,
                upper_deviation=upper,
                lower_deviation=lower,
                maximum_limit=round(nominal + upper, 5) if nominal is not None and upper is not None else None,
                minimum_limit=round(nominal + lower, 5) if nominal is not None and lower is not None else None,
                unit=groups.get("unit") or groups.get("tol_unit") or groups.get("plus_unit") or groups.get("weight_unit"),
                tolerance_type=(
                    "bilateral"
                    if tolerance is not None and not groups.get("plus")
                    else ("unilateral" if upper is not None or lower is not None else None)
                ),
                applicable_standard=groups.get("standard"),
                datum_reference=datum_ref,
                bounding_box=None,
                extraction_method=method,
                extraction_confidence=confidence,
                verification_status="EXTRACTED" if confidence >= 0.8 else "NEEDS_REVIEW",
                source_reference=f"{document_id}:page:{page_number}",
            )))
    return records


@trace_stage("document_extraction", tags=["ocr", "drawing-extraction"])
def extract_bytes(document_id: str, filename: str, content: bytes) -> dict[str, Any]:
    suffix = Path(filename).suffix.casefold()
    if suffix in {".png", ".jpg", ".jpeg"}:
        return _extract_image(document_id, filename, content)
    if suffix != ".pdf":
        text = content.decode("utf-8", errors="replace")
        page = PageResult(1, text, "text", "native", 1.0, "not_required", _tables(text), [])
        return _result(document_id, filename, [page])
    pages: list[PageResult] = []
    try:
        import pymupdf as fitz
        with fitz.open(stream=content, filetype="pdf") as pdf:
            for index, page in enumerate(pdf, 1):
                text = _extract_pdf_page_text(page)
                is_vector_cad = False
                try:
                    is_vector_cad = len(page.get_drawings()) > 40
                except Exception:
                    is_vector_cad = False
                if len(text) >= 12:
                    method = "native"
                    conf = 1.0
                    ocr_stat = "not_required"
                    warns: list[str] = []
                    if is_vector_cad:
                        from . import llm
                        if llm.enabled():
                            pix = page.get_pixmap(dpi=200, alpha=False)
                            v_text, v_conf, v_stat, v_warn = _vision_cad_page(pix.tobytes("png"))
                            if v_text:
                                text = _clean(text + "\n" + v_text)
                                method = "native+vision_llm"
                                conf = min(1.0, v_conf)
                                ocr_stat = v_stat
                            warns.extend(v_warn)
                    pages.append(PageResult(index, text, "searchable_pdf", method, conf, ocr_stat, _tables(text), warns))
                    continue
                ocr_text, confidence, status, warnings = _ocr_page(page)
                if not ocr_text:
                    from . import llm
                    if llm.enabled():
                        pix = page.get_pixmap(dpi=200, alpha=False)
                        v_text, v_conf, v_stat, v_warn = _vision_cad_page(pix.tobytes("png"))
                        if v_text:
                            pages.append(PageResult(index, v_text, "scanned_pdf", "vision_llm", v_conf, v_stat, _tables(v_text), v_warn))
                            continue
                        warnings.extend(v_warn)
                if ocr_text:
                    pages.append(PageResult(index, ocr_text, "scanned_pdf", "ocr", confidence, status, _tables(ocr_text), warnings))
                else:
                    pages.append(PageResult(index, text, "scanned_pdf", "none", 0.0, status, [], warnings or ["No usable text was extracted."]))
    except ImportError:
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(content))
            for index, page in enumerate(reader.pages, 1):
                text = _clean(page.extract_text() or "")
                if len(text) >= 12:
                    pages.append(PageResult(index, text, "searchable_pdf", "native", 1.0, "not_required", _tables(text), []))
                else:
                    pages.append(PageResult(index, text, "scanned_pdf", "none", 0.0, "unavailable", [], ["Scanned PDF page requires PyMuPDF and Tesseract OCR."]))
        except ImportError as exc:
            raise RuntimeError("PDF page inspection requires PyMuPDF (fitz) or pypdf.") from exc
    if not pages:
        pages.append(PageResult(1, "", "pdf", "none", 0.0, "failed", [], ["PDF contains no pages."]))
    return _result(document_id, filename, pages)


def _extract_image(document_id: str, filename: str, content: bytes) -> dict[str, Any]:
    text, confidence, status, warnings = _ocr_image_bytes(content)
    method = "ocr" if text else "none"
    if not text:
        from . import llm
        if llm.enabled():
            ext = Path(filename).suffix.casefold()
            mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else "image/png"
            v_text, v_conf, v_stat, v_warn = _vision_cad_page(content, mime_type=mime)
            if v_text:
                text, confidence, status, method = v_text, v_conf, v_stat, "vision_llm"
            warnings.extend(v_warn)
    page = PageResult(
        1,
        text,
        "image",
        method,
        confidence if text else 0.0,
        status,
        _tables(text),
        warnings,
    )
    return _result(document_id, filename, [page])


def _result(document_id: str, filename: str, pages: list[PageResult]) -> dict[str, Any]:
    records = []
    for page in pages:
        records.extend(_record(document_id, page.page_number, page.text, page.extraction_method, page.extraction_confidence))
    text = "\n\n".join(f"[Page {page.page_number}]\n{page.text}" for page in pages if page.text).strip()
    return {
        "document_id": document_id,
        "name": filename,
        "text": text,
        "document_type": "mixed" if len({page.document_type for page in pages}) > 1 else pages[0].document_type,
        "pages": [asdict(page) for page in pages],
        "engineering_records": records,
        "ingestion_status": (
            "ready"
            if pages
            and all(page.text and page.extraction_method != "none" for page in pages)
            and all(page.ocr_status not in {"failed", "unavailable"} for page in pages)
            else "requires_review"
        ),
    }


def validate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    conflicts = []
    tolerance_values: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = {}
    for record in records:
        minimum, maximum = record.get("minimum_limit"), record.get("maximum_limit")
        if minimum is not None and maximum is not None and minimum > maximum:
            conflicts.append({"record": record, "issue": "minimum_limit exceeds maximum_limit"})
        if record.get("feature_category") == "tolerance" and record.get("nominal_value") is not None:
            key = (record["nominal_value"], record.get("unit"), record.get("tolerance_type"))
            tolerance_values.setdefault(key, []).append(record)
    for key, values in tolerance_values.items():
        deviations = {
            (value.get("upper_deviation"), value.get("lower_deviation"))
            for value in values
        }
        if len(deviations) > 1:
            conflicts.append({
                "records": values,
                "issue": f"Conflicting tolerance values for nominal {key[0]} {key[1] or ''}".strip(),
            })
    return conflicts
