"""Convert uploaded document payloads into text for the agent pipeline."""
import base64
from pathlib import Path

from .document_pipeline import extract_bytes, _record


def materialize(doc):
    name = doc.get("name") or "document.txt"
    doc_id = doc.get("document_id") or name
    encoded = doc.get("content_base64", "")
    if not encoded:
        text = doc.get("text", "")
        pages = doc.get("pages", [])
        records = doc.get("engineering_records", [])
        if text and not records and not pages:
            records = _record(doc_id, 1, text, "native", 1.0)
        return {
            "name": name,
            "text": text,
            "document_id": doc_id,
            "pages": pages,
            "engineering_records": records,
        }
    try:
        content = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid base64 content for {name}") from e
    if Path(name).suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg"}:
        raise ValueError(f"Binary upload is only supported for PDF or image documents: {name}")
    try:
        result = extract_bytes(doc_id, name, content)
    except (RuntimeError, ValueError) as e:
        raise ValueError(f"Could not process document {name}: {e}") from e
    return result
