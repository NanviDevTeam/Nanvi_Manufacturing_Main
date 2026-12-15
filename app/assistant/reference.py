"""Read-only engineering reference documents used for supporting RAG reference knowledge."""
from functools import lru_cache
from pathlib import Path

from . import config


def _extract_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages).strip()
    except ImportError:
        try:
            import pymupdf
            with pymupdf.open(str(path)) as doc:
                return "\n".join(page.get_text("text") or "" for page in doc).strip()
        except ImportError as e:
            raise RuntimeError("Reference PDF support requires pypdf or pymupdf") from e


@lru_cache(maxsize=1)
def documents():
    ref_dir = config.REFERENCE_PACK_DIR
    if not ref_dir.exists():
        alt = config.ROOT.parent / "nanvi_llm_orct (2)" / "nanvi_llm_orct" / "backend" / "data" / "engineering_drawing_intelligence_reference_pack"
        if alt.exists():
            ref_dir = alt
        else:
            return []

    out = []
    for path in sorted(ref_dir.glob("*.pdf")):
        text = _extract_pdf_text(path)
        if text:
            out.append({"name": path.name, "text": text})
    return out
