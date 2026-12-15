"""Folder/project documents are the primary knowledge source; reference PDFs are supplemental RAG."""
import re
from . import reference

STOP_WORDS = {
    "what", "is", "the", "of", "for", "in", "on", "to", "a", "an", "and", "or",
    "how", "can", "be", "this", "that", "show", "me", "give", "tell", "about",
    "are", "with", "from", "by", "as", "at", "it", "its", "do", "does", "please",
}


def full_text(docs):
    return "\n".join(d.get("text", "") for d in docs)


def _tok(s):
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def _meaningful_tok(s):
    return _tok(s) - STOP_WORDS


def retrieve(docs, query, k=12, size=1200):
    q, scored = _tok(query), []
    q_meaningful = _meaningful_tok(query) or q
    for d in docs:
        t = d.get("text", "")
        for i in range(0, max(len(t), 1), size - 200):
            c = t[i:i + size]
            if c.strip():
                ctok = _tok(c)
                score = len(q_meaningful & ctok) * 2 + len(q & ctok)
                scored.append((score, -i, d["name"], c))
    scored.sort(reverse=True)
    return scored[:k]


def context_block(docs, query, budget=12000, reference_docs=()):
    out = []
    # Always preserve folder documents up to 75% of budget (or full budget if no reference_docs)
    doc_budget = int(budget * 0.75) if reference_docs else budget
    used_doc = 0
    for _, _, name, c in retrieve(list(docs), query, k=16):
        if used_doc + len(c) > doc_budget:
            break
        out.append(f'<document name="{name}">\n{c}\n</document>')
        used_doc += len(c)
    if reference_docs:
        ref_budget = max(2500, budget - used_doc)
        used_ref = 0
        for _, _, name, c in retrieve(list(reference_docs), query, k=6):
            if used_ref + len(c) > ref_budget:
                break
            out.append(f'<reference_document name="{name}">\n{c}\n</reference_document>')
            used_ref += len(c)
    return "\n".join(out)


def reference_context(query, budget=12000):
    return reference.documents()


def search_reference_pack(query: str, k: int = 4, size: int = 750) -> list[dict]:
    """Retrieve matching chunks from the 11 engineering reference pack PDFs with source & status."""
    ref_docs = reference.documents()
    if not ref_docs:
        return []
    q_tokens = _meaningful_tok(query)
    if not q_tokens:
        return []
    hits = []
    for score, neg_offset, name, chunk in retrieve(ref_docs, query, k=k * 2, size=size):
        overlap = q_tokens & _tok(chunk)
        if not overlap or score <= 0:
            continue
        hits.append({
            "source_document": name,
            "score": score,
            "matched_terms": sorted(overlap),
            "excerpt": chunk.strip(),
            "source_status": "PUBLISHED",
            "verification_status": "VERIFIED",
        })
        if len(hits) >= k:
            break
    return hits
