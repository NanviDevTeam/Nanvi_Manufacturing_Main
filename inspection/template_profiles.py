"""Reusable, zero-cost per-company drawing layout profiles (JSON, normalized [0..1] coords).

Lets users teach the app ANY company's unfamiliar drawing template once (drag Title Block,
Revision Table, Notes Block, or Legend + confirm units / general tolerance / balloon mode),
then reuse that JSON profile across all future drawings from the same company — with zero
code changes per customer.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from pathlib import Path
from typing import Any

REGION_KEYS: tuple[str, ...] = ("title_block", "revision_table", "notes_area", "legend")
_DEFAULT_STORE = Path(__file__).resolve().parent.parent / "data" / "layout_profiles.json"


def _slug_id(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower()).strip("_")[:32]
    return f"{base or 'profile'}_{uuid.uuid4().hex[:6]}"


def _norm_bbox(bbox: list[float] | tuple[float, ...] | None, img_w: float, img_h: float) -> list[float] | None:
    if not bbox or len(bbox) < 4 or img_w <= 0 or img_h <= 0:
        return None
    x, y, w, h = [float(v) for v in bbox[:4]]
    if w <= 1 or h <= 1:
        return None
    nx = max(0.0, min(1.0, x / img_w))
    ny = max(0.0, min(1.0, y / img_h))
    nw = max(0.005, min(1.0 - nx, w / img_w))
    nh = max(0.005, min(1.0 - ny, h / img_h))
    return [round(nx, 5), round(ny, 5), round(nw, 5), round(nh, 5)]


def _denorm_bbox(nb: list[float] | tuple[float, ...] | None, img_w: float, img_h: float) -> list[int] | None:
    if not nb or len(nb) < 4 or img_w <= 0 or img_h <= 0:
        return None
    nx, ny, nw, nh = [float(v) for v in nb[:4]]
    x = int(round(max(0.0, min(1.0, nx)) * img_w))
    y = int(round(max(0.0, min(1.0, ny)) * img_h))
    w = max(8, int(round(max(0.005, min(1.0, nw)) * img_w)))
    h = max(8, int(round(max(0.005, min(1.0, nh)) * img_h)))
    w = min(w, max(1, int(round(img_w)) - x))
    h = min(h, max(1, int(round(img_h)) - y))
    return [x, y, w, h]


def _load_all(store_path: Path | None = None) -> list[dict[str, Any]]:
    p = store_path or _DEFAULT_STORE
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return list(data) if isinstance(data, list) else []
    except Exception:
        return []


def _save_all(profiles: list[dict[str, Any]], store_path: Path | None = None) -> None:
    p = store_path or _DEFAULT_STORE
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def list_profiles(store_path: Path | None = None) -> list[dict[str, Any]]:
    return _load_all(store_path)


def get_profile(profile_id: str, store_path: Path | None = None) -> dict[str, Any] | None:
    for pr in _load_all(store_path):
        if pr.get("id") == profile_id:
            return pr
    return None


def save_profile_from_layout(
    name: str,
    layout: dict[str, Any] | None,
    *,
    img_size: tuple[float, float],
    settings: dict[str, Any] | None = None,
    notes: str = "",
    profile_id: str | None = None,
    store_path: Path | None = None,
) -> dict[str, Any]:
    """Create or update a normalized JSON company layout profile from a project's current layout."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Profile name is required")
    iw, ih = float(img_size[0] or 0), float(img_size[1] or 0)
    ly = layout or {}
    tb_meta = (ly.get("title_block") or {}).get("metadata") or {}
    regions: dict[str, list[float]] = {}
    for rk in REGION_KEYS:
        obj = ly.get(rk)
        bb = obj.get("bbox") if isinstance(obj, dict) else None
        nb = _norm_bbox(bb, iw, ih)
        if nb is not None:
            regions[rk] = nb

    cfg = settings or {}
    record: dict[str, Any] = {
        "id": profile_id or _slug_id(clean_name),
        "name": clean_name,
        "notes": str(notes or "").strip(),
        "regions": regions,
        "units": str(tb_meta.get("units") or "").strip().lower() or None,
        "general_tolerance_text": str(tb_meta.get("general_tolerance_text") or "").strip() or None,
        "balloon_mode": str(cfg.get("balloon_mode") or "preserve_existing"),
        "numbering_order": str(cfg.get("numbering_order") or "reading"),
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    profiles = _load_all(store_path)
    replaced = False
    for idx, existing in enumerate(profiles):
        if existing.get("id") == record["id"] or existing.get("name", "").strip().lower() == clean_name.lower():
            record["id"] = existing["id"]
            profiles[idx] = record
            replaced = True
            break
    if not replaced:
        profiles.append(record)
    _save_all(profiles, store_path)
    return record


def delete_profile(profile_id: str, store_path: Path | None = None) -> bool:
    profiles = _load_all(store_path)
    kept = [p for p in profiles if p.get("id") != profile_id]
    if len(kept) == len(profiles):
        return False
    _save_all(kept, store_path)
    return True


def apply_profile_to_layout(
    layout: dict[str, Any] | None,
    profile: dict[str, Any],
    *,
    img_size: tuple[float, float],
) -> dict[str, Any]:
    """Return a copy of ``layout`` with normalized profile regions, units, and general tolerance applied."""
    import copy

    out = copy.deepcopy(layout or {})
    iw, ih = float(img_size[0] or 0), float(img_size[1] or 0)
    labels = {
        "title_block": "TITLE BLOCK",
        "revision_table": "REVISION / APPROVAL TABLE",
        "notes_area": "NOTES BLOCK",
        "legend": "CHARACTERISTIC LEGEND",
    }
    for rk, norm_bb in (profile.get("regions") or {}).items():
        if rk not in REGION_KEYS:
            continue
        px_bb = _denorm_bbox(norm_bb, iw, ih)
        if px_bb is None:
            continue
        node = dict(out.get(rk) or {})
        node["bbox"] = px_bb
        node["label"] = node.get("label") or labels[rk]
        node["source"] = f"profile:{profile.get('name', profile.get('id', 'custom'))}"
        out[rk] = node

    if profile.get("units") or profile.get("general_tolerance_text"):
        tb = dict(out.get("title_block") or {})
        meta = dict(tb.get("metadata") or {})
        if profile.get("units"):
            meta["units"] = str(profile["units"])
        if profile.get("general_tolerance_text"):
            from inspection.parser import parse_general_tolerance

            meta["general_tolerance_text"] = str(profile["general_tolerance_text"])
            pgt = parse_general_tolerance(meta["general_tolerance_text"])
            if pgt is not None and (pgt.iso_class or pgt.place_tolerances or pgt.angular_tolerance is not None):
                meta["general_tolerance"] = pgt.to_dict()
                meta["general_tolerance_status"] = "applied"
        tb["metadata"] = meta
        out["title_block"] = tb
    out["applied_profile"] = {"id": profile.get("id"), "name": profile.get("name")}
    return out
