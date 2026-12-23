"""Stage 3 characteristic validator and debug overlay renderer.

Validates extracted/associated characteristics against engineering rules
(missing tolerance, nominal <= 0, min >= max, very tight tolerance <= 0.01,
GD&T missing required datum, duplicate balloon numbers, extreme size range
outliers), updates `confidence` & `needs_review`, and renders a visual debug
overlay displaying detected classes, leader/datum links, balloon numbers, and
validation warnings.
"""

from __future__ import annotations

import copy
import logging
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inspection.parser import check_dual_unit_match

logger = logging.getLogger(__name__)

_DIM_CLASSES: frozenset[str] = frozenset(
    {"linear_dim", "diameter_dim", "radius_dim", "angle_dim", "chamfer_dim"}
)
_SIZE_RANGE_CLASSES: frozenset[str] = frozenset(
    {"linear_dim", "diameter_dim", "radius_dim", "chamfer_dim"}
)
_DATUM_REQUIRED_GDT: frozenset[str] = frozenset(
    {
        "position",
        "perpendicularity",
        "parallelism",
        "angularity",
        "concentricity",
        "symmetry",
        "circular_runout",
        "total_runout",
        "runout",
    }
)

_FLAG_PENALTIES: dict[str, float] = {
    "tolerance_missing": 0.15,
    "non_positive_nominal": 0.40,
    "invalid_limits": 0.35,
    "very_tight": 0.05,
    "gdt_missing_datum": 0.25,
    "unrecognised_gdt_symbol": 0.30,
    "dual_unit_mismatch": 0.20,
    "possible_missed_callout": 0.25,
    "duplicate_balloon": 0.20,
    "missing_balloon_in_sequence": 0.10,
    "number_inferred_from_sequence": 0.10,
    "out_of_size_range": 0.35,
    "tolerance_exceeds_nominal": 0.35,
    "fcf_border_digit_suspect": 0.35,
    "angle_quote_confusion": 0.35,
    "unit_mismatch_with_drawing": 0.25,
    "view_label_hijack": 0.40,
    "rev_table_leakage": 0.40,
    "missing_balloon_tail": 0.20,
    "ocr_channel_conflict": 0.25,
    "timestamp_noise": 0.45,
    "needs_manual_position": 0.10,
}

# Badge colors by balloon_source: existing (green), auto (blue), added (purple), not_ballooned (grey), needs_review (red)
BALLOON_SOURCE_COLORS: dict[str, tuple[int, int, int]] = {
    "existing": (22, 163, 74),
    "auto": (37, 99, 235),
    "added": (147, 51, 234),
    "user": (147, 51, 234),
    "not_ballooned": (107, 114, 128),
}


def format_callout_overlay_label(item: dict[str, Any]) -> str:
    """Format an overlay callout label as '#<balloon> <parsed value>' without dropping tolerances or GD&T details."""
    cls = str(item.get("cls") or "").lower()
    p = item.get("parsed") or {}
    raw_txt = str(item.get("text") or "").strip().replace("\n", " ")

    bnums = item.get("balloon_numbers")
    if isinstance(bnums, list) and bnums:
        b_list = [str(x).strip() for x in bnums if x is not None and str(x).strip()]
    elif item.get("balloon_number") is not None and str(item.get("balloon_number")).strip():
        b_list = [str(item["balloon_number"]).strip()]
    else:
        b_list = []

    if p.get("is_reference") or p.get("kind") == "REFERENCE":
        b_prefix = "REF "
    elif b_list:
        b_prefix = "#" + ",#".join(b_list) + " "
    else:
        b_prefix = ""

    cls_badge = f"[{p['classification']}] " if p.get("classification") in ("KEY", "SC", "CC", "MINOR", "TOOLING") else ""

    if cls == "gdt_frame":
        char_name = str(p.get("characteristic") or p.get("symbol") or "gdt").replace("_", " ").strip()
        val = p.get("value") if p.get("value") is not None else p.get("gdt_tolerance")
        diam_prefix = "Ø" if (p.get("diameter_zone") or "Ø" in raw_txt or "⌀" in raw_txt) else ""
        val_str = f"{diam_prefix}{float(val):g}" if val is not None else raw_txt
        mods = p.get("modifiers") or []
        mod_str = (" " + " ".join(f"({m})" if not str(m).startswith("(") else str(m) for m in mods)) if mods else ""
        datums = [str(d).strip() for d in (p.get("datums") or []) if str(d).strip()]
        dat_str = (" | " + " | ".join(datums)) if datums else ""
        return f"{b_prefix}{cls_badge}{char_name} {val_str}{mod_str}{dat_str}".strip()

    if cls == "chamfer_dim":
        qty = int(p.get("qty") or 1)
        qty_str = f"{qty}x " if qty > 1 else ""
        c_len = p.get("chamfer_length") if p.get("chamfer_length") is not None else p.get("nominal")
        c_ang = p.get("chamfer_angle")
        if c_ang is None and "45" in raw_txt:
            c_ang = 45.0
        if c_len is not None and c_ang is not None and abs(float(c_len) - float(c_ang)) > 1e-6:
            body = f"{qty_str}chamfer {float(c_len):g} x {float(c_ang):g}°"
        elif c_ang is not None and (c_len is None or abs(float(c_len) - float(c_ang)) <= 1e-6):
            body = f"{qty_str}chamfer {float(c_ang):g}°"
        elif c_len is not None:
            body = f"{qty_str}chamfer {float(c_len):g}"
        else:
            body = f"chamfer {raw_txt}"
        return f"{b_prefix}{cls_badge}{body}".strip()

    if cls in ("linear_dim", "diameter_dim", "radius_dim", "angle_dim"):
        qty = int(p.get("qty") or 1)
        qty_str = f"{qty}x " if qty > 1 else ""
        sub_type = str(p.get("sub_type") or "").lower()
        p_type = str(p.get("type") or "").lower()
        unit_lbl = str(p.get("unit") or "")
        # Preserve thread designations, hardness, weld, standard DIN/ISO, sheet metal, and fit grades verbatim
        if p_type == "thread" and p.get("thread_designation"):
            dep = p.get("depth")
            dep_str = f" ↓{float(dep):g}" if dep is not None else (" THRU" if p.get("thru") else "")
            return f"{b_prefix}{cls_badge}{qty_str}{p['thread_designation']}{dep_str}".strip()
        if sub_type == "hardness":
            lo_h, hi_h = p.get("min"), p.get("max")
            if lo_h is not None and hi_h is not None and float(lo_h) < float(hi_h):
                return f"{b_prefix}{cls_badge}{float(lo_h):g}-{float(hi_h):g} {unit_lbl}".strip()
            return f"{b_prefix}{cls_badge}{float(p.get('nominal') or 0):g} {unit_lbl}".strip()
        if sub_type == "weld":
            pfx = str(p.get("prefix_tag") or "a")
            nom_w = p.get("nominal")
            return f"{b_prefix}{cls_badge}weld {pfx}{float(nom_w):g}".strip() if nom_w is not None else f"{b_prefix}{cls_badge}{raw_txt}".strip()
        if sub_type == "sheet_metal_bend":
            pfx = str(p.get("prefix_tag") or "BEND")
            ang = p.get("nominal")
            brad = p.get("bend_radius")
            rad_s = f" R{float(brad):g}" if brad is not None else ""
            return f"{b_prefix}{cls_badge}{pfx} {float(ang):g}°{rad_s}".strip() if ang is not None else f"{b_prefix}{cls_badge}{raw_txt}".strip()
        if sub_type in ("taper", "slope") and p.get("ratio"):
            return f"{b_prefix}{cls_badge}{sub_type.upper()} {p['ratio']}".strip()
        if sub_type == "morse_taper" and p.get("nominal") is not None:
            return f"{b_prefix}{cls_badge}MT{int(float(p['nominal']))}".strip()
        if sub_type in ("counterbore", "countersink", "spotface"):
            tag_lbl = "CBORE" if sub_type == "counterbore" else ("CSK" if sub_type == "countersink" else "SF")
            nom_cb = p.get("nominal")
            dep_cb = p.get("depth")
            ang_cb = p.get("chamfer_angle")
            body_cb = f"{tag_lbl} Ø{float(nom_cb):g}" if nom_cb is not None else raw_txt
            if ang_cb is not None:
                body_cb += f" x {float(ang_cb):g}°"
            if dep_cb is not None:
                body_cb += f" ↓{float(dep_cb):g}"
            return f"{b_prefix}{cls_badge}{qty_str}{body_cb}".strip()
        if sub_type in ("slot", "keyway", "groove", "undercut", "knurl", "case_depth"):
            tag_m = str(p.get("prefix_tag") or sub_type.upper().replace("_", " "))
            nom_m = p.get("nominal")
            dep_m = p.get("depth")
            extra_m = f" x {float(dep_m):g}" if dep_m is not None else ""
            if p.get("min") is not None and p.get("max") is not None and float(p["min"]) < float(p["max"]):
                return f"{b_prefix}{cls_badge}{qty_str}{tag_m} {float(p['min']):g}-{float(p['max']):g} {unit_lbl}".strip()
            return f"{b_prefix}{cls_badge}{qty_str}{tag_m} {float(nom_m):g}{extra_m}".strip() if nom_m is not None else f"{b_prefix}{cls_badge}{raw_txt}".strip()
        if sub_type == "generic_callout" and p.get("prefix_tag"):
            sym = f"{p['prefix_tag']} "
        elif sub_type == "spherical_diameter":
            sym = "SØ"
        elif sub_type == "spherical_radius":
            sym = "SR"
        elif sub_type == "controlled_radius":
            sym = "CR"
        elif sub_type == "square":
            sym = "□"
        elif sub_type == "arc_length":
            sym = "⌒"
        elif sub_type == "chord_length":
            sym = "CHORD "
        else:
            sym = "Ø" if cls == "diameter_dim" else ("R" if cls == "radius_dim" else "")
        deg = "°" if cls == "angle_dim" else ""
        nom = p.get("nominal")
        if nom is None:
            return f"{b_prefix}{cls_badge}{raw_txt}".strip()
        nom_f = float(nom)
        tp = p.get("tol_plus")
        tm = p.get("tol_minus")
        tol_str = ""
        range_str = ""
        if tp is not None or tm is not None:
            tp_f = float(tp or 0.0)
            tm_f = float(tm or 0.0)
            tm_mag = abs(tm_f)
            lo = float(p["min"]) if p.get("min") is not None else (nom_f - tm_mag)
            hi = float(p["max"]) if p.get("max") is not None else (nom_f + tp_f)
            if abs(tp_f - tm_mag) <= 1e-6 and tp_f > 0:
                tol_str = f" ±{tp_f:g}{deg}"
            else:
                tp_s = f"+{tp_f:g}" if tp_f >= 0 else f"{tp_f:g}"
                tm_s = f"-{tm_mag:g}" if tm_mag > 0 else "0"
                tol_str = f" {tp_s}/{tm_s}{deg}"
            if lo < hi:
                range_str = f" ({lo:g}-{hi:g})"
        fit_str = f" {p['fit_class']}" if p.get("fit_class") else ""
        af_str = " A/F" if sub_type == "across_flats" else ""
        dep = p.get("depth")
        dep_str = f" ↓{float(dep):g}" if dep is not None else ""
        return f"{b_prefix}{cls_badge}{qty_str}{sym}{nom_f:g}{deg}{fit_str}{af_str}{tol_str}{range_str}{dep_str}".strip()

    if cls == "surface_finish":
        param = str(p.get("parameter") or "Ra")
        val = p.get("value") if p.get("value") is not None else p.get("nominal")
        body = f"{param} {float(val):g}" if val is not None else raw_txt
        return f"{b_prefix}{cls_badge}{body}".strip()

    if cls == "datum_label":
        d_let = str(p.get("datum") or raw_txt).strip(" -|[]")
        return f"{b_prefix}Datum {d_let}".strip()

    if cls == "note":
        return f"{b_prefix}Note: {raw_txt[:34]}".strip()

    return f"{b_prefix}{cls_badge}{raw_txt[:34]}".strip()

# RGB color palette per canonical detection class
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "linear_dim": (16, 155, 85),
    "diameter_dim": (0, 145, 200),
    "radius_dim": (13, 148, 136),
    "angle_dim": (215, 130, 10),
    "chamfer_dim": (234, 88, 12),
    "gdt_frame": (139, 92, 246),
    "datum_label": (37, 99, 235),
    "balloon": (202, 138, 4),
    "surface_finish": (219, 39, 119),
    "note": (100, 116, 139),
}


def _to_mm(value: float, unit: str | None) -> float:
    return float(value) * 25.4 if str(unit or "").lower() in ("in", "inch", "inches") else float(value)


def _compute_size_bounds_mm(items: Sequence[dict[str, Any]]) -> dict[str, float] | None:
    """Compute robust drawing part size statistics (in mm) without hard-coding scale."""
    vals_mm: list[float] = []
    for it in items:
        if it.get("in_ignored_view") or it.get("cls") not in _SIZE_RANGE_CLASSES:
            continue
        p = it.get("parsed") or {}
        if p.get("is_reference") or p.get("kind") == "REFERENCE":
            continue
        nom = p.get("nominal")
        if nom is not None and float(nom) > 0.0:
            vals_mm.append(_to_mm(float(nom), p.get("unit")))

    if not vals_mm:
        return None

    sorted_v = sorted(vals_mm)
    med = float(statistics.median(sorted_v))
    # Trim single extreme top/bottom if >=4 dims so an outlier doesn't mask itself
    if len(sorted_v) >= 4:
        trimmed = sorted_v[1:-1]
    elif len(sorted_v) == 3:
        trimmed = sorted_v[:-1]
    else:
        trimmed = sorted_v
    ref_max = max(trimmed)
    ref_min = min(trimmed)
    return {
        "count": float(len(sorted_v)),
        "median_mm": med,
        "ref_min_mm": float(ref_min),
        "ref_max_mm": float(ref_max),
    }


def _check_very_tight(parsed: dict[str, Any], is_angle: bool) -> Optional[str]:
    """Return message if tolerance is +/-0.01 mm (or deg) or tighter."""
    unit = parsed.get("unit")
    scale = 1.0 if is_angle else (25.4 if str(unit or "").lower() in ("in", "inch", "inches") else 1.0)
    tp = parsed.get("tol_plus")
    tm = parsed.get("tol_minus")
    val = parsed.get("value")  # for GD&T frames

    if val is not None:
        v_mm = float(val) * scale
        if 0.0 < v_mm <= 0.01 + 1e-12:
            return f"GD&T tolerance is very tight ({val:g} <= 0.01)"
        return None

    pos_tols = [abs(float(t)) * scale for t in (tp, tm) if t is not None and abs(float(t)) > 0.0]
    if not pos_tols:
        return None
    # Note: unilateral +0.2/0 has pos_tols=[0.2], total_band=0.2 -> not flagged.
    # +/-0.01 has pos_tols=[0.01, 0.01] -> flagged; +0.01/0 has pos_tols=[0.01], total_band=0.01 -> flagged.
    if min(pos_tols) <= 0.01 + 1e-12:
        t_min = min(abs(float(t)) for t in (tp, tm) if t is not None and abs(float(t)) > 0.0)
        return f"Tolerance is very tight ({t_min:g} <= 0.01)"
    return None


def _balloon_base_int(bnum: Any) -> Optional[int]:
    """Extract leading base integer from a balloon label (e.g. 21, '21-1', '21.2', '3A', '#7', '(12)', '①')."""
    if bnum is None:
        return None
    from inspection.drawing_patterns import format_balloon_id

    norm_b = format_balloon_id(str(bnum).strip())
    src_s = str(norm_b) if norm_b is not None else str(bnum).strip()
    m = re.match(r"^(\d+)", src_s)
    if not m:
        return None
    val = int(m.group(1))
    return val if 1 <= val <= 999 else None


def validate_items(
    items_or_assoc: dict[str, Any] | Iterable[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    *,
    tight_threshold: float = 0.01,
    min_review_confidence: float = 0.65,
    completeness: dict[str, Any] | None = None,
    tokens: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate characteristics/annotations and populate confidence & needs_review.

    Checks:
      1. `tolerance_missing`: inspectable dimension has neither `tol_plus` nor `tol_minus`.
      2. `non_positive_nominal`: `nominal <= 0` (or GD&T `value <= 0` without MMC/LMC).
      3. `invalid_limits`: `min >= max`.
      4. `very_tight`: tolerance `<= 0.01` ("very tight").
      5. `gdt_missing_datum`: GD&T characteristic requiring datum has no datums.
      6. `duplicate_balloon`: multiple characteristics share the same `balloon_number`.
      7. `out_of_size_range`: dimension nominal wildly outside drawing's size range.
    """
    del tight_threshold  # Documented default threshold is fixed at 0.01 mm per engineering rule
    is_assoc_dict = isinstance(items_or_assoc, dict)
    raw_items: Sequence[dict[str, Any]] = (
        items_or_assoc.get("all_items") or items_or_assoc.get("characteristics") or []
        if is_assoc_dict
        else list(items_or_assoc)
    )
    items = [copy.deepcopy(dict(it)) for it in raw_items]

    # Duplicate balloon counts across distinct non-marker items (shared callout on a single item has balloon_numbers=[1, 2])
    inspectable_bnums: list[Any] = []
    for it in items:
        if it.get("cls") == "balloon" or it.get("in_ignored_view"):
            continue
        bnums = it.get("balloon_numbers")
        if isinstance(bnums, list) and bnums:
            for bn in dict.fromkeys(bnums):
                if bn is not None:
                    inspectable_bnums.append(bn)
        elif it.get("balloon_number") is not None:
            inspectable_bnums.append(it["balloon_number"])
    bnum_counts = Counter(inspectable_bnums)
    size_stats = _compute_size_bounds_mm(items)

    # Compute dynamic border zone grid (A-F / 1-6) once per sheet without guessing
    from inspection.sheet_zones import compute_zone_for_bbox, detect_zone_grid

    _sheet_sz = (layout or {}).get("sheet_size") or [0, 0]
    _sb = (layout or {}).get("sheet_border")
    zone_grid = detect_zone_grid(
        tokens or [],
        _sb,
        int(_sheet_sz[0] or 0) or (int(_sb[0] + _sb[2] + 60) if (_sb and len(_sb) >= 4) else 0),
        int(_sheet_sz[1] or 0) or (int(_sb[1] + _sb[3] + 60) if (_sb and len(_sb) >= 4) else 0),
    )
    _tb_meta_global = ((layout or {}).get("title_block") or {}).get("metadata") or {}
    _drawing_unit_global = str(_tb_meta_global.get("units") or "").strip().lower()
    _rev_box_global = ((layout or {}).get("revision_table") or {}).get("bbox")
    _view_label_rx = re.compile(r"^\s*(?:SECT[I1]ON|SEC\.?|DETAIL|KEY|MINOR\s+CHARACTERISTIC|TOOLING\s+CHARACTERISTIC)\b", re.I)
    _rev_leak_rx = re.compile(r"^\s*(?:[Cc]\s*\d\s+[A-HJ]\s*\d|WAS\s+[+\-0-9]|ECR[\-~]?\d+|RCCL[\-~]?\d+)", re.I)
    _timestamp_rx = re.compile(r"\b\d{1,2}:\d{2}:\d{2}\b|[+\-]\d{2}[':]\d{2}|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", re.I)

    # Check printed balloon sequence gaps AND truncated tails against numbered notes
    missing_balloons: list[int] = list(items_or_assoc.get("missing_balloons") or []) if is_assoc_dict else []
    existing_ints: set[int] = set()
    for it in items:
        if it.get("in_ignored_view"):
            continue
        bsrc = it.get("balloon_source")
        if it.get("cls") != "balloon" and bsrc not in ("existing", None):
            continue
        for bc in (it.get("balloon_numbers") or [it.get("balloon_number")]):
            b_int = _balloon_base_int(bc)
            if b_int is not None:
                existing_ints.add(b_int)
    if not missing_balloons and len(existing_ints) >= 2:
        max_ex = max(existing_ints)
        missing_balloons = [n for n in range(1, max_ex) if n not in existing_ints]
    # Detect missing tail balloons when printed notes list exceeds highest detected balloon
    missing_tail_balloons: list[int] = []
    if existing_ints:
        max_ex_b = max(existing_ints)
        expected_max = max_ex_b
        # Look for explicit "NOTE 22" / "DIM. 2 & 3" / "NOTES 21 & 22" references inside tokens & notes
        for t in (tokens or []):
            tx = str(t.get("text") or "")
            for m_ref in re.finditer(r"\b(?:NOTES?|DIM\.?)\s+(\d{1,2})(?:\s*(?:&|AND)\s*(\d{1,2}))?", tx, re.I):
                for g_i in (1, 2):
                    if m_ref.group(g_i):
                        v_ref = int(m_ref.group(g_i))
                        if max_ex_b < v_ref <= max_ex_b + 8:
                            expected_max = max(expected_max, v_ref)
        if expected_max > max_ex_b:
            missing_tail_balloons = [n for n in range(max_ex_b + 1, expected_max + 1) if n not in existing_ints]
    balloon_sequence_warnings = [f"balloon {n} missing?" for n in missing_balloons] + [
        f"balloon {n} missing (tail reference detected)?" for n in missing_tail_balloons
    ]

    # Map each missing balloon number N to the next existing characteristic > N so the table row surfaces the gap alert
    gap_warnings_by_bnum: dict[int, list[str]] = {}
    if missing_balloons:
        char_existing_ints = sorted(
            {
                b_int
                for it in items
                if it.get("cls") != "balloon"
                and not it.get("in_ignored_view")
                for b_int in [_balloon_base_int(it.get("balloon_number"))]
                if b_int is not None
            }
        )
        for mb in missing_balloons:
            target_b = next((cb for cb in char_existing_ints if cb > mb), char_existing_ints[-1] if char_existing_ints else None)
            if target_b is not None:
                gap_warnings_by_bnum.setdefault(target_b, []).append(f"balloon {mb} missing?")

    flag_summary: Counter[str] = Counter()

    for it in items:
        cls = it.get("cls", "")
        parsed = it.get("parsed") or {}
        flags: list[str] = list(it.get("validation_flags") or [])
        msgs: list[str] = list(it.get("validation_messages") or [])

        def _add_flag(code: str, msg: str) -> None:
            if code not in flags:
                flags.append(code)
            if msg not in msgs:
                msgs.append(msg)

        if it.get("in_ignored_view"):
            it["validation_flags"] = flags
            it["validation_messages"] = msgs
            continue

        # Attach exact zone + sheet number when not yet set
        if not it.get("zone") and zone_grid.get("detected"):
            z_val = compute_zone_for_bbox(it.get("bbox"), zone_grid)
            if z_val:
                it["zone"] = z_val
        if not it.get("sheet"):
            it["sheet"] = int(it.get("page") or 1)

        # Zero-guess guards against view-label hijacking & revision-table leakage
        raw_item_txt = str(it.get("original_value") or it.get("raw_text") or it.get("text") or "").strip()
        if cls != "balloon" and cls != "note":
            if _view_label_rx.match(raw_item_txt):
                _add_flag("view_label_hijack", f"Item text '{raw_item_txt[:32]}' looks like a view/legend label, not a measurable characteristic")
            if _timestamp_rx.search(raw_item_txt):
                _add_flag("timestamp_noise", f"Item '{raw_item_txt[:32]}' looks like a digital signature timestamp or email, not a drawing dimension")
            if _rev_leak_rx.match(raw_item_txt) or (
                _rev_box_global
                and isinstance(it.get("bbox"), (list, tuple))
                and len(it["bbox"]) >= 4
                and _pt_in_bbox(
                    float(it["bbox"][0]) + float(it["bbox"][2]) * 0.5,
                    float(it["bbox"][1]) + float(it["bbox"][3]) * 0.5,
                    _rev_box_global,
                    pad=2.0,
                )
            ):
                _add_flag("rev_table_leakage", f"Item '{raw_item_txt[:32]}' appears to originate inside the Revision History table")

        is_ref = bool(parsed.get("is_reference") or parsed.get("kind") == "REFERENCE")
        is_missed_cand = "possible_missed_callout" in flags or "possible missed callout" in str(parsed.get("note") or "").lower()

        if is_missed_cand:
            _add_flag("possible_missed_callout", "possible missed callout")
        elif cls in _DIM_CLASSES and not is_ref:
            # 1. Missing tolerance (report specific reason when ISO 2768 class letter was missing in title block)
            tp = parsed.get("tol_plus")
            tm = parsed.get("tol_minus")
            if tp is None and tm is None:
                tb_meta = ((layout or {}).get("title_block") or {}).get("metadata") or {}
                if tb_meta.get("general_tolerance_status") == "class_missing":
                    _add_flag("general_tolerance_class_not_found", "general tolerance class not found")
                else:
                    _add_flag("tolerance_missing", "Tolerance missing")

            # 2. Nominal <= 0
            nom = parsed.get("nominal")
            if nom is None or float(nom) <= 0.0:
                _add_flag("non_positive_nominal", f"Nominal <= 0 ({nom})")

            # 3. min >= max
            vmin = parsed.get("min")
            vmax = parsed.get("max")
            if vmin is not None and vmax is not None and float(vmin) >= float(vmax):
                _add_flag("invalid_limits", f"Invalid tolerance limits: min ({vmin}) >= max ({vmax})")

            # 3b. Hard plausibility check (e.g. tolerance band > nominal) — clear stale previous band messages first
            from inspection.ai_assist import check_hard_plausibility

            msgs = [m for m in msgs if not str(m).startswith("Plausibility failure: total tolerance band")]
            flags = [f for f in flags if f != "tolerance_exceeds_nominal"]
            for p_code, p_msg in check_hard_plausibility(parsed, cls):
                _add_flag(p_code, p_msg)

            # 4. Very tight tolerance (<= 0.01)
            tight_msg = _check_very_tight(parsed, is_angle=(cls == "angle_dim"))
            if tight_msg:
                _add_flag("very_tight", tight_msg)

            # 4a. Zero-guess unit/angle-confusion guards (catches '2X 7.0"' -> inches in a metric drawing!)
            # Do NOT flag explicit imperial fractional/feet-inches callouts (e.g. '3/4"', '2\'-6 1/2"').
            it_unit = str(parsed.get("unit") or "").strip().lower()
            is_explicit_imperial_frac = str(parsed.get("sub_type") or "").lower() in ("fractional_inch", "feet_inches")
            if cls == "linear_dim" and not is_explicit_imperial_frac and re.search(r'\d\s*["″]\s*$', raw_item_txt) and _drawing_unit_global == "mm":
                _add_flag(
                    "angle_quote_confusion",
                    f"Callout '{raw_item_txt}' ends with '\"' (possible OCR misread of '°' degree symbol inside mm drawing)",
                )
            elif (
                cls in ("linear_dim", "diameter_dim", "radius_dim")
                and _drawing_unit_global == "mm"
                and it_unit in ("in", "inch", "inches")
                and not parsed.get("alt_value")
                and not ("(" in raw_item_txt or "[" in raw_item_txt)
            ):
                _add_flag(
                    "unit_mismatch_with_drawing",
                    f"Unit '{it_unit}' disagrees with title-block primary unit 'mm' (no dual-unit brackets detected)",
                )

            # 7. Value wildly outside drawing size range
            if nom is not None and float(nom) > 0.0 and cls in _SIZE_RANGE_CLASSES:
                val_mm = _to_mm(float(nom), parsed.get("unit"))
                if val_mm > 50000.0:
                    _add_flag("out_of_size_range", f"Value {nom} ({val_mm:g} mm) wildly exceeds normal scale")
                elif size_stats is not None and size_stats["count"] >= 3:
                    upper_bound = max(
                        10.0 * size_stats["ref_max_mm"],
                        25.0 * size_stats["median_mm"],
                        250.0,
                    )
                    if val_mm > upper_bound:
                        _add_flag(
                            "out_of_size_range",
                            f"Value {nom} ({val_mm:g} mm) wildly outside drawing range (~{size_stats['ref_min_mm']:g}..{size_stats['ref_max_mm']:g} mm)",
                        )
                    elif (
                        cls != "chamfer_dim"
                        and size_stats["median_mm"] >= 10.0
                        and val_mm < min(0.05, 0.001 * size_stats["median_mm"])
                    ):
                        _add_flag(
                            "out_of_size_range",
                            f"Value {nom} ({val_mm:g} mm) suspiciously small for drawing scale",
                        )

        elif cls == "gdt_frame":
            # 2b. GD&T non-positive value (zero tolerance allowed only with MMC/LMC)
            g_val = parsed.get("value")
            mods = parsed.get("modifiers") or []
            if g_val is None or float(g_val) < 0.0 or (float(g_val) == 0.0 and not mods):
                _add_flag("non_positive_nominal", f"GD&T tolerance <= 0 ({g_val})")

            # 4b. Very tight GD&T value
            tight_msg = _check_very_tight(parsed, is_angle=False)
            if tight_msg:
                _add_flag("very_tight", tight_msg)

            # 5. GD&T missing required datum
            char_name = str(parsed.get("characteristic", "")).lower()
            if char_name in _DATUM_REQUIRED_GDT and not parsed.get("datums"):
                _add_flag("gdt_missing_datum", f"GD&T '{char_name}' missing required datum")

            # 5b. Unrecognised GD&T frame symbol
            g_note = str(parsed.get("note") or "").lower()
            if char_name == "unknown" or "symbol not recognised" in g_note:
                _add_flag("unrecognised_gdt_symbol", "GD&T symbol not recognised")

            # 5b2. Zero-guess FCF border-digit corruption guard (catches '10.131A' from '|0.13|A', NOT valid '0.011 B'!)
            if re.search(r"(?:^|[\s\u2300-\u23FF\u2190-\u21FF])[1Il|\]]0\.\d+1?[A-Za-z]?$", raw_item_txt) or re.search(
                r"\|0\.\d+1\||0\.\d{4,}[A-Z]\b", raw_item_txt.replace(" ", "")
            ):
                _add_flag(
                    "fcf_border_digit_suspect",
                    f"GD&T frame text '{raw_item_txt}' may include FCF divider border lines misread as '1' or ']' — verify crop manually",
                )
            elif g_val is not None and float(g_val) >= 5.0 and char_name in (
                "circular_runout",
                "total_runout",
                "runout",
                "flatness",
                "straightness",
                "circularity",
                "cylindricity",
                "perpendicularity",
                "parallelism",
            ):
                _add_flag(
                    "fcf_border_digit_suspect",
                    f"GD&T '{char_name}' tolerance {g_val:g} is unusually large (>= 5.0) — possible border/decimal misread",
                )

        # 5c. Dual-unit cross-check when alt_value is attached
        if cls in _DIM_CLASSES or cls == "gdt_frame":
            alt_val = parsed.get("alt_value")
            alt_unit = parsed.get("alt_unit")
            if alt_val is not None and alt_unit:
                pri_val = parsed.get("value") if cls == "gdt_frame" else parsed.get("nominal")
                pri_unit = str(parsed.get("unit") or "mm")
                pri_dec = int(parsed.get("decimals", 1 if cls == "gdt_frame" else 0))
                if pri_val is not None:
                    alt_str = f"{float(alt_val)}"
                    alt_dec = len(alt_str.split(".", 1)[1]) if "." in alt_str and alt_str.split(".", 1)[1] != "0" else 2
                    ok_dual, mismatch_msg = check_dual_unit_match(
                        float(pri_val),
                        pri_unit,
                        pri_dec,
                        float(alt_val),
                        str(alt_unit),
                        alt_dec,
                    )
                    if not ok_dual and mismatch_msg and "dual_unit_mismatch" not in flags:
                        _add_flag("dual_unit_mismatch", mismatch_msg)

        # 6. Duplicate balloon numbers across distinct characteristics
        bnums_item = it.get("balloon_numbers") if isinstance(it.get("balloon_numbers"), list) and it.get("balloon_numbers") else (
            [it.get("balloon_number")] if it.get("balloon_number") is not None else []
        )
        if cls != "balloon":
            for bnum in dict.fromkeys(bnums_item):
                if bnum is not None and bnum_counts.get(bnum, 0) > 1:
                    _add_flag("duplicate_balloon", f"Duplicate balloon number #{bnum}")
                    break
            for bnum in dict.fromkeys(bnums_item):
                b_int = _balloon_base_int(bnum)
                if b_int is not None and b_int in gap_warnings_by_bnum:
                    for gw_msg in gap_warnings_by_bnum[b_int]:
                        _add_flag("missing_balloon_in_sequence", gw_msg)

        is_nearest_fallback = it.get("association_method") in ("nearest", "nearest_neighbor")

        # Adjust confidence and needs_review
        base_conf = float(it.get("confidence", 0.85))
        penalty = sum(_FLAG_PENALTIES.get(f, 0.10) for f in flags)
        adj_conf = round(max(0.05, min(1.0, base_conf - penalty)), 4)

        it["validation_flags"] = flags
        it["validation_messages"] = msgs
        it["confidence"] = adj_conf
        it["needs_review"] = bool(it.get("needs_review")) or is_nearest_fallback or bool(flags) or (adj_conf < min_review_confidence)

        for f in flags:
            flag_summary[f] += 1

    review_count = sum(1 for it in items if it.get("needs_review") and it.get("cls") != "balloon")

    comp_info = copy.deepcopy(completeness) if completeness is not None else (
        copy.deepcopy(items_or_assoc.get("completeness")) if is_assoc_dict and items_or_assoc.get("completeness") else None
    )
    if comp_info is None and tokens is not None:
        from inspection.detect import compute_completeness_summary

        active_non_ignored = [it for it in items if not it.get("in_ignored_view")]
        ignored_only = [it for it in items if it.get("in_ignored_view")]
        comp_info = compute_completeness_summary(active_non_ignored, tokens, layout, ignored_items=ignored_only)

    overall_conf = compute_overall_confidence(items, completeness=comp_info, review_count=review_count, layout=layout)
    overall_conf_pct = int(round(100.0 * overall_conf))

    if is_assoc_dict:
        out = copy.deepcopy(items_or_assoc)
        by_id = {it["id"]: it for it in items if "id" in it}
        for key in ("characteristics", "reference_items", "balloons", "datum_links", "notes"):
            if isinstance(out.get(key), list):
                out[key] = [by_id.get(entry.get("id"), entry) for entry in out[key]]
        out["all_items"] = items
        summary_dict: dict[str, Any] = {
            "total_items": len(items),
            "needs_review_count": review_count,
            "flag_counts": dict(flag_summary),
            "size_range_mm": size_stats,
            "missing_balloons": missing_balloons,
            "missing_tail_balloons": missing_tail_balloons,
            "zone_grid_detected": bool(zone_grid.get("detected")),
            "balloon_sequence_warnings": balloon_sequence_warnings,
            "overall_confidence": overall_conf,
            "overall_confidence_pct": overall_conf_pct,
        }
        if comp_info is not None:
            summary_dict["completeness"] = comp_info
            out["completeness"] = comp_info
        out["missing_balloons"] = missing_balloons
        out["missing_tail_balloons"] = missing_tail_balloons
        out["zone_grid"] = zone_grid
        out["balloon_sequence_warnings"] = balloon_sequence_warnings
        out["validation_summary"] = summary_dict
        return out

    res_out: dict[str, Any] = {
        "items": items,
        "missing_balloons": missing_balloons,
        "missing_tail_balloons": missing_tail_balloons,
        "zone_grid": zone_grid,
        "balloon_sequence_warnings": balloon_sequence_warnings,
        "validation_summary": {
            "total_items": len(items),
            "needs_review_count": review_count,
            "flag_counts": dict(flag_summary),
            "size_range_mm": size_stats,
            "missing_balloons": missing_balloons,
            "missing_tail_balloons": missing_tail_balloons,
            "zone_grid_detected": bool(zone_grid.get("detected")),
            "balloon_sequence_warnings": balloon_sequence_warnings,
            "overall_confidence": overall_conf,
            "overall_confidence_pct": overall_conf_pct,
            **({"completeness": comp_info} if comp_info is not None else {}),
        },
    }
    if comp_info is not None:
        res_out["completeness"] = comp_info
    return res_out


def compute_overall_confidence(
    items: Sequence[dict[str, Any]],
    *,
    completeness: dict[str, Any] | None = None,
    review_count: int | None = None,
    layout: dict[str, Any] | None = None,
) -> float:
    """Compute calibrated sheet-level confidence from item count, completeness, unexplained ink, and review flags."""
    active_chars = [
        it for it in items
        if not it.get("in_ignored_view") and it.get("cls") not in ("balloon", "note", "datum_label", "title_block", "revision_table")
    ]
    all_non_balloon = [
        it for it in items
        if not it.get("in_ignored_view") and it.get("cls") != "balloon"
    ]
    conf_vals = [float(it.get("confidence", 0.7)) for it in all_non_balloon]
    if not conf_vals:
        return 0.0

    raw_mean = float(statistics.mean(conf_vals))
    if review_count is None:
        review_count = sum(1 for it in all_non_balloon if it.get("needs_review"))

    comp = completeness or {}
    unclaimed_ratio = float(comp.get("ratio", comp.get("unclaimed_ratio", 0.0)))
    body_dig = int(comp.get("body_digit_tokens", comp.get("digit_tokens_total", 0)))
    unexp_ink_ratio = float(comp.get("unexplained_ink_ratio", 0.0))
    unexp_ink_ccs = int(comp.get("unexplained_ink_components", 0))
    unread_img_cov = float(comp.get("unread_image_coverage", 0.0))
    img_not_read = bool(comp.get("image_content_not_read")) or str(comp.get("status") or "").lower() == "image content not read"

    score = raw_mean
    # Review flag factor
    review_frac = float(review_count) / float(max(1, len(all_non_balloon)))
    score *= max(0.35, 1.0 - 0.32 * min(1.0, review_frac))

    # Completeness factors
    score *= max(0.25, 1.0 - 0.55 * min(1.0, unclaimed_ratio))
    if comp.get("ink_checked"):
        score *= max(0.35, 1.0 - 0.40 * min(1.0, unexp_ink_ratio))

    # Sparse-item penalty when sheet clearly has heavy geometry/tokens/unread image
    n_chars = len(active_chars)
    is_busy_sheet = (
        body_dig >= 6
        or unexp_ink_ccs >= 20
        or unexp_ink_ratio >= 0.25
        or img_not_read
        or bool((layout or {}).get("embedded_images") and any(float(e.get("coverage", 0.0)) >= 0.05 for e in (layout or {}).get("embedded_images", [])))
    )
    if is_busy_sheet and n_chars <= 3:
        count_factor = max(0.15, float(n_chars) / 6.0)
        score = min(score * count_factor, 0.45)

    if comp.get("possibly_incomplete"):
        score = min(score, 0.55)
    if img_not_read:
        score = min(score, max(0.10, 0.35 * (1.0 - min(0.75, unread_img_cov))))

    return round(max(0.05, min(1.0, score)), 4)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for p in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _enhance_cad_for_display(base_im: Image.Image) -> Image.Image:
    """Darken thin anti-aliased CAD line art and keep background pure white for clear viewing/printing."""
    import numpy as np

    rgb = np.array(base_im.convert("RGB"), dtype=np.uint8)
    h_img, w_img = rgb.shape[:2]
    # Strengthen thin 1px CAD strokes on high-resolution sheets without smudging background
    if max(w_img, h_img) >= 2200:
        eroded = cv2.erode(rgb, np.ones((2, 2), np.uint8), iterations=1)
        fg_mask = np.min(eroded, axis=2) < 222
        blended = ((eroded.astype(np.uint16) * 6 + rgb.astype(np.uint16) * 4) // 10).astype(np.uint8)
        rgb = np.where(fg_mask[:, :, None], blended, rgb)

    # Contrast LUT: snap >=240 white, darken anti-aliased mid-grays (<238) toward crisp charcoal/black
    lut = np.arange(256, dtype=np.float32)
    dark_mask = lut < 238.0
    lut[dark_mask] = np.clip(((lut[dark_mask] / 238.0) ** 1.85) * 185.0, 0.0, 210.0)
    lut[lut >= 240.0] = 255.0
    return Image.fromarray(lut[rgb].astype(np.uint8), mode="RGB")


def _parse_hex_rgb(val: Any, default: tuple[int, int, int]) -> tuple[int, int, int]:
    s = str(val or "").strip()
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3 and all(c in "0123456789abcdefABCDEF" for c in h):
            return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))
        if len(h) == 6 and all(c in "0123456789abcdefABCDEF" for c in h):
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return default


def _draw_pill_glow(
    d: ImageDraw.ImageDraw,
    bbox: list[Any] | tuple[Any, ...],
    col: tuple[int, int, int],
    *,
    lw: int = 2,
    is_crit: bool = False,
) -> None:
    """Highlight an existing printed balloon pill in-place with a crisp outer glow, keeping text 100% legible."""
    bx, by, bw, bh = [int(v) for v in bbox[:4]]
    if bw <= 0 or bh <= 0:
        return
    pad_outer = max(4, lw + 3)
    pad_mid = max(2, lw + 1)
    for pad, alpha, width in (
        (pad_outer, 60, max(2, lw + 1)),
        (pad_mid, 125, max(2, lw)),
        (1, 245, max(2, lw)),
    ):
        x0, y0, x1, y1 = bx - pad, by - pad, bx + bw + pad, by + bh + pad
        rad = max(4, min(x1 - x0, y1 - y0) // 2)
        d.rounded_rectangle([x0, y0, x1, y1], radius=rad, outline=col + (alpha,), width=width)
    if is_crit:
        x0, y0, x1, y1 = bx - pad_outer - 2, by - pad_outer - 2, bx + bw + pad_outer + 2, by + bh + pad_outer + 2
        rad = max(4, min(x1 - x0, y1 - y0) // 2)
        d.rounded_rectangle([x0, y0, x1, y1], radius=rad, outline=col + (190,), width=max(1, lw))


def render_debug_overlay(
    image: np.ndarray | str | Path,
    items_or_result: dict[str, Any] | Iterable[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    out_path: str | Path | None = None,
    *,
    title: Optional[str] = None,
    settings: dict[str, Any] | None = None,
) -> Path | Image.Image:
    """Render detected items, balloon numbers, leader/datum links, and flags on the drawing."""
    if isinstance(image, (str, Path)):
        raw_im = Image.open(image).convert("RGB")
    else:
        arr = image
        if arr.ndim == 2:
            rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        raw_im = Image.fromarray(rgb).convert("RGB")

    im = _enhance_cad_for_display(raw_im).convert("RGBA")
    w, h = im.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay, "RGBA")

    fs = max(13, min(34, int(w / 115)))
    font = _load_font(fs)
    font_sm = _load_font(max(12, fs - 2))
    lw = max(2, int(w / 700))
    b_r = max(14, int(fs * 1.15))

    placed_tag_boxes: list[tuple[int, int, int, int]] = []

    def _draw_tag(x: int, y: int, label: str, col: tuple[int, int, int], fnt=font_sm, anchor_pt: tuple[int, int] | None = None) -> tuple[int, int, int, int]:
        tb = d.textbbox((0, 0), label, font=fnt)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        px = max(2, min(x, w - tw - 10))
        py = max(th + 8, y)
        tag_box = (px, py - th - 6, px + tw + 8, py)

        def _overlaps_placed(cand: tuple[int, int, int, int]) -> bool:
            cx0, cy0, cx1, cy1 = cand
            for ox0, oy0, ox1, oy1 in placed_tag_boxes:
                if not (cx1 < ox0 or cx0 > ox1 or cy1 < oy0 or cy0 > oy1):
                    return True
            return False

        if _overlaps_placed(tag_box):
            placed = False
            for dy_shift in range(th + 10, int(3.5 * (th + 10)), th + 8):
                cand_py = py - dy_shift
                if cand_py >= th + 8:
                    cand_box = (px, cand_py - th - 6, px + tw + 8, cand_py)
                    if not _overlaps_placed(cand_box):
                        py = cand_py
                        tag_box = cand_box
                        placed = True
                        break
            if not placed and anchor_pt is not None:
                cand_py = anchor_pt[1] + th + 14
                if cand_py <= h - 4:
                    cand_box = (px, cand_py - th - 6, px + tw + 8, cand_py)
                    if not _overlaps_placed(cand_box):
                        py = cand_py
                        tag_box = cand_box
                        placed = True
            if not placed:
                for dx_shift in (tw + 12, -(tw + 12)):
                    cand_px = max(2, min(px + dx_shift, w - tw - 10))
                    cand_box = (cand_px, py - th - 6, cand_px + tw + 8, py)
                    if not _overlaps_placed(cand_box):
                        px = cand_px
                        tag_box = cand_box
                        placed = True
                        break

        placed_tag_boxes.append(tag_box)
        if anchor_pt is not None:
            ax, ay = anchor_pt
            tag_cx = (tag_box[0] + tag_box[2]) // 2
            tag_cy = tag_box[3] if py < ay else tag_box[1]
            if math.hypot(tag_cx - ax, tag_cy - ay) > 22:
                d.line([(tag_cx, tag_cy), (ax, ay)], fill=col + (170,), width=1)

        d.rectangle([tag_box[0], tag_box[1], tag_box[2], tag_box[3]], fill=col + (225,))
        d.text((tag_box[0] + 4, tag_box[1] + 2), label, fill=(255, 255, 255, 255), font=fnt)
        return tag_box

    # 1. Draw layout regions if provided
    if layout:
        tb = (layout.get("title_block") or {}).get("bbox")
        if tb and len(tb) >= 4:
            x, y, bw, bh = [int(v) for v in tb[:4]]
            d.rectangle([x, y, x + bw, y + bh], outline=(71, 85, 105, 200), width=lw)
            _draw_tag(x + 4, y + 20, "TITLE BLOCK", (71, 85, 105))

        rev_obj = layout.get("revision_table") if isinstance(layout.get("revision_table"), dict) else None
        rev = rev_obj.get("bbox") if rev_obj else None
        if rev and len(rev) >= 4:
            x, y, bw, bh = [int(v) for v in rev[:4]]
            d.rectangle([x, y, x + bw, y + bh], outline=(107, 114, 128, 190), width=lw)
            _draw_tag(x + 4, y + 20, str(rev_obj.get("label") or "REVISION / APPROVAL TABLE"), (107, 114, 128))

        leg_obj = layout.get("legend") if isinstance(layout.get("legend"), dict) else None
        leg = leg_obj.get("bbox") if leg_obj else None
        if leg and len(leg) >= 4:
            x, y, bw, bh = [int(v) for v in leg[:4]]
            d.rectangle([x, y, x + bw, y + bh], outline=(124, 58, 237, 195), width=lw)
            _draw_tag(x + 4, y + 20, str(leg_obj.get("label") or "CHARACTERISTIC LEGEND"), (124, 58, 237))

        na = (layout.get("notes_area") or {}).get("bbox")
        if na and len(na) >= 4:
            x, y, bw, bh = [int(v) for v in na[:4]]
            d.rectangle([x, y, x + bw, y + bh], outline=(180, 120, 20, 200), width=lw)
            _draw_tag(x + 4, y + 20, "NOTES BLOCK", (180, 120, 20))

        for v in layout.get("views") or []:
            vb = v.get("bbox")
            if not vb or len(vb) < 4:
                continue
            vx, vy, vw, vh = [int(c) for c in vb[:4]]
            is_iso = bool(v.get("ignore_for_inspection"))
            vcol = (220, 60, 40) if is_iso else (37, 99, 235)
            fill_alpha = 20 if is_iso else 0
            d.rectangle([vx, vy, vx + vw, vy + vh], fill=vcol + (fill_alpha,), outline=vcol + (185,), width=lw)
            vlabel = f"{v.get('label', 'View')} [IGNORED ISO]" if is_iso else str(v.get("label", "View"))
            _draw_tag(vx + 2, max(24, vy - 2), vlabel, vcol)

    # Extract flat items list
    if isinstance(items_or_result, dict):
        items = list(
            items_or_result.get("all_items")
            or items_or_result.get("items")
            or items_or_result.get("characteristics")
            or []
        )
        seq_warns = list(items_or_result.get("balloon_sequence_warnings") or (items_or_result.get("validation_summary") or {}).get("balloon_sequence_warnings") or [])
    else:
        items = list(items_or_result)
        seq_warns = []

    # 2. Draw detected boxes, leader lines, datum links, and balloon numbers
    char_count = 0
    review_count = 0
    conf_vals: list[float] = []
    review_reasons_summary: list[str] = list(seq_warns)

    cfg = settings or {}
    balloon_style = str(cfg.get("balloon_style") or "outline_glow").strip().lower()
    if balloon_style not in ("outline_glow", "in_place_only", "solid"):
        balloon_style = "outline_glow"
    badge_shape = str(cfg.get("badge_shape") or "auto_cls").strip().lower()
    if badge_shape not in ("auto_cls", "endcaps", "capsule"):
        badge_shape = "auto_cls"
    c_dim = _parse_hex_rgb(cfg.get("dim_color"), (29, 78, 216))
    c_gdt = _parse_hex_rgb(cfg.get("gdt_color"), (15, 118, 110))
    c_ref = _parse_hex_rgb(cfg.get("ref_color"), (71, 85, 105))
    c_rev = _parse_hex_rgb(cfg.get("review_color"), (220, 38, 38))

    for it in items:
        if it.get("in_ignored_view"):
            continue
        cls = it.get("cls", "linear_dim")
        bx, by, bw, bh = [int(v) for v in it["bbox"][:4]]
        parsed_it = it.get("parsed") or {}
        is_ref_it = bool(parsed_it.get("is_reference") or parsed_it.get("kind") == "REFERENCE")
        if is_ref_it or cls in ("note", "datum_label"):
            col = c_ref
        elif cls in ("gdt_frame", "surface_finish"):
            col = c_gdt
        else:
            col = c_dim if cfg else CLASS_COLORS.get(cls, (16, 155, 85))
        flags = it.get("validation_flags") or []
        needs_rev = bool(it.get("needs_review"))
        bsrc = str(it.get("balloon_source") or "existing").lower()

        if cls != "balloon":
            char_count += 1
            conf_vals.append(float(it.get("confidence", 0.85)))
        if needs_rev and cls != "balloon":
            review_count += 1
            for flg in flags:
                if flg not in review_reasons_summary:
                    review_reasons_summary.append(flg)

        # Draw item bounding shape (capsule/pill for balloons; crisp box for callouts)
        if bsrc in ("added", "user") and not needs_rev:
            outline_col = BALLOON_SOURCE_COLORS["added"]
        elif needs_rev:
            outline_col = c_rev
        else:
            outline_col = col
        it_col_ovr = it.get("balloon_color") or parsed_it.get("balloon_color")
        if it_col_ovr:
            outline_col = _parse_hex_rgb(it_col_ovr, outline_col)
        if cls == "balloon":
            if balloon_style != "solid":
                _draw_pill_glow(d, [bx, by, bw, bh], outline_col, lw=lw)
            else:
                b_rad = max(4, min(bw + 4, bh + 4) // 2)
                d.rounded_rectangle([bx - 2, by - 2, bx + bw + 2, by + bh + 2], radius=b_rad, outline=outline_col + (235,), width=lw)
        else:
            d.rectangle([bx - 2, by - 2, bx + bw + 2, by + bh + 2], outline=outline_col + (210,), width=max(1, lw - (1 if balloon_style != "solid" and lw > 1 else 0)))

        # Draw leader polyline if linked to an existing balloon
        lpath = it.get("leader_path")
        if cls != "balloon" and isinstance(lpath, list) and len(lpath) >= 2:
            pts = [(int(p[0]), int(p[1])) for p in lpath]
            d.line(pts, fill=(217, 119, 6, 220), width=max(2, lw))

        # Draw datum link line to linked geometry feature
        lf = it.get("linked_feature")
        if cls == "datum_label" and isinstance(lf, dict) and lf.get("point"):
            px, py = int(lf["point"][0]), int(lf["point"][1])
            d.line([(int(bx + bw / 2), int(by + bh / 2)), (px, py)], fill=(37, 99, 235, 225), width=max(2, lw))
            d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(37, 99, 235, 240))

        # Draw stadium/capsule pill balloon badge preserving existing semantic colors (green/blue/purple/red)
        bnums_it = it.get("balloon_numbers")
        bnum_disp = (",".join(str(x) for x in bnums_it if x is not None) if isinstance(bnums_it, list) and len(bnums_it) > 1 else it.get("balloon_number"))
        if bnum_disp is not None and cls != "balloon":
            if bsrc in ("added", "user"):
                badge_col = BALLOON_SOURCE_COLORS["added"]
            elif bsrc == "auto":
                badge_col = c_dim if cfg else BALLOON_SOURCE_COLORS["auto"]
            elif needs_rev:
                badge_col = c_rev
            else:
                badge_col = col if cfg else BALLOON_SOURCE_COLORS["existing"]
            cls_tag_p = str((it.get("parsed") or {}).get("classification") or it.get("classification") or "").strip().upper()
            it_shape_ov = str(it.get("badge_shape") or (it.get("parsed") or {}).get("badge_shape") or "").strip().lower()
            if it_shape_ov == "endcaps":
                has_endcaps = True
            elif it_shape_ov == "capsule":
                has_endcaps = False
            else:
                has_endcaps = (badge_shape == "endcaps") or (badge_shape == "auto_cls" and cls_tag_p in ("KEY", "MINOR", "CRITICAL", "MAJOR", "SC", "CC"))
            bb_pill = it.get("balloon_bbox")
            if balloon_style != "solid" and isinstance(bb_pill, (list, tuple)) and len(bb_pill) >= 4:
                _draw_pill_glow(d, bb_pill, badge_col, lw=lw, is_crit=has_endcaps)
            else:
                num_str = str(bnum_disp)
                ntb = d.textbbox((0, 0), num_str, font=font_sm)
                ntw = ntb[2] - ntb[0]
                nth = ntb[3] - ntb[1]
                pill_h = max(18, int(round(b_r * (1.55 if balloon_style != "solid" else 1.85))))
                cap_r = pill_h // 2
                min_w = int(round(pill_h * (2.35 if has_endcaps else 1.65)))
                pill_w = max(min_w, int(ntw + (2 * cap_r + 16 if has_endcaps else cap_r + 12)))
                cx = max(pill_w // 2 + 2, bx - pill_w // 2 - 4)
                cy = max(cap_r + 2, min(h - cap_r - 2, by + bh // 2))
                px0, py0 = int(cx - pill_w / 2), int(cy - pill_h / 2)
                px1, py1 = px0 + pill_w, py0 + pill_h
                b_stroke = max(2, lw)
                d.rounded_rectangle([px0, py0, px1, py1], radius=cap_r, fill=(255, 255, 255, 240))
                if has_endcaps:
                    d.pieslice([px0, py0, px0 + pill_h, py1], start=90, end=270, fill=badge_col + (235,))
                    d.pieslice([px1 - pill_h, py0, px1, py1], start=270, end=90, fill=badge_col + (235,))
                    d.line([(px0 + cap_r, py0 + 1), (px0 + cap_r, py1 - 1)], fill=badge_col + (255,), width=max(1, lw))
                    d.line([(px1 - cap_r, py0 + 1), (px1 - cap_r, py1 - 1)], fill=badge_col + (255,), width=max(1, lw))
                d.rounded_rectangle([px0, py0, px1, py1], radius=cap_r, outline=badge_col + (255,), width=b_stroke)
                d.text((cx - ntw / 2.0 - ntb[0], cy - nth / 2.0 - ntb[1]), num_str, fill=badge_col + (255,), font=font_sm)

        # Build structured overlay tag: "#<balloon> <parsed value>"
        if cls != "balloon":
            formatted_lbl = format_callout_overlay_label(it)
            src_tag = " [ADDED]" if bsrc in ("added", "user") else (" [AUTO]" if bsrc == "auto" else (" [NOT BALLOONED]" if bsrc == "not_ballooned" else ""))
            flag_str = f" [!{','.join(flags)}]" if flags else (" [REVIEW]" if needs_rev else "")
            tag_txt = f"{formatted_lbl}{src_tag}{flag_str}"
            if tag_txt.strip():
                anchor = (bx + bw // 2, by)
                _draw_tag(bx, max(fs + 8, by - 2), tag_txt, outline_col, anchor_pt=anchor)

    # 3. Honest Top Status Header Bar calibrated from item count, completeness & review flags
    vs = items_or_result.get("validation_summary") if isinstance(items_or_result, dict) else {}
    clarity = items_or_result.get("image_clarity") if isinstance(items_or_result, dict) else None
    verif = items_or_result.get("verification") if isinstance(items_or_result, dict) else None
    comp_h = (items_or_result.get("completeness") if isinstance(items_or_result, dict) else None) or (
        (vs or {}).get("completeness") if isinstance(vs, dict) else None
    )
    if isinstance(vs, dict) and vs.get("overall_confidence_pct") is not None:
        mean_conf_pct = int(vs["overall_confidence_pct"])
    else:
        mean_conf_pct = int(round(100.0 * compute_overall_confidence(items, completeness=comp_h, review_count=review_count, layout=layout)))
    reasons_tail = f" ({'; '.join(review_reasons_summary[:3])})" if review_reasons_summary else ""
    base_title = title or "Inspection Overlay"
    verif_tail = ""
    if isinstance(verif, dict) and verif.get("two_step_verified"):
        rec = verif.get("step2_recovered") or {}
        rec_total = int(rec.get("split_tolerances_merged", 0)) + int(rec.get("unlinked_balloons_linked", 0)) + int(rec.get("general_tolerances_applied", 0))
        verif_tail = f" | 2-Step Verified (+{rec_total} recovered)" if rec_total > 0 else " | 2-Step Verified"
    is_unclear = isinstance(clarity, dict) and not clarity.get("is_clear", True)
    clarity_prefix = "UPLOAD A CLEAR IMAGE (blurry/low-res) | " if is_unclear else ""
    banner_txt = f"{clarity_prefix}{base_title} | Confidence: {mean_conf_pct}% | Items: {char_count} | Needs Review: {review_count}{reasons_tail}{verif_tail}"
    btb = d.textbbox((0, 0), banner_txt, font=font)
    bh_bar = (btb[3] - btb[1]) + 14
    bar_fill = (185, 28, 28, 240) if is_unclear else (15, 23, 42, 225)
    d.rectangle([0, 0, w, bh_bar], fill=bar_fill)
    d.text((12, 6), banner_txt, fill=(255, 255, 255, 255), font=font)

    combined = Image.alpha_composite(im, overlay).convert("RGB")
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        combined.save(out_p)
        return out_p
    return combined


def render_printable_balloon_sheet(
    image: Image.Image | Any,
    items_or_result: dict[str, Any] | list[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    out_path: str | Path | None = None,
    *,
    title: str | None = None,
    settings: dict[str, Any] | None = None,
    tokens: Sequence[dict[str, Any]] | None = None,
    show_review_status: bool = True,
) -> Path | Image.Image:
    """Render an uncluttered shop-floor printable balloon sheet without overlapping debug labels."""
    if not isinstance(image, Image.Image):
        arr = image
        if hasattr(arr, "ndim") and arr.ndim == 3:
            arr = arr[:, :, ::-1]
        base_im = Image.fromarray(arr).convert("RGB")
    else:
        base_im = image.convert("RGB")

    base_im = _enhance_cad_for_display(base_im)
    w, h = base_im.size
    header_h = max(36, int(round(max(w, h) * 0.015)))
    canvas = base_im.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    cfg = settings or {}
    balloon_style = str(cfg.get("balloon_style") or "outline_glow").strip().lower()
    if balloon_style not in ("outline_glow", "in_place_only", "solid"):
        balloon_style = "outline_glow"
    badge_shape = str(cfg.get("badge_shape") or "auto_cls").strip().lower()
    if badge_shape not in ("auto_cls", "endcaps", "capsule"):
        badge_shape = "auto_cls"
    c_dim = _parse_hex_rgb(cfg.get("dim_color"), (29, 78, 216))
    c_gdt = _parse_hex_rgb(cfg.get("gdt_color"), (15, 118, 110))
    c_ref = _parse_hex_rgb(cfg.get("ref_color"), (71, 85, 105))
    c_rev = _parse_hex_rgb(cfg.get("review_color"), (220, 38, 38))

    long_side = max(w, h)
    box_lw = max(2, int(round(long_side / 720.0)))
    pad_box = max(4, min(10, int(round(long_side / 520.0))))
    r_mult = 0.0082 if balloon_style == "solid" else 0.0066
    badge_r = max(13 if balloon_style != "solid" else 16, int(round(long_side * r_mult)))
    font_badge = _load_font(max(12, int(round(badge_r * 1.25))))
    font_hdr = _load_font(max(13, min(26, int(round(header_h * 0.54)))))
    font_leg = _load_font(max(12, min(22, int(round(header_h * 0.44)))))

    clarity = items_or_result.get("image_clarity") if isinstance(items_or_result, dict) else None
    verif = items_or_result.get("verification") if isinstance(items_or_result, dict) else None

    if isinstance(items_or_result, dict):
        items: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for bucket in ("all_items", "items", "characteristics", "reference_items", "notes", "datum_links"):
            for entry in items_or_result.get(bucket) or []:
                if not isinstance(entry, dict):
                    continue
                eid = str(entry.get("id") or "")
                bb_e = entry.get("bbox")
                k = eid if eid else f"{entry.get('cls')}:{tuple(bb_e[:4]) if bb_e else ''}:{entry.get('text')}"
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                items.append(entry)

        # Also include part-table / BOM row balloons aligned left of layout["part_table"]
        pt_box = ((layout or {}).get("part_table") or {}).get("bbox")
        if pt_box and len(pt_box) >= 4:
            ptx, pty, ptw, pth = [int(v) for v in pt_box[:4]]
            for b_it in items_or_result.get("balloons") or []:
                if b_it.get("linked_to_id") or b_it.get("balloon_number") is None:
                    continue
                bb_b = b_it.get("bbox")
                if not bb_b or len(bb_b) < 4:
                    continue
                bx, by, bw_b, bh_b = [int(v) for v in bb_b[:4]]
                bcy = by + bh_b / 2.0
                if pty <= bcy <= (pty + pth) and 0 <= (ptx - (bx + bw_b)) <= max(260, int(bw_b * 3.0)):
                    items.append({
                        "id": f"bom_{b_it.get('id') or b_it.get('balloon_number')}",
                        "cls": "note",
                        "bbox": [ptx + 4, max(pty + 2, by - 4), max(20, ptw - 8), bh_b + 8],
                        "text": f"BOM item #{b_it.get('balloon_number')}",
                        "balloon_number": b_it.get("balloon_number"),
                        "parsed": {"note_number": b_it.get("balloon_number")},
                    })
    else:
        items = list(items_or_result)

    # Filter out ignored-view clutter and raw existing balloon glyphs
    drawable: list[dict[str, Any]] = []
    for it in items:
        cls = str(it.get("cls") or "")
        if cls == "balloon":
            continue
        if it.get("in_ignored_view"):
            continue
        bb = it.get("bbox")
        if not bb or len(bb) < 4:
            continue
        if cls in ("note", "datum_label") and it.get("balloon_number") is None and not it.get("balloon_numbers"):
            continue
        drawable.append(it)

    def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], margin: int = 3) -> bool:
        return not (
            a[2] + margin <= b[0]
            or a[0] >= b[2] + margin
            or a[3] + margin <= b[1]
            or a[1] >= b[3] + margin
        )

    # Reserve all item bounding boxes (1:1 sheet coords) so badges never sit on top of drawing dimensions
    item_boxes: list[tuple[int, int, int, int]] = []
    for it in drawable:
        x, y, bw, bh = [int(v) for v in it["bbox"][:4]]
        item_boxes.append((
            max(0, x - pad_box),
            max(0, y - pad_box),
            min(w - 1, x + bw + pad_box),
            min(h - 1, y + bh + pad_box),
        ))

    placed_badges: list[tuple[int, int, int, int]] = []
    char_cnt = 0
    note_ref_cnt = 0

    # For pre-ballooned drawings (preserve_existing): show subtle green/amber/red status halos when show_review_status=True
    # so flagged errors are never silently hidden on exported review PDFs!
    is_pre_ballooned_clean = (
        isinstance(items_or_result, dict)
        and bool(items_or_result.get("has_existing_balloons"))
        and str(cfg.get("balloon_mode") or "preserve_existing").strip().lower() != "fresh"
        and not cfg.get("_force_color_printable")
        and not show_review_status
    )
    pre_ballooned_status_overlay = (
        isinstance(items_or_result, dict)
        and bool(items_or_result.get("has_existing_balloons"))
        and str(cfg.get("balloon_mode") or "preserve_existing").strip().lower() != "fresh"
        and not cfg.get("_force_color_printable")
        and show_review_status
    )

    # Sort top-to-bottom, left-to-right for deterministic badge placement
    ordered = sorted(zip(drawable, item_boxes), key=lambda pair: (pair[1][1], pair[1][0]))

    # Build R-tree obstacle list: all item boxes + excluded regions + OCR/vector text tokens
    obstacle_boxes: list[tuple[int, int, int, int]] = list(item_boxes)
    if layout:
        for ex_k in ("title_block", "revision_table", "legend"):
            ex_bb = (layout.get(ex_k) or {}).get("bbox")
            if ex_bb and len(ex_bb) >= 4:
                ex_x, ex_y, ex_w, ex_h = [int(v) for v in ex_bb[:4]]
                obstacle_boxes.append((ex_x, ex_y, ex_x + ex_w, ex_y + ex_h))
    for tk in (tokens or []):
        tbb = tk.get("bbox")
        if isinstance(tbb, (list, tuple)) and len(tbb) >= 4:
            tx, ty, tw, th = [int(v) for v in tbb[:4]]
            obstacle_boxes.append((max(0, tx - 3), max(0, ty - 3), min(w - 1, tx + tw + 3), min(h - 1, ty + th + 3)))

    # Collect requests for the collision-free solver (Mode 1 auto-placed / newly added badges)
    layout_requests: list[dict[str, Any]] = []
    draw_specs: list[dict[str, Any]] = []
    locked_existing_boxes: list[tuple[int, int, int, int]] = []

    for idx_ord, (it, (x0, y0, x1, y1)) in enumerate(ordered):
        cls = str(it.get("cls") or "")
        parsed = it.get("parsed") or {}
        is_ref = bool(parsed.get("is_reference") or parsed.get("kind") == "REFERENCE")
        is_note_or_datum = cls in ("note", "datum_label")
        if is_pre_ballooned_clean and str(it.get("balloon_source") or "").lower() not in ("added", "user"):
            if is_note_or_datum or is_ref:
                note_ref_cnt += 1
            else:
                char_cnt += 1
            continue

        flags_it = set(str(f) for f in (it.get("validation_flags") or []))
        hard_rev = bool(
            flags_it & {
                "gdt_symbol_unverified",
                "unrecognised_gdt_symbol",
                "fcf_border_digit_suspect",
                "unit_mismatch_with_drawing",
                "angle_quote_confusion",
                "dual_unit_mismatch",
                "tolerance_gt_nominal",
                "tolerance_exceeds_nominal",
                "invalid_limits",
                "non_positive_nominal",
                "number_inferred_from_sequence",
                "missing_balloon",
                "missing_balloon_tail",
                "rev_table_leakage",
                "view_label_hijack",
                "ocr_channel_conflict",
                "ocr_low_conf",
                "duplicate_balloon",
            }
        ) or float(it.get("confidence", 0.9) or 0.9) < 0.70
        needs_rev = bool(it.get("needs_review")) and (hard_rev or pre_ballooned_status_overlay)
        if is_note_or_datum or is_ref:
            note_ref_cnt += 1
            col = c_ref
            lw = max(1, box_lw - 1)
        elif cls == "gdt_frame" or cls == "surface_finish":
            char_cnt += 1
            col = c_gdt
            lw = box_lw
        else:
            char_cnt += 1
            col = c_dim
            lw = box_lw
        if needs_rev and cfg.get("review_color"):
            col = c_rev
        elif pre_ballooned_status_overlay and not is_note_or_datum and not is_ref:
            col = (22, 163, 74)  # Emerald verified halo on pre-ballooned review prints
        it_col_ovr = it.get("balloon_color") or parsed.get("balloon_color")
        if it_col_ovr:
            col = _parse_hex_rgb(it_col_ovr, col)

        # 1. Draw clean, unobstructed highlight box around the exact CAD callout
        box_alpha = 235 if balloon_style == "solid" else (195 if needs_rev else 150)
        box_w = lw if (balloon_style == "solid" or needs_rev) else max(1, lw - 1)
        d.rectangle([x0, y0, x1, y1], fill=None, outline=col + (box_alpha,), width=box_w)

        cls_tag = str(parsed.get("classification") or it.get("classification") or "").strip().upper()
        is_crit = cls_tag in ("KEY", "SC", "CC", "CRITICAL", "MAJOR", "MINOR")
        it_shape_ov = str(it.get("badge_shape") or parsed.get("badge_shape") or "").strip().lower()
        if it_shape_ov == "endcaps":
            use_endcaps = True
        elif it_shape_ov == "capsule":
            use_endcaps = False
        else:
            use_endcaps = (badge_shape == "endcaps") or (badge_shape == "auto_cls" and is_crit)
        has_existing_b = bool(items_or_result.get("has_existing_balloons")) if isinstance(items_or_result, dict) else False
        bb_pill = it.get("balloon_bbox")
        if balloon_style != "solid" and isinstance(bb_pill, (list, tuple)) and len(bb_pill) >= 4:
            _draw_pill_glow(d, bb_pill, col, lw=box_lw, is_crit=use_endcaps)
            px_e, py_e, pw_e, ph_e = [int(v) for v in bb_pill[:4]]
            locked_existing_boxes.append((px_e, py_e, px_e + pw_e, py_e + ph_e))
            continue
        if has_existing_b and is_note_or_datum:
            continue

        bnums = it.get("balloon_numbers")
        if isinstance(bnums, list) and len(bnums) > 1:
            bnum_txt = ",".join(str(v) for v in bnums[:3])
        else:
            bnum_val = it.get("balloon_number")
            bnum_txt = str(bnum_val) if bnum_val not in (None, "") else ""
        if not bnum_txt:
            continue

        tb = d.textbbox((0, 0), bnum_txt, font=font_badge)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        pill_h = max(badge_r * 2, th + 10)
        cap_r = pill_h // 2
        min_pill_w = int(round(pill_h * (2.35 if use_endcaps else 1.72)))
        pill_w = max(min_pill_w, tw + (2 * cap_r + 16 if use_endcaps else cap_r + 16))
        req_key = str(it.get("id") or f"b_{idx_ord}")
        pref_bb = it.get("placed_balloon_bbox")
        layout_requests.append(
            {
                "key": req_key,
                "target_box": (x0, y0, x1, y1),
                "pill_w": pill_w,
                "pill_h": pill_h,
                "preferred_box": tuple(int(v) for v in pref_bb[:4]) if (isinstance(pref_bb, (list, tuple)) and len(pref_bb) >= 4) else None,
                "locked": bool(it.get("balloon_locked") and pref_bb),
            }
        )
        draw_specs.append(
            {
                "key": req_key,
                "bnum_txt": bnum_txt,
                "tb": tb,
                "tw": tw,
                "th": th,
                "pill_w": pill_w,
                "pill_h": pill_h,
                "cap_r": cap_r,
                "col": col,
                "is_crit": is_crit,
                "use_endcaps": use_endcaps,
            }
        )

    # Solve ALL badge positions globally with R-tree + Hungarian channels + 2-opt crossing minimization
    from inspection.balloon_layout import solve_collision_free_layout

    view_bbs = [v.get("bbox") for v in ((layout or {}).get("views") or []) if isinstance(v, dict) and v.get("bbox")]
    gray_arr = np.array(base_im.convert("L"))
    placements, _layout_stats = solve_collision_free_layout(
        layout_requests,
        width=w,
        height=h,
        header_h=header_h,
        obstacle_boxes=obstacle_boxes,
        locked_boxes=locked_existing_boxes,
        ink_gray=gray_arr,
        view_bboxes=view_bbs,
    )

    for sp in draw_specs:
        pl = placements.get(sp["key"])
        if pl is None:
            continue
        chosen_box = pl["box"]
        anchor_x, anchor_y = pl["anchor"]
        placed_badges.append(chosen_box)
        px0, py0, px1, py1 = chosen_box
        p_cx = (px0 + px1) // 2
        p_cy = (py0 + py1) // 2
        col = sp["col"]
        bnum_txt = sp["bnum_txt"]
        tb = sp["tb"]
        tw, th = sp["tw"], sp["th"]
        pill_h = sp["pill_h"]
        cap_r = sp["cap_r"]
        rad = cap_r
        is_crit = sp["is_crit"]
        use_endcaps = sp["use_endcaps"]

        # 3. Short crisp connector line from badge edge to box edge
        d.line([(p_cx, p_cy), (anchor_x, anchor_y)], fill=col + (210,), width=max(1, box_lw))

        # 4. Crisp high-contrast numbered badge: clean white-center outline ring for outline_glow/in_place_only, solid for solid
        halo_pad = max(2, box_lw // 2)
        if balloon_style == "solid":
            d.rounded_rectangle(
                [px0 - halo_pad, py0 - halo_pad, px1 + halo_pad, py1 + halo_pad],
                radius=rad + halo_pad,
                fill=(255, 255, 255, 255),
            )
            d.rounded_rectangle([px0, py0, px1, py1], radius=rad, fill=col + (255,), outline=col + (255,), width=max(2, box_lw))
            if is_crit:
                d.rounded_rectangle([px0 + 3, py0 + 3, px1 - 3, py1 - 3], radius=max(2, rad - 3), outline=(255, 255, 255, 235), width=max(1, box_lw // 3))
            txt_col = (255, 255, 255, 255)
        else:
            d.rounded_rectangle(
                [px0 - 2, py0 - 2, px1 + 2, py1 + 2],
                radius=rad + 2,
                outline=col + (75,),
                width=max(2, box_lw),
            )
            d.rounded_rectangle([px0, py0, px1, py1], radius=rad, fill=(255, 255, 255, 240), outline=col + (255,), width=max(2, box_lw))
            if use_endcaps:
                d.pieslice([px0, py0, px0 + pill_h, py1], start=90, end=270, fill=col + (240,))
                d.pieslice([px1 - pill_h, py0, px1, py1], start=270, end=90, fill=col + (240,))
                d.line([(px0 + cap_r, py0 + 1), (px0 + cap_r, py1 - 1)], fill=col + (255,), width=max(1, box_lw))
                d.line([(px1 - cap_r, py0 + 1), (px1 - cap_r, py1 - 1)], fill=col + (255,), width=max(1, box_lw))
                d.rounded_rectangle([px0, py0, px1, py1], radius=rad, outline=col + (255,), width=max(2, box_lw))
            txt_col = col + (255,)
        d.text(
            (p_cx - tw / 2.0 - tb[0], p_cy - th / 2.0 - tb[1]),
            bnum_txt,
            fill=txt_col,
            font=font_badge,
        )

    # 5. Clean Top Shop-Floor Header Strip (above drawing canvas, zero overlap on sheet border)
    is_unclear = isinstance(clarity, dict) and not clarity.get("is_clear", True)
    gate_info = items_or_result.get("export_gate") if isinstance(items_or_result, dict) else None
    is_draft = isinstance(gate_info, dict) and not gate_info.get("can_release", True)
    draft_prefix = f"DRAFT ({gate_info.get('unresolved_count', '?')} UNREVIEWED) | " if is_draft else ""
    hdr_bg = (185, 28, 28, 255) if is_unclear else ((127, 29, 29, 255) if is_draft else (248, 250, 252, 255))
    hdr_fg = (255, 255, 255, 255) if (is_unclear or is_draft) else (15, 23, 42, 255)
    d.rectangle([0, 0, w, header_h], fill=hdr_bg)
    d.line([(0, header_h - 1), (w, header_h - 1)], fill=(148, 163, 184, 255), width=2)

    base_title = title or "Shop-Floor Inspection Print"
    verif_ok = isinstance(verif, dict) and verif.get("two_step_verified")
    clarity_prefix = "UPLOAD A CLEAR IMAGE (blurry/low-res) | " if is_unclear else ""
    verif_str = " | 2-Step Verified" if verif_ok else ""
    hdr_txt = f"{draft_prefix}{clarity_prefix}SHOP-FLOOR PRINT | {base_title} | Characteristics: {char_cnt} | Ref/Notes: {note_ref_cnt}{verif_str}"
    d.text((14, max(6, (header_h - 18) // 2)), hdr_txt, fill=hdr_fg, font=font_hdr)

    leg_txt = "[Green] OK   [Red] Review   [Slate] Ref/Note   [Double Ring] KEY/SC/CC"
    ltb = d.textbbox((0, 0), leg_txt, font=font_leg)
    lw_t = ltb[2] - ltb[0]
    if w - lw_t - 18 > max(320, int(w * 0.55)):
        d.text((w - lw_t - 14, max(8, (header_h - 14) // 2)), leg_txt, fill=hdr_fg, font=font_leg)

    combined = Image.alpha_composite(canvas, overlay).convert("RGB")
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        combined.save(out_p)
        return out_p
    return combined


def _pt_in_bbox(cx: float, cy: float, bbox: list[Any] | None, pad: float = 0.0) -> bool:
    if not bbox or len(bbox) < 4:
        return False
    x, y, w, h = [float(v) for v in bbox[:4]]
    return (x - pad) <= cx <= (x + w + pad) and (y - pad) <= cy <= (y + h + pad)


def _count_verification_stats(result: dict[str, Any]) -> dict[str, Any]:
    chars = list(result.get("characteristics") or [])
    balloons = list(result.get("balloons") or [])
    with_tol = 0
    with_bounds = 0
    ballooned = 0
    needs_rev = 0
    for c in chars:
        p = c.get("parsed") or {}
        if c.get("balloon_number") is not None:
            ballooned += 1
        if p.get("tol_plus") is not None or p.get("tol_minus") is not None or p.get("kind") in ("GDT", "THREAD", "SURFACE_FINISH"):
            with_tol += 1
        if p.get("min") is not None or p.get("max") is not None or p.get("min_val") is not None or p.get("max_val") is not None:
            with_bounds += 1
        if c.get("needs_review"):
            needs_rev += 1
    unlinked = sum(1 for b in balloons if not b.get("linked_to_id"))
    return {
        "characteristics": len(chars),
        "ballooned": ballooned,
        "with_tolerance": with_tol,
        "with_bounds": with_bounds,
        "unlinked_balloons": unlinked,
        "missing_balloons": list(result.get("missing_balloons") or []),
        "needs_review": needs_rev,
    }


def _extract_general_tolerance_lookup(layout: dict[str, Any] | None, tokens: list[dict[str, Any]] | None) -> Any:
    import re
    from inspection.parser import GeneralToleranceLookup, parse_general_tolerance

    texts: list[str] = []
    if layout:
        tb = layout.get("title_block") or {}
        tb_meta = tb.get("metadata") or {}
        if tb_meta.get("general_tolerance") and isinstance(tb_meta["general_tolerance"], dict):
            gt_d = tb_meta["general_tolerance"]
            gt_pre = GeneralToleranceLookup(
                standard=str(gt_d.get("standard") or "Unspecified"),
                iso_class=gt_d.get("iso_class"),
                place_tolerances={int(k): float(v) for k, v in (gt_d.get("place_tolerances") or {}).items()},
                angular_tolerance=float(gt_d["angular_tolerance"]) if gt_d.get("angular_tolerance") is not None else None,
                raw_text=str(gt_d.get("raw_text") or tb_meta.get("general_tolerance_text") or ""),
            )
            if gt_pre.place_tolerances or gt_pre.iso_class or gt_pre.angular_tolerance is not None:
                return gt_pre
        if tb_meta.get("general_tolerance_text"):
            texts.append(str(tb_meta["general_tolerance_text"]))
        if tb.get("general_tolerances"):
            texts.append(str(tb["general_tolerances"]))
        if tb_meta.get("general_tolerances"):
            texts.append(str(tb_meta["general_tolerances"]))
        if tb.get("raw_text"):
            texts.append(str(tb["raw_text"]))
        na_lines = (layout.get("notes_area") or {}).get("raw_lines") or []
        if na_lines:
            texts.extend(str(line) for line in na_lines)
        tb_box = tb.get("bbox")
        if tb_box and tokens:
            tb_toks = [
                str(t.get("text") or "")
                for t in tokens
                if t.get("bbox") and _pt_in_bbox(
                    float(t["bbox"][0]) + float(t["bbox"][2]) / 2.0,
                    float(t["bbox"][1]) + float(t["bbox"][3]) / 2.0,
                    tb_box,
                    pad=12.0,
                )
            ]
            if tb_toks:
                texts.append(" ".join(tb_toks))
    combined_tb = "\n".join(texts)
    if combined_tb:
        combined_tb = re.sub(r"\b[I1l|][S5][O0]\s*2768\b", "ISO 2768", combined_tb, flags=re.IGNORECASE)
        combined_tb = re.sub(r"(?<=\s)#(?=\s*\d)", "±", combined_tb)
        combined_tb = re.sub(r"(?<=\d)\s*\$(?=\s|$)", "°", combined_tb)
    parsed_gt = parse_general_tolerance(combined_tb) if combined_tb.strip() else GeneralToleranceLookup()
    if parsed_gt and (parsed_gt.place_tolerances or parsed_gt.iso_class or parsed_gt.angular_tolerance is not None):
        return parsed_gt
    # Fallback regex for compact tables: "0 PLACE ±1 1 PLACE ±0.5 2 PLACE ±0.25 ANGLE ±2"
    if combined_tb:
        gt = GeneralToleranceLookup(raw_text=combined_tb)
        for m in re.finditer(r"(\d)\s*(?:PLACE|DEC(?:IMAL)?S?)\s*[±\+\-:=#]+\s*(\d+(?:\.\d+)?|\.\d+)", combined_tb, re.IGNORECASE):
            try:
                pv = float(m.group(2))
                if 0.0 < pv <= 5.0:
                    gt.place_tolerances[int(m.group(1))] = pv
            except ValueError:
                pass
        am = re.search(r"\b(?:ANGLES?|ANGULAR|WINKEL)\b\s*[±\+\-:=#]+\s*(\d+(?:\.\d+)?|\.\d+)", combined_tb, re.IGNORECASE)
        if am:
            try:
                av = float(am.group(1))
                if 0.0 < av <= 10.0:
                    gt.angular_tolerance = av
            except ValueError:
                pass
        if gt.angular_tolerance is None:
            parsed_gt_fb = parse_general_tolerance(combined_tb)
            if parsed_gt_fb.iso_class and parsed_gt_fb.angular_tolerance is not None:
                gt.angular_tolerance = parsed_gt_fb.angular_tolerance
                gt.iso_class = gt.iso_class or parsed_gt_fb.iso_class
                gt.standard = gt.standard or parsed_gt_fb.standard
        if gt.place_tolerances or gt.angular_tolerance is not None:
            return gt
    return None


def verify_and_recover_results(
    validated_result: dict[str, Any],
    detected_items: list[dict[str, Any]] | None = None,
    tokens: list[dict[str, Any]] | None = None,
    layout: dict[str, Any] | None = None,
    gray: Any = None,
    *,
    image_clarity: dict[str, Any] | None = None,
    default_unit: str = "mm",
    project_id: str = "default",
    budget: Any = None,
) -> dict[str, Any]:
    """Second-pass verification before rendering or UI display to catch & recover missing values."""
    import re
    import numpy as np
    from inspection.parser import parse_dimension

    _ = detected_items
    step1_counts = _count_verification_stats(validated_result)
    chars: list[dict[str, Any]] = list(validated_result.get("characteristics") or [])
    ref_items: list[dict[str, Any]] = list(validated_result.get("reference_items") or [])
    balloons: list[dict[str, Any]] = list(validated_result.get("balloons") or [])
    datum_links: list[dict[str, Any]] = list(validated_result.get("datum_links") or [])
    notes: list[dict[str, Any]] = list(validated_result.get("notes") or [])

    recovered: dict[str, Any] = {
        "split_tolerances_merged": 0,
        "unlinked_balloons_linked": 0,
        "general_tolerances_applied": 0,
        "units_backfilled": 0,
        "bounds_backfilled": 0,
        "vlm_crops_recovered": 0,
        "actions": [],
    }

    # Resolve drawing unit and general tolerance table from layout / title block
    tb = (layout or {}).get("title_block") or {}
    tb_units = str((tb.get("metadata") or {}).get("units") or tb.get("units") or "").strip().lower()
    inferred_unit = "in" if tb_units in ("in", "inch", "inches") else ("mm" if tb_units in ("mm", "millimeter", "millimeters") else default_unit)
    gt_lookup = _extract_general_tolerance_lookup(layout, tokens)
    # Zero-cost OCR fallback when title-block decimal tolerances ('±1', '±0.5', '±0.25', '±2°') are vector-stroked!
    gt_incomplete = (
        gt_lookup is None
        or (not gt_lookup.iso_class and len(gt_lookup.place_tolerances or {}) < 3)
    )
    if gt_incomplete and gray is not None and getattr(gray, "size", 0) > 0:
        try:
            from inspection.general_tol_ocr import recover_general_tolerance_from_image
            from inspection.parser import GeneralToleranceLookup

            rec_gt = recover_general_tolerance_from_image(gray, layout, tokens)
            if rec_gt:
                merged_places: dict[int, float] = dict(gt_lookup.place_tolerances if gt_lookup else {})
                for k_s, v_f in (rec_gt.get("place_tolerances") or {}).items():
                    merged_places[int(k_s)] = float(v_f)
                ang_t = rec_gt.get("angular_tolerance")
                if ang_t is None and gt_lookup is not None:
                    ang_t = gt_lookup.angular_tolerance
                raw_gt_txt = str(rec_gt.get("raw_text") or (gt_lookup.raw_text if gt_lookup else ""))
                gt_lookup = GeneralToleranceLookup(
                    standard=str(rec_gt.get("standard") or "Decimal Place General Tolerance"),
                    iso_class=gt_lookup.iso_class if gt_lookup else None,
                    place_tolerances=merged_places,
                    angular_tolerance=float(ang_t) if ang_t is not None else None,
                    raw_text=raw_gt_txt,
                )
                if isinstance(layout, dict):
                    tb_d = layout.setdefault("title_block", {})
                    tb_m = tb_d.setdefault("metadata", {})
                    tb_m["general_tolerance"] = {
                        "standard": gt_lookup.standard,
                        "iso_class": gt_lookup.iso_class,
                        "place_tolerances": {str(k): v for k, v in merged_places.items()},
                        "angular_tolerance": gt_lookup.angular_tolerance,
                        "raw_text": raw_gt_txt,
                        "source": rec_gt.get("source"),
                    }
                    tb_m["general_tolerance_text"] = raw_gt_txt
                    tb_m["general_tolerance_status"] = "applied"
                recovered["actions"].append(f"Recovered general tolerance from title-block OCR: {raw_gt_txt}")
        except Exception as _gt_exc:
            logger.debug("General tolerance OCR recovery skipped: %s", _gt_exc)

    # Fix inverted multiplier prefix ('Ø2X 70.0' -> '2X Ø70.0') before re-parsing/merging
    for c_fix in chars:
        t_orig = str(c_fix.get("text") or "").strip()
        m_inv = re.fullmatch(r"[Øø⌀]\s*(\d+\s*[xX×])\s*(\d+(?:\.\d+)?(?:\s*[±+\-].*)?)", t_orig)
        if m_inv:
            fixed_t = f"{m_inv.group(1).upper()} Ø{m_inv.group(2)}"
            re_inv = parse_dimension(fixed_t, default_unit=inferred_unit, general_tolerance=gt_lookup)
            if re_inv is not None:
                c_fix["text"] = fixed_t
                c_fix["parsed"] = re_inv
                c_fix["cls"] = "diameter_dim"
                recovered["actions"].append(f"Normalized '{t_orig}' -> '{fixed_t}'")

    # Pass A0: Merge vertically stacked limit-form pairs (e.g. '32.61' over '32.35', 'Ø75.25' over '74.75',
    # '2X 8.43' over '8.17', '2X R0.75' over '0.25', '4X R1.75' over '1.25', '2X Ø70.0' over '69.5',
    # '41.0°' over '39.0°', '21.0°' over '19.0°')
    def _is_plain_limit_half(item_x: dict[str, Any], allow_prefix: bool = False) -> tuple[float, int, str, bool] | None:
        if item_x.get("in_ignored_view") or item_x.get("cls") not in ("linear_dim", "diameter_dim", "radius_dim", "angle_dim"):
            return None
        px = item_x.get("parsed") or {}
        if px.get("is_reference") or px.get("kind") == "REFERENCE":
            return None
        if px.get("limit_form") or str(px.get("note") or "").lower().startswith("limit form"):
            return None
        # Allow missing tol OR general-tolerance-assumed tol (no explicit ± on the line itself!)
        tx_raw = str(item_x.get("original_value") or item_x.get("text") or "").strip()
        if any(s in tx_raw for s in ("±", "+", "/", '"')):
            return None
        if allow_prefix:
            m_lim = re.fullmatch(r"(?:(\d+)\s*[xX×]\s*)?(SØ|SR|CR|□|⌒|[Øø⌀R])?\s*(\d+[.,]\d+|\d+)\s*(°)?\s*", tx_raw, re.I)
            if not m_lim:
                return None
            qty_x = int(m_lim.group(1) or 1)
            sym_x = str(m_lim.group(2) or "")
            if sym_x in ("ø", "⌀"):
                sym_x = "Ø"
            val_s = m_lim.group(3).replace(",", ".")
            is_deg_x = bool(m_lim.group(4)) or item_x.get("cls") == "angle_dim"
        else:
            if any(s in tx_raw for s in ("x", "X", "×")):
                return None
            m_lim = re.fullmatch(r"(SØ|SR|CR|□|⌒|[Øø⌀R])?\s*(\d+[.,]\d+|\d+)\s*(°)?\s*", tx_raw, re.I)
            if not m_lim:
                return None
            qty_x = 1
            sym_x = str(m_lim.group(1) or "")
            if sym_x in ("ø", "⌀"):
                sym_x = "Ø"
            val_s = m_lim.group(2).replace(",", ".")
            is_deg_x = bool(m_lim.group(3)) or item_x.get("cls") == "angle_dim"
        try:
            v_f = float(val_s)
            return (v_f, qty_x, sym_x, is_deg_x) if v_f > 0 else None
        except ValueError:
            return None

    limit_drop_ids: set[str] = set()
    for i_u in range(len(chars)):
        top = chars[i_u]
        if top.get("id") in limit_drop_ids:
            continue
        top_info = _is_plain_limit_half(top, allow_prefix=True)
        if top_info is None:
            continue
        vt, top_qty, top_sym, top_deg = top_info
        bb_t = top.get("bbox")
        if not isinstance(bb_t, (list, tuple)) or len(bb_t) < 4:
            continue
        tx0, ty0, tw, th = [float(v) for v in bb_t[:4]]
        best_j = None
        best_dy = float("inf")
        for j_l in range(len(chars)):
            if j_l == i_u or chars[j_l].get("id") in limit_drop_ids:
                continue
            bot = chars[j_l]
            bot_info = _is_plain_limit_half(bot, allow_prefix=(top_qty == 1))
            if bot_info is None:
                continue
            vb, bot_qty, bot_sym, bot_deg = bot_info
            if abs(vt - vb) <= 1e-6:
                continue
            if top_deg != bot_deg:
                continue
            # Never merge two items that already belong to DIFFERENT existing balloons (e.g. #18 '0.46' vs #19 'R0.5')
            _tb_num = top.get("balloon_number")
            _bb_num = bot.get("balloon_number")
            if _tb_num is not None and _bb_num is not None and str(_tb_num).strip() != str(_bb_num).strip():
                continue
            # Never merge a radius ('R') with a non-radius linear dimension (e.g. '0.46' + 'R0.5' != 'R0.46-0.5')
            top_is_rad = (top_sym == "R" or top.get("cls") == "radius_dim")
            bot_is_rad = (bot_sym == "R" or bot.get("cls") == "radius_dim")
            if top_is_rad != bot_is_rad:
                continue
            # Small radii (e.g. R0.75/0.25, R0.50/0.20, R1.75/1.25) and angles (41/39, 21/19, 25/15) legitimately exceed 15% spread
            is_rad_pair = top_is_rad and bot_is_rad
            max_rel_diff = 0.72 if is_rad_pair else (0.45 if top_deg else 0.15)
            if abs(vt - vb) > max_rel_diff * max(vt, vb):
                continue
            if top_qty > 1 and bot_qty > 1 and top_qty != bot_qty:
                continue
            bb_b = bot.get("bbox")
            if not isinstance(bb_b, (list, tuple)) or len(bb_b) < 4:
                continue
            bx0, by0, bw, bh = [float(v) for v in bb_b[:4]]
            ov_x = min(tx0 + tw, bx0 + bw) - max(tx0, bx0)
            if ov_x < 0.45 * min(tw, bw):
                continue
            dy = by0 - ty0
            if 0.25 * min(th, bh) <= dy <= 1.35 * max(th, bh) and dy < best_dy:
                best_dy = dy
                best_j = j_l
        if best_j is None:
            continue
        bot = chars[best_j]
        bot_info = _is_plain_limit_half(bot, allow_prefix=(top_qty == 1))
        assert bot_info is not None
        vb, bot_qty, bot_sym, bot_deg = bot_info
        hi, lo = (vt, vb) if vt > vb else (vb, vt)
        mid = round(0.5 * (hi + lo), 6)
        half_tol = round(0.5 * (hi - lo), 6)
        eff_qty = top_qty if top_qty > 1 else bot_qty
        is_ang = top_deg or bot_deg
        is_rad = (not is_ang) and (top_sym == "R" or bot_sym == "R" or top.get("cls") == "radius_dim" or bot.get("cls") == "radius_dim")
        is_dia = (not is_ang) and (not is_rad) and (top_sym == "Ø" or bot_sym == "Ø" or top.get("cls") == "diameter_dim" or bot.get("cls") == "diameter_dim")
        sym = "R" if is_rad else ("Ø" if is_dia else "")
        deg_suf = "°" if is_ang else ""
        qty_prefix = f"{eff_qty}X " if eff_qty > 1 else ""
        merged_txt = f"{qty_prefix}{sym}{lo:g}-{hi:g}{deg_suf}"
        bb_b = bot["bbox"]
        nx0 = int(round(min(tx0, float(bb_b[0]))))
        ny0 = int(round(min(ty0, float(bb_b[1]))))
        nx1 = int(round(max(tx0 + tw, float(bb_b[0]) + float(bb_b[2]))))
        ny1 = int(round(max(ty0 + th, float(bb_b[1]) + float(bb_b[3]))))
        top["cls"] = "angle_dim" if is_ang else ("radius_dim" if is_rad else ("diameter_dim" if is_dia else "linear_dim"))
        top["text"] = merged_txt
        top["original_value"] = merged_txt
        top["bbox"] = [nx0, ny0, max(1, nx1 - nx0), max(1, ny1 - ny0)]
        top["parsed"] = {
            **dict(top.get("parsed") or {}),
            "qty": eff_qty,
            "type": "angle" if is_ang else ("radius" if is_rad else ("diameter" if is_dia else "linear")),
            "nominal": mid,
            "tol_plus": half_tol,
            "tol_minus": half_tol,
            "min": round(lo, 6),
            "max": round(hi, 6),
            "unit": "deg" if is_ang else str((top.get("parsed") or {}).get("unit") or inferred_unit),
            "limit_form": True,
            "tolerance_source": "limit_form",
            "note": f"limit form {lo:g}/{hi:g}",
        }
        # Inherit existing balloon ownership from bottom half if top half lacked one
        if top.get("balloon_number") is None and bot.get("balloon_number") is not None:
            top["balloon_number"] = bot["balloon_number"]
            top["balloon_numbers"] = list(bot.get("balloon_numbers") or [bot["balloon_number"]])
            top["balloon_source"] = bot.get("balloon_source")
            top["balloon_bbox"] = bot.get("balloon_bbox")
        top["validation_flags"] = [
            f for f in (top.get("validation_flags") or [])
            if f not in ("tolerance_missing", "tolerance_exceeds_nominal", "ocr_channel_conflict")
        ]
        limit_drop_ids.add(str(bot.get("id")))
        recovered["split_tolerances_merged"] += 1
        recovered["actions"].append(f"Merged stacked limit pair -> {merged_txt}")
    if limit_drop_ids:
        chars = [c for c in chars if str(c.get("id")) not in limit_drop_ids]

    # Pass A: Merge ink-bridged split tolerances (e.g. "31" + [± ink] + "0.2" -> "31 ± 0.2")
    bare_tol_re = re.compile(r"^(?:\d+(?:\.\d+)?|\.\d+)$")
    balloon_by_id = {str(b.get("id")): b for b in balloons if b.get("id")}
    if gray is not None and getattr(gray, "size", 0) > 0 and len(chars) >= 2:
        gh, gw = int(gray.shape[0]), int(gray.shape[1])
        chars_sorted = sorted(chars, key=lambda c: (float((c.get("bbox") or [0, 0, 0, 0])[1]), float((c.get("bbox") or [0, 0, 0, 0])[0])))
        removed_ids: set[str] = set()
        for left in chars_sorted:
            lid = str(left.get("id") or "")
            if lid in removed_ids:
                continue
            lp = left.get("parsed") or {}
            l_kind = str(lp.get("kind") or "").upper()
            if l_kind in ("GDT", "THREAD", "SURFACE_FINISH", "NOTE", "DATUM", "REFERENCE"):
                continue
            if lp.get("nominal") is None or lp.get("tol_plus") is not None or lp.get("tol_minus") is not None:
                continue
            lb = left.get("bbox") or [0, 0, 0, 0]
            lx, ly, lw_b, lh_b = [float(v) for v in lb[:4]]
            lcy = ly + lh_b / 2.0

            best_right: dict[str, Any] | None = None
            best_dx = 1e9
            for right in chars_sorted:
                if right is left:
                    continue
                rid = str(right.get("id") or "")
                if rid in removed_ids:
                    continue
                r_txt = str(right.get("text") or "").strip()
                if not bare_tol_re.match(r_txt):
                    continue
                try:
                    tol_val = float(r_txt)
                except ValueError:
                    continue
                if not (0.0 < tol_val <= 5.0):
                    continue
                rp = right.get("parsed") or {}
                if rp.get("tol_plus") is not None or rp.get("tol_minus") is not None:
                    continue
                # Avoid merging two independent explicitly-linked balloons unless unballooned, auto-added, or nearest fallback
                l_bnum = left.get("balloon_number")
                r_bnum = right.get("balloon_number")
                l_is_auto = str(left.get("balloon_source") or "") in ("auto", "added")
                r_is_auto = str(right.get("balloon_source") or "") in ("auto", "added")
                if l_bnum is not None and r_bnum is not None and str(l_bnum) != str(r_bnum):
                    if str(right.get("association_method") or "") != "nearest" and not r_is_auto and not l_is_auto:
                        continue

                rb = right.get("bbox") or [0, 0, 0, 0]
                rx, ry, rw_b, rh_b = [float(v) for v in rb[:4]]
                rcy = ry + rh_b / 2.0
                dx = rx - (lx + lw_b)
                if abs(rcy - lcy) > max(14.0, 0.55 * max(lh_b, rh_b)):
                    continue
                if not (6.0 <= dx <= max(75.0, 1.6 * max(lh_b, rh_b))):
                    continue

                x0 = max(0, int(round(lx + lw_b)))
                x1 = min(gw, int(round(rx)))
                y0 = max(0, int(round(min(ly, ry))))
                y1 = min(gh, int(round(max(ly + lh_b, ry + rh_b))))
                if x1 - x0 < 5 or y1 - y0 < 5:
                    continue
                gap = gray[y0:y1, x0:x1]
                ink = int(np.sum(gap < 200))
                ratio = ink / max(1, (x1 - x0) * (y1 - y0))
                mid = gap[:, max(0, (x1 - x0) // 6):min(x1 - x0, (5 * (x1 - x0)) // 6)]
                if ink >= 25 and 0.02 <= ratio <= 0.45 and getattr(mid, "size", 0) > 0 and bool(np.any(mid < 200)):
                    if dx < best_dx:
                        best_dx = dx
                        best_right = right

            if best_right is not None:
                merged_raw = f"{str(left.get('text') or '').strip()} ± {str(best_right.get('text') or '').strip()}"
                unit_l = str(lp.get("unit") or inferred_unit)
                new_parsed = parse_dimension(merged_raw, default_unit=unit_l, general_tolerance=gt_lookup)
                rb = best_right.get("bbox") or [0, 0, 0, 0]
                nx0 = int(round(min(lx, float(rb[0]))))
                ny0 = int(round(min(ly, float(rb[1]))))
                nx1 = int(round(max(lx + lw_b, float(rb[0]) + float(rb[2]))))
                ny1 = int(round(max(ly + lh_b, float(rb[1]) + float(rb[3]))))
                left["text"] = merged_raw
                left["bbox"] = [nx0, ny0, max(1, nx1 - nx0), max(1, ny1 - ny0)]
                left["parsed"] = new_parsed
                left["validation_flags"] = [f for f in (left.get("validation_flags") or []) if f != "tolerance_missing"]

                # Preserve real existing balloon ownership cleanly over temporary auto balloons
                r_bnum = best_right.get("balloon_number")
                r_src = best_right.get("balloon_source")
                r_method = str(best_right.get("association_method") or "")
                l_is_auto = str(left.get("balloon_source") or "") in ("auto", "added")
                r_is_auto = str(r_src or "") in ("auto", "added")
                rid = str(best_right.get("id") or "")
                lid_item = str(left.get("id") or "")
                if (left.get("balloon_number") is None or l_is_auto) and r_bnum is not None and not r_is_auto:
                    if l_is_auto:
                        balloons = [
                            b for b in balloons
                            if not (str(b.get("linked_to_id") or "") == lid_item and str(b.get("balloon_source") or "") in ("auto", "added"))
                        ]
                    left["balloon_number"] = r_bnum
                    left["balloon_source"] = r_src
                    left["association_method"] = r_method or "step2_merge"
                    for b in balloons:
                        if str(b.get("linked_to_id") or "") == rid:
                            b["linked_to_id"] = left.get("id")
                elif r_bnum is not None and r_is_auto:
                    balloons = [
                        b for b in balloons
                        if not (str(b.get("linked_to_id") or "") == rid and str(b.get("balloon_source") or "") in ("auto", "added"))
                    ]
                elif r_bnum is not None and r_method == "nearest":
                    # Release mistakenly-stolen nearest balloon so Pass B can relink it to its actual row
                    for b in balloons:
                        if str(b.get("linked_to_id") or "") == rid:
                            b["linked_to_id"] = None
                            b["association_method"] = None

                removed_ids.add(rid)
                recovered["split_tolerances_merged"] += 1
                recovered["actions"].append(f"Merged split tolerance: {merged_raw}")

        if removed_ids:
            chars = [c for c in chars if str(c.get("id") or "") not in removed_ids]

    # Pass B: Relink unlinked balloons & promote blocked same-row reference items (skip BOM/legend/title/ignored regions)
    char_by_id = {str(c.get("id")): c for c in chars if c.get("id")}
    linked_note_ids = {str(n.get("id")) for n in notes if n.get("id")}
    newly_linked_bnums: set[str] = set()
    skip_regions: list[list[Any]] = []
    if layout:
        for key in ("title_block", "revision_table", "legend", "part_table", "notes_area"):
            reg = layout.get(key)
            if isinstance(reg, dict) and reg.get("bbox"):
                skip_regions.append(reg["bbox"])
        for v in layout.get("views") or []:
            if v.get("ignore_for_inspection") and v.get("bbox"):
                skip_regions.append(v["bbox"])

    for b in balloons:
        lid = str(b.get("linked_to_id") or "")
        if lid and (lid in char_by_id or lid in linked_note_ids):
            continue
        bb = b.get("bbox") or [0, 0, 0, 0]
        bx, by, bw_b, bh_b = [float(v) for v in bb[:4]]
        bcx, bcy = bx + bw_b / 2.0, by + bh_b / 2.0
        if any(_pt_in_bbox(bcx, bcy, reg, pad=max(20.0, bw_b * 0.6)) for reg in skip_regions):
            continue

        # 1. Try unballooned characteristic (or replace temporary auto-added balloon) on the same horizontal row (both left & right)
        best_target: dict[str, Any] | None = None
        best_score = 1e9
        best_from_ref = False
        b_is_existing = str(b.get("balloon_source") or "existing") not in ("auto", "added")

        def _has_horiz_leader_ink(t_box: list[float]) -> bool:
            if gray is None or getattr(gray, "size", 0) == 0:
                return False
            gh_i, gw_i = int(gray.shape[0]), int(gray.shape[1])
            tx_i, ty_i, tw_i, th_i = [float(v) for v in t_box[:4]]
            tcy_i = ty_i + th_i / 2.0
            cx0_i = max(0, int(bx + bw_b if tx_i >= bx else tx_i + tw_i))
            cx1_i = min(gw_i, int(tx_i if tx_i >= bx else bx))
            cy0_i = max(0, int(min(bcy, tcy_i) - max(6.0, 0.35 * bh_b)))
            cy1_i = min(gh_i, int(max(bcy, tcy_i) + max(6.0, 0.35 * bh_b)))
            if cx1_i <= cx0_i + 6 or cy1_i <= cy0_i:
                return False
            return float(np.mean(np.any(gray[cy0_i:cy1_i, cx0_i:cx1_i] < 185, axis=0))) >= 0.50

        for c in chars:
            c_bnum = c.get("balloon_number")
            c_is_auto = str(c.get("balloon_source") or "") in ("auto", "added")
            if c_bnum is not None and not (b_is_existing and c_is_auto):
                continue
            cb = c.get("bbox") or [0, 0, 0, 0]
            cx, cy, cw_b, ch_b = [float(v) for v in cb[:4]]
            ccx, ccy = cx + cw_b / 2.0, cy + ch_b / 2.0
            dy = abs(ccy - bcy)
            gap_h = max(cx - (bx + bw_b), bx - (cx + cw_b))
            max_h_dir = max(260.0, 4.5 * bw_b)
            if dy <= max(26.0, 0.95 * max(bh_b, ch_b)) and (
                -16.0 <= gap_h <= max_h_dir or (max_h_dir < gap_h <= 620.0 and _has_horiz_leader_ink(cb))
            ):
                score = dy * 2.5 + max(0.0, gap_h) * 0.35 + (15.0 if c_is_auto else 0.0)
                if score < best_score:
                    best_score = score
                    best_target = c
                    best_from_ref = False

        # 2. If none found, promote an unlinked same-row reference item (both left & right, e.g. "(25.4)" opposite balloon 16)
        if best_target is None:
            for r in ref_items:
                if r.get("balloon_number") is not None:
                    continue
                rb = r.get("bbox") or [0, 0, 0, 0]
                rx, ry, rw_b, rh_b = [float(v) for v in rb[:4]]
                rcx, rcy = rx + rw_b / 2.0, ry + rh_b / 2.0
                dy = abs(rcy - bcy)
                gap_r = max(rx - (bx + bw_b), bx - (rx + rw_b))
                # Never promote a tall vertical parenthesized reference dimension across a gap without horizontal leader ink
                is_tall_vert_r = rh_b > max(2.2 * bh_b, 1.4 * rw_b)
                if is_tall_vert_r and gap_r > 14.0 and not _has_horiz_leader_ink(rb):
                    continue
                # Never promote across another balloon sitting between b and r
                span_x0 = min(bx + bw_b, rx + rw_b) if gap_r > 0 else min(bx, rx)
                span_x1 = max(bx, rx) if gap_r > 0 else max(bx + bw_b, rx + rw_b)
                if any(
                    ob is not b
                    and isinstance(ob.get("bbox"), (list, tuple)) and len(ob["bbox"]) >= 4
                    and (span_x0 - 4.0) <= (float(ob["bbox"][0]) + float(ob["bbox"][2]) / 2.0) <= (span_x1 + 4.0)
                    and abs((float(ob["bbox"][1]) + float(ob["bbox"][3]) / 2.0) - bcy) <= max(28.0, 1.8 * bh_b)
                    for ob in balloons
                ):
                    continue
                max_r_dir = max(180.0, 4.5 * bw_b)
                if dy <= max(22.0, 0.90 * max(bh_b, rh_b)) and (
                    -10.0 <= gap_r <= max_r_dir or (max_r_dir < gap_r <= 560.0 and _has_horiz_leader_ink(rb))
                ):
                    score = dy * 2.5 + max(0.0, gap_r) * 0.35
                    if score < best_score:
                        best_score = score
                        best_target = r
                        best_from_ref = True

        if best_target is not None:
            if best_from_ref:
                ref_items = [r for r in ref_items if r is not best_target]
                best_target.setdefault("parsed", {})["is_reference"] = False
                if best_target["parsed"].get("kind") == "REFERENCE":
                    best_target["parsed"]["kind"] = "LINEAR"
                chars.append(best_target)
            elif str(best_target.get("balloon_source") or "") in ("auto", "added"):
                bt_id = str(best_target.get("id") or "")
                balloons = [
                    bb_item for bb_item in balloons
                    if not (str(bb_item.get("linked_to_id") or "") == bt_id and str(bb_item.get("balloon_source") or "") in ("auto", "added"))
                ]
            best_target["balloon_number"] = b.get("balloon_number")
            if not best_target.get("balloon_numbers"):
                best_target["balloon_numbers"] = [b.get("balloon_number")]
            if not best_target.get("balloon_bbox") and b.get("bbox"):
                best_target["balloon_bbox"] = list(b["bbox"])
            best_target["balloon_source"] = b.get("balloon_source") or "existing"
            best_target["association_method"] = "step2_recovery"
            best_target["include_in_report"] = True
            b["linked_to_id"] = best_target.get("id")
            b["association_method"] = "step2_recovery"
            char_by_id[str(best_target.get("id"))] = best_target
            newly_linked_bnums.add(str(b.get("balloon_number")))
            recovered["unlinked_balloons_linked"] += 1
            recovered["actions"].append(f"Linked balloon #{b.get('balloon_number')} -> {best_target.get('text')}")

    # Pass D: Batched Gemini 3.5 Flash-Lite crop recovery on flagged/unclear items (1 batched call per 10 items)
    if gray is not None and getattr(gray, "size", 0) > 0:
        try:
            from app.gemini_client import vision_enabled
            from inspection.ai_assist import recover_callout_crops_batch_with_gemini

            if vision_enabled():
                _vlm_trigger_flags = {
                    "unrecognised_gdt_symbol",
                    "dual_unit_mismatch",
                    "invalid_limits",
                    "possible_missed_callout",
                    "tolerance_exceeds_nominal",
                    "out_of_size_range",
                    "gdt_symbol_unverified",
                    "number_inferred_from_sequence",
                }
                clarity_bad = bool(image_clarity and image_clarity.get("is_clear") is False)
                gh_d, gw_d = int(gray.shape[0]), int(gray.shape[1])
                _bare_pill_re = re.compile(r"^\d{1,3}(?:[\-./]\d{1,2}|[A-HJ-NP-Za-hj-np-z])?$")

                def _needs_vlm_crop(c_item: dict[str, Any]) -> bool:
                    txt_c = str(c_item.get("text") or "").strip()
                    # Skip bare balloon-number pills (e.g. "8", "9", "11-1") that leaked into not_ballooned
                    if c_item.get("balloon_number") is None and _bare_pill_re.fullmatch(txt_c):
                        return False
                    fls = set(c_item.get("validation_flags") or [])
                    if fls & _vlm_trigger_flags:
                        return True
                    if any(ch in txt_c for ch in ("'", "*", ":")):
                        return True
                    is_raster_sheet = not any(t.get("source") == "pymupdf" for t in (tokens or []))
                    # Always verify raster GD&T frames with Gemini so ↗ runout / ⟂ / ◎ are never confused with ▱ or //
                    if is_raster_sheet and c_item.get("cls") == "gdt_frame":
                        return True
                    # Also verify raster linear/diameter ± callouts >= 5mm where OCR often drops or hallucinates Ø,
                    # and small tolerance_missing raster values <= 25 that may be Ra/Rz surface roughness (e.g. 1.6√)
                    p_c = c_item.get("parsed") or {}
                    nom_c = p_c.get("nominal")
                    if c_item.get("cls") in ("linear_dim", "diameter_dim") and nom_c is not None and float(nom_c) >= 5.0 and (p_c.get("tol_plus") is not None or p_c.get("tol_minus") is not None):
                        return True
                    if is_raster_sheet and "tolerance_missing" in fls and nom_c is not None and float(nom_c) <= 25.0:
                        return True
                    if "tolerance_missing" in fls and float(c_item.get("confidence", 1.0) or 1.0) < 0.85:
                        return True
                    if clarity_bad and bool(c_item.get("needs_review")):
                        return True
                    return False

                def _vlm_priority(c_item: dict[str, Any]) -> tuple[int, int]:
                    fls = set(c_item.get("validation_flags") or [])
                    txt_c = str(c_item.get("text") or "")
                    if fls & {"out_of_size_range", "tolerance_exceeds_nominal", "invalid_limits", "non_positive_nominal", "unrecognised_gdt_symbol", "possible_missed_callout"} or any(ch in txt_c for ch in ("'", "*", ":")):
                        return (0, 0)
                    if c_item.get("cls") == "gdt_frame" or "gdt_symbol_unverified" in fls:
                        return (1, 0)
                    return (2, 0)

                vlm_targets = sorted(
                    (
                        c for c in chars
                        if _needs_vlm_crop(c)
                        and isinstance(c.get("bbox"), (list, tuple))
                        and len(c["bbox"]) >= 4
                    ),
                    key=_vlm_priority,
                )[:18]

                if vlm_targets:
                    batch_entries: list[dict[str, Any]] = []
                    items_by_key: dict[str, dict[str, Any]] = {}
                    for idx_t, item in enumerate(vlm_targets, 1):
                        bx, by, bw_c, bh_c = [float(v) for v in item["bbox"][:4]]
                        px = 8 if item.get("cls") == "gdt_frame" else (max(36, int(round(0.55 * bw_c))) if bw_c >= bh_c else max(20, int(round(0.45 * bw_c))))
                        py = 4 if item.get("cls") == "gdt_frame" else max(18, int(round(0.55 * bh_c)))
                        cx0 = max(0, int(round(bx)) - px)
                        cy0 = max(0, int(round(by)) - py)
                        cx1 = min(gw_d, int(round(bx + bw_c)) + px)
                        cy1 = min(gh_d, int(round(by + bh_c)) + py)
                        key = str(item.get("id") or f"ITEM_{idx_t}")
                        items_by_key[key] = item
                        batch_entries.append({
                            "item_key": key,
                            "crop_gray": gray[cy0:cy1, cx0:cx1],
                            "ocr_text": str(item.get("text") or ""),
                            "ocr_parsed": item.get("parsed") or {},
                        })

                    batch_res = recover_callout_crops_batch_with_gemini(
                        batch_entries,
                        default_unit=inferred_unit,
                        project_id=project_id,
                        budget=budget,
                    )
                    for key, res in batch_res.items():
                        item = items_by_key.get(key)
                        if item is None:
                            continue
                        item["ai_provenance"] = res["provenance"]
                        if res.get("shadow_only"):
                            continue
                        xchk = res.get("cross_check") or {}
                        _stale_flags = {
                            "out_of_size_range",
                            "tolerance_missing",
                            "non_positive_nominal",
                            "invalid_limits",
                            "gdt_symbol_unverified",
                            "gdt_missing_datum",
                            "dual_unit_mismatch",
                        }

                        def _apply_repaired(it_obj: dict[str, Any], new_txt: str, new_p: dict[str, Any]) -> None:
                            it_obj["text"] = new_txt
                            it_obj["parsed"] = new_p
                            it_obj["validation_flags"] = [f for f in (it_obj.get("validation_flags") or []) if f not in _stale_flags]
                            v_kind = str(new_p.get("kind") or "").upper()
                            v_type = str(new_p.get("type") or "").lower()
                            if v_kind == "GDT":
                                it_obj["cls"] = "gdt_frame"
                            elif v_kind == "SURFACE_FINISH":
                                it_obj["cls"] = "surface_finish"
                            elif v_type in ("diameter", "radius", "angle", "chamfer", "linear"):
                                it_obj["cls"] = f"{v_type}_dim"

                        if xchk.get("agreed") and xchk.get("merged_parsed"):
                            _apply_repaired(item, xchk["vlm_reading"], xchk["merged_parsed"])
                            item["needs_review"] = bool(xchk.get("needs_review"))
                            recovered["vlm_crops_recovered"] += 1
                            recovered["actions"].append(f"VLM+OCR agreed crop recovery: {item['text']}")
                        elif xchk.get("cross_check_status") == "vlm_repaired_ocr_needs_review" and xchk.get("merged_parsed"):
                            _apply_repaired(item, xchk["vlm_reading"], xchk["merged_parsed"])
                            item["needs_review"] = True
                            item.setdefault("validation_messages", [])
                            msg = f"VLM repaired garbled OCR ({xchk.get('ocr_reading')} -> {xchk.get('vlm_reading')}) — review required"
                            if msg not in item["validation_messages"]:
                                item["validation_messages"].append(msg)
                            recovered["vlm_crops_recovered"] += 1
                            recovered["actions"].append(msg)
                        elif (
                            res.get("vlm", {}).get("status") == "ok"
                            and float(res.get("vlm", {}).get("confidence") or 0.0) >= 0.88
                            and xchk.get("vlm_parsed")
                            and not xchk.get("hard_flags")
                        ):
                            # Handle Ø added/removed by VLM when numeric value matched OCR (e.g. "34±0,2" -> "Ø34±0,2" or "Ø49,5±0,2" -> "49,5±0,2")
                            old_cls = item.get("cls")
                            _apply_repaired(item, xchk["vlm_reading"], xchk["vlm_parsed"])
                            item["needs_review"] = True
                            item.setdefault("validation_messages", [])
                            msg = f"VLM corrected callout ({old_cls}: {xchk.get('ocr_reading')} -> {item['cls']}: {xchk.get('vlm_reading')}) — review required"
                            if msg not in item["validation_messages"]:
                                item["validation_messages"].append(msg)
                            recovered["vlm_crops_recovered"] += 1
                            recovered["actions"].append(msg)
                        else:
                            item["needs_review"] = True
                            item.setdefault("validation_messages", [])
                            msg = f"OCR ({xchk.get('ocr_reading')}) vs VLM ({xchk.get('vlm_reading')}) disagree — review required"
                            if msg not in item["validation_messages"]:
                                item["validation_messages"].append(msg)
        except Exception as exc:
            logger.debug("Gemini Pass D crop recovery skipped: %s", exc)

    # Pass C: Backfill missing units, general tolerances, and min/max bounds AFTER Pass D crop recovery
    for c in chars:
        p = dict(c.get("parsed") or {})
        kind = str(p.get("kind") or "").upper()
        if not p.get("unit") and kind not in ("NOTE", "DATUM", "ANGLE", "SURFACE_FINISH"):
            p["unit"] = inferred_unit
            recovered["units_backfilled"] += 1
        unit_c = str(p.get("unit") or inferred_unit)
        nom = p.get("nominal")
        p_note_l = str(p.get("note") or "").lower()
        is_gen_tol_only = "general tolerance" in p_note_l or str(p.get("tolerance_source") or "") == "general_tol_table"
        needs_gt_apply = (
            (p.get("tol_plus") is None and p.get("tol_minus") is None)
            or (is_gen_tol_only and not p.get("limit_form"))
        )
        if (
            gt_lookup is not None
            and nom is not None
            and needs_gt_apply
            and kind in ("DIMENSION", "LINEAR", "DIAMETER", "RADIUS", "CHAMFER", "ANGLE")
            and not p.get("is_reference")
        ):
            re_p = parse_dimension(str(c.get("text") or ""), default_unit=unit_c, general_tolerance=gt_lookup)
            old_tp, old_tm = p.get("tol_plus"), p.get("tol_minus")
            if re_p is not None and (re_p.get("tol_plus") is not None or re_p.get("tol_minus") is not None):
                if (old_tp is None and old_tm is None) or (re_p.get("tol_plus") != old_tp or re_p.get("tol_minus") != old_tm):
                    p.update(re_p)
                    p["tolerance_source"] = "general_tol_table"
                    recovered["general_tolerances_applied"] += 1
                    c["validation_flags"] = [
                        f for f in (c.get("validation_flags") or [])
                        if f not in ("tolerance_missing", "tolerance_exceeds_nominal")
                    ]
        if nom is not None and p.get("tol_plus") is not None and p.get("tol_minus") is not None:
            if p.get("min") is None:
                p["min"] = round(float(nom) - float(p["tol_minus"]), 6)
                recovered["bounds_backfilled"] += 1
            if p.get("max") is None:
                p["max"] = round(float(nom) + float(p["tol_plus"]), 6)
                recovered["bounds_backfilled"] += 1
        c["parsed"] = p

    any_recovered = any(
        recovered[k] > 0
        for k in ("split_tolerances_merged", "unlinked_balloons_linked", "general_tolerances_applied", "units_backfilled", "bounds_backfilled", "vlm_crops_recovered")
    )

    is_fresh_mode = bool(
        validated_result.get("existing_balloons_ignored")
        or any(str(c.get("association_method") or "") == "fresh_numbered" for c in chars)
    )
    if is_fresh_mode and recovered["split_tolerances_merged"] > 0:
        next_fresh = 1
        for grp, is_note_grp in ((chars, False), (ref_items, False), (notes, True)):
            for item_f in grp:
                item_f["balloon_number"] = next_fresh
                item_f["balloon_numbers"] = [next_fresh]
                item_f["balloon_source"] = "auto"
                if is_note_grp:
                    item_f.setdefault("parsed", {})["note_number"] = next_fresh
                next_fresh += 1

    if any_recovered:
        prev_missing = [
            m for m in (validated_result.get("missing_balloons") or [])
            if str(m) not in newly_linked_bnums
        ]
        rebuilt_assoc = {
            "characteristics": chars,
            "reference_items": ref_items,
            "balloons": balloons,
            "datum_links": datum_links,
            "notes": notes,
            "all_items": chars + ref_items + balloons + datum_links + notes,
            "has_existing_balloons": bool(validated_result.get("has_existing_balloons")),
            "existing_balloons_ignored": bool(validated_result.get("existing_balloons_ignored")),
            "missing_balloons": prev_missing,
        }
        updated_val = validate_items(
            rebuilt_assoc,
            layout,
            completeness=validated_result.get("completeness"),
            tokens=tokens,
        )
        updated_val["existing_balloons_ignored"] = bool(validated_result.get("existing_balloons_ignored"))
        # Preserve reference/note balloon coverage computed before Step 2 recovery
        updated_val["missing_balloons"] = list(prev_missing)
        if isinstance(updated_val.get("validation_summary"), dict):
            updated_val["validation_summary"]["missing_balloons"] = list(prev_missing)
        if not prev_missing:
            updated_val["balloon_sequence_warnings"] = list(validated_result.get("balloon_sequence_warnings") or [])
            if isinstance(updated_val.get("validation_summary"), dict):
                updated_val["validation_summary"]["balloon_sequence_warnings"] = list(updated_val["balloon_sequence_warnings"])
    else:
        updated_val = dict(validated_result)

    # Zero-cost free handwritten-redline detection, dual-channel crop verification & export gate
    from inspection.free_ocr_crosscheck import verify_flagged_crops_free
    from inspection.sheet_zones import count_unresolved_critical_flags, detect_handwritten_redlines

    if gray is not None and getattr(gray, "size", 0) > 0:
        try:
            updated_val["handwritten_redlines"] = detect_handwritten_redlines(gray, layout=layout, tokens=tokens)
        except Exception as _rl_exc:
            logger.debug("Handwritten redline check skipped: %s", _rl_exc)
            updated_val.setdefault("handwritten_redlines", [])
        try:
            verify_flagged_crops_free(updated_val, gray, max_crops=12, allow_easyocr=False)
        except Exception as _fc_exc:
            logger.debug("Free crop cross-check skipped: %s", _fc_exc)
        # BEGIN OPTIONAL TARGETED_RECHECK (disable via NANVI_TARGETED_RECHECK=0 or remove block)
        try:
            from inspection import targeted_recheck

            if targeted_recheck.is_enabled():
                updated_val, _tr_sum = targeted_recheck.run_targeted_recheck(
                    updated_val,
                    gray,
                    layout=layout,
                    tokens=tokens,
                )
        except Exception as _tr_exc:
            logger.debug("Targeted balloon recheck skipped: %s", _tr_exc)
        # END OPTIONAL TARGETED_RECHECK

    export_gate = count_unresolved_critical_flags(updated_val)
    updated_val["export_gate"] = export_gate

    step2_counts = _count_verification_stats(updated_val)
    clarity_info = dict(image_clarity or {"is_clear": True, "quality": "clear", "message": ""})
    updated_val["image_clarity"] = clarity_info
    updated_val["verification"] = {
        "two_step_verified": True,
        "clarity_ok": bool(clarity_info.get("is_clear", True)),
        "step1_counts": step1_counts,
        "step2_recovered": recovered,
        "step2_counts": step2_counts,
        "remaining_missing": {
            "missing_balloons": list(updated_val.get("missing_balloons") or []),
            "missing_tail_balloons": list(updated_val.get("missing_tail_balloons") or []),
            "unlinked_balloons": step2_counts["unlinked_balloons"],
            "missing_tolerances": max(0, step2_counts["characteristics"] - step2_counts["with_tolerance"]),
        },
        "export_gate": export_gate,
    }
    return updated_val


__all__ = [
    "BALLOON_SOURCE_COLORS",
    "CLASS_COLORS",
    "format_callout_overlay_label",
    "validate_items",
    "verify_and_recover_results",
    "render_debug_overlay",
    "render_printable_balloon_sheet",
]
