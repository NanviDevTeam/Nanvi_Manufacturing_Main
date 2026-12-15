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
        dep = p.get("depth")
        dep_str = f" ↓{float(dep):g}" if dep is not None else ""
        return f"{b_prefix}{cls_badge}{qty_str}{sym}{nom_f:g}{deg}{tol_str}{range_str}{dep_str}".strip()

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

    # Check printed balloon sequence gaps (e.g. 1, 2, 4, 5 -> "balloon 3 missing?")
    missing_balloons: list[int] = list(items_or_assoc.get("missing_balloons") or []) if is_assoc_dict else []
    if not missing_balloons:
        existing_ints: set[int] = set()
        for it in items:
            if it.get("in_ignored_view"):
                continue
            bsrc = it.get("balloon_source")
            if it.get("cls") != "balloon" and bsrc not in ("existing", None):
                continue
            for bc in (it.get("balloon_numbers") or [it.get("balloon_number")]):
                if bc is None:
                    continue
                s_bc = str(bc).strip().split("-")[0]
                if s_bc.isdigit() and 1 <= int(s_bc) <= 500:
                    existing_ints.add(int(s_bc))
        if len(existing_ints) >= 2:
            max_ex = max(existing_ints)
            missing_balloons = [n for n in range(1, max_ex) if n not in existing_ints]
    balloon_sequence_warnings = [f"balloon {n} missing?" for n in missing_balloons]

    # Map each missing balloon number N to the next existing characteristic > N so the table row surfaces the gap alert
    gap_warnings_by_bnum: dict[int, list[str]] = {}
    if missing_balloons:
        char_existing_ints = sorted(
            {
                int(str(it["balloon_number"]).split("-")[0])
                for it in items
                if it.get("cls") != "balloon"
                and not it.get("in_ignored_view")
                and it.get("balloon_number") is not None
                and str(it["balloon_number"]).split("-")[0].isdigit()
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

            # 4. Very tight tolerance (<= 0.01)
            tight_msg = _check_very_tight(parsed, is_angle=(cls == "angle_dim"))
            if tight_msg:
                _add_flag("very_tight", tight_msg)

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
                s_bn = str(bnum or "").strip().split("-")[0]
                if s_bn.isdigit() and int(s_bn) in gap_warnings_by_bnum:
                    for gw_msg in gap_warnings_by_bnum[int(s_bn)]:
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
            "balloon_sequence_warnings": balloon_sequence_warnings,
            "overall_confidence": overall_conf,
            "overall_confidence_pct": overall_conf_pct,
        }
        if comp_info is not None:
            summary_dict["completeness"] = comp_info
            out["completeness"] = comp_info
        out["missing_balloons"] = missing_balloons
        out["balloon_sequence_warnings"] = balloon_sequence_warnings
        out["validation_summary"] = summary_dict
        return out

    res_out: dict[str, Any] = {
        "items": items,
        "missing_balloons": missing_balloons,
        "balloon_sequence_warnings": balloon_sequence_warnings,
        "validation_summary": {
            "total_items": len(items),
            "needs_review_count": review_count,
            "flag_counts": dict(flag_summary),
            "size_range_mm": size_stats,
            "missing_balloons": missing_balloons,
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


def render_debug_overlay(
    image: np.ndarray | str | Path,
    items_or_result: dict[str, Any] | Iterable[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    out_path: str | Path | None = None,
    *,
    title: Optional[str] = None,
    review_readings: Sequence[dict[str, Any]] = (),
) -> Path | Image.Image:
    """Render detected items and flag unmatched or low-confidence numeric OCR readings."""
    if isinstance(image, (str, Path)):
        im = Image.open(image).convert("RGBA")
    else:
        arr = image
        if arr.ndim == 2:
            rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb).convert("RGBA")

    w, h = im.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay, "RGBA")

    fs = max(12, min(22, int(w / 100)))
    font = _load_font(fs)
    font_sm = _load_font(max(10, fs - 2))
    lw = max(2, int(w / 750))
    b_r = max(11, int(fs * 0.95))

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
            fill_alpha = 26 if is_iso else 10
            d.rectangle([vx, vy, vx + vw, vy + vh], fill=vcol + (fill_alpha,), outline=vcol + (180,), width=lw)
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

    for it in items:
        if it.get("in_ignored_view"):
            continue
        cls = it.get("cls", "linear_dim")
        bx, by, bw, bh = [int(v) for v in it["bbox"][:4]]
        col = CLASS_COLORS.get(cls, (16, 155, 85))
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
            outline_col = (220, 38, 38)
        else:
            outline_col = col
        if cls == "balloon":
            b_rad = max(4, min(bw + 4, bh + 4) // 2)
            d.rounded_rectangle([bx - 2, by - 2, bx + bw + 2, by + bh + 2], radius=b_rad, outline=outline_col + (235,), width=lw)
        else:
            d.rectangle([bx - 2, by - 2, bx + bw + 2, by + bh + 2], outline=outline_col + (235,), width=lw)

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
                badge_col = BALLOON_SOURCE_COLORS["auto"]
            elif needs_rev:
                badge_col = (220, 38, 38)
            else:
                badge_col = BALLOON_SOURCE_COLORS["existing"]
            num_str = str(bnum_disp)
            ntb = d.textbbox((0, 0), num_str, font=font_sm)
            ntw = ntb[2] - ntb[0]
            nth = ntb[3] - ntb[1]
            cls_tag_p = str((it.get("parsed") or {}).get("classification") or it.get("classification") or "").strip().upper()
            has_endcaps = cls_tag_p in ("KEY", "MINOR", "CRITICAL", "MAJOR", "SC", "CC")
            pill_h = max(20, int(round(b_r * 1.85)))
            cap_r = pill_h // 2
            min_w = int(round(pill_h * (2.35 if has_endcaps else 1.85)))
            pill_w = max(min_w, int(ntw + (2 * cap_r + 16 if has_endcaps else cap_r + 14)))
            cx = max(pill_w // 2 + 2, bx - pill_w // 2 - 4)
            cy = max(cap_r + 2, min(h - cap_r - 2, by + bh // 2))
            px0, py0 = int(cx - pill_w / 2), int(cy - pill_h / 2)
            px1, py1 = px0 + pill_w, py0 + pill_h
            b_stroke = max(2, lw)
            d.rounded_rectangle([px0, py0, px1, py1], radius=cap_r, fill=(255, 255, 255, 245))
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

    # 3. Highlight numeric OCR readings that need review and are not already flagged.
    for reading in review_readings:
            if reading.get("status") == "recognized":
                continue
            if reading.get("matched_item_id") and reading.get("matched_item_needs_review"):
                continue
            bbox = reading.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                continue
            x, y, rw, rh = [int(v) for v in bbox[:4]]
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w - 1, x + rw), min(h - 1, y + rh)
            if x1 <= x0 or y1 <= y0:
                continue
            col = (217, 119, 6)
            d.rectangle([x0, y0, x1, y1], outline=col + (245,), width=lw)
            label = "OCR REVIEW"
            _draw_tag(x0, max(fs + 8, y0 - 2), label, col, anchor_pt=((x0 + x1) // 2, y0))

    # 4. Honest Top Status Header Bar calibrated from item count, completeness & review flags
    vs = items_or_result.get("validation_summary") if isinstance(items_or_result, dict) else {}
    comp_h = (items_or_result.get("completeness") if isinstance(items_or_result, dict) else None) or (
        (vs or {}).get("completeness") if isinstance(vs, dict) else None
    )
    if isinstance(vs, dict) and vs.get("overall_confidence_pct") is not None:
        mean_conf_pct = int(vs["overall_confidence_pct"])
    else:
        mean_conf_pct = int(round(100.0 * compute_overall_confidence(items, completeness=comp_h, review_count=review_count, layout=layout)))
    reasons_tail = f" ({'; '.join(review_reasons_summary[:3])})" if review_reasons_summary else ""
    base_title = title or "Inspection Overlay"
    banner_txt = f"{base_title} | Confidence: {mean_conf_pct}% | Items: {char_count} | Needs Review: {review_count}{reasons_tail}"
    btb = d.textbbox((0, 0), banner_txt, font=font)
    bh_bar = (btb[3] - btb[1]) + 14
    d.rectangle([0, 0, w, bh_bar], fill=(15, 23, 42, 225))
    d.text((12, 6), banner_txt, fill=(255, 255, 255, 255), font=font)

    combined = Image.alpha_composite(im, overlay).convert("RGB")
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        combined.save(out_p)
        return out_p
    return combined


__all__ = [
    "BALLOON_SOURCE_COLORS",
    "CLASS_COLORS",
    "format_callout_overlay_label",
    "validate_items",
    "render_debug_overlay",
]
