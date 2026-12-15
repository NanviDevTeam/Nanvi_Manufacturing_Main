"""Phase 3C.3.1 & 3C.3.2: Normalized rotational profile data model & axial-diameter association.

Constructs an ordered station-based representation for rotationally symmetric (TURNED) parts:
- Phase 3C.3.1: Normalized `rotational_profile` payload with ordered axial stations, explicit
  start/end/nominal diameters, axial positions (`z_start`, `z_end`, `axial_length`), segment and
  transition types (`cylindrical`, `stepped`, `tapered`), source dimension/balloon/view provenance,
  and review flags for incomplete or ambiguous stations.
- Phase 3C.3.2: Associates explicit diameters with axial positions and segment lengths, reconciles
  duplicate dimensions across views (`front`, `side`, `section`, `detail`), detects conflicting
  measurements, validates station ordering and segment boundaries, identifies missing/ambiguous
  dimensions, and excludes unresolved or conflicting stations from automatic reconstruction.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

_TAPER_KW_RE = re.compile(r"\b(?:TAPER(?:ED)?|CONICAL|CONE)\b", re.IGNORECASE)
_TAPER_TWO_DIAM_RE = re.compile(
    r"[Ø⌀ø∅Q]\s*(\d+(?:\.\d+)?|\.\d+)\s*(?:TO|->|→|/)\s*[Ø⌀ø∅Q]?\s*(\d+(?:\.\d+)?|\.\d+)",
    re.IGNORECASE,
)
_TAPER_ANGLE_RE = re.compile(r"(\d+(?:\.\d+)?|\.\d+)\s*°")
_SEG_LENGTH_INLINE_RE = re.compile(
    r"\b(?:L|LEN|LENGTH|AXIAL(?:_LENGTH)?)\s*[:=]\s*(\d+(?:\.\d+)?|\.\d+)",
    re.IGNORECASE,
)
_Z_POS_RE = re.compile(
    r"(?:\bAT\s+)?\b(?:Z|POS(?:ITION)?)\s*[:=]\s*([+-]?\d+(?:\.\d+)?|\.\d+)"
    r"(?:\s*(?:TO|->|→)\s*([+-]?\d+(?:\.\d+)?|\.\d+))?\b",
    re.IGNORECASE,
)
_STATION_SEQ_RE = re.compile(r"\b(?:STATION|SEG(?:MENT)?)\s*#?\s*(\d+)\b", re.IGNORECASE)
_ROLE_OVERALL_LEN_RE = re.compile(r"\b(?:OVERALL|TOTAL\s+LENGTH|L_TOTAL|LENGTH)\b", re.IGNORECASE)

_VIEW_PRIORITY: dict[str, int] = {
    "section": 0,
    "front": 1,
    "side": 2,
    "left_side": 2,
    "right_side": 2,
    "top": 3,
    "bottom": 3,
    "detail": 4,
    "unknown": 5,
}


def _confidence_label(confidence: float) -> str:
    if confidence >= 0.90:
        return "verified"
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.50:
        return "medium"
    if confidence >= 0.25:
        return "low"
    return "manual_review"


@dataclass
class RotationalSourceRef:
    """Traceable link back to a drawing dimension, balloon number, and view."""

    role: str
    dim_id: Any = None
    text: str = ""
    nominal: Optional[float] = None
    unit: str = "mm"
    view_id: Any = None
    view_type: str = "unknown"
    view_label: Optional[str] = None
    page: Optional[int] = None
    balloon_number: Any = None
    confidence: Optional[float] = None
    is_canonical: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RotationalStation:
    """Single ordered axial station in a normalized rotational profile."""

    station_id: str
    sequence: int
    segment_type: str  # cylindrical | stepped | tapered
    transition_type: str  # straight | step | taper | unknown
    diameter: Optional[float] = None
    start_diameter: Optional[float] = None
    end_diameter: Optional[float] = None
    taper_angle_deg: Optional[float] = None
    axial_position: Optional[float] = None
    z_start: Optional[float] = None
    z_end: Optional[float] = None
    axial_length: Optional[float] = None
    feature_id: Optional[str] = None
    feature_type: Optional[str] = None
    source_dim_id: Any = None
    source_text: Optional[str] = None
    diameter_source_dim_id: Any = None
    diameter_source_text: Optional[str] = None
    length_source_dim_id: Any = None
    length_source_text: Optional[str] = None
    source_view_id: Any = None
    source_view_type: Optional[str] = None
    source_view_label: Optional[str] = None
    source_page: Optional[int] = None
    balloon_number: Any = None
    length_balloon_number: Any = None
    source_references: list[dict[str, Any]] = field(default_factory=list)
    reconciled_from_views: list[str] = field(default_factory=list)
    confidence: float = 0.0
    confidence_level: str = "manual_review"
    station_status: str = "resolved"  # resolved | incomplete | ambiguous | conflict | invalid_order
    needs_review: bool = False
    excluded_from_auto_build: bool = False
    review_reasons: list[str] = field(default_factory=list)
    silhouette_region_id: Optional[str] = None
    silhouette_corroborated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_rotational_callout_metadata(text: str) -> dict[str, Any]:
    """Parse explicit axial position (`Z=`, `POS=`), inline `L=`, station sequence, and taper cues."""
    raw = str(text or "").strip()
    is_taper = bool(_TAPER_KW_RE.search(raw))
    m_two = _TAPER_TWO_DIAM_RE.search(raw)
    start_diam: Optional[float] = None
    end_diam: Optional[float] = None
    if m_two and (is_taper or "TO" in raw.upper() or "->" in raw or "→" in raw):
        is_taper = True
        start_diam = float(m_two.group(1))
        end_diam = float(m_two.group(2))

    m_ang = _TAPER_ANGLE_RE.search(raw) if is_taper else None
    taper_angle = float(m_ang.group(1)) if m_ang else None
    taper_direction: str | None = None
    if is_taper:
        has_conv = bool(re.search(r"\b(?:CONVERG(?:ING|E)|DECREAS(?:ING|E)|REDUC(?:ING|E)|DOWN)\b", raw, re.IGNORECASE))
        has_div = bool(re.search(r"\b(?:DIVERG(?:ING|E)|INCREAS(?:ING|E)|EXPAND(?:ING)?|UP)\b", raw, re.IGNORECASE))
        if has_conv and not has_div:
            taper_direction = "converging"
        elif has_div and not has_conv:
            taper_direction = "diverging"

    m_len = _SEG_LENGTH_INLINE_RE.search(raw)
    inline_length = float(m_len.group(1)) if m_len else None

    m_z = _Z_POS_RE.search(raw)
    z_start = float(m_z.group(1)) if m_z else None
    z_end_explicit = float(m_z.group(2)) if (m_z and m_z.group(2) is not None) else None
    if z_start is not None and z_end_explicit is not None and inline_length is None:
        inline_length = round(z_end_explicit - z_start, 6)

    m_seq = _STATION_SEQ_RE.search(raw)
    explicit_seq = int(m_seq.group(1)) if m_seq else None

    return {
        "is_taper": is_taper,
        "start_diameter": start_diam,
        "end_diameter": end_diam,
        "taper_angle_deg": taper_angle,
        "taper_direction": taper_direction,
        "inline_length": inline_length,
        "z_start": z_start,
        "z_end": z_end_explicit,
        "explicit_seq": explicit_seq,
        "is_explicit_overall": bool(_ROLE_OVERALL_LEN_RE.search(raw)),
    }


def is_taper_callout(text: str) -> bool:
    """Return True if dimension text explicitly describes a tapered/conical rotational profile."""
    return bool(extract_rotational_callout_metadata(text)["is_taper"])


def _make_ref(dim: dict[str, Any], role: str, *, is_canonical: bool = True) -> dict[str, Any]:
    view = dim.get("view") or {}
    conf = dim.get("confidence")
    if conf is None:
        conf = (dim.get("parsed") or {}).get("confidence")
    return RotationalSourceRef(
        role=role,
        dim_id=dim.get("id"),
        text=str(dim.get("text") or "").strip(),
        nominal=dim.get("nominal"),
        unit=str(dim.get("source_unit") or "mm"),
        view_id=dim.get("view_id") if dim.get("view_id") is not None else view.get("id"),
        view_type=str(dim.get("view_type") or view.get("type") or "unknown"),
        view_label=dim.get("view_label") or view.get("label"),
        page=view.get("page"),
        balloon_number=dim.get("balloon_number"),
        confidence=round(float(conf), 3) if conf is not None else None,
        is_canonical=is_canonical,
    ).to_dict()


def _view_rank(dim: dict[str, Any]) -> tuple[int, float, str]:
    vt = str(dim.get("view_type") or "unknown").lower()
    prio = _VIEW_PRIORITY.get(vt, 5)
    conf = float(dim.get("confidence") or (dim.get("parsed") or {}).get("confidence") or 0.5)
    return (prio, -conf, str(dim.get("id") or ""))


def _bbox_center_axis(dim: dict[str, Any], axis: str = "x") -> Optional[float]:
    bb = dim.get("bbox")
    if isinstance(bb, (list, tuple)) and len(bb) >= 4:
        try:
            idx = 1 if axis in ("y", "vertical") else 0
            return float(bb[idx]) + 0.5 * float(bb[idx + 2])
        except (TypeError, ValueError):
            return None
    return None


def _bbox_axis_span(dim: dict[str, Any], axis: str = "x") -> Optional[tuple[float, float]]:
    bb = dim.get("bbox")
    if isinstance(bb, (list, tuple)) and len(bb) >= 4:
        try:
            idx = 1 if axis in ("y", "vertical") else 0
            p0 = float(bb[idx])
            span = float(bb[idx + 2])
            return (p0, p0 + max(0.0, span))
        except (TypeError, ValueError):
            return None
    return None


def _bbox_center_x(dim: dict[str, Any]) -> Optional[float]:
    return _bbox_center_axis(dim, axis="x")


def _bbox_x_span(dim: dict[str, Any]) -> Optional[tuple[float, float]]:
    return _bbox_axis_span(dim, axis="x")


def _infer_dominant_axis(length_dims: Sequence[dict[str, Any]], diam_dims: Sequence[dict[str, Any]]) -> str:
    """Infer spatial axis ('x' or 'y') when no view silhouette explicitly locks orientation."""
    x_centers = [cx for d in (*length_dims, *diam_dims) if (cx := _bbox_center_axis(d, "x")) is not None]
    y_centers = [cy for d in (*length_dims, *diam_dims) if (cy := _bbox_center_axis(d, "y")) is not None]
    lx_spans = [sp[1] - sp[0] for d in length_dims if (sp := _bbox_axis_span(d, "x")) is not None]
    ly_spans = [sp[1] - sp[0] for d in length_dims if (sp := _bbox_axis_span(d, "y")) is not None]
    x_spread = (max(x_centers) - min(x_centers)) if len(x_centers) >= 2 else 0.0
    y_spread = (max(y_centers) - min(y_centers)) if len(y_centers) >= 2 else 0.0
    mean_lx = sum(lx_spans) / len(lx_spans) if lx_spans else 0.0
    mean_ly = sum(ly_spans) / len(ly_spans) if ly_spans else 0.0
    if y_spread >= max(18.0, 2.0 * max(x_spread, 1.0)) or (mean_ly > 2.0 * max(mean_lx, 1.0) and y_spread >= x_spread):
        return "y"
    return "x"


def reconcile_rotational_dimensions(
    diam_dims: Sequence[dict[str, Any]],
    lin_dims: Sequence[dict[str, Any]],
    views_result: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Reconcile duplicates across views and flag conflicting rotational dimensions.

    Checks:
    1. Upstream `views_result['dimension_duplicates']` and `dimension_conflicts`.
    2. Balloon-number duplicates/conflicts across `front`, `side`, `section`, `detail`.
    3. Explicit axial station (`Z=`) duplicates/conflicts across views.
    4. Cross-view overall-length conflicts and single-diameter length disagreements.
    """
    vr = views_result or {}
    duplicates: list[dict[str, Any]] = [
        dict(entry) for entry in (vr.get("dimension_duplicates") or [])
    ]
    conflicts: list[dict[str, Any]] = [
        dict(entry) for entry in (vr.get("dimension_conflicts") or [])
    ]
    conflict_dim_ids: set[Any] = {
        did
        for conflict in conflicts
        for did in (conflict.get("dimension_ids") or [])
        if did is not None
    }
    superseded_ids: set[Any] = set()
    corroborated_views_by_id: dict[Any, list[str]] = {}
    reconciled_refs_by_id: dict[Any, list[dict[str, Any]]] = {}

    def _record_duplicate_group(group: list[dict[str, Any]], basis: str, role: str) -> None:
        ordered = sorted(group, key=_view_rank)
        canonical = ordered[0]
        cid = canonical.get("id")
        other_ids = [d.get("id") for d in ordered[1:] if d.get("id") is not None]
        if cid is not None:
            superseded_ids.update(other_ids)
        view_labels = [
            str(d.get("view_type") or d.get("view_label") or "unknown")
            for d in ordered
        ]
        if cid is not None:
            corroborated_views_by_id.setdefault(cid, [])
            for vl in view_labels:
                if vl not in corroborated_views_by_id[cid]:
                    corroborated_views_by_id[cid].append(vl)
            reconciled_refs_by_id.setdefault(cid, [])
            for d_sub in ordered[1:]:
                reconciled_refs_by_id[cid].append(_make_ref(d_sub, role, is_canonical=False))

        dim_ids = [d.get("id") for d in ordered if d.get("id") is not None]
        already_logged = any(
            set(existing.get("dimension_ids") or []) == set(dim_ids)
            for existing in duplicates
            if existing.get("dimension_ids")
        )
        if dim_ids and not already_logged:
            duplicates.append(
                {
                    "basis": basis,
                    "canonical_dimension_id": cid,
                    "dimension_ids": dim_ids,
                    "nominal": canonical.get("nominal"),
                    "kind": role,
                    "view_ids": sorted(
                        {d.get("view_id") for d in ordered if d.get("view_id") is not None},
                        key=lambda x: str(x),
                    ),
                    "view_types": view_labels,
                    "status": "duplicate_reconciled",
                }
            )

    def _record_conflict_group(group: list[dict[str, Any]], basis: str, reason: str) -> None:
        dim_ids = [d.get("id") for d in group if d.get("id") is not None]
        conflict_dim_ids.update(dim_ids)
        already_logged = any(
            set(existing.get("dimension_ids") or []) == set(dim_ids)
            and existing.get("basis") == basis
            for existing in conflicts
        )
        if not already_logged:
            conflicts.append(
                {
                    "basis": basis,
                    "dimension_ids": dim_ids,
                    "view_ids": sorted(
                        {d.get("view_id") for d in group if d.get("view_id") is not None},
                        key=lambda x: str(x),
                    ),
                    "view_types": [
                        str(d.get("view_type") or "unknown") for d in group
                    ],
                    "values": sorted({round(float(d["nominal"]), 4) for d in group}),
                    "status": "conflict",
                    "needs_manual_review": True,
                    "reason": reason,
                }
            )

    all_rot = [(d, "diameter") for d in diam_dims] + [(d, "length") for d in lin_dims]

    # 1. Reconcile by balloon number (scoped per sheet/page so multi-sheet drawings never collide across pages)
    by_balloon: dict[tuple[Any, str], list[tuple[dict[str, Any], str]]] = {}
    for d, role in all_rot:
        bn = d.get("balloon_number")
        if bn is not None:
            pg = d.get("page") if d.get("page") is not None else (d.get("view") or {}).get("page")
            by_balloon.setdefault((pg, str(bn).strip()), []).append((d, role))
    for (_pg, bn), pairs in by_balloon.items():
        if len(pairs) < 2:
            continue
        dims_grp = [p[0] for p in pairs]
        roles = {p[1] for p in pairs}
        vals = {round(float(p[0]["nominal"]), 3) for p in pairs}
        if len(roles) == 1 and len(vals) == 1:
            _record_duplicate_group(dims_grp, f"balloon:{bn}", next(iter(roles)))
        else:
            _record_conflict_group(
                dims_grp,
                f"balloon:{bn}",
                f"Balloon #{bn} has conflicting measurements across views ({sorted(vals)}).",
            )

    # 2. Cross-view reconciliation for un-ballooned diameters/tapers & overall lengths (scoped per sheet/page)
    active_diams = [d for d in diam_dims if d.get("id") not in superseded_ids]
    # Group diameters with identical rounded nominal across DIFFERENT views on the same sheet when not pinned to Z
    by_diam_val: dict[tuple[Any, float], list[dict[str, Any]]] = {}
    for d in active_diams:
        meta = extract_rotational_callout_metadata(d.get("text", ""))
        key_val = round(float(d["nominal"]), 3)
        pg = d.get("page") if d.get("page") is not None else (d.get("view") or {}).get("page")
        if meta["z_start"] is None and not meta["is_taper"]:
            by_diam_val.setdefault((pg, key_val), []).append(d)
    for (_pg, val), grp in by_diam_val.items():
        distinct_views = {d.get("view_id") for d in grp if d.get("view_id") is not None}
        if len(distinct_views) >= 2 and all(
            extract_rotational_callout_metadata(d.get("text", ""))["z_start"] is None
            for d in grp
        ):
            _record_duplicate_group(grp, "cross_view_diameter", "diameter")

    # Check explicit Z-station conflicts / duplicates
    by_z_diam: dict[float, list[dict[str, Any]]] = {}
    for d in [x for x in diam_dims if x.get("id") not in superseded_ids]:
        meta = extract_rotational_callout_metadata(d.get("text", ""))
        if meta["z_start"] is not None:
            by_z_diam.setdefault(round(meta["z_start"], 4), []).append(d)
    for z_val, grp in by_z_diam.items():
        if len(grp) < 2:
            continue
        sigs = {
            (
                round(float(d["nominal"]), 3),
                extract_rotational_callout_metadata(d.get("text", ""))["end_diameter"],
                extract_rotational_callout_metadata(d.get("text", ""))["inline_length"],
            )
            for d in grp
        }
        if len(sigs) == 1:
            _record_duplicate_group(grp, f"station_z:{z_val:g}", "diameter")
        else:
            _record_conflict_group(
                grp,
                f"station_z:{z_val:g}",
                f"Axial station Z={z_val:g} has conflicting diameter or length callouts across views.",
            )

    # Check explicit overall-length (LENGTH / L=) or single-diameter linear conflicts across views
    active_lin = [
        d for d in lin_dims
        if d.get("id") not in superseded_ids and d.get("cls") != "depth"
    ]
    explicit_overall_dims = [
        d for d in active_lin
        if (d.get("parsed") or {}).get("role_axis") == "length"
        or extract_rotational_callout_metadata(d.get("text", ""))["is_explicit_overall"]
    ]
    if len(explicit_overall_dims) >= 2:
        vals = {round(float(d["nominal"]), 3) for d in explicit_overall_dims}
        if len(vals) == 1:
            _record_duplicate_group(explicit_overall_dims, "overall_length", "length")
        else:
            _record_conflict_group(
                explicit_overall_dims,
                "overall_length",
                f"Overall axial length disagrees across views ({sorted(vals)}).",
            )

    # Single-diameter shaft cross-view linear conflict:
    # If there is only 1 distinct diameter after dedup and >=2 non-depth linear dims from DIFFERENT views
    remaining_diams = [
        d for d in diam_dims
        if d.get("id") not in superseded_ids and d.get("id") not in conflict_dim_ids
    ]
    distinct_diam_vals = {round(float(d["nominal"]), 3) for d in remaining_diams}
    if len(distinct_diam_vals) == 1 and len(active_lin) >= 2 and not explicit_overall_dims:
        by_view_lin: dict[Any, list[dict[str, Any]]] = {}
        for d in active_lin:
            vid = d.get("view_id") if d.get("view_id") is not None else d.get("view_type")
            by_view_lin.setdefault(vid, []).append(d)
        if len(by_view_lin) >= 2:
            # Check if every view has a single primary axial length
            single_per_view = [grp[0] for grp in by_view_lin.values() if len(grp) == 1]
            if len(single_per_view) == len(by_view_lin):
                vals = {round(float(d["nominal"]), 3) for d in single_per_view}
                if len(vals) == 1:
                    _record_duplicate_group(single_per_view, "cross_view_axial_length", "length")
                else:
                    _record_conflict_group(
                        single_per_view,
                        "cross_view_axial_length",
                        f"Axial length disagrees across views ({sorted(vals)}).",
                    )

    return {
        "duplicates": duplicates,
        "conflicts": conflicts,
        "conflict_dim_ids": conflict_dim_ids,
        "superseded_ids": superseded_ids,
        "corroborated_views_by_id": corroborated_views_by_id,
        "reconciled_refs_by_id": reconciled_refs_by_id,
    }


def select_verified_rotational_silhouette(
    views_result: Optional[dict[str, Any]],
    part_class: Optional[str] = None,
) -> dict[str, Any]:
    """Select the highest-priority verified calibrated rotational silhouette if safe.

    Enforces Phase 3C.4.2 critical safety gates:
    - Never returns rotational silhouette evidence for PRISMATIC or UNKNOWN parts.
    - Excludes ignored and isometric views.
    - Requires valid=True, calibrated=True, scale.verified=True, positive px_per_unit,
      non-uncertain regions, and no incomplete/noisy silhouette flags.
    """
    p_dict = (views_result or {}).get("part_classification") or {}
    p_cls = str(part_class or p_dict.get("part_class") or p_dict.get("class") or "UNKNOWN").upper()
    if p_cls != "TURNED":
        return {
            "available": False,
            "reason": f"Part classification is {p_cls}; rotational silhouettes require TURNED classification.",
            "rejection_reasons": [f"part_class_{p_cls.lower()}"],
            "view": None,
            "view_id": None,
            "view_type": None,
            "view_label": None,
            "view_bbox": None,
            "axis_orientation": None,
            "spatial_axis": "x",
            "silhouette": None,
            "regions": [],
            "scale": None,
        }

    views = (views_result or {}).get("views") or []
    rejections: list[str] = []
    candidates: list[tuple[tuple[int, float, int, int], dict[str, Any], dict[str, Any]]] = []

    for v in views:
        vid = v.get("id")
        vtype = str(v.get("type") or "front").lower()
        if v.get("ignore_for_inspection") or vtype == "isometric":
            rejections.append(f"view_{vid}:isometric_or_ignored")
            continue
        geom = v.get("geometry_signals") or {}
        gcons = v.get("geometric_constraints") or {}
        rot_sil = geom.get("rotational_silhouette") or gcons.get("rotational_silhouette")
        if not isinstance(rot_sil, dict):
            continue
        if not rot_sil.get("valid") or rot_sil.get("incomplete") or rot_sil.get("noisy") or rot_sil.get("needs_review"):
            rejections.append(f"view_{vid}:invalid_or_uncertain_silhouette")
            continue
        regions = rot_sil.get("regions") or []
        if not regions or any(rg.get("region_type") == "uncertain" for rg in regions):
            rejections.append(f"view_{vid}:uncertain_silhouette_regions")
            continue
        scale = v.get("scale") or {}
        ppu = scale.get("px_per_unit")
        if not (rot_sil.get("calibrated") and scale.get("calibrated") and scale.get("verified") and ppu and float(ppu) > 0):
            rejections.append(f"view_{vid}:unverified_scale")
            continue
        if not all(
            rg.get("length_est") is not None
            and rg.get("diameter_est") is not None
            and rg.get("z0_px") is not None
            and rg.get("z1_px") is not None
            for rg in regions
        ):
            rejections.append(f"view_{vid}:missing_calibrated_estimates")
            continue

        prio = _VIEW_PRIORITY.get(vtype, 5)
        # Prefer front over section if both valid, otherwise front/section before side/detail
        view_pref = 0 if vtype == "front" else (1 if vtype == "section" else (2 if "side" in vtype else prio + 2))
        ev_cnt = int((scale.get("verification") or {}).get("independent_evidence_count") or 0)
        cov = float(rot_sil.get("coverage_ratio") or 0.0)
        score = (view_pref, -cov, -len(regions), -ev_cnt)
        candidates.append((score, v, rot_sil))

    if not candidates:
        return {
            "available": False,
            "reason": (
                "No verified calibrated rotational silhouette available"
                + (f" ({', '.join(rejections)})" if rejections else ".")
            ),
            "rejection_reasons": rejections,
            "view": None,
            "view_id": None,
            "view_type": None,
            "view_label": None,
            "view_bbox": None,
            "axis_orientation": None,
            "spatial_axis": "x",
            "silhouette": None,
            "regions": [],
            "scale": None,
        }

    candidates.sort(key=lambda item: item[0])
    _, best_v, best_sil = candidates[0]
    orient = str(best_sil.get("axis_orientation") or "horizontal").lower()
    return {
        "available": True,
        "reason": None,
        "rejection_reasons": rejections,
        "view": best_v,
        "view_id": best_v.get("id"),
        "view_type": best_v.get("type"),
        "view_label": best_v.get("label"),
        "view_bbox": best_v.get("bbox"),
        "axis_orientation": orient,
        "spatial_axis": "y" if orient == "vertical" else "x",
        "silhouette": best_sil,
        "regions": list(best_sil.get("regions") or []),
        "scale": dict(best_v.get("scale") or {}),
    }


def _views_align_along_axis(
    sil_view: dict[str, Any],
    other_view: dict[str, Any],
    axis: str,
) -> bool:
    """Return True when two orthographic views share physical coordinate alignment along `axis`."""
    if sil_view.get("id") == other_view.get("id"):
        return True
    s_bb = sil_view.get("bbox")
    o_bb = other_view.get("bbox")
    if not (isinstance(s_bb, (list, tuple)) and len(s_bb) >= 4 and isinstance(o_bb, (list, tuple)) and len(o_bb) >= 4):
        return False
    otype = str(other_view.get("type") or "").lower()
    if other_view.get("ignore_for_inspection") or otype == "isometric":
        return False
    # Circular end views never align axially along the cylindrical length axis
    og = other_view.get("geometry_signals") or {}
    if og.get("has_outer_circle") and not og.get("has_outer_rectangle"):
        return False
    idx = 1 if axis in ("y", "vertical") else 0
    s0, s1 = float(s_bb[idx]), float(s_bb[idx]) + max(0.0, float(s_bb[idx + 2]))
    o0, o1 = float(o_bb[idx]), float(o_bb[idx]) + max(0.0, float(o_bb[idx + 2]))
    overlap = max(0.0, min(s1, o1) - max(s0, o0))
    min_span = max(1.0, min(s1 - s0, o1 - o0))
    if overlap / min_span < 0.45:
        return False
    # Check orthographic linkage when available
    if axis in ("x", "horizontal") and otype in ("top", "bottom", "back", "front", "section"):
        return True
    if axis in ("y", "vertical") and otype in ("side", "left_side", "right_side", "front", "section"):
        return True
    sil_links = {lv.get("view_id") for lv in (sil_view.get("linked_views") or []) if lv.get("view_id") is not None}
    return other_view.get("id") in sil_links


def _map_dim_to_silhouette_z(
    dim: dict[str, Any],
    sil_info: dict[str, Any],
    views_by_id: dict[Any, dict[str, Any]],
) -> tuple[Optional[float], Optional[tuple[float, float]], Optional[str]]:
    """Map a dimension's bounding box onto the silhouette axis coordinate (in pixels) if aligned."""
    if not sil_info.get("available"):
        return None, None, None
    axis = sil_info.get("spatial_axis") or "x"
    cz = _bbox_center_axis(dim, axis)
    z_span = _bbox_axis_span(dim, axis)
    if cz is None or z_span is None:
        return None, None, None
    sil_view = sil_info.get("view") or {}
    sil_vid = sil_info.get("view_id")
    d_vid = dim.get("view_id") if dim.get("view_id") is not None else (dim.get("view") or {}).get("id")
    if d_vid is not None and d_vid == sil_vid:
        return cz, z_span, "same_view"
    if d_vid is not None and d_vid in views_by_id:
        other_v = views_by_id[d_vid]
        if _views_align_along_axis(sil_view, other_v, axis):
            return cz, z_span, f"aligned_{other_v.get('type') or 'view'}"
        return None, None, None
    # No view_id on dim: accept only if bbox sits close to silhouette view bounds
    s_bb = sil_info.get("view_bbox")
    if isinstance(s_bb, (list, tuple)) and len(s_bb) >= 4:
        bx, by, bw, bh = [float(v) for v in s_bb[:4]]
        cx = _bbox_center_axis(dim, "x")
        cy = _bbox_center_axis(dim, "y")
        if cx is not None and cy is not None:
            pad = 0.20 * max(bw, bh, 40.0)
            if bx - pad <= cx <= bx + bw + pad and by - pad <= cy <= by + bh + pad:
                return cz, z_span, "bbox_proximity"
    return None, None, None


def verify_taper_against_silhouette(
    taper_dim_or_station: dict[str, Any],
    region: dict[str, Any],
    *,
    reversed_traversal: bool = False,
    rel_tol: float = 0.22,
    abs_tol: float = 2.0,
    angle_tol_deg: float = 4.0,
) -> dict[str, Any]:
    """Verify taper diameters, axial length, slope magnitude and direction against calibrated silhouette."""
    meta = extract_rotational_callout_metadata(
        taper_dim_or_station.get("text") or taper_dim_or_station.get("source_text") or ""
    )
    d0 = taper_dim_or_station.get("start_diameter")
    if d0 is None:
        d0 = meta.get("start_diameter") if meta.get("start_diameter") is not None else taper_dim_or_station.get("nominal")
    d1 = taper_dim_or_station.get("end_diameter")
    if d1 is None:
        d1 = meta.get("end_diameter")
    t_len = taper_dim_or_station.get("axial_length") or taper_dim_or_station.get("length") or meta.get("inline_length")
    ang_call = taper_dim_or_station.get("taper_angle_deg") if taper_dim_or_station.get("taper_angle_deg") is not None else meta.get("taper_angle_deg")
    tdir = meta.get("taper_direction")

    reg_type = str(region.get("region_type") or "unknown")
    reg_d0 = region.get("start_diameter_est")
    reg_d1 = region.get("end_diameter_est")
    reg_len = region.get("length_est")
    reg_ang = region.get("half_angle_deg")

    reasons: list[str] = []
    if reg_type != "tapered":
        reasons.append(f"Taper callout disagrees with {reg_type} silhouette region {region.get('region_id')}.")
        return {"verified": False, "direction_match": False, "slope_match": False, "reasons": reasons}

    if reg_d0 is None or reg_d1 is None:
        reasons.append(f"Silhouette region {region.get('region_id')} lacks calibrated taper endpoints.")
        return {"verified": False, "direction_match": False, "slope_match": False, "reasons": reasons}

    trav_d0 = float(reg_d1) if reversed_traversal else float(reg_d0)
    trav_d1 = float(reg_d0) if reversed_traversal else float(reg_d1)
    sil_delta = trav_d1 - trav_d0

    direction_match = True
    if d0 is not None and d1 is not None and abs(float(d1) - float(d0)) > 0.25:
        call_delta = float(d1) - float(d0)
        if abs(sil_delta) > 0.25 and (call_delta > 0) != (sil_delta > 0):
            direction_match = False
            reasons.append(
                f"Taper direction conflict: callout specifies Ø{float(d0):g}->Ø{float(d1):g} "
                f"whereas calibrated silhouette goes Ø{trav_d0:g}->Ø{trav_d1:g}."
            )
    elif tdir in ("converging", "diverging") and abs(sil_delta) > 0.25:
        want_neg = tdir == "converging"
        if (sil_delta < 0) != want_neg:
            direction_match = False
            reasons.append(
                f"Taper '{tdir}' conflicts with silhouette slope Ø{trav_d0:g}->Ø{trav_d1:g}."
            )

    if d0 is not None:
        tol0 = max(abs_tol, rel_tol * max(trav_d0, float(d0)))
        if abs(float(d0) - trav_d0) > tol0:
            reasons.append(
                f"Taper start diameter Ø{float(d0):g} disagrees with silhouette start Ø{trav_d0:g}."
            )
    if d1 is not None:
        tol1 = max(abs_tol, rel_tol * max(trav_d1, float(d1)))
        if abs(float(d1) - trav_d1) > tol1:
            reasons.append(
                f"Taper end diameter Ø{float(d1):g} disagrees with silhouette end Ø{trav_d1:g}."
            )
    if t_len is not None and reg_len is not None:
        tol_l = max(abs_tol, rel_tol * max(float(reg_len), float(t_len)))
        if abs(float(t_len) - float(reg_len)) > tol_l:
            reasons.append(
                f"Taper axial length {float(t_len):g} disagrees with silhouette length {float(reg_len):g}."
            )

    slope_match = True
    computed_half_deg: Optional[float] = None
    if d0 is not None and d1 is not None and t_len is not None and float(t_len) > 0:
        computed_half_deg = round(math.degrees(math.atan2(abs(float(d0) - float(d1)) / 2.0, float(t_len))), 3)
    angle_to_check = float(ang_call) if ang_call is not None else computed_half_deg
    if angle_to_check is not None and reg_ang is not None:
        if abs(float(angle_to_check) - float(reg_ang)) > angle_tol_deg:
            slope_match = False
            reasons.append(
                f"Taper half-angle {float(angle_to_check):.2f}° disagrees with silhouette half-angle {float(reg_ang):.2f}°."
            )

    return {
        "verified": not reasons,
        "direction_match": direction_match,
        "slope_match": slope_match,
        "region_half_angle_deg": reg_ang,
        "computed_half_angle_deg": computed_half_deg,
        "reasons": reasons,
    }


def _solve_bijective_min_cost(
    cost_matrix: list[list[Optional[float]]],
    num_cols: int,
) -> tuple[Optional[list[int]], bool, float]:
    """Find optimal 1-to-1 row->col assignment via backtracking; detect genuine ambiguity ties."""
    num_rows = len(cost_matrix)
    if num_rows == 0:
        return [], False, 0.0
    if num_cols < num_rows:
        return None, False, float("inf")

    best_solutions: list[tuple[float, list[int]]] = []
    used_cols: set[int] = set()
    current: list[int] = []

    def _dfs(r: int, acc: float) -> None:
        if best_solutions and acc > best_solutions[0][0] + 0.35:
            return
        if r == num_rows:
            best_solutions.append((acc, list(current)))
            best_solutions.sort(key=lambda x: x[0])
            if len(best_solutions) > 4:
                best_solutions.pop()
            return
        cands = [
            (cost_matrix[r][c], c)
            for c in range(num_cols)
            if c not in used_cols and cost_matrix[r][c] is not None
        ]
        cands.sort(key=lambda x: x[0])
        for cval, col in cands:
            used_cols.add(col)
            current.append(col)
            _dfs(r + 1, acc + cval)
            current.pop()
            used_cols.remove(col)

    _dfs(0, 0.0)
    if not best_solutions:
        return None, False, float("inf")
    best_cost, best_assign = best_solutions[0]
    ambiguous = False
    if len(best_solutions) >= 2:
        second_cost, second_assign = best_solutions[1]
        if abs(second_cost - best_cost) <= 0.04 and second_assign != best_assign:
            ambiguous = True
    return best_assign, ambiguous, best_cost


def match_stations_to_silhouette(
    diam_dims: Sequence[dict[str, Any]],
    length_dims: Sequence[dict[str, Any]],
    sil_info: Optional[dict[str, Any]],
    *,
    views_result: Optional[dict[str, Any]] = None,
    rel_tol: float = 0.22,
    abs_tol: float = 2.0,
) -> dict[str, Any]:
    """Associate Step 3 outer/station diameters and axial lengths to verified calibrated silhouette regions."""
    if not sil_info or not sil_info.get("available"):
        return {
            "matched": False,
            "status": "unavailable",
            "corroborated": False,
            "paired_diam_dims": None,
            "ordered_lengths": None,
            "overall_length_dim": None,
            "station_matches": [],
            "conflicts": [],
            "missing_stations": [],
            "is_ambiguous": False,
            "reason": (sil_info or {}).get("reason") or "Verified rotational silhouette unavailable.",
        }

    base_regions = list(sil_info.get("regions") or [])
    if not base_regions:
        return {
            "matched": False,
            "status": "unavailable",
            "corroborated": False,
            "paired_diam_dims": None,
            "ordered_lengths": None,
            "overall_length_dim": None,
            "station_matches": [],
            "conflicts": [],
            "missing_stations": [],
            "is_ambiguous": False,
            "reason": "Silhouette has no calibrated regions.",
        }

    views_by_id = {v.get("id"): v for v in ((views_result or {}).get("views") or []) if v.get("id") is not None}
    n_reg = len(base_regions)

    # Deduplicate same-nominal identical dims across views only if reconciled? Preserve individual dims for view corroboration,
    # while checking whether extra length dim corresponds to overall envelope length.
    working_lengths = list(length_dims)
    overall_len_dim: Optional[dict[str, Any]] = None
    sil_tot_len = sum(float(rg["length_est"]) for rg in base_regions)
    if n_reg >= 2 and len(working_lengths) == n_reg + 1:
        # Check if one dim is overall length while remaining N sum cleanly to sil_tot_len
        sorted_by_nom = sorted(working_lengths, key=lambda l: float(l.get("nominal") or 0.0), reverse=True)
        top_l = sorted_by_nom[0]
        top_nom = float(top_l.get("nominal") or 0.0)
        rem = [l for l in working_lengths if l is not top_l]
        rem_sum = sum(float(l.get("nominal") or 0.0) for l in rem)
        if abs(top_nom - rem_sum) <= max(1.0, 0.08 * max(top_nom, 1.0)) and abs(top_nom - sil_tot_len) <= max(abs_tol, rel_tol * max(sil_tot_len, top_nom)):
            overall_len_dim = top_l
            working_lengths = rem

    # Check if explicit Z= annotations dictate forward (R01..Rn) or reverse (Rn..R01) traversal
    z_order_hint: Optional[bool] = None  # False=forward, True=reverse
    explicit_z_pairs: list[tuple[float, float]] = []
    for d in (*diam_dims, *working_lengths):
        meta = extract_rotational_callout_metadata(d.get("text") or "")
        if meta.get("z_start") is not None:
            zc, _, _ = _map_dim_to_silhouette_z(d, sil_info, views_by_id)
            if zc is not None:
                explicit_z_pairs.append((float(meta["z_start"]), zc))
    if len(explicit_z_pairs) >= 2:
        explicit_z_pairs.sort(key=lambda pair: pair[0])
        if explicit_z_pairs[-1][1] < explicit_z_pairs[0][1] - 5.0:
            z_order_hint = True
        elif explicit_z_pairs[-1][1] > explicit_z_pairs[0][1] + 5.0:
            z_order_hint = False

    # Allow single-taper or mirrored-Z only when explicit Z or neighboring stepped regions don't lock direction.
    has_asymmetric_neighbors = n_reg >= 2 and len({
        round(float(rg["diameter_est"]), 1) for rg in base_regions
    }) >= 2
    candidate_traversals = [z_order_hint] if z_order_hint is not None else ([False] if has_asymmetric_neighbors else [False, True])

    def _attempt_traversal(rev: bool) -> dict[str, Any]:
        regions = list(reversed(base_regions)) if rev else list(base_regions)

        # 1. Assign length_dims + inline station lengths
        # Collect inline lengths from taper/station diam_dims when no matching length_dim was extracted separately
        inline_len_holders: list[dict[str, Any]] = []
        for dd in diam_dims:
            m = extract_rotational_callout_metadata(dd.get("text") or "")
            if m.get("inline_length") is not None:
                inline_len_holders.append({
                    **dd,
                    "_is_inline_len": True,
                    "nominal": float(m["inline_length"]),
                })

        eff_lengths = list(working_lengths)
        for il in inline_len_holders:
            il_nom = float(il["nominal"])
            if not any(abs(float(l.get("nominal") or 0.0) - il_nom) <= 0.15 for l in eff_lengths):
                eff_lengths.append(il)

        if len(eff_lengths) != n_reg:
            return {
                "ok": False,
                "conflict": len(eff_lengths) > n_reg,
                "ambiguous": True,
                "reason": (
                    f"Axial length count ({len(eff_lengths)}) does not match "
                    f"calibrated silhouette region count ({n_reg})."
                ),
            }

        len_cost: list[list[Optional[float]]] = []
        for rg in regions:
            row: list[Optional[float]] = []
            rg_len = float(rg["length_est"])
            rg_zc = 0.5 * (float(rg["z0_px"]) + float(rg["z1_px"]))
            rg_px_len = max(12.0, float(rg.get("length_px") or (float(rg["z1_px"]) - float(rg["z0_px"]))))
            for ld in eff_lengths:
                l_nom = float(ld.get("nominal") or 0.0)
                if l_nom <= 0:
                    row.append(None)
                    continue
                tol_l = max(abs_tol, rel_tol * max(rg_len, l_nom))
                rel_err = abs(l_nom - rg_len) / max(rg_len, 1.0)
                if abs(l_nom - rg_len) > tol_l:
                    row.append(None)
                    continue
                zc, z_span, _ = _map_dim_to_silhouette_z(ld, sil_info, views_by_id)
                sp_pen = 0.0
                if zc is not None and z_span is not None:
                    inside = (rg["z0_px"] - 0.35 * rg_px_len) <= zc <= (rg["z1_px"] + 0.35 * rg_px_len)
                    ov = max(0.0, min(z_span[1], rg["z1_px"]) - max(z_span[0], rg["z0_px"]))
                    sp_dist = abs(zc - rg_zc) / max(rg_px_len, 1.0)
                    sp_pen = (0.0 if (inside or ov > 0) else 0.65) + 0.18 * sp_dist
                row.append(round(rel_err + sp_pen, 5))
            len_cost.append(row)

        len_assign, len_ambig, _ = _solve_bijective_min_cost(len_cost, len(eff_lengths))
        if len_assign is None:
            return {
                "ok": False,
                "conflict": True,
                "ambiguous": True,
                "reason": "Axial lengths could not match calibrated silhouette region lengths within tolerance.",
            }
        if len_ambig:
            # Disambiguate only if swapped columns hold equal nominals
            c0, c1 = None, None
            # _solve_bijective_min_cost returned ambiguous when >=2 near-tied permutations existed;
            # verify if all regions actually have indistinguishable different nominals without spatial anchors
            all_same_or_anchored = all(
                _map_dim_to_silhouette_z(eff_lengths[col], sil_info, views_by_id)[0] is not None
                for col in len_assign
            )
            distinct_noms = len({round(float(eff_lengths[col].get("nominal") or 0.0), 3) for col in len_assign})
            if not all_same_or_anchored and distinct_noms >= 2:
                return {
                    "ok": False,
                    "conflict": False,
                    "ambiguous": True,
                    "reason": "Ambiguous mapping between unequal axial lengths and silhouette regions.",
                }

        paired_lengths = [eff_lengths[c] for c in len_assign]

        # 2. Match diameters & taper callouts to each region
        # Build list of compatible (cost, diam_dim, taper_report) per region
        reg_candidates: list[list[tuple[float, int, dict[str, Any], Optional[dict[str, Any]]]]] = []
        taper_conflicts: list[dict[str, Any]] = []
        for r_idx, rg in enumerate(regions):
            cands_r: list[tuple[float, int, dict[str, Any], Optional[dict[str, Any]]]] = []
            rg_zc = 0.5 * (float(rg["z0_px"]) + float(rg["z1_px"]))
            rg_px_len = max(12.0, float(rg.get("length_px") or (float(rg["z1_px"]) - float(rg["z0_px"]))))
            for d_idx, dd in enumerate(diam_dims):
                meta = extract_rotational_callout_metadata(dd.get("text") or "")
                is_tap_dim = bool(meta.get("is_taper") or dd.get("type") == "taper")
                if is_tap_dim:
                    l_nom_r = float(paired_lengths[r_idx].get("nominal") or 0.0)
                    proxy = {**dd, "axial_length": dd.get("axial_length") or l_nom_r}
                    tv = verify_taper_against_silhouette(
                        proxy,
                        rg,
                        reversed_traversal=rev,
                        rel_tol=rel_tol,
                        abs_tol=abs_tol,
                    )
                    if not tv["verified"]:
                        if rg["region_type"] == "tapered":
                            taper_conflicts.append({
                                "region_id": rg.get("region_id"),
                                "dim_id": dd.get("id"),
                                "text": dd.get("text"),
                                "reasons": tv["reasons"],
                            })
                        continue
                    reg_dmax = max(float(rg["start_diameter_est"]), float(rg["end_diameter_est"]))
                    d_nom = max(
                        float(meta.get("start_diameter") or dd.get("nominal") or 0.0),
                        float(meta.get("end_diameter") or dd.get("nominal") or 0.0),
                    )
                    rel_err = abs(d_nom - reg_dmax) / max(reg_dmax, 1.0)
                    zc, _, _ = _map_dim_to_silhouette_z(dd, sil_info, views_by_id)
                    sp_pen = 0.0
                    if zc is not None:
                        inside = (rg["z0_px"] - 0.35 * rg_px_len) <= zc <= (rg["z1_px"] + 0.35 * rg_px_len)
                        sp_pen = (0.0 if inside else 0.55) + 0.15 * abs(zc - rg_zc) / max(rg_px_len, 1.0)
                    cands_r.append((round(rel_err + sp_pen, 5), d_idx, dd, tv))
                else:
                    if rg["region_type"] == "tapered":
                        continue
                    d_nom = float(dd.get("nominal") or 0.0)
                    reg_dia = float(rg["diameter_est"])
                    tol_d = max(abs_tol, rel_tol * max(reg_dia, d_nom))
                    if abs(d_nom - reg_dia) > tol_d:
                        continue
                    rel_err = abs(d_nom - reg_dia) / max(reg_dia, 1.0)
                    zc, _, _ = _map_dim_to_silhouette_z(dd, sil_info, views_by_id)
                    sp_pen = 0.0
                    if zc is not None:
                        inside = (rg["z0_px"] - 0.45 * rg_px_len) <= zc <= (rg["z1_px"] + 0.45 * rg_px_len)
                        sp_pen = (0.0 if inside else 0.45) + 0.15 * abs(zc - rg_zc) / max(rg_px_len, 1.0)
                    cands_r.append((round(rel_err + sp_pen, 5), d_idx, dd, None))
            cands_r.sort(key=lambda item: item[0])
            reg_candidates.append(cands_r)

        missing_regs = [regions[i].get("region_id") for i, c in enumerate(reg_candidates) if not c]
        if missing_regs:
            if taper_conflicts:
                return {
                    "ok": False,
                    "conflict": True,
                    "ambiguous": False,
                    "taper_conflicts": taper_conflicts,
                    "missing_stations": missing_regs,
                    "reason": "; ".join(taper_conflicts[0]["reasons"]),
                }
            return {
                "ok": False,
                "conflict": bool(taper_conflicts),
                "ambiguous": False,
                "taper_conflicts": taper_conflicts,
                "missing_stations": missing_regs,
                "reason": (
                    f"Missing or conflicting Step 3 diameter/taper specification for silhouette region(s): "
                    f"{', '.join(str(x) for x in missing_regs)}."
                ),
            }

        # Assign unique diam_dims first when enough distinct dims exist; allow symmetric reuse ONLY for flat steps
        # when all matching regions agree on diameter within corroboration tolerance.
        paired_diams: list[Optional[dict[str, Any]]] = [None] * n_reg
        taper_reports: list[Optional[dict[str, Any]]] = [None] * n_reg
        used_d_indices: set[int] = set()

        # First attempt strict 1-to-1 if len(diam_dims) >= n_reg
        if len(diam_dims) >= n_reg:
            d_cost: list[list[Optional[float]]] = []
            for r_idx in range(n_reg):
                row_d: list[Optional[float]] = [None] * len(diam_dims)
                for cost_v, d_idx, _, _ in reg_candidates[r_idx]:
                    row_d[d_idx] = cost_v
                d_cost.append(row_d)
            d_assign, d_ambig, total_d_cost = _solve_bijective_min_cost(d_cost, len(diam_dims))
            if d_assign is not None:
                if d_ambig:
                    # Check if swapped indices have genuinely different diameters without spatial anchors
                    distinct_d = len({round(float(diam_dims[c].get("nominal") or 0.0), 3) for c in d_assign})
                    anchored = any(_map_dim_to_silhouette_z(diam_dims[c], sil_info, views_by_id)[0] is not None for c in d_assign)
                    if distinct_d >= 2 and not anchored:
                        return {
                            "ok": False,
                            "conflict": False,
                            "ambiguous": True,
                            "reason": "Ambiguous association between multiple diameters and silhouette regions without axial anchors.",
                        }
                for r_idx, d_idx in enumerate(d_assign):
                    paired_diams[r_idx] = diam_dims[d_idx]
                    taper_reports[r_idx] = next((tv for _, di, _, tv in reg_candidates[r_idx] if di == d_idx), None)
                    used_d_indices.add(d_idx)
            elif len(diam_dims) > n_reg:
                return {
                    "ok": False,
                    "conflict": True,
                    "ambiguous": True,
                    "reason": (
                        f"Provided {len(diam_dims)} outer diameters cannot be uniquely assigned 1-to-1 to {n_reg} silhouette regions."
                    ),
                }

        if any(x is None for x in paired_diams):
            # Greedy unused assignment first (hardest-to-match regions with fewest candidates first),
            # then symmetric corroboration reuse only for identical cylindrical steps.
            order_r = sorted(range(n_reg), key=lambda idx: len(reg_candidates[idx]))
            for r_idx in order_r:
                if paired_diams[r_idx] is not None:
                    continue
                unused = [item for item in reg_candidates[r_idx] if item[1] not in used_d_indices]
                if unused:
                    _, d_idx, dd, tv = unused[0]
                    paired_diams[r_idx] = dd
                    taper_reports[r_idx] = tv
                    used_d_indices.add(d_idx)
            # Symmetric reuse pass for remaining unmatched regions
            for r_idx in range(n_reg):
                if paired_diams[r_idx] is not None:
                    continue
                rg = regions[r_idx]
                if rg["region_type"] == "tapered":
                    return {
                        "ok": False,
                        "conflict": False,
                        "ambiguous": False,
                        "reason": f"Tapered region {rg.get('region_id')} requires its own explicit taper callout.",
                    }
                best_reuse = reg_candidates[r_idx][0]
                _, d_idx, dd, tv = best_reuse
                d_nom = float(dd.get("nominal") or 0.0)
                reg_dia = float(rg["diameter_est"])
                corrob_tol = max(abs_tol, 0.14 * max(d_nom, reg_dia))
                if abs(d_nom - reg_dia) > corrob_tol:
                    return {
                        "ok": False,
                        "conflict": False,
                        "ambiguous": False,
                        "reason": f"Region {rg.get('region_id')} (est. Ø{reg_dia:g}) lacks matching diameter dimension.",
                    }
                paired_diams[r_idx] = dd
                taper_reports[r_idx] = tv

        # Check taper neighbor boundary continuity along traversal order
        for r_idx in range(n_reg - 1):
            st_cur_d = paired_diams[r_idx]
            st_nxt_d = paired_diams[r_idx + 1]
            rg_cur = regions[r_idx]
            rg_nxt = regions[r_idx + 1]
            m_cur = extract_rotational_callout_metadata(st_cur_d.get("text") or "")
            m_nxt = extract_rotational_callout_metadata(st_nxt_d.get("text") or "")
            if m_nxt.get("is_taper") and m_nxt.get("start_diameter") is not None and m_nxt.get("end_diameter") is not None:
                c_end = float(m_cur.get("end_diameter") if m_cur.get("end_diameter") is not None else st_cur_d.get("nominal"))
                n_start = float(m_nxt["start_diameter"])
                n_end = float(m_nxt["end_diameter"])
                if abs(c_end - n_start) > max(1.0, 0.12 * max(c_end, n_start)) and abs(c_end - n_end) <= max(1.0, 0.12 * max(c_end, n_end)):
                    # Check silhouette interface continuity
                    sil_cur_end = float(rg_cur["start_diameter_est"] if rev else rg_cur["end_diameter_est"])
                    sil_nxt_start = float(rg_nxt["end_diameter_est"] if rev else rg_nxt["start_diameter_est"])
                    if abs(sil_cur_end - sil_nxt_start) <= max(2.0, 0.18 * max(sil_cur_end, 1.0)):
                        return {
                            "ok": False,
                            "conflict": True,
                            "ambiguous": False,
                            "taper_conflicts": [{
                                "region_id": rg_nxt.get("region_id"),
                                "dim_id": st_nxt_d.get("id"),
                                "text": st_nxt_d.get("text"),
                                "reasons": [
                                    f"Taper direction conflict with adjacent station: taper Ø{n_start:g}->Ø{n_end:g} reverses silhouette continuity at Ø{c_end:g}."
                                ],
                            }],
                            "reason": (
                                f"Taper direction conflict: Ø{n_start:g}->Ø{n_end:g} does not match adjacent station Ø{c_end:g} silhouette continuity."
                            ),
                        }

        station_matches = []
        for idx, (rg, dd, ld, tv) in enumerate(zip(regions, paired_diams, paired_lengths, taper_reports), start=1):
            station_matches.append({
                "sequence": idx,
                "region_id": rg.get("region_id"),
                "region_type": rg.get("region_type"),
                "diameter_dim_id": dd.get("id"),
                "diameter_text": dd.get("text"),
                "length_dim_id": None if ld.get("_is_inline_len") else ld.get("id"),
                "length_text": ld.get("text"),
                "length_nominal": float(ld.get("nominal") or 0.0),
                "silhouette_diameter_est": rg.get("diameter_est"),
                "silhouette_length_est": rg.get("length_est"),
                "taper_verification": tv,
            })

        total_score = sum(
            min((c for c, di, _, _ in reg_candidates[i] if diam_dims[di] is paired_diams[i]), default=0.0)
            for i in range(n_reg)
        )
        return {
            "ok": True,
            "reversed_traversal": rev,
            "score": total_score,
            "paired_diam_dims": paired_diams,
            "ordered_lengths": paired_lengths,
            "overall_length_dim": overall_len_dim,
            "station_matches": station_matches,
        }

    attempts = [_attempt_traversal(rev) for rev in candidate_traversals]
    successes = [att for att in attempts if att.get("ok")]
    if successes:
        best = min(successes, key=lambda a: (0 if not a["reversed_traversal"] else 1, a["score"]))
        return {
            "matched": True,
            "status": "corroborated",
            "corroborated": True,
            "axis_orientation": sil_info.get("axis_orientation"),
            "view_id": sil_info.get("view_id"),
            "view_type": sil_info.get("view_type"),
            "reversed_traversal": best["reversed_traversal"],
            "paired_diam_dims": best["paired_diam_dims"],
            "ordered_lengths": best["ordered_lengths"],
            "overall_length_dim": best["overall_length_dim"],
            "station_matches": best["station_matches"],
            "conflicts": [],
            "missing_stations": [],
            "is_ambiguous": False,
            "reason": None,
        }

    # Prefer explicit conflict failure reason over secondary ambiguity
    conflict_att = next((a for a in attempts if a.get("conflict")), attempts[0])
    return {
        "matched": False,
        "status": "conflict" if conflict_att.get("conflict") else "ambiguous",
        "corroborated": False,
        "axis_orientation": sil_info.get("axis_orientation"),
        "view_id": sil_info.get("view_id"),
        "view_type": sil_info.get("view_type"),
        "paired_diam_dims": None,
        "ordered_lengths": None,
        "overall_length_dim": overall_len_dim,
        "station_matches": [],
        "conflicts": list(conflict_att.get("taper_conflicts") or []),
        "missing_stations": list(conflict_att.get("missing_stations") or []),
        "is_ambiguous": bool(conflict_att.get("ambiguous") or not conflict_att.get("conflict")),
        "reason": conflict_att.get("reason") or "Unable to associate dimensions with rotational silhouette.",
    }


def _match_diameter_to_lengths_by_geometry(
    diam_dims: Sequence[dict[str, Any]],
    length_dims: Sequence[dict[str, Any]],
    *,
    axis: Optional[str] = None,
    verified_silhouette: Optional[dict[str, Any]] = None,
    views_result: Optional[dict[str, Any]] = None,
) -> tuple[Optional[list[dict[str, Any]]], bool, Optional[str]]:
    """Pair shaft diameters with ordered axial segment lengths.

    Prefers verified calibrated silhouette corroboration when available. Without a verified
    silhouette, supports exact spatial alignment (horizontal X or vertical Y) and verified
    spatial symmetric stepped shafts while failing closed on ambiguous/uncorroborated counts.
    """
    if verified_silhouette and verified_silhouette.get("available"):
        sil_match = match_stations_to_silhouette(
            diam_dims,
            length_dims,
            verified_silhouette,
            views_result=views_result,
        )
        if sil_match.get("matched") and sil_match.get("paired_diam_dims"):
            # Re-order paired_diam_dims to match caller's input length_dims sequence if needed
            ord_lens = sil_match.get("ordered_lengths") or []
            if len(ord_lens) == len(length_dims):
                by_len_id = {id(ld): pd for ld, pd in zip(ord_lens, sil_match["paired_diam_dims"])}
                if all(id(ld) in by_len_id for ld in length_dims):
                    return [by_len_id[id(ld)] for ld in length_dims], False, None
            return list(sil_match["paired_diam_dims"]), False, None
        return None, True, sil_match.get("reason") or "Rotational silhouette association failed."

    n_len = len(length_dims)
    n_dia = len(diam_dims)
    if n_len == 0 or n_dia == 0:
        return None, True, "Missing diameters or axial segment lengths."

    eff_axis = axis or _infer_dominant_axis(length_dims, diam_dims)
    all_len_have_ax = all(_bbox_axis_span(ld, eff_axis) is not None for ld in length_dims)
    all_dia_have_ax = all(_bbox_center_axis(dd, eff_axis) is not None for dd in diam_dims)

    unique_diams: dict[float, dict[str, Any]] = {}
    for d in diam_dims:
        unique_diams.setdefault(round(float(d["nominal"]), 4), d)
    ordered_diams = sorted(
        unique_diams.values(),
        key=lambda d: ((_bbox_center_axis(d, eff_axis) if _bbox_center_axis(d, eff_axis) is not None else 0.0), d["nominal"]),
    )

    if len(ordered_diams) == n_len:
        distinct_len_vals = {round(float(l["nominal"]), 4) for l in length_dims}
        if (
            n_len >= 2
            and len(distinct_len_vals) >= 2
            and not (all_len_have_ax and all_dia_have_ax)
            and not any(
                extract_rotational_callout_metadata(d.get("text", ""))["z_start"] is not None
                or extract_rotational_callout_metadata(d.get("text", ""))["inline_length"] is not None
                for d in diam_dims
            )
        ):
            return (
                None,
                True,
                f"Ambiguous association between {n_len} diameters and {n_len} unequal axial lengths without coordinate/view links.",
            )
        if all_len_have_ax and all_dia_have_ax and n_len == len(ordered_diams):
            remaining = list(ordered_diams)
            paired: list[dict[str, Any]] = []
            for ld in length_dims:
                a0, a1 = _bbox_axis_span(ld, eff_axis) or (0.0, 0.0)
                la = 0.5 * (a0 + a1)
                inside = [
                    dd for dd in remaining
                    if a0 - 12.0 <= (_bbox_center_axis(dd, eff_axis) or 0.0) <= a1 + 12.0
                ]
                pool = inside if inside else remaining
                best = min(pool, key=lambda dd: abs((_bbox_center_axis(dd, eff_axis) or 0.0) - la))
                paired.append(best)
                remaining.remove(best)
            return paired, False, None
        return ordered_diams, False, None

    # Symmetrical 3-segment stepped shaft (2 unique diameters, 3 lengths) without verified silhouette:
    # Allow [lower, higher, lower] unless spatial anchors explicitly place `lower` strictly inside
    # the middle segment or `higher` strictly outside it (spatial contradiction).
    if len(ordered_diams) == 2 and n_len == 3:
        first, second = ordered_diams
        higher = max((first, second), key=lambda d: d["nominal"])
        lower = min((first, second), key=lambda d: d["nominal"])
        if all_len_have_ax and all_dia_have_ax:
            c_high = _bbox_center_axis(higher, eff_axis)
            c_low = _bbox_center_axis(lower, eff_axis)
            sp0 = _bbox_axis_span(length_dims[0], eff_axis)
            sp1 = _bbox_axis_span(length_dims[1], eff_axis)
            sp2 = _bbox_axis_span(length_dims[2], eff_axis)
            if c_low is not None and sp1 and (sp1[0] + 4.0 < c_low < sp1[1] - 4.0):
                if not (sp0 and sp0[0] - 12.0 <= c_low <= sp0[1] + 12.0) and not (sp2 and sp2[0] - 12.0 <= c_low <= sp2[1] + 12.0):
                    return (
                        None,
                        True,
                        "Smaller diameter lies inside middle segment, contradicting symmetric stepped [low, high, low] assumption.",
                    )
        return [lower, higher, lower], False, None

    return (
        None,
        True,
        f"Cannot uniquely associate {len(ordered_diams)} shaft diameter(s) with {n_len} axial length(s).",
    )


def validate_rotational_stations(
    stations: Sequence[dict[str, Any]],
    total_axial_length: Optional[float] = None,
) -> dict[str, Any]:
    """Validate station ordering, positive values, contiguous boundaries, and overall envelope match."""
    errors: list[str] = []
    warnings: list[str] = []
    ordering_valid = True
    boundary_valid = True

    if not stations:
        return {
            "ordering_valid": False,
            "boundary_valid": False,
            "complete": False,
            "manual_review_required": True,
            "errors": ["No rotational stations could be constructed."],
            "warnings": [],
        }

    prev_z_start: Optional[float] = None
    prev_z_end: Optional[float] = None
    prev_seq: Optional[int] = None

    for idx, st in enumerate(stations):
        sid = st.get("station_id") or f"S{idx + 1:03d}"
        if st.get("station_status") == "invalid_order":
            ordering_valid = False
            for reason in st.get("review_reasons") or ["Invalid station ordering."]:
                msg = f"{sid}: {reason}"
                if msg not in errors:
                    errors.append(msg)
        seq = st.get("sequence")
        if isinstance(seq, int):
            if prev_seq is not None and seq <= prev_seq:
                ordering_valid = False
                msg = f"{sid}: Non-increasing station sequence ({seq} after {prev_seq})."
                errors.append(msg)
                st["needs_review"] = True
                st["excluded_from_auto_build"] = True
                st["station_status"] = "invalid_order"
                st.setdefault("review_reasons", []).append(msg)
            prev_seq = seq

        d_main = st.get("diameter")
        d0 = st.get("start_diameter")
        d1 = st.get("end_diameter")
        ax_len = st.get("axial_length")
        zs = st.get("z_start")
        ze = st.get("z_end")

        for label_d, val_d in (("diameter", d_main), ("start_diameter", d0), ("end_diameter", d1)):
            if val_d is not None and float(val_d) <= 0.0:
                boundary_valid = False
                msg = f"{sid}: Non-positive {label_d} ({val_d})."
                errors.append(msg)
                st["needs_review"] = True
                st["excluded_from_auto_build"] = True
                st["station_status"] = "invalid_order"
                st.setdefault("review_reasons", []).append(msg)

        if d_main is None and (d0 is None or d1 is None):
            msg = f"{sid}: Missing station diameter."
            warnings.append(msg)
            st["needs_review"] = True
            st["excluded_from_auto_build"] = True
            if st.get("station_status") == "resolved":
                st["station_status"] = "incomplete"
            st.setdefault("review_reasons", []).append(msg)

        if ax_len is None:
            msg = f"{sid}: Missing axial length."
            warnings.append(msg)
            st["needs_review"] = True
            st["excluded_from_auto_build"] = True
            if st.get("station_status") == "resolved":
                st["station_status"] = "incomplete"
            st.setdefault("review_reasons", []).append(msg)
        elif float(ax_len) <= 0.0:
            boundary_valid = False
            msg = f"{sid}: Non-positive axial length ({ax_len})."
            errors.append(msg)
            st["needs_review"] = True
            st["excluded_from_auto_build"] = True
            st["station_status"] = "invalid_order"
            st.setdefault("review_reasons", []).append(msg)

        if zs is not None:
            if float(zs) < -1e-4:
                ordering_valid = False
                msg = f"{sid}: Negative axial position Z={zs:g}."
                errors.append(msg)
                st["needs_review"] = True
                st["excluded_from_auto_build"] = True
                st["station_status"] = "invalid_order"
                st.setdefault("review_reasons", []).append(msg)
            if prev_z_start is not None and float(zs) < prev_z_start - 1e-4:
                ordering_valid = False
                msg = f"{sid}: Station Z={zs:g} precedes prior station Z={prev_z_start:g}."
                errors.append(msg)
                st["needs_review"] = True
                st["excluded_from_auto_build"] = True
                st["station_status"] = "invalid_order"
                st.setdefault("review_reasons", []).append(msg)
            if prev_z_end is not None and st.get("feature_type") != "step":
                if float(zs) < prev_z_end - 1e-3:
                    boundary_valid = False
                    msg = f"{sid}: Axial overlap (z_start={zs:g} < prior z_end={prev_z_end:g})."
                    errors.append(msg)
                    st["needs_review"] = True
                    st["excluded_from_auto_build"] = True
                    st["station_status"] = "invalid_order"
                    st.setdefault("review_reasons", []).append(msg)
                elif float(zs) > prev_z_end + 1e-3:
                    boundary_valid = False
                    msg = f"{sid}: Axial gap between stations (prior z_end={prev_z_end:g}, z_start={zs:g})."
                    errors.append(msg)
                    st["needs_review"] = True
                    st["excluded_from_auto_build"] = True
                    if st.get("station_status") == "resolved":
                        st["station_status"] = "incomplete"
                    st.setdefault("review_reasons", []).append(msg)
            prev_z_start = float(zs)
            if ze is not None:
                prev_z_end = float(ze)

    if total_axial_length is not None and total_axial_length > 0:
        resolved_sequential = [
            st for st in stations
            if st.get("axial_length") is not None
            and not st.get("excluded_from_auto_build")
            and st.get("segment_type") in ("cylindrical", "stepped", "tapered")
        ]
        # Only sum stations when >1 partition segment exists (not when single step rides on base cylinder)
        if len(resolved_sequential) >= 2 and all(st.get("feature_type") != "step" for st in resolved_sequential):
            seg_sum = sum(float(st["axial_length"]) for st in resolved_sequential)
            if abs(seg_sum - float(total_axial_length)) > 0.05:
                boundary_valid = False
                msg = (
                    f"Segment axial length sum ({seg_sum:g}) does not match overall length "
                    f"({float(total_axial_length):g})."
                )
                errors.append(msg)
                for st in resolved_sequential:
                    st["needs_review"] = True
                    st["excluded_from_auto_build"] = True
                    if st.get("station_status") == "resolved":
                        st["station_status"] = "conflict"
                    st.setdefault("review_reasons", []).append(msg)

    complete = all(
        st.get("station_status") == "resolved"
        and not st.get("needs_review")
        and st.get("diameter") is not None
        and st.get("axial_length") is not None
        for st in stations
    )
    manual_review_required = bool(errors or warnings or not complete or any(st.get("needs_review") for st in stations))
    return {
        "ordering_valid": ordering_valid,
        "boundary_valid": boundary_valid,
        "complete": complete,
        "manual_review_required": manual_review_required,
        "errors": errors,
        "warnings": warnings,
    }


def build_rotational_profile_from_station_dims(
    station_dims: Sequence[dict[str, Any]],
    sheet_unit: str,
    reconcile_info: dict[str, Any],
    total_axial_length: Optional[float] = None,
    excluded_dims: Sequence[dict[str, Any]] | None = None,
    verified_silhouette: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Assemble and validate a rotational profile when explicit station/taper callouts exist."""
    conflict_ids = reconcile_info["conflict_dim_ids"]
    corroborated_views = reconcile_info["corroborated_views_by_id"]
    reconciled_refs = reconcile_info["reconciled_refs_by_id"]

    # Detect explicit ordering conflicts before sorting when caller supplied numbered stations/Z positions
    explicit_z_inputs = [
        (i, extract_rotational_callout_metadata(d.get("text", "")))
        for i, d in enumerate(station_dims)
    ]
    declared_order_bad = False
    for prev, nxt in zip(explicit_z_inputs, explicit_z_inputs[1:]):
        zs0 = prev[1]["z_start"]
        zs1 = nxt[1]["z_start"]
        seq0 = prev[1]["explicit_seq"]
        seq1 = nxt[1]["explicit_seq"]
        if zs0 is not None and zs1 is not None and zs1 < zs0 - 1e-4:
            declared_order_bad = True
        if seq0 is not None and seq1 is not None and seq1 <= seq0:
            declared_order_bad = True

    sorted_dims = sorted(
        list(enumerate(station_dims)),
        key=lambda pair: (
            0 if extract_rotational_callout_metadata(pair[1].get("text", ""))["z_start"] is not None else 1,
            extract_rotational_callout_metadata(pair[1].get("text", ""))["z_start"]
            if extract_rotational_callout_metadata(pair[1].get("text", ""))["z_start"] is not None
            else (
                extract_rotational_callout_metadata(pair[1].get("text", ""))["explicit_seq"]
                if extract_rotational_callout_metadata(pair[1].get("text", ""))["explicit_seq"] is not None
                else pair[0]
            ),
            pair[0],
        ),
    )

    stations: list[dict[str, Any]] = []
    missing_dims: list[dict[str, Any]] = []
    ambiguous_dims: list[dict[str, Any]] = []
    cursor_z = 0.0

    for seq_idx, (_, d) in enumerate(sorted_dims, start=1):
        meta = extract_rotational_callout_metadata(d.get("text", ""))
        did = d.get("id")
        is_conflict = did in conflict_ids or bool(d.get("cross_view_conflict"))
        seg_len = meta["inline_length"]
        z0 = meta["z_start"]

        if meta["is_taper"]:
            d0 = meta["start_diameter"] if meta["start_diameter"] is not None else d.get("nominal")
            d1 = meta["end_diameter"]
            ang = meta["taper_angle_deg"]
            if d0 is not None and d1 is None and ang is not None and seg_len is not None and seg_len > 0:
                tdir = meta.get("taper_direction")
                if tdir in ("converging", "diverging"):
                    delta_d = 2.0 * float(seg_len) * math.tan(math.radians(float(ang)))
                    cand_d1 = round(float(d0) - delta_d, 6) if tdir == "converging" else round(float(d0) + delta_d, 6)
                    if cand_d1 > 0:
                        d1 = cand_d1
                # Angle alone without converging/diverging direction remains ambiguous (d1 stays None)
            if ang is None and d0 is not None and d1 is not None and seg_len and seg_len > 0:
                ang = round(math.degrees(math.atan2(abs(float(d0) - float(d1)) / 2.0, float(seg_len))), 4)
            seg_type = "tapered"
            trans_type = "taper"
            d_main = max(float(d0), float(d1)) if (d0 is not None and d1 is not None) else (float(d0) if d0 is not None else None)
        else:
            d0 = d.get("nominal")
            d1 = d0
            ang = None
            seg_type = "stepped" if len(sorted_dims) > 1 else "cylindrical"
            trans_type = "step" if (len(sorted_dims) > 1 and seq_idx > 1) else "straight"
            d_main = d0

        if z0 is None and seg_len is not None:
            z0 = round(cursor_z, 6)
        z1 = round(z0 + seg_len, 6) if (z0 is not None and seg_len is not None) else None
        if z1 is not None and z1 > cursor_z:
            cursor_z = z1

        reasons: list[str] = []
        status = "resolved"
        if is_conflict:
            status = "conflict"
            reasons.append("Dimension participates in a cross-view or station conflict.")
        if declared_order_bad:
            status = "invalid_order"
            reasons.append("Input axial stations/Z-positions are not monotonically ordered.")
        if meta["is_taper"] and (d0 is None or d1 is None):
            status = "incomplete" if status == "resolved" else status
            reasons.append("Tapered segment requires both explicit start and end diameters.")
            missing_dims.append({"dim_id": did, "text": d.get("text"), "missing": "taper_end_diameter"})
        elif d_main is None:
            status = "incomplete" if status == "resolved" else status
            reasons.append("Missing diameter.")
            missing_dims.append({"dim_id": did, "text": d.get("text"), "missing": "diameter"})
        if seg_len is None or seg_len <= 0:
            status = "incomplete" if status == "resolved" else status
            reasons.append("Missing positive axial segment length.")
            missing_dims.append({"dim_id": did, "text": d.get("text"), "missing": "axial_length"})

        needs_review = bool(reasons) or status != "resolved"
        conf_raw = d.get("confidence") or (d.get("parsed") or {}).get("confidence") or 0.85
        conf = round(max(0.15, float(conf_raw) - (0.5 if is_conflict else 0.0) - (0.25 if reasons and not is_conflict else 0.0)), 3)
        refs = [_make_ref(d, "taper" if meta["is_taper"] else "diameter", is_canonical=True)] + list(reconciled_refs.get(did) or [])
        views_seen = list(corroborated_views.get(did) or [str(d.get("view_type") or "unknown")])

        st = RotationalStation(
            station_id=f"S{seq_idx:03d}",
            sequence=seq_idx,
            segment_type=seg_type,
            transition_type=trans_type,
            diameter=round(float(d_main), 6) if d_main is not None else None,
            start_diameter=round(float(d0), 6) if d0 is not None else None,
            end_diameter=round(float(d1), 6) if d1 is not None else None,
            taper_angle_deg=ang,
            axial_position=z0,
            z_start=z0,
            z_end=z1,
            axial_length=round(float(seg_len), 6) if seg_len is not None else None,
            feature_type=("taper" if meta["is_taper"] else "shaft_segment"),
            source_dim_id=did,
            source_text=d.get("text"),
            diameter_source_dim_id=did,
            diameter_source_text=d.get("text"),
            length_source_dim_id=did if seg_len is not None else None,
            length_source_text=d.get("text") if seg_len is not None else None,
            source_view_id=d.get("view_id"),
            source_view_type=d.get("view_type"),
            source_view_label=d.get("view_label"),
            source_page=(d.get("view") or {}).get("page"),
            balloon_number=d.get("balloon_number"),
            length_balloon_number=d.get("balloon_number") if seg_len is not None else None,
            source_references=refs,
            reconciled_from_views=views_seen,
            confidence=conf,
            confidence_level=_confidence_label(conf),
            station_status=status,
            needs_review=needs_review,
            excluded_from_auto_build=needs_review,
            review_reasons=reasons,
        )
        stations.append(st.to_dict())

    for ed in (excluded_dims or []):
        ambiguous_dims.append(
            {
                "dim_id": ed.get("id"),
                "text": ed.get("characteristic") or ed.get("text"),
                "reason": "unresolved_or_ambiguous_view_assignment",
            }
        )

    validation = validate_rotational_stations(stations, total_axial_length=total_axial_length)
    sil_summary: dict[str, Any] = {
        "available": bool(verified_silhouette and verified_silhouette.get("available")),
        "corroborated": False,
        "status": "unavailable",
        "view_id": (verified_silhouette or {}).get("view_id"),
        "view_type": (verified_silhouette or {}).get("view_type"),
        "axis_orientation": (verified_silhouette or {}).get("axis_orientation"),
        "profile_kind": ((verified_silhouette or {}).get("silhouette") or {}).get("profile_kind"),
        "region_count": len((verified_silhouette or {}).get("regions") or []),
        "conflicts": [],
        "warnings": [],
    }
    if verified_silhouette and verified_silhouette.get("available"):
        regs = list(verified_silhouette.get("regions") or [])
        if len(regs) == len(stations):
            taper_confs: list[dict[str, Any]] = []
            # Check station-to-region agreement in forward or reverse if single-region taper without explicit Z
            rev_mode = False
            if len(regs) == 1 and stations[0].get("segment_type") == "tapered" and stations[0].get("z_start") is None:
                tv_fwd = verify_taper_against_silhouette(stations[0], regs[0], reversed_traversal=False)
                tv_rev = verify_taper_against_silhouette(stations[0], regs[0], reversed_traversal=True)
                if not tv_fwd["verified"] and tv_rev["verified"]:
                    rev_mode = True
            iter_regs = list(reversed(regs)) if rev_mode else regs
            for idx_st, (st, rg) in enumerate(zip(stations, iter_regs)):
                st["silhouette_region_id"] = rg.get("region_id")
                if st.get("segment_type") == "tapered":
                    tv = verify_taper_against_silhouette(st, rg, reversed_traversal=rev_mode)
                    if not tv["verified"]:
                        st["needs_review"] = True
                        st["excluded_from_auto_build"] = True
                        st["station_status"] = "conflict"
                        st.setdefault("review_reasons", []).extend(tv["reasons"])
                        taper_confs.append({"station_id": st.get("station_id"), "region_id": rg.get("region_id"), "reasons": tv["reasons"]})
                        for rsn in tv["reasons"]:
                            if rsn not in validation["errors"]:
                                validation["errors"].append(rsn)
                    else:
                        st["silhouette_corroborated"] = True
                elif st.get("diameter") is not None and rg.get("diameter_est") is not None:
                    d_nom = float(st["diameter"])
                    rg_d = float(rg["diameter_est"])
                    tol_d = max(2.0, 0.22 * max(d_nom, rg_d))
                    if abs(d_nom - rg_d) > tol_d:
                        msg = f"{st.get('station_id')}: Diameter Ø{d_nom:g} conflicts with silhouette region {rg.get('region_id')} (est. Ø{rg_d:g})."
                        st["needs_review"] = True
                        st["excluded_from_auto_build"] = True
                        st["station_status"] = "conflict"
                        st.setdefault("review_reasons", []).append(msg)
                        taper_confs.append({"station_id": st.get("station_id"), "region_id": rg.get("region_id"), "reasons": [msg]})
                        validation["errors"].append(msg)
                    else:
                        st["silhouette_corroborated"] = True
            sil_summary["conflicts"] = taper_confs
            sil_summary["corroborated"] = not taper_confs and all(st.get("silhouette_corroborated") for st in stations)
            sil_summary["status"] = "conflict" if taper_confs else ("corroborated" if sil_summary["corroborated"] else "partial")
            if taper_confs:
                validation["manual_review_required"] = True
                validation["complete"] = False
        else:
            msg = f"Station count ({len(stations)}) differs from verified silhouette region count ({len(regs)})."
            sil_summary["warnings"].append(msg)
            validation["warnings"].append(msg)

    if ambiguous_dims or reconcile_info["conflicts"]:
        validation["manual_review_required"] = True
    kinds = {st["segment_type"] for st in stations}
    if any(st["station_status"] != "resolved" for st in stations) and not any(st["station_status"] == "resolved" for st in stations):
        profile_kind = "incomplete"
    elif "tapered" in kinds and len(kinds) == 1:
        profile_kind = "tapered"
    elif "tapered" in kinds:
        profile_kind = "mixed"
    elif len(stations) > 1 or "stepped" in kinds:
        profile_kind = "stepped"
    else:
        profile_kind = "straight"

    resolved_stations = [st for st in stations if not st.get("excluded_from_auto_build")]
    max_dia = max((float(st["diameter"]) for st in resolved_stations if st.get("diameter")), default=None)
    tot_len = total_axial_length
    if tot_len is None and resolved_stations and all(st.get("axial_length") is not None for st in resolved_stations):
        tot_len = round(sum(float(st["axial_length"]) for st in resolved_stations), 6)

    return {
        "schema_version": "1.0",
        "unit": sheet_unit,
        "axis": "z",
        "part_class": "TURNED",
        "profile_kind": profile_kind,
        "total_axial_length": tot_len,
        "outer_max_diameter": max_dia,
        "station_count": len(stations),
        "resolved_station_count": len(resolved_stations),
        "stations": stations,
        "duplicates": reconcile_info["duplicates"],
        "conflicts": reconcile_info["conflicts"],
        "missing_dimensions": missing_dims,
        "ambiguous_dimensions": ambiguous_dims,
        "silhouette_corroboration": sil_summary,
        "validation": validation,
        "warnings": list(dict.fromkeys([*validation["errors"], *validation["warnings"]])),
    }


def assemble_rotational_profile_summary(
    *,
    sheet_unit: str,
    features: Sequence[dict[str, Any]],
    dim_by_id: dict[Any, dict[str, Any]],
    reconcile_info: dict[str, Any],
    missing_dimensions: Sequence[dict[str, Any]] | None = None,
    ambiguous_dimensions: Sequence[dict[str, Any]] | None = None,
    extra_warnings: Sequence[str] | None = None,
    total_axial_length: Optional[float] = None,
    verified_silhouette: Optional[dict[str, Any]] = None,
    silhouette_corroboration: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build normalized `rotational_profile` payload from reconciled turned features."""
    conflict_ids = reconcile_info["conflict_dim_ids"]
    corroborated_views = reconcile_info["corroborated_views_by_id"]
    reconciled_refs = reconcile_info["reconciled_refs_by_id"]

    shaft_feats = [f for f in features if f.get("type") in ("shaft_segment", "taper")]
    step_feats = [f for f in features if f.get("type") == "step"]
    outer = next((f for f in features if f.get("type") == "outer_cylinder"), None)

    stations: list[dict[str, Any]] = []
    missing_list = list(missing_dimensions or [])
    ambiguous_list = list(ambiguous_dimensions or [])

    if shaft_feats:
        cursor_z = 0.0
        has_taper_feat = False
        has_cyl_feat = False
        for idx, sf in enumerate(sorted(shaft_feats, key=lambda x: int(x.get("sequence") or 0)), start=1):
            is_taper = sf.get("type") == "taper"
            d_val = sf.get("diameter")
            d0_val = sf.get("start_diameter") if is_taper else d_val
            d1_val = sf.get("end_diameter") if is_taper else d_val
            if d_val is None and d0_val is not None and d1_val is not None:
                d_val = max(float(d0_val), float(d1_val))
            l_val = sf.get("length")
            z0_explicit = sf.get("z_start")
            z1_explicit = sf.get("z_end")
            z0 = round(float(z0_explicit), 6) if z0_explicit is not None else round(cursor_z, 6)
            z1 = (
                round(float(z1_explicit), 6)
                if z1_explicit is not None
                else (round(z0 + float(l_val), 6) if l_val is not None else None)
            )
            if z1 is not None:
                cursor_z = max(cursor_z, z1)
            did = sf.get("source_dim_id")
            lid = sf.get("length_source_dim_id")
            d_dim = dim_by_id.get(did)
            l_dim = dim_by_id.get(lid)
            refs: list[dict[str, Any]] = []
            if d_dim is not None:
                refs.append(_make_ref(d_dim, "taper" if is_taper else "diameter", is_canonical=True))
                refs.extend(reconciled_refs.get(did) or [])
            if l_dim is not None:
                refs.append(_make_ref(l_dim, "length", is_canonical=True))
                refs.extend(reconciled_refs.get(lid) or [])
            in_conflict = did in conflict_ids or lid in conflict_ids or bool(sf.get("needs_review"))
            reasons: list[str] = []
            status = "resolved"
            if did in conflict_ids or lid in conflict_ids:
                status = "conflict"
                reasons.append("Segment source dimension conflicts across views.")
            if is_taper:
                has_taper_feat = True
                if d0_val is None or d1_val is None or float(d0_val) <= 0 or float(d1_val) <= 0:
                    status = "incomplete" if status == "resolved" else status
                    reasons.append("Tapered segment requires positive start and end diameters.")
            else:
                has_cyl_feat = True
                if d_val is None or float(d_val) <= 0:
                    status = "incomplete" if status == "resolved" else status
                    reasons.append("Missing positive diameter.")
            if l_val is None or float(l_val) <= 0:
                status = "incomplete" if status == "resolved" else status
                reasons.append("Missing positive axial length.")
            needs_review = bool(reasons) or bool(sf.get("needs_review"))
            c_base = min(
                [float(x.get("confidence")) for x in (d_dim, l_dim) if x and x.get("confidence") is not None] or [0.85]
            )
            if corroborated_views.get(did) and len(corroborated_views[did]) > 1:
                c_base = min(0.98, c_base + 0.05)
            if in_conflict:
                c_base = min(c_base, 0.25)
            views_seen = list(dict.fromkeys([
                *(corroborated_views.get(did) or ([str(sf.get("source_view_type"))] if sf.get("source_view_type") else [])),
                *(corroborated_views.get(lid) or []),
            ]))
            seg_t = "tapered" if is_taper else ("cylindrical" if len(shaft_feats) == 1 else "stepped")
            trans_t = "taper" if is_taper else ("straight" if idx == 1 else "step")
            stations.append(
                RotationalStation(
                    station_id=f"S{idx:03d}",
                    sequence=idx,
                    segment_type=seg_t,
                    transition_type=trans_t,
                    diameter=float(d_val) if d_val is not None else None,
                    start_diameter=float(d0_val) if d0_val is not None else None,
                    end_diameter=float(d1_val) if d1_val is not None else None,
                    taper_angle_deg=sf.get("taper_angle_deg"),
                    axial_position=z0,
                    z_start=z0,
                    z_end=z1,
                    axial_length=float(l_val) if l_val is not None else None,
                    feature_id=sf.get("feature_id"),
                    feature_type="taper" if is_taper else "shaft_segment",
                    source_dim_id=did,
                    source_text=sf.get("source_text"),
                    diameter_source_dim_id=did,
                    diameter_source_text=sf.get("source_text"),
                    length_source_dim_id=lid,
                    length_source_text=sf.get("length_source_text"),
                    source_view_id=sf.get("source_view_id"),
                    source_view_type=sf.get("source_view_type"),
                    source_view_label=sf.get("source_view_label"),
                    source_page=sf.get("source_page"),
                    balloon_number=sf.get("balloon_number"),
                    length_balloon_number=(l_dim or {}).get("balloon_number"),
                    source_references=refs,
                    reconciled_from_views=views_seen,
                    confidence=round(c_base, 3),
                    confidence_level=_confidence_label(c_base),
                    station_status=status,
                    needs_review=needs_review,
                    excluded_from_auto_build=needs_review,
                    review_reasons=reasons,
                ).to_dict()
            )
    elif outer is not None:
        od_val = outer.get("diameter")
        l_val = outer.get("length")
        did = outer.get("source_dim_id")
        lid = outer.get("length_source_dim_id")
        d_dim = dim_by_id.get(did)
        l_dim = dim_by_id.get(lid)
        refs = []
        if d_dim is not None:
            refs.append(_make_ref(d_dim, "diameter", is_canonical=True))
            refs.extend(reconciled_refs.get(did) or [])
        if l_dim is not None:
            refs.append(_make_ref(l_dim, "length", is_canonical=True))
            refs.extend(reconciled_refs.get(lid) or [])
        reasons = []
        status = "resolved"
        if did in conflict_ids or lid in conflict_ids:
            status = "conflict"
            reasons.append("Base cylinder diameter or axial length conflicts across views.")
        if od_val is None or float(od_val) <= 0:
            status = "incomplete" if status == "resolved" else status
            reasons.append("Missing outer diameter.")
            missing_list.append({"dim_id": did, "text": outer.get("source_text"), "missing": "outer_diameter"})
        if l_val is None or float(l_val) <= 0:
            status = "incomplete" if status == "resolved" else status
            reasons.append("Missing overall axial length.")
            missing_list.append({"dim_id": lid, "text": outer.get("length_source_text"), "missing": "axial_length"})
        c_base = min(
            [float(x.get("confidence")) for x in (d_dim, l_dim) if x and x.get("confidence") is not None] or [0.85]
        )
        if corroborated_views.get(did) and len(corroborated_views[did]) > 1:
            c_base = min(0.98, c_base + 0.05)
        if status != "resolved":
            c_base = min(c_base, 0.30)
        views_seen = list(dict.fromkeys([
            *(corroborated_views.get(did) or ([str(outer.get("source_view_type"))] if outer.get("source_view_type") else [])),
            *(corroborated_views.get(lid) or []),
        ]))
        stations.append(
            RotationalStation(
                station_id="S001",
                sequence=1,
                segment_type="cylindrical" if not step_feats else "stepped",
                transition_type="straight",
                diameter=float(od_val) if od_val is not None else None,
                start_diameter=float(od_val) if od_val is not None else None,
                end_diameter=float(od_val) if od_val is not None else None,
                axial_position=0.0 if l_val is not None else None,
                z_start=0.0 if l_val is not None else None,
                z_end=float(l_val) if l_val is not None else None,
                axial_length=float(l_val) if l_val is not None else None,
                feature_id=outer.get("feature_id"),
                feature_type="outer_cylinder",
                source_dim_id=did,
                source_text=outer.get("source_text"),
                diameter_source_dim_id=did,
                diameter_source_text=outer.get("source_text"),
                length_source_dim_id=lid,
                length_source_text=outer.get("length_source_text"),
                source_view_id=outer.get("source_view_id"),
                source_view_type=outer.get("source_view_type"),
                source_view_label=outer.get("source_view_label"),
                source_page=outer.get("source_page"),
                balloon_number=outer.get("balloon_number"),
                length_balloon_number=(l_dim or {}).get("balloon_number"),
                source_references=refs,
                reconciled_from_views=views_seen,
                confidence=round(c_base, 3),
                confidence_level=_confidence_label(c_base),
                station_status=status,
                needs_review=bool(reasons),
                excluded_from_auto_build=bool(reasons),
                review_reasons=reasons,
            ).to_dict()
        )
        for stp_idx, stp in enumerate(step_feats, start=2):
            sdid = stp.get("source_dim_id")
            slid = stp.get("length_source_dim_id")
            sd_dim = dim_by_id.get(sdid)
            sl_dim = dim_by_id.get(slid)
            s_refs: list[dict[str, Any]] = []
            if sd_dim is not None:
                s_refs.append(_make_ref(sd_dim, "diameter", is_canonical=True))
            if sl_dim is not None:
                s_refs.append(_make_ref(sl_dim, "length", is_canonical=True))
            sl = stp.get("length")
            sd = stp.get("diameter")
            s_reasons = []
            s_status = "resolved"
            if sdid in conflict_ids or slid in conflict_ids:
                s_status = "conflict"
                s_reasons.append("Step dimension conflicts across views.")
            if sl is None or float(sl) <= 0:
                s_status = "incomplete" if s_status == "resolved" else s_status
                s_reasons.append("Step diameter missing associated axial shoulder length.")
                missing_list.append({"dim_id": sdid, "text": stp.get("source_text"), "missing": "axial_length"})
            s_conf = 0.80 if not s_reasons else 0.30
            stations.append(
                RotationalStation(
                    station_id=f"S{stp_idx:03d}",
                    sequence=stp_idx,
                    segment_type="stepped",
                    transition_type="step",
                    diameter=float(sd) if sd is not None else None,
                    start_diameter=float(sd) if sd is not None else None,
                    end_diameter=float(sd) if sd is not None else None,
                    axial_position=None,
                    z_start=None,
                    z_end=None,
                    axial_length=float(sl) if sl is not None else None,
                    feature_id=stp.get("feature_id"),
                    feature_type="step",
                    source_dim_id=sdid,
                    source_text=stp.get("source_text"),
                    diameter_source_dim_id=sdid,
                    diameter_source_text=stp.get("source_text"),
                    length_source_dim_id=slid,
                    length_source_text=stp.get("length_source_text"),
                    source_view_id=stp.get("source_view_id"),
                    source_view_type=stp.get("source_view_type"),
                    source_view_label=stp.get("source_view_label"),
                    source_page=stp.get("source_page"),
                    balloon_number=stp.get("balloon_number"),
                    length_balloon_number=(sl_dim or {}).get("balloon_number"),
                    source_references=s_refs,
                    reconciled_from_views=([str(stp.get("source_view_type"))] if stp.get("source_view_type") else []),
                    confidence=s_conf,
                    confidence_level=_confidence_label(s_conf),
                    station_status=s_status,
                    needs_review=bool(s_reasons),
                    excluded_from_auto_build=bool(s_reasons),
                    review_reasons=s_reasons,
                ).to_dict()
            )

    tot_len = total_axial_length if total_axial_length is not None else (outer.get("length") if outer else None)
    if tot_len is None and stations and all(st.get("axial_length") is not None for st in stations if not st.get("excluded_from_auto_build")):
        res_lens = [float(st["axial_length"]) for st in stations if not st.get("excluded_from_auto_build") and st.get("axial_length") is not None]
        if res_lens:
            tot_len = round(sum(res_lens), 6)
    validation = validate_rotational_stations(stations, total_axial_length=tot_len)
    if ambiguous_list or reconcile_info["conflicts"]:
        validation["manual_review_required"] = True

    sil_corr: dict[str, Any] = dict(silhouette_corroboration or {})
    if not sil_corr:
        sil_corr = {
            "available": bool(verified_silhouette and verified_silhouette.get("available")),
            "corroborated": False,
            "status": "unavailable" if not (verified_silhouette and verified_silhouette.get("available")) else "unmatched",
            "view_id": (verified_silhouette or {}).get("view_id"),
            "view_type": (verified_silhouette or {}).get("view_type"),
            "axis_orientation": (verified_silhouette or {}).get("axis_orientation"),
            "profile_kind": ((verified_silhouette or {}).get("silhouette") or {}).get("profile_kind"),
            "region_count": len((verified_silhouette or {}).get("regions") or []),
            "conflicts": [],
            "warnings": [],
            "reason": (verified_silhouette or {}).get("reason"),
        }
    elif verified_silhouette and verified_silhouette.get("available"):
        sil_corr.setdefault("view_id", verified_silhouette.get("view_id"))
        sil_corr.setdefault("view_type", verified_silhouette.get("view_type"))
        sil_corr.setdefault("axis_orientation", verified_silhouette.get("axis_orientation"))
        sil_corr.setdefault("profile_kind", (verified_silhouette.get("silhouette") or {}).get("profile_kind"))
        sil_corr.setdefault("region_count", len(verified_silhouette.get("regions") or []))

    # Propagate region matches onto stations when available
    if sil_corr.get("corroborated") and sil_corr.get("station_matches"):
        sm_by_seq = {int(m["sequence"]): m for m in sil_corr["station_matches"] if m.get("sequence") is not None}
        for st in stations:
            sm = sm_by_seq.get(int(st.get("sequence") or 0))
            if sm:
                st["silhouette_region_id"] = sm.get("region_id")
                st["silhouette_corroborated"] = True
    if sil_corr.get("status") == "conflict":
        validation["manual_review_required"] = True
        validation["complete"] = False
        if sil_corr.get("reason") and sil_corr["reason"] not in validation["errors"]:
            validation["errors"].append(sil_corr["reason"])
        for st in stations:
            st["needs_review"] = True
            st["excluded_from_auto_build"] = True
            st["station_status"] = "conflict"
            if sil_corr.get("reason"):
                st.setdefault("review_reasons", []).append(sil_corr["reason"])

    resolved_stations = [st for st in stations if not st.get("excluded_from_auto_build")]
    max_dia = max((float(st["diameter"]) for st in resolved_stations if st.get("diameter")), default=None)
    st_kinds = {st.get("segment_type") for st in stations if st.get("segment_type")}
    if not resolved_stations:
        p_kind = "incomplete"
    elif "tapered" in st_kinds and len(st_kinds) == 1:
        p_kind = "tapered"
    elif "tapered" in st_kinds:
        p_kind = "mixed"
    elif len(stations) > 1 or step_feats or shaft_feats:
        p_kind = "stepped"
    else:
        p_kind = "straight"

    all_warnings = list(dict.fromkeys([
        *(extra_warnings or []),
        *validation["errors"],
        *validation["warnings"],
    ]))
    return {
        "schema_version": "1.0",
        "unit": sheet_unit,
        "axis": "z",
        "part_class": "TURNED",
        "profile_kind": p_kind,
        "total_axial_length": tot_len,
        "outer_max_diameter": max_dia,
        "station_count": len(stations),
        "resolved_station_count": len(resolved_stations),
        "stations": stations,
        "duplicates": reconcile_info["duplicates"],
        "conflicts": reconcile_info["conflicts"],
        "missing_dimensions": missing_list,
        "ambiguous_dimensions": ambiguous_list,
        "silhouette_corroboration": sil_corr,
        "validation": validation,
        "warnings": all_warnings,
    }


__all__ = [
    "RotationalSourceRef",
    "RotationalStation",
    "assemble_rotational_profile_summary",
    "build_rotational_profile_from_station_dims",
    "extract_rotational_callout_metadata",
    "is_taper_callout",
    "match_stations_to_silhouette",
    "reconcile_rotational_dimensions",
    "select_verified_rotational_silhouette",
    "validate_rotational_stations",
    "verify_taper_against_silhouette",
]
