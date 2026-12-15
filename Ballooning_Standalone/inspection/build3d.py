"""Stage 7 generic feature-driven 3D CAD builder (CadQuery primary, trimesh fallback).

Builds 3D geometry strictly from an extracted feature list (`inspection/features.py`):
- TURNED parts: constructs the 2D half-profile in XZ (outer boundary + internal bore
  and counterbore recesses from section views), revolves 360° around Z, and cuts
  explicitly dimensioned external V-grooves.
- PRISMATIC parts: extrudes a measured XY outline (or rectangular envelope), subtracts positioned
  holes, counterbores, slots, pockets, and steps.
- Applies chamfers and fillets LAST.
- Enforces consistent title-block units (mm or inch converted uniformly to CAD mm).
- Never invents missing dimensions silently: skips unclear features (or warns loudly if
  only partial geometry can be constructed) and returns every issue in `build_warnings`.
- Exports standard STEP (.step) and STL (.stl).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)


def _unit_scale_to_mm(unit: str | None) -> tuple[float, str]:
    u = str(unit or "mm").strip().lower()
    if u in ("in", "inch", "inches", '"'):
        return 25.4, "in"
    if u == "cm":
        return 10.0, "cm"
    return 1.0, "mm"


def _resolve_revolve_stations_for_cad(
    feature_spec: dict[str, Any] | Sequence[dict[str, Any]],
    features: Sequence[dict[str, Any]],
    scale: float,
    warnings: list[str],
) -> tuple[list[dict[str, Any]], bool]:
    """Validate and convert rotational_profile or sequential station features into CAD stations (mm).

    Returns ``(stations_mm, blocked)``. When ``blocked`` is True, callers must fail closed
    instead of building incomplete or conflicting revolved geometry.
    """
    feat_by_id = {
        f.get("feature_id"): f
        for f in features
        if isinstance(f, dict) and f.get("feature_id") is not None
    }
    rp = feature_spec.get("rotational_profile") if isinstance(feature_spec, dict) else None
    seq_features = sorted(
        [
            f for f in features
            if isinstance(f, dict)
            and f.get("type") in ("shaft_segment", "taper")
            and f.get("length") is not None
        ],
        key=lambda f: int(f.get("sequence") or 0),
    )

    if isinstance(rp, dict) and (rp.get("stations") or rp.get("conflicts") or rp.get("validation")):
        validation = rp.get("validation") or {}
        raw_stations = sorted(
            [dict(st) for st in (rp.get("stations") or []) if isinstance(st, dict)],
            key=lambda st: (int(st.get("sequence") or 0), str(st.get("station_id") or "")),
        )
        conflicts = list(rp.get("conflicts") or [])
        sil_corr = dict(rp.get("silhouette_corroboration") or {})
        sil_status = str(sil_corr.get("status") or "unavailable")
        sil_conflicts = list(sil_corr.get("conflicts") or [])
        has_seq_or_taper = bool(seq_features) or any(
            st.get("segment_type") == "tapered" or st.get("feature_type") in ("shaft_segment", "taper")
            for st in raw_stations
        ) or sum(1 for st in raw_stations if st.get("feature_type") != "step") >= 2

        if conflicts:
            warnings.append("Refused rotational CAD build because rotational_profile contains unresolved conflicts.")
            return [], True
        if sil_status == "conflict" or sil_conflicts:
            warnings.append(
                sil_corr.get("reason")
                or "Refused rotational CAD build because rotational profile conflicts with calibrated silhouette evidence."
            )
            return [], True
        if sil_status == "ambiguous" and int(sil_corr.get("region_count") or 0) >= 2 and any(
            "silhouette" in str(a.get("reason") or "").lower()
            or "associate" in str(a.get("reason") or "").lower()
            or "ambiguous" in str(a.get("reason") or "").lower()
            for a in (rp.get("ambiguous_dimensions") or [])
        ):
            warnings.append(
                sil_corr.get("reason")
                or "Refused rotational CAD build due to ambiguous multi-station silhouette association."
            )
            return [], True
        if (validation.get("ordering_valid") is False or validation.get("boundary_valid") is False) and (
            raw_stations or has_seq_or_taper
        ):
            warnings.append("Refused rotational CAD build because rotational_profile failed ordering or boundary validation.")
            return [], True

        # Sequential / tapered station mode
        if has_seq_or_taper:
            if not raw_stations:
                warnings.append("Refused rotational CAD build: rotational_profile has no stations.")
                return [], True
            excluded = [
                st for st in raw_stations
                if st.get("excluded_from_auto_build") or st.get("station_status") != "resolved"
            ]
            if excluded:
                warnings.append(
                    "Refused rotational CAD build because one or more rotational stations are unresolved, incomplete, or excluded."
                )
                return [], True

            resolved_mm: list[dict[str, Any]] = []
            prev_z1: Optional[float] = None
            for st in raw_stations:
                if st.get("feature_type") == "step":
                    continue
                d0 = st.get("start_diameter") if st.get("start_diameter") is not None else st.get("diameter")
                d1 = st.get("end_diameter") if st.get("end_diameter") is not None else st.get("diameter")
                ax_len = st.get("axial_length")
                if d0 is None or d1 is None or ax_len is None:
                    warnings.append(f"Refused station {st.get('station_id', '?')}: missing diameter or axial length.")
                    return [], True
                r0_mm = (float(d0) * scale) / 2.0
                r1_mm = (float(d1) * scale) / 2.0
                l_mm = float(ax_len) * scale
                if (
                    not math.isfinite(r0_mm) or not math.isfinite(r1_mm) or not math.isfinite(l_mm)
                    or r0_mm <= 1e-4 or r1_mm <= 1e-4 or l_mm <= 1e-4
                ):
                    warnings.append(f"Refused station {st.get('station_id', '?')}: non-positive diameter or length.")
                    return [], True
                zs = st.get("z_start")
                ze = st.get("z_end")
                if zs is not None and ze is not None:
                    z0_mm = float(zs) * scale
                    z1_mm = float(ze) * scale
                    if z1_mm <= z0_mm + 1e-4:
                        warnings.append(f"Refused station {st.get('station_id', '?')}: non-increasing Z interval.")
                        return [], True
                else:
                    z0_mm = 0.0 if prev_z1 is None else prev_z1
                    z1_mm = z0_mm + l_mm
                if prev_z1 is not None and abs(z0_mm - prev_z1) > max(0.05, 0.05 * scale):
                    warnings.append(f"Refused station {st.get('station_id', '?')}: axial gap or overlap in station boundaries.")
                    return [], True
                prev_z1 = z1_mm
                fid = st.get("feature_id")
                linked_feat = feat_by_id.get(fid)
                if linked_feat is None and st.get("segment_type") == "tapered":
                    linked_feat = next(
                        (
                            f for f in seq_features
                            if f.get("type") == "taper" and int(f.get("sequence") or 0) == int(st.get("sequence") or 0)
                        ),
                        None,
                    )
                elif linked_feat is None and st.get("feature_type") == "shaft_segment":
                    linked_feat = next(
                        (
                            f for f in seq_features
                            if f.get("type") == "shaft_segment" and int(f.get("sequence") or 0) == int(st.get("sequence") or 0)
                        ),
                        None,
                    )
                resolved_mm.append(
                    {
                        "station_id": st.get("station_id"),
                        "segment_type": st.get("segment_type") or ("tapered" if abs(r0_mm - r1_mm) > 1e-4 else "stepped"),
                        "z0_mm": z0_mm,
                        "z1_mm": z1_mm,
                        "r0_mm": r0_mm,
                        "r1_mm": r1_mm,
                        "feature": linked_feat,
                    }
                )
            if resolved_mm:
                base_z = resolved_mm[0]["z0_mm"]
                if abs(base_z) > 1e-6:
                    for item in resolved_mm:
                        item["z0_mm"] -= base_z
                        item["z1_mm"] -= base_z
                return resolved_mm, False

    if seq_features:
        resolved_mm = []
        cursor_z = 0.0
        for idx_s, sf in enumerate(seq_features, start=1):
            is_taper = sf.get("type") == "taper"
            d0 = sf.get("start_diameter") if is_taper else sf.get("diameter")
            d1 = sf.get("end_diameter") if is_taper else sf.get("diameter")
            ax_len = sf.get("length")
            if d0 is None or d1 is None or ax_len is None:
                warnings.append(f"Refused {sf.get('type')} segment #{idx_s}: missing diameter or length.")
                return [], True
            r0_mm = (float(d0) * scale) / 2.0
            r1_mm = (float(d1) * scale) / 2.0
            l_mm = float(ax_len) * scale
            if (
                not math.isfinite(r0_mm) or not math.isfinite(r1_mm) or not math.isfinite(l_mm)
                or r0_mm <= 1e-4 or r1_mm <= 1e-4 or l_mm <= 1e-4
            ):
                warnings.append(f"Refused {sf.get('type')} segment #{idx_s}: non-positive diameter or length.")
                return [], True
            zs = sf.get("z_start")
            ze = sf.get("z_end")
            z0_mm = float(zs) * scale if zs is not None else cursor_z
            z1_mm = float(ze) * scale if ze is not None else (z0_mm + l_mm)
            if resolved_mm and abs(z0_mm - cursor_z) > max(0.05, 0.05 * scale):
                warnings.append(f"Refused {sf.get('type')} segment #{idx_s}: non-contiguous axial boundaries.")
                return [], True
            cursor_z = z1_mm
            resolved_mm.append(
                {
                    "station_id": f"S{idx_s:03d}",
                    "segment_type": "tapered" if is_taper else "stepped",
                    "z0_mm": z0_mm,
                    "z1_mm": z1_mm,
                    "r0_mm": r0_mm,
                    "r1_mm": r1_mm,
                    "feature": sf,
                }
            )
        base_z = resolved_mm[0]["z0_mm"]
        if abs(base_z) > 1e-6:
            for item in resolved_mm:
                item["z0_mm"] -= base_z
                item["z1_mm"] -= base_z
        return resolved_mm, False

    return [], False


def _outer_radius_at_z(stations: Sequence[dict[str, Any]], z_mm: float) -> Optional[float]:
    for st in stations:
        z0 = float(st["z0_mm"])
        z1 = float(st["z1_mm"])
        if z0 - 1e-4 <= z_mm <= z1 + 1e-4:
            span = max(1e-6, z1 - z0)
            t = max(0.0, min(1.0, (z_mm - z0) / span))
            return float(st["r0_mm"]) + t * (float(st["r1_mm"]) - float(st["r0_mm"]))
    return None


def _outer_min_max_in_span(
    stations: Sequence[dict[str, Any]],
    z_lo: float,
    z_hi: float,
) -> tuple[Optional[float], Optional[float]]:
    samples: list[float] = []
    for z_probe in (z_lo, 0.5 * (z_lo + z_hi), z_hi):
        rp = _outer_radius_at_z(stations, z_probe)
        if rp is not None:
            samples.append(rp)
    for st in stations:
        z0 = float(st["z0_mm"])
        z1 = float(st["z1_mm"])
        if z_lo - 1e-4 <= z0 <= z_hi + 1e-4:
            samples.append(float(st["r0_mm"]))
        if z_lo - 1e-4 <= z1 <= z_hi + 1e-4:
            samples.append(float(st["r1_mm"]))
    if not samples:
        return None, None
    return min(samples), max(samples)


def _build_turned_revolve_cadquery(
    cq: Any,
    features: Sequence[dict[str, Any]],
    scale: float,
    warnings: list[str],
    *,
    feature_spec: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
) -> tuple[Optional[Any], list[dict[str, Any]]]:
    """Generic revolved 3D builder for TURNED parts from unified rotational stations or outer/step features."""
    applied: list[dict[str, Any]] = []

    spec_arg = feature_spec if feature_spec is not None else features
    stations_mm, blocked = _resolve_revolve_stations_for_cad(spec_arg, features, scale, warnings)
    if blocked:
        return None, applied

    outer = next((f for f in features if f.get("type") == "outer_cylinder"), None)
    if stations_mm:
        L_mm = float(stations_mm[-1]["z1_mm"])
        r_bottom = float(stations_mm[0]["r0_mm"])
        r_top = float(stations_mm[-1]["r1_mm"])
        min_station_r = min(min(float(st["r0_mm"]), float(st["r1_mm"])) for st in stations_mm)
        max_station_r = max(max(float(st["r0_mm"]), float(st["r1_mm"])) for st in stations_mm)
        od = (max_station_r * 2.0) / scale
        r_out = max_station_r
        if outer is not None:
            applied.append(outer)
        for st in stations_mm:
            lf = st.get("feature")
            if isinstance(lf, dict) and lf not in applied:
                applied.append(lf)
        # Ensure every resolved station in multi-station mode counts cleanly when no linked feature was attached
        if not outer and not any(st.get("feature") is not None for st in stations_mm):
            applied.append(
                {
                    "type": "outer_cylinder",
                    "diameter": od,
                    "length": L_mm / scale,
                    "unit": "mm",
                }
            )
    else:
        if not outer:
            warnings.append("No outer_cylinder feature present; cannot build turned solid.")
            return None, applied

        od = outer.get("diameter")
        L = outer.get("length")
        if not od or float(od) <= 0:
            warnings.append("Missing outer_cylinder diameter; cannot build turned solid.")
            return None, applied
        if not L or float(L) <= 0:
            warnings.append("Missing outer_cylinder length; cannot revolve without axial length.")
            return None, applied

        od_mm = float(od) * scale
        r_out = od_mm / 2.0
        L_mm = float(L) * scale
        r_bottom = r_out
        r_top = r_out
        min_station_r = r_out
        max_station_r = r_out
        applied.append(outer)

    multi_or_tapered = bool(stations_mm) and (
        len(stations_mm) > 1 or any(st.get("segment_type") == "tapered" for st in stations_mm)
    )

    # Determine straight through bore radius (smallest internal through bore)
    thru_feats = [f for f in features if f.get("type") == "through_hole" and f.get("diameter")]
    r_bore = 0.0
    if thru_feats:
        min_thru = min(thru_feats, key=lambda f: float(f["diameter"]))
        d_thru_mm = float(min_thru["diameter"]) * scale
        if 0.0 < d_thru_mm < (min_station_r * 2.0) - 1e-4:
            r_bore = d_thru_mm / 2.0
            applied.append(min_thru)
        elif multi_or_tapered and d_thru_mm >= (min_station_r * 2.0) - 1e-4:
            warnings.append(
                f"Refused through_hole Ø{min_thru['diameter']}: meets or exceeds minimum rotational station diameter "
                f"{(min_station_r * 2.0) / scale:g} (thin-neck breakout risk)."
            )
            return None, applied
        else:
            warnings.append(f"Ignored invalid through_hole diameter {min_thru['diameter']} >= outer diameter {od:g}.")

    # Determine effective outer envelope stations for local bore/groove/finish checks
    env_stations: list[dict[str, Any]]
    if stations_mm:
        env_stations = list(stations_mm)
    else:
        env_stations = [{"z0_mm": 0.0, "z1_mm": L_mm, "r0_mm": r_out, "r1_mm": r_out, "segment_type": "cylindrical"}]

    # Collect valid counterbores at bottom (z=0), top (z=L_mm), or both_ends
    cb_bottom: Optional[tuple[float, float]] = None
    cb_top: Optional[tuple[float, float]] = None
    for f in features:
        if f.get("type") != "counterbore":
            continue
        d_cb = f.get("diameter")
        dep_cb = f.get("depth")
        if not d_cb or float(d_cb) <= 0:
            warnings.append("Skipped counterbore with missing diameter.")
            continue
        if dep_cb is None or float(dep_cb) <= 0:
            warnings.append(f"Skipped counterbore Ø{d_cb}: missing depth dimension.")
            continue
        r_cb_mm = (float(d_cb) * scale) / 2.0
        dep_mm = float(dep_cb) * scale
        at = str(f.get("at") or ("both_ends" if int(f.get("qty", 1)) >= 2 else "top")).lower()
        if dep_mm >= L_mm - 1e-3:
            warnings.append(f"Counterbore Ø{d_cb} depth {dep_cb} meets or exceeds axial length; skipped.")
            continue
        if dep_mm * 2.0 >= L_mm - 1e-3 and at == "both_ends":
            warnings.append(f"Both-ends counterbore depth {dep_cb} exceeds half length; clipped.")
            dep_mm = max(0.5, L_mm * 0.4)
        if r_cb_mm <= r_bore + 1e-3:
            warnings.append(f"Counterbore Ø{d_cb} <= through bore; skipped.")
            continue

        cb_valid = True
        if at in ("both_ends", "bottom", "z0"):
            loc_min, _ = _outer_min_max_in_span(env_stations, 0.0, min(L_mm, dep_mm))
            if loc_min is not None and r_cb_mm >= loc_min - 1e-3:
                warnings.append(f"Counterbore Ø{d_cb} >= local bottom outer diameter; skipped to prevent breakout.")
                cb_valid = False
        if cb_valid and at in ("both_ends", "top", "one_end", "z_top"):
            loc_min, _ = _outer_min_max_in_span(env_stations, max(0.0, L_mm - dep_mm), L_mm)
            if loc_min is not None and r_cb_mm >= loc_min - 1e-3:
                warnings.append(f"Counterbore Ø{d_cb} >= local top outer diameter; skipped to prevent breakout.")
                cb_valid = False
        if not cb_valid:
            continue

        if at in ("both_ends", "bottom", "z0"):
            cb_bottom = (r_cb_mm, dep_mm)
        if at in ("both_ends", "top", "one_end", "z_top"):
            cb_top = (r_cb_mm, dep_mm)
        applied.append(f)

    # Construct closed half-profile polygon in XZ plane (local x = radius r >= 0, local y = axial z in [0, L_mm])
    pts: list[tuple[float, float]] = []

    # 1. Inner wall going upward from z=0 to z=L_mm
    if cb_bottom is not None:
        r_cb, d_cb = cb_bottom
        pts.append((r_cb, 0.0))
        pts.append((r_cb, d_cb))
        pts.append((r_bore if r_bore > 0 else 0.0, d_cb))
    else:
        pts.append((r_bore, 0.0))

    if cb_top is not None:
        r_cb, d_cb = cb_top
        z_step = L_mm - d_cb
        if cb_bottom is None or z_step > cb_bottom[1] + 1e-4:
            pts.append((r_bore if r_bore > 0 else 0.0, z_step))
            pts.append((r_cb, z_step))
            pts.append((r_cb, L_mm))
        else:
            pts.append((r_cb, L_mm))
    else:
        pts.append((r_bore, L_mm))

    # 2. Outer profile coming downward from z=L_mm to z=0
    if stations_mm:
        for st in reversed(stations_mm):
            pts.append((float(st["r1_mm"]), float(st["z1_mm"])))
            pts.append((float(st["r0_mm"]), float(st["z0_mm"])))
    else:
        min_inner_r = max(r_bore, cb_top[0] if cb_top else 0.0)
        step_feats = [f for f in features if f.get("type") == "step" and f.get("diameter") and f.get("length")]
        valid_steps = sorted(
            [
                (float(s["diameter"]) * scale / 2.0, float(s["length"]) * scale, s)
                for s in step_feats
                if (min_inner_r + 0.05) < (float(s["diameter"]) * scale / 2.0) < (r_out - 0.05)
                and 0.05 < float(s["length"]) * scale < (L_mm - 0.05)
            ],
            key=lambda item: item[0],
        )
        if valid_steps:
            cur_z = L_mm
            r_top = valid_steps[0][0]
            for r_step, len_step, s_feat in valid_steps:
                next_z = max(0.05, cur_z - len_step)
                if next_z < cur_z - 0.05:
                    pts.append((r_step, cur_z))
                    pts.append((r_step, next_z))
                    env_stations.append({"z0_mm": next_z, "z1_mm": cur_z, "r0_mm": r_step, "r1_mm": r_step})
                    cur_z = next_z
                    applied.append(s_feat)
            if cur_z > 0.05:
                pts.append((r_out, cur_z))
            pts.append((r_out, 0.0))
        else:
            pts.append((r_out, L_mm))
            pts.append((r_out, 0.0))

    # Deduplicate consecutive identical points
    clean_pts: list[tuple[float, float]] = []
    for pt in pts:
        if not clean_pts or math.hypot(pt[0] - clean_pts[-1][0], pt[1] - clean_pts[-1][1]) > 1e-5:
            clean_pts.append(pt)

    solid = cq.Workplane("XZ").polyline(clean_pts).close().revolve(360, (0, 0, 0), (0, 1, 0))

    # Optional bolt hex head: intersect specified head station with a hexagonal prism
    bolt_head = outer.get("hex_head") if isinstance(outer, dict) else None
    if isinstance(bolt_head, dict) and bolt_head.get("across_flats") and bolt_head.get("length"):
        try:
            af_mm = float(bolt_head["across_flats"]) * scale
            head_len_mm = float(bolt_head["length"]) * scale
            z_start_mm = float(bolt_head.get("z_start") or 0.0) * scale
            if af_mm > 0 and head_len_mm > 0:
                hex_cyl = (
                    cq.Workplane("XY")
                    .workplane(offset=z_start_mm)
                    .polygon(6, af_mm * 2.0 / math.sqrt(3.0))
                    .extrude(head_len_mm)
                )
                head_slice = (
                    cq.Workplane("XY")
                    .workplane(offset=z_start_mm)
                    .circle(max_station_r + 5.0)
                    .extrude(head_len_mm)
                )
                body_rest = solid.cut(head_slice)
                head_trimmed = solid.intersect(hex_cyl)
                solid = body_rest.union(head_trimmed)
                applied.append({"type": "hex_head", "across_flats": bolt_head["across_flats"], "length": bolt_head["length"]})
        except Exception as exc:
            warnings.append(f"Could not apply hexagonal bolt head ({exc}).")

    # Cut turned PCD bolt patterns, axial/cross holes, countersinks, and keyway slots when explicitly positioned
    for f_turn in features:
        ftype = f_turn.get("type")
        if ftype == "hole_pattern":
            dia = f_turn.get("hole_diameter")
            pcd = f_turn.get("pitch_circle_diameter")
            pos = f_turn.get("position")
            qty = int(f_turn.get("qty", 1) or 1)
            if not dia or float(dia) <= 0 or not pcd or float(pcd) <= 0 or not pos or len(pos) < 2:
                warnings.append("Skipped turned hole_pattern: missing hole diameter, PCD, or explicit center position.")
                continue
            cx, cy = float(pos[0]) * scale, float(pos[1]) * scale
            rad_pcd = (float(pcd) * scale) / 2.0
            r_h = (float(dia) * scale) / 2.0
            if math.hypot(cx, cy) + rad_pcd + r_h >= r_out - 1e-3:
                warnings.append(
                    f"Skipped turned hole_pattern Ø{dia} on PCD {pcd}: extends to or beyond outer diameter."
                )
                continue
            try:
                for idx in range(qty):
                    ang = 2.0 * math.pi * idx / qty
                    hx = cx + rad_pcd * math.cos(ang)
                    hy = cy + rad_pcd * math.sin(ang)
                    cutter = cq.Workplane("XY").workplane(offset=-1.0).center(hx, hy).circle(r_h).extrude(L_mm + 2.0)
                    solid = solid.cut(cutter)
                applied.append(f_turn)
            except Exception as exc:
                warnings.append(f"Skipped turned hole_pattern: {exc}")
        elif ftype == "hole":
            dia = f_turn.get("diameter")
            pos = f_turn.get("position")
            axis = str(f_turn.get("axis") or "Z").upper()
            if not dia or float(dia) <= 0 or not pos or len(pos) < 2:
                warnings.append(
                    f"Skipped turned hole Ø{dia}: missing explicit diameter or coordinate position."
                )
                continue
            is_thru = f_turn.get("through") is True
            dep = f_turn.get("depth")
            if not is_thru and not dep:
                warnings.append(f"Skipped turned hole Ø{dia}: unspecified through/blind depth.")
                continue
            r_h = (float(dia) * scale) / 2.0
            px, py = float(pos[0]) * scale, float(pos[1]) * scale
            try:
                if axis in ("X", "Y"):
                    # Radial/cross hole: pos = [lateral_or_0, axial_z]
                    z_mm = py
                    if not (r_h < z_mm < L_mm - r_h):
                        warnings.append(f"Skipped turned cross hole Ø{dia}: axial position Z={pos[1]} outside cylinder.")
                        continue
                    r_loc = _outer_radius_at_z(env_stations, z_mm) or r_out
                    if axis == "Y":
                        span = (r_loc * 2.0 + 4.0) if is_thru else (float(dep) * scale + 1.0)
                        y_start = -(r_loc + 2.0) if is_thru else (r_loc + 1.0 - span)
                        cutter = cq.Workplane("XZ").workplane(offset=-y_start).center(px, z_mm).circle(r_h).extrude(-span)
                    else:
                        span = (r_loc * 2.0 + 4.0) if is_thru else (float(dep) * scale + 1.0)
                        x_start = -(r_loc + 2.0) if is_thru else (r_loc - span + 1.0)
                        cutter = cq.Workplane("YZ").workplane(offset=x_start).center(px, z_mm).circle(r_h).extrude(span)
                else:
                    if is_thru:
                        cutter = cq.Workplane("XY").workplane(offset=-1.0).center(px, py).circle(r_h).extrude(L_mm + 2.0)
                    else:
                        d_mm = min(L_mm, float(dep) * scale)
                        cutter = cq.Workplane("XY").workplane(offset=L_mm - d_mm).center(px, py).circle(r_h).extrude(d_mm + 1.0)
                solid = solid.cut(cutter)
                applied.append(f_turn)
            except Exception as exc:
                warnings.append(f"Skipped turned hole Ø{dia}: {exc}")
        elif ftype == "countersink":
            large_d, small_d, pos = f_turn.get("diameter"), f_turn.get("small_diameter"), f_turn.get("position")
            if not large_d or not small_d or not pos or len(pos) < 2:
                warnings.append("Skipped turned countersink: missing diameter or explicit position.")
                continue
            hx, hy = float(pos[0]) * scale, float(pos[1]) * scale
            r_l, r_s = (float(large_d) * scale) / 2.0, (float(small_d) * scale) / 2.0
            d_mm = min(L_mm, float(f_turn["depth"]) * scale) if f_turn.get("depth") else min(L_mm * 0.5, max(0.2, r_l - r_s))
            try:
                cone = (
                    cq.Workplane("XY").workplane(offset=L_mm).center(hx, hy).circle(r_l)
                    .workplane(offset=-d_mm).center(0.0, 0.0).circle(r_s).loft(combine=True)
                )
                solid = solid.cut(cone)
                applied.append(f_turn)
            except Exception as exc:
                warnings.append(f"Skipped turned countersink: {exc}")
        elif ftype == "slot":
            slen, swid, pos, dep = f_turn.get("length"), f_turn.get("width"), f_turn.get("position"), f_turn.get("depth")
            if not slen or not swid or not pos or len(pos) < 2 or not dep:
                warnings.append("Skipped turned keyway/slot: missing explicit length/width/depth/position.")
                continue
            sx, sy = float(pos[0]) * scale, float(pos[1]) * scale
            d_mm = min(L_mm, float(dep) * scale)
            try:
                cutter = (
                    cq.Workplane("XY").workplane(offset=L_mm - d_mm).center(sx, sy)
                    .slot2D(float(slen) * scale, float(swid) * scale, float(f_turn.get("angle", 0.0)))
                    .extrude(d_mm + 1.0)
                )
                solid = solid.cut(cutter)
                applied.append(f_turn)
            except Exception as exc:
                warnings.append(f"Skipped turned keyway/slot: {exc}")

    # Explicit blind bores are cut from a specified end face only when depth and local wall safety hold.
    for blind in features:
        if blind.get("type") != "blind_hole" or not blind.get("diameter") or not blind.get("depth"):
            continue
        bd_mm = float(blind["diameter"]) * scale
        dep_mm = float(blind["depth"]) * scale
        r_blind = bd_mm / 2.0
        if bd_mm <= 0 or dep_mm <= 0 or dep_mm >= L_mm:
            warnings.append(
                f"Skipped blind hole Ø{blind.get('diameter')}: missing/invalid depth or depth reaches/exceeds the axial length."
            )
            continue
        at = str(blind.get("at") or "top").lower()
        z_lo, z_hi = (0.0, min(L_mm, dep_mm)) if at == "bottom" else (max(0.0, L_mm - dep_mm), L_mm)
        loc_min, _ = _outer_min_max_in_span(env_stations, z_lo, z_hi)
        if loc_min is not None and r_blind >= loc_min - 1e-3:
            warnings.append(
                f"Skipped blind hole Ø{blind.get('diameter')}: radius meets or exceeds local wall thickness (breakout risk)."
            )
            continue
        try:
            if at == "bottom":
                cutter = (
                    cq.Workplane("XY")
                    .workplane(offset=-1.0)
                    .circle(r_blind)
                    .extrude(dep_mm + 1.0)
                )
            else:
                cutter = (
                    cq.Workplane("XY")
                    .workplane(offset=L_mm)
                    .circle(r_blind)
                    .extrude(-(dep_mm + 1.0))
                )
            solid = solid.cut(cutter)
            applied.append(blind)
        except Exception as exc:
            warnings.append(f"Could not cut blind hole Ø{blind.get('diameter')}: {exc}")

    # Apply explicitly specified external grooves (V-grooves, O-ring, snap-ring, belt grooves, undercuts)
    for groove in features:
        gtype = groove.get("type")
        if gtype not in ("v_groove", "groove"):
            continue
        width = groove.get("width")
        depth = groove.get("depth")
        positions = groove.get("positions")
        if positions is None:
            center_z = groove.get("center_z")
            positions = [center_z] if center_z is not None else []
        if gtype == "groove" and not positions:
            warnings.append(f"Skipped {groove.get('groove_kind') or 'groove'}: missing explicit axial Z position.")
            continue
        if not isinstance(positions, (list, tuple)):
            warnings.append("V-groove positions must be a list of explicit axial locations; feature skipped.")
            continue
        try:
            qty = int(groove.get("qty", len(positions) or 1) or 1)
        except (TypeError, ValueError):
            warnings.append("V-groove quantity is invalid; feature skipped.")
            continue
        if qty != len(positions):
            warnings.append(
                f"V-groove requires {qty} explicit axial position(s); found {len(positions)}. Feature skipped."
            )
            continue
        try:
            width_mm = float(width) * scale
            depth_mm = float(depth) * scale
        except (TypeError, ValueError):
            warnings.append("V-groove requires positive explicit width and depth; feature skipped.")
            continue
        if not math.isfinite(width_mm) or not math.isfinite(depth_mm) or width_mm <= 0 or depth_mm <= 0:
            warnings.append("V-groove requires positive explicit width and depth; feature skipped.")
            continue

        g_kind = str(groove.get("groove_kind") or "v_groove").lower()
        rect_groove = g_kind in ("o_ring_groove", "snap_ring_groove", "undercut")
        applied_positions = 0
        for raw_center in positions:
            try:
                center_z_mm = float(raw_center) * scale
            except (TypeError, ValueError):
                warnings.append(f"V-groove axial position {raw_center!r} is invalid; position skipped.")
                continue
            if not math.isfinite(center_z_mm):
                warnings.append(f"V-groove axial position {raw_center!r} is invalid; position skipped.")
                continue
            z0 = center_z_mm - width_mm / 2.0
            z1 = center_z_mm + width_mm / 2.0
            if z0 < -1e-4 or z1 > L_mm + 1e-4:
                warnings.append(
                    f"V-groove at Z{center_z_mm / scale:g} with width {width_mm / scale:g} extends outside the {L_mm / scale:g} axial envelope; position skipped."
                )
                continue
            r_at_center = _outer_radius_at_z(env_stations, center_z_mm)
            loc_min, loc_max = _outer_min_max_in_span(env_stations, max(0.0, z0), min(L_mm, z1))
            r_local = r_at_center if r_at_center is not None else (loc_min if loc_min is not None else r_out)
            if loc_min is not None:
                r_local = min(r_local, loc_min)
            inner_lim = r_bore
            if cb_bottom is not None and z0 < cb_bottom[1]:
                inner_lim = max(inner_lim, cb_bottom[0])
            if cb_top is not None and z1 > (L_mm - cb_top[1]):
                inner_lim = max(inner_lim, cb_top[0])
            root_radius = r_local - depth_mm
            if root_radius <= inner_lim + 1e-3:
                warnings.append(
                    f"V-groove depth {depth_mm / scale:g} at Z{center_z_mm / scale:g} reaches or breaches inner wall/axis; position skipped."
                )
                continue
            pad_r = max(0.25, scale * 0.1)
            cutter_outer_radius = (loc_max if loc_max is not None else r_local) + pad_r
            profile_pts = (
                [
                    (cutter_outer_radius, z0),
                    (root_radius, z0),
                    (root_radius, z1),
                    (cutter_outer_radius, z1),
                ]
                if rect_groove
                else [
                    (cutter_outer_radius, z0),
                    (r_local, z0),
                    (root_radius, center_z_mm),
                    (r_local, z1),
                    (cutter_outer_radius, z1),
                ]
            )
            try:
                cutter = (
                    cq.Workplane("XZ")
                    .polyline(profile_pts)
                    .close()
                    .revolve(360, (0, 0, 0), (0, 1, 0))
                )
                before_volume = float(solid.val().Volume())
                solid = solid.cut(cutter)
                removed_volume = before_volume - float(solid.val().Volume())
            except Exception as exc:
                warnings.append(f"Could not cut groove at Z{center_z_mm / scale:g}: {exc}")
                continue
            if removed_volume <= 1e-6:
                warnings.append(f"Groove at Z{center_z_mm / scale:g} did not intersect the outer profile; position skipped.")
                continue
            applied_positions += 1

        if applied_positions:
            applied.append(groove)

    # Apply chamfers & fillets LAST relative to exact local end-face radii
    inner_bot = max(r_bore, cb_bottom[0] if cb_bottom else 0.0)
    inner_top = max(r_bore, cb_top[0] if cb_top else 0.0)
    wall_bot = r_bottom - inner_bot
    wall_top = r_top - inner_top

    def _end_outer_edges(want_bottom: bool, want_top: bool) -> list[Any]:
        matched: list[Any] = []
        for e in solid.edges().vals():
            eb = e.BoundingBox()
            if abs(eb.zlen) >= 1e-3:
                continue
            er = max(abs(eb.xmin), abs(eb.xmax))
            cz = e.Center().z
            if want_bottom and cz <= 1e-2 and abs(er - r_bottom) < 0.25:
                matched.append(e)
            elif want_top and cz >= L_mm - 1e-2 and abs(er - r_top) < 0.25:
                matched.append(e)
        return matched

    for ch in features:
        if ch.get("type") != "chamfer":
            continue
        sz = ch.get("size")
        if not sz or float(sz) <= 0:
            continue
        sz_mm = float(sz) * scale
        qty = int(ch.get("qty", 1) or 1)
        at = str(ch.get("at") or ("both_ends" if qty >= 2 else "top")).lower()
        both = at == "both_ends" or qty >= 2
        want_bot = both or at == "bottom"
        want_top = both or at != "bottom"
        target_walls = [w for flag, w in ((want_bot, wall_bot), (want_top, wall_top)) if flag]
        if not target_walls or sz_mm >= min(target_walls) * 0.85:
            warnings.append(f"Chamfer {sz:g} too large for remaining end wall thickness; skipped.")
            continue
        applied_ch = False
        try:
            outer_edges = _end_outer_edges(want_bot, want_top)
            if outer_edges:
                solid = solid.newObject(outer_edges).chamfer(sz_mm)
                applied_ch = True
        except Exception as exc:
            warnings.append(f"Could not apply chamfer {sz:g} ({exc}).")
        if applied_ch:
            applied.append(ch)

    for fl in features:
        if fl.get("type") != "fillet":
            continue
        rad = fl.get("radius")
        if not rad or float(rad) <= 0:
            continue
        rad_mm = float(rad) * scale
        qty = int(fl.get("qty", 1) or 1)
        at = str(fl.get("at") or ("both_ends" if qty >= 2 else "top")).lower()
        both = at == "both_ends" or qty >= 2
        want_bot = both or at == "bottom"
        want_top = both or at != "bottom"
        target_walls = [w for flag, w in ((want_bot, wall_bot), (want_top, wall_top)) if flag]
        if not target_walls or rad_mm >= min(target_walls) * 0.75:
            warnings.append(f"Fillet R{rad:g} exceeds safe end wall margin; skipped.")
            continue
        try:
            outer_edges = _end_outer_edges(want_bot, want_top)
            if outer_edges:
                solid = cq.Workplane("XY").add(solid.val()).newObject(outer_edges).fillet(rad_mm)
                applied.append(fl)
        except Exception as exc:
            warnings.append(f"Could not apply fillet R{rad:g} ({exc}).")

    return solid, applied


def _build_prismatic_extrude_cadquery(
    cq: Any,
    features: Sequence[dict[str, Any]],
    scale: float,
    warnings: list[str],
    *,
    component_family: str = "",
) -> tuple[Optional[Any], list[dict[str, Any]]]:
    """Generic value-based extrude + cut + corner finish builder for PRISMATIC parts."""
    applied: list[dict[str, Any]] = []
    block = next((f for f in features if f.get("type") == "base_block"), None)
    if not block:
        warnings.append("No base_block feature present; cannot build prismatic solid.")
        return None, applied

    L, W, T = block.get("length"), block.get("width"), block.get("thickness")
    if not L or float(L) <= 0 or not W or float(W) <= 0:
        warnings.append("Missing overall length/width for base_block; cannot build prismatic solid.")
        return None, applied
    if not T or float(T) <= 0:
        warnings.append("Missing thickness dimension for base_block; cannot extrude without height.")
        return None, applied

    L_mm, W_mm, T_mm = float(L) * scale, float(W) * scale, float(T) * scale
    fam_norm = str(component_family or "").lower()
    is_l_bracket = str(block.get("subtype") or "").lower() == "l_bracket" or fam_norm == "l_bracket"
    is_circ_flange = (
        (str(block.get("subtype") or "").lower() == "flange" or fam_norm == "flange")
        and abs(L_mm - W_mm) <= max(0.05, 0.01 * max(L_mm, W_mm))
        and any(f.get("type") == "hole_pattern" for f in features)
        and not block.get("rect_override")
    )
    outline_xy = block.get("outline_xy")
    if outline_xy is not None:
        if not isinstance(outline_xy, (list, tuple)) or len(outline_xy) < 3:
            warnings.append("Invalid base_block outline_xy; cannot build prismatic solid.")
            return None, applied
        try:
            outline_mm = []
            for point in outline_xy:
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    raise ValueError("outline points must contain X and Y coordinates")
                x_mm, y_mm = float(point[0]) * scale, float(point[1]) * scale
                if not math.isfinite(x_mm) or not math.isfinite(y_mm):
                    raise ValueError("outline coordinates must be finite")
                if not (-1e-3 <= x_mm <= L_mm + 1e-3 and -1e-3 <= y_mm <= W_mm + 1e-3):
                    raise ValueError("outline points must stay within the overall length and width")
                outline_mm.append((x_mm, y_mm))
            area2 = sum(
                outline_mm[i][0] * outline_mm[(i + 1) % len(outline_mm)][1]
                - outline_mm[(i + 1) % len(outline_mm)][0] * outline_mm[i][1]
                for i in range(len(outline_mm))
            )
            if abs(area2) <= 1e-6:
                raise ValueError("outline area must be greater than zero")
            solid = cq.Workplane("XY").polyline(outline_mm).close().extrude(T_mm)
            for key_el, plane_nm, off_val, ext_len in (
                ("elevation_xz", "XZ", 5.0, -(W_mm + 10.0)),
                ("elevation_yz", "YZ", -5.0, L_mm + 10.0),
            ):
                el_pts = block.get(key_el)
                if isinstance(el_pts, (list, tuple)) and len(el_pts) >= 5:
                    el_mm = [(float(pt[0]) * scale, float(pt[1]) * scale) for pt in el_pts]
                    el_sol = cq.Workplane(plane_nm).workplane(offset=off_val).polyline(el_mm).close().extrude(ext_len)
                    solid = solid.intersect(el_sol)
        except Exception as exc:
            warnings.append(f"Could not build base_block outline_xy ({exc}).")
            return None, applied
    elif str(block.get("profile") or "").lower() == "hexagon":
        across_flats_mm = float(block.get("hex_across_flats") or block.get("circum_diameter") or L) * scale
        solid = cq.Workplane("XY").center(L_mm / 2.0, W_mm / 2.0).polygon(6, across_flats_mm).extrude(T_mm)
    elif is_l_bracket:
        l_spec = block.get("l_bracket") if isinstance(block.get("l_bracket"), dict) else {}
        wall_raw = l_spec.get("wall_thickness") or block.get("wall_thickness")
        try:
            wall_mm = float(wall_raw) * scale if wall_raw is not None else 0.0
        except (TypeError, ValueError):
            wall_mm = 0.0
        if not math.isfinite(wall_mm) or wall_mm <= 1e-4 or wall_mm >= min(L_mm, T_mm) - 1e-3:
            warnings.append(
                "L-bracket wall/leg thickness is missing or invalid; refusing to fall back to a solid rectangular block."
            )
            return None, applied
        # Extrude L-profile in XZ along +Y so solid occupies [0..L_mm] x [0..W_mm] x [0..T_mm]
        l_pts = [
            (0.0, 0.0),
            (L_mm, 0.0),
            (L_mm, wall_mm),
            (wall_mm, wall_mm),
            (wall_mm, T_mm),
            (0.0, T_mm),
        ]
        try:
            solid = cq.Workplane("XZ").workplane(offset=0.0).polyline(l_pts).close().extrude(-W_mm)
            bend_r = l_spec.get("bend_fillet_radius")
            if bend_r and 0.0 < float(bend_r) * scale < 0.45 * min(L_mm - wall_mm, T_mm - wall_mm):
                try:
                    inner_edges = [
                        e for e in solid.edges("|Y").vals()
                        if abs(e.Center().x - wall_mm) < 0.25 and abs(e.Center().z - wall_mm) < 0.25
                    ]
                    if inner_edges:
                        solid = solid.newObject(inner_edges).fillet(float(bend_r) * scale)
                except Exception as exc:
                    warnings.append(f"Could not apply L-bracket bend fillet R{bend_r}: {exc}")
        except Exception as exc:
            warnings.append(f"Could not build L-bracket solid ({exc}).")
            return None, applied
    elif is_circ_flange:
        solid = cq.Workplane("XY").center(L_mm / 2.0, W_mm / 2.0).circle(L_mm / 2.0).extrude(T_mm)
    else:
        solid = cq.Workplane("XY").box(L_mm, W_mm, T_mm, centered=(False, False, False))
    applied.append(block)

    # Union protruding cylindrical bosses BEFORE cutting through-holes/bores
    eff_T_mm = T_mm
    z_shift_mm = 0.0
    for b in features:
        if b.get("type") != "boss":
            continue
        bdia = b.get("diameter")
        bh = b.get("height")
        bpos = b.get("position")
        if not bdia or float(bdia) <= 0 or not bh or float(bh) <= 0 or not bpos or len(bpos) < 2:
            warnings.append(f"Skipped boss Ø{bdia}: missing diameter/height/position.")
            continue
        bx, by = float(bpos[0]) * scale, float(bpos[1]) * scale
        br = (float(bdia) * scale) / 2.0
        bh_mm = float(bh) * scale
        zb_mm = float(b.get("z_base") or 0.0) * scale
        bface = str(b.get("face") or "top").lower()
        try:
            if bface == "bottom":
                boss_cyl = cq.Workplane("XY").workplane(offset=-zb_mm).center(bx, by).circle(br).extrude(-bh_mm)
                z_shift_mm = max(z_shift_mm, zb_mm + bh_mm)
            else:
                boss_cyl = cq.Workplane("XY").workplane(offset=T_mm + zb_mm).center(bx, by).circle(br).extrude(bh_mm)
                eff_T_mm = max(eff_T_mm, T_mm + zb_mm + bh_mm)
            solid = solid.union(boss_cyl)
            applied.append(b)
        except Exception as exc:
            warnings.append(f"Failed adding boss Ø{bdia} at {bpos}: {exc}")
    if z_shift_mm > 0.0:
        solid = solid.translate((0.0, 0.0, z_shift_mm))
        eff_T_mm = max(eff_T_mm, T_mm + z_shift_mm)

    # Subtract internal holes, counterbores, slots, pockets, steps
    for f in features:
        ftype = f.get("type")
        if ftype == "hole_pattern":
            dia = f.get("hole_diameter")
            pcd = f.get("pitch_circle_diameter")
            pos = f.get("position")
            qty = int(f.get("qty", 1) or 1)
            if not dia or float(dia) <= 0 or not pcd or float(pcd) <= 0:
                warnings.append("Skipped hole_pattern: missing hole diameter or PCD.")
                continue
            if not pos or len(pos) < 2:
                warnings.append("Skipped hole_pattern: center position was not explicitly provided; PCD was not assumed at block center.")
                continue
            cx, cy = float(pos[0]) * scale, float(pos[1]) * scale
            radius = (float(pcd) * scale) / 2.0
            r_h = (float(dia) * scale) / 2.0
            try:
                for idx in range(qty):
                    ang = 2.0 * math.pi * idx / qty
                    hx = cx + radius * math.cos(ang)
                    hy = cy + radius * math.sin(ang)
                    cutter = cq.Workplane("XY").workplane(offset=-1.0).center(hx, hy).circle(r_h).extrude(eff_T_mm + 2.0)
                    solid = solid.cut(cutter)
                applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting PCD hole pattern: {exc}")
        elif ftype == "countersink":
            large_dia = f.get("diameter")
            small_dia = f.get("small_diameter")
            pos = f.get("position")
            if not large_dia or not small_dia or not pos or len(pos) < 2:
                warnings.append("Skipped countersink: missing diameter or position.")
                continue
            hx, hy = float(pos[0]) * scale, float(pos[1]) * scale
            r_large = (float(large_dia) * scale) / 2.0
            r_small = (float(small_dia) * scale) / 2.0
            depth = f.get("depth")
            depth_mm = min(eff_T_mm, float(depth) * scale) if depth else min(eff_T_mm * 0.5, r_large - r_small)
            try:
                cone = (
                    cq.Workplane("XY")
                    .workplane(offset=eff_T_mm)
                    .center(hx, hy)
                    .circle(r_large)
                    .workplane(offset=-depth_mm)
                    .center(0.0, 0.0)
                    .circle(r_small)
                    .loft(combine=True)
                )
                solid = solid.cut(cone)
                applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting countersink at {pos}: {exc}")
        elif ftype in ("hole", "through_hole"):
            dia = f.get("diameter")
            pos = f.get("position")
            if not dia or float(dia) <= 0:
                warnings.append("Skipped hole with missing diameter.")
                continue
            if not pos or len(pos) < 2:
                warnings.append(f"Skipped hole Ø{dia}: missing XY position coordinates.")
                continue
            hx, hy = float(pos[0]) * scale, float(pos[1]) * scale
            r_h = (float(dia) * scale) / 2.0
            is_thru = f.get("through") is True or ftype == "through_hole"
            dep = f.get("depth")
            if ftype == "hole" and not is_thru and not dep:
                warnings.append(
                    f"Skipped hole Ø{dia} at {pos}: through/blind status is unspecified; add a THRU callout or explicit depth."
                )
                continue
            axis = str(f.get("axis") or "Z").upper()
            try:
                if axis == "Y":
                    if is_thru or not dep:
                        cutter = cq.Workplane("XZ").workplane(offset=2.0).center(hx, hy).circle(r_h).extrude(-(W_mm + 4.0))
                    else:
                        d_mm = min(W_mm, float(dep) * scale)
                        cutter = cq.Workplane("XZ").workplane(offset=1.0).center(hx, hy).circle(r_h).extrude(-(d_mm + 1.0))
                elif axis == "X":
                    if is_thru or not dep:
                        cutter = cq.Workplane("YZ").workplane(offset=-2.0).center(hx, hy).circle(r_h).extrude(L_mm + 4.0)
                    else:
                        d_mm = min(L_mm, float(dep) * scale)
                        cutter = cq.Workplane("YZ").workplane(offset=-1.0).center(hx, hy).circle(r_h).extrude(d_mm + 1.0)
                elif is_thru or not dep:
                    cutter = cq.Workplane("XY").workplane(offset=-1.0).center(hx, hy).circle(r_h).extrude(eff_T_mm + 2.0)
                else:
                    d_mm = min(eff_T_mm, float(dep) * scale)
                    cutter = cq.Workplane("XY").workplane(offset=eff_T_mm - d_mm).center(hx, hy).circle(r_h).extrude(d_mm + 1.0)
                solid = solid.cut(cutter)
                applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting hole Ø{dia} at {pos}: {exc}")

        elif ftype == "counterbore":
            dia = f.get("diameter")
            dep = f.get("depth")
            pos = f.get("position")
            if not dia or not dep or not pos or len(pos) < 2:
                warnings.append(f"Skipped prismatic counterbore Ø{dia}: missing diameter/depth/position.")
                continue
            hx, hy = float(pos[0]) * scale, float(pos[1]) * scale
            r_cb = (float(dia) * scale) / 2.0
            axis_cb = str(f.get("axis") or "Z").upper()
            try:
                if axis_cb == "Y":
                    d_mm = min(W_mm, float(dep) * scale)
                    cutter = cq.Workplane("XZ").workplane(offset=1.0).center(hx, hy).circle(r_cb).extrude(-(d_mm + 1.0))
                elif axis_cb == "X":
                    d_mm = min(L_mm, float(dep) * scale)
                    cutter = cq.Workplane("YZ").workplane(offset=-1.0).center(hx, hy).circle(r_cb).extrude(d_mm + 1.0)
                else:
                    d_mm = min(eff_T_mm, float(dep) * scale)
                    cutter = cq.Workplane("XY").workplane(offset=eff_T_mm - d_mm).center(hx, hy).circle(r_cb).extrude(d_mm + 1.0)
                solid = solid.cut(cutter)
                applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting counterbore: {exc}")

        elif ftype == "slot":
            slen, swid, pos = f.get("length"), f.get("width"), f.get("position")
            if not slen or not swid or not pos or len(pos) < 2:
                warnings.append("Skipped slot missing length/width/position.")
                continue
            sx, sy = float(pos[0]) * scale, float(pos[1]) * scale
            ang = float(f.get("angle", 0.0))
            s_thru = f.get("through") is not False and not f.get("depth")
            s_dep = f.get("depth")
            try:
                if s_thru or not s_dep:
                    cutter = cq.Workplane("XY").workplane(offset=-1.0).center(sx, sy).slot2D(float(slen) * scale, float(swid) * scale, ang).extrude(eff_T_mm + 2.0)
                else:
                    d_mm = min(eff_T_mm, float(s_dep) * scale)
                    cutter = cq.Workplane("XY").workplane(offset=eff_T_mm - d_mm).center(sx, sy).slot2D(float(slen) * scale, float(swid) * scale, ang).extrude(d_mm + 1.0)
                solid = solid.cut(cutter)
                applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting slot at {pos}: {exc}")

        elif ftype == "pocket":
            dep, pos = f.get("depth"), f.get("position")
            is_circ_pk = str(f.get("shape") or "").lower() == "circular" and f.get("diameter")
            pw, ph = f.get("width"), f.get("length")
            if is_circ_pk:
                if not dep or not pos or len(pos) < 2:
                    warnings.append(f"Skipped circular recess Ø{f.get('diameter')}: missing depth/position.")
                    continue
                px, py = float(pos[0]) * scale, float(pos[1]) * scale
                d_mm = min(eff_T_mm, float(dep) * scale)
                try:
                    cutter = (
                        cq.Workplane("XY").workplane(offset=eff_T_mm - d_mm).center(px, py)
                        .circle((float(f["diameter"]) * scale) / 2.0).extrude(d_mm + 1.0)
                    )
                    solid = solid.cut(cutter)
                    applied.append(f)
                except Exception as exc:
                    warnings.append(f"Failed cutting circular recess: {exc}")
                continue
            if not pw or not ph or not dep or not pos or len(pos) < 2:
                warnings.append(f"Skipped pocket (depth={dep}): missing explicit width/length/position.")
                continue
            px, py = float(pos[0]) * scale, float(pos[1]) * scale
            d_mm = min(eff_T_mm, float(dep) * scale)
            try:
                cutter = cq.Workplane("XY").workplane(offset=eff_T_mm - d_mm).center(px, py).rect(float(ph) * scale, float(pw) * scale).extrude(d_mm + 1.0)
                solid = solid.cut(cutter)
                applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting pocket: {exc}")

        elif ftype == "step":
            sw, sl, dep, pos = f.get("width"), f.get("length"), f.get("depth"), f.get("position")
            if not sw or not sl or not dep or not pos or len(pos) < 2:
                warnings.append("Skipped prismatic step missing width/length/depth/position.")
                continue
            px, py = float(pos[0]) * scale, float(pos[1]) * scale
            d_mm = min(eff_T_mm, float(dep) * scale)
            try:
                cutter = cq.Workplane("XY").workplane(offset=eff_T_mm - d_mm).center(px, py).rect(float(sl) * scale, float(sw) * scale).extrude(d_mm + 1.0)
                solid = solid.cut(cutter)
                applied.append(f)
            except Exception as exc:
                warnings.append(f"Failed cutting step: {exc}")

    # Apply chamfers and fillets LAST cleanly without double-rounding already-filleted corners
    for ch in features:
        if ch.get("type") != "chamfer":
            continue
        sz = ch.get("size")
        if not sz or float(sz) <= 0:
            continue
        sz_mm = float(sz) * scale
        if sz_mm >= min(L_mm, W_mm) * 0.45:
            warnings.append(f"Chamfer {sz:g} exceeds block margin; skipped.")
            continue
        try:
            solid = solid.edges("|Z").chamfer(sz_mm)
            applied.append(ch)
        except Exception as exc:
            warnings.append(f"Could not chamfer prismatic corners ({exc}).")

    valid_fillets = []
    for fl in features:
        if fl.get("type") != "fillet":
            continue
        rad = fl.get("radius")
        if not rad or float(rad) <= 0:
            continue
        rad_mm = float(rad) * scale
        if rad_mm >= min(L_mm, W_mm) * 0.45:
            warnings.append(f"Fillet R{rad:g} exceeds plate size; skipped.")
            continue
        valid_fillets.append(fl)

    # Skip blanket corner fillets when outline_xy already models the curved plan boundary
    if not (isinstance(outline_xy, (list, tuple)) and len(outline_xy) >= 12):
        if len(valid_fillets) >= 2 and all(int(fl.get("qty", 1) or 1) <= 2 for fl in valid_fillets[:2]):
            for fl, sel in ((valid_fillets[0], "|Z and >X"), (valid_fillets[1], "|Z and <X")):
                try:
                    solid = solid.edges(sel).fillet(float(fl["radius"]) * scale)
                    applied.append(fl)
                except Exception as exc:
                    warnings.append(f"Could not fillet prismatic corners ({exc}).")
        elif valid_fillets:
            fl_corner = next((f for f in valid_fillets if int(f.get("qty", 1) or 1) >= 4), valid_fillets[0])
            try:
                solid = solid.edges("|Z").fillet(float(fl_corner["radius"]) * scale)
                applied.append(fl_corner)
            except Exception as exc:
                warnings.append(f"Could not fillet prismatic corners ({exc}).")

    return solid, applied


def build_solid_from_features(
    feature_spec: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    part_class: Optional[str] = None,
    unit: Optional[str] = None,
    out_dir: str | Path | None = None,
    stem: str = "part_model",
) -> dict[str, Any]:
    """Build 3D CAD solid from extracted features using CadQuery (trimesh fallback) and export STEP & STL."""
    if isinstance(feature_spec, dict):
        features = list(feature_spec.get("features") or [])
        raw_p_cls = str(part_class or feature_spec.get("part_class") or "").upper()
        p_cls = raw_p_cls or "PRISMATIC"
        u_raw = unit or feature_spec.get("unit") or "mm"
        warnings = list(feature_spec.get("build_warnings") or [])
        skipped_features: list[dict[str, Any]] = []

        def _record_skip(
            feat_id: Any,
            feat_type: str,
            src_id: Any,
            src_txt: Any,
            reason: str,
            severity: str = "critical",
        ) -> None:
            skipped_features.append(
                {
                    "feature_id": feat_id or f"UNAPPLIED_{len(skipped_features) + 1:03d}",
                    "feature_type": feat_type,
                    "source_dim_id": src_id,
                    "source_text": src_txt,
                    "skip_reason": reason,
                    "severity": severity,
                    "review_status": "needs_review",
                }
            )

        conflict_ids = {
            dim_id
            for conflict in feature_spec.get("dimension_conflicts") or []
            for dim_id in conflict.get("dimension_ids") or []
            if dim_id is not None
        }
        correspondence = feature_spec.get("feature_correspondences") or {}
        unresolved_feature_ids = {
            unmatched.get("feature_id")
            for unmatched in correspondence.get("unmatched") or []
            if unmatched.get("manual_review") is True and unmatched.get("feature_id") is not None
            and unmatched.get("status") in ("conflict", "unresolved")
        }
        safe_features: list[dict[str, Any]] = []
        for feature in features:
            feature_id = feature.get("feature_id")
            source_dim_id = feature.get("source_dim_id")
            ftype = str(feature.get("type") or "unknown")
            src_txt = feature.get("source_text")
            if source_dim_id in conflict_ids:
                msg_c = f"Skipped feature {feature_id or ftype} because its source dimension conflicts across views."
                warnings.append(msg_c)
                _record_skip(feature_id, ftype, source_dim_id, src_txt, msg_c, "critical")
                continue
            if feature_id in unresolved_feature_ids:
                if ftype == "hole_pattern":
                    msg_u = "Skipped hole_pattern: center position was not explicitly provided; PCD was not assumed."
                elif ftype == "hole":
                    msg_u = f"Skipped hole Ø{feature.get('diameter', '?')}: through/blind status is unspecified; add a THRU callout or explicit depth."
                else:
                    msg_u = f"Skipped feature {feature_id or ftype} because its feature correspondence requires manual review."
                warnings.append(msg_u)
                _record_skip(feature_id, ftype, source_dim_id, src_txt, msg_u, "critical")
                continue
            safe_features.append(feature)
        features = safe_features
        correspondence_confidence = float(correspondence.get("reconstruction_confidence") or 0.0)
        correspondence_level = str(correspondence.get("reconstruction_confidence_level") or "manual_review")
    else:
        features = list(feature_spec)
        raw_p_cls = str(part_class or "").upper()
        p_cls = raw_p_cls or "PRISMATIC"
        u_raw = unit or "mm"
        warnings = []
        skipped_features = []

        def _record_skip(
            feat_id: Any,
            feat_type: str,
            src_id: Any,
            src_txt: Any,
            reason: str,
            severity: str = "critical",
        ) -> None:
            skipped_features.append(
                {
                    "feature_id": feat_id or f"UNAPPLIED_{len(skipped_features) + 1:03d}",
                    "feature_type": feat_type,
                    "source_dim_id": src_id,
                    "source_text": src_txt,
                    "skip_reason": reason,
                    "severity": severity,
                    "review_status": "needs_review",
                }
            )

        correspondence_confidence = 0.0
        correspondence_level = "manual_review"

    comp_family = (
        str(feature_spec.get("component_family") or "").lower()
        if isinstance(feature_spec, dict)
        else ""
    )
    elig_status = (
        str(feature_spec.get("eligibility_status") or "").lower()
        if isinstance(feature_spec, dict)
        else ""
    )
    if (
        elig_status == "unsupported_geometry"
        or raw_p_cls in ("UNKNOWN", "SHEET_METAL")
        or comp_family in ("gear", "sheet_metal", "casting", "forging")
    ):
        msg_unsup = (
            (feature_spec.get("unsupported_reason") if isinstance(feature_spec, dict) else None)
            or f"Unsupported or unresolved component geometry ({p_cls}/{comp_family or 'unknown'}); refusing generic cylinder/block fallback."
        )
        if msg_unsup not in warnings:
            warnings.append(msg_unsup)
        return {
            "ok": False,
            "validation_status": "unsupported_geometry",
            "backend": None,
            "part_class": p_cls,
            "component_family": comp_family or None,
            "unit_source": _unit_scale_to_mm(u_raw)[1],
            "cad_unit": "mm",
            "build_warnings": warnings,
            "features_applied": [],
            "skipped_features": skipped_features,
            "step_path": None,
            "stl_path": None,
        }
    scale, norm_u = _unit_scale_to_mm(u_raw)
    for thread in features:
        if thread.get("type") != "thread":
            continue
        designation = thread.get("designation") or "thread"
        representation = thread.get("representation") or "symbolic"
        if representation == "helical":
            warnings.append(f"Thread {designation} retained with helical metadata; base solid preserved because no validated helix was applied.")
        else:
            warnings.append(f"Thread {designation} retained as {representation} metadata; no helical solid was fabricated.")
    if p_cls == "TURNED" and (
        comp_family in ("l_bracket", "bracket", "block", "housing", "hex_nut")
        or any(f.get("type") == "base_block" for f in features)
    ):
        warnings.append(
            f"Refused incompatible CAD strategy: PRISMATIC component family {comp_family or 'base_block'!r} cannot be built as a TURNED cylinder."
        )
        return {
            "ok": False,
            "backend": None,
            "part_class": p_cls,
            "component_family": comp_family or None,
            "unit_source": norm_u,
            "cad_unit": "mm",
            "build_warnings": warnings,
            "features_applied": [],
            "step_path": None,
            "stl_path": None,
        }
    if p_cls != "TURNED" and any(feature.get("type") == "v_groove" for feature in features):
        warnings.append("V-groove features require a TURNED part class; refusing an incompatible solid.")
        return {
            "ok": False,
            "backend": None,
            "part_class": p_cls,
            "component_family": comp_family or None,
            "unit_source": norm_u,
            "cad_unit": "mm",
            "build_warnings": warnings,
            "features_applied": [],
            "step_path": None,
            "stl_path": None,
        }

    # Primary backend: CadQuery
    cq_mod = None
    try:
        import cadquery as cq_mod  # type: ignore
    except ImportError:
        cq_mod = None

    if cq_mod is not None:
        if p_cls == "TURNED":
            solid, applied = _build_turned_revolve_cadquery(
                cq_mod,
                features,
                scale,
                warnings,
                feature_spec=feature_spec,
            )
        else:
            solid, applied = _build_prismatic_extrude_cadquery(
                cq_mod,
                features,
                scale,
                warnings,
                component_family=comp_family,
            )

        if solid is None:
            return {
                "ok": False,
                "backend": "cadquery",
                "part_class": p_cls,
                "component_family": comp_family or None,
                "unit_source": norm_u,
                "cad_unit": "mm",
                "build_warnings": warnings,
                "features_applied": applied,
                "skipped_features": skipped_features,
                "step_path": None,
                "stl_path": None,
            }

        shp = solid.val()
        bb = shp.BoundingBox()
        vol = round(float(shp.Volume()), 3)
        dims_valid = (
            math.isfinite(vol)
            and vol > 1e-6
            and all(
                math.isfinite(float(ext)) and float(ext) > 1e-4
                for ext in (bb.xlen, bb.ylen, bb.zlen)
            )
        )
        if not dims_valid:
            warnings.append("CAD construction failed: generated solid has non-positive volume or invalid bounding box.")
            return {
                "ok": False,
                "backend": "cadquery",
                "part_class": p_cls,
                "unit_source": norm_u,
                "cad_unit": "mm",
                "build_warnings": warnings,
                "features_applied": applied,
                "step_path": None,
                "stl_path": None,
            }
        step_path: Optional[Path] = None
        stl_path: Optional[Path] = None
        if out_dir is not None:
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            step_path = out_p / f"{stem}.step"
            stl_path = out_p / f"{stem}.stl"
            cq_mod.exporters.export(solid, str(step_path))
            cq_mod.exporters.export(solid, str(stl_path), tolerance=0.01, angularTolerance=0.1)

        applied_obj_ids = {id(a) for a in applied}
        applied_fids = {a.get("feature_id") for a in applied if isinstance(a, dict) and a.get("feature_id") is not None}
        critical_types = {
            "hole", "hole_pattern", "v_groove", "groove", "through_hole", "blind_hole",
            "shaft_segment", "step", "taper", "counterbore", "countersink", "slot", "pocket", "boss",
        }
        for feat in features:
            ft = str(feat.get("type") or "")
            if not ft or ft == "thread":
                continue
            if id(feat) in applied_obj_ids or (feat.get("feature_id") and feat.get("feature_id") in applied_fids):
                continue
            matched_warn = next(
                (
                    str(w) for w in warnings
                    if ft in str(w).lower()
                    and any(tok in str(w) for tok in ("Skipped ", "Refused ", "Could not ", "Exceeds ", "exceeds ", "skipped", "ignored", "Ignored ", "missing"))
                ),
                None,
            )
            skip_msg = matched_warn or f"Skipped unmodeled feature {ft!r} ({feat.get('feature_id') or 'no-id'}): insufficient geometry or unsupported operation."
            if not matched_warn:
                warnings.append(skip_msg)
            _record_skip(
                feat.get("feature_id"),
                ft,
                feat.get("source_dim_id"),
                feat.get("source_text"),
                skip_msg,
                "critical" if ft in critical_types else "moderate",
            )

        if comp_family == "pulley" and not any(
            str(a.get("type") or "") in ("v_groove", "through_hole", "counterbore", "shaft_segment")
            for a in applied
            if isinstance(a, dict)
        ):
            msg_pul = "Pulley component lacks groove or bore features; bare cylinder cannot satisfy pulley geometry."
            if msg_pul not in warnings:
                warnings.append(msg_pul)
            _record_skip("PULLEY_GROOVE_CHECK", "v_groove", None, None, msg_pul, "critical")

        if comp_family == "dust_cap" and not any(
            str(a.get("type") or "") in ("hole_pattern", "through_hole", "counterbore")
            for a in applied
            if isinstance(a, dict)
        ):
            msg_dc = "Dust cap component lacks PCD bolt pattern or bore geometry; bare cylinder is insufficient."
            if msg_dc not in warnings:
                warnings.append(msg_dc)
            _record_skip("DUST_CAP_CHECK", "hole_pattern", None, None, msg_dc, "critical")

        if comp_family in ("sleeve", "bushing") and not any(
            str(a.get("type") or "") in ("through_hole", "counterbore", "blind_hole")
            for a in applied
            if isinstance(a, dict)
        ):
            msg_slv = f"{comp_family.title()} component lacks internal bore feature; solid cylinder is incomplete."
            if msg_slv not in warnings:
                warnings.append(msg_slv)
            _record_skip("SLEEVE_BORE_CHECK", "through_hole", None, None, msg_slv, "critical")

        if comp_family in ("pin", "shaft", "stepped_shaft") and isinstance(feature_spec, dict) and (feature_spec.get("rotational_profile") or {}).get("incomplete_taper_geometry"):
            msg_tp = "Pin/shaft contains explicit taper angle(s) not modeled as conical frustum stations."
            if msg_tp not in warnings:
                warnings.append(msg_tp)
            _record_skip("TAPER_GEOM_CHECK", "taper", None, None, msg_tp, "critical")

        if comp_family == "stepped_shaft" and isinstance(feature_spec, dict) and (feature_spec.get("rotational_profile") or {}).get("incomplete_stepped_profile"):
            msg_shf = "Stepped shaft axial stations could not be resolved cleanly into ordered steps."
            if msg_shf not in warnings:
                warnings.append(msg_shf)
            _record_skip("STEPPED_SHAFT_CHECK", "shaft_segment", None, None, msg_shf, "critical")

        return {
            "ok": True,
            "backend": "cadquery",
            "part_class": p_cls,
            "component_family": comp_family or None,
            "unit_source": norm_u,
            "cad_unit": "mm",
            "correspondence_confidence": correspondence_confidence,
            "correspondence_confidence_level": correspondence_level,
            "inch_to_mm_factor": scale,
            "volume_mm3": vol,
            "bounding_box_mm": {
                "xlen": round(float(bb.xlen), 3),
                "ylen": round(float(bb.ylen), 3),
                "zlen": round(float(bb.zlen), 3),
            },
            "features_applied": applied,
            "skipped_features": skipped_features,
            "build_warnings": warnings,
            "step_path": str(step_path) if step_path else None,
            "stl_path": str(stl_path) if stl_path else None,
        }

    # Trimesh fallback (STL only when CadQuery unavailable; STEP requires OCCT)
    try:
        import trimesh  # type: ignore

        mesh = None
        applied_tm: list[dict[str, Any]] = []
        if p_cls == "TURNED":
            outer_features = [f for f in features if f.get("type") == "outer_cylinder"]
            unsupported = [f for f in features if f.get("type") != "outer_cylinder"]
            rp_tm = feature_spec.get("rotational_profile") if isinstance(feature_spec, dict) else None
            if isinstance(rp_tm, dict):
                val_tm = rp_tm.get("validation") or {}
                if rp_tm.get("conflicts") or val_tm.get("ordering_valid") is False or val_tm.get("boundary_valid") is False:
                    unsupported.append({"type": "invalid_or_conflicting_rotational_profile"})
                if any(st.get("segment_type") == "tapered" for st in (rp_tm.get("stations") or [])):
                    unsupported.append({"type": "tapered_rotational_profile"})
                if len(rp_tm.get("stations") or []) > 1:
                    unsupported.append({"type": "multi_station_rotational_profile"})
            if len(outer_features) > 1:
                unsupported.append({"type": "multiple outer_cylinder features"})
            if unsupported:
                unsupported_names = sorted({str(f.get("type") or "unknown") for f in unsupported})
                return {
                    "ok": False,
                    "backend": "trimesh",
                    "part_class": p_cls,
                    "unit_source": norm_u,
                    "cad_unit": "mm",
                    "build_warnings": warnings + [
                        "Trimesh fallback only models an unmodified cylinder; refusing incomplete geometry with unsupported feature(s): "
                        + ", ".join(unsupported_names)
                        + "."
                    ],
                    "features_applied": [],
                    "step_path": None,
                    "stl_path": None,
                }
            outer = next((f for f in features if f.get("type") == "outer_cylinder"), None)
            if outer and outer.get("diameter") and outer.get("length"):
                r = (float(outer["diameter"]) * scale) / 2.0
                h = float(outer["length"]) * scale
                mesh = trimesh.creation.cylinder(radius=r, height=h, sections=64)
                applied_tm.append(outer)
                warnings.append("CadQuery unavailable; used trimesh cylinder fallback (STEP export unavailable without OCCT).")
        else:
            block_features = [f for f in features if f.get("type") == "base_block"]
            unsupported = [f for f in features if f.get("type") != "base_block"]
            if any(f.get("outline_xy") for f in block_features):
                unsupported.append({"type": "non-rectangular base_block outline"})
            if len(block_features) > 1:
                unsupported.append({"type": "multiple base_block features"})
            if unsupported:
                unsupported_names = sorted({str(f.get("type") or "unknown") for f in unsupported})
                return {
                    "ok": False,
                    "backend": "trimesh",
                    "part_class": p_cls,
                    "unit_source": norm_u,
                    "cad_unit": "mm",
                    "build_warnings": warnings + [
                        "Trimesh fallback only models an unmodified rectangular base block; refusing incomplete geometry with unsupported feature(s): "
                        + ", ".join(unsupported_names)
                        + "."
                    ],
                    "features_applied": [],
                    "step_path": None,
                    "stl_path": None,
                }
            block = next((f for f in features if f.get("type") == "base_block"), None)
            if block and block.get("length") and block.get("width") and block.get("thickness"):
                ext = [float(block["length"]) * scale, float(block["width"]) * scale, float(block["thickness"]) * scale]
                mesh = trimesh.creation.box(extents=ext)
                applied_tm.append(block)
                warnings.append("CadQuery unavailable; used trimesh box fallback (STEP export unavailable without OCCT).")

        if mesh is None:
            warnings.append("Insufficient features for trimesh fallback.")
            return {"ok": False, "backend": "trimesh", "build_warnings": warnings, "features_applied": []}

        bounds = mesh.bounds
        extents = [float(bounds[1][idx]) - float(bounds[0][idx]) for idx in range(3)]
        vol_tm = round(float(mesh.volume), 3)
        if not (math.isfinite(vol_tm) and vol_tm > 1e-6 and all(math.isfinite(e) and e > 1e-4 for e in extents)):
            warnings.append("CAD construction failed: trimesh fallback solid has non-positive volume or invalid bounding box.")
            return {"ok": False, "backend": "trimesh", "build_warnings": warnings, "features_applied": []}
        stl_path = None
        if out_dir is not None:
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            stl_path = out_p / f"{stem}.stl"
            mesh.export(str(stl_path))
        return {
            "ok": True,
            "backend": "trimesh",
            "part_class": p_cls,
            "unit_source": norm_u,
            "cad_unit": "mm",
            "correspondence_confidence": correspondence_confidence,
            "correspondence_confidence_level": correspondence_level,
            "volume_mm3": vol_tm,
            "bounding_box_mm": {
                "xlen": round(float(extents[0]), 3),
                "ylen": round(float(extents[1]), 3),
                "zlen": round(float(extents[2]), 3),
            },
            "features_applied": applied_tm,
            "build_warnings": warnings,
            "step_path": None,
            "stl_path": str(stl_path) if stl_path else None,
        }
    except Exception as exc:
        warnings.append(f"No 3D CAD backend available ({exc}).")
        return {"ok": False, "backend": None, "build_warnings": warnings, "features_applied": []}


__all__ = [
    "build_solid_from_features",
]
