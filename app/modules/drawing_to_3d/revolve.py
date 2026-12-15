"""Generic reconstruction of ROTATIONAL parts (pins, shafts, bushes, rings, turned bases ...) from the drawing itself.

Nothing in here is tuned to a particular drawing. The steps are:
1. Find the section / profile view: the view whose filled silhouette is mirror-symmetric about one axis
   (section hatching is used to tell material from holes when present).
2. Measure the outer and inner half-profile radius row by row (in pixels).
3. Find the drawing scale (px per unit) by matching the measured overall length and diameters with the
   numbers that OCR read on the drawing (needs at least two independent agreements).
4. Convert the profile to drawing units, simplify it, and snap vertices to the drawing's own numbers.
5. Describe every feature (cylinders, tapers, chamfers, bores, threads) with where its value came from.

If any step is not confident the function returns None (or ok=False with a reason) - values are never invented."""
import math
import re

import cv2
import numpy as np

# --------------------------------------------------------------------------- helpers


def _odd(n):
    n = int(max(3, n))
    return n if n % 2 else n + 1


def _value_of(it):
    """Primary (metric) value of an OCR item, preferring the exact digits that were printed."""
    ext = it.get("extra") or {}
    ps = ext.get("point_str")
    try:
        if ps and abs(float(ps) - float(it["value"])) < 0.2:
            return float(ps)
    except (TypeError, ValueError):
        pass
    return float(it["value"])


def _ocr_values(items):
    """Split OCR items into usable groups. Bracketed dual-unit values ([inch]) are ignored."""
    lin, dia, rad, threads, angles = [], [], [], [], []
    for it in items or []:
        ext = it.get("extra") or {}
        if ext.get("dual_bracket"):
            continue
        k = it.get("kind")
        try:
            v = _value_of(it)
        except (TypeError, ValueError):
            continue
        if v <= 0:
            continue
        rec = {"v": v, "text": it.get("text", ""), "kind": k, "extra": ext, "bbox": it.get("bbox")}
        if k in ("linear", "thickness"):
            lin.append(rec)
        elif k == "diameter":
            dia.append(rec)
        elif k == "radius":
            rad.append(rec)
        elif k == "thread":
            threads.append(rec)
        elif k == "angle":
            angles.append(rec)
    return lin, dia, rad, threads, angles


def _thread_info(t):
    """Major / minor diameter (mm) and readable spec for a thread item."""
    ext = t.get("extra") or {}
    major = float(t["v"])
    spec = ext.get("thread_spec") or t.get("text") or f"M{major:g}"
    spec = re.sub(r"\s+TO\s+DEPTH\s+SHOWN.*$", "", spec, flags=re.I).strip()
    pitch = None
    if ext.get("pitch"):
        pitch = float(ext["pitch"])
    elif ext.get("tpi"):
        pitch = 25.4 / float(ext["tpi"])
    minor = major - 1.0825 * pitch if pitch else major * 0.85
    return {"major": major, "minor": round(minor, 3), "pitch": pitch, "spec": spec}


# --------------------------------------------------------------------------- image analysis


def _stroke_width(ink):
    """Typical line thickness (px): mode of short horizontal ink runs."""
    rows = ink[:: max(1, ink.shape[0] // 400)]
    runs = []
    for r in rows:
        d = np.diff(np.concatenate(([0], r.astype(np.int8), [0])))
        s = np.where(d == 1)[0]
        e = np.where(d == -1)[0]
        ln = e - s
        runs.extend(ln[(ln >= 1) & (ln <= 25)].tolist())
    if not runs:
        return 3
    vals, cnt = np.unique(runs, return_counts=True)
    return int(max(1, vals[np.argmax(cnt)]))


def _solid_mask(gray, exclude_boxes):
    """Return (solid mask, hatched?) - material regions of the sheet.

    Enclosed white cells are material when they are hatch-sized; large enclosed cells are holes / empty
    view interiors. Thin lines (dimension, leader, extension, centre lines) are removed by opening."""
    H, W = gray.shape
    ink = (gray < 150).astype(np.uint8)
    for (x, y, w, h) in exclude_boxes:
        ink[max(0, y):y + h, max(0, x):x + w] = 0
    sw = _stroke_width(ink)
    # join tiny anti-aliasing gaps
    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    white = (1 - ink_c).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    border = set(np.unique(np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))).tolist())
    dt = cv2.distanceTransform(white, cv2.DIST_L2, 3)
    maxdt = np.zeros(n, np.float32)
    np.maximum.at(maxdt, lab.ravel(), dt.ravel())

    # hatch cells: enclosed, elongated, slanted
    hatch_ids, hatch_widths = [], []
    min_a = max(20, (2 * sw) ** 2)
    for i in range(1, n):
        if i in border:
            continue
        x, y, w, h, a = st[i]
        if a < min_a or a > 0.02 * H * W:
            continue
        if maxdt[i] < 1.5:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        if len(xs) < 10:
            continue
        rect = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
        (rw, rh), ang = rect[1], rect[2]
        lo, hi = min(rw, rh), max(rw, rh)
        if lo <= 0 or hi / lo < 2.2:
            continue
        a90 = abs(ang) % 90
        if 12 <= a90 <= 78:
            hatch_ids.append(i)
            hatch_widths.append(2 * maxdt[i])
    hatched = len(hatch_ids) >= 12
    spacing = float(np.median(hatch_widths)) if hatched else 0.0

    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        if i in border:
            continue
        x, y, w, h, a = st[i]
        if hatched:
            # small enclosed cells (hatch strips, thread strips, drill-tip triangles) are material
            if maxdt[i] <= max(1.25 * spacing, 3 * sw) and a < 0.02 * H * W:
                keep[i] = 1
        else:
            # no hatching: every closed outline is treated as a filled silhouette
            if a < 0.25 * H * W:
                keep[i] = 1
    solid = (keep[lab] | ink_c).astype(np.uint8)
    k = _odd(max(3 * sw, 0.0028 * max(H, W)))
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return solid, hatched, sw, spacing, (hatch_ids, lab)


def _hatch_density(comp_mask, hatch_info):
    ids, lab = hatch_info
    if not ids:
        return 0
    ys, xs = np.nonzero(comp_mask)
    if not len(xs):
        return 0
    sub = lab[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    msk = comp_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
    return int(len(set(np.unique(sub[msk]).tolist()) & set(ids)))


def _profile_from_mask(m, sw):
    """Per-row outer and inner half-widths about the best vertical symmetry axis.

    m: binary mask of ONE view (rows = axial direction). Returns dict or None."""
    ys, xs = np.nonzero(m)
    if len(xs) < 200:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    rows_l, rows_r = [], []
    for y in range(y0, y1 + 1):
        r = np.nonzero(m[y])[0]
        if len(r):
            rows_l.append(r.min())
            rows_r.append(r.max())
        else:
            rows_l.append(-1)
            rows_r.append(-1)
    L = np.array(rows_l, float)
    R = np.array(rows_r, float)
    ok = L >= 0
    if ok.sum() < 20:
        return None
    axis = float(np.median((L[ok] + R[ok]) / 2.0))
    # mirror symmetry score
    sub = m[y0:y1 + 1]
    xa = int(round(axis))
    half = int(max(axis - L[ok].min(), R[ok].max() - axis)) + 2
    x_lo, x_hi = max(0, xa - half), min(m.shape[1], xa + half + 1)
    win = sub[:, x_lo:x_hi]
    pad_l = (xa - half) - x_lo
    if win.shape[1] < 4:
        return None
    flipped = win[:, ::-1]
    # align flip about axis
    shift = (x_lo + x_hi - 1) - 2 * xa
    flipped = np.roll(flipped, shift, axis=1) if shift else flipped
    inter = np.logical_and(win > 0, flipped > 0).sum()
    union = np.logical_or(win > 0, flipped > 0).sum()
    sym = inter / max(union, 1)
    del pad_l

    outer, inner = [], []
    for k, y in enumerate(range(y0, y1 + 1)):
        row = m[y]
        if not ok[k]:
            outer.append(np.nan)
            inner.append(np.nan)
            continue
        ro_l = axis - L[k]
        ro_r = R[k] - axis
        ro = (ro_l + ro_r) / 2.0
        # inner: first material pixel from the axis outward on each side
        if row[xa] or (xa + 1 < len(row) and row[xa + 1]) or row[max(0, xa - 1)]:
            ri = 0.0
        else:
            right = np.nonzero(row[xa:])[0]
            left = np.nonzero(row[:xa + 1][::-1])[0]
            if len(right) and len(left):
                ri = (right[0] + left[0]) / 2.0
            else:
                ri = 0.0
        outer.append(ro)
        inner.append(ri)
    outer = np.array(outer)
    inner = np.array(inner)
    # remove single-row spikes
    k = 5
    if len(outer) > k:
        from scipy.ndimage import median_filter
        o2 = outer.copy()
        o2[np.isnan(o2)] = 0
        i2 = inner.copy()
        i2[np.isnan(i2)] = 0
        outer = median_filter(o2, size=k, mode="nearest")
        inner = median_filter(i2, size=k, mode="nearest")
    # line-thickness compensation: the outline stroke is drawn centred on the true edge
    half_sw = sw / 2.0
    outer = np.maximum(outer - half_sw, 0)
    inner = np.where(inner > 0, inner + half_sw, 0)
    inner = np.minimum(inner, np.maximum(outer - sw, 0))
    return {"y0": y0, "y1": y1, "axis": axis, "outer": outer, "inner": inner, "sym": float(sym)}


# --------------------------------------------------------------------------- geometry helpers


def _dp(points, eps):
    """Douglas-Peucker on an open polyline of (r, z) points."""
    if len(points) < 3:
        return points
    pts = np.array(points, np.float32).reshape(-1, 1, 2)
    out = cv2.approxPolyDP(pts, eps, False).reshape(-1, 2)
    return [[float(a), float(b)] for a, b in out]


def _near(v, cands, rel=0.015, abs_tol=0.15):
    best, bd = None, None
    for c in cands:
        d = abs(c - v)
        if d <= max(abs_tol, rel * c) and (bd is None or d < bd):
            best, bd = c, d
    return best


def _find_scale(feat_px, lin_vals, dia_vals):
    """feat_px: dict name -> (px, kind) with kind 'len' or 'dia'. Returns (scale, matches) or (None, [])."""
    all_vals = sorted(set(lin_vals) | set(dia_vals))
    if not all_vals:
        return None, []
    cands = []
    for name, (px, kind) in feat_px.items():
        if px <= 5:
            continue
        pool = dia_vals + lin_vals if kind == "dia" else lin_vals + dia_vals
        for v in pool:
            cands.append(px / v)
    best = None
    for s in cands:
        matches = []
        for name, (px, kind) in feat_px.items():
            v = px / s
            pool = (dia_vals or lin_vals) if kind == "dia" else lin_vals
            m = _near(v, pool, rel=0.025, abs_tol=0.25)
            if m is None and kind == "dia":
                m = _near(v, lin_vals, rel=0.025, abs_tol=0.25)
            if m is not None:
                matches.append((name, m, v))
        names = {n for n, _, _ in matches}
        score = (len(names), ("length" in names) + ("max_dia" in names), -abs(np.log(max(s, 1e-6))))
        if best is None or score > best[0]:
            best = (score, s, matches)
    if not best or best[0][0] < 2 or best[0][1] < 1:
        return None, []
    # refine scale by the matched big features (length / max diameter)
    ratios = [feat_px[n][0] / m for n, m, _ in best[2] if n in ("length", "max_dia")]
    s = float(np.median(ratios)) if ratios else best[1]
    return s, best[2]


# --------------------------------------------------------------------------- main entry


def detect_revolved(gray, items, words=None, unit=None, notes_zones=None, debug_dir=None):
    """Try to reconstruct a rotational part. Returns a proposal dict (ok=True) or None if the drawing
    does not look like a turned part (so other reconstructions can be tried)."""
    H, W = gray.shape
    lin, dia, rad, threads, angles = _ocr_values(items)
    lin_vals = [r["v"] for r in lin]
    dia_vals = [r["v"] for r in dia]
    th_infos = [_thread_info(t) for t in threads]
    if len(lin_vals) + len(dia_vals) < 2:
        return None

    excl = []
    for z in notes_zones or []:
        if isinstance(z, dict) and all(k in z for k in ("x", "y", "w", "h")):
            excl.append((int(z["x"]), int(z["y"]), int(z["w"]), int(z["h"])))
        elif isinstance(z, dict) and z.get("bbox"):
            x, y, w, h = z["bbox"]
            excl.append((int(x), int(y), int(w), int(h)))
    solid, hatched, sw, spacing, hinfo = _solid_mask(gray, excl)
    if debug_dir:
        cv2.imwrite(str(debug_dir / "rev_solid.png"), solid * 255)

    n, lab, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    comps = [i for i in range(1, n) if st[i][4] > 0.0015 * H * W]
    if not comps:
        return None

    # group components that belong to the same view (e.g. two walls of a hollow section)
    best = None
    for orient in ("v", "h"):
        for i in comps:
            x, y, w, h, a = st[i]
            members = [i]
            for j in comps:
                if j == i:
                    continue
                xj, yj, wj, hj, aj = st[j]
                if orient == "v":
                    ov = min(y + h, yj + hj) - max(y, yj)
                    if ov > 0.5 * min(h, hj) and abs((xj + wj / 2) - (x + w / 2)) < 1.5 * (w + wj):
                        members.append(j)
                else:
                    ov = min(x + w, xj + wj) - max(x, xj)
                    if ov > 0.5 * min(w, wj) and abs((yj + hj / 2) - (y + h / 2)) < 1.5 * (h + hj):
                        members.append(j)
            m = np.isin(lab, members).astype(np.uint8)
            ys, xs = np.nonzero(m)
            bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
            sub = m[by0:by1 + 1, bx0:bx1 + 1]
            if orient == "h":
                sub = sub.T.copy()
            prof = _profile_from_mask(sub, sw)
            if not prof or prof["sym"] < 0.82:
                continue
            hd = _hatch_density(m, hinfo) if hatched else 0
            area = int(sub.sum())
            score = (hd > 5, prof["sym"] > 0.9, hd, area)
            if best is None or score > best[0]:
                best = (score, orient, (bx0, by0, bx1, by1), prof, members, hd)
    if best is None:
        return None
    _, orient, box, prof, members, hd = best

    outer, inner = prof["outer"], prof["inner"]
    n_rows = len(outer)
    L_px = float(n_rows)
    D_px = float(2 * np.nanmax(outer))
    if D_px <= 10 or L_px <= 10:
        return None

    # pixel features for scale finding
    feat = {"length": (L_px, "len"), "max_dia": (D_px, "dia")}
    # end diameters (avg of 3% band at each end)
    band = max(3, int(0.03 * n_rows))
    feat["top_dia"] = (float(2 * np.median(outer[:band])), "dia")
    feat["bot_dia"] = (float(2 * np.median(outer[-band:])), "dia")
    in_rows = inner > 0
    if in_rows.any():
        feat["bore_dia"] = (float(2 * np.max(inner)), "dia")
        idx = np.nonzero(in_rows)[0]
        feat["bore_depth"] = (float(idx.max() - idx.min() + 1), "len")
    dia_pool = dia_vals + [t["major"] for t in th_infos] + [t["minor"] for t in th_infos]
    s, matches = _find_scale(feat, lin_vals, dia_pool)
    if not s:
        return {
            "ok": False,
            "reason": "A rotational (turned) part was found in the drawing, but its size could not be tied to the "
                      "numbers printed on the drawing with confidence. Please check the dimensions in step 3 or "
                      "enter them in the manual builder.",
        }
    u = unit or "mm"

    # ---- convert to drawing units (z measured from the BOTTOM of the view = far end, top = z = L)
    L = L_px / s
    rows = np.arange(n_rows)
    z = (n_rows - 1 - rows) / s
    r_out = outer / s
    r_in = inner / s
    L_snap = _near(L, lin_vals, rel=0.012, abs_tol=0.3)
    if L_snap:
        z = z * (L_snap / max(z.max(), 1e-6))
        L = L_snap

    eps = max(1.2 / s, 0.0025 * L)
    out_pts = _dp([[float(r_out[k]), float(z[k])] for k in range(n_rows)][::-1], eps)  # bottom -> top

    # snapping values: diameters read on the drawing (+ thread sizes), axial values
    d_snap = dia_vals + [v for v in lin_vals if v > 0.5]
    z_snap = lin_vals

    def snap_r(r):
        m = _near(2 * r, dia_vals, rel=0.02, abs_tol=0.2) or _near(2 * r, d_snap, rel=0.012, abs_tol=0.12)
        return (m / 2.0, True) if m else (round(r, 3), False)

    def snap_z(zv, from_top=False):
        if from_top:
            m = _near(L - zv, z_snap, rel=0.01, abs_tol=0.3)
            if m is not None:
                return L - m
        m = _near(zv, z_snap, rel=0.01, abs_tol=0.3)
        return m if m is not None else round(zv, 3)

    outer_pts = []
    for r, zz in out_pts:
        rs, _ = snap_r(r)
        zs = 0.0 if zz < eps else (L if zz > L - eps else snap_z(zz))
        outer_pts.append([round(rs, 4), round(zs, 4)])
    # force closed ends to axis is done in CAD; ensure monotonic z
    outer_pts.sort(key=lambda p: p[1])
    outer_pts = _dedupe(outer_pts)

    inner_pts = []
    bore_top_open = bool(in_rows[:band].any())
    if in_rows.any() and bore_top_open:
        idx = np.nonzero(in_rows)[0]
        last = idx.max()
        seq = [[float(r_in[k]), float(z[k])] for k in range(0, last + 1)]
        seq.append([0.0, float(z[last])])
        pts = _dp(seq, eps)
        thr_vals = []
        for t in th_infos:
            thr_vals += [t["major"], t["minor"]]
        for r, zz in pts:
            m = _near(2 * r, dia_vals + thr_vals, rel=0.06, abs_tol=0.3) if r > 0 else None
            rs = m / 2 if m else round(r, 3)
            zs = L if zz > L - eps else snap_z(zz, from_top=True)
            inner_pts.append([round(rs, 4), round(zs, 4)])
        inner_pts.sort(key=lambda p: -p[1])
        inner_pts = _dedupe(inner_pts)
        if inner_pts and inner_pts[-1][0] != 0:
            inner_pts.append([0.0, inner_pts[-1][1]])

    features, measurements = _describe(outer_pts, inner_pts, L, u, lin, dia, rad, th_infos, angles)
    measurements.insert(0, {
        "what": "Drawing scale found",
        "measured": f"{s:.3f} px per {u}",
        "ocr": "agreed by " + ", ".join(f"{n.replace('_', ' ')} = {m:g}" for n, m, _ in matches),
        "status": "ok",
    })
    params = {
        "length": round(L, 4),
        "max_diameter": round(2 * max(p[0] for p in outer_pts), 4),
        "outer_profile": outer_pts,
        "inner_profile": inner_pts,
        "features": features,
    }
    assumptions = [
        "Rotational part: the section/profile view was revolved 360° about its centre line.",
        "Every size was measured on the drawing view and snapped to the nearest number printed on the drawing; "
        "rows marked 'check' had no printed number and are measured only.",
    ]
    if th_infos and inner_pts:
        assumptions.append("Threads are modelled at the minor (tap-drill) diameter - the helix is not modelled.")
    if not hatched:
        assumptions.append("No section hatching was found, so internal holes could not be seen and are not modelled.")
    return {
        "ok": True,
        "part_type": "revolved",
        "unit": u,
        "scale_px_per_unit": round(s, 4),
        "params": params,
        "measurements": measurements,
        "assumptions": assumptions,
        "notes": [],
        "callouts": [],
        "circles": [],
        "view_box": [int(v) for v in box],
        "orientation": "vertical" if orient == "v" else "horizontal",
    }


def _dedupe(pts, tol=1e-3):
    out = []
    for p in pts:
        if not out or abs(out[-1][0] - p[0]) > tol or abs(out[-1][1] - p[1]) > tol:
            out.append(p)
    return out


def _src(value, recs, label_tol=0.02):
    for r in recs:
        if abs(r["v"] - value) <= max(0.05, label_tol * value):
            t = r["text"]
            tol = (r.get("extra") or {}).get("tolerance")
            return t + (f" ({tol})" if tol and tol not in t else ""), True
    return "measured on the drawing view (no printed number)", False


def _describe(outer, inner, L, u, lin, dia, rad, th_infos, angles):
    """Readable feature list + measurement rows from the profile."""
    feats, rows = [], []
    all_d = dia + lin

    def row(what, measured, src_ok):
        rows.append({"what": what, "measured": measured, "ocr": src_ok[0], "status": "ok" if src_ok[1] else "check"})

    row("Overall length", f"{L:g} {u}", _src(L, lin))
    feats.append({"type": "length", "value": L})
    dmax = 2 * max(p[0] for p in outer)
    row("Largest outside diameter", f"Ø{dmax:g} {u}", _src(dmax, all_d))
    feats.append({"type": "max_diameter", "value": dmax})

    # outer segments
    for a, b in zip(outer, outer[1:]):
        dz = b[1] - a[1]
        dr = b[0] - a[0]
        if dz <= 1e-6 and abs(dr) <= 1e-6:
            continue
        seg_len = math.hypot(dz, dr)
        if abs(dr) < 0.02 and dz > 0.03 * L:
            d = 2 * a[0]
            row(f"Cylinder Ø{d:g}", f"Ø{d:g} {u} × {dz:g} {u} long (z {a[1]:g}–{b[1]:g})", _src(d, all_d))
            feats.append({"type": "cylinder", "diameter": d, "length": dz, "z0": a[1], "z1": b[1]})
        elif dz > 0.25 * L and abs(dr) > 0.02:
            half = math.degrees(math.atan2(abs(dr), dz))
            d0, d1 = 2 * a[0], 2 * b[0]
            ang_src = None
            for g in angles:
                if abs(g["v"] - half) <= 1.0 or abs(g["v"] - 2 * half) <= 1.5:
                    ang_src = (f"{g['text']} on drawing", True)
            row("Taper (conical body)", f"Ø{d0:g} → Ø{d1:g} {u} over {dz:g} {u}, half-angle {half:.2f}° (included {2 * half:.2f}°)",
                ang_src or ("measured on the drawing view", False))
            feats.append({"type": "taper", "d0": d0, "d1": d1, "length": dz, "half_angle": round(half, 3)})
        elif seg_len < 0.06 * L and abs(dr) > 0 and dz > 0 and 25 <= math.degrees(math.atan2(dz, abs(dr))) <= 65:
            c = round(min(abs(dr), dz), 3)
            row("Edge chamfer", f"{c:g} {u} × 45° at z = {b[1]:g}", _src(c, lin))
            feats.append({"type": "chamfer", "size": c, "z": b[1]})

    for r in rad:
        row("Edge radius", f"R{r['v']:g} {u}", (r["text"] + " on drawing", True))
        feats.append({"type": "radius", "value": r["v"]})

    # inner (bores from the top face)
    if inner:
        used_thread = False
        for a, b in zip(inner, inner[1:]):
            dz = a[1] - b[1]
            if abs(a[0] - b[0]) < 0.02 and dz > 0.02 * L and a[0] > 0:
                d = 2 * a[0]
                depth_top = L - b[1]
                th = next((t for t in th_infos if abs(t["minor"] - d) <= 0.08 * t["major"] or abs(t["major"] - d) <= 0.08 * t["major"]), None)
                if th:
                    used_thread = True
                    row("Internal thread", f"{th['spec']} (major Ø{th['major']:g}, minor Ø{th['minor']:g} {u}) to depth {depth_top:g} {u}",
                        (th["spec"] + " on drawing", True))
                    feats.append({"type": "thread", "spec": th["spec"], "major": th["major"], "minor": th["minor"], "depth": depth_top})
                else:
                    src = _src(d, dia + lin)
                    row("Bore / counterbore", f"Ø{d:g} {u}, from {L - a[1]:g} to {depth_top:g} {u} below the top face", src)
                    feats.append({"type": "bore", "diameter": d, "from_depth": L - a[1], "depth": depth_top})
        deepest = L - inner[-1][1]
        row("Deepest point of the hole (drill point)", f"{deepest:g} {u} below the top face", _src(deepest, lin))
        feats.append({"type": "hole_bottom", "depth": deepest})
        if th_infos and not used_thread:
            t = th_infos[0]
            row("Thread call-out", t["spec"], (t["spec"] + " on drawing", True))
    elif th_infos:
        for t in th_infos:
            row("Thread call-out (not visible in the section)", t["spec"], (t["spec"] + " on drawing", True))
    return feats, rows
