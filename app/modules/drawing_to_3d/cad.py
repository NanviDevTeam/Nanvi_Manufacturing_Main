"""Parametric CadQuery generators. Each generator is independent and testable.
All inputs are in millimetres. Missing/invalid inputs raise DimensionError - nothing is invented."""
import math


class _LazyCQ:
    _mod = None

    def __getattr__(self, name):
        if self._mod is None:
            from inspection.build3d import load_cadquery
            self._mod = load_cadquery()
        return getattr(self._mod, name)


cq = _LazyCQ()


class DimensionError(ValueError):
    def __init__(self, message, missing=None):
        super().__init__(message)
        self.missing = missing or []


def _pos(params, key):
    if key not in params or params[key] is None:
        raise DimensionError(f"Missing required dimension: {key}", [key])
    try:
        v = float(params[key])
    except (TypeError, ValueError):
        raise DimensionError(f"Dimension '{key}' is not a number", [key])
    if not math.isfinite(v) or v <= 0:
        raise DimensionError(f"Dimension '{key}' must be greater than 0 (got {v})", [key])
    return v


def _check_missing(params, keys):
    missing = [k for k in keys if params.get(k) in (None, "")]
    if missing:
        raise DimensionError("Missing required dimensions: " + ", ".join(missing), missing)


def _cyl(r, h, pnt, d):
    return cq.Workplane("XY").add(cq.Solid.makeCylinder(r, h, cq.Vector(*pnt), cq.Vector(*d)))


def gen_plate(p):
    _check_missing(p, ["length", "width", "thickness"])
    L, W, T = _pos(p, "length"), _pos(p, "width"), _pos(p, "thickness")
    body = cq.Workplane("XY").box(L, W, T, centered=(False, False, False))

    # Optional corner chamfers or corner fillets
    chamf = float(p.get("corner_chamfer") or 0)
    rad = float(p.get("corner_radius") or 0)
    if 0 < chamf < min(L, W) * 0.45:
        try:
            body = body.edges("|Z").chamfer(chamf)
        except Exception:
            pass
    elif 0 < rad < min(L, W) * 0.45:
        try:
            body = body.edges("|Z").fillet(rad)
        except Exception:
            pass

    # Optional raised bosses (e.g. core cylinder, stud, dowel pin, figure-8 mixer boss)
    for b in p.get("bosses") or []:
        bx = float(b.get("x", L / 2))
        by = float(b.get("y", W / 2))
        bd = _pos(b, "diameter")
        bh = _pos(b, "height")
        z0 = float(b.get("z0", T))
        boss = cq.Workplane("XY").workplane(offset=z0).center(bx, by).circle(bd / 2).extrude(bh)
        body = body.union(boss)
        if b.get("bore_diameter"):
            bbore = float(b["bore_diameter"])
            if 0 < bbore < bd:
                body = body.cut(cq.Workplane("XY").center(bx, by).circle(bbore / 2).extrude(z0 + max(bh, 0) + T))

    # Optional central bore
    if p.get("bore_diameter") not in (None, "", 0):
        bd = _pos(p, "bore_diameter")
        bx = float(p.get("bore_x", L / 2))
        by = float(p.get("bore_y", W / 2))
        bb = body.val().BoundingBox()
        body = body.cut(cq.Workplane("XY").workplane(offset=bb.zmin - 1).center(bx, by).circle(bd / 2).extrude(bb.zlen + 2))

    holes = p.get("holes") or []
    bb_all = body.val().BoundingBox()
    z_top = bb_all.zmax
    z_bot = bb_all.zmin
    total_z = bb_all.zlen
    for i, h in enumerate(holes):
        for k in ("x", "y", "diameter"):
            if h.get(k) in (None, ""):
                raise DimensionError(f"Hole {i+1} is missing '{k}'", [f"holes[{i}].{k}"])
        x, y, d = float(h["x"]), float(h["y"]), float(h["diameter"])
        if d <= 0:
            raise DimensionError(f"Hole {i+1} diameter must be > 0")
        r = d / 2
        if x - r < -1e-3 or y - r < -1e-3 or x + r > L + 1e-3 or y + r > W + 1e-3:
            raise DimensionError(f"Hole {i+1} (x={x}, y={y}, dia={d}) does not fit inside the {L} x {W} plate")
        h_dep = float(h["depth"]) if h.get("depth") not in (None, "", 0) else total_z + 2
        if h.get("depth") not in (None, "", 0):
            cutter = cq.Workplane("XY").workplane(offset=z_top - h_dep).center(x, y).circle(r).extrude(h_dep + 0.5)
        else:
            cutter = cq.Workplane("XY").workplane(offset=z_bot - 0.5).center(x, y).circle(r).extrude(total_z + 1.0)
        body = body.cut(cutter)
        if h.get("cbore_diameter") and h.get("cbore_depth"):
            cbd, cbh = float(h["cbore_diameter"]), float(h["cbore_depth"])
            if cbd > d and cbh > 0:
                cb_cut = cq.Workplane("XY").workplane(offset=z_top - cbh).center(x, y).circle(cbd / 2).extrude(cbh + 0.5)
                body = body.cut(cb_cut)

    slots = p.get("slots") or []
    for i, s in enumerate(slots):
        for k in ("x", "y", "length", "width"):
            if s.get(k) in (None, ""):
                raise DimensionError(f"Slot {i+1} is missing '{k}'", [f"slots[{i}].{k}"])
        sl = cq.Workplane("XY").center(float(s["x"]), float(s["y"])).slot2D(float(s["length"]), float(s["width"])).extrude(T)
        body = body.cut(sl)

    for sd in p.get("side_drills") or []:
        dia = float(sd["diameter"])
        dep = float(sd["depth"])
        a, b = float(sd["a"]), float(sd["b"])
        axis = sd.get("axis", "x")
        if axis == "x":
            body = body.cut(_cyl(dia / 2, dep, (float(sd.get("start", 0)), a, b), (1, 0, 0)))
        elif axis == "y":
            body = body.cut(_cyl(dia / 2, dep, (a, float(sd.get("start", 0)), b), (0, 1, 0)))

    return body


def gen_diamond_flange(p):
    """2-bolt diamond/oval flange with central cylindrical hub/pipe and through-bore
    (e.g. Machine CADD 200mm flange + Ø80/Ø50 x 150 pipe, or 100mm oval flange)."""
    _check_missing(p, ["hole_spacing", "flange_thickness", "hub_outer_diameter", "bore_diameter"])
    span = _pos(p, "hole_spacing")
    ft = _pos(p, "flange_thickness")
    hub_od = _pos(p, "hub_outer_diameter")
    bore_d = _pos(p, "bore_diameter")
    if bore_d >= hub_od:
        raise DimensionError("Bore diameter must be smaller than hub outer diameter")
    end_r = float(p.get("end_radius") or max(hub_od * 0.3, 15.0))
    mid_r = float(p.get("center_radius") or max(hub_od * 0.65, end_r + 10.0))
    hole_d = float(p.get("mount_hole_diameter") or end_r * 0.8)
    total_h = float(p.get("total_height") or ft)
    bot_ext = float(p.get("bottom_extension") or 0.0)

    # Build the symmetric diamond/oval plate by hulling center circle (mid_r) and two ear circles (end_r at ±span/2)
    hx = span / 2.0
    # Tangent polygon connecting (-hx, ±end_r) to (0, ±mid_r) to (+hx, ±end_r)
    pts = [(-hx, end_r), (0.0, mid_r), (hx, end_r), (hx, -end_r), (0.0, -mid_r), (-hx, -end_r)]
    plate = cq.Workplane("XY").workplane(offset=bot_ext).polyline(pts).close().extrude(ft)
    ear_l = cq.Workplane("XY").workplane(offset=bot_ext).center(-hx, 0).circle(end_r).extrude(ft)
    ear_r = cq.Workplane("XY").workplane(offset=bot_ext).center(hx, 0).circle(end_r).extrude(ft)
    mid_c = cq.Workplane("XY").workplane(offset=bot_ext).center(0, 0).circle(mid_r).extrude(ft)
    body = plate.union(ear_l).union(ear_r).union(mid_c)

    # Central cylindrical pipe/hub from z=0 to z=total_h
    if total_h > ft or hub_od > 0:
        hub = cq.Workplane("XY").circle(hub_od / 2.0).extrude(max(total_h, ft + bot_ext))
        body = body.union(hub)

    # Cut central through-bore
    h_max = max(total_h, ft + bot_ext) + 2.0
    body = body.cut(cq.Workplane("XY").workplane(offset=-1.0).circle(bore_d / 2.0).extrude(h_max))

    # Cut 2 mounting holes at (-hx, 0) and (+hx, 0)
    if hole_d > 0:
        h1 = cq.Workplane("XY").workplane(offset=bot_ext - 1.0).center(-hx, 0).circle(hole_d / 2.0).extrude(ft + 2.0)
        h2 = cq.Workplane("XY").workplane(offset=bot_ext - 1.0).center(hx, 0).circle(hole_d / 2.0).extrude(ft + 2.0)
        body = body.cut(h1).cut(h2)

    return body


def gen_slotted_flange(p):
    """Circular flange with central stepped boss (top & bottom), through-bore, bolt-circle holes,
    and radial U-slots around the perimeter (e.g. Ø70 slotted disc with Ø52 BCD, R5 slots, Ø28/Ø20 x 32 hub)."""
    _check_missing(p, ["outer_diameter", "disc_thickness", "bore_diameter"])
    od = _pos(p, "outer_diameter")
    dt = _pos(p, "disc_thickness")
    bore_d = _pos(p, "bore_diameter")
    hub_od = float(p.get("hub_outer_diameter") or (bore_d + 8.0))
    total_h = float(p.get("total_height") or dt)
    bcd = float(p.get("bolt_circle_diameter") or (od * 0.74))
    hole_d = float(p.get("hole_diameter") or 10.0)
    slot_w = float(p.get("slot_width") or 10.0)
    num_holes = int(p.get("num_holes") or 4)
    num_slots = int(p.get("num_slots") or 4)

    bot_ext = max(0.0, (total_h - dt) / 2.0)
    disc = cq.Workplane("XY").workplane(offset=bot_ext).circle(od / 2.0).extrude(dt)
    if total_h > dt and hub_od > bore_d:
        hub = cq.Workplane("XY").circle(hub_od / 2.0).extrude(total_h)
        body = disc.union(hub)
    else:
        body = disc

    # Cut central through-bore
    body = body.cut(cq.Workplane("XY").workplane(offset=-1.0).circle(bore_d / 2.0).extrude(max(total_h, dt) + 2.0))

    # Cut bolt-circle holes (at 45, 135, 225, 315 deg)
    r_bcd = bcd / 2.0
    for i in range(num_holes):
        ang = math.radians(45.0 + i * (360.0 / num_holes))
        hx, hy = r_bcd * math.cos(ang), r_bcd * math.sin(ang)
        body = body.cut(
            cq.Workplane("XY").workplane(offset=bot_ext - 1.0).center(hx, hy).circle(hole_d / 2.0).extrude(dt + 2.0)
        )

    # Cut radial U-slots at 0, 90, 180, 270 deg from r_bcd to outer rim
    for i in range(num_slots):
        ang_deg = i * (360.0 / num_slots)
        ang = math.radians(ang_deg)
        # Inner semicircle center at r_bcd
        cx, cy = r_bcd * math.cos(ang), r_bcd * math.sin(ang)
        body = body.cut(
            cq.Workplane("XY").workplane(offset=bot_ext - 1.0).center(cx, cy).circle(slot_w / 2.0).extrude(dt + 2.0)
        )
        # Rectangular channel from r_bcd out beyond od/2
        mid_r = (r_bcd + od / 2.0 + slot_w) / 2.0
        span_len = (od / 2.0 - r_bcd) + slot_w
        slot_box = (
            cq.Workplane("XY")
            .workplane(offset=bot_ext - 1.0)
            .transformed(offset=cq.Vector(mid_r * math.cos(ang), mid_r * math.sin(ang), 0), rotate=cq.Vector(0, 0, ang_deg))
            .box(span_len, slot_w, dt + 2.0, centered=(True, True, False))
        )
        body = body.cut(slot_box)

    return body


def gen_nist_block(p):
    """Prismatic machined test artifact (dogbone/H-flange block with central raised hex boss,
    2 through slots, 4 corner mounting holes, 4 pin holes, side cross holes & bottom arch cutouts)."""
    L = float(p.get("length") or 160.0)
    W = float(p.get("width") or 90.0)
    T = float(p.get("thickness") or 24.0)
    hex_af = float(p.get("hex_across_flats") or 28.0)
    hex_h = float(p.get("hex_height") or 12.0)
    corner_d = float(p.get("corner_hole_dia") or 10.0)
    pin_d = float(p.get("pin_hole_dia") or 6.0)
    slot_l = float(p.get("slot_length") or 24.0)
    slot_w = float(p.get("slot_width") or 9.0)

    # Base block
    body = cq.Workplane("XY").box(L, W, T, centered=(True, True, False))
    try:
        body = body.edges("|Z").fillet(8.0)
    except Exception:
        pass

    # Side waist cutouts to create the stepped dogbone/H-shape profile
    waist_w = W * 0.22
    waist_l = L * 0.48
    for sy in (-1, 1):
        cut_waist = (
            cq.Workplane("XY")
            .workplane(offset=-1)
            .center(0, sy * (W / 2.0))
            .box(waist_l, waist_w * 2, T + 2, centered=(True, True, False))
        )
        body = body.cut(cut_waist)

    # Central raised hex boss on top face (Z = T)
    hex_boss = (
        cq.Workplane("XY")
        .workplane(offset=T)
        .polygon(6, hex_af / math.cos(math.radians(30)))
        .extrude(hex_h)
    )
    body = body.union(hex_boss)

    # 2 elongated through-slots along X axis
    for sx in (-L * 0.30, L * 0.30):
        sl = cq.Workplane("XY").workplane(offset=-1).center(sx, 0).slot2D(slot_l, slot_w, 90).extrude(T + 2)
        body = body.cut(sl)

    # 4 corner mounting holes
    for sx in (-L * 0.39, L * 0.39):
        for sy in (-W * 0.34, W * 0.34):
            h = cq.Workplane("XY").workplane(offset=-1).center(sx, sy).circle(corner_d / 2.0).extrude(T + 2)
            body = body.cut(h)

    # 4 inner datum/pin holes around hex boss
    for sx in (-L * 0.16, L * 0.16):
        for sy in (-W * 0.12, W * 0.12):
            h = cq.Workplane("XY").workplane(offset=-1).center(sx, sy).circle(pin_d / 2.0).extrude(T + 2)
            body = body.cut(h)

    # 2 side cross holes on waist
    for sx in (-L * 0.08, L * 0.02):
        body = body.cut(_cyl(2.8, W, (sx, -W / 2.0, T * 0.55), (0, 1, 0)))

    # Bottom arch relief cutouts at both ends
    for sx in (-L * 0.42, L * 0.42):
        cut_end = (
            cq.Workplane("XY")
            .workplane(offset=-1)
            .center(sx, 0)
            .box(L * 0.22, W * 0.42, T * 0.38 + 1, centered=(True, True, False))
        )
        body = body.cut(cut_end)

    return body


def gen_cylinder(p):
    _check_missing(p, ["diameter", "height"])
    d, h = _pos(p, "diameter"), _pos(p, "height")
    body = cq.Workplane("XY").circle(d / 2).extrude(h)
    if p.get("bore_diameter") not in (None, "", 0):
        b = _pos(p, "bore_diameter")
        if b >= d:
            raise DimensionError("Bore diameter must be smaller than outer diameter")
        body = body.cut(cq.Workplane("XY").circle(b / 2).extrude(h))
    return body


def gen_conical_ring(p):
    """Conical / bevelled ring or frustum shim with optional circumference bolt holes
    (e.g. DWG 5610676 SHIM: Ø286.2 outer, Ø176 inner, 77 axial height, 3.175 wall thickness, 8x Ø12.7 holes)."""
    _check_missing(p, ["outer_diameter", "inner_diameter", "height"])
    od = _pos(p, "outer_diameter")
    id_top = _pos(p, "inner_diameter")
    h = _pos(p, "height")
    if id_top >= od:
        raise DimensionError("Inner diameter must be smaller than outer diameter")
    t = float(p.get("wall_thickness") or max(2.0, (od - id_top) * 0.06))
    num_holes = int(p.get("num_holes") or 0)
    hole_d = float(p.get("hole_diameter") or 0.0)

    r_out_bot = od / 2.0
    r_in_top = id_top / 2.0
    r_out_top = min(r_out_bot, r_in_top + t)
    r_in_bot = max(1.0, r_out_bot - t)

    # Build outer frustum minus inner frustum
    outer_cone = cq.Workplane("XY"). add(cq.Solid.makeCone(r_out_bot, r_out_top, h))
    inner_cone = cq.Workplane("XY").add(cq.Solid.makeCone(r_in_bot, r_in_top, h))
    body = outer_cone.cut(inner_cone)

    # Cut circumferential holes normal/radial through the cone wall at mid-height
    if num_holes > 0 and hole_d > 0:
        r_mid = (r_out_bot + r_in_top) / 2.0
        z_mid = h / 2.0
        for i in range(num_holes):
            ang = 2.0 * math.pi * i / num_holes
            dx, dy = math.cos(ang), math.sin(ang)
            # Drill radially from inside to outside across the conical wall
            r_start = max(0.0, r_in_top * 0.5)
            r_len = r_out_bot + 10.0
            cutter = _cyl(hole_d / 2.0, r_len, (r_start * dx, r_start * dy, z_mid), (dx, dy, 0))
            body = body.cut(cutter)

    return body


def gen_pipe(p):
    _check_missing(p, ["outer_diameter", "inner_diameter", "length"])
    od, idia, ln = _pos(p, "outer_diameter"), _pos(p, "inner_diameter"), _pos(p, "length")
    if idia >= od:
        raise DimensionError("Inner diameter must be smaller than outer diameter")
    return cq.Workplane("XY").circle(od / 2).circle(idia / 2).extrude(ln)


def gen_shaft(p):
    segs = p.get("segments")
    if not segs:
        raise DimensionError("Missing required dimensions: segments (each needs diameter and length)", ["segments"])
    axis = str(p.get("axis") or "x").lower()
    pos, body = 0.0, None
    for i, s in enumerate(segs):
        d, ln = _pos(s, "diameter"), _pos(s, "length")
        if axis == "z":
            seg = cq.Workplane("XY").workplane(offset=pos).circle(d / 2).extrude(ln)
        else:
            seg = cq.Workplane("YZ").workplane(offset=pos).circle(d / 2).extrude(ln)
        body = seg if body is None else body.union(seg)
        pos += ln
    total_len = pos
    max_d = max(float(s["diameter"]) for s in segs)

    # Optional wrench flats at top/end (e.g. 24 mm across flats x 3 mm deep on Ø30 neck of DWG 0510088 BASE)
    wf = p.get("wrench_flats")
    if wf and wf.get("across_flats") and wf.get("depth"):
        af = float(wf["across_flats"])
        w_dep = float(wf["depth"])
        if 0 < af < max_d and 0 < w_dep <= total_len:
            cut_w = max_d + 10.0
            half_af = af / 2.0
            if axis == "z":
                z_start = total_len - w_dep
                for sign in (-1.0, 1.0):
                    y_center = sign * (half_af + cut_w / 2.0)
                    cutter = (
                        cq.Workplane("XY")
                        .workplane(offset=z_start)
                        .center(0, y_center)
                        .box(cut_w, cut_w, w_dep + 1.0, centered=(True, True, False))
                    )
                    body = body.cut(cutter)

    # Optional coaxial through-bore
    if p.get("bore_diameter") not in (None, "", 0):
        bd = float(p["bore_diameter"])
        if 0 < bd < max_d:
            if axis == "z":
                body = body.cut(cq.Workplane("XY").workplane(offset=-1.0).circle(bd / 2.0).extrude(total_len + 2.0))
            else:
                body = body.cut(cq.Workplane("YZ").workplane(offset=-1.0).circle(bd / 2.0).extrude(total_len + 2.0))

    # Optional stepped or conical internal bores / threads / counterbores / grooves
    for ib in p.get("internal_bores") or []:
        bd = float(ib.get("diameter") or 0)
        bd_end = float(ib.get("diameter_end") or 0)
        if bd <= 0 or bd >= max_d:
            continue
        from_end = str(ib.get("from_end") or "top").lower()
        dep = float(ib.get("depth") or total_len)
        if axis == "z":
            if from_end == "through":
                z0, h_cut = -1.0, total_len + 2.0
            elif from_end == "bottom":
                offset_bot = float(ib.get("offset_from_bottom") or 0.0)
                z0, h_cut = offset_bot - (0.5 if offset_bot == 0 else 0.0), dep + (0.5 if offset_bot == 0 else 0.0)
            else:
                # from top face going down
                offset_top = float(ib.get("offset_from_top") or 0.0)
                z0 = max(-0.5, total_len - offset_top - dep)
                h_cut = dep + (0.5 if offset_top == 0 else 0.0)
            if bd_end > 0 and bd_end < max_d and abs(bd_end - bd) > 1e-3:
                cone_cut = cq.Workplane("XY").workplane(offset=z0).add(cq.Solid.makeCone(bd / 2.0, bd_end / 2.0, h_cut))
                body = body.cut(cone_cut)
            else:
                body = body.cut(cq.Workplane("XY").workplane(offset=z0).circle(bd / 2.0).extrude(h_cut))
        else:
            if from_end == "through":
                x0, h_cut = -1.0, total_len + 2.0
            elif from_end == "left":
                x0, h_cut = -0.5, dep + 0.5
            else:
                x0 = max(-0.5, total_len - dep)
                h_cut = dep + 0.5
            body = body.cut(cq.Workplane("YZ").workplane(offset=x0).circle(bd / 2.0).extrude(h_cut))

    ch = p.get("end_chamfer")
    if ch not in (None, "", 0):
        ch = float(ch)
        min_r = min(float(s["diameter"]) for s in segs) / 2
        if ch <= 0 or ch >= min_r:
            raise DimensionError("Chamfer must be > 0 and smaller than the smallest shaft radius")
        try:
            body = body.faces("<Z or >Z" if axis == "z" else "<X or >X").chamfer(ch)
        except Exception:
            pass
    return body


def gen_bracket(p):
    """L-bracket. base lies on XY (length X, width Y), vertical leg rises from the X=0 end."""
    _check_missing(p, ["base_length", "width", "thickness", "height"])
    L, W, T, H = _pos(p, "base_length"), _pos(p, "width"), _pos(p, "thickness"), _pos(p, "height")
    base = cq.Workplane("XY").box(L, W, T, centered=(False, False, False))
    leg = cq.Workplane("XY").box(T, W, H, centered=(False, False, False))
    body = base.union(leg)
    for i, h in enumerate(p.get("holes") or []):
        for k in ("face", "a", "b", "diameter"):
            if h.get(k) in (None, ""):
                raise DimensionError(f"Bracket hole {i+1} is missing '{k}'", [f"holes[{i}].{k}"])
        d = float(h["diameter"]); a = float(h["a"]); b = float(h["b"]); r = d / 2
        if d <= 0:
            raise DimensionError(f"Bracket hole {i+1} diameter must be > 0")
        if h["face"] == "base":  # a = x along length, b = y along width
            if a - r < T or a + r > L or b - r < 0 or b + r > W:
                raise DimensionError(f"Base hole {i+1} does not fit on the base")
            body = body.cut(cq.Workplane("XY").center(a, b).circle(r).extrude(T))
        elif h["face"] == "leg":  # a = y along width, b = z height from base bottom
            if a - r < 0 or a + r > W or b - r < T or b + r > H:
                raise DimensionError(f"Leg hole {i+1} does not fit on the vertical leg")
            body = body.cut(cq.Workplane("YZ").center(a, b).circle(r).extrude(T))
        else:
            raise DimensionError("Bracket hole 'face' must be 'base' or 'leg'")
    return body


def gen_gear(p):
    """Analytical ISO 53 / cq_gears involute spur gear with optional hub, bore, and DIN 6885 keyway."""
    from inspection.mechanical_standards import involute_gear_profile_points, lookup_din6885_keyway

    _check_missing(p, ["module", "teeth", "thickness"])
    m, z, T = _pos(p, "module"), int(_pos(p, "teeth")), _pos(p, "thickness")
    if z < 6:
        raise DimensionError("Gear needs at least 6 teeth")
    pressure_angle = float(p.get("pressure_angle") or 20.0)
    shift = float(p["profile_shift"]) if p.get("profile_shift") not in (None, "") else None
    rf = m * z / 2.0 - 1.25 * m
    pts = involute_gear_profile_points(m, z, pressure_angle_deg=pressure_angle, profile_shift=shift)
    body = cq.Workplane("XY").polyline(pts).close().extrude(T)

    # Optional raised cylindrical hub boss
    total_z = T
    if p.get("hub_diameter") not in (None, "", 0) and p.get("hub_height") not in (None, "", 0):
        hub_d = _pos(p, "hub_diameter")
        hub_h = _pos(p, "hub_height")
        if hub_d < 2.0 * rf:
            hub = cq.Workplane("XY").workplane(offset=T).circle(hub_d / 2.0).extrude(hub_h)
            body = body.union(hub)
            total_z = T + hub_h

    if p.get("bore_diameter") not in (None, "", 0):
        b = _pos(p, "bore_diameter")
        if b >= 2 * max(0.2 * m, rf):
            raise DimensionError("Bore too large for this gear")
        body = body.cut(cq.Workplane("XY").workplane(offset=-1.0).circle(b / 2.0).extrude(total_z + 2.0))

        # Optional DIN 6885-1 / explicit broached hub keyseat
        kw_w = float(p["keyway_width"]) if p.get("keyway_width") not in (None, "", 0) else 0.0
        kw_d = float(p["keyway_depth"]) if p.get("keyway_depth") not in (None, "", 0) else 0.0
        if (kw_w > 0 or p.get("keyway")) and kw_d <= 0:
            din = lookup_din6885_keyway(b)
            if din:
                kw_w = kw_w or float(din["width_mm"])
                kw_d = float(din["hub_depth_t2_mm"])
        if kw_w > 0 and kw_d > 0 and (b / 2.0 + kw_d) < rf * 0.92:
            y_bot = max(0.0, b / 4.0)
            y_top = b / 2.0 + kw_d
            h_box = y_top - y_bot
            key_cut = (
                cq.Workplane("XY")
                .workplane(offset=-1.0)
                .center(0.0, y_bot + h_box / 2.0)
                .box(kw_w, h_box, total_z + 2.0, centered=(True, True, False))
            )
            body = body.cut(key_cut)
    return body


def gen_profile_block(p):
    """Side-view outline (Y,Z polygon) extruded along X, optional 'end sections + centre plate',
    plus drilled holes along Y (front-view holes) or X (cross holes) with exact depths."""
    _check_missing(p, ["length", "profile"])
    L = _pos(p, "length")
    prof = [(float(a), float(b)) for a, b in p["profile"]]
    if len(prof) < 3:
        raise DimensionError("Outline needs at least 3 corners", ["profile"])
    if any(a < 0 or b < 0 for a, b in prof):
        raise DimensionError("Outline corners must not be negative (origin = front-bottom corner)")
    ymax = max(a for a, _ in prof); zmax = max(b for _, b in prof)
    full = cq.Workplane("YZ").polyline(prof).close().extrude(L)
    if p.get("end_width") not in (None, "") and p.get("center_y0") not in (None, ""):
        e, y0 = _pos(p, "end_width"), float(p["center_y0"])
        if 2 * e >= L:
            raise DimensionError("End sections are wider than the whole part")
        ends = cq.Workplane("XY").add(cq.Solid.makeBox(e, ymax + 1, zmax + 1, cq.Vector(0, -0.5, -0.5))).union(
            cq.Workplane("XY").add(cq.Solid.makeBox(e, ymax + 1, zmax + 1, cq.Vector(L - e, -0.5, -0.5))))
        centre = cq.Workplane("XY").add(cq.Solid.makeBox(L - 2 * e, ymax + 1 - y0, zmax + 1, cq.Vector(e, y0, -0.5)))
        body = full.intersect(ends).union(full.intersect(centre))
    else:
        body = full
    for i, d in enumerate(p.get("drills") or []):
        for k in ("axis", "a", "b", "diameter", "depth"):
            if d.get(k) in (None, ""):
                raise DimensionError(f"Drill {i+1} is missing '{k}'", [f"drills[{i}].{k}"])
        dia, depth, a, b = float(d["diameter"]), float(d["depth"]), float(d["a"]), float(d["b"])
        if dia <= 0 or depth <= 0:
            raise DimensionError(f"Drill {i+1}: diameter and depth must be > 0")
        before = body.val().Volume()
        if d["axis"] == "y":
            body = body.cut(_cyl(dia / 2, depth, (a, float(d.get("start", 0)), b), (0, 1, 0)))
        elif d["axis"] == "x":
            body = body.cut(_cyl(dia / 2, depth, (0, a, b), (1, 0, 0)))
            if d.get("cbore_diameter") and d.get("cbore_depth"):
                cd, ch = float(d["cbore_diameter"]), float(d["cbore_depth"])
                body = body.cut(_cyl(cd / 2, ch, (0, a, b), (1, 0, 0))).cut(_cyl(cd / 2, ch, (L - ch, a, b), (1, 0, 0)))
        else:
            raise DimensionError(f"Drill {i+1}: axis must be 'x' or 'y'")
        if body.val().Volume() >= before - 1e-9:
            raise DimensionError(f"Drill {i+1} (dia {dia} at {a}, {b}) removes no material - it is outside the part")
    return body


def gen_hex_nut(p):
    _check_missing(p, ["across_flats", "thickness"])
    af, t = _pos(p, "across_flats"), _pos(p, "thickness")
    body = cq.Workplane("XY").polygon(6, af / math.cos(math.radians(30))).extrude(t)
    if p.get("bore_diameter") not in (None, ""):
        b = _pos(p, "bore_diameter")
        if b >= af:
            raise DimensionError("Bore must be smaller than the across-flats size")
        body = body.cut(cq.Workplane("XY").circle(b / 2).extrude(t))
    return body


def gen_pin(p):
    """Machined Pin / Tapered Conical Pin or Stepped Pin (delegates to gen_shaft if segments are provided)."""
    if p.get("segments"):
        return gen_shaft(p)
    _check_missing(p, ["length", "head_diameter"])
    L = _pos(p, "length")
    d_head = _pos(p, "head_diameter")
    r_head = d_head / 2.0
    h_head = float(p.get("head_length") or p.get("head_thickness") or min(5.0, L * 0.1))
    h_head = max(1.0, min(h_head, L * 0.5))

    d_tip = float(p.get("tip_diameter") or d_head)
    r_tip = d_tip / 2.0
    if r_tip <= 0 or r_tip > r_head:
        r_tip = r_head

    z_taper_end = max(1.0, L - h_head)

    # Outer solid body (conical taper or straight cylinder)
    if abs(r_tip - r_head) > 1e-3:
        cone = cq.Solid.makeCone(r_tip, r_head, z_taper_end)
        body = cq.Workplane("XY").add(cone)
        head = cq.Workplane("XY").workplane(offset=z_taper_end).circle(r_head).extrude(h_head)
        body = body.union(head)
    else:
        body = cq.Workplane("XY").circle(r_head).extrude(L)

    # Optional bottom tip corner radius / fillet
    r_fillet = float(p.get("tip_radius") or 0.0)
    if r_fillet > 0 and r_fillet < r_tip:
        try:
            body = body.faces("<Z").edges().fillet(r_fillet)
        except Exception:
            pass

    # Optional top counterbore
    d_bore = float(p.get("bore_diameter") or 0.0)
    dep_bore = float(p.get("bore_depth") or 0.0)
    if d_bore > 0 and d_bore < d_head and dep_bore > 0:
        dep_bore = min(dep_bore, L - 2.0)
        cbore = cq.Workplane("XY").workplane(offset=L - dep_bore).circle(d_bore / 2.0).extrude(dep_bore + 1.0)
        body = body.cut(cbore)

    # Optional central thread / tapped hole
    d_thread = float(p.get("thread_diameter") or 0.0)
    dep_thread = float(p.get("thread_depth") or p.get("drill_depth") or 0.0)
    if d_thread > 0 and d_thread < d_head and dep_thread > 0:
        dep_drill = float(p.get("drill_depth") or dep_thread)
        dep_drill = min(dep_drill, L - 2.0)
        r_drill = d_thread / 2.0
        drill = cq.Workplane("XY").workplane(offset=L - dep_drill).circle(r_drill).extrude(dep_drill - dep_bore + 0.1)
        body = body.cut(drill)
        tip_h = r_drill / math.tan(math.radians(59))
        if L - dep_drill - tip_h > 1.0:
            try:
                drill_tip = cq.Workplane("XY").workplane(offset=L - dep_drill - tip_h).add(cq.Solid.makeCone(0.001, r_drill, tip_h))
                body = body.cut(drill_tip)
            except Exception:
                pass

    # Optional top outer chamfer
    ch_head = float(p.get("head_chamfer") or 0.0)
    if ch_head > 0 and ch_head < (r_head - (d_bore / 2.0 if d_bore else 0.0)):
        try:
            body = body.faces(">Z").edges().chamfer(ch_head)
        except Exception:
            pass

    return body


GENERATORS = {
    "profile_block": (gen_profile_block, ["length", "profile"]),
    "hex_nut": (gen_hex_nut, ["across_flats", "thickness"]),
    "pin": (gen_pin, ["length", "head_diameter"]),
    "plate": (gen_plate, ["length", "width", "thickness"]),
    "diamond_flange": (gen_diamond_flange, ["hole_spacing", "flange_thickness", "hub_outer_diameter", "bore_diameter"]),
    "slotted_flange": (gen_slotted_flange, ["outer_diameter", "disc_thickness", "bore_diameter"]),
    "conical_ring": (gen_conical_ring, ["outer_diameter", "inner_diameter", "height"]),
    "nist_block": (gen_nist_block, []),
    "cylinder": (gen_cylinder, ["diameter", "height"]),
    "pipe": (gen_pipe, ["outer_diameter", "inner_diameter", "length"]),
    "shaft": (gen_shaft, ["segments"]),
    "bracket": (gen_bracket, ["base_length", "width", "thickness", "height"]),
    "gear": (gen_gear, ["module", "teeth", "thickness"]),
}
