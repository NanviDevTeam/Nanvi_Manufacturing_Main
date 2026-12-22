"""Synthetic drawings for tests and demos (vector PDF and DXF).

These are deliberately simple M1 fixtures (a bush: front view + end view + title
block). The CadQuery-generated ground-truth drawings required for M3/M5 come later.
"""

from __future__ import annotations

from pathlib import Path

import ezdxf
import pymupdf as fitz

MM = 72.0 / 25.4  # PDF points per mm
# ezdxf's "EZDXF" style is metres-based (dimlfac 100, 0.25 text); force plain mm
DIM_MM = {"dimlfac": 1.0, "dimtxt": 3.5, "dimasz": 2.5, "dimexe": 1.25, "dimexo": 0.6, "dimgap": 0.6}


def _p(x: float, y: float) -> fitz.Point:
    return fitz.Point(x * MM, y * MM)


def make_sample_pdf(
    path: str | Path, *, projection: str = "THIRD ANGLE PROJECTION", units_line: str = "DIMENSIONS ARE IN MILLIMETERS"
) -> Path:
    """A3 landscape bush drawing with a filled-in title block."""
    path = Path(path)
    doc = fitz.open()
    page = doc.new_page(width=420 * MM, height=297 * MM)
    sh = page.new_shape()
    # Border and title block frame
    sh.draw_rect(fitz.Rect(_p(10, 10), _p(410, 287)))
    sh.draw_rect(fitz.Rect(_p(250, 237), _p(410, 287)))
    for y in (247, 257, 267, 277):
        sh.draw_line(_p(250, y), _p(410, y))
    sh.draw_line(_p(330, 237), _p(330, 287))
    sh.finish(color=(0, 0, 0), width=0.5)

    # Front view of a bush: outer Ø40 × 30 long, bore Ø20 (hidden lines dashed)
    sh.draw_rect(fitz.Rect(_p(80, 100), _p(110, 140)))
    sh.finish(color=(0, 0, 0), width=0.7)
    sh.draw_line(_p(80, 110), _p(110, 110))
    sh.draw_line(_p(80, 130), _p(110, 130))
    sh.finish(color=(0, 0, 0), width=0.35, dashes="[2 1] 0")
    # End view: two circles
    sh.draw_circle(_p(180, 120), 20 * MM)
    sh.draw_circle(_p(180, 120), 10 * MM)
    sh.finish(color=(0, 0, 0), width=0.7)
    # A dimension line with an arrow-ish tick
    sh.draw_line(_p(80, 150), _p(110, 150))
    sh.finish(color=(0, 0, 0), width=0.25)
    sh.commit()

    def text(x, y, s, size=3.5, rotate=0):
        page.insert_text(_p(x, y), s, fontsize=size * MM, fontname="helv", rotate=rotate)

    text(90, 155, "30")
    text(60, 125, "Ø40", rotate=90)
    text(187, 105, "Ø20.00")
    text(200, 112, "20.02", size=2.5)
    text(200, 115, "20.00", size=2.5)
    text(30, 255, "UNLESS OTHERWISE SPECIFIED:", size=2.5)
    text(30, 260, units_line, size=2.5)
    text(30, 265, "TOLERANCES: X.X ±0.1   X.XX ±0.05", size=2.5)
    text(30, 270, "ANGULAR ±0.5°", size=2.5)
    text(30, 275, projection, size=2.5)
    text(30, 282, "CONFIDENTIAL - PROPERTY OF ACME", size=2.5)
    # Title block: label in left cell, value in right cell
    text(252, 244, "TITLE:", size=3)
    text(332, 244, "GUIDE BUSH", size=3)
    text(252, 254, "DWG NO.", size=3)
    text(332, 254, "DT3-0042", size=3)
    text(252, 264, "REV", size=3)
    text(332, 264, "B", size=3)
    text(252, 274, "MATERIAL: STEEL C45", size=3)
    text(332, 274, "SCALE 1:2", size=3)
    text(252, 284, "MASS: 0.190 kg", size=3)
    text(332, 284, "SHEET 1 OF 1", size=3)
    doc.save(path)
    doc.close()
    return path


def make_sample_dxf(path: str | Path, insunits: int = 4) -> Path:
    path = Path(path)
    doc = ezdxf.new("R2018", setup=True)
    doc.header["$INSUNITS"] = insunits
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (30, 0), (30, 40), (0, 40)], close=True)
    msp.add_line((0, 10), (30, 10), dxfattribs={"linetype": "DASHED"})
    msp.add_circle((80, 20), 20)
    msp.add_arc((80, 20), 10, 0, 180)
    msp.add_text("TITLE: DXF BUSH", height=3.5).set_placement((0, -20))
    msp.add_text("SCALE 1:1", height=3.5).set_placement((0, -26))
    msp.add_text("DIMENSIONS IN MM", height=2.5).set_placement((0, -32))
    dim = msp.add_linear_dim(base=(0, 50), p1=(0, 40), p2=(30, 40), dimstyle="EZDXF", override=DIM_MM)
    dim.render()
    dim2 = msp.add_linear_dim(base=(-10, 0), p1=(0, 0), p2=(0, 40), angle=90, text="40 ±0.1", dimstyle="EZDXF", override=DIM_MM)
    dim2.render()
    doc.saveas(path)
    return path


# --------------------------------------------------------------------------- section drawing
# Flanged bush, drawn as a full section at 1:1 (axis horizontal), with stacked limits,
# a Ø±tolerance, a chamfer callout and a radius callout. Ground truth half profile (z, r):
SECTION_TRUTH = {
    "od_flange": 50.0,  # Ø50 ±0.1  -> r 25
    "od_body": 40.0,  # 40.1 / 39.9 -> r 20
    "bore": 20.0,  # Ø20 ±0.05 -> r 10
    "length": 30.0,  # 30.2 / 29.8
    "flange": 6.0,  # 6
    "chamfer": 0.5,  # 2X 0.5 X 45°  (flange OD corner, body end corner)
    "fillet": 1.0,  # R1 at the flange / body inner corner
}


def make_section_pdf(path: str | Path, distort: float = 1.0) -> Path:
    """Synthetic dimensioned section drawing (A4 landscape, 1:1, third angle).

    ``distort`` draws the geometry slightly off scale (as real drawings sometimes are):
    the dimensions, not the drawn lines, must then decide the model.
    """
    import math

    doc = fitz.open()
    page = doc.new_page(width=297 * MM, height=210 * MM)
    cx, ay = 170.0, 100.0  # section view: z = 0 at x = cx, axis at y = ay
    ex = 80.0  # end view centre x
    T = SECTION_TRUTH
    zl, zr = -T["length"] / 2, T["length"] / 2
    zf = zl + T["flange"]
    rF, rB, rb, c, f = T["od_flange"] / 2, T["od_body"] / 2, T["bore"] / 2, T["chamfer"], T["fillet"]

    def P(z, r, sign=1):
        return _p(cx + z * distort, ay - sign * r * distort)

    # ---- outlines (0.5 mm)
    heavy = page.new_shape()
    for sg in (1, -1):
        # material loop of this half: flange OD with chamfer at z=zl, body OD, chamfer at zr
        pts = [(zl, rb), (zl, rF - c), (zl + c, rF), (zf, rF), (zf, rB + f)]
        heavy.draw_polyline([P(z, r, sg) for z, r in pts])
        # fillet arc (zf, rB+f) -> (zf+f, rB), centre (zf+f, rB+f)
        arc = [(zf + f - f * math.cos(t), rB + f - f * math.sin(t)) for t in [k * (math.pi / 2) / 16 for k in range(17)]]
        heavy.draw_polyline([P(z, r, sg) for z, r in arc])
        heavy.draw_polyline([P(z, r, sg) for z, r in [(zf + f, rB), (zr - c, rB), (zr, rB - c), (zr, rb)]])
        heavy.draw_line(P(zl, rb, sg), P(zr, rb, sg))
    # bore seen through the section: end-face edges run across the axis
    heavy.draw_line(P(zl, rb), P(zl, -rb))
    heavy.draw_line(P(zr, rb), P(zr, -rb))
    # end view (looking from the flange side): flange OD, chamfer edge, bore
    for r in (rF, rF - c, rb):
        heavy.draw_circle(_p(ex, ay), r * MM)
    heavy.finish(width=0.5 * MM, color=(0, 0, 0), closePath=False)
    heavy.commit()

    # ---- thin lines: centre lines, dimension / extension lines, leaders, frame, title block
    thin = page.new_shape()

    def line(x0, y0, x1, y1):
        thin.draw_line(_p(x0, y0), _p(x1, y1))

    def arrow(x, y, dx, dy, size=2.0):
        n = math.hypot(dx, dy)
        ux, uy = dx / n, dy / n
        bx, by = x - ux * size, y - uy * size
        w = size * 0.3
        thin.draw_polyline([_p(x, y), _p(bx - uy * w, by + ux * w), _p(bx + uy * w, by - ux * w), _p(x, y)])

    def dim_h(x0, x1, y, y_from0, y_from1):
        line(x0, y_from0 - 1, x0, y - 2)
        line(x1, y_from1 - 1, x1, y - 2)
        line(x0, y, x1, y)
        arrow(x0, y, -1, 0)
        arrow(x1, y, 1, 0)

    def dim_v(x, y0, y1, x_from):
        for yy in (y0, y1):
            line(x_from + (1 if x > x_from else -1), yy, x + (2 if x > x_from else -2), yy)
        line(x, y0, x, y1)
        arrow(x, y0, 0, -1)
        arrow(x, y1, 0, 1)

    line(cx - 22, ay, cx + 22, ay)  # axis
    line(ex - 30, ay, ex + 30, ay)
    line(ex, ay - 30, ex, ay + 30)
    dim_h(cx + zl, cx + zr, 62, ay - rF, ay - rB)  # overall length
    dim_h(cx + zl, cx + zf, 69, ay - rF, ay - rF)  # flange thickness
    dim_v(cx - 26, ay - rF, ay + rF, cx + zl)  # Ø50
    dim_v(cx + 26, ay - rB, ay + rB, cx + zr)  # Ø40
    dim_v(cx + 44, ay - rb, ay + rb, cx + zr)  # Ø20
    line(cx + zl + 0.2, ay - rF + 0.2, cx - 33, 69.5)  # chamfer leader
    arrow(cx + zl + 0.2, ay - rF + 0.2, 1, 1)
    line(cx - 33, 69.5, cx - 36, 69.5)
    line(cx + zf + 0.3, ay + rB + 0.7, cx - 12, ay + 37)  # fillet leader
    line(cx - 12, ay + 37, cx - 16, ay + 37)
    thin.draw_rect(fitz.Rect(10 * MM, 10 * MM, 287 * MM, 200 * MM))
    tb = (192.0, 168.0, 287.0, 200.0)
    thin.draw_rect(fitz.Rect(tb[0] * MM, tb[1] * MM, tb[2] * MM, tb[3] * MM))
    for y in (176.0, 184.0, 192.0):
        line(tb[0], y, tb[2], y)
    line(230.0, tb[1], 230.0, tb[3])
    thin.finish(width=0.18 * MM, color=(0, 0, 0), closePath=False)
    thin.commit()

    def text(x, y, s, size=3.5):
        page.insert_text(_p(x, y), s, fontsize=size * MM, fontname="helv")

    text(cx - 46, ay + 1.2, "Ø50±0.1")
    text(cx + 28, ay - 1, "Ø40.1")
    text(cx + 28, ay + 2.5, "39.9")
    text(cx + 46, ay + 1.2, "Ø20±0.05")
    text(cx - 4, 57, "30.2")
    text(cx - 4, 60.5, "29.8")
    text(cx + zl + 2, 67.5, "6")
    text(cx - 58, 70.5, "2X 0.5 X 45°")
    text(cx - 21, ay + 38, "R1")
    text(cx - 12, ay + 47, "SECT A-A", 5)
    text(ex - 10, ay + 47, "END VIEW", 5)
    text(194, 173.5, "TITLE")
    text(232, 173.5, "FLANGED BUSH")
    text(194, 181.5, "DRAWING NO.")
    text(232, 181.5, "DT3-0101")
    text(194, 189.5, "MATERIAL")
    text(232, 189.5, "ALUMINIUM 6061")
    text(194, 197.5, "SCALE")
    text(232, 197.5, "1:1   UNITS: MM   THIRD ANGLE")
    doc.save(str(path))
    doc.close()
    return Path(path)


if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    print(make_sample_pdf(out / "sample_bush.pdf"))
    print(make_sample_dxf(out / "sample_bush.dxf"))
    print(make_section_pdf(out / "sample_flanged_bush.pdf"))


# --------------------------------------------------------------------------- generic revolved drawings
def revolved_truth(profile):
    """CadQuery solid of a closed half profile [(z, r), ...] revolved about Z (the ground truth)."""
    import cadquery as cq

    wp = cq.Workplane("XZ").polyline([(r, z) for z, r in profile]).close()
    return wp.revolve(360, (0, 0, 0), (0, 1, 0)).val()


def make_revolved_pdf(
    path: str | Path,
    profile: list[tuple[float, float]],
    *,
    vertical: bool = False,
    scale: float = 1.0,
    label: str = "SECT A-A",
    title: str = "TEST PART",
    material: str = "STEEL C45",
    chamfer: tuple[int, float] | None = None,
    tol: str = "pm",  # pm | limits
    draw_error: float = 1.0,  # >1: linework drawn slightly off-scale (dimension text stays exact)
    fillet_note: str | None = None,
    hatched: bool = False,  # every stroke in one width, cut material marked by 45° hatching only
) -> Path:
    """Dimensioned full-section drawing of any revolved half profile (straight sides).

    Ø for every cylinder, a chain of axial dimensions from the left end, an optional
    chamfer callout; silhouette (visible far-side) edges are drawn across the axis.
    """
    from shapely.geometry import LineString, Polygon

    doc = fitz.open()
    page = doc.new_page(width=297 * MM, height=210 * MM)
    cx, cy = 140.0, 100.0
    zs = [z for z, _ in profile]
    zmid = (min(zs) + max(zs)) / 2

    def P(z, r):
        u, v = (z - zmid) * scale * draw_error, r * scale * draw_error
        return _p(cx + v, cy - u) if vertical else _p(cx + u, cy - v)

    def S(x, y):  # sheet position offset in view coordinates (u along axis, v radial)
        return (cx + y, cy - x) if vertical else (cx + x, cy - y)

    heavy = page.new_shape()
    n = len(profile)
    for sg in (1, -1):
        for i in range(n):
            (z0, r0), (z1, r1) = profile[i], profile[(i + 1) % n]
            if abs(r0) < 1e-9 and abs(r1) < 1e-9:
                continue  # on the axis: inside the solid in a full section
            heavy.draw_line(P(z0, sg * r0), P(z1, sg * r1))
    # far-side visible edges: at every profile z where the hole boundary has a vertex
    poly = Polygon(profile)
    for z in sorted({z for z, _ in profile}):
        cut = poly.intersection(LineString([(z, -1), (z, 1e4)]))
        rmin = cut.bounds[1] if not cut.is_empty else 0
        if rmin > 1e-6:
            heavy.draw_line(P(z, rmin), P(z, -rmin))
    if hatched:
        c_max = 2 * max(r for _, r in profile) + max(zs)
        for sg in (1, -1):
            half_poly = Polygon([(z, sg * r) for z, r in profile])
            for k in range(int(2 * c_max / 2.5)):
                c = -c_max + 2.5 * k + 0.4
                cut = half_poly.intersection(LineString([(-500, c - 500), (500, c + 500)]))
                for g in getattr(cut, "geoms", [cut]):
                    if g.length > 1e-6:
                        (za, ra), (zb, rb) = g.coords[0], g.coords[-1]
                        heavy.draw_line(P(za, ra), P(zb, rb))
    heavy.finish(width=(0.3 if hatched else 0.5) * MM, color=(0, 0, 0), closePath=False)
    heavy.commit()
    thin = page.new_shape()
    a0, a1 = S(-(max(zs) - min(zs)) / 2 * scale - 6, 0), S((max(zs) - min(zs)) / 2 * scale + 6, 0)
    thin.draw_line(_p(*a0), _p(*a1))
    thin.draw_rect(fitz.Rect(10 * MM, 10 * MM, 287 * MM, 200 * MM))
    thin.finish(width=(0.3 if hatched else 0.18) * MM, color=(0, 0, 0))
    thin.commit()

    def text(x, y, s, size=3.5):
        page.insert_text(_p(x, y), s, fontsize=size * MM, fontname="helv")

    def tolerance(v):
        if tol == "limits":
            return [f"{v + 0.05:.2f}", f"{v - 0.05:.2f}"]
        return [f"{v:g}±0.1"]

    # Ø for every axial (constant r) side
    radii = sorted(
        {
            round(r0, 6)
            for (z0, r0), (z1, r1) in zip(profile, profile[1:] + profile[:1], strict=True)
            if abs(r0 - r1) < 1e-9 and r0 > 1e-9
        }
    )
    rmax = max(r for _, r in profile) * scale * draw_error
    half = (max(zs) - min(zs)) / 2 * scale * draw_error
    for k, r in enumerate(radii):
        lines = tolerance(2 * r)
        lines[0] = "Ø" + lines[0]
        x, y = S(half + 8 + 22 * (k % 2), rmax - 6 - 9 * k) if not vertical else S(rmax + 6 - 10 * k, half + 10 + 20 * (k % 2))
        for j, s in enumerate(lines):
            text(x, y + 3.6 * j, s)
    # chain of axial dimensions from the left end (z min)
    zl = sorted(
        {round(z0, 6) for (z0, r0), (z1, r1) in zip(profile, profile[1:] + profile[:1], strict=True) if abs(z0 - z1) < 1e-9}
    )
    for k, z in enumerate(zl[1:]):
        lines = tolerance(z - zl[0])
        x, y = S(-half + 4 + 14 * k, rmax + 8 + 8 * (k % 2)) if not vertical else S(-half - 10 - 9 * k, -rmax - 20 - 16 * (k % 2))
        for j, s in enumerate(lines):
            text(x, y + 3.6 * j, s)
    if chamfer:
        x, y = S(-half - 4, -rmax - 10) if not vertical else S(half + 6, -rmax - 25)
        text(x, y, f"{chamfer[0]}X {chamfer[1]:g} X 45°")
    if fillet_note:
        text(*(S(-half - 4, -rmax - 16) if not vertical else S(half + 6, -rmax - 35)), fillet_note)
    lx, ly = S(-half - 25, 0) if vertical else S(-6, -rmax - 18)
    if label:
        text(lx - 5 if not vertical else cx - 8, (cy + half + 18) if vertical else ly, label, 5)
    text(200, 180, f"TITLE: {title}")
    text(200, 185, f"MATERIAL: {material}")
    text(200, 190, f"SCALE {scale:g}:1" if scale >= 1 else f"SCALE 1:{1 / scale:g}")
    text(200, 195, "DIMENSIONS IN MM   THIRD ANGLE PROJECTION")
    doc.save(str(path))
    doc.close()
    return Path(path)


# --------------------------------------------------------------------------- detail views
DETAIL_TRUTH = [(0, 10), (40, 10), (40, 20), (22, 20), (22, 19), (18, 19), (18, 20), (0, 20)]  # groove 4 wide, 1 deep


def make_detail_pdf(path: str | Path, *, simplified: bool = True, detail_scale: float = 5.0) -> Path:
    """A tube whose 4 mm wide, 1 mm deep OD groove is too small to show in the 1:1 section:
    the section draws a plain outside line (``simplified``) and circle 'B' points at a
    5:1 detail that shows the groove with its dimensions."""
    from shapely.geometry import Polygon, box

    doc = fitz.open()
    page = doc.new_page(width=297 * MM, height=210 * MM)
    cx, cy = 80.0, 90.0  # sheet position of z = 20 (mid length), r = 0

    def P(z, r):
        return _p(cx + (z - 20), cy - r)

    main_prof = [(0, 10), (40, 10), (40, 20), (0, 20)] if simplified else DETAIL_TRUTH
    heavy = page.new_shape()
    for sg in (1, -1):
        for (z0, r0), (z1, r1) in zip(main_prof, main_prof[1:] + main_prof[:1], strict=True):
            heavy.draw_line(P(z0, sg * r0), P(z1, sg * r1))
    for z in (0, 40):  # far-side edges across the bore
        heavy.draw_line(P(z, 10), P(z, -10))
    heavy.finish(width=0.5 * MM, color=(0, 0, 0), closePath=False)
    heavy.commit()
    thin = page.new_shape()
    thin.draw_line(_p(cx - 26, cy), _p(cx + 26, cy))
    thin.draw_circle(P(20, 18.5), 5 * MM)  # detail circle B on the main view
    thin.draw_rect(fitz.Rect(10 * MM, 10 * MM, 287 * MM, 200 * MM))
    thin.finish(width=0.18 * MM, color=(0, 0, 0))
    thin.commit()

    def text(x, y, s, size=3.5):
        page.insert_text(_p(x, y), s, fontsize=size * MM, fontname="helv")

    text(cx + 4, cy - 26, "B")
    text(cx + 24, cy - 14, "Ø40±0.1")
    text(cx + 24, cy + 4, "Ø20±0.05")
    text(cx - 6, cy - 24, "40±0.1")
    text(cx - 12, cy + 34, "SECT A-A", 5)

    # detail B at 5:1: the window z 15..25, r 16..20 of the true profile (closed by break lines)
    window = box(15, 16, 25, 20.5)
    region = Polygon(DETAIL_TRUTH).intersection(window)
    dx, dy = 200.0, 90.0  # sheet position of the window centre (z = 20, r = 18)
    n = detail_scale

    def Q(z, r):
        return _p(dx + (z - 20) * n, dy - (r - 18) * n)

    det = page.new_shape()
    ring = list(region.exterior.coords)
    for a, b in zip(ring, ring[1:], strict=False):
        det.draw_line(Q(*a), Q(*b))
    det.finish(width=0.5 * MM, color=(0, 0, 0), closePath=False)
    det.commit()
    text(dx - 30, dy - 16, "Ø38±0.05")
    text(dx - 6, dy - 26, "4±0.05")
    text(dx + 28, dy - 6, "22±0.05")
    text(dx - 12, dy + 22, "DETAIL B", 5)
    text(dx - 10, dy + 28, "SCALE 5:1", 3.5)
    text(200, 180, "TITLE: GROOVED TUBE")
    text(200, 185, "MATERIAL: STEEL C45")
    text(200, 190, "SCALE 1:1")
    text(200, 195, "DIMENSIONS IN MM   THIRD ANGLE PROJECTION")
    doc.save(str(path))
    doc.close()
    return Path(path)
