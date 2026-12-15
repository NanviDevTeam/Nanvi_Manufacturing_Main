"""Generates sample drawings with KNOWN dimensions (used by the tests to check accuracy)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import ezdxf

OUT = Path(__file__).parent
FONT = None
for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf", "arial.ttf"):
    try:
        FONT = ImageFont.truetype(f, 34); break
    except Exception:
        pass
FONT = FONT or ImageFont.load_default()


def arrow(d, x, y, dx, dy, s=14):
    if dx:  # horizontal arrow pointing in direction dx
        d.polygon([(x, y), (x - dx * s, y - s // 2), (x - dx * s, y + s // 2)], fill="black")
    else:
        d.polygon([(x, y), (x - s // 2, y - dy * s), (x + s // 2, y - dy * s)], fill="black")


def hdim(d, x0, x1, y, text, ext_from):
    d.line([(x0, ext_from), (x0, y + 12)], fill="black", width=2)
    d.line([(x1, ext_from), (x1, y + 12)], fill="black", width=2)
    d.line([(x0, y), (x1, y)], fill="black", width=2)
    arrow(d, x0, y, -1, 0); arrow(d, x1, y, 1, 0)
    tw = d.textlength(text, font=FONT)
    d.text(((x0 + x1) / 2 - tw / 2, y - 48), text, fill="black", font=FONT)


def vdim(d, y0, y1, x, text, ext_from):
    d.line([(ext_from, y0), (x - 12, y0)], fill="black", width=2)
    d.line([(ext_from, y1), (x - 12, y1)], fill="black", width=2)
    d.line([(x, y0), (x, y1)], fill="black", width=2)
    arrow(d, x, y0, 0, -1); arrow(d, x, y1, 0, 1)
    d.text((x - 110, (y0 + y1) / 2 - 17), text, fill="black", font=FONT)


def plate_png():
    """Plate 120 x 80 x 10 mm, four 8 mm holes 15 mm from edges. Scale 8 px/mm."""
    W, H, s = 1600, 1100, 8
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    x0, y0 = 300, 220; L, Wd = 120 * s, 80 * s
    d.rectangle([x0, y0, x0 + L, y0 + Wd], outline="black", width=4)
    for hx, hy in ((15, 15), (105, 15), (15, 65), (105, 65)):
        cx, cy = x0 + hx * s, y0 + hy * s
        d.ellipse([cx - 4 * s, cy - 4 * s, cx + 4 * s, cy + 4 * s], outline="black", width=4)
    hdim(d, x0, x0 + L, y0 + Wd + 110, "120", y0 + Wd)
    vdim(d, y0, y0 + Wd, x0 + L + 130, "80", x0 + L)
    d.text((x0 + 130, y0 - 120), "\u00d88  4X  THRU", fill="black", font=FONT)
    d.text((x0, y0 + Wd + 200), "THICKNESS 10", fill="black", font=FONT)
    d.text((x0, 960), "ALL DIMENSIONS IN MM", fill="black", font=FONT)
    im.save(OUT / "plate_120x80x10.png")
    im.save(OUT / "plate_120x80x10.pdf", resolution=200)


def shaft_png():
    """Stepped shaft: 20 dia x 40, 30 dia x 60, 20 dia x 30 (mm). Scale 8 px/mm."""
    W, H, s = 1800, 900, 8
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    segs = [(20, 40), (30, 60), (20, 30)]; x, cy = 250, 400
    for dia, ln in segs:
        d.rectangle([x, cy - dia * s // 2, x + ln * s, cy + dia * s // 2], outline="black", width=4); x += ln * s
    d.line([(200, cy), (x + 50, cy)], fill="black", width=2)
    xs = 250
    hdim(d, xs, xs + 40 * s, 640, "40", cy + 120)
    hdim(d, xs + 40 * s, xs + 100 * s, 640, "60", cy + 120)
    hdim(d, xs + 100 * s, xs + 130 * s, 640, "30", cy + 120)
    d.text((300, 150), "\u00d820", fill="black", font=FONT); d.text((600, 150), "\u00d830", fill="black", font=FONT)
    d.text((300, 800), "ALL DIMENSIONS IN MM", fill="black", font=FONT)
    im.save(OUT / "shaft_20-30-20.png")


def plate_dxf():
    doc = ezdxf.new("R2010"); doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (100, 0), (100, 60), (0, 60)], close=True)
    for x, y in ((12, 12), (88, 12), (12, 48), (88, 48)):
        msp.add_circle((x, y), 4.5)
    doc.saveas(OUT / "plate_100x60.dxf")


if __name__ == "__main__":
    plate_png(); shaft_png(); plate_dxf(); print("samples written to", OUT)
