"""Balloon an engineering drawing and export the inspection table.

Usage: python balloon_drawing.py Pump_Case_Drawing.png
Needs: pip install pillow

Logic
1. Each characteristic (dimension, angle, GD&T callout, hole callout) gets one balloon.
   Boxed basic dimensions and datum labels are skipped.
2. Numbering runs roughly by view: top, section B-B, front, section A-A, bottom.
3. Balloon centres and leader tips were placed by hand for THIS drawing, on a
   2576 px wide reference, then scaled to the real image width.
4. Values were entered by hand. A blank tolerance is filled from the title block
   by decimal places; angles use +/-0.5.
"""
import csv
import sys
from PIL import Image, ImageDraw, ImageFont

REF_WIDTH = 2576
TITLE_BLOCK = {1: "±0.1", 2: "±0.01", 3: "±0.005"}

# (balloon xy, leader tip xy, value, tolerance, feature, GD&T)
ITEMS = [
    ((735, 100), (777, 100), 'R.075', '±.010', '8X 10-24 UNC-2B tap thru', 'Position Ø.015 (A,B,C)'),
    ((787, 285), (746, 285), '2.975', '±.005', 'Overall width', ''),
    ((790, 366), (753, 372), 'Ø1.500', '±.010', 'Top port diameter', 'Position Ø.015 (A,B,C)'),
    ((790, 425), (753, 421), 'Ø1.250', '±.010', 'Top port bore', 'Position Ø.015 (A,B,C)'),
    ((735, 497), (694, 497), '1.250', '', 'Bore depth', ''),
    ((800, 601), (759, 601), 'Ø1.150', '±.010', 'Internal passage', 'Position Ø.020 (A,B,C)'),
    ((332, 842), (370, 842), '.015', '±.005', 'Foot step', ''),
    ((785, 842), (742, 842), '.250', '±.005', 'Foot thickness', ''),
    ((462, 930), (531, 914), 'Ø1.250', '', 'Lower boss diameter', ''),
    ((462, 968), (537, 941), '2.000', '', 'Body width', ''),
    ((725, 955), (685, 955), '.005', 'limit', 'Datum A face', 'Flatness'),
    ((960, 362), (1006, 393), 'Ø2.500', '', 'Top flange diameter', ''),
    ((1005, 415), (972, 415), '.250', '', 'Top flange thickness', ''),
    ((897, 503), (939, 503), 'Ø1.750', '', 'Neck diameter', ''),
    ((842, 582), (883, 582), '3.250', '', 'Centreline to flange', ''),
    ((1535, 447), (1493, 447), 'R.068', '±.010', '7X 8-32 UNC-2B; tap depth .326±.010; hole depth 1.000±.010; csk Ø.179±.005 x 105°±1°', 'Position Ø.010 (A,B,C)'),
    ((675, 715), (717, 715), '.150', '±.010', '8X 10-24 UNC-2B tap thru', 'Position Ø.015 (A,B,C)'),
    ((1138, 848), (1116, 855), '60°', '', 'Left leg angle', ''),
    ((1184, 848), (1216, 853), '60°', '', 'Right leg angle', ''),
    ((855, 905), (894, 905), '1.2', '±.1', 'Left leg width', ''),
    ((1412, 950), (1376, 938), '1.2', '±.1', 'Right leg width', ''),
    ((1298, 962), (1262, 951), '.005', 'limit', '2X foot faces, datum C', 'Perpendicularity (A,B)'),
    ((1372, 663), (1406, 663), 'Ø4.750', '±.005', 'Main bore, datum B', 'Perpendicularity Ø.005 (A)'),
    ((1862, 542), (1822, 542), '.35', '±.01', 'Rear flange thickness', ''),
    ((1937, 687), (1897, 687), 'Ø1.250', '±.010', 'Center bore', 'Position Ø.015 (A,B,C)'),
    ((1960, 770), (1932, 740), 'Ø2.750', '', 'Rear flange diameter', ''),
    ((2076, 681), (2035, 681), 'Ø5.350', '', 'Outer body diameter', ''),
    ((1840, 817), (1801, 817), '.50', '±.01', 'Body face to rear flange', ''),
    ((1180, 1015), (1141, 1015), '1.25', '±.01', 'Left foot width', ''),
    ((1466, 1018), (1427, 1018), '1.25', '±.01', 'Right foot width', ''),
    ((875, 1127), (915, 1127), '2.85', '±.01', 'Foot length', ''),
    ((1515, 1143), (1477, 1143), '.638', '±.005', 'Slot length', ''),
    ((1528, 1279), (1490, 1279), '.276', '±.010', '4X slot width', 'Position .015 MMC (A,B,C)'),
]


def tolerance(value, tol):
    if tol == "limit":
        return "Limit"
    if tol:
        return tol
    if value.endswith("°"):
        return "±0.5° (title block)"
    return TITLE_BLOCK[len(value.split(".")[1])] + " (title block)"


def load_font(size):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def draw_balloons(path, out="ballooned.png", ss=3):
    image = Image.open(path).convert("RGBA")
    k = image.width / REF_WIDTH * ss          # ss = supersampling for smooth edges
    layer = Image.new("RGBA", (image.width * ss, image.height * ss))
    draw = ImageDraw.Draw(layer)
    font, radius, red = load_font(int(17 * k)), 17 * k, (215, 25, 25, 255)

    for number, (centre, tip, *_) in enumerate(ITEMS, 1):
        x, y = centre[0] * k, centre[1] * k
        tx, ty = tip[0] * k, tip[1] * k
        length = ((tx - x) ** 2 + (ty - y) ** 2) ** 0.5
        ux, uy = (tx - x) / length, (ty - y) / length   # unit vector to target
        draw.line([x + ux * radius, y + uy * radius, tx, ty], fill=red, width=int(2 * k))
        bx, by = tx - ux * 8 * k, ty - uy * 8 * k        # arrowhead base
        draw.polygon([(tx, ty), (bx - uy * 4 * k, by + ux * 4 * k),
                      (bx + uy * 4 * k, by - ux * 4 * k)], fill=red)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                     fill="white", outline=red, width=int(2.5 * k))
        draw.text((x, y), str(number), font=font, fill=red, anchor="mm")

    layer = layer.resize(image.size, Image.LANCZOS)
    Image.alpha_composite(image, layer).convert("RGB").save(out)


def write_table(out="balloon_table.csv"):
    with open(out, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Balloon", "Feature", "Value (in / deg)", "Tolerance", "GD&T",
                         "Measured", "Pass/Fail"])
        for number, (_, _, value, tol, feature, gdt) in enumerate(ITEMS, 1):
            writer.writerow([number, feature, value, tolerance(value, tol), gdt, "", ""])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python balloon_drawing.py <drawing.png>")
    draw_balloons(sys.argv[1])
    write_table()
    print("Saved ballooned.png and balloon_table.csv")