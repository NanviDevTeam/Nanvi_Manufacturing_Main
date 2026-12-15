"""Draws everything the program read from the drawing onto the image (the 'Detected' view):
- RED outlines around the actual Drawing Views (geometry & dimensions)
- YELLOW outlines around Additional Notes, Material Tables, ISO 2768 Tolerance Tables, Revisions & Title Block
- Exact decimal/point values, inside-drawing measurements, diameters, radii, tolerances, and view outlines."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GREEN = (22, 163, 74)
AMBER = (217, 119, 6)
YELLOW_BORDER = (234, 158, 0)
RED_ZONE = (220, 38, 38)
CYAN = (8, 145, 178)
BLUE = (37, 99, 235)
PINK = (219, 39, 119)
PURPLE = (147, 51, 234)
TEAL = (12, 105, 128)


def _font(size):
    for f in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf", "segoeui.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render(gray, items, auto, out_path, min_width=1500, drawing_zones=None, notes_zones=None, notes_info=None):
    k = max(1.0, min_width / max(gray.shape[1], 1))
    img = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    ks = max(k, gray.shape[1] * k / 1500)  # keep text readable on very large sheets
    fs = max(14, int(13 * ks))
    font = _font(fs)
    lw = max(2, int(1.8 * ks))
    ok = bool(auto and auto.get("ok"))
    zone = (auto or {}).get("zone_bottom", gray.shape[0])
    unit = (auto or {}).get("unit") or ""

    def tag(x, y, text, col):
        w = d.textlength(text, font=font) + 10
        y = max(0, y - fs - 6)
        d.rectangle([x, y, x + w, y + fs + 5], fill=col + (235,))
        d.text((x + 5, y + 2), text, fill=(255, 255, 255), font=font)

    # 1. Draw YELLOW Zones (Notes, Material Table, ISO Tolerance Table, Title Block, Revisions)
    for nz in (notes_zones or []):
        if nz.get("label"):
            lbl = nz.get("label")
        elif notes_info and (notes_info.get("general_tol_applied") or notes_info.get("tolerance_applied")):
            lbl = "ADDITIONAL NOTES & SPECS (READ & APPLIED)"
        elif notes_info and (notes_info.get("material") or notes_info.get("tolerance_standard")):
            lbl = "ADDITIONAL NOTES & SPECS (PARSED)"
        else:
            lbl = "NOTES & SPECS (not parsed / not applied)"
        if nz.get("type") == "circle":
            cx, cy, r = int(nz["cx"] * k), int(nz["cy"] * k), int(nz["r"] * k)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 204, 21, 28), outline=YELLOW_BORDER + (245,), width=lw + 2)
            tag(max(4, cx - r), max(fs + 10, cy - r), lbl, AMBER)
        elif "bbox" in nz:
            x, y, w, h = [int(v * k) for v in nz["bbox"]]
            d.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=(250, 204, 21, 26), outline=YELLOW_BORDER + (245,), width=lw + 2)
            tag(x, max(fs + 10, y), lbl, AMBER)

    # 2. Draw RED Zones (Detected or User-Selected Drawing Views)
    for dz in (drawing_zones or []):
        lbl = dz.get("label") or "DRAWING VIEW (GEOMETRY & DIMENSIONS)"
        if dz.get("type") == "circle":
            cx, cy, r = int(dz["cx"] * k), int(dz["cy"] * k), int(dz["r"] * k)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RED_ZONE + (245,), width=lw + 2)
            tag(max(4, cx - r), max(fs + 10, cy - r), lbl, RED_ZONE)
        elif "bbox" in dz:
            x, y, w, h = [int(v * k) for v in dz["bbox"]]
            d.rounded_rectangle([x, y, x + w, y + h], radius=18, outline=RED_ZONE + (245,), width=lw + 2)
            tag(x, max(fs + 10, y), lbl, RED_ZONE)

    if ok and auto.get("kind") == "hex_nut" and auto.get("used"):
        for u in auto["used"]:
            x, y, w, h = [int(v * k) for v in u["bbox"]]
            d.rectangle([x - 4, y - 4, x + w + 4, y + h + 4], outline=GREEN + (255,), width=lw)
            tag(x, y - 2, u["label"], GREEN)
        im.save(out_path)
        return

    callouts = (auto or {}).get("callouts", []) if ok else []
    inside = lambda b, c: c[0] - 6 <= b[0] + b[2] / 2 <= c[0] + c[2] + 6 and c[1] - 6 <= b[1] + b[3] / 2 <= c[1] + c[3] + 6
    shown = []
    for it in sorted(items, key=lambda i: (-(1 if (i.get("extra") or {}).get("is_point_value") else 0), -i["confidence"])):
        b = it["bbox"]
        if it["kind"] == "quantity":
            continue
        cy = b[1] + b[3] / 2
        if any(
            inside(b, c["bbox"])
            or (abs(cy - (c["bbox"][1] + c["bbox"][3] / 2)) < c["bbox"][3] * 1.3 and c["bbox"][0] - 10 <= b[0] <= c["bbox"][0] + c["bbox"][2] + 70)
            for c in callouts
        ):
            continue
        if any(s["value"] == it["value"] and abs(b[0] - s["bbox"][0]) < 22 and abs(b[1] - s["bbox"][1]) < 22 for s in shown):
            continue
        shown.append(it)
        x, y, w, h = [int(v * k) for v in b]
        ext = it.get("extra") or {}
        if ext.get("dual_bbox"):
            # Subtle blue outline around paired dual-bracket inch dimension
            dx, dy, dw, dh = [int(v * k) for v in ext["dual_bbox"]]
            d.rectangle([dx - 1, dy - 1, dx + dw + 1, dy + dh + 1], outline=BLUE + (180,), width=max(1, lw - 1))

        if ext.get("dual_bracket"):
            # Show bracketed inch conversions in subtle slate/blue so primary metric stands out clearly
            col = BLUE
            lbl = f"[{it['value']:g} in]"
            d.rectangle([x - 1, y - 1, x + w + 1, y + h + 1], outline=col + (180,), width=max(1, lw - 1))
            continue
        tol_str = f" {ext['tolerance']}" if ext.get("tolerance") and not ext.get("general_tolerance") and not ext.get("is_range") else ""
        if ext.get("is_range"):
            r_str = ext.get("range_str") or f"{it['value']:g}"
            if it["kind"] == "diameter":
                col = CYAN
                lbl = f"Ø{r_str} {unit}".strip()
            else:
                col = GREEN
                lbl = f"{r_str} {unit}".strip()
        elif it["kind"] == "diameter":
            col = CYAN
            lbl = f"Ø{it['value']:g}{tol_str} {unit}".strip() if unit and unit != "mm" else f"Ø{it['value']:g}{tol_str} mm"
        elif it["kind"] == "radius":
            col = CYAN
            lbl = f"R{it['value']:g}{tol_str} {unit}".strip()
        elif it["kind"] == "thread":
            col = PURPLE
            lbl = it["text"]
        elif it["kind"] in ("angle", "tolerance"):
            col = AMBER
            lbl = f"{it['value']:g}°{tol_str}" if it["kind"] == "angle" else it["text"]
        else:
            col = GREEN
            lbl = f"{it['value']:g}{tol_str} {unit}".strip()
        d.rectangle([x - 2, y - 2, x + w + 2, y + h + 2], outline=col + (255,), width=lw)
        tag(x, y, lbl, col)

    if ok and "boxes" in auto and "profile" in (auto.get("params") or {}):
        s = auto["scale_px_per_unit"]
        for c in auto.get("callouts", []):
            x, y, w, h = [int(v * k) for v in c["bbox"]]
            txt = ("CBORE " if c["counterbore"] else "") + f"Ø{c['diameter']:g}" + (f" x{c['qty']}" if c["qty"] > 1 else "") + (f" depth {c['depth']:g}" if c["depth"] else "")
            d.rectangle([x - 3, y - 3, x + w + 3, y + h + 3], outline=PURPLE + (255,), width=lw)
            tag(x, y + h + fs + 12, txt, PURPLE)
        for nm, key, col in (("FRONT VIEW", "front", BLUE), ("SIDE VIEW", "side", BLUE)):
            x0, y0, x1, y1 = [int(v * k) for v in auto["boxes"][key]]
            d.rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], outline=col + (255,), width=lw)
            P = auto["params"]
            zmax = max(b for _, b in P["profile"])
            ymax = max(a for a, _ in P["profile"])
            tag(x0 - 4, y0 - 6, f"{nm}  " + (f"{P['length']:g} x {zmax:g}" if key == "front" else f"{ymax:g} x {zmax:g}") + f" {unit}", col)
        for c in auto.get("circles", []):
            cx, cy, r = int(c["cx"] * k), int(c["cy"] * k), int(c["d_px"] / 2 * k) + 3
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=CYAN + (255,), width=lw + 1)
            tag(cx - r, cy - r - 2, f"Ø{c['d']:g}", CYAN)
        sx0, sy0, sx1, sy1 = auto["boxes"]["side"]
        pts = [(int((sx0 + a * s) * k), int((sy1 - b * s) * k)) for a, b in auto["params"]["profile"]]
        d.line(pts + [pts[0]], fill=PINK + (255,), width=lw + 2)
        for p in pts:
            d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=PINK + (255,))
        tag(pts[-1][0] + 6, pts[-1][1] + fs + 14, "measured outline", PINK)
    elif ok:
        raw_pt = (auto.get("part_type") or "part").replace("_", " ").upper()
        has_angle_or_taper = any(
            (it.get("kind") == "angle")
            or ("°" in str(it.get("text") or ""))
            or bool((it.get("extra") or {}).get("chamfer"))
            or ("TAPER" in str(it.get("text") or "").upper())
            for it in (items or [])
        )
        pt_label = "TURNED / TAPERED PART" if ("CYLINDER" in raw_pt and has_angle_or_taper) else raw_pt
        conf_val = auto.get("confidence")
        conf_txt = f"{round(float(conf_val) * 100):.0f}% conf" if isinstance(conf_val, (int, float)) else "Estimated"
        review_reasons = [str(r) for r in (auto.get("needs_review_reasons") or []) if r]
        if has_angle_or_taper and "CYLINDER" in raw_pt:
            review_reasons.append("angle/taper present")
        rev_badge = f" | Review: {', '.join(review_reasons[:2])}" if review_reasons else ""
        summary = " | ".join(f"{m['what']}: {m['measured']}" for m in (auto.get("measurements") or [])[:4])
        if notes_info and (notes_info.get("material") or notes_info.get("tolerance_standard")):
            applied = bool(notes_info.get("general_tol_applied") or notes_info.get("tolerance_applied"))
            tag_status = "READ & APPLIED" if applied else "PARSED (not applied)"
            notes_badge = f"  [NOTES {tag_status}: {notes_info.get('tolerance_standard') or notes_info.get('material')}]"
        else:
            notes_badge = "  [NOTES: not parsed / not applied]"
        d.rectangle([0, 0, im.width, fs * 2 + 12], fill=TEAL + (240,))
        d.text((12, 6), (f"{pt_label} ({conf_txt}{rev_badge}): {summary}{notes_badge}")[:145], fill=(255, 255, 255), font=font)
    elif auto and auto.get("reason"):
        d.rectangle([0, 0, im.width, fs * 2 + 12], fill=(120, 50, 20, 230))
        d.text((12, 6), "Note: " + auto["reason"][:125], fill=(255, 255, 255), font=font)
    im.save(out_path)
