"""Stage 5-6: geometry & feature recognition (rule-based OpenCV), with automatic exclusion of Notes/Tables/Title Block zones."""
import math
import cv2
import numpy as np

DETECTORS = []  # register YOLO/ML detectors: callable(gray)->list[dict]


def _load_yolo():
    """Load local YOLO weights if present (remote Hugging Face inference is checked dynamically via yolo_client)."""
    import os
    import logging
    logger = logging.getLogger("nanvi.recognition")

    candidate_paths = [
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "drawing_yolo.pt"),
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "best.pt"),
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            try:
                from ultralytics import YOLO
                model = YOLO(path)
                def det(gray):
                    r = model.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), imgsz=1280, conf=0.25, verbose=False)[0]
                    return [
                        {"class": model.names[int(b.cls)], "class_id": int(b.cls), "conf": float(b.conf), "box": [float(v) for v in b.xyxy[0]]}
                        for b in r.boxes
                    ]
                DETECTORS.append(det)
                logger.info(f"Loaded local YOLO model from {path}")
                return
            except Exception as e:
                logger.warning(f"Failed to load local YOLO model from {path}: {e}")
                pass


_load_yolo()


def _apply_zone_mask(binary, notes_zones=None, drawing_zones=None, user_has_drawing_roi=False):
    """Returns a copy of `binary` where Yellow `notes_zones` (and outer sheet border on large sheets) are zeroed out,
    and if `user_has_drawing_roi` is True, only pixels inside the user's Red `drawing_zones` are kept."""
    h, w = binary.shape
    work = binary.copy()
    if w >= 1400 and h >= 1000 and (notes_zones or drawing_zones):
        # Only suppress outer border line margin if sheet zone structure is active
        mx, my = int(0.015 * w), int(0.015 * h)
        work[:my, :] = 0
        work[h - my:, :] = 0
        work[:, :mx] = 0
        work[:, w - mx:] = 0
    if notes_zones:
        for nz in notes_zones:
            if nz.get("type") == "circle":
                cv2.circle(work, (int(nz["cx"]), int(nz["cy"])), int(nz["r"]) + 4, 0, -1)
            elif "bbox" in nz:
                x, y, bw, bh = nz["bbox"]
                work[max(0, y - 4):min(h, y + bh + 4), max(0, x - 4):min(w, x + bw + 4)] = 0
    if user_has_drawing_roi and drawing_zones:
        roi_mask = np.zeros_like(work)
        for dz in drawing_zones:
            if dz.get("type") == "circle":
                cv2.circle(roi_mask, (int(dz["cx"]), int(dz["cy"])), int(dz["r"]), 255, -1)
            else:
                x, y, bw, bh = dz.get("bbox") or [dz.get("x", 0), dz.get("y", 0), dz.get("w", 0), dz.get("h", 0)]
                roi_mask[max(0, int(y)):min(h, int(y + bh)), max(0, int(x)):min(w, int(x + bw))] = 255
        work = cv2.bitwise_and(work, roi_mask)
    return work


def detect_circles(gray, binary=None):
    """Circles from contours (round, closed) + Hough circle fallback for dashed/sectioned concentric rings."""
    h, w = gray.shape
    if binary is None:
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    cnts, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    mn = max(6, int(min(h, w) * 0.008)); mx = int(min(h, w) * 0.45)
    found = []
    for c in cnts:
        if len(c) < 20:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        if not (mn <= r <= mx):
            continue
        area = cv2.contourArea(c); per = cv2.arcLength(c, True)
        if area <= 0:
            continue
        if area / (np.pi * r * r) > 0.82 and 0.88 < per / (2 * np.pi * r) < 1.15:
            found.append((int(x), int(y), int(r)))
    out = []
    for x, y, r in sorted(found, key=lambda t: -t[2]):
        if any(abs(x - o["cx"]) < max(4, r * 0.25) and abs(y - o["cy"]) < max(4, r * 0.25) and abs(r - o["r_px"]) < max(6, r * 0.20) for o in out):
            continue
        out.append({"cx": x, "cy": y, "r_px": r})
    return out


def detect_lines(binary):
    h, w = binary.shape
    L = cv2.HoughLinesP(binary, 1, np.pi / 180, 120, minLineLength=int(min(h, w) * 0.08), maxLineGap=8)
    hor = ver = oth = 0
    if L is not None:
        for x1, y1, x2, y2 in L.reshape(-1, 4):
            a = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if a < 5 or a > 175: hor += 1
            elif 85 < a < 95: ver += 1
            else: oth += 1
    return {"horizontal": hor, "vertical": ver, "other": oth}


def detect_rectangles(binary, min_area_frac=0.006):
    h, w = binary.shape
    cnts, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < h * w * min_area_frac: continue
        peri = cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            x, y, bw, bh = cv2.boundingRect(ap)
            if a / (bw * bh) > 0.85 and bw * bh < 0.90 * h * w:
                rects.append({"x": x, "y": y, "w": bw, "h": bh})
    # de-duplicate nested duplicates
    rects.sort(key=lambda r: -r["w"] * r["h"])
    keep = []
    for r in rects:
        if not any(abs(r["x"] - k["x"]) < 12 and abs(r["y"] - k["y"]) < 12 and abs(r["w"] - k["w"]) < 12 for k in keep):
            keep.append(r)
    # merge rectangles split by a centreline (same x/width, vertically adjacent)
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(keep):
            for j, b in enumerate(keep):
                if i < j and abs(a["x"] - b["x"]) < 14 and abs(a["w"] - b["w"]) < 14 and abs(a["h"] - b["h"]) < 14:
                    top, bot = (a, b) if a["y"] < b["y"] else (b, a)
                    if abs(top["y"] + top["h"] - bot["y"]) < 14:
                        keep[i] = {"x": top["x"], "y": top["y"], "w": top["w"], "h": bot["y"] + bot["h"] - top["y"]}
                        keep.pop(j); merged = True; break
            if merged: break
    return keep


def detect_view_regions(binary):
    """Candidate view regions = big connected blobs after heavy dilation. Labels are NOT assigned automatically."""
    h, w = binary.shape
    k = max(15, int(w * 0.03))
    dil = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    views = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh > 0.015 * h * w and bw * bh < 0.9 * h * w:
            views.append({"x": x, "y": y, "w": bw, "h": bh})
    views.sort(key=lambda v: (v["y"], v["x"]))
    return views[:6]


def layout_hint(views):
    """Unverified hint assuming third-angle projection (ASME). User must confirm the projection method."""
    if len(views) < 2:
        return {"note": "Single view detected - any 3D model is a single-view approximation (depth must come from a dimension).", "mapping": {}}
    base = max(views, key=lambda v: v["w"] * v["h"])
    mapping = {"front (hint)": views.index(base)}
    for i, v in enumerate(views):
        if i == views.index(base): continue
        if v["y"] + v["h"] <= base["y"] + 5 and abs((v["x"] + v["w"] / 2) - (base["x"] + base["w"] / 2)) < base["w"]:
            mapping["top (hint)"] = i
        elif v["x"] >= base["x"] + base["w"] - 5:
            mapping["side (hint)"] = i
    return {"note": "Hint only, assumes third-angle projection. Confirm the projection symbol on the drawing.", "mapping": mapping}


def suggest_part_type(circles, rects, views, size, notes_info=None):
    h, w = size
    if notes_info and notes_info.get("part_title"):
        pt = str(notes_info["part_title"]).upper()
        if any(k in pt for k in ("CENTRAL PIN", "STEPPED PIN", "PIVOT PIN", "DOWEL PIN", "SHAFT", "AXLE", "SPINDLE")):
            return {"part_type": "shaft", "reason": f"Drawing Title Block identifies part as {notes_info['part_title']} - rotational stepped shaft / pin"}
        if "PIN" in pt:
            return {"part_type": "pin", "reason": f"Drawing Title Block identifies part as {notes_info['part_title']} - machined / tapered pin"}
        if "HEX NUT" in pt:
            return {"part_type": "hex_nut", "reason": "Drawing Title Block identifies part as HEX NUT"}
        if "BRACKET" in pt:
            return {"part_type": "bracket", "reason": "Drawing Title Block identifies part as BRACKET"}

    # Check if there are concentric circles (ring/washer/cylinder) that are larger than any detected rectangle
    if len(circles) >= 2:
        c0 = circles[0]
        concentric = [c for c in circles[1:] if math.hypot(c["cx"] - c0["cx"], c["cy"] - c0["cy"]) < max(15, c0["r_px"] * 0.12)]
        if concentric and (not rects or (np.pi * c0["r_px"] ** 2) > rects[0]["w"] * rects[0]["h"] * 0.5):
            return {"part_type": "cylinder", "reason": f"Concentric circles detected (outer r={c0['r_px']} px, inner r={concentric[0]['r_px']} px) - circular ring / hollow cylinder"}

    # stepped shaft: rectangles sitting side by side (right edge of one = left edge of next)
    srt = sorted(rects, key=lambda r: r["x"])
    best = []
    for i in range(len(srt)):
        chain = [srt[i]]
        for r in srt[i + 1:]:
            last = chain[-1]
            if abs(r["x"] - (last["x"] + last["w"])) < 14 and r["y"] + r["h"] > last["y"] and r["y"] < last["y"] + last["h"]:
                chain.append(r)
        if len(chain) > len(best):
            best = chain
    if len(best) >= 2:
        return {"part_type": "shaft", "reason": f"{len(best)} rectangles side by side along one axis - stepped shaft profile"}
    if rects:
        r = rects[0]
        ar = max(r["w"], r["h"]) / max(1, min(r["w"], r["h"]))
        inner = [c for c in circles if r["x"] < c["cx"] < r["x"] + r["w"] and r["y"] < c["cy"] < r["y"] + r["h"]]
        if ar >= 3.5 and not inner:
            return {"part_type": "shaft", "reason": f"Long narrow rectangle (aspect {ar:.1f}:1) with no holes inside"}
        if inner:
            return {"part_type": "plate", "reason": f"Rectangle containing {len(inner)} circle(s) - looks like a plate with holes"}
        return {"part_type": "plate", "reason": "Dominant rectangle"}
    if circles:
        return {"part_type": "cylinder", "reason": "Circles without a dominant rectangle"}
    return {"part_type": None, "reason": "No clear geometry detected - choose the part type manually"}


def recognise(gray, binary, notes_zones=None, drawing_zones=None, user_has_drawing_roi=False, notes_info=None):
    masked_bin = _apply_zone_mask(binary, notes_zones=notes_zones, drawing_zones=drawing_zones, user_has_drawing_roi=user_has_drawing_roi)
    circles = detect_circles(gray, masked_bin)
    rects = detect_rectangles(masked_bin)
    views = detect_view_regions(masked_bin)
    lines = detect_lines(masked_bin)
    holes = []
    if rects:
        r = rects[0]
        holes = [c for c in circles if r["x"] < c["cx"] < r["x"] + r["w"] and r["y"] < c["cy"] < r["y"] + r["h"]]
    extra = []
    ml_status = "not_configured"
    ml_source = "opencv"
    ml_error = None

    from .yolo_client import default_client
    if default_client.is_configured():
        ml_source = "huggingface"
        try:
            extra.extend(default_client.detect(gray))
            ml_status = "ok"
        except Exception as err:
            import logging
            logging.getLogger("nanvi.recognition").warning(f"Remote Hugging Face YOLO inference failed: {err}")
            ml_status = "error"
            ml_error = str(err)
    elif DETECTORS:
        ml_source = "local"
        try:
            for d in DETECTORS:
                extra += d(gray)
            ml_status = "ok"
        except Exception as err:
            import logging
            logging.getLogger("nanvi.recognition").warning(f"Local YOLO detector failed: {err}")
            ml_status = "error"
            ml_error = str(err)

    return {
        "circles": circles, "rectangles": rects, "lines": lines, "views": views,
        "layout_hint": layout_hint(views), "hole_candidates": len(holes),
        "suggestion": suggest_part_type(circles, rects, views, gray.shape, notes_info=notes_info),
        "ml_detections": extra,
        "ml_status": ml_status,
        "ml_source": ml_source,
        "ml_error": ml_error,
        "units_note": "All values here are PIXELS in the image. They are never used as millimetres.",
    }
