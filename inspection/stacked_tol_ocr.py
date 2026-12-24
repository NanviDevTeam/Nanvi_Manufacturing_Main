"""Geometric stacked-tolerance crop re-reader for 2D engineering drawings.

Single-line OCR recognizers (CRNN / RapidOCR) flatten two-row stacked
superscript/subscript tolerances (e.g. ``3.5 0/-0.1``, ``Ø22 -0.09/-0.15``,
``3x6 +0.20/+0.05``) into garbled strings such as ``3.5.8.1``, ``22:0:9``,
``3x68:89``, or ``( 22:8:1g )``.

This module splits any suspect crop into three single-line strips using purely
geometric ink projection:
  1. Left nominal strip (with vector ``Ø`` circle+slash recovery)
  2. Top-right upper tolerance strip (with geometric ``+`` / ``-`` sign check)
  3. Bottom-right lower tolerance strip (with geometric ``+`` / ``-`` sign check)

Each strip is recognized independently via ``_run_rapidocr_rec_only``, validated
strictly (``upper >= lower``, clean numeric parse, zero ``unparsed suffix``), and
recombined into standard notation. If any check fails, it returns ``None`` so
the caller keeps the original item flagged for human review (zero guessing).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Sequence

import cv2
import numpy as np

from inspection.parser import parse_dimension

logger = logging.getLogger(__name__)

_STACKED_ARTIFACT_RE = re.compile(
    r"(?:"
    r"\d\s*:\s*[0-9A-Za-z]"  # e.g. 22:0:9, 3x68:89, 22:8:1g
    r"|\d\.\d+\.\d+"  # e.g. 3.5.8.1, 67.0.2
    r"|\.\d\.\d"  # e.g. .8.1
    r")",
)


def looks_like_stacked_tol_artifact(
    text: str,
    parsed: dict[str, Any] | None = None,
) -> bool:
    """Return True if an OCR callout likely contains a flattened stacked tolerance."""
    s = str(text or "").strip()
    if not s or not any(ch.isdigit() for ch in s):
        return False
    # Ignore ratios / scales like 1:2, 3:1, timestamps, and dates
    if re.fullmatch(r"\d+\s*:\s*\d+", s) or re.match(r"^(?:SCALE|DATE|REV)\b", s, re.I):
        return False
    if _STACKED_ARTIFACT_RE.search(s):
        return True
    if parsed is not None:
        note = str(parsed.get("note") or "")
        m_suf = re.search(r"unparsed suffix:\s*([^;]+)", note, re.I)
        if m_suf:
            suf = m_suf.group(1).strip()
            if re.search(r"[:\d]", suf):
                return True
    return False


def _strip_long_hlines(gray_up: np.ndarray) -> np.ndarray:
    """Erase long thin horizontal dimension/leader lines and full-height extension lines."""
    _, inv = cv2.threshold(gray_up, 200, 255, cv2.THRESH_BINARY_INV)
    h, w = inv.shape[:2]
    out = gray_up.copy()
    k_h = max(25, int(round(w * 0.52)))
    hlines = cv2.morphologyEx(
        inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_h, 1))
    )
    if np.any(hlines):
        hlines = cv2.dilate(hlines, np.ones((3, 1), np.uint8))
        out[hlines > 0] = 255
    # Only strip vertical lines spanning >= 85% of the entire padded crop height (never digits like '1')
    k_v = max(30, int(round(h * 0.85)))
    vlines = cv2.morphologyEx(
        inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_v))
    )
    if np.any(vlines):
        vlines = cv2.dilate(vlines, np.ones((1, 3), np.uint8))
        out[vlines > 0] = 255
    return out


def _is_paren_glyph(bin_glyph: np.ndarray, side: str, full_h: int) -> bool:
    """True only for narrow curved ``(`` or ``)`` glyphs, never digits or balloon caps."""
    gh, gw = bin_glyph.shape[:2]
    if gh < 0.62 * full_h or gw < 3:
        return False
    aspect = gw / float(max(1, gh))
    fill = float(bin_glyph.mean())
    if aspect > 0.36 or fill > 0.68:
        return False

    def _row_cx(y0: int, y1: int) -> float:
        xs = np.where(bin_glyph[y0:y1, :] > 0)[1]
        return float(xs.mean()) if len(xs) > 0 else -1.0

    edge_h = max(2, gh // 5)
    t_cx = _row_cx(0, edge_h)
    m_cx = _row_cx(int(gh * 0.35), int(gh * 0.65))
    b_cx = _row_cx(gh - edge_h, gh)
    if t_cx < 0.0 or m_cx < 0.0 or b_cx < 0.0:
        return False
    bow = ((t_cx + b_cx) / 2.0) - m_cx
    min_bow = max(1.8, 0.16 * gw)
    if side == "L":
        return bow >= min_bow
    return (-bow) >= min_bow


def _trim_outer_edges(
    bin_m: np.ndarray,
    gray_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Strip solid black balloon endcaps and detect outer ``(`` / ``)`` reference parens."""
    has_l = False
    has_r = False
    c_p = bin_m.sum(axis=0)
    xs = np.where(c_p > 0)[0]
    if len(xs) == 0:
        return bin_m, gray_m, False, False
    bin_m = bin_m[:, int(xs[0]) : int(xs[-1]) + 1]
    gray_m = gray_m[:, int(xs[0]) : int(xs[-1]) + 1]
    h_, w_ = bin_m.shape[:2]

    c_p = bin_m.sum(axis=0)
    runs: list[tuple[int, int]] = []
    in_r = False
    s = 0
    for c in range(w_):
        if c_p[c] > 0 and not in_r:
            s = c
            in_r = True
        elif c_p[c] == 0 and in_r:
            runs.append((s, c))
            in_r = False
    if in_r:
        runs.append((s, w_))

    while len(runs) >= 2:
        rx0, rx1 = runs[0]
        g = bin_m[:, rx0:rx1]
        ys_g = np.where(g.sum(axis=1) > 0)[0]
        if len(ys_g) == 0:
            runs.pop(0)
            continue
        gt = g[int(ys_g[0]) : int(ys_g[-1]) + 1, :]
        # Only drop full-height dark balloon endcaps, never short digits like '1'
        if gt.shape[0] >= 0.72 * h_ and float(gt.mean()) > 0.72 and (rx1 - rx0) <= 0.22 * w_:
            runs.pop(0)
            continue
        if _is_paren_glyph(gt, "L", h_):
            has_l = True
            runs.pop(0)
            continue
        break

    while len(runs) >= 2:
        rx0, rx1 = runs[-1]
        g = bin_m[:, rx0:rx1]
        ys_g = np.where(g.sum(axis=1) > 0)[0]
        if len(ys_g) == 0:
            runs.pop()
            continue
        gt = g[int(ys_g[0]) : int(ys_g[-1]) + 1, :]
        # Only drop full-height dark balloon endcaps, never short digits like '1'
        if gt.shape[0] >= 0.72 * h_ and float(gt.mean()) > 0.72 and (rx1 - rx0) <= 0.22 * w_:
            runs.pop()
            continue
        if _is_paren_glyph(gt, "R", h_):
            has_r = True
            runs.pop()
            continue
        break

    if not runs:
        return bin_m, gray_m, has_l, has_r
    lx, rx = runs[0][0], runs[-1][1]
    return bin_m[:, lx:rx], gray_m[:, lx:rx], has_l, has_r


def _classify_leading_sign(gray_strip: np.ndarray) -> str:
    """Classify the leftmost small sign component in a tolerance strip as ``'+'``, ``'-'``, or ``''``."""
    if gray_strip is None or gray_strip.size == 0:
        return ""
    inv = (gray_strip < 205).astype(np.uint8)
    h, w = inv.shape[:2]
    if h < 8 or w < 8:
        return ""
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    dig_hs = [
        int(stats[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, num)
        if int(stats[i, cv2.CC_STAT_AREA]) >= 15
    ]
    if not dig_hs:
        return ""
    max_dh = max(dig_hs)

    cands: list[tuple[int, int, int, int, int, int]] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 10:
            continue
        cx = int(stats[i, cv2.CC_STAT_LEFT])
        cy = int(stats[i, cv2.CC_STAT_TOP])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        cands.append((cx, cy, cw, ch, area, i))
    if not cands:
        return ""
    cands.sort(key=lambda c: c[0])
    cx, cy, cw, ch, _, idx = cands[0]

    # Reject if it's already tall like a digit or sits down at the baseline like a decimal point
    if ch > 0.72 * max_dh or cw > 0.90 * max_dh:
        return ""
    cy_mid = cy + ch / 2.0
    if not (0.18 * h <= cy_mid <= 0.78 * h):
        return ""

    patch = (lbl[cy : cy + ch, cx : cx + cw] == idx).astype(np.uint8)
    aspect = cw / float(max(1, ch))
    # '-' is a short wide horizontal bar (never tall like '+', never at baseline like '.')
    if aspect >= 1.25 and ch <= 0.34 * max_dh:
        return "-"
    # '+' is a taller cross with strong ink along both center row and center column
    if 0.45 <= aspect <= 1.48 and ch >= 0.32 * max_dh:
        r0, r1 = max(0, ch // 2 - 2), min(ch, ch // 2 + 3)
        c0, c1 = max(0, cw // 2 - 2), min(cw, cw // 2 + 3)
        mid_row_max = float(patch[r0:r1, :].mean(axis=1).max())
        mid_col_max = float(patch[:, c0:c1].mean(axis=0).max())
        if mid_row_max >= 0.65 and mid_col_max >= 0.65:
            return "+"
    # Fallback for slightly square anti-aliased '-' bar (height <= 0.28 * max_dh, solid fill)
    if ch <= 0.28 * max_dh and float(patch.mean()) >= 0.60 and aspect >= 1.10:
        return "-"
    return ""


def _has_leading_phi(gray_nom: np.ndarray) -> bool:
    """Detect a vector-drawn ``Ø`` (circle with diagonal slash = 2+ interior holes) on the left of a nominal strip."""
    if gray_nom is None or gray_nom.size == 0:
        return False
    inv = (gray_nom < 195).astype(np.uint8)
    h, w = inv.shape[:2]
    cnts, hier = cv2.findContours(inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return False
    h_arr = hier[0]
    for i, c in enumerate(cnts):
        if int(h_arr[i][3]) != -1:
            continue
        cx, _, cw, ch = cv2.boundingRect(c)
        if cx > 0.34 * w or ch < 0.45 * h or cw < 10:
            continue
        aspect = cw / float(max(1, ch))
        if not (0.55 <= aspect <= 1.38):
            continue
        ch_idx = int(h_arr[i][2])
        holes = 0
        while ch_idx != -1:
            if cv2.contourArea(cnts[ch_idx]) >= 14.0:
                holes += 1
            ch_idx = int(h_arr[ch_idx][0])
        if holes >= 2:
            return True
    return False


def _ocr_single_strip(arr: np.ndarray) -> tuple[str, float, np.ndarray]:
    """Tight-crop, normalize height to ~48px, pad with white border, and run RapidOCR rec-only."""
    from inspection.ingest import _run_rapidocr_rec_only

    if arr is None or arr.size == 0:
        return "", 0.0, arr
    ys = np.where((arr < 195).sum(axis=1) > 0)[0]
    xs = np.where((arr < 195).sum(axis=0) > 0)[0]
    if len(xs) == 0 or len(ys) == 0:
        return "", 0.0, arr
    tight = arr[int(ys[0]) : int(ys[-1]) + 1, int(xs[0]) : int(xs[-1]) + 1]
    sc = max(1.0, min(3.0, 48.0 / float(max(1, tight.shape[0]))))
    t_up = (
        cv2.resize(tight, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        if sc > 1.05
        else tight
    )
    pad_arr = cv2.copyMakeBorder(t_up, 18, 18, 22, 22, cv2.BORDER_CONSTANT, value=255)
    res = _run_rapidocr_rec_only(
        cv2.cvtColor(pad_arr, cv2.COLOR_GRAY2BGR), use_crop_cache=False
    )
    if not res:
        return "", 0.0, tight
    return str(res[0][0]).strip(), float(res[0][1]), tight


def _clean_nominal_text(raw_nom: str, has_phi: bool) -> str | None:
    """Normalize OCR nominal text (e.g. ``_22`` with phi -> ``Ø22``, ``3x6`` -> ``3x6``)."""
    s = re.sub(r"\s+", "", str(raw_nom or "")).replace(",", ".")
    if not s:
        return None
    # Strip garbage lead symbols OCR produces for Ø (e.g. '_22', 'L22', 'D22', 'Q22', 'φ22', '|22')
    if has_phi:
        s = re.sub(r"^[_|\\/*LQDØø⌀∅ΦφOo]+(?=\d)", "", s)
        # OCR often transcribes vector 'Ø' as a leading '0' directly before a non-zero digit (e.g. '08.1' -> '8.1')
        s = re.sub(r"^0(?=[1-9]\d*(?:\.\d+)?$)", "", s)
        # Preserve optional qty prefix like '2x' or '4X'
        m_q = re.match(r"^(\d+[xX×])[_|\\/*LQDØø⌀∅ΦφOo]+(\d+(?:\.\d+)?)$", s)
        if m_q:
            num_q = re.sub(r"^0(?=[1-9]\d*(?:\.\d+)?$)", "", m_q.group(2))
            return f"{m_q.group(1)}Ø{num_q}"
        if re.fullmatch(r"\d+(?:\.\d+)?", s):
            return f"Ø{s}"
        return None
    s = s.replace("×", "x").replace("X", "x")
    s = s.replace("O", "0").replace("o", "0")
    s = re.sub(r"^[_|]+", "", s)
    if re.fullmatch(r"(?:\d+x)?(?:[ØR])?\d+(?:\.\d+)?", s):
        return s
    return None


def _clean_tol_text(raw_tol: str, geom_sign: str) -> tuple[str, float] | None:
    """Normalize a single tolerance line and attach geometric sign if OCR dropped/mangled it."""
    s = re.sub(r"\s+", "", str(raw_tol or "")).replace(",", ".")
    if not s:
        return None
    # OCR frequently reads '+' as '*', 't', '·', or drops it
    ocr_sign = ""
    if s[0] in ("+", "-"):
        ocr_sign = s[0]
        s = s[1:]
    elif s[0] in ("*", "·", ":", ";", "~", "±"):
        ocr_sign = ""
        s = s[1:]
    s = s.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1").replace("|", "1")
    if not re.fullmatch(r"\d+(?:\.\d+)?", s):
        return None
    try:
        mag = float(s)
    except ValueError:
        return None
    if mag > 50.0:
        return None
    # Trust explicit geometric sign when OCR dropped/mangled it; prefer OCR '-' if OCR clearly read '-'
    if ocr_sign == "-":
        sign = "-"
    elif geom_sign in ("+", "-"):
        sign = geom_sign
    elif ocr_sign == "+":
        sign = "+"
    else:
        sign = "+" if mag > 0.0 else ""
    if mag == 0.0:
        return "0", 0.0
    signed_val = mag if sign == "+" else -mag
    return f"{sign}{s}", signed_val


def _try_orientation(
    sub_gray: np.ndarray,
    *,
    is_ref_hint: bool,
    default_unit: str,
    general_tolerance: Any,
    orientation_deg: int,
) -> dict[str, Any] | None:
    up = cv2.resize(sub_gray, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    cl = _strip_long_hlines(up)
    inv = (cl < 195).astype(np.uint8)
    row_proj = inv.sum(axis=1)
    bands: list[tuple[int, int, int]] = []
    in_b = False
    s = 0
    for r in range(len(row_proj)):
        if row_proj[r] >= 3 and not in_b:
            s = r
            in_b = True
        elif row_proj[r] < 3 and in_b:
            bands.append((s, r, int(row_proj[s:r].sum())))
            in_b = False
    if in_b:
        bands.append((s, len(row_proj), int(row_proj[s:].sum())))
    if not bands:
        return None

    main = max(bands, key=lambda b: b[2])
    inv = inv[main[0] : main[1], :]
    cl = cl[main[0] : main[1], :]
    inv2, cl2, has_l, has_r = _trim_outer_edges(inv, cl)
    h2, w2 = inv2.shape[:2]
    if h2 < 24 or w2 < 48:
        return None

    # Find column split between single-row nominal (left) and stacked 2-row tolerance (right)
    split: tuple[int, int] | None = None
    for sx in range(int(w2 * 0.22), int(w2 * 0.78)):
        if int(inv2[:, sx].sum()) > 1:
            continue
        right = inv2[:, sx:]
        r_rows = right.sum(axis=1)
        m0, m1 = int(h2 * 0.28), int(h2 * 0.72)
        mid_rows = r_rows[m0:m1]
        if mid_rows.size == 0 or int(mid_rows.min()) > 2:
            continue
        gap_y = int(np.argmin(mid_rows)) + m0
        top_ink = int(r_rows[:gap_y].sum())
        bot_ink = int(r_rows[gap_y + 1 :].sum())
        if top_ink >= 40 and bot_ink >= 40 and int(inv2[:, max(0, sx - 6) : sx].sum()) > 0:
            left_mid = inv2[:, :sx].sum(axis=1)[int(h2 * 0.35) : int(h2 * 0.65)]
            if left_mid.size > 0 and int(left_mid.min()) > 3:
                split = (sx, gap_y)
                break
    if split is None:
        return None

    sx, gy = split
    # Advance right edge past empty white gap columns so nominal edge never bleeds into tolerance strip
    rx_start = sx
    while rx_start < w2 - 4 and int(inv2[:, rx_start].sum()) <= 1:
        rx_start += 1

    nom_raw, nom_c, nom_g = _ocr_single_strip(cl2[:, :sx])
    top_raw, top_c, top_g = _ocr_single_strip(cl2[: gy + 1, rx_start:])
    bot_raw, bot_c, bot_g = _ocr_single_strip(cl2[gy:, rx_start:])
    if not nom_raw or not top_raw or not bot_raw:
        return None
    if min(nom_c, top_c, bot_c) < 0.55:
        return None

    phi = _has_leading_phi(nom_g)
    nom_clean = _clean_nominal_text(nom_raw, phi)
    if not nom_clean:
        return None

    top_sign_geom = _classify_leading_sign(top_g)
    bot_sign_geom = _classify_leading_sign(bot_g)
    top_res = _clean_tol_text(top_raw, top_sign_geom)
    bot_res = _clean_tol_text(bot_raw, bot_sign_geom)
    if top_res is None or bot_res is None:
        return None

    top_s, top_v = top_res
    bot_s, bot_v = bot_res
    # In engineering drawings upper deviation must be strictly >= lower deviation
    if top_v < bot_v - 1e-9:
        return None
    if abs(top_v - bot_v) < 1e-9:
        return None

    top_fmt = "+0" if top_s == "0" else top_s
    bot_fmt = "0" if bot_s == "0" else bot_s
    core_txt = f"{nom_clean} {top_fmt}/{bot_fmt}"
    is_ref = bool(is_ref_hint or (has_l and has_r))
    full_txt = f"({core_txt})" if is_ref else core_txt

    parsed = parse_dimension(
        full_txt, default_unit=default_unit, general_tolerance=general_tolerance
    )
    if parsed is None or parsed.get("nominal") is None:
        return None
    if "unparsed suffix" in str(parsed.get("note") or "").lower():
        return None
    if parsed.get("tol_plus") is None and parsed.get("tol_minus") is None:
        # Reference dims still keep parsed limits when explicit tolerance was supplied
        if not is_ref:
            return None

    eff_conf = round(min(0.98, (nom_c + top_c + bot_c) / 3.0), 4)
    return {
        "text": full_txt,
        "parsed": parsed,
        "confidence": eff_conf,
        "orientation_deg": orientation_deg,
        "is_reference": is_ref,
        "has_phi": phi,
        "parts": {"nom": nom_clean, "top": top_s, "bot": bot_s},
        "source": "stacked_tol_crop_ocr",
    }


def read_stacked_tolerance_crop(
    gray: np.ndarray,
    bbox: Sequence[int | float],
    *,
    raw_text: str = "",
    default_unit: str = "mm",
    general_tolerance: Any = None,
    pad: int = 8,
) -> dict[str, Any] | None:
    """Re-read a suspect single-line OCR dimension crop as nominal + stacked upper/lower tolerance."""
    if gray is None or getattr(gray, "size", 0) == 0 or len(bbox) < 4:
        return None
    img_h, img_w = gray.shape[:2]
    bx, by, bw, bh = [int(round(float(v))) for v in bbox[:4]]
    if bw < 12 or bh < 12:
        return None

    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(img_w, bx + bw + pad)
    y1 = min(img_h, by + bh + pad)
    sub = gray[y0:y1, x0:x1]
    if sub.size == 0 or min(sub.shape[:2]) < 12:
        return None

    s_raw = str(raw_text or "").strip()
    is_ref_hint = s_raw.startswith("(") and s_raw.endswith(")")

    orientations: list[tuple[int, np.ndarray]]
    if bh > int(round(bw * 1.15)):
        orientations = [
            (90, cv2.rotate(sub, cv2.ROTATE_90_CLOCKWISE)),
            (270, cv2.rotate(sub, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ]
    else:
        orientations = [(0, sub)]

    for deg, oriented in orientations:
        try:
            res = _try_orientation(
                oriented,
                is_ref_hint=is_ref_hint,
                default_unit=default_unit,
                general_tolerance=general_tolerance,
                orientation_deg=deg,
            )
            if res is not None:
                return res
        except Exception as exc:
            logger.debug("Stacked-tolerance crop OCR failed (deg=%d): %s", deg, exc)
    return None
