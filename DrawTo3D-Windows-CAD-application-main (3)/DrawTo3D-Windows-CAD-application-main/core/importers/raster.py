"""Scanned drawings: picture -> the same lines, arcs and text a vector PDF would give.

Text is read twice.  Windows' text recognition reads the sheet; then every character is compared with
all others on the sheet (a drawing uses one lettering), which fills in what the first pass skipped and
exposes misread digits.  Where the two readings differ, the text carries a ``doubt``.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from core.importers import ocr, trace
from core.models.drawing import Page, TextSpan

log = logging.getLogger(__name__)
GRID = (20, 14)  # glyph picture, rows x columns
DIGIT = set("0123456789")
FIXED = {"Ø", "±"}  # told by their shape alone
NUMBER = re.compile(r"^[ØR]?\d+[.,]\d+°?$")


@dataclass
class Glyph:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1
    ident: int  # component number
    pic: np.ndarray
    holes: int
    label: str = ""
    sure: float = 0.0  # 0..1
    first: str = ""  # what the first reading said
    parts: tuple[int, ...] = ()  # components, where a character has more than one

    @property
    def h(self):
        return self.box[3] - self.box[1]

    @property
    def w(self):
        return self.box[2] - self.box[0]

    @property
    def cx(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self):
        return (self.box[1] + self.box[3]) / 2


@dataclass
class Row:
    glyphs: list[Glyph]
    cap: float  # height of a capital / digit
    small: list[Glyph] = field(default_factory=list)  # dots, degree signs, dashes


def _grain(g: np.ndarray, paper: int) -> float:
    """Standard deviation of the paper, from its dark side: white is often cut off at 255."""
    below = paper - g[::5, ::7].astype(np.int16)
    grain = below[(below > 0) & (below < 60)]
    return 1.4826 * float(np.median(grain)) if len(grain) > 0.15 * below.size else 0.0


def binarise(gray: np.ndarray) -> np.ndarray:
    """Ink mask.  Each stroke is cut at half of its own darkness, so faint hairlines survive next to bold
    outlines and neither grows; uneven paper is levelled first."""
    g = gray
    sample = g[::5, ::7]
    levels = np.bincount(sample.ravel(), minlength=256)
    paper = int(levels[96:].argmax()) + 96 if levels[96:].sum() > 0.4 * sample.size else int(levels.argmax())
    if paper < 96:  # white lines on dark: turn it round
        g, paper = 255 - g, 255 - paper
        sample = 255 - sample
    if (np.count_nonzero(levels) > 2) and float(np.mean(sample < paper - 18)) > 0.25:
        low = ndi.uniform_filter(ndi.maximum_filter(g[::8, ::8], size=9).astype(np.float32), size=15)
        bg = np.asarray(Image.fromarray(low).resize(g.shape[::-1], Image.BILINEAR))
        g = np.clip(g * (245.0 / np.maximum(bg, 60)), 0, 255).astype(np.uint8)
        paper = 245
    dark = np.where(g < paper, paper - np.minimum(g, paper), 0).astype(np.uint8)
    noise = _grain(g, paper)
    if noise > 6:  # smooth a grainy scan, so that pale hairlines still stand out
        g = ndi.gaussian_filter(g, 0.8)
        dark = np.where(g < paper, paper - np.minimum(g, paper), 0).astype(np.uint8)
        noise = max(_grain(g, paper), 0.35 * noise)
    peak = ndi.maximum_filter(dark, size=5)
    floor = int(max(0.09 * paper, 5 * noise))
    return (dark > floor) & (dark >= (peak >> 1))


# ----------------------------------------------------------------------------- characters
def _picture(m: np.ndarray) -> np.ndarray:
    im = Image.fromarray((m * 255).astype(np.uint8)).resize((GRID[1], GRID[0]), Image.BOX)
    return ndi.gaussian_filter(np.asarray(im, np.float32) / 255, 0.6).ravel()


def _holes(m: np.ndarray) -> tuple[int, list[tuple[float, float, int]]]:
    lab, n = ndi.label(~np.pad(m, 1))
    if n < 2:
        return 0, []
    out = []
    for k in range(1, n + 1):
        if k == lab[0, 0]:
            continue
        ys, xs = np.nonzero(lab == k)
        if len(ys) > 0.01 * m.size:
            out.append((xs.mean() / m.shape[1], ys.mean() / m.shape[0], len(ys)))
    return len(out), out


def _is_diameter(m: np.ndarray, holes) -> bool:
    """Ø: a ring cut by a slanted stroke, so two like openings side by side along the other diagonal."""
    if len(holes) != 2 or not 0.5 < m.shape[1] / m.shape[0] < 1.4:
        return False
    (x0, y0, a), (x1, y1, b) = sorted(holes)
    return min(a, b) > 0.5 * max(a, b) and x1 - x0 > 0.15 and y1 - y0 > 0.08


def _hairline(boxes, size, mm: float) -> int:
    """Pixels to thicken the lettering by, so that its strokes are about a tenth of its height."""
    h = np.array([o[0].stop - o[0].start for o in boxes], float)
    w = np.array([o[1].stop - o[1].start for o in boxes], float)
    ok = (h * mm > 1.5) & (h * mm < 9) & (w > 0.35 * h) & (w < 1.1 * h)
    if ok.sum() < 8:
        return 0
    stroke = size[1:][ok] / (1.4 * (h[ok] + w[ok]))
    thin = stroke / h[ok] < 0.06
    if thin.mean() < 0.5:
        return 0
    return int(np.clip(round(float(np.median((0.1 * h[ok] - stroke)[thin])) / 2), 0, 4))


def characters(lab: np.ndarray, boxes, mm: float, grow: int = 0) -> list[Glyph]:
    out = []
    box = np.ones((3, 3), bool)
    for i, o in enumerate(boxes, 1):
        h, w = o[0].stop - o[0].start, o[1].stop - o[1].start
        if not (0.12 <= max(h, w) * mm <= 9.0):
            continue
        m = lab[o] == i
        n, holes = _holes(m) if min(h, w) > 4 else (0, [])
        pic = ndi.binary_dilation(np.pad(m, grow), box, iterations=grow) if grow else m
        g = Glyph((o[1].start, o[0].start, o[1].stop, o[0].stop), i, _picture(pic), n)
        if _is_diameter(m, holes):
            g.label, g.sure = "Ø", 0.95
        out.append(g)
    return out


def _plus_minus(glyphs: list[Glyph]) -> list[Glyph]:
    """A cross with a bar of the same width under it is one character."""
    bars = [g for g in glyphs if g.w > 3 * g.h and g.w >= 6]
    crosses = [g for g in glyphs if g.w >= 6 and 0.75 < g.w / g.h < 1.33 and g.holes == 0 and _is_cross(g.pic)]
    gone, out = set(), []
    for c in crosses:
        for b in bars:
            if abs(b.cx - c.cx) < 0.15 * c.w and 0.75 < b.w / c.w < 1.33 and -1 <= b.box[1] - c.box[3] < 0.5 * c.h:
                box = (min(b.box[0], c.box[0]), c.box[1], max(b.box[2], c.box[2]), b.box[3])
                out.append(Glyph(box, c.ident, c.pic, 0, label="±", sure=1.0, parts=(c.ident, b.ident)))
                gone |= {id(b), id(c)}
                break
    return [g for g in glyphs if id(g) not in gone] + out


def _is_cross(pic: np.ndarray) -> bool:
    p = pic.reshape(GRID)
    corners = np.mean([p[:5, :3], p[:5, -3:], p[-5:, :3], p[-5:, -3:]])
    return corners < 0.12 and p[9:11].max(0).min() > 0.2 and p[:, 6:8].max(1).min() > 0.2


def rows_of(glyphs: list[Glyph], mm: float) -> list[Row]:
    """Characters of like height side by side."""
    tall = sorted((g for g in glyphs if 1.2 <= g.h * mm <= 9.0 and g.w < 1.6 * g.h), key=lambda g: g.box[0])
    rest = [g for g in glyphs if max(g.h, g.w) * mm < 4.5]
    rows: list[Row] = []
    live: list[Row] = []
    for g in tall:
        best = None
        for r in live:
            last = r.glyphs[-1]
            gap = g.box[0] - last.box[2]
            tol = 0.28 if g.label in FIXED or last.label in FIXED else 0.16
            if (
                -0.3 * r.cap < gap < 1.75 * r.cap
                and abs(g.cy - last.cy) < tol * r.cap
                and (0.6 if g.label == "±" else 0.8) < g.h / r.cap < (1.6 if g.label == "Ø" else 1.25)
            ):
                if best is None or gap < best[0]:
                    best = (gap, r)
        if best:
            r = best[1]
            r.glyphs.append(g)
            r.cap = float(np.median([q.h for q in r.glyphs if q.label not in FIXED] or [r.cap]))
        else:
            r = Row([g], g.h)
            rows.append(r)
            live.append(r)
        live = [r for r in live if g.box[0] - r.glyphs[-1].box[2] < 12 / mm]
    # a degree sign or a small letter next to bigger ones belongs to their row
    big = [r for r in rows if len(r.glyphs) > 1 or r.glyphs[0].label != "Ø"]

    def beside(r):
        g = r.glyphs[0]
        return len(r.glyphs) == 1 and any(
            g.h < 0.6 * q.cap
            and q.glyphs[0].box[0] - 0.8 * q.cap < g.cx < q.glyphs[-1].box[2] + 0.8 * q.cap
            and abs(g.cy - q.glyphs[-1].cy) < 0.75 * q.cap
            for q in big
        )

    rows = [r for r in rows if not beside(r)]
    if not rows:
        return rows
    taken = {id(g) for r in rows for g in r.glyphs}
    x0 = np.array([r.glyphs[0].box[0] for r in rows])
    x1 = np.array([r.glyphs[-1].box[2] for r in rows])
    cy = np.array([np.median([g.cy for g in r.glyphs]) for r in rows])
    cap = np.array([r.cap for r in rows])
    for g in rest:
        if id(g) in taken:
            continue
        hit = np.flatnonzero(
            (g.cx > x0 - 0.8 * cap) & (g.cx < x1 + 0.8 * cap) & (g.h < 0.62 * cap) & (np.abs(g.cy - cy) < 0.75 * cap)
        )
        if len(hit):
            rows[min(hit, key=lambda i: abs(g.cy - cy[i]))].small.append(g)
    return rows


def _learn(rows: list[Row], words: list[ocr.Word]) -> None:
    """First reading: give each character the letter Windows read there, where the counts agree."""
    if not words:
        return
    W = np.array([(w.x0, w.y0, w.x1, w.y1) for w in words])
    for r in rows:
        y = float(np.median([g.cy for g in r.glyphs]))
        for i in np.flatnonzero((W[:, 1] < y) & (W[:, 3] > y) & (W[:, 2] > r.glyphs[0].box[0]) & (W[:, 0] < r.glyphs[-1].box[2])):
            text = re.sub(r"[.,:;'\"°\-_*·•]", "", words[i].text)
            inside = [g for g in r.glyphs if W[i, 0] - 2 <= g.cx <= W[i, 2] + 2]
            if len(inside) == len(text) and (W[i, 3] - W[i, 1]) < 1.8 * r.cap:
                number = bool(NUMBER.match(words[i].text)) or text.isdigit() and len(text) > 1
                for g, c in zip(inside, text, strict=True):
                    if g.label not in FIXED:
                        g.first = c if c in DIGIT and not number and len(text) < 2 else ("#" + c if number else c)


def _vote(rows: list[Row]) -> None:
    """Second reading: every character is labelled by its look-alikes on the sheet, never by itself."""
    gl = [g for r in rows for g in r.glyphs if g.label not in FIXED]
    if not gl:
        return
    P = np.array([g.pic for g in gl])
    shape = np.array([[math.log(g.w / g.h), 0.25 * g.holes] for g in gl], np.float32)
    F = np.c_[P - P.mean(1, keepdims=True), 1.5 * shape]
    known = np.array([bool(g.first) for g in gl])
    if known.sum() < 4:
        return
    K = np.flatnonzero(known)
    labels = np.array([gl[i].first.lstrip("#").upper() for i in K])
    weight = np.array([2.0 if gl[i].first.startswith("#") else 1.0 for i in K])
    for lo in range(0, len(gl), 512):
        A = F[lo : lo + 512]
        D = np.sqrt(np.maximum((A**2).sum(1)[:, None] + (F[K] ** 2).sum(1)[None] - 2 * A @ F[K].T, 0))
        for k in range(len(A)):
            i = lo + k
            d = D[k].copy()
            d[K == i] = np.inf
            near = np.argsort(d)[:9]
            near = near[d[near] < max(1.35 * d[near[0]], 0.8)]
            if d[near[0]] > 3.2:
                continue
            score: dict[str, float] = {}
            for j in near:
                score[labels[j]] = score.get(labels[j], 0) + weight[j] / (0.3 + d[j]) ** 2
            c = max(score, key=score.get)
            gl[i].label = c
            gl[i].sure = score[c] / sum(score.values()) * min(1.0, 2.2 / max(float(d[near[0]]), 1e-6))


LOOKS_LIKE = {"O": "0", "I": "1", "L": "1", "|": "1", "Z": "2", "S": "5", "B": "8", "Q": "0", "D": "0", "G": "6"}


def _compose(r: Row) -> list[tuple[str, tuple[int, int, int, int], str]]:
    """Text of a row, cut into words: [(text, box, doubt)]."""
    items = sorted([*r.glyphs, *[g for g in r.small if _mark(g, r)]], key=lambda g: g.cx if g.h < 0.5 * r.cap else g.box[0])
    words: list[list[Glyph]] = [[]]

    def half(g):  # narrow characters (1, I, the decimal point) still take most of a place
        return max(g.w / 2, (0.28 if g.h > 0.5 * r.cap else 0.2) * r.cap)

    def left(g):
        return g.cx - half(g)

    def right(g):
        return g.cx + half(g)

    tall = sorted(r.glyphs, key=lambda g: g.box[0])
    gaps = [left(b) - right(a) for a, b in zip(tall, tall[1:], strict=False)]
    wide = float(np.median(gaps)) + 0.3 * r.cap if len(gaps) > 3 else np.inf  # a space in close-set lettering

    def letter(g):
        return (g.label or g.first.lstrip("#")).isalpha() and g.label not in FIXED

    for g in items:
        last = words[-1][-1] if words[-1] else None
        space = last is not None and letter(g) and letter(last) and left(g) - right(last) > wide
        if last is not None and (space or left(g) - max(right(q) for q in words[-1]) > 0.55 * r.cap):
            words.append([])
        words[-1].append(g)
    done = [w for w in (_word(ws, r) for ws in words) if w]
    out: list[tuple] = []  # words of one phrase belong together, as in a vector PDF
    for text, box, doubt in done:
        if out and box[0] - out[-1][1][2] < 1.5 * r.cap:
            t0, b0, d0 = out.pop()
            text, doubt = f"{t0} {text}", d0 or doubt
            box = (b0[0], min(b0[1], box[1]), box[2], max(b0[3], box[3]))
        out.append((text, box, doubt))
    return out


def _mark(g: Glyph, r: Row) -> str:
    """Small characters by shape and place."""
    base = float(np.median([q.box[3] for q in r.glyphs]))
    top = float(np.median([q.box[1] for q in r.glyphs]))
    size = max(g.h, g.w)
    if (
        size < 0.45 * r.cap
        and g.h > 1.15 * g.w
        and g.box[1] > base - 0.4 * r.cap
        and base + 0.08 * r.cap < g.box[3] < base + 0.45 * r.cap
    ):
        return ","
    if size < 0.3 * r.cap and g.w < 2.2 * g.h and abs(g.box[3] - base) < 0.22 * r.cap:
        return "."
    if g.holes == 1 and 0.15 * r.cap < size < 0.6 * r.cap and g.cy < (top + base) / 2 - 0.1 * r.cap:
        return "°"
    if g.w > 2 * g.h and 0.25 * r.cap < g.w < 1.1 * r.cap and abs(g.cy - (top + base) / 2) < 0.2 * r.cap:
        return "-"
    if size < 0.3 * r.cap and top - 0.1 * r.cap < g.cy < (top + base) / 2 + 0.15 * r.cap:
        return "'"  # the upper dot of a colon, a quote
    return ""


def _word(ws: list[Glyph], r: Row):
    text, doubt, digits = "", "", 0
    marks = {id(g) for g in r.small}
    chars = [(g, _mark(g, r) if id(g) in marks else g.label or g.first.lstrip("#")) for g in ws]
    plain = [c or "?" for _, c in chars]
    others = {c for c in plain if c not in DIGIT and c not in LOOKS_LIKE and c != "?"}
    sized = others <= set("XRØ±().,°-+:") and any(c in DIGIT or c in ".X" for c in plain)  # nothing but a size
    n = sum(c in DIGIT for c in plain)
    numeric = sized and ("." in others or "±" in others or "," in others or "X" in others or plain[0] in DIGIT and n >= 3)
    only_ones = sized and n + sum(c in "IL|" for c in plain) >= 1
    for k, (g, c) in enumerate(chars):
        if not c:
            c = "?"
        beside = {plain[k - 1] if k else "", plain[k + 1] if k + 1 < len(plain) else ""}
        if numeric and c in LOOKS_LIKE:
            c = LOOKS_LIKE[c]
        elif only_ones and c in "IL|" and beside & (DIGIT | set(".,±")):
            c = "1"
        text += c
        if id(g) not in marks and c in DIGIT:
            digits += 1
            first = LOOKS_LIKE.get(g.first.lstrip("#").upper(), g.first.lstrip("#").upper())
            if first and first != c:
                doubt = doubt or f"a character looks like both {c} and {first}"
            elif g.sure < 0.6:
                doubt = doubt or f"a {c} is not clear"
    text = re.sub(r"\.'|'\.", ":", text)
    if not sized:  # inside a word (three letters or more) there are no digits
        text = re.sub(
            r"(?<![\w.:])(?=(?:[10]*[A-Z]){3})[A-Z10]+(?![\w.])", lambda m: m[0].replace("1", "I").replace("0", "O"), text
        )
        text = re.sub(r"(?<=[\d:])[IL|](?![A-Z])|(?<![A-Z])[IL|](?=0*\s?:\s?[\dIL])", "1", text)  # SCALE 2:1
        text = re.sub(r"(?<=1)O(?=\s?:)", "0", text)
        digits = sum(c.isdigit() for c in text)
        doubt = doubt if digits else ""
    if digits:
        text = text.replace("'", "")
    if not text.strip(".,'-?"):
        return None
    if text.strip(".'-") == "Ø":
        text = "Ø"
    bx = [g.box for g in ws]
    box = (min(b[0] for b in bx), min(b[1] for b in bx), max(b[2] for b in bx), max(b[3] for b in bx))
    if "?" in text and any(c in DIGIT for c in text):
        doubt = "a character could not be read"
    return text, box, doubt


# ----------------------------------------------------------------------------- page
def _spans(rows: list[Row], words: list[ocr.Word], mm: float, heights) -> tuple[list[TextSpan], set[int]]:
    spans, used = [], set()
    W = np.array([(w.x0, w.y0, w.x1, w.y1) for w in words]).reshape(-1, 4)
    for r in rows:
        cap = min(heights, key=lambda h: abs(h - r.cap)) if heights else r.cap
        cy = float(np.median([g.cy for g in r.glyphs]))
        for text, box, doubt in _compose(r):
            over = np.flatnonzero((W[:, 1] < cy) & (W[:, 3] > cy) & (W[:, 2] > box[0] + 2) & (W[:, 0] < box[2] - 2))
            first = " ".join(words[i].text for i in over[np.argsort(W[over, 0])]) if len(over) else ""
            if not any(c in DIGIT for c in text):
                # plain words: the dictionary-backed first reading is the better one when it is complete
                solid = re.sub(r"\W", "", first)
                if "?" in text and len(solid) >= len(re.sub(r"\W", "", text)):
                    text = first
                if len(text) == 1 and not first and text not in "ØRX":
                    continue
            elif len(text.strip(".°")) == 1 and not first and not doubt:
                doubt = "single character"
            for g in (*r.glyphs, *r.small):
                if box[0] <= g.cx <= box[2] and box[1] - cap * 0.5 <= g.cy <= box[3] + cap * 0.5:
                    used.update(g.parts or (g.ident,))
            y0, y1 = cy - cap / 2, cy + cap / 2
            spans.append(
                TextSpan(
                    text=text,
                    bbox=(box[0] * mm, y0 * mm, box[2] * mm, y1 * mm),
                    origin=(box[0] * mm, y1 * mm),
                    size=round(cap * mm, 3),
                    font="scan",
                    doubt=doubt,
                )
            )
    return spans, used


def _heights(rows: list[Row]) -> list[float]:
    """Lettering sizes used on the sheet (measured heights of one size differ by a pixel or two)."""
    hs = np.sort([r.cap for r in rows if len(r.glyphs) > 1])
    out: list[list[float]] = []
    for h in hs:
        if out and h - out[-1][0] <= max(2.0, 0.09 * h):
            out[-1].append(h)
        else:
            out.append([h])
    return [float(np.median(g)) for g in out]


def _sizes(lab: np.ndarray, n: int) -> np.ndarray:
    """Pixels of each component, counted in strips (counting a whole large sheet at once needs a gigabyte)."""
    return sum(np.bincount(lab[y : y + 500].ravel(), minlength=n + 1) for y in range(0, lab.shape[0], 500))


def read_page(
    gray: np.ndarray, mm: float, index: int = 0, text_only: bool = False, cancelled=lambda: False
) -> tuple[Page, list[str]]:
    """``gray``: picture of the sheet (0 = black), ``mm``: size of one pixel."""
    warnings: list[str] = []
    ink = binarise(gray)
    lab, n = ndi.label(ink, np.ones((3, 3)))
    boxes = ndi.find_objects(lab)
    size = _sizes(lab, n)
    grow = _hairline(boxes, size, mm)
    if grow:  # letters one pixel thin fall apart where the pixel is faint: what nearly touches belongs together
        lab, n = ndi.label(ndi.binary_dilation(ink, np.ones((3, 3)), iterations=min(grow, 2)))
        lab[~ink] = 0
        boxes = ndi.find_objects(lab)
        size = _sizes(lab, n)
    glyphs = characters(lab, boxes, mm, grow)
    # the reader sees the lettering only: lines through or next to a number confuse it
    keep = np.zeros(n + 1, bool)
    keep[[g.ident for g in glyphs if max(g.h, g.w) * mm < 9 and size[g.ident] >= 4]] = True
    clean = np.where(keep, 0, 255).astype(np.uint8)[lab]
    if grow:
        clean = ndi.minimum_filter(clean, size=2 * grow + 1)
    words = ocr.read_words(clean)
    if cancelled():
        raise RuntimeError("Cancelled")
    rows = rows_of(_plus_minus(glyphs), mm)
    _learn(rows, words)
    _vote(rows)
    spans, used = _spans(rows, words, mm, _heights(rows))
    log.info("Scan: %d characters in %d rows, %d words", len(glyphs), len(rows), len(spans))
    spans = [_frame(t, ink, mm) for t in spans]
    segments, skew = [], 0.0
    if not text_only:
        lines = np.ones(n + 1, bool)
        lines[0] = False
        lines[list(used)] = False
        lines[size < 4] = False
        segments, skew = trace.trace(lines[lab], mm, cancelled)
        if skew:
            spans = [_turn(t, -skew, gray.shape[1] * mm / 2, gray.shape[0] * mm / 2) for t in spans]
            warnings.append(f"The sheet was scanned {math.degrees(skew):+.2f}° askew; it was turned straight.")
    page = Page(
        index=index, width_mm=gray.shape[1] * mm, height_mm=gray.shape[0] * mm, segments=segments, texts=spans, scanned=True
    )
    return page, warnings


def _frame(t: TextSpan, ink: np.ndarray, mm: float) -> TextSpan:
    """Is the text enclosed closely on all sides (balloon, frame, table cell)?"""
    h, w = ink.shape
    x0, y0, x1, y1 = (int(v / mm) for v in t.bbox)
    cap = max(y1 - y0, 1)
    cx, cy = min((x0 + x1) // 2, w - 1), min((y0 + y1) // 2, h - 1)
    up = ink[max(y0 - cap - 2, 0) : max(y0 - 2, 0), cx].any()
    down = ink[y1 + 3 : y1 + cap + 3, cx].any()
    left = ink[cy, max(x0 - 3 * cap, 0) : max(x0 - 2, 0)].any()
    right = ink[cy, x1 + 3 : x1 + 3 * cap].any()
    return t.model_copy(update={"enclosed": bool(up and down and left and right)})


def _turn(t: TextSpan, a: float, cx: float, cy: float) -> TextSpan:
    c, s = math.cos(a), math.sin(a)
    x, y = t.cx - cx, t.cy - cy
    dx, dy = x * c - y * s - x, x * s + y * c - y
    b = t.bbox
    return t.model_copy(
        update={"bbox": (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy), "origin": (t.origin[0] + dx, t.origin[1] + dy)}
    )
