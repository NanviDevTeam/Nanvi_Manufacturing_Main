"""Stage 3: OpenCV preprocessing (clarity enhancement for unclear/blurry images, watermark suppression,
grayscale, denoise, adaptive threshold, edges, orientation)."""
import cv2
import numpy as np


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image could not be decoded")
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def enhance_unclear_image(gray):
    """Automatically enhances blurry, low-contrast, faint, or watermarked engineering drawings
    so minute measurements, decimal points, and inside-drawing text are clear."""
    h, w = gray.shape
    steps = []

    # 1. Measure sharpness & contrast on a compact preview (avoids 100+ MB float64 buffers on large sheets)
    m_scale = min(1.0, 800.0 / max(h, w))
    thumb = gray if m_scale >= 0.95 else cv2.resize(gray, None, fx=m_scale, fy=m_scale, interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(thumb, cv2.CV_64F).var())
    p5, p95 = np.percentile(thumb, [5, 95])
    contrast = float(p95 - p5)
    del thumb

    work = gray

    # 2. Upscale small / low-resolution screenshots so small decimal points & symbols are legible
    if max(h, w) < 1400:
        scale = 2.0 if max(h, w) < 900 else 1.5
        work = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        steps.append(f"upscaled {scale}x for small text/point clarity")

    # 3. Background normalization & faint watermark suppression
    # Estimate smooth paper background at 0.25x resolution (20x faster, identical illumination field)
    wh, ww = work.shape
    bg_scale = 0.25 if max(wh, ww) >= 1200 else 0.5
    small = cv2.resize(work, None, fx=bg_scale, fy=bg_scale, interpolation=cv2.INTER_AREA)
    ksize = max(11, (min(small.shape) // 20) | 1)
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
    del small
    bg = cv2.resize(bg_small, (ww, wh), interpolation=cv2.INTER_LINEAR)
    del bg_small
    norm = cv2.divide(work, bg, scale=255)
    del bg

    # Suppress very faint grey watermarks (pixels > 218 in normalized space become pure white 255)
    norm[norm > 218] = 255
    steps.append("background illumination normalized & watermark suppressed")

    # 4. CLAHE contrast boost on dark text/lines
    if contrast < 180 or lap_var < 300:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        norm = clahe.apply(norm)
        steps.append("adaptive contrast (CLAHE) boosted")

    # 5. Edge-preserving unsharp masking for blurry images
    if lap_var < 250:
        blur = cv2.GaussianBlur(norm, (0, 0), sigmaX=1.2)
        norm = cv2.addWeighted(norm, 1.55, blur, -0.55, 0)
        del blur
        steps.append("unsharp mask applied for blurry text/lines")

    return norm, {
        "clarity_score": round(min(100.0, (lap_var / 5.0) * 0.5 + (contrast / 2.55) * 0.5), 1),
        "was_enhanced": len(steps) > 0,
        "steps": steps,
    }


def preprocess(gray, enhanced=None):
    if enhanced is None:
        enhanced, _ = enhance_unclear_image(gray)
    # Use edge-preserving bilateral filter (50x faster than fastNlMeansDenoising on low-CPU containers)
    den = (
        cv2.bilateralFilter(enhanced, 5, 35, 35)
        if max(enhanced.shape) < 2200
        else cv2.GaussianBlur(enhanced, (3, 3), 0)
    )
    binary = cv2.adaptiveThreshold(
        den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12
    )
    edges = cv2.Canny(den, 40, 140)
    return den, binary, edges


def deskew(gray, binary):
    """Small-angle orientation correction (|angle| <= 10 deg) using dominant line angle."""
    bh, bw = binary.shape
    sc = min(1.0, 1400.0 / max(bh, bw))
    work_bin = binary if sc >= 0.95 else cv2.resize(binary, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
    lines = cv2.HoughLinesP(
        work_bin, 1, np.pi / 180, max(60, int(200 * sc)), minLineLength=max(work_bin.shape) // 6, maxLineGap=10
    )
    if lines is None:
        return gray, 0.0
    angs = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        a = (a + 45) % 90 - 45
        angs.append(a)
    ang = float(np.median(angs))
    if abs(ang) < 0.3 or abs(ang) > 10:
        return gray, 0.0
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255), ang
