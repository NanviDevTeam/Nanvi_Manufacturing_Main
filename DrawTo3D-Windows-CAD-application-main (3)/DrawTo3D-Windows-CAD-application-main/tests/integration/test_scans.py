"""Scanned drawings: a generated drawing is turned into a picture and must convert to (nearly) its solid."""

import io

import numpy as np
import pymupdf
import pytest
from PIL import Image

from core.choices import apply_values, keys_of, questions
from core.importers import load_drawing, ocr
from core.pipeline import convert, read_section
from tests.sample_drawings import make_revolved_pdf, make_section_pdf, revolved_truth

SPOOL = [(0, 8), (60, 8), (60, 25), (50, 25), (50, 15), (10, 15), (10, 25), (0, 25)]
COLLAR = [(0, 10), (30, 10), (30, 22), (24, 22), (24, 15), (0, 15)]


@pytest.fixture(scope="module", autouse=True)
def reader():
    try:
        ocr.read_words(np.full((60, 200), 255, np.uint8))
    except ocr.OcrUnavailable:
        pytest.skip("this computer has no Windows text recognition")


def picture(pdf, dpi=300, turn=0.0, noise=0, paper=255):
    """What a scanner would make of the sheet."""
    pix = pymupdf.open(str(pdf))[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    im = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    if turn:
        im = im.rotate(turn, resample=Image.BICUBIC, expand=False, fillcolor=255)
    a = np.asarray(im).astype(float) * paper / 255
    if noise:
        a += np.random.default_rng(1).normal(0, noise, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def as_pdf(im, path, dpi):
    doc = pymupdf.open()
    page = doc.new_page(width=im.width * 72 / dpi, height=im.height * 72 / dpi)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(str(path))
    return path


CASES = {
    "spool_300dpi": (dict(profile=SPOOL), dict()),
    "collar_400dpi": (dict(profile=COLLAR), dict(dpi=400)),
    "vertical_axis": (dict(profile=COLLAR, vertical=True), dict()),
    "limits": (dict(profile=COLLAR, tol="limits"), dict()),
    "askew": (dict(profile=SPOOL), dict(turn=0.7)),
    "grainy_grey_paper": (dict(profile=SPOOL), dict(noise=9, paper=225)),
    "one_line_weight_hatched": (dict(profile=SPOOL, hatched=True), dict()),
}


@pytest.mark.parametrize("name", list(CASES))
def test_scanned_part(name, tmp_path):
    part, scan = CASES[name]
    im = picture(make_revolved_pdf(tmp_path / "v.pdf", **part), **scan)
    res = convert(as_pdf(im, tmp_path / "scan.pdf", scan.get("dpi", 300)))
    assert res.solid.isValid()
    assert res.solid.Volume() == pytest.approx(revolved_truth(part["profile"]).Volume(), rel=0.002)
    assert res.verification["verdict"] in ("PASS", "PASS WITH CHECKS")


def test_picture_files_open(tmp_path):
    im = picture(make_section_pdf(tmp_path / "v.pdf"))
    want = convert(tmp_path / "v.pdf").solid.Volume()
    im.save(tmp_path / "scan.png", dpi=(300, 300))
    im.convert("RGB").save(tmp_path / "scan.jpg", dpi=(300, 300), quality=85)
    for name in ("scan.png", "scan.jpg"):
        assert convert(tmp_path / name).solid.Volume() == pytest.approx(want, rel=0.004), name


def test_blank_scan_is_refused(tmp_path):
    Image.new("L", (2400, 1700), 250).save(tmp_path / "blank.png", dpi=(300, 300))
    with pytest.raises(RuntimeError):
        convert(tmp_path / "blank.png")


def test_unclear_number_must_be_confirmed_and_can_be_corrected(tmp_path):
    doc = load_drawing(make_revolved_pdf(tmp_path / "v.pdf", profile=COLLAR))
    span = next(t for t in doc.pages[0].texts if "44" in t.text)
    span.doubt = "a 4 is not clear"
    sec = read_section(doc)
    ask = next(q for q in questions(sec) if "44" in q.text)
    assert ask.must_confirm and "scan" in ask.why
    k = keys_of(sec.dims).index(ask.key)
    apply_values(sec.dims, {ask.key: 46.0})  # outside the limits the reader saw
    assert sec.dims[k].parsed.build == 46.0 and sec.dims[k].parsed.lower is None
