"""The decimals printed on the sheet are the decimals of the model."""

import math

import numpy as np
import pytest

from core.analysis.section_profile import MainLine, SlantShape, _intersect, _line_of, _slant_line
from core.models.dimension import nominal_for_build
from core.models.recipe import ProfileSegment
from core.pipeline import convert
from core.validate.drawing_check import check_dimensions, over_balls
from tests.sample_drawings import make_revolved_pdf

SPOOL = [(0, 8), (60, 8), (60, 25), (50, 25), (50, 15), (10, 15), (10, 25), (0, 25)]


@pytest.mark.parametrize(
    "base,hi,lo,built",
    [(24.44, 24.44, 23.94, 24.44), (39.96, 39.98, 39.95, 39.96), (25, 25.3, 25.1, 25.2), (12.5, None, None, 12.5)],
)
def test_printed_value_is_built(base, hi, lo, built):
    assert nominal_for_build(base, hi, lo) == pytest.approx(built, abs=1e-12)


def _taper(sh):
    """A 20° lead-in, drawn 1.0 long on a bore drawn at r=27.5 that the dimension puts at 27.485."""
    face = MainLine("radial", (-10, 30), (-10, 27.864), 0)
    slant = MainLine("slanted", (-10, 27.5 + math.tan(math.radians(20))), (-9, 27.5))
    bore = MainLine("axial", (-9, 27.5), (9, 27.5), 0)
    sh.taper = (1.0, math.tan(math.radians(20)), 1.0, -1.0, face, bore)
    zs, rs = np.array([-10.0]), np.array([27.485])
    line = _slant_line(slant, sh, zs, rs, 0.0)
    return _intersect(_line_of(face, zs, rs), line), _intersect(line, _line_of(bore, zs, rs))


def test_taper_keeps_its_length_when_the_bore_moves():
    p, q = _taper(SlantShape())
    assert q[0] - p[0] == pytest.approx(1.0, abs=1e-9)
    assert q[1] == pytest.approx(27.485)


def test_taper_takes_its_printed_length_and_angle():
    p, q = _taper(SlantShape(from_radial=60.0, leg=("z", 1.5)))
    assert q[0] - p[0] == pytest.approx(1.5, abs=1e-9)
    assert p[1] - q[1] == pytest.approx(1.5 / math.tan(math.radians(60)), abs=1e-9)


def test_a_value_inside_the_limits_but_not_as_printed_is_reported(tmp_path):
    res = convert(str(make_revolved_pdf(tmp_path / "s.pdf", SPOOL)))
    sec = res.section
    rows = check_dimensions(sec.dims, sec.used, res.solid, section=sec)
    assert {r["status"] for r in rows if r["measured"] is not None} == {"PASS"}
    k = next(a.index for a in sec.annotations if a.kind == "diameter")
    pd = sec.dims[k].parsed
    pd.value += 0.004
    row = check_dimensions([sec.dims[k]], {0: sec.used[k]}, res.solid)[0]
    assert row["status"] == "CHECK" and "model" in row["why"]


def test_diameter_over_gauge_balls():
    t = math.tan(math.radians(20))
    pts = [(-3 * t - 0.3, 33.0), (-0.3, 30.0), (0.3, 30.0), (3 * t + 0.3, 33.0)]
    segs = [ProfileSegment(kind="line", start=a, end=b, face="cone") for a, b in ((pts[0], pts[1]), (pts[2], pts[3]))]
    apex = 30 - 0.3 / t
    assert over_balls(segs, 2.5) == pytest.approx(2 * (apex + 1.25 / math.sin(math.radians(20)) + 1.25), abs=1e-9)
    assert over_balls(segs[:1], 2.5) is None


def test_overall_size_is_exact_even_after_display(tmp_path):
    from core.validate.remeasure import extents

    solid = convert(str(make_revolved_pdf(tmp_path / "s.pdf", SPOOL))).solid
    solid.tessellate(0.05)
    x0, y0, z0, x1, y1, z1 = extents(solid)
    assert (x1 - x0, y1 - y0, z1 - z0) == pytest.approx((50, 50, 60), abs=1e-6)
