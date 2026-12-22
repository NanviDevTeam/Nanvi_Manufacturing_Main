"""The dimensions shown on the 3D model are the model's own values."""

import pytest

from core.annotations import layout
from core.pipeline import convert
from tests.sample_drawings import make_revolved_pdf

SPOOL = [(0, 8), (60, 8), (60, 25), (50, 25), (50, 15), (10, 15), (10, 25), (0, 25)]


@pytest.mark.parametrize("kw", [{}, {"vertical": True}, {"tol": "limits"}])
def test_every_driving_dimension_is_placed(tmp_path, kw):
    res = convert(str(make_revolved_pdf(tmp_path / "s.pdf", SPOOL, **kw)))
    lay = layout(res.section.part.segments, res.section.annotations)
    shown = {s.label.text for s in lay.shapes}
    assert all(any(t.startswith(v) for t in shown) for v in ("Ø16", "Ø30", "Ø50", "60"))
    faces = res.checks["diameters"]
    assert all(any(abs(2 * a.a - d) < 1e-6 for d in faces) for a in res.section.annotations if a.kind == "diameter")
    zs = {round(p[0], 6) for s in res.section.part.segments for p in (s.start, s.end)}
    assert all(round(a.a, 6) in zs for a in res.section.annotations if a.kind == "linear")


def test_text_is_filled_geometry():
    pytest.importorskip("pyvista")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from app.widgets.dim_actors import text_mesh

    m = text_mesh("Ø54.97", 2.0)
    assert m.n_cells >= 12 and abs(m.bounds[0] + m.bounds[1]) < 0.05
    assert 1.5 < m.bounds[3] < 3.0
    app.processEvents()
