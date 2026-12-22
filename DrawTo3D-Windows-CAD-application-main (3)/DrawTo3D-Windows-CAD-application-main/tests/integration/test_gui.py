"""GUI smoke tests (offscreen Qt)."""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402


def test_main_window_loads_pdf_in_background(qapp, sample_pdf):
    from app.main_window import MainWindow
    from core.models.drawing import Projection

    win = MainWindow()
    win.show()
    win.open_file(str(sample_pdf))
    loop = QEventLoop()
    QTimer.singleShot(10000, loop.quit)
    timer = QTimer()
    timer.timeout.connect(lambda: loop.quit() if win.document is not None and win._job is None else None)
    timer.start(20)
    loop.exec()
    assert win.document is not None, "import did not finish"
    assert win.projection_combo.currentData() == Projection.THIRD_ANGLE
    assert win.tree.topLevelItemCount() == 1
    assert len(win.drawing_view.scene().items()) > 10
    win.close()


def test_main_window_dxf_dimension_table(qapp, sample_dxf):
    from app.main_window import MainWindow

    win = MainWindow()
    win.open_file(str(sample_dxf), blocking=True)
    assert win.dim_table.rowCount() == 2
    win.close()


def test_convert_to_step_from_gui(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from app.main_window import MainWindow
    from tests.sample_drawings import make_section_pdf

    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    pdf = make_section_pdf(tmp_path / "bush.pdf")
    win = MainWindow()
    win.open_file(str(pdf), blocking=True)
    assert win.act_convert.isEnabled()
    texts = [win.dim_table.item(r, 0).text() for r in range(win.dim_table.rowCount())]
    assert "Ø40.1/39.9" in texts and "2X 0.5 X 45°" in texts
    out = tmp_path / "bush.step"
    win.convert_file(str(pdf), str(out), blocking=True)
    assert out.exists() and out.with_suffix(".report.json").exists()
    assert shown and "Ø20, Ø40, Ø50" in shown[0]
    # 3D Model tab: feature list + clickable values linked to the drawing dimensions
    mv = win.model_view
    titles = [mv.features.item(r).text() for r in range(mv.features.count())]
    assert any(t.startswith("Cylinder Ø40.000") for t in titles)
    assert any(t.startswith("Fillet R1.000") for t in titles)
    row = next(r for r, t in enumerate(titles) if t.startswith("Cylinder Ø40.000"))
    mv.features.setCurrentRow(row)
    info = mv.current_info()
    assert info.title == "Cylinder Ø40.000"
    text = mv.info.toPlainText()
    assert "Ø40.0000 mm" in text and "40.1/39.9" in text and "limits 39.9 – 40.1" in text
    mv.cut_box.setChecked(True)  # quarter cut-away adds section faces
    assert any(mv.features.item(r).text().startswith("Section cut face") for r in range(mv.features.count()))
    used = [win.dim_table.item(r, 6).text() for r in range(win.dim_table.rowCount()) if win.dim_table.item(r, 6)]
    assert any("cylinder r=20" in u for u in used)
    win.close()


def test_material_is_remembered_and_changes_only_the_look(qapp, tmp_path, sample_pdf):
    from PySide6.QtCore import QSettings

    from app.widgets.model_view import ModelView

    store = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    view = ModelView()
    view.materialChanged.connect(lambda name: store.setValue("material", name))
    assert view.material().plain
    view.set_material("Walnut")
    assert store.value("material") == "Walnut" and view.material().group == "Wood"
    view.set_material("no such thing")
    assert view.material().plain
    group_rows = [view.material_box.itemText(i) for i in range(view.material_box.count())]
    assert "Glass: Clear glass" in group_rows
