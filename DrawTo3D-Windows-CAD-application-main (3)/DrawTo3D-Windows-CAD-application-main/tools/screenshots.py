"""Regenerate the README screenshots: python -m tools.screenshots"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.main_window import MainWindow  # noqa: E402
from app.themes import apply_theme  # noqa: E402
from core.logging_setup import setup_logging  # noqa: E402
from tests.sample_drawings import make_sample_dxf, make_sample_pdf, make_section_pdf  # noqa: E402


def _window(app: QApplication, theme: str, drawing: Path) -> MainWindow:
    apply_theme(app, theme)
    w = MainWindow()
    w.resize(1600, 950)
    w.show()
    w.open_file(str(drawing), blocking=True)
    from PySide6.QtCore import Qt

    w.resizeDocks([w.dock_dims, w.dock_project], [560, 300], Qt.Horizontal)
    w.resizeDocks([w.dock_log], [170], Qt.Vertical)
    app.processEvents()
    w.drawing_view.fit()
    app.processEvents()
    return w


def _with_dialog(app: QApplication, w: MainWindow, title: str, text: str):
    """Window grab with the result dialog drawn on top, as the user sees it."""
    from PySide6.QtGui import QPainter
    from PySide6.QtWidgets import QMessageBox

    box = QMessageBox(QMessageBox.Information, title, text, QMessageBox.Ok, w)
    box.show()
    app.processEvents()
    shot = w.grab()
    dlg = box.grab()
    p = QPainter(shot)
    p.drawPixmap((shot.width() - dlg.width()) // 2, (shot.height() - dlg.height()) // 2, dlg)
    p.end()
    box.close()
    return shot


def _realistic_pictures(view, file: Path) -> None:
    import tempfile

    from PIL import Image

    from core.export.blender import own_api, render_picture
    from core.materials import get

    if own_api() is None:
        return
    sheet = Image.new("RGB", (3 * 480, 2 * 300))
    shape, look = view.picture_input()
    with tempfile.TemporaryDirectory() as tmp:
        for i, name in enumerate(("Polished steel", "Brass", "Copper", "Walnut", "Clear glass", "Red plastic")):
            made = render_picture(own_api(), shape, get(name), look, Path(tmp) / f"{i}.png", (960, 600))
            with Image.open(made) as p:
                sheet.paste(p.convert("RGB").resize((480, 300)), (i % 3 * 480, i // 3 * 300))
    sheet.save(file)


def materials_picture(app, view, file: Path) -> None:
    """One look of each kind side by side."""
    from PIL import Image

    before = view.material().name
    view.dims_box.setChecked(False)
    view.select_face(None)
    tiles = []
    for name in ("Polished steel", "Brass", "Oak", "Walnut", "Clear glass", "Red plastic"):
        view.set_material(name)
        view.reset_camera()
        app.processEvents()
        tiles.append(Image.fromarray(view.plotter.screenshot(None, return_img=True)).resize((480, 330)))
    sheet = Image.new("RGB", (3 * 480, 2 * 330))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i % 3 * 480, i // 3 * 330))
    sheet.save(file)
    _realistic_pictures(view, file.with_name("app_pictures.png"))
    view.set_material(before)
    view.dims_box.setChecked(True)


def main() -> None:
    from PySide6.QtWidgets import QMessageBox

    from core.export.preview import render_png

    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    data = ROOT / "tests" / "data"
    data.mkdir(exist_ok=True)
    pdf, dxf = make_sample_pdf(data / "sample_bush.pdf"), make_sample_dxf(data / "sample_bush.dxf")
    sec = make_section_pdf(data / "sample_flanged_bush.pdf")
    setup_logging()
    app = QApplication.instance() or QApplication([])
    QCoreApplication.setOrganizationName("DrawTo3D-screenshots")

    # 1. Dimensioned section drawing: parsed dimensions in the table
    w = _window(app, "light", sec)
    w.grab().save(str(out / "app_dimensions_light.png"))

    # 1b. The table of sizes the tolerances leave open
    from app.widgets.values_dialog import ValuesDialog
    from core.choices import propose

    dlg = ValuesDialog(propose(w.document), None, w)
    dlg.show()
    app.processEvents()
    dlg.grab().save(str(out / "app_values.png"))
    dlg.close()

    # 2. Convert to STEP: the result dialog over the window
    shown: list[tuple[str, str]] = []
    QMessageBox.information = staticmethod(lambda parent, title, text, *a, **k: shown.append((title, text)))
    # a neutral folder so no personal path appears in the published images
    shots = Path("C:/Users/Public/Documents/DrawTo3D")
    shots.mkdir(parents=True, exist_ok=True)
    step = shots / "sample_flanged_bush.step"
    w.convert_file(str(sec), str(step), blocking=True)
    w.tabs.setCurrentIndex(1)
    app.processEvents()
    _with_dialog(app, w, *shown[-1]).save(str(out / "app_convert_result.png"))
    # 3D Model tab: quarter cut-away, the R1 fillet clicked -> its values and source dimension
    mv = w.model_view
    mv.cut_box.setChecked(True)
    app.processEvents()
    fillet = next(fi.index for fi in mv._infos() if fi.kind == "torus")
    mv.select_face(fillet)
    app.processEvents()
    w.grab().save(str(out / "app_model_tab.png"))
    cyl = next(fi.index for fi in mv._infos() if fi.title.startswith("Cylinder Ø40"))
    mv.cut_box.setChecked(False)
    app.processEvents()
    cyl = next(fi.index for fi in mv._infos() if fi.title.startswith("Cylinder Ø40"))
    mv.select_face(cyl)
    app.processEvents()
    w.grab().save(str(out / "app_model_pick.png"))
    materials_picture(app, mv, out / "app_materials.png")
    solid = w.last_conversion.solid
    w.close()

    # 3. The generated solid (quarter cut-away; orange = cut faces)
    render_png(solid, out / "model_cutaway.png", title="Generated STEP: flanged bush (quarter cut-away)")

    # 4. Title-block zoom and DXF import (from M1)
    w = _window(app, "light", pdf)
    page = w.document.pages[0]
    idx = next(i for i, t in enumerate(page.texts) if t.text == "DT3-0042")
    w.drawing_view.resetTransform()
    w.drawing_view.scale(6, 6)
    w._on_span_clicked(idx)
    app.processEvents()
    w.grab().save(str(out / "app_titleblock_zoom.png"))
    w.close()

    w = _window(app, "dark", dxf)
    w.grab().save(str(out / "app_dxf_dark.png"))
    w.close()
    for f in sorted(out.glob("*.png")):
        print(f)


if __name__ == "__main__":
    main()
