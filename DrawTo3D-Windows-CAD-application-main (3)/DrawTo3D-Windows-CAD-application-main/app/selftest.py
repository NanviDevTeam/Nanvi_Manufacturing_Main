"""``DrawTo3D.exe --self-test OUTDIR [drawing]``: proves that an installed copy works.

Opens the real window, converts a drawing (default: the bundled sample), saves the STEP file,
report and a picture of the 3D view, writes ``selftest.json`` and exits (0 = everything worked).
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


def sample_drawing() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    for p in (base / "samples" / "sample_flanged_bush.pdf", base / "tests" / "data" / "sample_flanged_bush.pdf"):
        if p.exists():
            return p
    raise FileNotFoundError("sample_flanged_bush.pdf is missing from this copy")


def _linked_widths_work() -> bool:
    """10 + 20 = 30: with 10 changed to 10.1 and 30 kept, the middle size must become 19.9."""
    from core.chain import Chain

    chain = Chain(3, [({0: -1, 1: 1}, 0), ({1: -1, 2: 1}, 0), ({0: -1, 2: 1}, 0), ({0: 1}, 0)], {0: 0, 1: 1, 2: 2})
    got = chain.fit({0: 10.0, 1: 20.0, 2: 30.0}, {0: (9, 11), 1: (19, 21), 2: (29, 31)}, {0: 10.1, 2: 30.0})
    return abs(got[1] - 19.9) < 1e-6


def _scan_works(out: Path) -> str:
    """Photograph the sample sheet and convert the picture: 'ok', or why not."""
    import pymupdf

    from core.importers.ocr import OcrUnavailable
    from core.pipeline import convert

    png = out / "selftest_scan.png"
    pymupdf.open(str(sample_drawing()))[0].get_pixmap(dpi=300).save(str(png))
    try:
        a, b = convert(str(sample_drawing())).solid.Volume(), convert(str(png)).solid.Volume()
    except OcrUnavailable as exc:
        return f"not available: {exc}"
    return "ok" if abs(b / a - 1) < 0.005 else f"volume off by {100 * (b / a - 1):.2f} %"


def _materials_shown(app, view) -> int:
    """Number of looks the 3D view can really draw (all pictures must differ)."""
    from app.widgets.materials import MATERIALS

    before, seen = view.material().name, set()
    view.blockSignals(True)  # do not store the choice
    for name in MATERIALS:
        view.set_material(name)
        app.processEvents()
        seen.add(view.plotter.screenshot(None, return_img=True).tobytes())
    view.set_material(before)
    view.blockSignals(False)
    return len(seen)


def _picture_works(win, out: Path) -> str:
    """A small realistic picture: 'ok', or why not."""
    from PIL import Image

    from core.export.blender import BlenderError, own_api, render_picture

    if own_api() is None:
        return "not available"
    shape, view = win.model_view.picture_input()
    try:
        made = render_picture(own_api(), shape, win.model_view.material(), view, out / "selftest_picture.png", (480, 300), 16)
    except BlenderError as exc:
        return f"failed: {exc}"
    light = Image.open(made).convert("L").getextrema()
    return "ok" if light[1] - light[0] > 60 else "failed: the picture is empty"


def _step_has_material(win, out: Path) -> bool:
    """Save the model in glass and look for colour and transparency in the file."""
    view = win.model_view
    before = view.material().name
    view.blockSignals(True)
    view.set_material("Blue glass")
    saved = win.save_step(str(out / "selftest_glass.step"))
    view.set_material(before)
    view.blockSignals(False)
    text = (out / "selftest_glass.step").read_text(encoding="ascii", errors="replace")
    return saved and "COLOUR_RGB" in text and "SURFACE_STYLE_TRANSPARENT" in text


def run(app, win, out_dir: str, drawing: str | None = None) -> int:
    from PySide6.QtWidgets import QMessageBox

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"ok": False, "frozen": bool(getattr(sys, "frozen", False))}
    for name in ("information", "warning", "critical"):  # nobody is there to press OK
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    try:
        src = Path(drawing) if drawing else sample_drawing()
        win.open_file(str(src), blocking=True)
        from app.widgets.values_dialog import ValuesDialog
        from core.choices import propose

        dlg = ValuesDialog(propose(win.document), None, win)  # the table of open sizes, with its suggestions
        dlg.show()
        app.processEvents()
        dlg.grab().save(str(out / "selftest_values.png"))
        values = dlg.values()
        dlg.close()
        result["sizes_offered"] = len(values)
        result["linked_widths"] = _linked_widths_work()
        result["scan"] = _scan_works(out)
        win._remember_values = lambda res: None  # a test must not leave answers behind
        win.convert_file(str(src), str(out / "selftest.step"), blocking=True, values=values)
        app.processEvents()
        res, view = win.last_conversion, win.model_view
        result.update(
            verdict=res.verification["verdict"],
            volume_mm3=res.checks["volume_mm3"],
            mass_kg=res.checks.get("mass_kg"),
            step_bytes=(out / "selftest.step").stat().st_size,
            dimensions_shown=len(view._layout.shapes) if view._layout else 0,
            view_3d=view.plotter is not None,
        )
        if view.plotter is not None:
            view.plotter.screenshot(str(out / "selftest_3d.png"))
            result["materials"] = _materials_shown(app, view)
        win.grab().save(str(out / "selftest_window.png"))
        result["step_material"] = _step_has_material(win, out)
        result["picture"] = _picture_works(win, out)
        result["ok"] = result["verdict"] in ("PASS", "PASS WITH CHECKS") and result["view_3d"] and result["linked_widths"]
        result["ok"] = result["ok"] and result["step_material"] and not result["scan"].startswith("volume")
        result["ok"] = result["ok"] and not result["picture"].startswith("failed")
    except Exception:  # noqa: BLE001 - the report must be written whatever happens
        result["error"] = traceback.format_exc()
    (out / "selftest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    win.close()
    return 0 if result["ok"] else 1
