"""The realistic picture.  Mostly a small stand-in takes the place of Blender."""

import sys

import numpy as np
import pytest

from core.export import blender as bl
from core.export.blender_script import SCRIPT
from core.materials import MATERIALS, get

MESH = (np.eye(3), np.array([[0, 1, 2]]), np.tile([0.0, 0.0, 1.0], (3, 1)))
VIEW = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
FAKE = """
import json, sys, time
import numpy as np
from PIL import Image
assert "--factory-startup" in sys.argv and "--background" in sys.argv
job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
assert np.load(job["mesh"])["triangles"].shape[1] == 3
{extra}
for i in (40, 80, 160):
    print(f"Fra:1 Mem:9M | Sample {{i}}/160", flush=True)
Image.new("RGB", job["size"], (10, 200, 30)).save(job["picture"])
"""


@pytest.fixture
def stand_in(tmp_path):
    def make(extra=""):
        (tmp_path / "fake.py").write_text(FAKE.format(extra=extra), encoding="utf-8")
        cmd = tmp_path / "blender.cmd"
        cmd.write_text(f'@"{sys.executable}" "{tmp_path / "fake.py"}" %*\n@exit /b %errorlevel%\n')
        return cmd

    return make


def test_the_scene_is_valid_python_for_every_material():
    compile(SCRIPT, "scene.py", "exec")
    for m in MATERIALS.values():
        d = bl.describe(m)
        assert d["kind"] in ("metal", "wood", "glass", "plain") and len(d["color"]) == 3
        assert all(0 <= c <= 1 for c in d["color"])


def test_picture_and_progress(stand_in, tmp_path):
    seen = []
    out = bl.render_picture(stand_in(), MESH, get("Brass"), VIEW, tmp_path / "o" / "p.png", (64, 40), progress=seen.append)
    assert out.is_file() and seen == sorted(seen) and seen[-1] == 100 and len(seen) == 4


def test_a_failing_graphics_card_is_not_the_end(stand_in, tmp_path):
    extra = 'if job["gpu"]: sys.exit(11)'
    assert bl.render_picture(stand_in(extra), MESH, get("Oak"), VIEW, tmp_path / "p.png", (64, 40)).is_file()


def test_the_reason_of_a_failure_is_passed_on(stand_in, tmp_path):
    with pytest.raises(bl.BlenderError, match="no such node"):
        bl.render_picture(stand_in('raise KeyError("no such node Error")'), MESH, get("Oak"), VIEW, tmp_path / "p.png")
    with pytest.raises(bl.BlenderError, match="could not be started"):
        bl.render_picture(tmp_path / "missing.exe", MESH, get("Oak"), VIEW, tmp_path / "p.png")


def test_cancel(stand_in, tmp_path):
    with pytest.raises(bl.JobCancelled):
        bl.render_picture(stand_in("time.sleep(2)"), MESH, get("Oak"), VIEW, tmp_path / "p.png", cancelled=lambda: True)
    assert not (tmp_path / "p.png").exists()


def test_the_newest_blender_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(bl, "own_api", lambda: None)
    for k in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(bl.shutil, "which", lambda _n: None)
    assert bl.find_blender() is None
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    (tmp_path / "Blender Foundation" / "Blender 5.0").mkdir(parents=True)  # a folder that was left behind
    for v in ("3.6", "4.2"):
        exe = tmp_path / "Blender Foundation" / f"Blender {v}" / "blender.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"")
    assert bl.find_blender().parent.name == "Blender 4.2"
    assert bl.find_blender(str(tmp_path / "gone.exe")).parent.name == "Blender 4.2"


@pytest.fixture
def window(qapp, monkeypatch):
    import cadquery as cq

    from app.main_window import MainWindow

    win = MainWindow()
    win.model_view.set_model(cq.Workplane("XY").circle(10).circle(4).extrude(20).val())
    yield win
    win.close()


def _finish(win, until):
    from PySide6.QtCore import QEventLoop, QTimer

    loop, poll = QEventLoop(), QTimer()
    poll.timeout.connect(lambda: loop.quit() if until() else None)
    poll.start(10)
    QTimer.singleShot(20000, loop.quit)
    loop.exec()
    poll.stop()


def test_the_button_shows_the_picture(window, stand_in, tmp_path, monkeypatch):
    from app.widgets import picture_dialog as pd

    shown = []

    def look(dlg):
        monkeypatch.setattr(pd.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "mine"), ""))
        dlg.save()
        shown.append((dlg._full.width(), dlg.saved))

    monkeypatch.setattr(pd.PictureDialog, "exec", look)
    monkeypatch.setattr(bl, "find_blender", lambda _c=None: stand_in())
    window.model_view.picture_btn.click()
    _finish(window, lambda: shown)
    assert shown == [(1600, tmp_path / "mine.png")] and shown[0][1].is_file()


def test_without_blender_the_button_explains(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    said = []
    monkeypatch.setattr(bl, "find_blender", lambda _c=None: None)
    monkeypatch.setattr(QMessageBox, "exec", lambda box: said.append(box.text()))
    window.model_view.picture_btn.click()
    assert window._job is None and "blender.org" in said[0]


@pytest.mark.skipif(bl.own_api() is None, reason="Blender's API is not installed in .blender")
def test_a_real_picture_shows_the_part_in_the_middle(tmp_path):
    import cadquery as cq
    from PIL import Image

    from app.widgets.model_view import _Model

    m = _Model(cq.Workplane("XY").circle(300).extrude(90).val(), []).mesh
    shape = (np.array(m.points, float), np.array(m.faces).reshape(-1, 4)[:, 1:], np.array(m.point_data["Normals"], float))
    out = bl.render_picture(bl.own_api(), shape, get("Red plastic"), VIEW, tmp_path / "p.png", (160, 100), 8)
    rgb = np.array(Image.open(out).convert("RGB"), int)
    v, u = np.nonzero(rgb[:, :, 0] > rgb[:, :, 1] + 60)
    assert abs((u.min() + u.max()) / 2 - 80) < 3 and abs((v.min() + v.max()) / 2 - 50) < 3
    assert 74 <= np.ptp(v) <= 86
