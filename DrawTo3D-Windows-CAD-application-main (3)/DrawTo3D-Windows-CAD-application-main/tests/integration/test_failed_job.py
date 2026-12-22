"""A drawing that cannot be converted must give a message, never close the program."""

import threading

import pytest

pytest.importorskip("PySide6")


def _run(win, fn, on_done=lambda r: None):
    from PySide6.QtCore import QEventLoop, QTimer

    win._run_job(on_done, "Conversion", fn)
    loop, poll = QEventLoop(), QTimer()
    poll.timeout.connect(lambda: loop.quit() if win._job is None else None)
    poll.start(10)
    QTimer.singleShot(10000, loop.quit)
    loop.exec()
    poll.stop()
    assert win._job is None


def test_messages_and_results_arrive_in_the_gui_thread(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from app.main_window import MainWindow

    seen = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: seen.append((threading.current_thread(), a[2])))
    win = MainWindow()

    def bad(progress=None, cancelled=None):
        raise RuntimeError("no section")

    _run(win, bad)
    _run(win, lambda progress=None, cancelled=None: 5, lambda r: seen.append((threading.current_thread(), r)))
    assert [t for t, _ in seen] == [threading.main_thread()] * 2
    assert "no section" in seen[0][1] and seen[1][1] == 5
    win.close()


def test_picture_pasted_into_a_sheet_is_named_as_the_reason(tmp_path):
    import pymupdf

    from core.pipeline import convert

    doc = pymupdf.open()
    page = doc.new_page(width=1000, height=700)
    for i in range(80):
        page.draw_line((650, 10 + 8 * i), (990, 10 + 8 * i))
    page.insert_text((700, 680), "SCALE 1:1")
    pix = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 600, 600), False)
    pix.clear_with(255)
    page.insert_image(pymupdf.Rect(20, 20, 620, 620), pixmap=pix)
    path = tmp_path / "pasted.pdf"
    doc.save(path)
    with pytest.raises(RuntimeError, match="picture pasted into the PDF"):
        convert(path)
