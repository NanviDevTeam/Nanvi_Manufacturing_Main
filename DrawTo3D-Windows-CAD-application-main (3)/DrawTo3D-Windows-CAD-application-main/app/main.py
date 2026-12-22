"""DrawTo3D entry point: ``python -m app.main [drawing]``."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow
from app.themes import apply_theme
from core.logging_setup import setup_logging


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    log_file = setup_logging()
    app = QApplication(argv)
    app.setApplicationName("DrawTo3D")
    app.setOrganizationName("DrawTo3D")
    win = MainWindow()
    apply_theme(app, str(win.settings.value("theme", "light")))
    geom = win.settings.value("geometry")
    if geom is not None:
        win.restoreGeometry(geom)
    win.show()
    import logging

    logging.getLogger(__name__).info("Log file: %s", log_file)
    if len(argv) > 2 and argv[1] == "--self-test":
        from app.selftest import run

        return run(app, win, *argv[2:4])
    if len(argv) > 1:
        win.open_file(argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
