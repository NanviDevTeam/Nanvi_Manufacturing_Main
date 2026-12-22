"""Dark and light themes (Fusion style + explicit palettes).

Both palettes are explicit: on Windows with dark mode on, Qt's "standard" palette
follows the OS and would make the light theme dark.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

LOW_CONFIDENCE = QColor("#f28c28")  # orange: items the user must check

_THEMES = {
    # window, base, alt-base, text, button, disabled text
    "dark": ((45, 45, 48), (37, 37, 38), (45, 45, 48), (220, 220, 220), (45, 45, 48), (120, 120, 120)),
    "light": ((240, 240, 240), (255, 255, 255), (245, 245, 245), (20, 20, 20), (240, 240, 240), (150, 150, 150)),
}


def apply_theme(app: QApplication, name: str) -> None:
    app.setStyle("Fusion")
    window, base, alt, text, button, disabled = (QColor(*c) for c in _THEMES.get(name, _THEMES["light"]))
    p = QPalette()
    p.setColor(QPalette.Window, window)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, base)
    p.setColor(QPalette.AlternateBase, alt)
    p.setColor(QPalette.ToolTipBase, base)
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.PlaceholderText, disabled)
    p.setColor(QPalette.Button, button)
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.BrightText, QColor(255, 80, 80))
    p.setColor(QPalette.Highlight, QColor(42, 130, 218))
    p.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    p.setColor(QPalette.Link, QColor(86, 156, 214) if name == "dark" else QColor(0, 90, 200))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        p.setColor(QPalette.Disabled, role, disabled)
    app.setPalette(p)
