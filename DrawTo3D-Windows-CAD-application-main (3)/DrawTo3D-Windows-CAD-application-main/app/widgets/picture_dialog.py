"""Shows the picture made by Blender, to save or copy it."""

from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QPixmap
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QLabel, QMessageBox, QSizePolicy, QVBoxLayout


class PictureDialog(QDialog):
    def __init__(self, picture: str | Path, suggested: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Realistic picture")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.resize(1100, 760)
        self.picture, self.suggested = Path(picture), Path(suggested)
        self.saved: Path | None = None
        self._full = QPixmap(str(picture))
        self.label = QLabel(alignment=Qt.AlignCenter)
        self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.status = QLabel("The picture shows the model, not a photo of the part.")
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.save_btn = buttons.addButton("Save picture…", QDialogButtonBox.ActionRole)
        self.copy_btn = buttons.addButton("Copy", QDialogButtonBox.ActionRole)
        self.save_btn.clicked.connect(self.save)
        self.copy_btn.clicked.connect(self.copy)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.label, 1)
        lay.addWidget(self.status)
        lay.addWidget(buttons)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._fit()

    def _fit(self) -> None:
        if not self._full.isNull():
            k = self.devicePixelRatioF()
            shown = self._full.scaled(self.label.size() * k, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            shown.setDevicePixelRatio(k)
            self.label.setPixmap(shown)

    def save(self) -> None:
        out, _ = QFileDialog.getSaveFileName(self, "Save picture", str(self.suggested), "PNG picture (*.png)")
        if not out:
            return
        try:
            self.saved = Path(shutil.copyfile(self.picture, Path(out).with_suffix(".png")))
        except OSError as exc:
            QMessageBox.critical(self, "Not saved", str(exc))
            return
        self.status.setText(f"Saved: {self.saved}")

    def copy(self) -> None:
        QGuiApplication.clipboard().setPixmap(self._full)
        self.status.setText("Copied.")
