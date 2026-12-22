"""Check tab: result of the strict comparison of the model with its drawing."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.validate.drawing_check import STATUS_TEXT, VERDICT_TEXT, reasons

GREEN, ORANGE, RED, GREY = (QColor(c) for c in ("#2e9e4f", "#d97706", "#d03b3b", "#808080"))
STATUS_COLOR = {"PASS": GREEN, "CHECK": ORANGE, "FAIL": RED, "UNVERIFIED": GREY}
VERDICT_COLOR = {"PASS": GREEN, "PASS WITH CHECKS": ORANGE, "FAIL": RED, "NOT CHECKED": ORANGE}


def _range(lo, hi) -> str:
    if not np.isfinite(hi):
        return f"≥ {lo:.10g}"
    if not np.isfinite(lo):
        return f"≤ {hi:.10g}"
    return f"{lo:.10g} – {hi:.10g}"


class OutlinePlot(QWidget):
    """The section as drawn (wide orange band) with the model's cut outline (thin line) on top."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(180)
        self._drawn = None
        self._model: list = []
        self._worst = None

    def set_profile(self, profile: dict | None) -> None:
        profile = profile or {}
        self._drawn = profile.get("_drawn")
        self._model = profile.get("_model") or []
        self._worst = profile.get("worst_at_zr") if profile.get("status") in ("CHECK", "FAIL") else None
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), self.palette().base())
        text = self.palette().text().color()
        p.setPen(text)
        if self._drawn is None or not len(self._drawn) or not self._model:
            p.drawText(self.rect(), Qt.AlignCenter, "No outline to compare")
            return
        pts = np.vstack([self._drawn, *self._model])
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        area = QRectF(self.rect()).adjusted(16, 30, -16, -16)
        k = min(area.width() / max(x1 - x0, 1e-6), area.height() / max(y1 - y0, 1e-6))
        if k <= 0:
            return
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

        def at(q) -> QPointF:
            return QPointF(area.center().x() + (q[0] - cx) * k, area.center().y() - (q[1] - cy) * k)

        band = QColor("#f28c28")
        p.setPen(QPen(band, 5, Qt.SolidLine, Qt.RoundCap))
        p.drawPoints(QPolygonF([at(q) for q in self._drawn]))
        p.setPen(QPen(text, 1.2))
        for line in self._model:
            p.drawPolyline(QPolygonF([at(q) for q in line]))
        if self._worst is not None:
            p.setPen(QPen(RED, 2))
            p.drawEllipse(at(self._worst), 9, 9)
        # legend
        p.setPen(QPen(band, 5))
        p.drawLine(16, 15, 36, 15)
        p.setPen(QPen(text, 1.2))
        p.drawText(42, 19, "as drawn")
        p.drawLine(116, 15, 136, 15)
        p.drawText(142, 19, "model")
        if self._worst is not None:
            p.setPen(QPen(RED, 2))
            p.drawEllipse(QPointF(204, 15), 6, 6)
            p.setPen(text)
            p.drawText(216, 19, "largest difference")


class CheckView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        self.banner = QLabel()
        self.banner.setAlignment(Qt.AlignCenter)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.plot = OutlinePlot()
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["On the drawing", "Type", "Allowed", "Built to", "Model", "Result"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.plot)
        split.addWidget(self.table)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        lay.addWidget(self.banner)
        lay.addWidget(self.summary)
        lay.addWidget(split, 1)
        self.clear()

    def _set_banner(self, text: str, color: QColor) -> None:
        self.banner.setText(text)
        self.banner.setStyleSheet(
            f"background:{color.name()}; color:white; font-size:16px; font-weight:600; padding:8px; border-radius:4px;"
        )

    def clear(self) -> None:
        self._set_banner("Not converted yet", GREY)
        self.summary.setText("Convert the drawing to check the model against it.")
        self.plot.set_profile(None)
        self.table.setRowCount(0)

    def set_result(self, v: dict | None) -> None:
        self.clear()
        if not v:
            return
        self._set_banner(VERDICT_TEXT[v["verdict"]], VERDICT_COLOR[v["verdict"]])
        self.summary.setText("\n".join("• " + r for r in reasons(v)))
        self.plot.set_profile(v.get("profile"))
        # problems first, then what could not be checked, then the passes
        order = {"FAIL": 0, "CHECK": 1, "UNVERIFIED": 2, "PASS": 3}
        rows = sorted(v.get("dimensions", []), key=lambda d: order[d["status"]])
        self.table.setRowCount(len(rows))
        for r, d in enumerate(rows):
            vals = [
                d["text"],
                d["kind"],
                _range(d["lower"], d["upper"]),
                f"{d['target']:.10g}",
                "–" if d["measured"] is None else f"{d['measured']:.10g}",
                STATUS_TEXT[d["status"]],
            ]
            for c, val in enumerate(vals):
                it = QTableWidgetItem(val)
                it.setToolTip(d.get("why") or d.get("drove") or "")
                if c == 5:
                    it.setForeground(STATUS_COLOR[d["status"]])
                self.table.setItem(r, c, it)
