"""Zoomable 2D drawing viewer with overlay layers.

The sheet is drawn from the extracted vectors (not a bitmap), so what the user
sees is exactly what the extraction engines see. Scene units are sheet mm.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsItemGroup,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from core.models.drawing import Page

INK = QColor(20, 20, 20)
SHEET = QColor(255, 255, 255)


class _TextItem(QGraphicsSimpleTextItem):
    def __init__(self, text: str, index: int) -> None:
        super().__init__(text)
        self.span_index = index
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)

    def hoverEnterEvent(self, event) -> None:  # noqa: N802
        self.setBrush(QColor(30, 110, 220))
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:  # noqa: N802
        self.setBrush(INK)
        super().hoverLeaveEvent(event)


class DrawingView(QGraphicsView):
    spanClicked = Signal(int)  # index into page.texts
    zoomChanged = Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)
        self.setBackgroundBrush(QColor(128, 128, 128))
        self._page: Page | None = None
        self._overlays: dict[str, QGraphicsItemGroup] = {}

    # --- content -----------------------------------------------------------
    def set_page(self, page: Page | None) -> None:
        scene = self.scene()
        scene.clear()
        self._overlays.clear()
        self._page = page
        if page is None:
            return
        sheet = QRectF(0, 0, page.width_mm, page.height_mm)
        scene.setSceneRect(sheet.adjusted(-20, -20, 20, 20))
        scene.addRect(sheet, QPen(Qt.NoPen), QBrush(SHEET)).setZValue(-10)

        # Group strokes by pen so the scene holds few, large path items (fast).
        paths: dict[tuple[float, bool], QPainterPath] = {}
        for seg in page.segments:
            if len(seg.points) < 2:
                continue
            key = (round(seg.width, 2), seg.dashed)
            path = paths.setdefault(key, QPainterPath())
            path.moveTo(QPointF(*seg.points[0]))
            for p in seg.points[1:]:
                path.lineTo(QPointF(*p))
        for (width, dashed), path in paths.items():
            pen = QPen(INK, max(width, 0.0))
            pen.setCosmetic(width <= 0.0)  # hairlines stay 1 px at any zoom
            if dashed:
                pen.setStyle(Qt.DashLine)
            item = scene.addPath(path, pen)
            item.setZValue(0)

        for i, span in enumerate(page.texts):
            item = _TextItem(span.text, i)
            font = QFont("Arial")
            font.setPixelSize(max(1, int(round(span.size * 10))))
            item.setFont(font)
            item.setScale(0.1)  # 10× font then scale down: sharper at small mm sizes
            item.setBrush(INK)
            if abs(span.angle) < 0.5:
                item.setPos(span.bbox[0], span.bbox[1])
            else:
                item.setPos(span.origin[0], span.origin[1])
                item.setRotation(-span.angle)
                item.setPos(item.pos() + _rotated_offset(span.size, span.angle))
            item.setZValue(1)
            scene.addItem(item)
        self.fit()

    def fit(self) -> None:
        if self._page is not None:
            self.fitInView(QRectF(0, 0, self._page.width_mm, self._page.height_mm), Qt.KeepAspectRatio)
            self.zoomChanged.emit(self.transform().m11())

    # --- overlays (views, dimensions, low-confidence items: M2) -------------
    def overlay(self, name: str) -> QGraphicsItemGroup:
        if name not in self._overlays:
            group = QGraphicsItemGroup()
            group.setZValue(5)
            self.scene().addItem(group)
            self._overlays[name] = group
        return self._overlays[name]

    def clear_overlay(self, name: str) -> None:
        group = self._overlays.pop(name, None)
        if group is not None:
            self.scene().removeItem(group)

    def add_box(self, layer: str, bbox: tuple[float, float, float, float], color: QColor, label: str = "") -> QGraphicsItem:
        x0, y0, x1, y1 = bbox
        rect = QGraphicsRectItem(QRectF(x0, y0, x1 - x0, y1 - y0))
        pen = QPen(color, 2)
        pen.setCosmetic(True)
        rect.setPen(pen)
        fill = QColor(color)
        fill.setAlpha(30)
        rect.setBrush(fill)
        rect.setToolTip(label)
        self.overlay(layer).addToGroup(rect)
        return rect

    def show_bbox(self, bbox: tuple[float, float, float, float]) -> None:
        """Highlight one item and centre the view on it."""
        self.clear_overlay("selection")
        pad = 1.0
        b = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        self.add_box("selection", b, QColor(30, 110, 220))
        self.centerOn(QPointF((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))

    # --- interaction -------------------------------------------------------
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        scale = self.transform().m11() * factor
        if 0.05 < scale < 2000:
            self.scale(factor, factor)
            self.zoomChanged.emit(scale)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        item = self.itemAt(event.position().toPoint())
        if isinstance(item, _TextItem) and event.button() == Qt.LeftButton:
            self.spanClicked.emit(item.span_index)
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key_F, Qt.Key_Home):
            self.fit()
        else:
            super().keyPressEvent(event)


def _rotated_offset(size: float, angle_deg: float) -> QPointF:
    """Shift from text baseline origin to the item's top-left after rotation."""
    import math

    a = math.radians(angle_deg)
    # The item's top-left sits one text height "above" the baseline, perpendicular to it.
    return QPointF(-size * math.sin(a), -size * math.cos(a))
