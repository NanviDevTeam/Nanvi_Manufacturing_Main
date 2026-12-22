"""Enter a part by hand beside its drawing: for sheets the app cannot read."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.choices import parse_value
from core.manual import InputError, PartInput, check
from core.models.recipe import Cut

SHAPES = [("Round hole", "round"), ("Hexagon (across flats)", "hexagon")]
RIMS = [("Sharp", None), ("Rounded R", "round"), ("Bevelled C", "chamfer")]
ENDS = [("Left end", "left"), ("Right end", "right")]


class PictureView(QGraphicsView):
    """The sheet as it looks: wheel zooms, dragging moves."""

    def __init__(self, picture: QPixmap) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.scene().addPixmap(picture).setTransformationMode(Qt.SmoothTransformation)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("white"))
        self._fitted = False

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._fitted:
            self._fitted = True
            self.fitInView(self.scene().itemsBoundingRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, event) -> None:  # noqa: N802
        f = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(f, f)


class Preview(QWidget):
    """The section and the left end of the part as entered."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(180)
        self.part: PartInput | None = None

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("white"))
        if not self.part:
            return
        p.setRenderHint(QPainter.Antialiasing)
        part, big = self.part, max(d for d, _ in self.part.outside)
        k = min((self.width() - 60) / (part.length + big), (self.height() - 20) / big)
        x0, mid = 20.0, self.height() / 2
        line, steel, white = QPen(QColor("#1d2a3a"), 1.4), QBrush(QColor("#b9c7d8")), QBrush(QColor("white"))

        def steps(rows, offset, brush) -> None:
            z = 0.0
            for d, n in rows:
                if d:
                    p.setBrush(brush)
                    p.drawRect(QRectF(x0 + z * k, mid - (d / 2 + offset) * k, n * k, d * k))
                z += n

        p.setPen(line)
        steps(part.outside, 0.0, steel)
        steps(part.inside, part.bore_offset, white)
        for c in part.cuts:
            depth = c.depth or part.length
            z = 0.0 if c.end == "left" else part.length - depth
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#c2410c"), 1.2, Qt.DashLine))
            p.drawRect(QRectF(x0 + z * k, mid - (c.x + c.size / 2) * k, depth * k, c.size * k))
        # seen from the left end; the offset points up in both views
        cx = x0 + part.length * k + 20 + big * k / 2
        p.setPen(line)
        p.setBrush(steel)
        for d, _ in sorted(part.outside, reverse=True):
            p.drawEllipse(QPointF(cx, mid), d * k / 2, d * k / 2)
        p.setBrush(white)
        for d, _ in sorted(part.inside, reverse=True):
            p.drawEllipse(QPointF(cx, mid - part.bore_offset * k), d * k / 2, d * k / 2)
        p.setPen(QPen(QColor("#c2410c"), 1.2))
        for c in part.cuts:
            p.drawEllipse(QPointF(cx - c.y * k, mid - c.x * k), c.size * k / 2, c.size * k / 2)


class StepTable(QTableWidget):
    """Numbers in rows; the last column says where a suggested row comes from."""

    def __init__(self, heads: list[str], changed) -> None:
        super().__init__(0, len(heads) + 1)
        self.setHorizontalHeaderLabels([*heads, "From the sheet"])
        self.fields = len(heads)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for c in range(self.fields):
            self.horizontalHeader().setSectionResizeMode(c, QHeaderView.Fixed)
            self.setColumnWidth(c, 160)
        self.verticalHeader().setDefaultSectionSize(26)
        self.setFixedHeight(96)
        self._changed = changed
        self.itemChanged.connect(lambda _i: changed())

    def add(self, values=(), note: str = "") -> None:
        self.blockSignals(True)
        r = self.rowCount()
        self.insertRow(r)
        why = QTableWidgetItem(note)
        why.setFlags(Qt.ItemIsEnabled)
        why.setToolTip(note)
        why.setForeground(QColor("#8a94a3"))
        self.setItem(r, self.fields, why)
        for c in range(self.fields):
            self.setItem(r, c, QTableWidgetItem(f"{values[c]:g}" if c < len(values) and values[c] is not None else ""))
        self.blockSignals(False)
        self._changed()

    def drop(self) -> None:
        if self.rowCount():
            self.removeRow(self.currentRow() if self.currentRow() >= 0 else self.rowCount() - 1)
            self._changed()

    def numbers(self, what: str) -> list[list[float]]:
        rows = []
        for r in range(self.rowCount()):
            texts = [
                "0" if self.cellWidget(r, c) else self.item(r, c).text().strip() if self.item(r, c) else ""
                for c in range(self.fields)
            ]
            if not any(t for c, t in enumerate(texts) if not self.cellWidget(r, c)):
                continue
            try:
                rows.append([parse_value(t) for t in texts])
            except ValueError as exc:
                raise InputError(f"{what}, row {r + 1}: enter a number in every column.") from exc
        return rows


class HoleTable(StepTable):
    def __init__(self, heads: list[str], changed) -> None:
        super().__init__(heads, changed)
        for c, wide in enumerate((178, 50, 54, 60, 52, 104)):
            self.horizontalHeader().setSectionResizeMode(c, QHeaderView.Fixed)
            self.setColumnWidth(c, wide)
        self.setFixedHeight(168)

    def add(self, values=(), note: str = "", shape: str = "round", end: str = "left") -> None:
        super().add(values, note)
        r = self.rowCount() - 1
        for c, options in ((0, SHAPES), (5, ENDS)):
            box = QComboBox()
            for text, data in options:
                box.addItem(text, data)
            box.setCurrentIndex(max(0, box.findData(shape if c == 0 else end)))
            box.currentIndexChanged.connect(lambda _i: self._changed())
            self.setCellWidget(r, c, box)
        for c in (2, 3, 4):
            if not self.item(r, c).text():
                self.item(r, c).setText("0")
        self._changed()

    def cuts(self) -> list[Cut]:
        out = []
        for r, (_, size, x, y, depth, _) in enumerate(self.numbers("Holes")):
            kinds = [self.cellWidget(r, c).currentData() if self.cellWidget(r, c) else None for c in (0, 5)]
            out.append(Cut(shape=kinds[0] or "round", size=size, x=x, y=y, end=kinds[1] or "left", depth=depth))
        return out


class PartDialog(QDialog):
    """``part()`` is the PartInput after the dialog was accepted."""

    def __init__(self, picture: QPixmap | None, why: str = "", start=None, numbers=(), parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Enter the part by hand")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.resize(1380, 900)
        self._part: PartInput | None = None
        hints = start if hasattr(start, "part") else None  # a Suggestion says where its sizes come from
        start = hints.part if hints else start
        form = QWidget()
        lay = QVBoxLayout(form)
        head = QLabel(
            (why + "<br><br>" if why else "")
            + (
                "<b>The app measured these sizes on the sheet. Compare each one with the printed size and correct it.</b> "
                if hints
                else "Enter the part from the sheet on the left: its steps from one end to the other, then holes beside it. "
            )
            + "The small picture shows what will be built."
        )
        head.setWordWrap(True)
        lay.addWidget(head)
        if numbers:
            seen = QLabel("Numbers recognised on the sheet: " + "   ".join(f"{n:g}" for n in sorted(numbers, reverse=True)[:24]))
            seen.setWordWrap(True)
            seen.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lay.addWidget(seen)
        self.outside = StepTable(["Outside Ø (mm)", "Length (mm)"], self._refresh)
        self.inside = StepTable(["Inside Ø (mm), 0 = solid", "Length (mm)"], self._refresh)
        self.holes = HoleTable(["Shape", "Size", "X (up)", "Y (left)", "Depth", "From"], self._refresh)
        self.offset = QLineEdit("0")
        self.offset.textChanged.connect(lambda _t: self._refresh())
        self.preview = Preview()
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(24)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = self.buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Build the model")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        for title, table in (
            ("Outside, from the left end", self.outside),
            ("Inside (bore), from the left end", self.inside),
            ("Holes beside the axis (X, Y from the centre; depth 0 = through)", self.holes),
        ):
            group = QGroupBox(title)
            row = QHBoxLayout(group)
            row.addWidget(table, 1)
            side = QVBoxLayout()
            for text, slot in (("Add", lambda _=False, t=table: t.add()), ("Remove", lambda _=False, t=table: t.drop())):
                b = QPushButton(text)
                b.setAutoDefault(False)
                b.clicked.connect(slot)
                side.addWidget(b)
            side.addStretch(1)
            row.addLayout(side)
            lay.addWidget(group)
        off = QFormLayout()
        off.addRow("Distance of the bore axis from the outside axis (mm)", self.offset)
        self.rims = {}
        both = QHBoxLayout()
        for end, text in (("left", "Left:"), ("right", "Right:")):
            kind, size = QComboBox(), QLineEdit("0")
            for name, data in RIMS:
                kind.addItem(name, data)
            kind_now, size_now = (start.edges if start else {}).get(end, (None, 0.0))
            kind.setCurrentIndex(max(0, kind.findData(kind_now)))
            size.setText(f"{size_now:g}")
            size.setEnabled(kind_now is not None)
            kind.currentIndexChanged.connect(
                lambda _i, k=kind, s=size: (s.setEnabled(k.currentData() is not None), self._refresh())
            )
            size.textChanged.connect(lambda _t: self._refresh())
            self.rims[end] = (kind, size)
            for w in (QLabel(text), kind, size):
                both.addWidget(w)
        off.addRow("Outer rim (size in mm)", both)
        lay.addLayout(off)
        lay.addStretch(1)
        split = QSplitter()
        if picture is not None and not picture.isNull():
            split.addWidget(PictureView(picture))
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.NoFrame)
        area.setWidget(form)
        right = QWidget()
        below = QVBoxLayout(right)
        below.setContentsMargins(0, 0, 0, 0)
        below.addWidget(area, 1)
        for w in (self.preview, self.status, self.buttons):  # always in sight
            below.addWidget(w)
        split.addWidget(right)
        split.setSizes([620, 740])
        QVBoxLayout(self).addWidget(split)
        if start:
            for rows, table, notes in (
                (start.outside, self.outside, hints.outside if hints else []),
                (start.inside, self.inside, hints.inside if hints else []),
            ):
                for i, row in enumerate(rows):
                    table.add(row, notes[i] if i < len(notes) else "")
            for i, c in enumerate(start.cuts):
                note = hints.holes[i] if hints and i < len(hints.holes) else ""
                self.holes.add((None, c.size, c.x, c.y, c.depth), note, c.shape, c.end)
            self.offset.setText(f"{start.bore_offset:g}")
        else:
            self.outside.add()
            self.inside.add()
        self._refresh()

    def _refresh(self) -> None:
        if not hasattr(self, "rims") or len(self.rims) < 2:
            return
        self._part = None
        try:
            part = PartInput(
                outside=[tuple(r) for r in self.outside.numbers("Outside")],
                inside=[tuple(r) for r in self.inside.numbers("Inside")],
                bore_offset=parse_value(self.offset.text() or "0"),
                cuts=self.holes.cuts(),
                edges={
                    end: (kind.currentData(), parse_value(size.text() or "0"))
                    for end, (kind, size) in self.rims.items()
                    if kind.currentData()
                },
            )
            check(part)
        except InputError as exc:
            self.status.setText(str(exc))
            self.status.setStyleSheet("color:#d97706; font-weight:600;")
        except ValueError:
            self.status.setText("The distance of the bore axis and the size of a rim must be numbers.")
            self.status.setStyleSheet("color:#d97706; font-weight:600;")
        else:
            self._part = part
            self.status.setText(f"Length {part.length:g} mm. The model is not compared with the drawing: check it yourself.")
            self.status.setStyleSheet("color:#2e9e4f;")
        self.ok.setEnabled(self._part is not None)
        self.preview.part = self._part
        self.preview.update()

    def part(self) -> PartInput:
        return self._part

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Enter in a field must not start the build
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not self.ok.hasFocus():
            return
        super().keyPressEvent(event)
