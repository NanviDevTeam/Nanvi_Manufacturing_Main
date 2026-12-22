"""Main window: project tree, drawing/3D tabs, dimension table, log panel, toolbar."""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.themes import LOW_CONFIDENCE, apply_theme
from app.widgets.check_view import STATUS_COLOR
from app.widgets.drawing_view import DrawingView
from app.workers import Job
from core.importers import RASTER_EXTENSIONS, SUPPORTED_EXTENSIONS, load_drawing
from core.models.drawing import DrawingDocument, Projection, Units
from core.models.recipe import PartFamily
from core.validate.drawing_check import STATUS_TEXT

log = logging.getLogger(__name__)
APP_VERSION = "0.12.0"
PICTURES = " ".join(f"*{e}" for e in sorted(RASTER_EXTENSIONS))
OPEN_FILTER = (
    f"Drawings (*.pdf *.dxf *.dwg {PICTURES});;PDF (*.pdf);;DXF/DWG (*.dxf *.dwg);;Scanned pictures ({PICTURES});;All files (*)"
)

DIM_COLUMNS = ["Text", "Type", "Limits", "Built at", "Confidence", "Tags", "Used for", "Check"]


class _LogBridge(QObject, logging.Handler):
    """Forwards log records to the GUI thread."""

    message = Signal(str, int)

    def __init__(self) -> None:
        QObject.__init__(self)
        logging.Handler.__init__(self, logging.INFO)
        self.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:  # type: ignore[override]
        try:
            self.message.emit(self.format(record), record.levelno)
        except RuntimeError:  # widget already destroyed at shutdown
            pass


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("DrawTo3D")
        self.resize(1500, 920)
        self.setAcceptDrops(True)
        self.settings = QSettings("DrawTo3D", "DrawTo3D")
        self.document: DrawingDocument | None = None
        self._job: Job | None = None
        self._after_job = None  # runs once the current job has fully ended
        self._draft_values: dict[str, dict[str, float]] = {}  # sizes entered in this session
        self._draft_parts: dict = {}  # parts entered by hand in this session
        self._pictures = tempfile.TemporaryDirectory(prefix="drawto3d_", ignore_cleanup_errors=True)
        self._suggested: dict = {}  # what the app measured for the form, by drawing

        self._build_central()
        self._build_left_dock()
        self._build_right_dock()
        self._build_bottom_dock()
        self._build_actions()
        self._build_status_bar()

        self._log_bridge = _LogBridge()
        self._log_bridge.message.connect(self._append_log)
        logging.getLogger().addHandler(self._log_bridge)
        log.info("DrawTo3D %s ready. Open a drawing (PDF, DXF or a scan) to begin.", APP_VERSION)

    # ------------------------------------------------------------------ layout
    def _build_central(self) -> None:
        self.tabs = QTabWidget()
        self.drawing_view = DrawingView()
        self.drawing_view.spanClicked.connect(self._on_span_clicked)
        self.tabs.addTab(self.drawing_view, "Drawing")
        from app.widgets.model_view import ModelView

        self.model_view = ModelView()
        self.model_view.set_material(self.settings.value("material"))
        self.model_view.materialChanged.connect(self._on_material)
        self.model_view.saveRequested.connect(self.save_step_dialog)
        self.model_view.pictureRequested.connect(self.realistic_picture)
        self.tabs.addTab(self.model_view, "3D Model")
        from app.widgets.check_view import CheckView

        self.check_view = CheckView()
        self.tabs.addTab(self.check_view, "Check")
        self.setCentralWidget(self.tabs)

    def _build_left_dock(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        form = QFormLayout()
        self.family_combo = QComboBox()
        for fam in PartFamily:
            self.family_combo.addItem(fam.value.replace("_", " ").title(), fam)
        self.family_combo.setCurrentIndex(list(PartFamily).index(PartFamily.UNKNOWN))
        self.family_combo.setToolTip("Set to Revolved when a section view is converted; you can set it by hand.")
        self.projection_combo = QComboBox()
        for p in Projection:
            self.projection_combo.addItem(p.value.replace("_", " ").title(), p)
        self.projection_combo.currentIndexChanged.connect(self._on_projection_edited)
        self.units_combo = QComboBox()
        for u in Units:
            self.units_combo.addItem(u.value, u)
        self.units_combo.currentIndexChanged.connect(self._on_units_edited)
        form.addRow("Part family", self.family_combo)
        form.addRow("Projection", self.projection_combo)
        form.addRow("Units", self.units_combo)
        lay.addLayout(form)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Item", "Value"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        lay.addWidget(self.tree)
        dock = QDockWidget("Project", self)
        dock.setObjectName("dock_project")
        dock.setWidget(w)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.dock_project = dock

    def _build_right_dock(self) -> None:
        self.dim_table = QTableWidget(0, len(DIM_COLUMNS))
        self.dim_table.setHorizontalHeaderLabels(DIM_COLUMNS)
        self.dim_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.dim_table.setAlternatingRowColors(True)
        dock = QDockWidget("Dimensions && Recipe", self)
        dock.setObjectName("dock_dims")
        dock.setWidget(self.dim_table)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.dock_dims = dock

    def _build_bottom_dock(self) -> None:
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        dock = QDockWidget("Log && Validation", self)
        dock.setObjectName("dock_log")
        dock.setWidget(self.log_view)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)
        self.dock_log = dock

    def _build_actions(self) -> None:
        tb = self.addToolBar("Main")
        tb.setObjectName("toolbar_main")
        tb.setMovable(False)

        def act(text: str, slot=None, shortcut=None, later: str | None = None) -> QAction:
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if slot:
                a.triggered.connect(slot)
            if later:
                a.setEnabled(False)
                a.setToolTip(f"{text}: arrives in {later}")
            tb.addAction(a)
            return a

        self.act_open = act("Open", self.open_dialog, QKeySequence.Open)
        self.act_convert = act("Convert to STEP…", self.convert_dialog, "Ctrl+E")
        self.act_convert.setToolTip("Build the 3D model from the drawing's dimensions and export STEP + report")
        self.act_convert.setEnabled(False)
        self.act_compare = act("Convert + compare with STEP…", lambda: self.convert_dialog(compare=True))
        self.act_compare.setEnabled(False)
        self.act_hand = act("Enter by hand…", lambda: self.part_dialog())
        self.act_hand.setToolTip("Type the steps and holes of the part beside its drawing")
        self.act_hand.setEnabled(False)
        tb.addSeparator()
        act("Fit", self.drawing_view.fit, "F")
        self.act_settings = act("Settings", self._settings_dialog)

        m_file = self.menuBar().addMenu("&File")
        m_file.addAction(self.act_open)
        m_file.addAction(self.act_convert)
        m_file.addAction(self.act_compare)
        m_file.addAction(self.act_hand)
        self.recent_menu = m_file.addMenu("Open recent")
        self._refresh_recent()
        m_file.addSeparator()
        m_file.addAction("Exit", self.close)
        m_view = self.menuBar().addMenu("&View")
        for name in ("light", "dark"):
            m_view.addAction(f"{name.title()} theme", lambda n=name: self.set_theme(n))
        m_view.addSeparator()
        for d in (self.dock_project, self.dock_dims, self.dock_log):
            m_view.addAction(d.toggleViewAction())
        m_help = self.menuBar().addMenu("&Help")
        m_help.addAction("About", self._about)

    def _build_status_bar(self) -> None:
        sb = self.statusBar()
        self.status_label = QLabel("No drawing")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setVisible(False)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_job)
        self.zoom_label = QLabel("")
        self.drawing_view.zoomChanged.connect(lambda z: self.zoom_label.setText(f"Zoom {z:.2f} px/mm"))
        sb.addWidget(self.status_label, 1)
        sb.addPermanentWidget(self.zoom_label)
        sb.addPermanentWidget(self.progress)
        sb.addPermanentWidget(self.cancel_btn)

    # ------------------------------------------------------------- open/import
    def open_dialog(self) -> None:
        start = self.settings.value("last_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open drawing", start, OPEN_FILTER)
        if path:
            self.open_file(path)

    def open_file(self, path: str, blocking: bool = False) -> None:
        """Import a drawing in a background thread (``blocking`` is for tests/CLI)."""
        p = Path(path)
        ext = p.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            QMessageBox.warning(self, "Unsupported file", f"{p.name}: unsupported file type.")
            return
        if self._job is not None:
            log.warning("A job is already running.")
            return
        self.settings.setValue("last_dir", str(p.parent))
        log.info("Importing %s ...", p.name)
        if blocking:
            self._on_loaded(load_drawing(p))
            return
        self._job = Job(load_drawing, p)
        self._job.worker.progress.connect(self.progress.setValue)
        self._job.when_done(self._on_loaded, self._on_failed, lambda: log.info("Import cancelled."))
        self._job.thread.finished.connect(self._job_done)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.cancel_btn.setVisible(True)
        self.act_open.setEnabled(False)
        self._job.start()

    # ------------------------------------------------------------- convert
    def convert_dialog(self, compare: bool = False) -> None:
        if not getattr(self, "document", None) or self._job is not None:
            return
        src = Path(self.document.source_path)
        self._read_sizes(src, lambda values: self._choose_output(src, compare, values))

    def _read_sizes(self, src: Path, then) -> None:
        """Read the drawing in the background, let the user settle the open sizes, then ``then(values)``."""
        from core.choices import propose

        log.info("Reading the sizes of %s ...", src.name)

        def ask(questions) -> None:
            self._after_job = lambda: self._ask_values(src, questions, then)

        self._run_job(ask, "Reading the sizes", propose, self.document)

    def part_dialog(self, why: str = "") -> None:
        """Enter the part by hand beside its sheet: there is always a way to a model."""
        from app.widgets.part_dialog import PartDialog
        from core.analysis.measured import printed_numbers
        from core.manual import build_by_hand

        doc = getattr(self, "document", None)
        if doc is None or self._job is not None:
            return
        src = Path(doc.source_path)
        start = self._draft_parts.get(str(src))
        if start is None and str(src) not in self._suggested:
            from core.pipeline import propose_part

            def then(got) -> None:
                self._suggested[str(src)] = got
                self._after_job = lambda: self.part_dialog(why)

            self._run_job(then, "Measuring the part", propose_part, doc)
            return
        start = start or self._suggested.get(str(src))
        numbers = [n.value for n in printed_numbers(doc.pages[0]) if n.weight >= 1] if doc.pages else []
        dlg = PartDialog(_sheet_picture(doc), why, start, numbers, self)
        if dlg.exec() != PartDialog.Accepted:
            log.info("No part was entered.")
            return
        part = self._draft_parts[str(src)] = dlg.part()
        folder = Path(self.settings.value("last_export_dir", str(src.parent)))
        out, _ = QFileDialog.getSaveFileName(self, "Export STEP", str(folder / (src.stem + ".step")), "STEP files (*.step *.stp)")
        if not out:
            return
        self.settings.setValue("last_export_dir", str(Path(out).parent))
        self._run_job(self._on_converted, "Building the part", build_by_hand, doc, part, out, self.model_view.material())

    def _ask_values(self, src: Path, questions, then) -> None:
        from app.widgets.values_dialog import ValuesDialog
        from core.choices import remembered

        if not questions:
            log.info("The drawing leaves no size open.")
            then({})
            return
        previous = self._draft_values.get(str(src)) or remembered(src)
        dlg = ValuesDialog(questions, previous, self)
        if dlg.exec() != ValuesDialog.Accepted:
            if dlg.by_hand:
                self.part_dialog()
                return
            log.info("Conversion cancelled.")
            return
        values = dlg.values()
        self._draft_values[str(src)] = values  # kept for another try if the build fails
        for q in questions:
            if abs(values[q.key] - q.suggested) > 1e-9:
                log.info("Your size: %s built at %.10g (suggested %.10g)", q.text, values[q.key], q.suggested)
        then(values)

    def _choose_output(self, src: Path, compare: bool, values: dict[str, float]) -> None:
        start = str(Path(self.settings.value("last_export_dir", str(src.parent))) / (src.stem + ".step"))
        out, _ = QFileDialog.getSaveFileName(self, "Export STEP", start, "STEP files (*.step *.stp)")
        if not out:
            return
        ref = None
        if compare:
            ref, _ = QFileDialog.getOpenFileName(
                self, "Reference STEP to compare with", str(src.parent), "STEP files (*.step *.stp)"
            )
            if not ref:
                return
        self.settings.setValue("last_export_dir", str(Path(out).parent))
        self.convert_file(str(src), out, ref, values=values)

    def convert_file(self, src: str, out: str, ref: str | None = None, blocking: bool = False, values=None) -> None:
        log.info("Converting %s → %s ...", Path(src).name, Path(out).name)
        look = self.model_view.material()
        if blocking:
            self._on_converted(_convert_with_preview(src, out, ref, values, look))
            return
        self._run_job(self._on_converted, "Conversion", _convert_with_preview, src, out, ref, values, look)

    def _on_material(self, name: str) -> None:
        self.settings.setValue("material", name)
        res = getattr(self, "last_conversion", None)
        if res is not None and getattr(res.look, "name", None) != name:
            log.info("Material: %s. Press Save STEP to put it into the STEP file.", name)

    def realistic_picture(self) -> None:
        """A photo-like picture of the model as it is shown, made by Blender in the background."""
        from core.export.blender import find_blender, render_picture

        if self._job is not None or self.model_view.solid is None:
            return
        blender = find_blender(self.settings.value("blender")) or self._ask_for_blender()
        if blender is None:
            return
        shape, view = self.model_view.picture_input()
        out = Path(self._pictures.name) / "picture.png"
        log.info("Blender is making the picture (%s). This can take a few minutes.", blender)
        look = self.model_view.material()
        self._run_job(self._on_picture, "The picture", render_picture, blender, shape, look, view, out)

    def _ask_for_blender(self) -> Path | None:
        box = QMessageBox(QMessageBox.Information, "Blender is needed", "", QMessageBox.Cancel, self)
        box.setText(
            "The realistic picture is made by Blender, a free program that was not found on this computer.\n\n"
            "Install it from blender.org and press the button again. If you already have it, show DrawTo3D where it is."
        )
        choose = box.addButton("Choose blender.exe…", QMessageBox.ActionRole)
        box.exec()
        if box.clickedButton() is not choose:
            return None
        path, _ = QFileDialog.getOpenFileName(self, "Where is Blender?", "", "Blender (blender.exe)")
        if not path:
            return None
        self.settings.setValue("blender", path)
        return Path(path)

    def _on_picture(self, picture) -> None:
        from app.widgets.picture_dialog import PictureDialog

        log.info("The picture is ready.")
        res = getattr(self, "last_conversion", None)
        start = Path(res.step_path or res.recipe.source_drawing) if res is not None else Path("part")
        self._after_job = lambda: PictureDialog(picture, start.with_suffix(".png"), self).exec()

    def save_step_dialog(self) -> None:
        """Write the model again, with the material chosen now."""
        res = getattr(self, "last_conversion", None)
        if res is None:
            return
        start = str(res.step_path or Path(res.recipe.source_drawing).with_suffix(".step"))
        out, _ = QFileDialog.getSaveFileName(self, "Save STEP", start, "STEP files (*.step *.stp)")
        if out:
            self.save_step(out)

    def save_step(self, out: str) -> bool:
        import json

        res = self.last_conversion
        try:
            res.save_step(out, self.model_view.material())
            report = json.dumps(res.report(), indent=2, default=str)
            Path(out).with_suffix(".report.json").write_text(report, encoding="utf-8")
        except (OSError, RuntimeError) as exc:
            log.error("The STEP file could not be saved: %s", exc)
            QMessageBox.critical(self, "Not saved", f"{exc}\n\nIs the file open in another program?")
            return False
        log.info("STEP written: %s", res.step_path)
        log.info("In the STEP file: %s", _carried(res))
        if (res.verification or {}).get("verdict") == "FAIL":
            log.warning("The check of this model failed. Do not use this STEP file as it is.")
        return True

    def _run_job(self, on_done, what: str, fn, *args) -> None:
        self._job = Job(fn, *args)
        self._job.worker.progress.connect(self.progress.setValue)
        self._job.when_done(
            on_done,
            lambda m: self._on_job_failed(what, m),
            lambda: log.info("%s cancelled.", what),
        )
        self._job.thread.finished.connect(self._job_done)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.cancel_btn.setVisible(True)
        self.act_open.setEnabled(False)
        self.act_convert.setEnabled(False)
        self.act_compare.setEnabled(False)
        self.act_hand.setEnabled(False)
        self._job.start()

    def _on_job_failed(self, what: str, message: str) -> None:
        kind, _, text = message.partition(": ")
        if kind in ("NotReadable", "InputError"):
            log.warning("%s", text)
            self._after_job = lambda: self.part_dialog(text)  # when the worker is gone
            return
        log.error("%s failed: %s", what, message)
        QMessageBox.critical(self, f"{what} failed", message)

    def _on_converted(self, res) -> None:
        import json

        from core.validate.drawing_check import VERDICT_TEXT, reasons

        self.last_conversion = res
        self._remember_values(res)
        self._show_conversion(res)
        rep = Path(res.step_path).with_suffix(".report.json")
        rep.write_text(json.dumps(res.report(), indent=2, default=str), encoding="utf-8")
        c = res.checks
        check = res.verification or {"verdict": "NOT CHECKED", "reason": "No check was run."}
        verdict, why = VERDICT_TEXT[check["verdict"]], reasons(check)
        level = {"PASS": logging.INFO, "FAIL": logging.ERROR}.get(check["verdict"], logging.WARNING)
        lines = [
            f"STEP written: {res.step_path}",
            f"In the STEP file: {_carried(res)}",
            f"Report: {rep}",
            f"Valid solid: {c.get('valid')}   Volume: {c.get('volume_mm3'):.3f} mm³",
            f"Diameters: {', '.join(f'Ø{d:g}' for d in c.get('diameters', []))}   "
            f"Fillets: {', '.join(f'R{r:g}' for r in c.get('fillet_radii', []))}",
        ]
        if "mass_kg" in c and "title_block_mass_kg" in c:
            lines.append(f"Mass: {c['mass_kg']:.4f} kg (title block {c['title_block_mass_kg']} kg, {c['mass_diff_pct']:+.2f}%)")
        elif "mass_kg" in c:
            lines.append(f"Mass: {c['mass_kg']:.4f} kg ({res.recipe.material})")
        if res.comparison:
            cm = res.comparison
            lines.append(
                f"Compared with {Path(cm['reference']).name}: volume diff {cm['volume_diff_pct']:.2e}%, "
                f"max deviation {cm['max_deviation_mm']:.2e} mm → {'PASS' if cm['pass'] else 'FAIL'}"
            )
        lines.append(f"Time: {res.timings.get('total', 0):.1f} s")
        notes = res.recipe.revolved.notes if res.recipe.revolved else []
        info = res.recipe.revolved.info if res.recipe.revolved else []
        lines += info
        for line in lines:
            log.info(line)
        log.log(level, "Check against the drawing: %s", verdict)
        for r in why:
            log.info("  %s", r)
        for n in notes:
            log.warning("Review: %s", n)
        text = f"{verdict}\n• " + "\n• ".join(why) + "\n\n" + "\n".join(lines)
        if notes:
            text += "\n\nPlease review:\n• " + "\n• ".join(notes)
        if check["verdict"] == "FAIL":
            box = QMessageBox(QMessageBox.Warning, "Converted, but the check failed", "", QMessageBox.Close, self)
            box.setText(text + "\n\nDo not use this STEP file as it is.")
            by_hand = box.addButton("Enter the part by hand…", QMessageBox.ActionRole)
            box.exec()
            if box.clickedButton() is by_hand:
                if self._job is None:
                    self.part_dialog()
                else:
                    self._after_job = self.part_dialog
        else:
            QMessageBox.information(self, "Conversion complete", text)

    def _remember_values(self, res) -> None:
        from core.choices import keys_of, remember

        if res.section is None:  # entered by hand
            return
        dims = res.section.dims
        chosen = {k: d.parsed.chosen for k, d in zip(keys_of(dims), dims, strict=True) if d.parsed.chosen is not None}
        if not chosen or (res.verification or {}).get("verdict") == "FAIL":
            return
        try:
            remember(res.recipe.source_drawing, chosen)
        except OSError:
            log.warning("Your sizes could not be saved for next time.")

    def _show_conversion(self, res) -> None:
        """Model tab, part family, dimension 'Used for' column and tree after a conversion."""
        tb = res.recipe.title_block
        title = " ".join(x for x in ((tb.drawing_number if tb else None), (tb.title if tb else None)) if x)
        self.model_view.set_model(res.solid, res.dimension_use, title or Path(res.recipe.source_drawing).stem, res.section)
        self.check_view.set_result(res.verification)
        verdict = (res.verification or {}).get("verdict", "NOT CHECKED")
        mark = {"PASS": "✓", "FAIL": "✗"}.get(verdict, "!")
        self.tabs.setTabText(self.tabs.indexOf(self.check_view), f"Check {mark}")
        self.tabs.setCurrentWidget(self.model_view)
        self._set_combo(self.family_combo, res.recipe.family)
        # same text can occur twice on a sheet: hand the results out in sheet order
        used: dict[str, list[dict]] = {}
        for d in res.dimension_use:
            used.setdefault(d["text"], []).append(d)
        col, built = DIM_COLUMNS.index("Used for"), DIM_COLUMNS.index("Built at")
        for r in range(self.dim_table.rowCount()):
            item = self.dim_table.item(r, 0)
            if item and used.get(item.text()):
                d = used[item.text()].pop(0)
                self.dim_table.setItem(r, col, QTableWidgetItem(d["used_for"]))
                self.dim_table.setItem(r, built, QTableWidgetItem(f"{d['build_value']:.10g}"))
        results: dict[str, list[dict]] = {}
        for d in (res.verification or {}).get("dimensions", []):
            results.setdefault(d["text"], []).append(d)
        col = DIM_COLUMNS.index("Check")
        for r in range(self.dim_table.rowCount()):
            item = self.dim_table.item(r, 0)
            if item and results.get(item.text()):
                d = results[item.text()].pop(0)
                shown = "" if d["measured"] is None else f" ({d['measured']:.10g})"
                cell = QTableWidgetItem(STATUS_TEXT[d["status"]] + shown)
                cell.setForeground(STATUS_COLOR[d["status"]])
                cell.setToolTip(d.get("why") or (f"Model: {d['measured']:.10g}" if d["measured"] is not None else ""))
                self.dim_table.setItem(r, col, cell)
        self._populate_tree()

    def _cancel_job(self) -> None:
        if self._job:
            self._job.cancel()

    def _job_done(self) -> None:
        self._job = None
        self.progress.setVisible(False)
        self.cancel_btn.setVisible(False)
        self.act_open.setEnabled(True)
        has_doc = getattr(self, "document", None) is not None
        self.act_convert.setEnabled(has_doc)
        self.act_compare.setEnabled(has_doc)
        self.act_hand.setEnabled(has_doc)
        then, self._after_job = self._after_job, None
        if then:
            then()

    def _on_failed(self, message: str) -> None:
        log.error("Import failed: %s", message)
        QMessageBox.critical(self, "Import failed", message)

    def _on_loaded(self, doc: DrawingDocument) -> None:
        self.document = doc
        self.check_view.clear()  # the old result belongs to the previous drawing
        self.tabs.setTabText(self.tabs.indexOf(self.check_view), "Check")
        self.act_convert.setEnabled(True)
        self.act_compare.setEnabled(True)
        self.act_hand.setEnabled(True)
        page = doc.pages[0] if doc.pages else None
        self.drawing_view.set_page(page)
        self._add_recent(doc.source_path)
        name = Path(doc.source_path).name
        self.setWindowTitle(f"DrawTo3D – {name}")
        if page:
            self.status_label.setText(
                f"{name}: {len(doc.pages)} page(s), sheet {page.width_mm:.0f} × {page.height_mm:.0f} mm, "
                f"{len(page.segments)} segments, {len(page.texts)} text spans"
            )
        for w in doc.import_warnings:
            log.warning(w)
        self._populate_dims()
        self._populate_tree()
        tb = doc.title_block
        if tb:
            self._set_combo(self.projection_combo, tb.projection)
            self._set_combo(self.units_combo, tb.units)
            for f in tb.flags:
                (log.warning if f.level in ("warning", "question") else log.info)("Title block: %s", f.message)
            if tb.confidential:
                log.warning(
                    "Sheet is marked %s. AI-assist uploads will require explicit permission.", ", ".join(tb.confidential_words)
                )
        log.info("Import complete.")

    # ----------------------------------------------------------------- panels
    def _populate_tree(self) -> None:
        self.tree.clear()
        doc = self.document
        if doc is None:
            return
        root = QTreeWidgetItem([Path(doc.source_path).name, doc.source_kind.value])
        self.tree.addTopLevelItem(root)
        pages = QTreeWidgetItem(root, ["Pages", str(len(doc.pages))])
        for p in doc.pages:
            QTreeWidgetItem(pages, [f"Page {p.index + 1}", f"{p.width_mm:.0f} × {p.height_mm:.0f} mm"])
        tb = doc.title_block
        if tb:
            tbi = QTreeWidgetItem(root, ["Title block", ""])
            scale = f"{tb.sheet_scale[0]:g}:{tb.sheet_scale[1]:g}" if tb.sheet_scale else None
            gt = ", ".join(f"{k} dp ±{v:g}" for k, v in sorted(tb.general_tolerances.linear.items()))
            if tb.general_tolerances.angular_deg is not None:
                gt += f"{', ' if gt else ''}angle ±{tb.general_tolerances.angular_deg:g}°"
            fields = [
                ("Title", tb.title, "title"),
                ("Drawing number", tb.drawing_number, "drawing_number"),
                ("Revision", tb.revision, None),
                ("Scale", scale, "scale"),
                ("Units", tb.units.value, "units"),
                ("Projection", tb.projection.value, "projection"),
                ("General tolerances", gt or None, "general_tolerances"),
                ("Material", tb.material, None),
                ("Finish", tb.finish, None),
                ("Mass", f"{tb.mass_kg:g} kg" if tb.mass_kg is not None else None, None),
                ("Confidential", ", ".join(tb.confidential_words) or "no", None),
            ]
            flagged = {f.field for f in tb.flags if f.level in ("warning", "question")}
            for label, value, key in fields:
                it = QTreeWidgetItem(tbi, [label, value if value else "—"])
                if key in flagged or (label == "Confidential" and tb.confidential):
                    it.setForeground(1, LOW_CONFIDENCE)
                    it.setToolTip(1, "; ".join(f.message for f in tb.flags if f.field == key) or "Check this value")
            tbi.setExpanded(True)
        has_section = any(
            re.match(r"^\s*SECT(?:ION)?\.?\s+([A-Z]{1,2})\s*-\s*\1\s*$", t.text, re.I)
            for p in self.document.pages
            for t in p.texts
        )
        QTreeWidgetItem(root, ["Views", "section view found" if has_section else "no section view label found"])
        QTreeWidgetItem(root, ["Dimensions", f"{self.dim_table.rowCount()} found (see Dimensions panel)"])
        res = getattr(self, "last_conversion", None)
        if (
            res is not None
            and Path(res.recipe.source_drawing).resolve() == Path(self.document.source_path).resolve()
            and res.recipe.revolved
        ):
            faces = res.checks.get("faces", {})
            QTreeWidgetItem(root, ["Model", "revolved, " + ", ".join(f"{n} {k}" for k, n in faces.items())])
        else:
            QTreeWidgetItem(root, ["Model", "not built yet"])
        root.setExpanded(True)

    def _populate_dims(self) -> None:
        """M1: show DIMENSION entities stored in DXF files. Text parsing is M2."""
        self.dim_table.setRowCount(0)
        if not self.document:
            return
        for page in self.document.pages:
            for d in page.source_dimensions:
                r = self.dim_table.rowCount()
                self.dim_table.insertRow(r)
                vals = [
                    d.text_override or "<>",
                    "DXF dimension",
                    "",
                    f"{d.measurement:.4f}" if d.measurement is not None else "",
                    "stored value",
                    "",
                    "",
                ]
                for c, v in enumerate(vals):
                    self.dim_table.setItem(r, c, QTableWidgetItem(v))
        # Dimension text found on the sheet (stacked limits, Ø, R, chamfers, MIN/MAX, (ref), [basic]).
        from core.analysis.section_profile import drawing_dimensions

        for page in self.document.pages:
            try:
                found = drawing_dimensions(page)
            except Exception:  # noqa: BLE001 - the table is informative only
                log.exception("Dimension parsing failed")
                continue
            for d in found:
                pd = d.parsed
                r = self.dim_table.rowCount()
                self.dim_table.insertRow(r)
                tags = [
                    t
                    for t, on in (("ref", pd.is_reference), ("basic", pd.is_basic), (pd.limit_kind or "", bool(pd.limit_kind)))
                    if on
                ]
                vals = [
                    d.raw,
                    pd.kind.value + (f" ×{pd.multiplier}" if pd.multiplier > 1 else ""),
                    pd.tol_text,
                    f"{pd.value:.10g}",
                    f"{d.confidence:.2f}",
                    ", ".join(tags),
                    "",
                ]
                for c, v in enumerate(vals):
                    it = QTableWidgetItem(v)
                    if pd.flags or d.confidence < 0.8:
                        it.setForeground(LOW_CONFIDENCE)
                        it.setToolTip(" ".join(pd.flags) or "Low confidence: please check")
                    self.dim_table.setItem(r, c, it)

    def _on_span_clicked(self, index: int) -> None:
        if not self.document:
            return
        span = self.document.pages[0].texts[index]
        self.drawing_view.show_bbox(span.bbox)
        log.info(
            "Text '%s' at (%.2f, %.2f) mm, height %.2f mm, angle %.1f°",
            span.text,
            span.bbox[0],
            span.bbox[1],
            span.size,
            span.angle,
        )

    def _on_projection_edited(self) -> None:
        if self.document and self.document.title_block:
            new = self.projection_combo.currentData()
            if new != self.document.title_block.projection:
                self.document.title_block.projection = new
                self.document.title_block.flags = [f for f in self.document.title_block.flags if f.field != "projection"]
                log.info("Projection set by user: %s", new.value)
                self._populate_tree()

    def _on_units_edited(self) -> None:
        if self.document and self.document.title_block:
            new = self.units_combo.currentData()
            if new != self.document.title_block.units:
                self.document.title_block.units = new
                self.document.title_block.flags = [f for f in self.document.title_block.flags if f.field != "units"]
                log.info("Units set by user: %s", new.value)
                self._populate_tree()

    @staticmethod
    def _set_combo(combo: QComboBox, value) -> None:
        combo.blockSignals(True)
        combo.setCurrentIndex(max(0, combo.findData(value)))
        combo.blockSignals(False)

    def _append_log(self, text: str, level: int) -> None:
        color = "#e05050" if level >= logging.ERROR else "#f28c28" if level >= logging.WARNING else None
        if color:
            self.log_view.appendHtml(f'<span style="color:{color}">{_esc(text)}</span>')
        else:
            self.log_view.appendHtml(_esc(text))

    # ------------------------------------------------------------ misc
    def set_theme(self, name: str) -> None:
        apply_theme(QApplication.instance(), name)
        self.settings.setValue("theme", name)

    def _settings_dialog(self) -> None:
        QMessageBox.information(
            self,
            "Settings",
            "Theme: View menu.\nAI-assist settings (API key in Windows Credential Manager, model, offline mode) arrive in M6.",
        )

    def _about(self) -> None:
        QMessageBox.about(self, "About DrawTo3D", f"DrawTo3D {APP_VERSION}\n2D engineering drawings → 3D CAD models.")

    def _add_recent(self, path: str) -> None:
        recent = [p for p in (self.settings.value("recent", []) or []) if p != path]
        self.settings.setValue("recent", ([path] + recent)[:10])
        self._refresh_recent()

    def _refresh_recent(self) -> None:
        self.recent_menu.clear()
        for p in self.settings.value("recent", []) or []:
            self.recent_menu.addAction(p, lambda p=p: self.open_file(p))

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            self.open_file(urls[0].toLocalFile())

    def closeEvent(self, event) -> None:  # noqa: N802
        self._after_job = None
        if self._job:
            self._job.cancel()
            self._job.thread.wait(3000)
        logging.getLogger().removeHandler(self._log_bridge)
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(event)


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _carried(res) -> str:
    """What the STEP file says about the material, in words."""
    from core.export.step import material_record

    record = material_record(res.look, res.recipe.material)
    look = "no colour (Standard look)" if res.look is None or res.look.plain else f"{res.look.name} colour"
    if not record:
        return f"{look}, no material name"
    return f"{look}, material '{record[0]}'" + (" as the drawing states" if res.recipe.material else "")


def _sheet_picture(doc):
    """The first page as a picture, upright; None when the source has no pages (DXF)."""
    from PySide6.QtGui import QPixmap

    picture = QPixmap()
    path = Path(doc.source_path)
    try:
        if path.suffix.lower() == ".pdf":
            from core.importers.pdf_vector import render_page_png

            picture.loadFromData(render_page_png(path, rotation=doc.pages[0].rotation if doc.pages else None))
        else:
            picture.load(str(path))
    except Exception as exc:  # noqa: BLE001 - the form works without the picture
        log.debug("No picture of the sheet: %s", exc)
    return None if picture.isNull() else picture


def _convert_with_preview(src, out, ref=None, values=None, look=None, progress=lambda p: None, cancelled=lambda: False):
    """Worker-thread job. (The 3D view is built afterwards in the GUI thread: VTK needs it.)"""
    from core.pipeline import convert

    return convert(src, out, ref, progress=progress, cancelled=cancelled, values=values, look=look)
