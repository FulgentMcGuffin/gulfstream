"""The application shell: step rail, pages, validation dock, and run wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from gulfstream.gui.dialogs import FeaturePromptDialog, PresetDialog, RegimePromptDialog
from gulfstream.gui.document import WorkflowDocument
from gulfstream.gui.pages.config_pages import (
    DetectionPage,
    ExtrasPage,
    FeaturesPage,
    PredictionPage,
    RefinementPage,
)
from gulfstream.gui.pages.data import DataPage
from gulfstream.gui.pages.results import ResultsPage
from gulfstream.gui.pages.run import RunPage
from gulfstream.gui.presets import (
    apply_preset,
    apply_source_preset,
    export_to_cli_yaml,
    list_presets,
    list_source_presets,
)
from gulfstream.gui.runctl import RunController
from gulfstream.gui.spec import Tier
from gulfstream.workflow.bundle import WORKFLOW_SUFFIX, Workflow, load_workflow
from gulfstream.workflow.history import RunRecord, load_run_record
from gulfstream.workflow.materialize import WORKFLOW_FILENAME

_FILE_FILTER = f"Gulfstream workflow (*{WORKFLOW_SUFFIX} *.yaml *.yml)"


class MainWindow(QMainWindow):
    """One window, one open workflow."""

    def __init__(self, workflow: Workflow | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Gulfstream")
        self.resize(1360, 900)
        self.setMinimumSize(QSize(1080, 720))

        self.document = WorkflowDocument(workflow)
        self.runner = RunController(self)
        self._previewing = False

        self._build_ui()
        self._build_menu()
        self._connect()
        self._refresh_all()

    # ------------------------------------------------------------------ ui

    def _build_ui(self) -> None:
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Left: step rail
        rail = QWidget()
        rail.setProperty("role", "rail")
        rail.setFixedWidth(232)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(16, 20, 16, 16)
        rail_layout.setSpacing(10)

        brand = QLabel("Gulfstream")
        brand.setProperty("role", "brand")
        rail_layout.addWidget(brand)
        tagline = QLabel("Regime analysis")
        tagline.setProperty("role", "tagline")
        rail_layout.addWidget(tagline)
        rail_layout.addSpacing(12)

        self._steps = QListWidget()
        self._steps.setProperty("role", "steps")
        self._steps.setFrameShape(QListWidget.Shape.NoFrame)
        self._steps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._steps.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._steps.setWordWrap(False)
        rail_layout.addWidget(self._steps, 1)

        self._expert = QCheckBox("Show every setting")
        self._expert.setToolTip(
            "Reveals every option gulfstream supports. Leave off for the settings "
            "that matter most."
        )
        self._expert.toggled.connect(self._on_tier_changed)
        rail_layout.addWidget(self._expert)

        self._dirty_label = QLabel()
        self._dirty_label.setProperty("role", "tagline")
        rail_layout.addWidget(self._dirty_label)

        layout.addWidget(rail)

        # Right: stacked pages
        self._stack = QStackedWidget()
        layout.addWidget(self._stack, 1)
        self.setCentralWidget(central)

        self.data_page = DataPage(self.document)
        self.features_page = FeaturesPage(self.document)
        self.detection_page = DetectionPage(self.document)
        self.refinement_page = RefinementPage(self.document)
        self.prediction_page = PredictionPage(self.document)
        self.extras_page = ExtrasPage(self.document)
        self.run_page = RunPage(self.document)
        self.results_page = ResultsPage(self.document)

        self.pages = [
            self.data_page,
            self.features_page,
            self.detection_page,
            self.refinement_page,
            self.prediction_page,
            self.extras_page,
            self.run_page,
            self.results_page,
        ]
        for index, page in enumerate(self.pages, start=1):
            self._stack.addWidget(page)
            item = QListWidgetItem(f"{index}.  {page.title}")
            item.setToolTip(page.subtitle)
            self._steps.addItem(item)
        self._steps.currentRowChanged.connect(self._stack.setCurrentIndex)
        self._steps.setCurrentRow(0)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")

    def _build_menu(self) -> None:
        bar = self.menuBar()

        workflow_menu = bar.addMenu("&Workflow")
        self._add_action(
            workflow_menu, "&New", QKeySequence.StandardKey.New, self.new_workflow
        )
        self._add_action(
            workflow_menu, "&Open...", QKeySequence.StandardKey.Open, self.open_workflow
        )
        workflow_menu.addSeparator()
        self._add_action(
            workflow_menu, "&Save", QKeySequence.StandardKey.Save, self.save_workflow
        )
        self._add_action(
            workflow_menu,
            "Save &As...",
            QKeySequence.StandardKey.SaveAs,
            self.save_workflow_as,
        )
        workflow_menu.addSeparator()
        self._add_action(
            workflow_menu, "Start from a &template...", None, self.choose_preset
        )
        self._add_action(
            workflow_menu,
            "Use a sample &data source...",
            None,
            self.choose_source_preset,
        )
        workflow_menu.addSeparator()
        self._add_action(
            workflow_menu, "&Export for the command line...", None, self.export_for_cli
        )
        workflow_menu.addSeparator()
        self._add_action(
            workflow_menu, "&Quit", QKeySequence.StandardKey.Quit, self.close
        )

        run_menu = bar.addMenu("&Run")
        self._add_action(run_menu, "&Preview data", "Ctrl+P", self.preview_data)
        self._add_action(run_menu, "&Run analysis", "Ctrl+R", self.start_run)
        self._add_action(run_menu, "&Stop", "Ctrl+.", self.runner.cancel)
        run_menu.addSeparator()
        self._add_action(run_menu, "Open a previous run...", None, self.open_run)

    def _add_action(self, menu: Any, text: str, shortcut: Any, slot: Any) -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcut(
                QKeySequence(shortcut) if isinstance(shortcut, str) else shortcut
            )
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    # ------------------------------------------------------------- wiring

    def _connect(self) -> None:
        self.document.changed.connect(self._on_document_changed)
        self.document.dirtyChanged.connect(self._on_dirty_changed)
        self.document.validationChanged.connect(self._on_validation)

        self.data_page.previewRequested.connect(self.preview_data)
        self.run_page.runRequested.connect(self.start_run)
        self.run_page.cancelRequested.connect(self.runner.cancel)
        self.results_page.replayRequested.connect(self.replay_run)
        self.results_page.loadConfigRequested.connect(self.load_run_config)

        self.runner.started.connect(self._on_run_started)
        self.runner.logged.connect(self.run_page.append_log)
        self.runner.progressed.connect(
            lambda stage, pct, note: self.run_page.set_progress(pct, note or stage)
        )
        self.runner.stageStarted.connect(
            lambda stage: self.run_page.append_log("INFO", f"--- {stage} ---")
        )
        self.runner.stageFinished.connect(self._on_stage_finished)
        self.runner.prompted.connect(self._on_prompt)
        self.runner.previewed.connect(self._on_preview)
        self.runner.resulted.connect(self._on_result)
        self.runner.failed.connect(self._on_failed)
        self.runner.finished.connect(self._on_finished)
        self.runner.runningChanged.connect(self.run_page.set_running)

    # ------------------------------------------------------------ document

    def _refresh_all(self) -> None:
        for page in self.pages:
            page.refresh()
        self._on_validation(self.document.problems())
        self._on_dirty_changed(self.document.dirty)
        self.results_page.refresh_history()

    def _on_document_changed(self) -> None:
        self.run_page.update_plan()
        self._update_title()

    def _on_dirty_changed(self, dirty: bool) -> None:
        self._dirty_label.setText("Unsaved changes" if dirty else "")
        self._update_title()

    def _on_validation(self, problems: list[str]) -> None:
        self.run_page.set_problems(problems)
        blocking = self.document.workflow.validation_errors()
        if blocking:
            self.statusBar().showMessage(blocking[0])
        elif problems:
            self.statusBar().showMessage(problems[0])
        else:
            self.statusBar().showMessage("Ready")

    def _update_title(self) -> None:
        location = f" — {self.document.path.name}" if self.document.path else ""
        self.setWindowTitle(f"Gulfstream — {self.document.display_name()}{location}")

    def _on_tier_changed(self, expert: bool) -> None:
        tier = Tier.EXPERT if expert else Tier.SIMPLE
        for page in self.pages:
            page.apply_tier(tier)

    # ---------------------------------------------------------- file menu

    def new_workflow(self) -> None:
        if not self._confirm_discard():
            return
        self.document.reset(Workflow())
        self._refresh_all()

    def open_workflow(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open workflow", "", _FILE_FILTER)
        if not path:
            return
        try:
            self.document.load(path)
        except Exception as exc:
            QMessageBox.critical(self, "Could not open", str(exc))
            return
        self._refresh_all()
        self.statusBar().showMessage(f"Opened {Path(path).name}")

    def save_workflow(self) -> bool:
        if self.document.path is None:
            return self.save_workflow_as()
        return self._save_to(self.document.path)

    def save_workflow_as(self) -> bool:
        suggested = (self.document.workflow.meta.name or "workflow") + WORKFLOW_SUFFIX
        path, _ = QFileDialog.getSaveFileName(
            self, "Save workflow", suggested, _FILE_FILTER
        )
        return self._save_to(path) if path else False

    def _save_to(self, path: str | Path) -> bool:
        try:
            saved = self.document.save(path)
        except Exception as exc:
            QMessageBox.critical(self, "Could not save", str(exc))
            return False
        self._update_title()
        self.statusBar().showMessage(f"Saved to {saved}")
        self._update_command_hint()
        return True

    def choose_preset(self) -> None:
        presets = list_presets(self.document.workflow.root_path())
        if not presets:
            QMessageBox.information(
                self,
                "No templates found",
                "The shipped config folder could not be located.",
            )
            return
        dialog = PresetDialog(presets, self)
        if dialog.exec() != PresetDialog.DialogCode.Accepted:
            return
        preset = dialog.selected()
        if preset is None:
            return
        self.document.reset(apply_preset(self.document.workflow, preset))
        self._refresh_all()
        self.statusBar().showMessage(f"Started from template: {preset.name}")

    def choose_source_preset(self) -> None:
        presets = list_source_presets(self.document.workflow.root_path())
        if not presets:
            QMessageBox.information(
                self, "No sample sources found", "None were located."
            )
            return
        dialog = PresetDialog(presets, self)
        dialog.setWindowTitle("Use a sample data source")
        if dialog.exec() != PresetDialog.DialogCode.Accepted:
            return
        preset = dialog.selected()
        if preset is None:
            return
        self.document.reset(apply_source_preset(self.document.workflow, preset))
        self._refresh_all()
        self._steps.setCurrentRow(0)

    def export_for_cli(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Export configuration to")
        if not directory:
            return
        written = export_to_cli_yaml(self.document.workflow, directory)
        QMessageBox.information(
            self,
            "Exported",
            "Written:\n" + "\n".join(str(p) for p in written),
        )

    # ------------------------------------------------------------- running

    def preview_data(self) -> None:
        if self.runner.is_running():
            QMessageBox.information(self, "Busy", "Wait for the current run to finish.")
            return
        self._previewing = True
        self.data_page.set_preview_busy(True)
        self.statusBar().showMessage("Loading your data...")
        self._launch(action="preview")

    def start_run(self) -> None:
        if self.runner.is_running():
            return
        errors = self.document.workflow.validation_errors()
        if errors:
            QMessageBox.warning(self, "Not ready to run", "\n".join(errors))
            return
        self._previewing = False
        self.run_page.clear_log()
        self._steps.setCurrentRow(self.pages.index(self.run_page))
        self._launch(action="detect")

    def _launch(self, *, action: str) -> None:
        workflow = self.document.workflow
        runs_root = workflow.root_path() / workflow.outputs.root
        if not self.runner.start(workflow, action=action, runs_root=runs_root):
            self.statusBar().showMessage("Could not start the run.")
            self.data_page.set_preview_busy(False)

    def replay_run(self, run_dir: str) -> None:
        """Re-run the exact workflow a previous run recorded."""
        path = Path(run_dir) / WORKFLOW_FILENAME
        if not path.is_file():
            QMessageBox.warning(
                self, "Nothing to replay", f"No saved workflow in {run_dir}."
            )
            return
        if not self._confirm_discard():
            return
        self.document.reset(load_workflow(path))
        self._refresh_all()
        self.start_run()

    def load_run_config(self, run_dir: str) -> None:
        """Load a previous run's settings into the editor without running."""
        path = Path(run_dir) / WORKFLOW_FILENAME
        if not path.is_file():
            QMessageBox.warning(
                self, "Not available", f"No saved workflow in {run_dir}."
            )
            return
        if not self._confirm_discard():
            return
        self.document.reset(load_workflow(path))
        self._refresh_all()
        self._steps.setCurrentRow(0)
        self.statusBar().showMessage("Loaded the settings from that run.")

    def open_run(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Open a run folder")
        if directory:
            self.results_page.show_run_dir(directory)
            self._steps.setCurrentRow(self.pages.index(self.results_page))

    # ------------------------------------------------------- runner events

    def _on_run_started(self, run_dir: str, stages: list[str]) -> None:
        self.run_page.set_status(f"Running {' then '.join(stages) or 'preview'}...")
        self.statusBar().showMessage(f"Writing to {run_dir}")

    def _on_stage_finished(self, stage: str, summary: dict[str, Any]) -> None:
        count = summary.get("n_breakpoints", 0)
        self.run_page.append_log("INFO", f"{stage} found {count} regime changes.")

    def _on_prompt(self, prompt_id: str, kind: str, payload: dict[str, Any]) -> None:
        if kind == "regime":
            dialog = RegimePromptDialog(payload, self)
            dialog.exec()
            self.runner.answer(prompt_id, dialog.answer())
        else:
            dialog = FeaturePromptDialog(payload, self)
            dialog.exec()
            self.runner.answer(prompt_id, dialog.answer())

    def _on_preview(self, payload: dict[str, Any]) -> None:
        self.data_page.set_preview(payload)
        self.document.set_columns(list(payload.get("column_names") or []))
        self.statusBar().showMessage(
            f"Loaded {payload.get('rows', 0):,} rows x {payload.get('n_features', 0)} columns"
        )

    def _on_result(self, run_dir: str, record: dict[str, Any]) -> None:
        if self._previewing:
            return
        try:
            parsed = RunRecord.model_validate(record)
        except Exception:
            parsed = load_run_record(run_dir)
        if parsed.status == "ok" and parsed.stages:
            self.results_page.show_record(parsed)
            self._steps.setCurrentRow(self.pages.index(self.results_page))
        # Detection also tells us the real column names.
        if parsed.data.columns:
            self.document.set_columns(parsed.data.columns)

    def _on_failed(self, message: str, detail: str) -> None:
        self.run_page.append_log("ERROR", message)
        if detail:
            self.run_page.append_log("DEBUG", detail)

    def _on_finished(self, status: str, elapsed: float) -> None:
        self.data_page.set_preview_busy(False)
        friendly = {
            "ok": f"Finished in {elapsed:.1f}s",
            "error": "The run failed — see the log",
            "cancelled": "Stopped",
            "crashed": "The computation stopped unexpectedly",
            "invalid": "Settings need fixing before this can run",
        }.get(status, status)
        self.run_page.set_status(friendly)
        self.statusBar().showMessage(friendly)
        if not self._previewing:
            self.results_page.refresh_history()
        self._previewing = False

    def _update_command_hint(self) -> None:
        if self.document.path is not None:
            self.run_page.set_command(f"gulfstream-replay {self.document.path}")
        else:
            self.run_page.set_command("Save the workflow to get a replay command.")

    # -------------------------------------------------------------- closing

    def _confirm_discard(self) -> bool:
        if not self.document.dirty:
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "This workflow has unsaved changes. Save before continuing?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Save:
            return self.save_workflow()
        return answer == QMessageBox.StandardButton.Discard

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt naming
        if self.runner.is_running():
            answer = QMessageBox.question(
                self,
                "Analysis running",
                "An analysis is still running. Stop it and close?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.runner.cancel()
        if not self._confirm_discard():
            event.ignore()
            return
        event.accept()
