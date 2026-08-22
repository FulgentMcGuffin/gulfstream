"""Step — review, run, and watch.

Shows what is about to happen in plain language, runs it out-of-process, and
streams the pipeline's own log messages back. The equivalent command line is on
display so a user can hand the exact run to an engineer.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gulfstream.gui.pages.base import BasePage
from gulfstream.gui.widgets.editors import NumberEditor, PathEditor

_LOG_LEVELS = ("All detail", "Progress", "Warnings only")
_LEVEL_RANK = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3, "CRITICAL": 3}
_FILTER_MINIMUM = {0: 0, 1: 1, 2: 2}


class RunPage(BasePage):
    """Launch a run and follow its progress."""

    title = "Run"
    subtitle = "Check the plan, then run it. You can stop at any time."

    runRequested = Signal()
    cancelRequested = Signal()

    def build(self) -> None:
        self._build_plan_card()
        self._build_output_card()
        self._build_controls_card()
        self._build_log_card()

    # ----------------------------------------------------------------- plan

    def _build_plan_card(self) -> None:
        card = self.add_card("What will happen")
        self._plan = QLabel()
        self._plan.setProperty("role", "plan")
        self._plan.setWordWrap(True)
        self._plan.setTextFormat(Qt.TextFormat.RichText)
        card.addWidget(self._plan)

        self._problems = QLabel()
        self._problems.setProperty("role", "problems")
        self._problems.setWordWrap(True)
        self._problems.setVisible(False)
        card.addWidget(self._problems)

    def _build_output_card(self) -> None:
        card = self.add_card(
            "Where results are saved",
            "Every run gets its own dated folder holding the charts, workbook, and the "
            "exact settings used.",
        )

        self._output_root = PathEditor(directory=True)
        self._output_root.changed.connect(
            lambda: self.document.set_top(
                "outputs.root", self._output_root.value() or "outputs/runs"
            )
        )
        card.addWidget(_labelled("Results folder", self._output_root))

        self._keep = NumberEditor(integer=True, minimum=0)
        self._keep.changed.connect(
            lambda: self.document.set_top(
                "outputs.keep_runs", int(self._keep.value() or 0)
            )
        )
        card.addWidget(
            _labelled(
                "Runs to keep",
                self._keep,
                "Older runs are removed. 0 keeps everything.",
            )
        )

        self._reproducible = QCheckBox("Make this run repeatable")
        self._reproducible.setToolTip(
            "Fixes every random choice to the seed below, so running again gives "
            "identical results."
        )
        self._reproducible.toggled.connect(
            lambda checked: self.document.set_top("reproducible", checked)
        )
        card.addWidget(self._reproducible)

        self._seed = NumberEditor(integer=True, minimum=0)
        self._seed.changed.connect(
            lambda: self.document.set_top("seed", int(self._seed.value() or 0))
        )
        card.addWidget(_labelled("Seed", self._seed))

        self._command = QLineEdit()
        self._command.setReadOnly(True)
        self._command.setProperty("role", "command")
        card.addWidget(
            _labelled(
                "Same run from a terminal",
                self._command,
                "Save the workflow first, then this command reproduces it exactly.",
            )
        )

    def _build_controls_card(self) -> None:
        card = self.add_card("Run")

        self._run = QPushButton("Run analysis")
        self._run.setProperty("role", "primary")
        self._run.clicked.connect(self.runRequested)

        self._cancel = QPushButton("Stop")
        self._cancel.setEnabled(False)
        self._cancel.clicked.connect(self.cancelRequested)

        self._status = QLabel("Ready.")
        self._status.setProperty("role", "status")

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self._run)
        controls.addWidget(self._cancel)
        controls.addWidget(self._status, 1)
        holder = QWidget()
        holder.setLayout(controls)
        card.addWidget(holder)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setTextVisible(True)
        self._progress.setVisible(False)
        card.addWidget(self._progress)

    def _build_log_card(self) -> None:
        card = self.add_card("Progress log")

        self._filter = QComboBox()
        self._filter.addItems(_LOG_LEVELS)
        self._filter.setCurrentIndex(1)
        self._filter.currentIndexChanged.connect(self._reapply_filter)

        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear_log)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(QLabel("Show"))
        header.addWidget(self._filter)
        header.addStretch(1)
        header.addWidget(clear)
        holder = QWidget()
        holder.setLayout(header)
        card.addWidget(holder)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(5000)
        self._log.setProperty("role", "log")
        self._log.setMinimumHeight(260)
        card.addWidget(self._log)
        self._entries: list[tuple[str, str]] = []

    # ------------------------------------------------------------- refresh

    def refresh(self) -> None:
        self.document.begin_load()
        try:
            self._output_root.setValue(self.document.get_top("outputs.root"))
            self._keep.setValue(self.document.get_top("outputs.keep_runs"))
            self._reproducible.setChecked(bool(self.document.get_top("reproducible")))
            self._seed.setValue(self.document.get_top("seed"))
        finally:
            self.document.end_load()
        self.update_plan()
        super().refresh()

    def update_plan(self) -> None:
        """Describe the configured workflow in a sentence per step."""
        document = self.document
        source = document.source_type().replace("_", " ")
        steps = [f"Load <b>{source}</b> data"]
        backend = _first(document.get("algo.detection_backend"))
        if backend == "classical":
            model = _first(document.get("algo.regime_detection_algorithm")) or "a model"
            steps.append(f"Find regimes by fitting <b>{model.replace('_', ' ')}</b>")
        else:
            search = _first(document.get("algo.search_method")) or "pelt"
            test = _first(document.get("test.choice")) or "mmd_no_ts"
            steps.append(
                f"Search for changes with <b>{search.upper()}</b> and confirm each one "
                f"with <b>{test.replace('_', ' ')}</b>"
            )
        if document.graph2_enabled():
            rounds = document.get("retrain.max_iter") or 10
            steps.append(f"Refine the weakest regimes for up to <b>{rounds}</b> rounds")
        if document.get("forecast.enabled"):
            method = document.get("forecast.method") or "xgboost"
            ahead = document.get("forecast.future_steps") or 10
            steps.append(f"Forecast <b>{ahead}</b> steps ahead using <b>{method}</b>")
        extras = [
            name
            for path, name in (
                ("robustness.enabled", "robustness"),
                ("stability.enabled", "stability"),
                ("uncertainty.enabled", "uncertainty bands"),
                ("streaming.enabled", "step-by-step replay"),
                ("panel.enabled", "joint group detection"),
                ("zscore.enabled", "regime z-scores"),
            )
            if document.get(path)
        ]
        if extras:
            steps.append("Also check " + ", ".join(extras))
        steps.append("Write charts, a workbook, and the settings used")
        self._plan.setText(
            "<ol style='margin-left:-18px'>"
            + "".join(f"<li style='margin-bottom:4px'>{s}</li>" for s in steps)
            + "</ol>"
        )

    def set_problems(self, problems: list[str]) -> None:
        """Block running while the configuration is invalid."""
        blocking = self.document.workflow.validation_errors()
        if problems:
            bullets = "".join(f"<li>{p}</li>" for p in problems)
            self._problems.setText(f"<ul style='margin-left:-18px'>{bullets}</ul>")
        self._problems.setVisible(bool(problems))
        self._problems.setProperty("severity", "error" if blocking else "warn")
        self._problems.style().unpolish(self._problems)
        self._problems.style().polish(self._problems)
        self._run.setEnabled(not blocking and not self._cancel.isEnabled())

    def set_command(self, command: str) -> None:
        self._command.setText(command)
        self._command.setToolTip(command)

    # --------------------------------------------------------------- run ui

    def set_running(self, running: bool) -> None:
        self._run.setEnabled(not running and self.document.is_runnable())
        self._cancel.setEnabled(running)
        self._progress.setVisible(running)
        if running:
            self._progress.setValue(0)
            self._status.setText("Running...")

    def set_status(self, text: str) -> None:
        self._status.setText(text)

    def set_progress(self, fraction: float, note: str = "") -> None:
        self._progress.setValue(int(max(0.0, min(1.0, fraction)) * 100))
        if note:
            self._progress.setFormat(f"{note} — %p%")

    def append_log(self, level: str, message: str) -> None:
        self._entries.append((level, message))
        if self._passes_filter(level):
            self._log.appendPlainText(_format_entry(level, message))

    def clear_log(self) -> None:
        self._entries.clear()
        self._log.clear()

    def _passes_filter(self, level: str) -> bool:
        minimum = _FILTER_MINIMUM.get(self._filter.currentIndex(), 1)
        return _LEVEL_RANK.get(level.upper(), 1) >= minimum

    def _reapply_filter(self) -> None:
        self._log.clear()
        for level, message in self._entries:
            if self._passes_filter(level):
                self._log.appendPlainText(_format_entry(level, message))


def _format_entry(level: str, message: str) -> str:
    marker = {"WARNING": "!", "ERROR": "x", "CRITICAL": "x", "DEBUG": "."}.get(
        level.upper(), " "
    )
    return f"{marker} {message}"


def _first(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _labelled(text: str, widget: QWidget, hint: str = "") -> QWidget:
    """Label on the left, control above its hint on the right."""
    right = QVBoxLayout()
    right.setContentsMargins(0, 0, 0, 0)
    right.setSpacing(2)
    right.addWidget(widget)
    if hint:
        note = QLabel(hint)
        note.setProperty("role", "help")
        note.setWordWrap(True)
        right.addWidget(note)

    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 2, 0, 2)
    label = QLabel(text)
    label.setProperty("role", "field-label")
    label.setMinimumWidth(190)
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    layout.addWidget(label)
    layout.addLayout(right, 1)
    return holder
