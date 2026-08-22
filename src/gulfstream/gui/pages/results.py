"""Step — read the answer.

Everything here comes from a run record, so a run reopened from history months
later shows exactly what it showed on the day: the same chart, the same table,
and the settings that produced them.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from gulfstream.gui.pages.base import BasePage
from gulfstream.gui.results import (
    BreakpointTable,
    ImageGallery,
    RegimeChart,
    RunHistoryTree,
)
from gulfstream.workflow.history import RunRecord, list_runs


class ResultsPage(BasePage):
    """Chart, table, gallery, and the history of previous runs."""

    title = "Results"
    subtitle = "The regimes found, and everything the run produced."

    replayRequested = Signal(str)  # run directory
    loadConfigRequested = Signal(str)  # run directory

    def build(self) -> None:
        self._record: RunRecord | None = None
        self._build_summary_card()
        self._build_tabs()
        self._build_history_card()

    # -------------------------------------------------------------- summary

    def _build_summary_card(self) -> None:
        card = self.add_card("Summary")
        self._headline = QLabel("No results yet — run the workflow from the Run step.")
        self._headline.setProperty("role", "headline")
        self._headline.setWordWrap(True)
        card.addWidget(self._headline)

        self._stage_picker = QComboBox()
        self._stage_picker.currentIndexChanged.connect(self._on_stage_changed)
        self._stage_picker.setVisible(False)

        self._open_folder = _action("Open results folder", self._on_open_folder)
        self._open_excel = _action("Open workbook", self._on_open_excel)
        self._replay = _action("Run this again", self._on_replay)
        self._load_config = _action("Load these settings", self._on_load_config)

        row = QHBoxLayout()
        row.setContentsMargins(0, 6, 0, 0)
        row.addWidget(QLabel("Stage"))
        row.addWidget(self._stage_picker)
        row.addStretch(1)
        for button in (
            self._open_folder,
            self._open_excel,
            self._load_config,
            self._replay,
        ):
            button.setEnabled(False)
            row.addWidget(button)
        holder = QWidget()
        holder.setLayout(row)
        card.addWidget(holder)

    def _build_tabs(self) -> None:
        card = self.add_card("Detail")
        self._tabs = QTabWidget()

        self._chart = RegimeChart()
        self._tabs.addTab(self._chart, "Regime chart")

        self._table = BreakpointTable()
        self._tabs.addTab(_wrap(self._table), "Changes found")

        self._gallery = ImageGallery()
        self._tabs.addTab(self._gallery, "All charts")

        self._details = QLabel("—")
        self._details.setWordWrap(True)
        self._details.setProperty("role", "detail")
        self._tabs.addTab(_wrap(self._details), "Run details")

        self._tabs.setMinimumHeight(520)
        card.addWidget(self._tabs)

    def _build_history_card(self) -> None:
        card = self.add_card(
            "Previous runs",
            "Double-click a run to reopen its results exactly as they were.",
        )
        self._history = RunHistoryTree()
        self._history.setMinimumHeight(200)
        self._history.runActivated.connect(self.show_run_dir)
        card.addWidget(self._history)

        refresh = _action("Refresh list", self.refresh_history)
        row = QHBoxLayout()
        row.setContentsMargins(0, 6, 0, 0)
        row.addStretch(1)
        row.addWidget(refresh)
        holder = QWidget()
        holder.setLayout(row)
        card.addWidget(holder)

    # --------------------------------------------------------------- record

    def show_record(self, record: RunRecord) -> None:
        """Render a completed run."""
        self._record = record
        stages = record.stages
        self._stage_picker.blockSignals(True)
        self._stage_picker.clear()
        for stage in stages:
            self._stage_picker.addItem(
                f"{stage.kind} — {stage.n_breakpoints} changes", stage.kind
            )
        self._stage_picker.setCurrentIndex(max(0, len(stages) - 1))
        self._stage_picker.blockSignals(False)
        self._stage_picker.setVisible(len(stages) > 1)

        for button in (self._open_folder, self._replay, self._load_config):
            button.setEnabled(True)
        final = record.final_stage
        self._open_excel.setEnabled(bool(final and final.excel_files))

        self._render_headline(record)
        self._render_details(record)
        self._render_stage()
        self.refresh_history()

    def show_run_dir(self, run_dir: str) -> None:
        """Reopen a run from history."""
        from gulfstream.workflow.history import load_run_record

        try:
            self.show_record(load_run_record(run_dir))
        except Exception as exc:  # missing or corrupt run.json
            self._headline.setText(f"Could not open that run: {exc}")

    def _render_headline(self, record: RunRecord) -> None:
        final = record.final_stage
        if record.status != "ok":
            self._headline.setText(
                f"<b>{record.status.capitalize()}</b> — {record.error or 'see the run log'}"
            )
            return
        count = final.n_breakpoints if final else 0
        span = f"{record.data.date_min} to {record.data.date_max}"
        regimes = count + 1
        self._headline.setText(
            f"<b>{count}</b> regime change{'' if count == 1 else 's'} found across "
            f"<b>{record.data.rows:,}</b> rows ({span}), giving <b>{regimes}</b> "
            f"regime{'' if regimes == 1 else 's'}. Finished in {record.elapsed_s:.1f}s."
        )

    def _render_details(self, record: RunRecord) -> None:
        packages = record.provenance.get("packages", {})
        lines = [
            f"<b>Run</b>: {record.run_id}",
            f"<b>Folder</b>: {record.run_dir}",
            f"<b>Started</b>: {record.started_at}",
            f"<b>Data</b>: {record.data.source_type}, {record.data.rows:,} rows "
            f"x {record.data.n_features} columns",
            f"<b>Code version</b>: git {record.provenance.get('git_sha') or 'unknown'}, "
            f"python {record.provenance.get('python', '?')}",
            "<b>Libraries</b>: "
            + ", ".join(f"{k} {v}" for k, v in sorted(packages.items())),
        ]
        if record.data.drift_warnings:
            lines.append("<b>Warnings</b>: " + "; ".join(record.data.drift_warnings))
        self._details.setText("<br>".join(lines))

    def _on_stage_changed(self) -> None:
        self._render_stage()

    def _current_stage(self) -> Any:
        if self._record is None or not self._record.stages:
            return None
        kind = self._stage_picker.currentData()
        for stage in self._record.stages:
            if stage.kind == kind:
                return stage
        return self._record.stages[-1]

    def _render_stage(self) -> None:
        stage = self._current_stage()
        if self._record is None or stage is None:
            return
        summary = stage.model_dump(mode="json")
        self._table.set_stage(summary)
        self._gallery.set_images(stage.images)
        self._chart.render_run(
            self._record.data.series or {},
            stage.breakpoint_dates,
            low_confidence_dates=[
                d
                for b, d in zip(stage.breakpoints, stage.breakpoint_dates)
                if b in set(stage.low_confidence_breakpoints)
            ],
            title=f"{self._record.workflow_name} — {stage.kind}",
        )
        self._open_excel.setEnabled(bool(stage.excel_files))

    # -------------------------------------------------------------- history

    def refresh_history(self) -> None:
        root = self.document.workflow.root_path() / self.document.workflow.outputs.root
        self._history.set_runs(list_runs(root, limit=60))

    # -------------------------------------------------------------- actions

    def _on_open_folder(self) -> None:
        if self._record:
            open_in_file_manager(self._record.run_dir)

    def _on_open_excel(self) -> None:
        stage = self._current_stage()
        if stage and stage.excel_files:
            open_in_file_manager(stage.excel_files[0])

    def _on_replay(self) -> None:
        if self._record:
            self.replayRequested.emit(self._record.run_dir)

    def _on_load_config(self) -> None:
        if self._record:
            self.loadConfigRequested.emit(self._record.run_dir)


def open_in_file_manager(path: str | Path) -> None:
    """Open a file or folder with the operating system's default handler."""
    target = Path(path)
    try:
        if sys.platform.startswith("win"):
            import os

            os.startfile(str(target))  # noqa: S606 - intended shell open
        elif sys.platform == "darwin":
            subprocess.run(["open", str(target)], check=False)
        else:
            subprocess.run(["xdg-open", str(target)], check=False)
    except OSError:
        pass


def _action(text: str, slot: Any) -> QPushButton:
    button = QPushButton(text)
    button.clicked.connect(slot)
    return button


def _wrap(widget: QWidget) -> QWidget:
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(8, 8, 8, 8)
    layout.addWidget(widget)
    return holder
