"""Result tables: the detected change points and the run history."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from gulfstream.workflow.history import RunRecord

_BREAKPOINT_HEADERS = (
    "#",
    "Date",
    "Row",
    "Confidence",
    "Uncertainty band",
    "Survives re-runs",
    "Group support",
)


class BreakpointTable(QTableWidget):
    """One row per detected regime change, with everything known about it."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(0, len(_BREAKPOINT_HEADERS), parent)
        self.setHorizontalHeaderLabels(list(_BREAKPOINT_HEADERS))
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setAlternatingRowColors(True)
        self.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.horizontalHeader().setStretchLastSection(True)

    def set_stage(self, summary: dict[str, Any]) -> None:
        """Populate from a run record's stage summary."""
        breakpoints = summary.get("breakpoints") or []
        dates = summary.get("breakpoint_dates") or []
        low_confidence = set(summary.get("low_confidence_breakpoints") or [])
        persistence = summary.get("persistence") or {}
        bands = summary.get("breakpoint_ci") or {}
        support = summary.get("panel_support") or {}

        self.setRowCount(len(breakpoints))
        for row, index in enumerate(breakpoints):
            band = bands.get(str(index))
            cells = [
                str(row + 1),
                dates[row] if row < len(dates) else "—",
                str(index),
                "Low" if index in low_confidence else "Normal",
                f"{band[0]} to {band[1]}" if band else "—",
                _percent(persistence.get(str(index))),
                _percent(support.get(str(index))),
            ]
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if column in (0, 2, 5, 6):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                if column == 3 and index in low_confidence:
                    item.setToolTip(
                        "This change survived fewer re-runs than the threshold you set."
                    )
                self.setItem(row, column, item)
        self.resizeColumnsToContents()
        self.horizontalHeader().setStretchLastSection(True)


class RunHistoryTree(QTreeWidget):
    """Past runs, newest first, with their stages as children."""

    runActivated = Signal(str)  # run directory

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setColumnCount(4)
        self.setHeaderLabels(["Run", "When", "Status", "Changes found"])
        self.setRootIsDecorated(True)
        self.setAlternatingRowColors(True)
        self.itemDoubleClicked.connect(self._on_activated)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)

    def set_runs(self, records: list[RunRecord]) -> None:
        self.clear()
        for record in records:
            total = sum(s.n_breakpoints for s in record.stages)
            parent = QTreeWidgetItem(
                [
                    record.workflow_name or record.run_id,
                    _friendly_time(record.started_at),
                    _friendly_status(record),
                    str(total),
                ]
            )
            parent.setData(0, Qt.ItemDataRole.UserRole, record.run_dir)
            parent.setToolTip(0, str(Path(record.run_dir)))
            if record.error:
                parent.setToolTip(2, record.error)
            for stage in record.stages:
                child = QTreeWidgetItem(
                    [
                        stage.kind,
                        f"{stage.elapsed_s:.1f}s",
                        "",
                        str(stage.n_breakpoints),
                    ]
                )
                child.setData(0, Qt.ItemDataRole.UserRole, record.run_dir)
                parent.addChild(child)
            self.addTopLevelItem(parent)
        self.expandToDepth(0)

    def selected_run_dir(self) -> str | None:
        item = self.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def _on_activated(self, item: QTreeWidgetItem, _column: int) -> None:
        run_dir = item.data(0, Qt.ItemDataRole.UserRole)
        if run_dir:
            self.runActivated.emit(run_dir)


def _percent(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.0f}%"
    except (TypeError, ValueError):
        return "—"


def _friendly_status(record: RunRecord) -> str:
    return {
        "ok": "Completed",
        "error": "Failed",
        "cancelled": "Stopped",
        "invalid": "Not run",
        "running": "Running",
    }.get(record.status, record.status)


def _friendly_time(stamp: str) -> str:
    try:
        moment = dt.datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return stamp
    today = dt.date.today()
    if moment.date() == today:
        return f"Today {moment:%H:%M}"
    if (today - moment.date()).days == 1:
        return f"Yesterday {moment:%H:%M}"
    return f"{moment:%d %b %Y %H:%M}"
