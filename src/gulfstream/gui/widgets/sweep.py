"""Sweep editor: one value, or several to compare.

Most ``AlgoConfig`` fields are list-valued because a list means "try each of
these". YAML hides that: ``depth: [1, 2]`` and ``dimred: [pca, umap]`` quietly
become four full runs. This editor makes it explicit — a single box by default,
an "Add value" link when the user wants a comparison, and a live count of the
resulting combinations on the page.
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from gulfstream.gui.widgets.editors import Editor


class SweepEditor(Editor):
    """Stack of identical editors representing a list of values to try."""

    countChanged = Signal(int)

    def __init__(
        self, make_editor: Callable[[], Editor], parent: QWidget | None = None
    ):
        super().__init__(parent)
        self._make_editor = make_editor
        self._rows: list[tuple[QWidget, Editor, QToolButton]] = []

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(3)

        self._add = QToolButton()
        self._add.setText("+ Compare another value")
        self._add.setProperty("role", "link")
        self._add.setToolTip(
            "Run the workflow once per value and compare the results side by side."
        )
        self._add.clicked.connect(lambda: self._append_row(None, emit=True))

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.addWidget(self._add)
        footer.addStretch(1)
        self._footer = QWidget()
        self._footer.setLayout(footer)

        self._append_row(None, emit=False)
        self._layout.addWidget(self._footer)

    def setAddVisible(self, visible: bool) -> None:
        """Hide the compare affordance in Simple mode; sweeps stay editable."""
        self._footer.setVisible(visible or len(self._rows) > 1)

    # ------------------------------------------------------------------ rows

    def _append_row(self, value: Any, *, emit: bool) -> Editor:
        editor = self._make_editor()
        editor.setValue(value)
        editor.changed.connect(self.changed)

        remove = QToolButton()
        remove.setText("−")
        remove.setToolTip("Remove this value")
        remove.setProperty("role", "remove")

        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(editor, 1)
        layout.addWidget(remove)

        remove.clicked.connect(lambda: self._remove_row(row))
        self._rows.append((row, editor, remove))
        self._layout.insertWidget(len(self._rows) - 1, row)
        self._sync_remove_buttons()
        if emit:
            self.changed.emit()
            self.countChanged.emit(self.count())
        return editor

    def _remove_row(self, row: QWidget) -> None:
        for index, (widget, _editor, _button) in enumerate(self._rows):
            if widget is row:
                self._rows.pop(index)
                widget.setParent(None)
                widget.deleteLater()
                break
        if not self._rows:
            self._append_row(None, emit=False)
        self._sync_remove_buttons()
        self.changed.emit()
        self.countChanged.emit(self.count())

    def _sync_remove_buttons(self) -> None:
        single = len(self._rows) <= 1
        for _row, _editor, button in self._rows:
            button.setVisible(not single)

    # ----------------------------------------------------------------- value

    def count(self) -> int:
        """Number of values that will actually be run."""
        return len(self.value())

    def value(self) -> list[Any]:
        values = [editor.value() for _row, editor, _b in self._rows]
        return [v for v in values if v is not None and v != []]

    def setValue(self, value: Any) -> None:
        values = (
            list(value)
            if isinstance(value, (list, tuple))
            else ([] if value is None else [value])
        )
        for row, _editor, _button in self._rows:
            row.setParent(None)
            row.deleteLater()
        self._rows.clear()
        for item in values or [None]:
            self._append_row(item, emit=False)
        self._sync_remove_buttons()

    def clone(self) -> "SweepEditor":
        return SweepEditor(self._make_editor)


class SweepCountLabel(QLabel):
    """Shows how many parameter combinations the current settings will run."""

    WARN_AT = 12

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("role", "hint")
        self.setCombinations(1)

    def setCombinations(self, count: int) -> None:
        count = max(1, int(count))
        if count == 1:
            self.setText("This will run once.")
            self.setProperty("severity", "normal")
        elif count < self.WARN_AT:
            self.setText(
                f"This will run {count} times, once per parameter combination."
            )
            self.setProperty("severity", "normal")
        else:
            self.setText(
                f"This will run {count} times — one per parameter combination. "
                "Consider reducing the values you are comparing."
            )
            self.setProperty("severity", "warn")
        self.style().unpolish(self)
        self.style().polish(self)
