"""Dialogs the runner can raise mid-run, plus the preset picker.

Interactive refinement is the clearest win of running the pipeline behind a
protocol: the questions it used to ask on stdin ("which regime? which
columns?") become a dialog that already knows the suggested answer.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class RegimePromptDialog(QDialog):
    """Ask which regime to split next during interactive refinement."""

    def __init__(self, payload: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Refine a regime")
        self.setMinimumWidth(460)
        suggested = int(payload.get("suggested", 0))
        maximum = int(payload.get("n_regimes", 0))

        message = QLabel(
            f"Which regime should be examined next? Regimes are numbered 0 to {maximum}.<br>"
            f"The least consistent one is <b>regime {suggested}</b>."
        )
        message.setWordWrap(True)

        self._spin = QSpinBox()
        self._spin.setRange(0, max(0, maximum))
        self._spin.setValue(min(suggested, maximum))

        buttons = QDialogButtonBox()
        buttons.addButton("Refine this regime", QDialogButtonBox.ButtonRole.AcceptRole)
        self._stop = buttons.addButton(
            "Stop refining", QDialogButtonBox.ButtonRole.RejectRole
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(message)
        layout.addWidget(self._spin)
        layout.addWidget(buttons)

    def answer(self) -> str:
        """The value to send back: a regime number, or a quit word."""
        return (
            str(self._spin.value())
            if self.result() == QDialog.DialogCode.Accepted
            else "q"
        )


class FeaturePromptDialog(QDialog):
    """Ask which columns to use when re-detecting inside a regime."""

    def __init__(self, payload: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Choose columns to refine on")
        self.setMinimumSize(520, 460)
        regime = payload.get("regime", "?")
        suggested = list(payload.get("suggested") or [])
        columns = list(payload.get("feature_columns") or [])

        message = QLabel(
            f"Which columns should regime <b>{regime}</b> be re-examined on?<br>"
            "The worst-fitting ones are pre-selected."
        )
        message.setWordWrap(True)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for name in columns:
            item = QListWidgetItem(name)
            self._list.addItem(item)
            item.setSelected(name in suggested)

        use_suggested = QPushButton("Use the suggested columns")
        use_suggested.clicked.connect(lambda: self._select(suggested))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(message)
        layout.addWidget(self._list, 1)
        layout.addWidget(use_suggested)
        layout.addWidget(buttons)
        self._suggested = suggested

    def _select(self, names: list[str]) -> None:
        for row in range(self._list.count()):
            item = self._list.item(row)
            item.setSelected(item.text() in names)

    def answer(self) -> list[str]:
        if self.result() != QDialog.DialogCode.Accepted:
            return self._suggested
        chosen = [i.text() for i in self._list.selectedItems()]
        return chosen or self._suggested


class PresetDialog(QDialog):
    """Start from one of the configurations that ship with gulfstream."""

    def __init__(self, presets: list[Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Start from a template")
        self.setMinimumSize(620, 480)

        message = QLabel(
            "Templates are the tested configurations that ship with gulfstream. "
            "Pick one as a starting point — you can change anything afterwards."
        )
        message.setWordWrap(True)

        self._list = QListWidget()
        for preset in presets:
            item = QListWidgetItem(f"{preset.name}\n{preset.description}")
            item.setData(Qt.ItemDataRole.UserRole, preset)
            item.setToolTip(str(preset.config_path))
            self._list.addItem(item)
        self._list.setCurrentRow(0)
        self._list.itemDoubleClicked.connect(lambda _: self.accept())

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(message)
        layout.addWidget(self._list, 1)
        layout.addWidget(buttons)

    def selected(self) -> Any | None:
        item = self._list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None
