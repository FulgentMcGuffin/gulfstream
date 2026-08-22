"""Editors for the config's structured values: mappings and parameter blocks.

Three config shapes need more than a single box:

* free-form mappings (``robustness.perturbations``, ``metrics`` passthrough) —
  :class:`KeyValueEditor`;
* kernel specifications (``algo.*_kernel_params``) — :class:`KernelParamsEditor`;
* test hyperparameter blocks (``test.lag`` / ``window`` / ``sample_size``),
  where the chosen method decides which arguments apply —
  :class:`HyperparamEditor`.

All three keep the :class:`~gulfstream.gui.widgets.editors.Editor` contract, so
the factory treats them like any other field.
"""

from __future__ import annotations

import json
from typing import Any

import yaml
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gulfstream.common.options import GammaMethod, HyperparamMethod, KernelName
from gulfstream.gui.widgets.editors import (
    Editor,
    EnumEditor,
    NumberEditor,
)


class KeyValueEditor(Editor):
    """A settings table whose values are parsed as YAML.

    YAML parsing is what lets a user type ``[1, 2, 3]`` for a perturbation list
    or ``0.5`` for a fraction in the same table, without a type picker.
    """

    def __init__(self, *, key_header: str = "Setting", parent: QWidget | None = None):
        super().__init__(parent)
        self._key_header = key_header
        self._table = QTableWidget(0, 2)
        self._table.setHorizontalHeaderLabels([key_header, "Value"])
        self._table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self._table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self._table.verticalHeader().setVisible(False)
        self._table.setMaximumHeight(160)
        self._table.itemChanged.connect(lambda _: self.changed.emit())

        add = QPushButton("Add")
        add.clicked.connect(self._add_row)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove_selected)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self._table)
        layout.addLayout(buttons)

    def _add_row(self, key: str = "", value: Any = "") -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)
        self._table.setItem(row, 0, QTableWidgetItem(str(key)))
        self._table.setItem(row, 1, QTableWidgetItem(_to_text(value)))
        self.changed.emit()

    def _remove_selected(self) -> None:
        for index in sorted(
            {i.row() for i in self._table.selectedIndexes()}, reverse=True
        ):
            self._table.removeRow(index)
        self.changed.emit()

    def value(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for row in range(self._table.rowCount()):
            key_item = self._table.item(row, 0)
            if key_item is None or not key_item.text().strip():
                continue
            value_item = self._table.item(row, 1)
            out[key_item.text().strip()] = _parse_text(
                value_item.text() if value_item else ""
            )
        return out

    def setValue(self, value: Any) -> None:
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        for key, item in (value or {}).items():
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._table.setItem(row, 0, QTableWidgetItem(str(key)))
            self._table.setItem(row, 1, QTableWidgetItem(_to_text(item)))
        self._table.blockSignals(False)

    def clone(self) -> "KeyValueEditor":
        return KeyValueEditor(key_header=self._key_header)


class KernelParamsEditor(Editor):
    """Kernel name, bandwidth rule, and any extra kernel arguments.

    Stored as a one-element list because the pipeline treats kernel params as a
    sweep dimension; extra values remain settable through the arguments table.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._kernel = EnumEditor(KernelName, allow_empty=False)
        self._gamma_method = EnumEditor(GammaMethod, allow_empty=True)
        self._gamma = NumberEditor(minimum=0.0, decimals=8)
        self._extra = KeyValueEditor(key_header="Argument")

        for editor in (self._kernel, self._gamma_method, self._gamma, self._extra):
            editor.changed.connect(self.changed)
        self._gamma_method.changed.connect(self._sync_gamma)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(_labelled("Kernel", self._kernel))
        layout.addLayout(_labelled("Bandwidth rule", self._gamma_method))
        self._gamma_row = _labelled("Bandwidth value", self._gamma)
        layout.addLayout(self._gamma_row)
        layout.addWidget(_hint("Extra kernel arguments (optional)"))
        layout.addWidget(self._extra)
        self._sync_gamma()

    def _sync_gamma(self) -> None:
        user_specified = self._gamma_method.value() == str(GammaMethod.USER_SPECIFIED)
        self._gamma.setVisible(user_specified)
        label = self._gamma_row.itemAt(0).widget()
        if label is not None:
            label.setVisible(user_specified)

    def value(self) -> list[dict[str, Any]]:
        block: dict[str, Any] = {"kernel": self._kernel.value()}
        method = self._gamma_method.value()
        if method:
            block["gamma_method"] = method
        gamma = self._gamma.value()
        if gamma is not None and method == str(GammaMethod.USER_SPECIFIED):
            block["gamma"] = gamma
        block.update(self._extra.value())
        return [block]

    def setValue(self, value: Any) -> None:
        blocks = value if isinstance(value, list) else ([value] if value else [])
        block = dict(blocks[0]) if blocks and isinstance(blocks[0], dict) else {}
        self._kernel.setValue(block.pop("kernel", str(KernelName.RBF)))
        self._gamma_method.setValue(block.pop("gamma_method", None))
        self._gamma.setValue(block.pop("gamma", None))
        self._extra.setValue(block)
        self._sync_gamma()

    def clone(self) -> "KernelParamsEditor":
        return KernelParamsEditor()


#: Arguments each hyperparameter selection method actually reads.
_HYPERPARAM_ARGS: dict[str, list[tuple[str, str, bool]]] = {
    # method -> [(key, label, is_integer)]
    "lag": [("lag", "Lag (rows)", True)],
    "window": [("window", "Window (rows)", True)],
    "sample_size": [("num_samples", "Samples per side", True)],
}


class HyperparamEditor(Editor):
    """A ``test.*`` block: a selection method plus the arguments it needs."""

    def __init__(self, kind: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._kind = kind
        self._method = EnumEditor(HyperparamMethod, allow_empty=False)
        self._method.changed.connect(self._sync)
        self._method.changed.connect(self.changed)

        self._args: dict[str, NumberEditor] = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(_labelled("Chosen by", self._method))

        self._arg_rows: dict[str, QHBoxLayout] = {}
        for key, label, integer in _HYPERPARAM_ARGS.get(kind, []):
            editor = NumberEditor(integer=integer, minimum=1)
            editor.changed.connect(self.changed)
            self._args[key] = editor
            row = _labelled(label, editor)
            self._arg_rows[key] = row
            layout.addLayout(row)

        self._extra = KeyValueEditor(key_header="Argument")
        self._extra.changed.connect(self.changed)
        layout.addWidget(_hint("Extra arguments (optional)"))
        layout.addWidget(self._extra)
        self._sync()

    def _sync(self) -> None:
        manual = self._method.value() == str(HyperparamMethod.USER_SPECIFIED)
        for key, row in self._arg_rows.items():
            for i in range(row.count()):
                widget = row.itemAt(i).widget()
                if widget is not None:
                    widget.setVisible(manual)

    def value(self) -> list[dict[str, Any]]:
        block: dict[str, Any] = {"method": self._method.value()}
        if self._method.value() == str(HyperparamMethod.USER_SPECIFIED):
            for key, editor in self._args.items():
                current = editor.value()
                if current is not None:
                    block[key] = current
        block.update(self._extra.value())
        return [block]

    def setValue(self, value: Any) -> None:
        blocks = value if isinstance(value, list) else ([value] if value else [])
        block = dict(blocks[0]) if blocks and isinstance(blocks[0], dict) else {}
        self._method.setValue(block.pop("method", str(HyperparamMethod.USER_SPECIFIED)))
        for key, editor in self._args.items():
            editor.setValue(block.pop(key, None))
        self._extra.setValue(block)
        self._sync()

    def clone(self) -> "HyperparamEditor":
        return HyperparamEditor(self._kind)


class ReadOnlyEditor(Editor):
    """Displays a value the app manages itself (e.g. seeded starting regimes)."""

    def __init__(
        self, message: str = "Set automatically", parent: QWidget | None = None
    ):
        super().__init__(parent)
        self._message = message
        self._value: Any = None
        label = QLabel(message)
        label.setProperty("role", "hint")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(label)
        layout.addStretch(1)

    def value(self) -> Any:
        return self._value

    def setValue(self, value: Any) -> None:
        self._value = value

    def clone(self) -> "ReadOnlyEditor":
        return ReadOnlyEditor(self._message)


# ------------------------------------------------------------------ helpers


def _labelled(text: str, widget: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    label = QLabel(text)
    label.setMinimumWidth(130)
    label.setProperty("role", "sublabel")
    row.addWidget(label)
    row.addWidget(widget, 1)
    return row


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "hint")
    return label


def _to_text(value: Any) -> str:
    """Render a value the way the user would type it back in."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return yaml.safe_dump(value, default_flow_style=True).strip()


def _parse_text(text: str) -> Any:
    """Parse a table cell as YAML, falling back to the raw string."""
    raw = text.strip()
    if not raw:
        return None
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
