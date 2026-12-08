"""Step 1 — choose the data and see it before configuring anything else.

The source form is rebuilt whenever the type changes, because a CSV and a
DuckDB query share almost no settings. Preview runs the real loader in the
runner subprocess, so what the user sees here is exactly what detection will
receive — including anything the feature builder derives.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from gulfstream.common.options import SourceType
from gulfstream.common.options import values as option_values
from gulfstream.gui.pages.base import BasePage
from gulfstream.gui.spec import Tier, source_specs
from gulfstream.gui.widgets.editors import humanize
from gulfstream.gui.widgets.factory import FieldRow
from gulfstream.gui.widgets.structured import KeyValueEditor

#: Short explanation of each source type, shown under the picker.
_SOURCE_BLURB: dict[str, str] = {
    "synthetic": "Made-up data with known regime changes. Ideal for trying the app out.",
    "faker": "A generated panel of curve or hidden-Markov series with realistic structure.",
    "csv": "A spreadsheet export with a date column and one column per series.",
    "parquet": "A Parquet file. Can generate sample data if the file does not exist yet.",
    "duckdb": "A DuckDB database of rates and FX, queried by source and tenor.",
    "sqlite": "A SQLite database of rates and FX, queried by source and tenor.",
}


class DataPage(BasePage):
    """Pick a data source, describe it, and preview what was loaded."""

    title = "Data"
    subtitle = "Choose what to analyse, then preview it to confirm it looks right."

    previewRequested = Signal()

    def build(self) -> None:
        self._source_rows: dict[str, FieldRow] = {}
        self._build_source_card()
        self._build_form_card()
        self._build_extra_card()
        self._build_preview_card()

    # ------------------------------------------------------------ the picker

    def _build_source_card(self) -> None:
        card = self.add_card("Where your data comes from")

        self._type = QComboBox()
        for value in option_values(SourceType):
            self._type.addItem(humanize(value), value)
        self._type.currentIndexChanged.connect(self._on_type_changed)

        self._blurb = QLabel()
        self._blurb.setProperty("role", "help")
        self._blurb.setWordWrap(True)

        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel("Data source")
        label.setProperty("role", "field-label")
        label.setMinimumWidth(190)
        layout.addWidget(label)
        layout.addWidget(self._type, 1)
        card.addWidget(row)
        card.addWidget(self._blurb)

        root_row = QWidget()
        root_layout = QHBoxLayout(root_row)
        root_layout.setContentsMargins(0, 8, 0, 0)
        root_label = QLabel("Base folder")
        root_label.setProperty("role", "field-label")
        root_label.setMinimumWidth(190)
        self._project_root = QLineEdit()
        self._project_root.setPlaceholderText(
            "Folder that relative file paths are relative to"
        )
        self._project_root.textEdited.connect(
            lambda text: self.document.set_top("project_root", text.strip() or None)
        )
        root_layout.addWidget(root_label)
        root_layout.addWidget(self._project_root, 1)
        card.addWidget(root_row)

    def _build_form_card(self) -> None:
        self._form_card = self.add_card("Source settings")

    def _build_extra_card(self) -> None:
        card = self.add_card(
            "Additional settings",
            "Anything the loader understands that is not listed above.",
        )
        self._extra = KeyValueEditor(key_header="Setting")
        self._extra.changed.connect(self._on_extra_changed)
        card.addWidget(self._extra)
        self._extra_card = card

    # ------------------------------------------------------------- preview

    def _build_preview_card(self) -> None:
        card = self.add_card(
            "Preview",
            "Load the data and check the shape, date range, and columns before going further.",
        )
        self._preview_button = QPushButton("Preview data")
        self._preview_button.setProperty("role", "primary")
        self._preview_button.clicked.connect(self.previewRequested)

        self._summary = QLabel("Not loaded yet.")
        self._summary.setProperty("role", "summary")
        self._summary.setWordWrap(True)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(self._preview_button)
        buttons.addWidget(self._summary, 1)
        holder = QWidget()
        holder.setLayout(buttons)
        card.addWidget(holder)

        self._columns_table = QTableWidget(0, 6)
        self._columns_table.setHorizontalHeaderLabels(
            ["Column", "Type", "Missing", "Minimum", "Average", "Maximum"]
        )
        self._columns_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self._columns_table.verticalHeader().setVisible(False)
        self._columns_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._columns_table.setMinimumHeight(240)
        self._columns_table.setVisible(False)
        card.addWidget(self._columns_table)
        self._preview_card = card

    # ------------------------------------------------------------ behaviour

    def _on_type_changed(self) -> None:
        if self.document.loading:
            return
        new_type = self._type.currentData()
        if new_type == self.document.source_type():
            return
        # Keep settings the new type also understands; drop the rest.
        current = self.document.source().to_source_yaml_dict()
        keep = {s.path for s in source_specs(new_type)}
        carried = {k: v for k, v in current.items() if k in keep}
        carried["type"] = new_type
        self.document.replace_source(carried)
        self._rebuild_form()
        self.refresh()

    def _rebuild_form(self) -> None:
        """Replace the source form with the fields for the current type."""
        for row in self._source_rows.values():
            row.setParent(None)
            row.deleteLater()
        self._source_rows.clear()

        for spec in source_specs(self.document.source_type()):
            row = self._form_card.addRow(FieldRow(spec))
            self._source_rows[spec.path] = row
            row.changed.connect(lambda p=spec.path: self._on_source_row_changed(p))
        self._apply_source_tier()

    def _on_source_row_changed(self, key: str) -> None:
        if self.document.loading:
            return
        self.document.set_source(key, self._source_rows[key].value())
        self._sync_extra()

    def _on_extra_changed(self) -> None:
        if self.document.loading:
            return
        known = {"type", *self._source_rows}
        raw = {
            k: v
            for k, v in self.document.source().to_source_yaml_dict().items()
            if k in known
        }
        raw.update(self._extra.value())
        raw["type"] = self.document.source_type()
        self.document.replace_source(raw)

    def _sync_extra(self) -> None:
        """Show only keys the typed form does not already cover."""
        known = {"type", *self._source_rows}
        raw = self.document.source().to_source_yaml_dict()
        self._extra.blockSignals(True)
        self._extra.setValue({k: v for k, v in raw.items() if k not in known})
        self._extra.blockSignals(False)

    def _apply_source_tier(self) -> None:
        for row in self._source_rows.values():
            row.applyTier(self._tier)
        self._extra_card.setVisible(self._tier is Tier.EXPERT)

    # ------------------------------------------------------------- overrides

    def refresh(self) -> None:
        self.document.begin_load()
        try:
            index = self._type.findData(self.document.source_type())
            self._type.setCurrentIndex(max(0, index))
            self._blurb.setText(_SOURCE_BLURB.get(self.document.source_type(), ""))
            self._project_root.setText(self.document.get_top("project_root") or "")
            if not self._source_rows:
                self._rebuild_form()
            raw = self.document.source().to_source_yaml_dict()
            for key, row in self._source_rows.items():
                row.setValue(raw.get(key))
            self._sync_extra()
        finally:
            self.document.end_load()
        super().refresh()

    def apply_tier(self, tier: Tier) -> None:
        super().apply_tier(tier)
        self._apply_source_tier()

    def apply_dependencies(self) -> None:
        super().apply_dependencies()
        # Source-form dependencies read from the source block, not a stage config.
        for row in self._source_rows.values():
            if row.spec.depends_on:
                row.applyDependency(self.document.get_source(row.spec.depends_on))

    # ---------------------------------------------------------- preview data

    def set_preview(self, payload: dict[str, Any]) -> None:
        """Render the result of a preview run."""
        rows = payload.get("rows", 0)
        n_features = payload.get("n_features", 0)
        date_min = payload.get("date_min") or "?"
        date_max = payload.get("date_max") or "?"
        self._summary.setText(
            f"<b>{rows:,}</b> rows &nbsp;·&nbsp; <b>{n_features}</b> columns "
            f"&nbsp;·&nbsp; {date_min} to {date_max}"
        )

        columns = payload.get("columns", [])
        self._columns_table.setRowCount(len(columns))
        for index, column in enumerate(columns):
            values = [
                column.get("name", ""),
                column.get("dtype", ""),
                str(column.get("nulls", 0)),
                _fmt(column.get("min")),
                _fmt(column.get("mean")),
                _fmt(column.get("max")),
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self._columns_table.setItem(index, col, item)
        self._columns_table.setVisible(bool(columns))
        self._columns_table.resizeColumnsToContents()
        self._columns_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )

    def set_preview_busy(self, busy: bool) -> None:
        self._preview_button.setEnabled(not busy)
        self._preview_button.setText("Loading..." if busy else "Preview data")


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 1000 or (number and abs(number) < 0.001):
        return f"{number:,.4g}"
    return f"{number:,.4f}".rstrip("0").rstrip(".")
