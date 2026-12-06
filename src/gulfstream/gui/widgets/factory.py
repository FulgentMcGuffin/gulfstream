"""Turns a :class:`~gulfstream.gui.spec.FieldSpec` into a labelled, wired row.

Pages never construct widgets directly; they name config paths and this module
decides the control, the sweep affordance, the help text, and the visibility
rule. That is what keeps 135 settings consistent and what makes adding a config
field a one-line change on the pages.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gulfstream.gui.spec import FieldKind, FieldSpec, Tier
from gulfstream.gui.widgets.editors import (
    BoolEditor,
    ColumnsEditor,
    Editor,
    EnumEditor,
    GroupListEditor,
    IntListEditor,
    NumberEditor,
    PathEditor,
    SingleColumnEditor,
    StringListEditor,
    TextEditor,
)
from gulfstream.gui.widgets.structured import (
    HyperparamEditor,
    KernelParamsEditor,
    KeyValueEditor,
    ReadOnlyEditor,
)
from gulfstream.gui.widgets.sweep import SweepEditor

#: Fields whose value is a single column name rather than a set.
_SINGLE_COLUMN_PATHS = frozenset({"forecast.target"})


def make_base_editor(spec: FieldSpec) -> Editor:
    """The control for one value of ``spec`` (before any sweep wrapping)."""
    kind = spec.kind
    if kind is FieldKind.BOOL:
        return BoolEditor()
    if kind is FieldKind.INT:
        return NumberEditor(
            integer=True, minimum=spec.minimum, maximum=spec.maximum, suffix=spec.suffix
        )
    if kind is FieldKind.FLOAT:
        return NumberEditor(
            minimum=spec.minimum,
            maximum=spec.maximum,
            decimals=spec.decimals,
            suffix=spec.suffix,
        )
    if kind is FieldKind.ENUM:
        assert spec.enum is not None, f"{spec.path} declares no enum"
        return EnumEditor(
            spec.enum, allow_empty=not spec.sweep or spec.depends_on is not None
        )
    if kind is FieldKind.COLUMNS:
        return (
            SingleColumnEditor()
            if spec.path in _SINGLE_COLUMN_PATHS
            else ColumnsEditor()
        )
    if kind is FieldKind.DIR:
        return PathEditor(directory=True)
    if kind is FieldKind.FILE:
        return PathEditor(directory=False)
    if kind is FieldKind.KERNEL_PARAMS:
        return KernelParamsEditor()
    if kind is FieldKind.HYPERPARAM:
        return HyperparamEditor(spec.path.rsplit(".", 1)[-1])
    if kind is FieldKind.KEY_VALUE:
        return KeyValueEditor()
    if kind is FieldKind.INT_LIST:
        return IntListEditor()
    if kind is FieldKind.STRING_LIST:
        return StringListEditor()
    if kind is FieldKind.GROUP_LIST:
        return GroupListEditor()
    if spec.path == "retrain.regimes_df":
        return ReadOnlyEditor("Carried over from the detection stage")
    return TextEditor()


def make_editor(spec: FieldSpec) -> Editor:
    """The full control for ``spec``, wrapped in a sweep editor when relevant."""
    if spec.sweep:
        return SweepEditor(lambda: make_base_editor(spec))
    return make_base_editor(spec)


class FieldRow(QWidget):
    """A labelled control with help text and dependency-driven visibility."""

    changed = Signal()

    def __init__(self, spec: FieldSpec, parent: QWidget | None = None):
        super().__init__(parent)
        self.spec = spec
        self.editor = make_editor(spec)
        self.editor.changed.connect(self.changed)

        self._label = QLabel(spec.label)
        self._label.setProperty("role", "field-label")
        self._label.setWordWrap(True)
        self._label.setMinimumWidth(190)
        self._label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

        self._help = QLabel(spec.help)
        self._help.setProperty("role", "help")
        self._help.setWordWrap(True)
        self._help.setVisible(bool(spec.help))

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(2)
        right.addWidget(self.editor)
        right.addWidget(self._help)

        # Cap the control column so help text wraps at a readable measure
        # instead of stretching across a wide window.
        holder = QWidget()
        holder.setLayout(right)
        holder.setMaximumWidth(680)

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setHorizontalSpacing(14)
        layout.addWidget(self._label, 0, 0, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(holder, 0, 1)
        layout.setColumnStretch(2, 1)

        if spec.help:
            self.setToolTip(spec.help)

    # ------------------------------------------------------------------ value

    def value(self) -> Any:
        return self.editor.value()

    def setValue(self, value: Any) -> None:
        self.editor.blockSignals(True)
        try:
            self.editor.setValue(value)
        finally:
            self.editor.blockSignals(False)

    def setColumns(self, columns: list[str]) -> None:
        """Push previewed column names into any column-picking editor."""
        for widget in self._column_editors():
            widget.setColumns(columns)

    def _column_editors(self) -> Iterable[Any]:
        candidates = [self.editor]
        if isinstance(self.editor, SweepEditor):
            candidates = [e for _r, e, _b in self.editor._rows]  # noqa: SLF001
        return [c for c in candidates if hasattr(c, "setColumns")]

    def applyTier(self, tier: Tier) -> None:
        """Hide expert-only fields, and the compare affordance, in Simple mode."""
        self._tier_ok = tier is Tier.EXPERT or self.spec.tier is Tier.SIMPLE
        if isinstance(self.editor, SweepEditor):
            self.editor.setAddVisible(tier is Tier.EXPERT)
        self._refresh_visibility()

    def applyDependency(self, current_value: Any) -> None:
        """Show only when the controlling field holds the required value."""
        self._dependency_ok = _dependency_satisfied(self.spec, current_value)
        self._refresh_visibility()

    def _refresh_visibility(self) -> None:
        visible = getattr(self, "_tier_ok", True) and getattr(
            self, "_dependency_ok", True
        )
        self.setVisible(visible)

    def showHelp(self, show: bool) -> None:
        self._help.setVisible(show and bool(self.spec.help))


def _dependency_satisfied(spec: FieldSpec, current: Any) -> bool:
    """True when ``current`` (a scalar or a sweep list) contains the trigger."""
    if spec.depends_on is None:
        return True
    wanted = spec.depends_value
    if isinstance(current, (list, tuple, set)):
        return any(_matches(v, wanted) for v in current)
    return _matches(current, wanted)


def _matches(value: Any, wanted: Any) -> bool:
    if isinstance(wanted, (list, tuple, set)):
        return any(_matches(value, item) for item in wanted)
    if isinstance(wanted, bool) or isinstance(value, bool):
        return bool(value) == bool(wanted)
    return str(value) == str(wanted)


class Card(QFrame):
    """A titled group of field rows."""

    changed = Signal()

    def __init__(self, title: str, subtitle: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("role", "card")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self._rows: list[FieldRow] = []

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(18, 14, 18, 14)
        self._layout.setSpacing(2)

        heading = QLabel(title)
        heading.setProperty("role", "card-title")
        self._layout.addWidget(heading)
        if subtitle:
            note = QLabel(subtitle)
            note.setProperty("role", "card-subtitle")
            note.setWordWrap(True)
            self._layout.addWidget(note)
        self._layout.addSpacing(6)

    def addRow(self, row: FieldRow) -> FieldRow:
        row.changed.connect(self.changed)
        self._rows.append(row)
        self._layout.addWidget(row)
        return row

    def addWidget(self, widget: QWidget) -> QWidget:
        self._layout.addWidget(widget)
        return widget

    @property
    def rows(self) -> list[FieldRow]:
        return list(self._rows)

    def refreshVisibility(self) -> None:
        """Hide the whole card when every field inside it is hidden.

        Uses ``isHidden`` rather than ``isVisible``: this runs during
        construction, before the window is shown, and ``isVisible`` is False for
        everything until then — which would hide every card permanently. Cards
        holding no field rows manage their own visibility and are left alone.
        """
        if not self._rows:
            return
        self.setVisible(any(not r.isHidden() for r in self._rows))


def build_rows(
    card: Card,
    specs: Iterable[FieldSpec],
    on_change: Callable[[], None] | None = None,
) -> dict[str, FieldRow]:
    """Create and register a row per spec; returns them keyed by config path."""
    rows: dict[str, FieldRow] = {}
    for spec in specs:
        row = card.addRow(FieldRow(spec))
        if on_change is not None:
            row.changed.connect(on_change)
        rows[spec.path] = row
    return rows
