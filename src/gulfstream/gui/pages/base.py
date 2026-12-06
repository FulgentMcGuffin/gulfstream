"""Page scaffolding: scrolling card layout, path binding, tier and dependency rules.

Most pages are fully described by :mod:`gulfstream.gui.spec`, so
:class:`SpecPage` builds them from the registry. That is what keeps 135 settings
consistent, and it means adding a config field needs a spec, not a new form.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gulfstream.gui.document import WorkflowDocument
from gulfstream.gui.spec import (
    FieldSpec,
    Page,
    Tier,
    groups_for_page,
    specs_in_group,
)
from gulfstream.gui.widgets.factory import Card, FieldRow


class BasePage(QWidget):
    """A titled, scrolling page of cards bound to the open workflow."""

    #: Shown in the step rail and as the page heading.
    title = "Page"
    subtitle = ""
    icon = ""

    requestPage = Signal(str)  # ask the shell to navigate elsewhere

    def __init__(self, document: WorkflowDocument, parent: QWidget | None = None):
        super().__init__(parent)
        self.document = document
        self.rows: dict[str, FieldRow] = {}
        self.cards: list[Card] = []
        self._tier = Tier.SIMPLE

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QWidget()
        header.setProperty("role", "page-header")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(32, 24, 32, 12)
        header_layout.setSpacing(4)
        heading = QLabel(self.title)
        heading.setProperty("role", "page-title")
        header_layout.addWidget(heading)
        if self.subtitle:
            sub = QLabel(self.subtitle)
            sub.setProperty("role", "page-subtitle")
            sub.setWordWrap(True)
            header_layout.addWidget(sub)
        outer.addWidget(header)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._body = QWidget()
        self.body = QVBoxLayout(self._body)
        self.body.setContentsMargins(32, 8, 32, 32)
        self.body.setSpacing(16)
        self._scroll.setWidget(self._body)
        outer.addWidget(self._scroll, 1)

        self.build()
        self.body.addStretch(1)

        self.document.columnsChanged.connect(self.on_columns_changed)

    # ----------------------------------------------------------- build hooks

    def build(self) -> None:
        """Subclasses add cards here."""

    def add_card(self, title: str, subtitle: str = "") -> Card:
        card = Card(title, subtitle)
        self.cards.append(card)
        self.body.addWidget(card)
        return card

    def add_field(self, card: Card, spec: FieldSpec) -> FieldRow:
        """Add a spec-driven row and bind it to its config path."""
        row = card.addRow(FieldRow(spec))
        self.rows[spec.path] = row
        row.changed.connect(lambda p=spec.path: self._on_row_changed(p))
        return row

    # -------------------------------------------------------------- binding

    def _on_row_changed(self, path: str) -> None:
        if self.document.loading:
            return
        self.document.set(path, self.rows[path].value())
        self.apply_dependencies()
        self.on_edited(path)

    def on_edited(self, path: str) -> None:
        """Hook for pages that react to their own edits."""

    def refresh(self) -> None:
        """Load current workflow values into every bound row."""
        self.document.begin_load()
        try:
            for path, row in self.rows.items():
                row.setValue(self.document.get(path))
        finally:
            self.document.end_load()
        self.on_columns_changed(self.document.columns)
        self.apply_tier(self._tier)
        self.apply_dependencies()

    def apply_dependencies(self) -> None:
        """Show or hide rows according to the field they depend on."""
        for row in self.rows.values():
            if row.spec.depends_on:
                row.applyDependency(self.document.get(row.spec.depends_on))
        for card in self.cards:
            card.refreshVisibility()

    def apply_tier(self, tier: Tier) -> None:
        self._tier = tier
        for row in self.rows.values():
            row.applyTier(tier)
        self.apply_dependencies()

    def on_columns_changed(self, columns: list[str]) -> None:
        for row in self.rows.values():
            row.setColumns(columns)


class SpecPage(BasePage):
    """A page built entirely from the field registry."""

    page: Page = Page.EXTRAS
    #: Optional per-group subtitles.
    group_notes: dict[str, str] = {}

    def build(self) -> None:
        for group in groups_for_page(self.page):
            card = self.add_card(group, self.group_notes.get(group, ""))
            for spec in specs_in_group(self.page, group):
                self.add_field(card, spec)


def value_or(value: Any, fallback: Any) -> Any:
    """Small helper for pages reading possibly-unset config values."""
    return fallback if value in (None, "", []) else value
