"""The five settings pages, built from the field registry.

Each is a thin subclass of :class:`~gulfstream.gui.pages.base.SpecPage`; the
labels, help text, ordering, and visibility rules all live in
:mod:`gulfstream.gui.spec`. Only genuinely page-specific behaviour is written
here: the combination counter on Detection, and the refinement on/off switch.
"""

from __future__ import annotations

import math

from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QWidget

from gulfstream.gui.pages.base import SpecPage
from gulfstream.gui.spec import Page, specs_for_page
from gulfstream.gui.widgets.sweep import SweepCountLabel, SweepEditor


class FeaturesPage(SpecPage):
    """Which of the loaded columns are charted and explained."""

    title = "Columns"
    subtitle = (
        "Choose which columns appear in charts and explanations. "
        "Preview your data first and these become pick-lists."
    )
    page = Page.FEATURES
    group_notes = {
        "Charting": "Shown on the regime chart in the results.",
        "Explainability": "Used to describe what makes each regime different.",
    }

    def build(self) -> None:
        super().build()
        note = QLabel(
            "Detection always uses every column. These settings only affect what is "
            "reported back to you."
        )
        note.setProperty("role", "note")
        note.setWordWrap(True)
        self.body.addWidget(note)


class DetectionPage(SpecPage):
    """How regimes are found — the heart of the workflow."""

    title = "Detection"
    subtitle = "How regime changes are found and confirmed."
    page = Page.DETECTION
    group_notes = {
        "Approach": "Start here. Everything below adapts to this choice.",
        "Signal extraction": "Large column sets are compressed before searching for changes.",
        "Search depth": "How hard to look, and how short a regime may be.",
        "Confirming a change": "Candidate changes must pass a statistical test to be reported.",
        "Kernel": "Advanced: the kernel used to compare distributions.",
        "Method options": "Settings for the signal extraction method you chose.",
        "Search options": "Settings for the search method you chose.",
    }

    def build(self) -> None:
        super().build()
        self._count = SweepCountLabel()
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._count)
        layout.addStretch(1)
        self.body.addWidget(holder)

    def on_edited(self, path: str) -> None:
        self._update_count()

    def refresh(self) -> None:
        super().refresh()
        self._update_count()

    def _update_count(self) -> None:
        """Multiply out the sweep lengths so the cost of a comparison is visible."""
        combinations = 1
        for spec in specs_for_page(self.page):
            row = self.rows.get(spec.path)
            if row is None or not isinstance(row.editor, SweepEditor):
                continue
            if row.isHidden() and row.spec.depends_on:
                continue
            combinations *= max(1, row.editor.count())
        self._count.setCombinations(min(combinations, 10**6))


class RefinementPage(SpecPage):
    """Optional Graph 2 — split the regimes that still look mixed."""

    title = "Refinement"
    subtitle = "Optionally re-examine the regimes that look least consistent and split them further."
    page = Page.REFINEMENT
    group_notes = {
        "Refinement": "Each round re-runs detection on the worst-fitting regime only.",
    }

    def build(self) -> None:
        self._enable = QCheckBox("Refine the regimes after detection")
        self._enable.setToolTip(
            "Runs a second pass that repeatedly splits whichever regime is least "
            "internally consistent, until it is good enough or the round limit is reached."
        )
        self._enable.toggled.connect(self._on_enable)
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.addWidget(self._enable)
        layout.addStretch(1)
        self.body.addWidget(holder)
        super().build()

    def _on_enable(self, checked: bool) -> None:
        if self.document.loading:
            return
        self.document.set_graph2_enabled(checked)
        self._sync_enabled()

    def _sync_enabled(self) -> None:
        enabled = self.document.graph2_enabled()
        for card in self.cards:
            card.setEnabled(enabled)

    def refresh(self) -> None:
        self.document.begin_load()
        try:
            self._enable.setChecked(self.document.graph2_enabled())
        finally:
            self.document.end_load()
        super().refresh()
        self._sync_enabled()


class PredictionPage(SpecPage):
    """Optional forecasting on top of the detected regimes."""

    title = "Prediction"
    subtitle = "Optionally project a column forward once the regimes are known."
    page = Page.PREDICTION
    group_notes = {
        "Forecast": "Fitted on the full history, then projected beyond the last date.",
        "Gradient boosting": "Settings for XGBoost.",
        "Neural network": "Settings for the temporal convolutional network.",
    }

    def build(self) -> None:
        super().build()
        note = QLabel(
            "The forecast runs at the end of the workflow — after refinement when that "
            "is switched on."
        )
        note.setProperty("role", "note")
        note.setWordWrap(True)
        self.body.addWidget(note)


class ExtrasPage(SpecPage):
    """Every remaining stage: robustness, stability, streaming, panel, export."""

    title = "Checks & output"
    subtitle = (
        "Optional analyses that test how much to trust the result, and where the "
        "output is written."
    )
    page = Page.EXTRAS
    group_notes = {
        "Robustness": "Re-runs detection under varied settings to see which changes survive.",
        "Stability": "Re-runs on subsets of the data and columns.",
        "Uncertainty": "Turns each change date into a range.",
        "Streaming": "Replays the analysis as the data arrived.",
        "Panel": "Finds one shared set of changes across groups of columns.",
        "Z-scores": "Scores how unusual each observation is within its own regime.",
        "Regime count": "Learns how many regimes there are instead of fixing it.",
        "Export": "Workbooks and machine-readable feeds.",
        "Reporting": "What is charted and how much detail is produced.",
        "Logging": "Diagnostic output.",
    }


def combination_count(page: DetectionPage) -> int:
    """Combinations the detection page currently implies (used in tests)."""
    total = 1
    for row in page.rows.values():
        if isinstance(row.editor, SweepEditor):
            total *= max(1, row.editor.count())
    return int(math.prod([total]))
