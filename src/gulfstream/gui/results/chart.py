"""The regime chart: your series with each detected regime shaded.

Drawn on matplotlib's Qt canvas — matplotlib is already a project dependency, so
this adds no new package while giving real pan and zoom. The data comes from the
run record's downsampled series, which means a run opened from history renders
without touching the original source.
"""

from __future__ import annotations

from typing import Any, Sequence

import matplotlib

matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import (  # noqa: E402
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure  # noqa: E402
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget  # noqa: E402

#: Regime fill colours, cycled. Chosen to stay legible behind a dark line.
_REGIME_COLORS = (
    "#4C6EF5",
    "#E8590C",
    "#2F9E44",
    "#9C36B5",
    "#1098AD",
    "#E03131",
    "#F59F00",
    "#5C7CFA",
    "#087F5B",
    "#C2255C",
)


class RegimeChart(QWidget):
    """Line chart of the charted columns with regime bands and change points."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._figure = Figure(figsize=(9, 4.5), layout="constrained")
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)

        self._empty = QLabel("Run the workflow to see regimes here.")
        self._empty.setProperty("role", "empty")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self._empty)
        layout.addWidget(self._toolbar)
        layout.addWidget(self._canvas, 1)
        self._show_empty(True)

    def _show_empty(self, empty: bool) -> None:
        self._empty.setVisible(empty)
        self._toolbar.setVisible(not empty)
        self._canvas.setVisible(not empty)

    def clear(self) -> None:
        self._figure.clear()
        self._canvas.draw_idle()
        self._show_empty(True)

    def render_run(
        self,
        series: dict[str, Any],
        breakpoint_dates: Sequence[str],
        *,
        low_confidence_dates: Sequence[str] = (),
        title: str = "",
    ) -> None:
        """Draw the chart from a run record's series block and change dates."""
        dates = list(series.get("dates_spark") or [])
        columns = [c for c in series.get("columns", []) if c.get("spark")]
        if not dates or not columns:
            self.clear()
            return

        self._figure.clear()
        axes = self._figure.subplots(len(columns), 1, sharex=True, squeeze=False)[:, 0]
        boundaries = _boundary_positions(dates, breakpoint_dates)
        low_conf = set(low_confidence_dates)

        for axis, column in zip(axes, columns):
            values = column["spark"][: len(dates)]
            _shade_regimes(axis, len(dates), boundaries)
            axis.plot(
                range(len(values)), values, linewidth=1.4, color="#1b1b1f", zorder=3
            )
            axis.set_ylabel(column["name"], fontsize=9)
            axis.grid(True, alpha=0.15, linewidth=0.6)
            for position, date in zip(boundaries, breakpoint_dates):
                axis.axvline(
                    position,
                    color="#c92a2a" if date in low_conf else "#212529",
                    linestyle="--" if date in low_conf else "-",
                    linewidth=1.0,
                    alpha=0.8,
                    zorder=4,
                )

        bottom = axes[-1]
        ticks = _tick_positions(len(dates))
        bottom.set_xticks(ticks)
        bottom.set_xticklabels([dates[i] for i in ticks], fontsize=8, rotation=0)
        if title:
            self._figure.suptitle(title, fontsize=11)

        self._canvas.draw_idle()
        self._show_empty(False)

    def save(self, path: str) -> None:
        self._figure.savefig(path, dpi=150)


def _boundary_positions(dates: list[str], breakpoint_dates: Sequence[str]) -> list[int]:
    """Map change dates onto the downsampled x-axis."""
    positions: list[int] = []
    for target in breakpoint_dates:
        position = next((i for i, d in enumerate(dates) if d >= target), None)
        if position is not None:
            positions.append(position)
    return positions


def _shade_regimes(axis: Any, length: int, boundaries: list[int]) -> None:
    edges = [0, *boundaries, length - 1]
    for index in range(len(edges) - 1):
        axis.axvspan(
            edges[index],
            edges[index + 1],
            color=_REGIME_COLORS[index % len(_REGIME_COLORS)],
            alpha=0.13,
            linewidth=0,
            zorder=1,
        )


def _tick_positions(length: int, count: int = 6) -> list[int]:
    if length <= count:
        return list(range(length))
    step = max(1, length // count)
    return list(range(0, length, step))
