"""Result presentation: chart, tables, and image gallery."""

from __future__ import annotations

from gulfstream.gui.results.chart import RegimeChart
from gulfstream.gui.results.gallery import ImageGallery, ImageViewer
from gulfstream.gui.results.tables import BreakpointTable, RunHistoryTree

__all__ = [
    "BreakpointTable",
    "ImageGallery",
    "ImageViewer",
    "RegimeChart",
    "RunHistoryTree",
]
