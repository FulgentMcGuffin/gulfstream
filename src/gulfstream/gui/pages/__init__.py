"""Workflow editor pages, in step order."""

from __future__ import annotations

from gulfstream.gui.pages.base import BasePage, SpecPage
from gulfstream.gui.pages.config_pages import (
    DetectionPage,
    ExtrasPage,
    FeaturesPage,
    PredictionPage,
    RefinementPage,
)
from gulfstream.gui.pages.data import DataPage
from gulfstream.gui.pages.results import ResultsPage
from gulfstream.gui.pages.run import RunPage

__all__ = [
    "BasePage",
    "DataPage",
    "DetectionPage",
    "ExtrasPage",
    "FeaturesPage",
    "PredictionPage",
    "RefinementPage",
    "ResultsPage",
    "RunPage",
    "SpecPage",
]
