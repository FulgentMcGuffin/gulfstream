"""Qt test fixtures — one offscreen application for the whole session."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qapp):
    from gulfstream.gui.main_window import MainWindow

    win = MainWindow()
    yield win
    # Closing raises modal prompts when a run is live or the document is dirty,
    # and a modal never returns without a user. Clear both first.
    if win.runner.is_running():
        win.runner.cancel()
        win.runner._process and win.runner._process.waitForFinished(10_000)
    win.document._mark_clean()
    win.close()
    win.deleteLater()
