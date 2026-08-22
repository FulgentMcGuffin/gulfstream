"""Gulfstream Desktop — a PySide6 front end for building and replaying workflows.

Requires the ``gui`` extra (``uv sync --extra gui``). Everything the GUI runs is
defined in :mod:`gulfstream.workflow`, which imports without Qt, so workflows
built here replay headlessly.
"""

from __future__ import annotations

__all__ = ["main"]


def main() -> int:
    """Launch the desktop app (``gulfstream-gui``)."""
    from gulfstream.gui.app import main as _main

    return _main()
