"""Application entry point (``gulfstream-gui``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gulfstream.workflow.bundle import Workflow, load_workflow


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gulfstream-gui", description="Gulfstream desktop workflow builder"
    )
    p.add_argument(
        "workflow",
        nargs="?",
        type=Path,
        default=None,
        help="Workflow document to open (.gsflow.yaml)",
    )
    p.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Folder that relative data paths resolve against (defaults to the current one)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:  # pragma: no cover - depends on the install
        print(
            "The desktop app needs PySide6. Install it with:\n"
            "    uv sync --extra gui",
            file=sys.stderr,
        )
        return 2

    from gulfstream.gui.main_window import MainWindow
    from gulfstream.gui.theme import apply_theme

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Gulfstream")
    app.setOrganizationName("Gulfstream")
    apply_theme(app)

    if args.workflow is not None:
        workflow = load_workflow(args.workflow)
    else:
        workflow = Workflow(project_root=str(args.project_root or Path.cwd()))

    window = MainWindow(workflow)
    if args.workflow is not None:
        window.document._path = Path(
            args.workflow
        )  # noqa: SLF001 - opening a named file
        window._update_title()  # noqa: SLF001
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
