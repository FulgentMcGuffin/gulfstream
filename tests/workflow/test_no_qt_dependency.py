"""``gulfstream.workflow`` must import and run with no Qt installed.

This is the guarantee that replay does not depend on the desktop app: a saved
workflow has to run on a server, in CI, or on a machine that never installed the
``gui`` extra.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

BLOCK_AND_IMPORT = textwrap.dedent("""
    import sys

    class QtBlocker:
        \"\"\"Meta-path finder that makes PySide6 look uninstalled.\"\"\"

        BLOCKED = {"PySide6", "shiboken6"}

        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in self.BLOCKED:
                raise ImportError(f"blocked for this test: {fullname}")
            return None

    sys.meta_path.insert(0, QtBlocker())

    # Prove the blocker actually works before trusting the result.
    try:
        import PySide6  # noqa: F401
    except ImportError:
        pass
    else:
        raise AssertionError("the Qt blocker did not take effect")

    import gulfstream.workflow  # noqa: F401
    from gulfstream.workflow import Workflow, load_workflow, save_workflow  # noqa: F401
    from gulfstream.workflow.runner import main, run_workflow  # noqa: F401
    from gulfstream.workflow.materialize import materialize  # noqa: F401
    from gulfstream.workflow.history import list_runs  # noqa: F401
    from gulfstream.workflow.protocol import Emitter  # noqa: F401

    workflow = Workflow()
    assert workflow.validation_errors() == []
    print("OK")
    """)


def test_workflow_package_imports_without_qt() -> None:
    result = subprocess.run(
        [sys.executable, "-c", BLOCK_AND_IMPORT],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "OK" in result.stdout


def test_workflow_modules_do_not_reference_qt() -> None:
    """A stray Qt import would only fail on a machine without the gui extra."""
    from pathlib import Path

    package = Path(__import__("gulfstream.workflow", fromlist=["x"]).__file__).parent
    offenders = [
        path.name
        for path in package.glob("*.py")
        if "import PySide6" in path.read_text(encoding="utf-8")
        or "from PySide6" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, f"Qt imported in workflow modules: {offenders}"
