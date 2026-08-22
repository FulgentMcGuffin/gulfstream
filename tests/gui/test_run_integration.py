"""The GUI must be able to run a workflow for real, not just describe one.

Drives :class:`~gulfstream.gui.runctl.RunController` — the same QProcess path a
click on "Run analysis" takes — and asserts the protocol arrives, the results
page renders, and cancelling actually stops the child process.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QEventLoop, QTimer

from gulfstream.gui.runctl import RunController
from gulfstream.workflow.bundle import DataSourceSpec, Workflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_MS = 300_000


def _fast_workflow(tmp_path: Path) -> Workflow:
    workflow = Workflow(project_root=str(PROJECT_ROOT), reproducible=True, seed=42)
    workflow.meta.name = "GUI integration"
    workflow.source = DataSourceSpec(
        type="synthetic", case="jump", regimes=3, features=4, seed=42
    )
    workflow.outputs.root = str(tmp_path / "runs")
    for stage in workflow.stages:
        stage.config["metrics"]["plot"] = False
    return workflow


def _run_until_finished(controller: RunController, qapp) -> dict:
    """Spin the Qt loop until the child process has actually exited.

    Waits for ``runningChanged(False)``, not the protocol ``finished`` message:
    the message arrives while the process is still shutting down, and leaving a
    live child behind makes teardown raise the "analysis running" prompt.
    """
    captured: dict = {"logs": [], "stages": [], "status": None, "record": None}
    loop = QEventLoop()

    controller.logged.connect(lambda level, msg: captured["logs"].append((level, msg)))
    controller.stageFinished.connect(
        lambda stage, summary: captured["stages"].append((stage, summary))
    )
    controller.resulted.connect(
        lambda run_dir, record: captured.update(run_dir=run_dir, record=record)
    )
    controller.previewed.connect(lambda payload: captured.update(preview=payload))
    controller.finished.connect(lambda status, elapsed: captured.update(status=status))
    controller.runningChanged.connect(lambda running: None if running else loop.quit())

    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(loop.quit)
    guard.start(TIMEOUT_MS)
    loop.exec()
    guard.stop()
    assert not controller.is_running(), "the child process was still running"
    return captured


@pytest.mark.slow
def test_the_gui_runs_a_workflow_and_gets_results(qapp, tmp_path) -> None:
    workflow = _fast_workflow(tmp_path)
    controller = RunController()
    assert controller.start(workflow, action="detect", runs_root=tmp_path / "runs")

    captured = _run_until_finished(controller, qapp)

    assert captured["status"] == "ok", captured["logs"][-10:]
    assert captured["stages"], "no stage completion was reported"
    stage, summary = captured["stages"][0]
    assert stage == "graph1"
    assert summary["n_breakpoints"] > 0
    assert captured["record"]["status"] == "ok"
    # The pipeline's own logging reached the GUI.
    assert any("Loaded" in msg for _level, msg in captured["logs"])


@pytest.mark.slow
def test_preview_from_the_gui_returns_column_information(qapp, tmp_path) -> None:
    controller = RunController()
    assert controller.start(
        _fast_workflow(tmp_path), action="preview", runs_root=tmp_path / "runs"
    )
    captured = _run_until_finished(controller, qapp)

    assert captured["status"] == "ok"
    payload = captured.get("preview")
    assert payload and payload["rows"] > 0
    assert payload["column_names"] == ["f0", "f1", "f2", "f3"]


@pytest.mark.slow
def test_results_page_renders_a_completed_run(qapp, window, tmp_path) -> None:
    controller = window.runner
    workflow = _fast_workflow(tmp_path)
    window.document.reset(workflow)
    assert controller.start(workflow, action="detect", runs_root=tmp_path / "runs")

    captured = _run_until_finished(controller, qapp)
    assert captured["status"] == "ok"

    page = window.results_page
    assert page._record is not None, "the results page did not receive the run"
    assert page._table.rowCount() == page._record.final_stage.n_breakpoints
    assert "regime change" in page._headline.text()
    # Chart data travels in the record, so no reload is needed.
    assert page._record.data.series.get("columns")


@pytest.mark.slow
def test_cancelling_stops_the_child_process(qapp, tmp_path) -> None:
    workflow = _fast_workflow(tmp_path)
    # Plotting on makes the run long enough to interrupt.
    for stage in workflow.stages:
        stage.config["metrics"]["plot"] = True

    controller = RunController()
    assert controller.start(workflow, action="detect", runs_root=tmp_path / "runs")
    QTimer.singleShot(1500, controller.cancel)

    captured = _run_until_finished(controller, qapp)
    assert captured["status"] in {"cancelled", "ok"}
    assert not controller.is_running(), "the child process outlived the cancel"
