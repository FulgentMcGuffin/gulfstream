"""A saved workflow must reproduce its results, later and elsewhere.

These are the tests behind the promise "build it once, replay it any time":
the same document run twice gives identical breakpoints, the run record is
self-describing, and the files the runner materialises drive the plain CLI to
the same answer.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from gulfstream.workflow.bundle import (
    DataSourceSpec,
    StageKind,
    Workflow,
    load_workflow,
    save_workflow,
)
from gulfstream.workflow.history import list_runs, load_run_record
from gulfstream.workflow.materialize import WORKFLOW_FILENAME, materialize
from gulfstream.workflow.protocol import parse_runner_message
from gulfstream.workflow.runner import run_workflow

PROJECT_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def _fast_workflow(name: str = "Replay test") -> Workflow:
    """A small synthetic workflow: real detection, no plotting, seconds to run."""
    workflow = Workflow(project_root=str(PROJECT_ROOT), reproducible=True, seed=42)
    workflow.meta.name = name
    workflow.source = DataSourceSpec(
        type="synthetic", case="jump", regimes=3, features=4, seed=42
    )
    for stage in workflow.stages:
        stage.config["metrics"]["plot"] = False
    return workflow


@pytest.fixture(scope="module")
def first_run(tmp_path_factory):
    runs_root = tmp_path_factory.mktemp("runs")
    outcome = run_workflow(_fast_workflow(), runs_root=runs_root)
    assert outcome.ok, outcome.record.error
    return outcome, runs_root


def test_a_run_finds_regimes_and_records_them(first_run) -> None:
    outcome, _ = first_run
    assert outcome.final_breakpoints, "detection found nothing on synthetic jump data"
    final = outcome.record.final_stage
    assert len(final.breakpoint_dates) == len(final.breakpoints)
    assert outcome.record.data.rows > 0


def test_the_run_record_is_self_describing(first_run) -> None:
    outcome, _ = first_run
    record = load_run_record(outcome.record.run_dir)
    assert record.workflow, "the run did not store the workflow that produced it"
    assert record.provenance["packages"]["polars"]
    assert record.provenance["python"]
    # Enough to redraw the chart without the original data source.
    assert record.data.series.get("columns")


def test_running_the_same_workflow_twice_gives_the_same_answer(tmp_path) -> None:
    workflow = _fast_workflow("Determinism")
    first = run_workflow(workflow, runs_root=tmp_path / "a")
    second = run_workflow(workflow, runs_root=tmp_path / "b")
    assert first.ok and second.ok
    assert first.final_breakpoints == second.final_breakpoints


def test_a_saved_workflow_replays_identically(first_run, tmp_path) -> None:
    """Save, reload from disk, run again — the core replay guarantee."""
    outcome, _ = first_run
    saved = save_workflow(_fast_workflow(), tmp_path / "saved.gsflow.yaml")
    replayed = run_workflow(load_workflow(saved), runs_root=tmp_path / "replay")
    assert replayed.ok, replayed.record.error
    assert replayed.final_breakpoints == outcome.final_breakpoints


def test_a_run_folder_replays_itself(first_run, tmp_path) -> None:
    """The workflow copy inside a run folder is enough to reproduce it."""
    outcome, _ = first_run
    stored = load_workflow(f"{outcome.record.run_dir}/{WORKFLOW_FILENAME}")
    replayed = run_workflow(stored, runs_root=tmp_path / "from-run-folder")
    assert replayed.final_breakpoints == outcome.final_breakpoints


def test_replay_through_the_command_line(tmp_path) -> None:
    """`gulfstream-replay` reproduces a GUI-built workflow with no GUI present."""
    saved = save_workflow(_fast_workflow("CLI replay"), tmp_path / "cli.gsflow.yaml")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gulfstream.workflow.runner",
            str(saved),
            "--runs-root",
            str(tmp_path / "runs"),
            "--ndjson",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(PROJECT_ROOT),
    )
    assert result.returncode == 0, result.stderr[-3000:]

    messages = [
        m for line in result.stdout.splitlines() if (m := parse_runner_message(line))
    ]
    kinds = {str(m.t) for m in messages}
    assert {"started", "stage_done", "result", "finished"} <= kinds
    # Nothing but protocol on stdout, so a host never mis-parses library output.
    assert all(
        line.startswith("{") for line in result.stdout.splitlines() if line.strip()
    )

    records = list_runs(tmp_path / "runs")
    assert records and records[0].status == "ok"
    assert records[0].stages[0].breakpoints


def test_materialized_config_runs_through_the_plain_cli(tmp_path) -> None:
    """The files a run leaves behind work with `python -m gulfstream.cli`."""
    run = materialize(_fast_workflow("CLI equivalence"), tmp_path / "run")
    stage = run.stage(StageKind.GRAPH1)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gulfstream.cli",
            "--mode",
            "graph1",
            "--config",
            str(stage.config_path),
            "--source-config",
            str(run.source_path),
            "--img-dir",
            str(tmp_path / "img"),
            "--log-dir",
            str(tmp_path / "log"),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(PROJECT_ROOT),
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_graph2_and_forecast_run_and_are_recorded(tmp_path) -> None:
    workflow = _fast_workflow("Refine and forecast")
    graph2 = workflow.stage(StageKind.GRAPH2)
    graph2.enabled = True
    graph2.config["retrain"]["max_iter"] = 2
    graph2.config["forecast"] = {
        "enabled": True,
        "method": "xgboost",
        "future_steps": 5,
        "xgboost": {"n_lags": 10, "train_split": 0.8, "n_estimators": 20},
    }
    outcome = run_workflow(workflow, runs_root=tmp_path / "runs")
    assert outcome.ok, outcome.record.error

    kinds = [s.kind for s in outcome.record.stages]
    assert kinds == ["graph1", "graph2"]
    assert outcome.record.stages[
        -1
    ].has_forecast, "forecast did not run on the final stage"
    assert not outcome.record.stages[0].has_forecast, "forecast ran twice"


def test_an_invalid_workflow_is_reported_not_run(tmp_path) -> None:
    workflow = _fast_workflow("Invalid")
    workflow.stage(StageKind.GRAPH1).enabled = False
    outcome = run_workflow(workflow, runs_root=tmp_path / "runs")
    assert not outcome.ok
    assert outcome.record.status == "invalid"
    assert outcome.record.error


def test_preview_describes_the_data_without_detecting(tmp_path) -> None:
    outcome = run_workflow(
        _fast_workflow("Preview"), runs_root=tmp_path / "runs", action="preview"
    )
    assert outcome.ok
    assert outcome.record.stages == []
    assert outcome.record.data.rows > 0
    assert outcome.record.data.columns


def test_old_runs_are_pruned(tmp_path) -> None:
    workflow = _fast_workflow("Pruning")
    workflow.outputs.keep_runs = 2
    for _ in range(3):
        run_workflow(workflow, runs_root=tmp_path / "runs")
    assert len(list_runs(tmp_path / "runs")) <= 2


def test_run_records_are_json_serialisable(first_run) -> None:
    outcome, _ = first_run
    json.loads(outcome.record.model_dump_json())
