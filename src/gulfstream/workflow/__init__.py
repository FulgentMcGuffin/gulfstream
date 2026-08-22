"""Self-contained, replayable workflow documents for gulfstream.

A :class:`~gulfstream.workflow.bundle.Workflow` captures everything a run needs —
data source, per-stage :class:`~gulfstream.common.config.Config`, and output
settings — in one YAML file. :mod:`gulfstream.workflow.runner` executes it
headlessly, so a workflow built in the GUI replays identically from the CLI.

Importable without PySide6; the GUI depends on this package, never the reverse.
"""

from __future__ import annotations

from gulfstream.workflow.bundle import (
    DataSourceSpec,
    OutputSpec,
    StageKind,
    StageSpec,
    Workflow,
    WorkflowMeta,
    load_workflow,
    save_workflow,
)
from gulfstream.workflow.history import RunRecord, list_runs, load_run_record
from gulfstream.workflow.materialize import MaterializedRun, materialize
from gulfstream.workflow.runner import RunOutcome, run_workflow

__all__ = [
    "DataSourceSpec",
    "MaterializedRun",
    "OutputSpec",
    "RunOutcome",
    "RunRecord",
    "StageKind",
    "StageSpec",
    "Workflow",
    "WorkflowMeta",
    "list_runs",
    "load_run_record",
    "load_workflow",
    "materialize",
    "run_workflow",
    "save_workflow",
]
