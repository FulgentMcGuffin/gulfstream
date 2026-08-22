"""Write a workflow to disk as the exact files a run consumes.

Materializing before executing buys three things: feature loading keeps going
through the Hamilton source-YAML path (a project non-negotiable), the run
directory is a complete record of what ran, and the same files can be replayed
by the plain CLI without any workflow machinery.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gulfstream.workflow.bundle import StageKind, Workflow, slugify

SOURCE_FILENAME = "source.yaml"
WORKFLOW_FILENAME = "workflow.gsflow.yaml"
RECORD_FILENAME = "run.json"


@dataclass
class MaterializedStage:
    """One stage's resolved config, written next to its output directories."""

    kind: StageKind
    config_path: Path
    params: dict[str, Any]
    metrics_dir: Path
    log_dir: Path


@dataclass
class MaterializedRun:
    """Everything a run needs, resolved onto the filesystem."""

    run_id: str
    run_dir: Path
    source_path: Path
    workflow_path: Path
    project_root: Path
    stages: list[MaterializedStage] = field(default_factory=list)

    @property
    def record_path(self) -> Path:
        return self.run_dir / RECORD_FILENAME

    def stage(self, kind: StageKind | str) -> MaterializedStage | None:
        kind = StageKind(str(kind))
        return next((s for s in self.stages if s.kind == kind), None)


def new_run_id(workflow: Workflow, *, now: dt.datetime | None = None) -> str:
    """Sortable, human-readable run identifier."""
    stamp = (now or dt.datetime.now()).strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{slugify(workflow.meta.name)}"


def _dump_yaml(data: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return path


def materialize(
    workflow: Workflow,
    run_dir: str | Path,
    *,
    run_id: str | None = None,
) -> MaterializedRun:
    """Write source, per-stage configs, and the workflow itself into ``run_dir``."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    root = workflow.root_path()

    source_path = _dump_yaml(workflow.resolved_source(), run_dir / SOURCE_FILENAME)
    workflow_path = _dump_yaml(workflow.to_yaml_dict(), run_dir / WORKFLOW_FILENAME)

    stages: list[MaterializedStage] = []
    for spec in workflow.active_stages():
        metrics_dir = run_dir / "metrics" / str(spec.kind)
        log_dir = run_dir / "logs" / str(spec.kind)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        params = workflow.resolved_stage_config(
            spec, metrics_dir=metrics_dir, log_dir=log_dir
        )
        config_path = _dump_yaml(params, run_dir / f"config_{spec.kind}.yaml")
        stages.append(
            MaterializedStage(
                kind=spec.kind,
                config_path=config_path,
                params=params,
                metrics_dir=metrics_dir,
                log_dir=log_dir,
            )
        )

    return MaterializedRun(
        run_id=run_id or run_dir.name,
        run_dir=run_dir,
        source_path=source_path,
        workflow_path=workflow_path,
        project_root=root,
        stages=stages,
    )


def cli_command(run: MaterializedRun, stage: StageKind | str = StageKind.GRAPH1) -> str:
    """Equivalent ``gulfstream.cli`` invocation for a materialized stage.

    Shown in the GUI so a user can hand the exact command to an engineer.
    """
    st = run.stage(stage)
    if st is None:
        raise ValueError(f"Run has no {stage} stage")
    return (
        f"uv run python -m gulfstream.cli --mode {st.kind} "
        f"--config {st.config_path} --source-config {run.source_path}"
    )
