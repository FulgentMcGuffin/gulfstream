"""Headless execution of a workflow document.

This is the *only* place pipelines are executed on behalf of a workflow. The
GUI launches this module as a subprocess, so a native crash in torch/numba
cannot take the app down, Cancel is a real kill, and — most importantly — the
same entry point replays a saved workflow from a terminal with no GUI involved.

CLI::

    gulfstream-replay my_analysis.gsflow.yaml
    gulfstream-replay my_analysis.gsflow.yaml --ndjson    # host/protocol mode
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import polars as pl

from gulfstream import api
from gulfstream.common import frames
from gulfstream.common.config import resolve_auto_features
from gulfstream.common.results import SegmentResults
from gulfstream.workflow import protocol as proto
from gulfstream.workflow.bundle import StageKind, Workflow, load_workflow
from gulfstream.workflow.history import (
    DataSummary,
    RunRecord,
    StageSummary,
    collect_artifacts,
    collect_provenance,
    find_gallery_dir,
    prune_runs,
)
from gulfstream.workflow.materialize import (
    MaterializedRun,
    MaterializedStage,
    materialize,
    new_run_id,
)

logger = logging.getLogger(__name__)

ACTIONS = ("detect", "preview", "validate")


class RunCancelled(RuntimeError):
    """Raised when the host asks for an in-flight run to stop."""


@dataclass
class RunOutcome:
    """What a run produced, for programmatic callers and tests."""

    record: RunRecord
    run: MaterializedRun | None = None
    results: dict[str, SegmentResults] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.results is None:
            self.results = {}

    @property
    def ok(self) -> bool:
        return self.record.status == "ok"

    @property
    def final_breakpoints(self) -> list[int]:
        final = self.record.final_stage
        return list(final.breakpoints) if final else []


# --------------------------------------------------------------------------- io


class _TextRenderer:
    """Emitter stand-in that prints protocol messages as readable lines."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def emit(self, message: Any) -> None:
        kind = str(getattr(message, "t", ""))
        if kind == proto.MessageType.LOG:
            text = f"{message.level:<8}{message.message}"
        elif kind == proto.MessageType.STAGE_START:
            text = f"\n=== {message.stage} ==="
        elif kind == proto.MessageType.STAGE_DONE:
            text = f"--- {message.stage}: {message.summary.get('n_breakpoints', 0)} breakpoints"
        elif kind == proto.MessageType.ERROR:
            text = f"ERROR   {message.message}\n{message.detail}".rstrip()
        elif kind == proto.MessageType.FINISHED:
            text = f"\nFinished: {message.status} in {message.elapsed_s:.1f}s"
        elif kind == proto.MessageType.RESULT:
            text = f"Run directory: {message.run_dir}"
        elif kind == proto.MessageType.PREVIEW:
            p = message.payload
            text = (
                f"Loaded {p.get('rows', 0)} rows x {p.get('n_features', 0)} features "
                f"({p.get('date_min')} .. {p.get('date_max')})"
            )
        else:
            return
        self._stream.write(text + "\n")
        self._stream.flush()

    def log(
        self, message: str, *, level: str = "INFO", logger: str = "gulfstream"
    ) -> None:
        self.emit(proto.Log(level=level, logger=logger, message=message))


class _StdinPromptBridge:
    """Answers interactive Graph 2 questions over the protocol.

    Emits a ``prompt`` message and blocks until the host replies with a matching
    ``answer`` on stdin. Any ``cancel`` received while waiting aborts the run.
    """

    def __init__(self, emitter: Any, stdin: Any) -> None:
        self._emitter = emitter
        self._stdin = stdin
        self._counter = 0

    def _ask(self, kind: proto.PromptKind, payload: dict[str, Any]) -> Any:
        self._counter += 1
        prompt_id = f"p{self._counter}"
        self._emitter.emit(proto.Prompt(id=prompt_id, kind=kind, payload=payload))
        while True:
            line = self._stdin.readline()
            if not line:
                raise RunCancelled(
                    "Host closed the connection while awaiting an answer."
                )
            message = proto.parse_host_message(line)
            if isinstance(message, proto.Cancel):
                raise RunCancelled("Cancelled by host.")
            if isinstance(message, proto.Answer) and message.id == prompt_id:
                return message.value

    def ask_regime(self, *, bkpts: list[int], suggested: int) -> str:
        value = self._ask(
            proto.PromptKind.REGIME,
            {
                "n_regimes": len(bkpts),
                "breakpoints": list(bkpts),
                "suggested": suggested,
            },
        )
        return "q" if value is None else str(value)

    def ask_features(
        self,
        *,
        regime: int,
        feature_columns: list[str],
        suggested: list[str],
    ) -> list[str]:
        value = self._ask(
            proto.PromptKind.FEATURES,
            {
                "regime": regime,
                "feature_columns": feature_columns,
                "suggested": suggested,
            },
        )
        return list(value) if value else list(suggested)


@contextlib.contextmanager
def _stream_logs(emitter: Any, level: str = "INFO") -> Iterator[None]:
    """Route pipeline logging through the emitter for the duration of a run."""
    handler = proto.EmitterLogHandler(
        emitter, getattr(logging, level.upper(), logging.INFO)
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    previous_level = root.level
    root.setLevel(min(root.level or logging.INFO, handler.level))
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        root.setLevel(previous_level)


@contextlib.contextmanager
def _protect_stdout(active: bool) -> Iterator[None]:
    """Keep library ``print`` calls off the protocol stream.

    Graph 2's console prompts and some third-party libraries write to stdout.
    In protocol mode stdout carries NDJSON, so anything else goes to stderr.
    """
    if not active:
        yield
        return
    original = sys.stdout
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        sys.stdout = original


# ------------------------------------------------------------------- summaries


def _breakpoint_dates(bkpts: list[int], dates: list[str]) -> list[str]:
    return [dates[b] for b in bkpts if 0 <= b < len(dates)]


def summarize_stage(
    kind: StageKind | str,
    res: SegmentResults | None,
    *,
    dates: list[str],
    metrics_dir: Path | None = None,
    elapsed_s: float = 0.0,
) -> StageSummary:
    """Flatten a :class:`SegmentResults` plus its artifacts into a record entry."""
    summary = StageSummary(kind=str(kind), elapsed_s=round(elapsed_s, 3))
    if res is not None:
        bkpts = [int(b) for b in (res.bkpts or [])]
        summary.breakpoints = bkpts
        summary.n_breakpoints = len(bkpts)
        summary.breakpoint_dates = _breakpoint_dates(bkpts, dates)
        summary.invalid_breakpoints = [int(b) for b in (res.invalid_bkpts or [])]
        summary.low_confidence_breakpoints = [
            int(b) for b in (res.low_confidence_bkpts or [])
        ]
        summary.breakpoint_ci = {
            str(k): [int(v[0]), int(v[1])] for k, v in (res.bkpt_ci or {}).items()
        }
        summary.persistence = {
            str(k): float(v) for k, v in (res.persistence or {}).items()
        }
        summary.panel_support = {
            str(k): float(v) for k, v in (res.panel_support or {}).items()
        }
        summary.stability_score = (
            float(res.stability_score) if res.stability_score is not None else None
        )
        summary.has_forecast = res.forecast is not None
        summary.has_regime_zscores = res.regime_zscores is not None
        summary.bkpt_selection_info = res.bkpt_selection_info
    if metrics_dir is not None:
        summary.metrics_dir = str(metrics_dir)
        gallery = find_gallery_dir(metrics_dir)
        summary.gallery_dir = str(gallery) if gallery else None
        artifacts = collect_artifacts(metrics_dir)
        summary.images = artifacts["images"]
        summary.excel_files = artifacts["excel_files"]
        summary.event_files = artifacts["event_files"]
    return summary


#: Columns kept in the run record's chart series (keeps run.json small).
_MAX_CHART_COLUMNS = 6


def _data_summary(
    df: pl.DataFrame,
    source_type: str,
    drift: list[str],
    *,
    chart_columns: list[str] | None = None,
) -> DataSummary:
    dates = frames.date_strs(df) if frames.DATE_COL in df.columns else []
    columns = frames.feature_columns(df)
    wanted = [c for c in (chart_columns or columns) if c in columns][
        :_MAX_CHART_COLUMNS
    ]
    series = (
        api.describe_features(frames.select_features(df, wanted), head=0)
        if wanted
        else {}
    )
    return DataSummary(
        rows=df.height,
        n_features=len(columns),
        columns=columns,
        date_min=dates[0] if dates else None,
        date_max=dates[-1] if dates else None,
        source_type=source_type,
        drift_warnings=drift,
        series=series,
    )


# ----------------------------------------------------------------- execution


def _execute_stages(
    run: MaterializedRun,
    df: pl.DataFrame,
    dates: list[str],
    emitter: Any,
    should_cancel: Callable[[], bool],
) -> tuple[list[StageSummary], dict[str, SegmentResults]]:
    summaries: list[StageSummary] = []
    results: dict[str, SegmentResults] = {}
    previous: SegmentResults | None = None

    feature_columns = frames.feature_columns(df)
    for index, stage in enumerate(run.stages):
        if should_cancel():
            raise RunCancelled("Cancelled before stage %s." % stage.kind)
        # Turn the "__auto__" sentinel into real columns, as the CLI does.
        resolve_auto_features(stage.params, feature_columns)
        emitter.emit(proto.StageStart(stage=str(stage.kind)))
        emitter.emit(
            proto.Progress(
                stage=str(stage.kind),
                pct=index / max(1, len(run.stages)),
                note=f"Running {stage.kind}",
            )
        )
        started = time.perf_counter()
        res = _run_stage(stage, df, previous)
        elapsed = time.perf_counter() - started

        if res is None:
            emitter.emit(
                proto.Log(
                    level="WARNING",
                    logger="gulfstream.workflow",
                    message=f"{stage.kind} produced no segmentation result.",
                )
            )
        else:
            results[str(stage.kind)] = res
            previous = res

        summary = summarize_stage(
            stage.kind,
            res,
            dates=dates,
            metrics_dir=stage.metrics_dir,
            elapsed_s=elapsed,
        )
        summaries.append(summary)
        emitter.emit(
            proto.StageDone(
                stage=str(stage.kind), summary=summary.model_dump(mode="json")
            )
        )
    return summaries, results


def _run_stage(
    stage: MaterializedStage,
    df: pl.DataFrame,
    previous: SegmentResults | None,
) -> SegmentResults | None:
    """Dispatch one stage through the public API."""
    if stage.kind == StageKind.GRAPH2:
        return api.refine_regimes(df, stage.params, seed=previous)
    return api.detect_regimes(df, stage.params)


def run_workflow(
    workflow: Workflow,
    *,
    runs_root: str | Path | None = None,
    run_dir: str | Path | None = None,
    action: str = "detect",
    emitter: Any | None = None,
    interactive_bridge: Any | None = None,
    should_cancel: Callable[[], bool] | None = None,
    protect_stdout: bool = False,
) -> RunOutcome:
    """Execute (or preview/validate) a workflow and write its run record.

    Args:
        workflow: The document to run.
        runs_root: Parent directory for run folders; defaults to the workflow's
            ``outputs.root`` resolved against ``project_root``.
        run_dir: Explicit run directory, overriding ``runs_root``.
        action: ``detect`` runs the pipeline stages, ``preview`` only loads and
            describes the data, ``validate`` only checks configuration.
        emitter: Protocol emitter; defaults to plain-text on stdout.
        interactive_bridge: Prompt provider for interactive Graph 2.
        should_cancel: Polled between stages; returning True aborts the run.
        protect_stdout: Redirect library ``print`` output to stderr.
    """
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}, got {action!r}")
    emitter = emitter if emitter is not None else _TextRenderer(sys.stdout)
    should_cancel = should_cancel or (lambda: False)
    started = time.perf_counter()

    root = workflow.root_path()
    if run_dir is None:
        base = Path(runs_root) if runs_root else root / workflow.outputs.root
        run_dir = base / new_run_id(workflow)
    run_dir = Path(run_dir)

    record = RunRecord(
        run_id=run_dir.name,
        run_dir=str(run_dir),
        action=action,
        workflow_name=workflow.meta.name,
        workflow=workflow.to_yaml_dict(),
        provenance=collect_provenance(root),
    )

    errors = workflow.validation_errors()
    if errors:
        record.status = "invalid"
        record.error = "; ".join(errors)
        for message in errors:
            emitter.emit(proto.Error(message=message))
        emitter.emit(proto.Finished(status="invalid", elapsed_s=0.0))
        return RunOutcome(record=record)

    if action == "validate":
        record.status = "ok"
        record.finished_at = _now_iso()
        emitter.emit(
            proto.Finished(status="ok", elapsed_s=time.perf_counter() - started)
        )
        return RunOutcome(record=record)

    materialized = materialize(workflow, run_dir)
    emitter.emit(
        proto.Started(
            run_id=materialized.run_id,
            run_dir=str(run_dir),
            action=action,
            stages=[str(s.kind) for s in materialized.stages],
        )
    )

    drift = workflow.fingerprint_drift()
    for warning in drift:
        emitter.emit(
            proto.Log(level="WARNING", logger="gulfstream.workflow", message=warning)
        )

    log_level = str(workflow.final_stage().config.get("log", {}).get("level", "INFO"))
    outcome = RunOutcome(record=record, run=materialized)

    from gulfstream.pipelines.graph2 import interactive as g2_interactive

    previous_provider = (
        g2_interactive.set_prompt_provider(interactive_bridge)
        if interactive_bridge is not None
        else None
    )
    try:
        with _protect_stdout(protect_stdout), _stream_logs(emitter, log_level):
            df, source_type = _load(materialized, emitter)
            dates = frames.date_strs(df) if frames.DATE_COL in df.columns else []
            chart_columns = _chart_columns(workflow, frames.feature_columns(df))
            record.data = _data_summary(
                df, source_type, drift, chart_columns=chart_columns
            )

            if action == "preview":
                emitter.emit(
                    proto.Preview(
                        payload={
                            "source_type": source_type,
                            **api.describe_features(df),
                        }
                    )
                )
                record.status = "ok"
            else:
                record.stages, outcome.results = _execute_stages(
                    materialized, df, dates, emitter, should_cancel
                )
                record.status = "ok"
    except RunCancelled as exc:
        record.status = "cancelled"
        record.error = str(exc)
        emitter.emit(proto.Error(message=str(exc)))
    except Exception as exc:
        import traceback

        record.status = "error"
        record.error = f"{type(exc).__name__}: {exc}"
        emitter.emit(proto.Error(message=record.error, detail=traceback.format_exc()))
    finally:
        if interactive_bridge is not None:
            g2_interactive.set_prompt_provider(previous_provider)

    record.elapsed_s = round(time.perf_counter() - started, 3)
    record.finished_at = _now_iso()
    record.save()
    emitter.emit(
        proto.Result(run_dir=str(run_dir), record=record.model_dump(mode="json"))
    )
    emitter.emit(proto.Finished(status=record.status, elapsed_s=record.elapsed_s))

    if workflow.outputs.keep_runs:
        prune_runs(run_dir.parent, workflow.outputs.keep_runs)
    return outcome


def _chart_columns(workflow: Workflow, available: list[str]) -> list[str]:
    """Columns the user asked to chart, falling back to the first few."""
    requested = workflow.final_stage().config.get("metrics", {}).get("features_to_plot")
    if isinstance(requested, str):
        requested = [requested]
    picked = [c for c in (requested or []) if c in available and c != "__auto__"]
    return picked or available[:3]


def _load(run: MaterializedRun, emitter: Any) -> tuple[pl.DataFrame, str]:
    emitter.emit(proto.Progress(stage="data", pct=0.0, note="Loading data"))
    df, source_type = _load_features_pair(run)
    emitter.emit(
        proto.Log(
            level="INFO",
            logger="gulfstream.workflow",
            message=(
                f"Loaded {df.height} rows x {frames.n_features(df)} features "
                f"from {source_type}."
            ),
        )
    )
    return df, source_type


def _load_features_pair(run: MaterializedRun) -> tuple[pl.DataFrame, str]:
    from gulfstream.pipelines.hamilton.driver import load_features

    return load_features(run.source_path, project_root=run.project_root)


def _now_iso() -> str:
    import datetime as dt

    return dt.datetime.now().isoformat()


# ----------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gulfstream-replay",
        description="Run or replay a gulfstream workflow document (.gsflow.yaml)",
    )
    p.add_argument("workflow", type=Path, help="Path to a .gsflow.yaml document")
    p.add_argument(
        "--action",
        choices=ACTIONS,
        default="detect",
        help="detect runs the pipeline; preview only loads data; validate only checks config",
    )
    p.add_argument(
        "--runs-root", type=Path, default=None, help="Parent directory for runs"
    )
    p.add_argument(
        "--run-dir", type=Path, default=None, help="Exact run directory to use"
    )
    p.add_argument(
        "--ndjson",
        action="store_true",
        help="Emit the machine protocol on stdout (used by the desktop GUI)",
    )
    p.add_argument(
        "--interactive-host",
        action="store_true",
        help="Answer interactive Graph 2 prompts over the protocol instead of stdin",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workflow = load_workflow(args.workflow)

    if args.ndjson:
        stdout = sys.stdout
        emitter: Any = proto.Emitter(stdout)
        bridge = (
            _StdinPromptBridge(emitter, sys.stdin) if args.interactive_host else None
        )
    else:
        logging.basicConfig(level=logging.INFO, stream=sys.stderr)
        emitter = _TextRenderer(sys.stdout)
        bridge = None

    outcome = run_workflow(
        workflow,
        runs_root=args.runs_root,
        run_dir=args.run_dir,
        action=args.action,
        emitter=emitter,
        interactive_bridge=bridge,
        protect_stdout=args.ndjson,
    )
    return 0 if outcome.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
