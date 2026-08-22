"""Run records: what ran, on what data, with what result.

Every run writes a ``run.json`` holding the resolved workflow plus provenance.
That file is the unit the GUI's history list and the Replay action work from —
it answers "which configuration produced this chart?" months later.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from gulfstream.workflow.materialize import RECORD_FILENAME

#: Libraries whose version can change detection results; recorded per run.
_TRACKED_PACKAGES = (
    "gulfstream",
    "polars",
    "numpy",
    "scikit-learn",
    "ruptures",
    "statsmodels",
    "torch",
    "xgboost",
    "hmmlearn",
)


def _package_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git_sha(root: Path) -> str | None:
    if shutil.which("git") is None:
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    sha = out.stdout.strip()
    return sha or None


def collect_provenance(project_root: Path | None = None) -> dict[str, Any]:
    """Environment identity for a run — what would have to match to reproduce it."""
    root = project_root or Path.cwd()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_sha": _git_sha(root),
        "packages": {
            name: v for name in _TRACKED_PACKAGES if (v := _package_version(name))
        },
    }


class StageSummary(BaseModel):
    """Result of one stage, flattened for display and comparison."""

    model_config = ConfigDict(extra="allow")

    kind: str
    n_breakpoints: int = 0
    breakpoints: list[int] = Field(default_factory=list)
    breakpoint_dates: list[str] = Field(default_factory=list)
    invalid_breakpoints: list[int] = Field(default_factory=list)
    low_confidence_breakpoints: list[int] = Field(default_factory=list)
    breakpoint_ci: dict[str, list[int]] = Field(default_factory=dict)
    persistence: dict[str, float] = Field(default_factory=dict)
    panel_support: dict[str, float] = Field(default_factory=dict)
    stability_score: float | None = None
    has_forecast: bool = False
    has_regime_zscores: bool = False
    bkpt_selection_info: dict[str, Any] | None = None
    elapsed_s: float = 0.0
    metrics_dir: str | None = None
    gallery_dir: str | None = None
    images: list[str] = Field(default_factory=list)
    excel_files: list[str] = Field(default_factory=list)
    event_files: list[str] = Field(default_factory=list)


class DataSummary(BaseModel):
    """Shape and identity of the loaded feature matrix."""

    model_config = ConfigDict(extra="allow")

    rows: int = 0
    n_features: int = 0
    columns: list[str] = Field(default_factory=list)
    date_min: str | None = None
    date_max: str | None = None
    source_type: str = ""
    drift_warnings: list[str] = Field(default_factory=list)
    #: Downsampled series for the charted columns, so results render without
    #: reloading the source — a replayed run stays viewable even offline.
    series: dict[str, Any] = Field(default_factory=dict)


class RunRecord(BaseModel):
    """Complete, self-describing record of one workflow run."""

    model_config = ConfigDict(extra="allow")

    run_id: str
    run_dir: str
    status: str = "running"
    action: str = "detect"
    started_at: str = Field(default_factory=lambda: dt.datetime.now().isoformat())
    finished_at: str | None = None
    elapsed_s: float = 0.0
    workflow_name: str = ""
    workflow: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    data: DataSummary = Field(default_factory=DataSummary)
    stages: list[StageSummary] = Field(default_factory=list)
    error: str | None = None

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else Path(self.run_dir) / RECORD_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @property
    def final_stage(self) -> StageSummary | None:
        return self.stages[-1] if self.stages else None


def load_run_record(path: str | Path) -> RunRecord:
    """Read a ``run.json`` (or a run directory containing one)."""
    p = Path(path)
    if p.is_dir():
        p = p / RECORD_FILENAME
    return RunRecord.model_validate(json.loads(p.read_text(encoding="utf-8")))


def list_runs(runs_root: str | Path, *, limit: int | None = None) -> list[RunRecord]:
    """Run records under ``runs_root``, newest first. Unreadable runs are skipped."""
    root = Path(runs_root)
    if not root.is_dir():
        return []
    records: list[RunRecord] = []
    for record_path in sorted(root.glob(f"*/{RECORD_FILENAME}"), reverse=True):
        try:
            records.append(load_run_record(record_path))
        except Exception:
            continue
        if limit is not None and len(records) >= limit:
            break
    return records


def prune_runs(runs_root: str | Path, keep: int) -> list[Path]:
    """Delete all but the ``keep`` newest run directories. ``keep=0`` keeps all."""
    root = Path(runs_root)
    if keep <= 0 or not root.is_dir():
        return []
    run_dirs = sorted((p for p in root.iterdir() if p.is_dir()), reverse=True)
    removed: list[Path] = []
    for stale in run_dirs[keep:]:
        shutil.rmtree(stale, ignore_errors=True)
        removed.append(stale)
    return removed


def find_gallery_dir(metrics_dir: str | Path) -> Path | None:
    """Newest ``bkpt_tests_*`` directory the pipeline created under ``metrics_dir``.

    The runner points ``metrics.dir`` at a fresh per-stage directory, so this is
    unambiguous rather than a guess across historical output.
    """
    root = Path(metrics_dir)
    if not root.is_dir():
        return None
    candidates = sorted(
        (p for p in root.glob("bkpt_tests_*") if p.is_dir()),
        key=lambda p: p.name,
        reverse=True,
    )
    return candidates[0] if candidates else None


def collect_artifacts(metrics_dir: str | Path) -> dict[str, list[str]]:
    """Images, workbooks, and event streams written under ``metrics_dir``."""
    root = Path(metrics_dir)
    if not root.is_dir():
        return {"images": [], "excel_files": [], "event_files": []}
    return {
        "images": sorted(str(p) for p in root.rglob("*.png")),
        "excel_files": sorted(str(p) for p in root.rglob("*.xlsx")),
        "event_files": sorted(str(p) for p in root.rglob("*.ndjson")),
    }
