"""The workflow document: one self-contained, replayable YAML file.

A workflow inlines its data-source settings (rather than pointing at a source
YAML) so the file can be moved, mailed, or archived and still replay. Stage
configs are plain dicts validated against :class:`~gulfstream.common.config.Config`
on both save and load, so a saved workflow is always loadable and the existing
pydantic validators fire while the user edits.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from gulfstream.common.config import Config
from gulfstream.common.options import SourceType

SCHEMA_VERSION = 1
WORKFLOW_SUFFIX = ".gsflow.yaml"

#: Source keys whose value is a filesystem path needing a fingerprint.
_PATH_KEYS = ("path", "file", "db_path")

#: Source types that accept a ``seed`` for reproducible generation.
_SEEDED_SOURCE_TYPES = (SourceType.SYNTHETIC, SourceType.FAKER, SourceType.PARQUET)


class StageKind(StrEnum):
    """Pipeline stage a workflow can run."""

    GRAPH1 = "graph1"
    GRAPH2 = "graph2"


def _now() -> str:
    return dt.datetime.now().replace(microsecond=0).isoformat()


def slugify(text: str, *, fallback: str = "workflow") -> str:
    """Filesystem-safe lowercase slug (used for run directory names)."""
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return slug or fallback


class FileFingerprint(BaseModel):
    """Identity of an external data file, recorded when the user selects it.

    Replay compares the current file against this and warns on drift rather than
    silently detecting regimes in different data.
    """

    model_config = ConfigDict(extra="forbid")

    path: str
    size: int | None = None
    mtime: float | None = None
    sha256_head: str | None = Field(
        default=None, description="sha256 of the first 1 MiB; cheap identity check."
    )
    recorded_at: str = Field(default_factory=_now)

    @classmethod
    def of(cls, path: str | Path) -> FileFingerprint:
        """Fingerprint ``path``; missing files yield a path-only record."""
        p = Path(path)
        if not p.is_file():
            return cls(path=str(path))
        stat = p.stat()
        digest = hashlib.sha256()
        with p.open("rb") as fh:
            digest.update(fh.read(1024 * 1024))
        return cls(
            path=str(path),
            size=stat.st_size,
            mtime=round(stat.st_mtime, 3),
            sha256_head=digest.hexdigest(),
        )

    def drift(self, root: Path | None = None) -> str | None:
        """Human-readable description of any change, or None when unchanged."""
        p = Path(self.path)
        if not p.is_absolute() and root is not None:
            p = root / p
        if not p.is_file():
            return f"{self.path} is missing"
        if self.sha256_head is None:
            return None
        current = FileFingerprint.of(p)
        if current.sha256_head != self.sha256_head:
            return f"{self.path} contents changed since the workflow was saved"
        if current.size != self.size:
            return f"{self.path} size changed ({self.size} -> {current.size} bytes)"
        return None


class WorkflowMeta(BaseModel):
    """Human-facing identity of a workflow."""

    model_config = ConfigDict(extra="allow")

    name: str = "Untitled workflow"
    description: str = ""
    author: str = ""
    created_at: str = Field(default_factory=_now)
    modified_at: str = Field(default_factory=_now)


def _default_source() -> DataSourceSpec:
    from gulfstream.workflow.defaults import default_source

    return DataSourceSpec.model_validate(default_source())


class DataSourceSpec(BaseModel):
    """Inlined body of a ``config/sources/*.yaml`` file.

    Extra keys pass straight through, so every option understood by
    :mod:`gulfstream.data.source_loader` is expressible without a model change.
    """

    model_config = ConfigDict(extra="allow")

    type: SourceType | str = SourceType.SYNTHETIC

    def to_source_yaml_dict(self) -> dict[str, Any]:
        """Plain dict in the shape ``load_features_from_source_yaml`` expects."""
        return self.model_dump(mode="json", exclude_none=False)

    def data_paths(self) -> list[str]:
        """Filesystem paths this source reads (for fingerprinting)."""
        raw = self.to_source_yaml_dict()
        return [str(raw[k]) for k in _PATH_KEYS if raw.get(k)]

    def accepts_seed(self) -> bool:
        return str(self.type) in {str(t) for t in _SEEDED_SOURCE_TYPES}


class StageSpec(BaseModel):
    """One pipeline stage and the full ``Config`` it runs under."""

    model_config = ConfigDict(extra="forbid")

    kind: StageKind = StageKind.GRAPH1
    enabled: bool = True
    config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("config", mode="after")
    @classmethod
    def validate_against_config_model(cls, v: dict[str, Any]) -> dict[str, Any]:
        # Round-trips through Config so defaults are materialized and the
        # existing validators (e.g. classical_requires_detector) apply here too.
        return Config.model_validate(copy.deepcopy(v)).to_params()

    def as_config(self) -> Config:
        """Typed ``Config`` for this stage."""
        return Config.model_validate(copy.deepcopy(self.config))


class OutputSpec(BaseModel):
    """Where run artifacts land and how many runs to keep."""

    model_config = ConfigDict(extra="allow")

    root: str = "outputs/runs"
    keep_runs: int = Field(default=50, ge=0, description="0 keeps every run.")


def _default_stages() -> list[StageSpec]:
    from gulfstream.workflow.defaults import (
        default_graph1_params,
        default_graph2_params,
    )

    return [
        StageSpec(kind=StageKind.GRAPH1, enabled=True, config=default_graph1_params()),
        StageSpec(kind=StageKind.GRAPH2, enabled=False, config=default_graph2_params()),
    ]


class Workflow(BaseModel):
    """A complete, replayable gulfstream workflow."""

    model_config = ConfigDict(extra="allow")

    schema_version: int = SCHEMA_VERSION
    meta: WorkflowMeta = Field(default_factory=WorkflowMeta)
    project_root: str | None = Field(
        default=None, description="Relative data paths resolve against this."
    )
    reproducible: bool = Field(
        default=True,
        description="Broadcast `seed` into algo.random_state and the source.",
    )
    seed: int = 42
    source: DataSourceSpec = Field(default_factory=_default_source)
    stages: list[StageSpec] = Field(default_factory=_default_stages)
    outputs: OutputSpec = Field(default_factory=OutputSpec)
    fingerprints: list[FileFingerprint] = Field(default_factory=list)

    # ---------------------------------------------------------------- stages

    def stage(self, kind: StageKind | str) -> StageSpec:
        """The stage of ``kind``, creating it from defaults when absent."""
        kind = StageKind(str(kind))
        for st in self.stages:
            if st.kind == kind:
                return st
        from gulfstream.workflow.defaults import (
            default_graph1_params,
            default_graph2_params,
        )

        seed_cfg = (
            default_graph2_params()
            if kind == StageKind.GRAPH2
            else default_graph1_params()
        )
        created = StageSpec(kind=kind, enabled=False, config=seed_cfg)
        self.stages.append(created)
        return created

    def active_stages(self) -> list[StageSpec]:
        """Enabled stages in execution order (graph1 always first)."""
        order = {StageKind.GRAPH1: 0, StageKind.GRAPH2: 1}
        active = [s for s in self.stages if s.enabled]
        return sorted(active, key=lambda s: order.get(s.kind, 99))

    def final_stage(self) -> StageSpec:
        """The stage whose results are the workflow's answer."""
        active = self.active_stages()
        if not active:
            raise ValueError("Workflow has no enabled stages; enable Graph 1.")
        return active[-1]

    # ----------------------------------------------------------- resolution

    def resolved_source(self) -> dict[str, Any]:
        """Source dict with the reproducibility seed applied."""
        raw = self.source.to_source_yaml_dict()
        if self.reproducible and self.source.accepts_seed():
            raw["seed"] = self.seed
        return raw

    def resolved_stage_config(
        self,
        stage: StageSpec,
        *,
        metrics_dir: str | Path | None = None,
        log_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Stage config with seed and run-directory overrides applied."""
        params = copy.deepcopy(stage.config)
        if self.reproducible and not params.get("algo", {}).get("random_state"):
            params.setdefault("algo", {})["random_state"] = [self.seed]
        if metrics_dir is not None:
            params.setdefault("metrics", {})["dir"] = str(metrics_dir)
        if log_dir is not None:
            params.setdefault("log", {})["dir"] = str(log_dir)
        return Config.model_validate(params).to_params()

    def root_path(self) -> Path:
        return Path(self.project_root) if self.project_root else Path.cwd()

    # ----------------------------------------------------------- validation

    def validation_errors(self) -> list[str]:
        """Everything wrong with this workflow, in user-facing language."""
        errors: list[str] = []
        if not self.active_stages():
            errors.append("No stage is enabled — turn on Graph 1 detection.")
        elif self.stages and not self.stage(StageKind.GRAPH1).enabled:
            errors.append("Graph 1 must be enabled; later stages build on its result.")
        for st in self.stages:
            if not st.enabled:
                continue
            try:
                st.as_config()
            except Exception as exc:  # pydantic ValidationError and friends
                errors.append(f"{st.kind} configuration: {exc}")
            if st.kind == StageKind.GRAPH2 and st.config.get("retrain") is None:
                errors.append(
                    "Graph 2 needs a 'retrain' section (refinement settings)."
                )
        if not str(self.source.type).strip():
            errors.append("Choose a data source type.")
        return errors

    def fingerprint_drift(self) -> list[str]:
        """Warnings about external data files that changed since save."""
        root = self.root_path()
        return [w for fp in self.fingerprints if (w := fp.drift(root))]

    def refresh_fingerprints(self) -> None:
        """Re-record fingerprints for every external file the source reads."""
        root = self.root_path()
        prints: list[FileFingerprint] = []
        for raw in self.source.data_paths():
            p = Path(raw)
            prints.append(FileFingerprint.of(p if p.is_absolute() else root / p))
            prints[-1].path = raw
        self.fingerprints = prints

    # --------------------------------------------------------- serialization

    def to_yaml_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=False)

    def touch(self) -> None:
        self.meta.modified_at = _now()


def _migrate(raw: dict[str, Any]) -> dict[str, Any]:
    """Upgrade older documents in place. No older versions exist yet."""
    version = int(raw.get("schema_version", SCHEMA_VERSION))
    if version > SCHEMA_VERSION:
        raise ValueError(
            f"Workflow schema_version {version} is newer than this gulfstream "
            f"build supports ({SCHEMA_VERSION}). Upgrade gulfstream to open it."
        )
    return raw


def load_workflow(path: str | Path) -> Workflow:
    """Read and validate a ``.gsflow.yaml`` document."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Workflow file must contain a mapping: {path}")
    return Workflow.model_validate(_migrate(raw))


def save_workflow(workflow: Workflow, path: str | Path) -> Path:
    """Validate, stamp, and write a workflow. Returns the written path."""
    workflow.touch()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(workflow.to_yaml_dict(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return target
