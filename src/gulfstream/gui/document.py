"""The editing model: one open workflow, addressed by dotted config path.

The bundle format allows each stage its own full ``Config``, but a person does
not want to configure detection twice. The document therefore presents *one*
set of detection settings and mirrors it across stages, with two deliberate
exceptions:

* ``retrain.*`` belongs only to the Graph 2 stage;
* ``forecast.*`` lives on whichever stage runs last, so enabling refinement
  moves the forecast rather than running it twice.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from gulfstream.workflow.bundle import (
    DataSourceSpec,
    StageKind,
    StageSpec,
    Workflow,
    load_workflow,
    save_workflow,
)

#: Paths owned by a single stage rather than mirrored across all of them.
_GRAPH2_ONLY_PREFIX = "retrain."
_FINAL_STAGE_PREFIX = "forecast."


def _get_in(data: dict[str, Any], path: str) -> Any:
    node: Any = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _set_in(data: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    node = data
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


class WorkflowDocument(QObject):
    """Holds the open workflow and notifies the UI when anything changes."""

    changed = Signal()  # any edit
    dirtyChanged = Signal(bool)
    columnsChanged = Signal(list)  # data preview produced column names
    validationChanged = Signal(list)  # list[str] of user-facing problems
    pathChanged = Signal(str)

    def __init__(self, workflow: Workflow | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self._workflow = workflow or Workflow()
        self._path: Path | None = None
        self._dirty = False
        self._columns: list[str] = []
        self._loading = False

    # --------------------------------------------------------------- access

    @property
    def workflow(self) -> Workflow:
        return self._workflow

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def columns(self) -> list[str]:
        return list(self._columns)

    @property
    def dirty(self) -> bool:
        return self._dirty

    def display_name(self) -> str:
        name = self._workflow.meta.name or "Untitled workflow"
        return f"{name}*" if self._dirty else name

    # ---------------------------------------------------------------- stages

    def graph1(self) -> StageSpec:
        return self._workflow.stage(StageKind.GRAPH1)

    def graph2(self) -> StageSpec:
        return self._workflow.stage(StageKind.GRAPH2)

    def graph2_enabled(self) -> bool:
        return self.graph2().enabled

    def set_graph2_enabled(self, enabled: bool) -> None:
        """Turn refinement on or off, moving the forecast to the new last stage."""
        stage = self.graph2()
        if stage.enabled == enabled:
            return
        stage.enabled = enabled
        self._relocate_forecast()
        self._touch()

    def final_stage(self) -> StageSpec:
        return self._workflow.final_stage()

    def _relocate_forecast(self) -> None:
        """Keep exactly one stage carrying the forecast configuration."""
        final = self.final_stage()
        forecast = copy.deepcopy(final.config.get("forecast") or {})
        # Prefer any stage that actually has it enabled.
        for stage in self._workflow.stages:
            block = stage.config.get("forecast") or {}
            if block.get("enabled"):
                forecast = copy.deepcopy(block)
                break
        for stage in self._workflow.stages:
            if stage is final:
                stage.config["forecast"] = copy.deepcopy(forecast)
            else:
                disabled = copy.deepcopy(stage.config.get("forecast") or {})
                disabled["enabled"] = False
                stage.config["forecast"] = disabled

    # ----------------------------------------------------------- config i/o

    def _target_stages(self, path: str) -> list[StageSpec]:
        if path.startswith(_GRAPH2_ONLY_PREFIX):
            return [self.graph2()]
        if path.startswith(_FINAL_STAGE_PREFIX):
            return [self.final_stage()]
        return list(self._workflow.stages)

    def _source_stage(self, path: str) -> StageSpec:
        if path.startswith(_GRAPH2_ONLY_PREFIX):
            return self.graph2()
        if path.startswith(_FINAL_STAGE_PREFIX):
            return self.final_stage()
        return self.graph1()

    def get(self, path: str) -> Any:
        """Read a config value by dotted path."""
        return _get_in(self._source_stage(path).config, path)

    def set(self, path: str, value: Any) -> None:
        """Write a config value, mirroring it to every stage that owns it."""
        if self._loading:
            return
        changed = False
        for stage in self._target_stages(path):
            if _get_in(stage.config, path) != value:
                _set_in(stage.config, path, value)
                changed = True
        if path.startswith(_FINAL_STAGE_PREFIX):
            self._relocate_forecast()
        if changed:
            self._touch()

    # ----------------------------------------------------------- source i/o

    def source(self) -> DataSourceSpec:
        return self._workflow.source

    def source_type(self) -> str:
        return str(self._workflow.source.type)

    def get_source(self, key: str) -> Any:
        return self._workflow.source.to_source_yaml_dict().get(key)

    def set_source(self, key: str, value: Any) -> None:
        """Set one key of the data source; None removes it."""
        if self._loading:
            return
        raw = self._workflow.source.to_source_yaml_dict()
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
        if raw == self._workflow.source.to_source_yaml_dict():
            return
        self._workflow.source = DataSourceSpec.model_validate(raw)
        self._touch()

    def replace_source(self, raw: dict[str, Any]) -> None:
        """Swap the whole source block (used when the source type changes)."""
        self._workflow.source = DataSourceSpec.model_validate(raw)
        self._workflow.refresh_fingerprints()
        self._touch()

    def set_columns(self, columns: list[str]) -> None:
        """Record the columns a data preview found."""
        self._columns = list(columns)
        self.columnsChanged.emit(self.columns)

    # ------------------------------------------------------------ top level

    def set_meta(self, **values: Any) -> None:
        for key, value in values.items():
            if getattr(self._workflow.meta, key, None) != value:
                setattr(self._workflow.meta, key, value)
                self._touch()

    def set_top(self, key: str, value: Any) -> None:
        """Set a workflow-level field (seed, project_root, reproducible, outputs)."""
        if self._loading:
            return
        if "." in key:
            owner, attr = key.split(".", 1)
            target = getattr(self._workflow, owner)
            if getattr(target, attr, None) != value:
                setattr(target, attr, value)
                self._touch()
            return
        if getattr(self._workflow, key, None) != value:
            setattr(self._workflow, key, value)
            self._touch()

    def get_top(self, key: str) -> Any:
        if "." in key:
            owner, attr = key.split(".", 1)
            return getattr(getattr(self._workflow, owner), attr, None)
        return getattr(self._workflow, key, None)

    # ------------------------------------------------------------ lifecycle

    def begin_load(self) -> None:
        """Suppress change notifications while widgets are being populated."""
        self._loading = True

    def end_load(self) -> None:
        self._loading = False

    @property
    def loading(self) -> bool:
        return self._loading

    def _touch(self) -> None:
        if not self._dirty:
            self._dirty = True
            self.dirtyChanged.emit(True)
        self.changed.emit()
        self.validationChanged.emit(self.problems())

    def problems(self) -> list[str]:
        """User-facing validation messages, including data-drift warnings."""
        return self._workflow.validation_errors() + self._workflow.fingerprint_drift()

    def is_runnable(self) -> bool:
        return not self._workflow.validation_errors()

    # -------------------------------------------------------------- file i/o

    def load(self, path: str | Path) -> None:
        self._workflow = load_workflow(path)
        self._path = Path(path)
        self._columns = []
        self._mark_clean()
        self.pathChanged.emit(str(self._path))
        self.changed.emit()
        self.validationChanged.emit(self.problems())

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else self._path
        if target is None:
            raise ValueError("No file chosen for this workflow.")
        self._workflow.refresh_fingerprints()
        saved = save_workflow(self._workflow, target)
        self._path = saved
        self._mark_clean()
        self.pathChanged.emit(str(saved))
        return saved

    def reset(self, workflow: Workflow | None = None) -> None:
        """Replace the open document (New, or applying a preset)."""
        self._workflow = workflow or Workflow()
        self._path = None
        self._columns = []
        self._mark_clean()
        self.pathChanged.emit("")
        self.changed.emit()
        self.validationChanged.emit(self.problems())

    def _mark_clean(self) -> None:
        if self._dirty:
            self._dirty = False
            self.dirtyChanged.emit(False)
