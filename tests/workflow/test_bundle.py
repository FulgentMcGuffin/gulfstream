"""Workflow documents must survive a save/load cycle and stay runnable."""

from __future__ import annotations

import pytest
import yaml

from gulfstream.common.config import Config
from gulfstream.gui.presets import (
    apply_preset,
    apply_source_preset,
    export_to_cli_yaml,
    list_presets,
    list_source_presets,
)
from gulfstream.workflow.bundle import (
    DataSourceSpec,
    StageKind,
    Workflow,
    load_workflow,
    save_workflow,
)
from gulfstream.workflow.materialize import cli_command, materialize


def test_a_new_workflow_is_valid_and_runnable() -> None:
    workflow = Workflow()
    assert workflow.validation_errors() == []
    assert [s.kind for s in workflow.active_stages()] == [StageKind.GRAPH1]


def test_defaults_include_the_kernels_detection_needs() -> None:
    """A bare Config finds nothing; the workflow default must actually work."""
    algo = Workflow().stage(StageKind.GRAPH1).config["algo"]
    assert algo["feature_map_kernel_params"], "no feature-map kernel in the defaults"
    assert algo["ruptures_kernel_params"], "no search kernel in the defaults"


def test_round_trip_is_lossless(tmp_path) -> None:
    workflow = Workflow()
    workflow.meta.name = "Round trip"
    workflow.stage(StageKind.GRAPH2).enabled = True
    path = save_workflow(workflow, tmp_path / "w.gsflow.yaml")
    assert load_workflow(path).to_yaml_dict() == workflow.to_yaml_dict()


def test_stage_configs_are_validated_on_assignment() -> None:
    """Invalid settings are refused when written, not when the run starts."""
    from pydantic import ValidationError

    from gulfstream.workflow.bundle import StageSpec

    with pytest.raises(ValidationError):
        StageSpec(
            kind=StageKind.GRAPH1,
            config={"algo": {"detection_backend": ["classical"]}},  # no model chosen
        )


def test_a_newer_schema_version_is_refused(tmp_path) -> None:
    path = tmp_path / "future.gsflow.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="newer"):
        load_workflow(path)


def test_seed_is_broadcast_when_reproducible() -> None:
    workflow = Workflow(reproducible=True, seed=7)
    resolved = workflow.resolved_stage_config(workflow.stage(StageKind.GRAPH1))
    assert resolved["algo"]["random_state"] == [7]
    assert workflow.resolved_source()["seed"] == 7


def test_seed_is_left_alone_when_not_reproducible() -> None:
    workflow = Workflow(reproducible=False, seed=7)
    workflow.source = DataSourceSpec(type="synthetic")
    resolved = workflow.resolved_stage_config(workflow.stage(StageKind.GRAPH1))
    assert resolved["algo"]["random_state"] == []
    assert "seed" not in workflow.resolved_source()


def test_materialize_writes_cli_compatible_files(tmp_path) -> None:
    workflow = Workflow()
    workflow.stage(StageKind.GRAPH2).enabled = True
    run = materialize(workflow, tmp_path / "run")

    assert run.source_path.is_file()
    assert {s.kind for s in run.stages} == {StageKind.GRAPH1, StageKind.GRAPH2}
    for stage in run.stages:
        assert stage.config_path.is_file()
        # Each stage's output goes to its own folder so galleries never mix.
        assert stage.metrics_dir.is_dir()
        assert str(stage.kind) in str(stage.metrics_dir)
        Config.model_validate(
            yaml.safe_load(stage.config_path.read_text(encoding="utf-8"))
        )

    command = cli_command(run)
    assert "--mode graph1" in command and "--source-config" in command


def test_fingerprints_detect_changed_data(tmp_path) -> None:
    data = tmp_path / "series.csv"
    data.write_text("date,a\n2020-01-01,1\n", encoding="utf-8")
    workflow = Workflow(project_root=str(tmp_path))
    workflow.source = DataSourceSpec(type="csv", path=str(data))
    workflow.refresh_fingerprints()
    assert workflow.fingerprint_drift() == []

    data.write_text("date,a\n2020-01-01,2\n", encoding="utf-8")
    drift = workflow.fingerprint_drift()
    assert drift and "changed" in drift[0]


def test_fingerprints_report_a_missing_file(tmp_path) -> None:
    data = tmp_path / "series.csv"
    data.write_text("date,a\n2020-01-01,1\n", encoding="utf-8")
    workflow = Workflow(project_root=str(tmp_path))
    workflow.source = DataSourceSpec(type="csv", path=str(data))
    workflow.refresh_fingerprints()
    data.unlink()
    assert "missing" in workflow.fingerprint_drift()[0]


# ------------------------------------------------------- shipped templates


def test_every_shipped_config_loads_as_a_template() -> None:
    presets = list_presets()
    assert len(presets) > 20, "shipped configs were not found"
    for preset in presets:
        workflow = apply_preset(Workflow(), preset)
        assert (
            workflow.validation_errors() == []
        ), f"{preset.config_path}: broken template"


def test_every_shipped_source_loads_as_a_template() -> None:
    presets = list_source_presets()
    assert len(presets) > 5
    for preset in presets:
        workflow = apply_source_preset(Workflow(), preset)
        assert str(workflow.source.type)


def test_graph2_templates_enable_refinement() -> None:
    graph2 = [p for p in list_presets() if p.kind == StageKind.GRAPH2]
    assert graph2
    for preset in graph2:
        workflow = apply_preset(Workflow(), preset)
        assert workflow.stage(StageKind.GRAPH2).enabled, preset.config_path


def test_export_for_cli_produces_loadable_yaml(tmp_path) -> None:
    workflow = Workflow()
    workflow.stage(StageKind.GRAPH2).enabled = True
    written = export_to_cli_yaml(workflow, tmp_path)
    assert len(written) == 3
    for path in written:
        assert yaml.safe_load(path.read_text(encoding="utf-8"))


def test_broadcast_seed_seeds_the_kernel_feature_map(tmp_path) -> None:
    """A reproducible workflow seed is the RFF seed, not the global RNG."""
    from datetime import datetime, timedelta

    import numpy as np
    import polars as pl

    from gulfstream.features.kernel_map import feature_map_generator, map_data

    workflow = Workflow(reproducible=True, seed=11)
    run = materialize(workflow, tmp_path / "run")
    stage = run.stage(StageKind.GRAPH1)
    assert stage is not None
    written = yaml.safe_load(stage.config_path.read_text(encoding="utf-8"))
    assert written["algo"]["random_state"] == [11]
    written["algo"]["num_features"] = [4]
    written["algo"]["feature_map_kernel_params"] = [{"kernel": "rbf", "gamma": 0.5}]

    rng = np.random.default_rng(0)
    n = 24
    start = datetime(2020, 1, 1)
    frame = pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": rng.normal(size=n),
            "f1": rng.normal(size=n),
        }
    )
    kernel = {"kernel": "rbf", "gamma": 0.5}
    np.random.seed(1)
    first = next(feature_map_generator(frame, written)).dfs[0]
    np.random.seed(99)
    second = next(feature_map_generator(frame, written)).dfs[0]
    direct = map_data(
        frame, "rff", num_features=4, kernel_params=kernel, random_state=11
    ).df
    assert first.equals(second)
    assert first.equals(direct)
