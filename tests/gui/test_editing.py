"""The editor must reach every setting, and what it writes must be runnable.

These tests drive the real widgets, not a mock: they set values the way a click
would, then assert the resulting workflow document validates and round-trips.
"""

from __future__ import annotations

import pytest

from gulfstream.common.config import Config
from gulfstream.gui.spec import ALL_SPECS, Tier
from gulfstream.gui.widgets.sweep import SweepEditor
from gulfstream.workflow.bundle import StageKind, load_workflow, save_workflow


def test_all_fields_are_bound_to_a_page(window) -> None:
    bound = {path for page in window.pages for path in page.rows}
    expected = {s.path for s in ALL_SPECS}
    assert bound == expected, f"Unbound: {sorted(expected - bound)}"


def test_every_row_loads_its_current_value(window) -> None:
    """refresh() must populate widgets without raising on any field kind."""
    for page in window.pages:
        page.refresh()
    detection = window.detection_page
    assert detection.rows["algo.dimred"].value() == ["pca"]
    assert detection.rows["algo.search_method"].value() == ["dynp"]
    assert detection.rows["test.significance_level"].value() == [0.05]


def test_editing_a_field_updates_the_document(window) -> None:
    row = window.detection_page.rows["algo.min_regime_length"]
    row.setValue([45])
    window.detection_page._on_row_changed("algo.min_regime_length")
    assert window.document.get("algo.min_regime_length") == [45]
    # Mirrored onto every stage so refinement inherits detection settings.
    assert window.document.graph2().config["algo"]["min_regime_length"] == [45]


def test_sweep_editor_produces_a_list_and_counts_combinations(window) -> None:
    page = window.detection_page
    depth = page.rows["algo.depth"].editor
    assert isinstance(depth, SweepEditor)
    depth.setValue([1, 2, 3])
    page._on_row_changed("algo.depth")
    assert window.document.get("algo.depth") == [1, 2, 3]
    assert depth.count() == 3


def test_classical_backend_reveals_its_model_picker(window) -> None:
    page = window.detection_page
    model_row = page.rows["algo.regime_detection_algorithm"]
    page.rows["algo.detection_backend"].setValue(["classical"])
    page._on_row_changed("algo.detection_backend")
    assert not model_row.isHidden(), "Classical model picker stayed hidden"

    page.rows["algo.detection_backend"].setValue(["kernel_ruptures"])
    page._on_row_changed("algo.detection_backend")
    assert model_row.isHidden()


def test_classical_without_a_model_is_reported_as_a_problem(window) -> None:
    page = window.detection_page
    page.rows["algo.detection_backend"].setValue(["classical"])
    page._on_row_changed("algo.detection_backend")
    problems = window.document.problems()
    assert any("classical" in p.lower() for p in problems), problems


def test_simple_mode_hides_expert_fields(window) -> None:
    page = window.detection_page
    page.apply_tier(Tier.SIMPLE)
    assert page.rows["algo.num_features"].isHidden()
    assert not page.rows["algo.dimred"].isHidden()
    page.apply_tier(Tier.EXPERT)
    assert not page.rows["algo.num_features"].isHidden()


def test_refinement_toggle_enables_the_graph2_stage(window) -> None:
    page = window.refinement_page
    page._enable.setChecked(True)
    assert window.document.graph2_enabled()
    assert [s.kind for s in window.document.workflow.active_stages()] == [
        StageKind.GRAPH1,
        StageKind.GRAPH2,
    ]
    page._enable.setChecked(False)
    assert not window.document.graph2_enabled()


def test_forecast_follows_the_final_stage(window) -> None:
    """Enabling refinement must move the forecast, not duplicate it."""
    document = window.document
    document.set("forecast.enabled", True)
    assert document.graph1().config["forecast"]["enabled"] is True

    document.set_graph2_enabled(True)
    assert document.graph2().config["forecast"]["enabled"] is True
    assert document.graph1().config["forecast"]["enabled"] is False

    document.set_graph2_enabled(False)
    assert document.graph1().config["forecast"]["enabled"] is True


def test_source_type_change_rebuilds_the_form(window) -> None:
    page = window.data_page
    page._type.setCurrentIndex(page._type.findData("csv"))
    assert "path" in page._source_rows
    assert "date_column" in page._source_rows
    assert window.document.source_type() == "csv"
    # Settings that only made sense for the old type are dropped.
    assert "case" not in page._source_rows


def test_source_edits_reach_the_workflow(window) -> None:
    page = window.data_page
    page._type.setCurrentIndex(page._type.findData("csv"))
    page._source_rows["path"].setValue("data/example.csv")
    page._on_source_row_changed("path")
    assert window.document.get_source("path") == "data/example.csv"


def test_preview_populates_the_column_pickers(window) -> None:
    payload = {
        "rows": 500,
        "n_features": 3,
        "date_min": "2020-01-01",
        "date_max": "2021-12-31",
        "column_names": ["alpha", "beta", "gamma"],
        "columns": [
            {
                "name": "alpha",
                "dtype": "f64",
                "nulls": 0,
                "min": 1.0,
                "mean": 2.0,
                "max": 3.0,
            },
            {"name": "beta", "dtype": "f64", "nulls": 0},
            {"name": "gamma", "dtype": "f64", "nulls": 2},
        ],
    }
    window.data_page.set_preview(payload)
    window.document.set_columns(payload["column_names"])

    editor = window.features_page.rows["metrics.features_to_plot"].editor
    editor.setValue(["alpha", "gamma"])
    assert editor.value() == ["alpha", "gamma"]


@pytest.mark.parametrize(
    "path,value",
    [
        ("robustness.enabled", True),
        ("stability.enabled", True),
        ("uncertainty.enabled", True),
        ("streaming.enabled", True),
        ("panel.enabled", True),
        ("zscore.enabled", True),
        ("bkpt_selection.enabled", True),
        ("events.enabled", True),
        ("export.excel.enabled", True),
    ],
)
def test_optional_stages_toggle_and_stay_valid(window, path: str, value: bool) -> None:
    window.document.set(path, value)
    assert window.document.get(path) is value
    Config.model_validate(window.document.graph1().config)


def test_edited_workflow_saves_and_reloads_identically(window, tmp_path) -> None:
    document = window.document
    document.set("algo.depth", [1, 3])
    document.set("test.significance_level", [0.01])
    document.set_graph2_enabled(True)
    document.set("retrain.max_iter", 4)
    document.set("forecast.enabled", True)
    document.set_meta(name="Round trip")

    path = save_workflow(document.workflow, tmp_path / "rt.gsflow.yaml")
    reloaded = load_workflow(path)

    assert reloaded.meta.name == "Round trip"
    assert reloaded.stage(StageKind.GRAPH1).config["algo"]["depth"] == [1, 3]
    assert reloaded.stage(StageKind.GRAPH2).enabled
    assert reloaded.stage(StageKind.GRAPH2).config["retrain"]["max_iter"] == 4
    assert reloaded.final_stage().config["forecast"]["enabled"] is True
    assert reloaded.validation_errors() == []


def test_kernel_and_hyperparam_blocks_round_trip(window) -> None:
    page = window.detection_page
    kernel = page.rows["algo.feature_map_kernel_params"].editor
    kernel.setValue([{"kernel": "laplacian", "gamma_method": "median"}])
    assert kernel.value() == [{"kernel": "laplacian", "gamma_method": "median"}]

    lag = page.rows["test.lag"].editor
    lag.setValue([{"method": "user_specified", "lag": 7}])
    assert lag.value() == [{"method": "user_specified", "lag": 7}]


def test_run_plan_describes_the_configured_workflow(window) -> None:
    document = window.document
    document.set_graph2_enabled(True)
    document.set("forecast.enabled", True)
    document.set("robustness.enabled", True)
    window.run_page.update_plan()
    plan = window.run_page._plan.text()
    assert "Refine" in plan
    assert "Forecast" in plan
    assert "robustness" in plan


def test_every_spec_page_has_at_least_one_card(window) -> None:
    for page in window.pages:
        if page.rows:
            assert page.cards, f"{page.title} has rows but no cards"
