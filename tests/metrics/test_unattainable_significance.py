"""Drop robustness significance levels a permutation test cannot reach."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

from gulfstream.common.results import SegmentResults
from gulfstream.metrics import robustness, uncertainty
from gulfstream.pipelines.single_pass import run_single_segmentation


@pytest.fixture(autouse=True)
def _clear_logged_drops() -> None:
    robustness._logged_unattainable_significance.clear()


def _pipeline(
    *,
    choice: str | list[str] = "mmd_no_ts",
    n_permutations: int | None = 50,
) -> dict:
    test: dict = {
        "choice": [choice] if isinstance(choice, str) else list(choice),
        "significance_level": [0.05],
    }
    if n_permutations is not None:
        test["n_permutations"] = n_permutations
    return {
        "robustness": {
            "enabled": True,
            "perturbations": {"significance_level": [0.01, 0.05, 0.1]},
        },
        "test": test,
        "algo": {"depth": [2]},
        "metrics": {"mode": "off", "plot": False},
    }


def test_explicit_50_drops_alpha_at_or_below_floor_and_logs_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    params = _pipeline()
    perturbations = {"significance_level": [0.01, 1 / 51, 0.05, 0.1], "depth": [1]}
    with caplog.at_level(logging.WARNING, logger="gulfstream.metrics.robustness"):
        first = robustness.omit_unattainable_significance_levels(perturbations, params)
        second = robustness.omit_unattainable_significance_levels(perturbations, params)
    assert first["significance_level"] == [0.05, 0.1]
    assert first["depth"] == [1]
    assert perturbations["significance_level"] == [0.01, 1 / 51, 0.05, 0.1]
    assert second["significance_level"] == [0.05, 0.1]
    assert len(caplog.records) == 2
    assert "significance_level=0.01" in caplog.records[0].message
    assert "N=50" in caplog.records[0].message


def test_unset_count_keeps_alpha_the_raised_count_can_reach(
    caplog: pytest.LogCaptureFixture,
) -> None:
    params = _pipeline(n_permutations=None)
    perturbations = {"significance_level": [0.01, 0.05]}
    with caplog.at_level(logging.WARNING, logger="gulfstream.metrics.robustness"):
        kept = robustness.omit_unattainable_significance_levels(perturbations, params)
    assert kept is perturbations
    assert caplog.records == []


@pytest.mark.parametrize("choice", ["hotelling_t2", "ks_pca"])
def test_non_permutation_tests_keep_every_level(
    choice: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    params = _pipeline(choice=choice)
    perturbations = {"significance_level": [0.01]}
    with caplog.at_level(logging.WARNING, logger="gulfstream.metrics.robustness"):
        kept = robustness.omit_unattainable_significance_levels(perturbations, params)
    assert kept is perturbations
    assert caplog.records == []


def test_mixed_choice_drops_when_any_permutation_test_cannot_reach(
    caplog: pytest.LogCaptureFixture,
) -> None:
    params = _pipeline(choice=["mmd_no_ts", "hotelling_t2"])
    perturbations = {"significance_level": [0.01, 0.05]}
    with caplog.at_level(logging.WARNING, logger="gulfstream.metrics.robustness"):
        kept = robustness.omit_unattainable_significance_levels(perturbations, params)
    assert kept["significance_level"] == [0.05]
    assert "mmd_no_ts" in caplog.records[0].message


def test_evaluate_robustness_skips_unattainable_alpha() -> None:
    params = _pipeline()
    df = pl.DataFrame({"f0": [0.0, 1.0]})
    baseline = SegmentResults(bkpts=[1])
    seen: list[float] = []

    def _fake(_df: pl.DataFrame, run_params: dict) -> SegmentResults:
        seen.append(run_params["test"]["significance_level"][0])
        return SegmentResults(bkpts=[1])

    with (
        patch(
            "gulfstream.metrics.robustness.single_run.run_single_segmentation",
            _fake,
        ),
        patch("gulfstream.metrics.robustness._plot_persistence"),
    ):
        robustness.evaluate_robustness(df, params, baseline)
    assert seen == [0.05, 0.1]


def test_clear_break_persistence_is_one_with_fifty_permutations() -> None:
    """A clear break stays at persistence 1.0 under the default perturbations.

    Explicit ``n_permutations=50`` cannot reject at α = 0.01 (floor 1/51).
    That level is one of the nine default perturbation runs, so leaving it in
    caps persistence at 8/9. Depth 1 keeps a single accepted break: a deeper
    search also accepts a noise split, and ``min_regime_length=40`` then
    drops the true break. Raw dimred and a raw feature map avoid the unseeded
    random Fourier map.
    """
    n = 120
    bkpt = 60
    rng = np.random.default_rng(0)
    values = rng.normal(size=n)
    values[bkpt:] += 2.0
    start = datetime(2020, 1, 1)
    df = pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": values,
        }
    )
    params = {
        "algo": {
            "dimred": ["raw"],
            "depth": [1],
            "search_method": ["pelt"],
            "detection_backend": ["kernel_ruptures"],
            "feature_map_approx_method": ["raw"],
            "ruptures_kernel_params": [{"kernel": "rbf", "gamma_method": "median"}],
            "post_processing_method": ["majority_voting"],
            "min_regime_length": [20],
            "include_last_regime": [True],
        },
        "test": {
            "choice": ["mmd_no_ts"],
            "lag": [{"method": "user_specified", "lag": 0}],
            "window": [{"method": "user_specified", "window": 20}],
            "sample_size": [{"method": "user_specified", "num_samples": 20}],
            "significance_level": [0.05],
            "n_permutations": 50,
        },
        "metrics": {"mode": "off", "plot": False},
        "log": {"level": "WARNING"},
        "robustness": {"enabled": True},
    }
    baseline = run_single_segmentation(df, params)
    annotated = robustness.evaluate_robustness(df, params, baseline)
    assert baseline.bkpts == [bkpt]
    assert annotated.persistence == {bkpt: 1.0}


def test_uncertainty_samples_skip_unattainable_alpha() -> None:
    params = _pipeline()
    params["robustness"]["perturbations"] = {"significance_level": [0.01, 0.05]}
    df = pl.DataFrame({"f0": [0.0, 1.0]})
    seen: list[float] = []

    def _fake(_df: pl.DataFrame, run_params: dict) -> SegmentResults:
        seen.append(run_params["test"]["significance_level"][0])
        return SegmentResults(bkpts=[1])

    with patch(
        "gulfstream.metrics.uncertainty.single_run.run_single_segmentation",
        _fake,
    ):
        samples = uncertainty._collect_robustness_samples(df, params)
    assert seen == [0.05]
    assert samples == [[1]]
