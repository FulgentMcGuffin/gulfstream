"""Explicit ``n_permutations`` is not raised, and a short count warns."""

from __future__ import annotations

import logging

import pytest

from gulfstream.detection import stat_tests
from gulfstream.detection.stat_tests import _resolve_n_permutations as resolve_n


@pytest.fixture(autouse=True)
def _clear_permutation_floor_warnings() -> None:
    stat_tests._warned_permutation_floors.clear()


def test_explicit_count_below_alpha_floor_warns_and_is_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        assert resolve_n("mmd_no_ts", 0.01, 50) == 50
    assert len(caplog.records) == 1
    assert "n_permutations=50" in caplog.records[0].message
    assert "significance_level=0.01" in caplog.records[0].message


def test_floor_equal_to_alpha_warns(caplog: pytest.LogCaptureFixture) -> None:
    # 1 / (99 + 1) == 0.01, which is not strictly below alpha.
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        assert resolve_n("energy_distance", 0.01, 99) == 99
    assert len(caplog.records) == 1


def test_explicit_count_that_reaches_alpha_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        assert resolve_n("mmd_no_ts", 0.05, 50) == 50
        assert resolve_n("mmd_perm", 0.01, 199) == 199
    assert caplog.records == []


def test_unset_count_is_raised_without_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        assert resolve_n("mmd_no_ts", 0.01, None) == 199
        assert resolve_n("mmd_perm", 0.05, None) == 100
    assert caplog.records == []


def test_same_explicit_floor_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        resolve_n("multivariate_cusum", 0.01, 50)
        resolve_n("multivariate_cusum", 0.01, 50)
    assert len(caplog.records) == 1


def test_non_permutation_tests_do_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        assert resolve_n("hotelling_t2", 0.01, 50) == 50
        assert resolve_n("ks_pca", 0.01, 50) == 50
    assert caplog.records == []
