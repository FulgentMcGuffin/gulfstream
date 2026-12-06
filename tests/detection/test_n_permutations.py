"""Permutation count versus α: unset counts are raised; explicit ones are kept."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.detection import stat_tests
from gulfstream.detection.stat_tests import _resolve_n_permutations as resolve_n
from gulfstream.detection.stat_tests import test_breakpoint as run_breakpoint_test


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


# Null statistics >= observed under the historical Generator(0) row shuffle
# on the seed-0, n=80, +0.3 shift fixture. p = (count + 1) / (N + 1).
# Same lock as tests/detection/test_iid_permutation_regression.py.
_HISTORICAL_NULL_GE: dict[str, tuple[int, int]] = {
    "mmd_no_ts": (6, 50),
    "mmd_ts": (6, 50),
    "mmd_perm": (7, 100),
    "mmd_unbiased": (6, 50),
    "mmd_linear": (6, 50),
    "energy_distance": (7, 50),
    "multivariate_cusum": (0, 50),
}
_FIXED_BKPT = 40
_FIXED_WINDOW = 20


def _fixed_seed_frame() -> pl.DataFrame:
    """80-row Gaussian series, seed 0, mean shift +0.3 on ``f0`` from row 40."""
    rng = np.random.default_rng(0)
    n = 80
    f0 = rng.normal(size=n)
    f0[40:] += 0.3
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": f0,
            "f1": rng.normal(size=n),
        }
    )


@pytest.mark.parametrize("choice", list(_HISTORICAL_NULL_GE))
def test_alpha_0_05_unset_count_pvalues_match_historical(choice: str) -> None:
    """α = 0.05 with no explicit count keeps today's permutation p-values.

    ``ceil(2 / 0.05) - 1 = 39`` is below the historical 50 (100 for
    ``mmd_perm``), so an omitted ``n_permutations`` must not change N or
    the p-value on the fixed seed.
    """
    count, n_perm = _HISTORICAL_NULL_GE[choice]
    params = {
        "choice": choice,
        "lag": {"lag": 0},
        "window": {"window": _FIXED_WINDOW},
        "significance_level": 0.05,
    }
    assert "n_permutations" not in params
    assert resolve_n(choice, 0.05, None) == n_perm
    _stat, p_value, _accepted = run_breakpoint_test(
        _fixed_seed_frame(), _FIXED_BKPT, params
    )
    assert p_value == (count + 1) / (n_perm + 1)


def test_mmd_no_ts_accepts_two_sigma_shift_at_alpha_0_01() -> None:
    """A 2σ shift on 40 v 40 is significant at α = 0.01 when the count is unset.

    With the historical 50 permutations the p-value floor is 1/51 ≈ 0.0196,
    so ``mmd_no_ts`` could never accept. An omitted ``n_permutations`` must
    raise the count until that floor is strictly below 0.01.
    """
    rng = np.random.default_rng(0)
    n = 80
    values = rng.normal(size=n)
    values[40:] += 2.0
    start = datetime(2020, 1, 1)
    df = pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": values,
        }
    )
    _stat, p_value, accepted = run_breakpoint_test(
        df,
        40,
        {
            "choice": "mmd_no_ts",
            "lag": {"lag": 0},
            "window": {"window": 40},
            "significance_level": 0.01,
        },
    )
    assert accepted
    assert p_value < 0.01
