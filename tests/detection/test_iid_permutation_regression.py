"""``scheme: iid`` p-values match the historical row shuffle on a fixed input.

The reference loop is the permutation harness from before circular blocks:
``Generator(0)`` shuffles the pooled rows in place. Recorded null counts lock
those p-values, so a later edit cannot retune the oracle and still pass.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable

import numpy as np
import polars as pl
import pytest

from gulfstream.common import frames
from gulfstream.detection.stat_tests import (
    _as_2d,
    _biased_mmd2,
    _energy_distance,
    _linear_mmd2,
    _maybe_pca_reduce,
    _mcusum_stat,
    _median_gamma,
    _unbiased_mmd2,
    run_energy_distance_test,
    run_mmd_test,
    run_multivariate_cusum_test,
)
from gulfstream.detection.stat_tests import test_breakpoint as run_breakpoint_test

_WINDOW = 20
_BKPT = 40

# (null statistics >= observed, n_permutations) under the historical shuffle.
# p = (count + 1) / (n_permutations + 1).
_NULL_GE: dict[str, tuple[int, int]] = {
    "mmd_no_ts": (6, 50),
    "mmd_ts": (6, 50),
    "mmd_perm": (7, 100),
    "mmd_unbiased": (6, 50),
    "mmd_linear": (6, 50),
    "energy_distance": (7, 50),
    "multivariate_cusum": (0, 50),
}


def _frame() -> pl.DataFrame:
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


def _windows(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    return (
        frames.slice_rows(df, _BKPT - _WINDOW, _BKPT),
        frames.slice_rows(df, _BKPT, _BKPT + _WINDOW),
    )


def _historical_iid(
    x: np.ndarray,
    y: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray, float | None], float],
    gamma: float | None,
    n_permutations: int,
    significance_level: float = 0.05,
) -> tuple[float, float, bool]:
    """Pre-block permutation: in-place row shuffle of ``[x; y]``."""
    stat = statistic(x, y, gamma)
    pooled = np.vstack([x, y])
    n_x = len(x)
    count = 0
    rng = np.random.default_rng(0)
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        if statistic(pooled[:n_x], pooled[n_x:], gamma) >= stat:
            count += 1
    p_value = (count + 1) / (n_permutations + 1)
    return stat, p_value, p_value < significance_level


def _arrays(choice: str, left: pl.DataFrame, right: pl.DataFrame):
    x, y = _as_2d(left), _as_2d(right)
    if choice == "multivariate_cusum":
        return (*_maybe_pca_reduce(x, y), _mcusum_stat, None)
    gamma = _median_gamma(x, y)
    if choice in {"mmd_no_ts", "mmd_ts", "mmd_perm"}:
        return x, y, _biased_mmd2, gamma
    if choice == "mmd_unbiased":
        return x, y, _unbiased_mmd2, gamma
    if choice == "mmd_linear":
        return x, y, _linear_mmd2, gamma
    if choice == "energy_distance":
        return x, y, _energy_distance, None
    raise AssertionError(choice)


def _direct(choice: str, left: pl.DataFrame, right: pl.DataFrame, **perm: object):
    n_perm = 100 if choice == "mmd_perm" else 50
    if choice in {"mmd_no_ts", "mmd_ts", "mmd_perm"}:
        return run_mmd_test(
            left, right, n_permutations=n_perm, significance_level=0.05, **perm
        )
    if choice == "mmd_unbiased":
        return run_mmd_test(
            left,
            right,
            n_permutations=n_perm,
            significance_level=0.05,
            unbiased=True,
            **perm,
        )
    if choice == "mmd_linear":
        return run_mmd_test(
            left,
            right,
            n_permutations=n_perm,
            significance_level=0.05,
            linear=True,
            **perm,
        )
    if choice == "energy_distance":
        return run_energy_distance_test(
            left, right, n_permutations=n_perm, significance_level=0.05, **perm
        )
    if choice == "multivariate_cusum":
        return run_multivariate_cusum_test(
            left, right, n_permutations=n_perm, significance_level=0.05, **perm
        )
    raise AssertionError(choice)


def _params(choice: str, permutation: dict | None) -> dict:
    params: dict = {
        "choice": choice,
        "lag": {"lag": 0},
        "window": {"window": _WINDOW},
        "significance_level": 0.05,
    }
    if permutation is not None:
        params["permutation"] = permutation
    return params


@pytest.mark.parametrize("choice", list(_NULL_GE))
def test_iid_scheme_pvalues_match_historical_row_shuffle(choice: str) -> None:
    df = _frame()
    left, right = _windows(df)
    count, n_perm = _NULL_GE[choice]
    expected_p = (count + 1) / (n_perm + 1)
    x, y, statistic, gamma = _arrays(choice, left, right)
    historical = _historical_iid(x, y, statistic, gamma, n_perm)

    explicit = run_breakpoint_test(
        df, _BKPT, _params(choice, {"scheme": "iid", "block_length": "auto"})
    )
    omitted = run_breakpoint_test(df, _BKPT, _params(choice, None))
    direct = _direct(choice, left, right, scheme="iid", block_length="auto")
    direct_default = _direct(choice, left, right)

    assert historical[1] == expected_p
    assert explicit == omitted == direct == direct_default == historical
