"""``test_breakpoint`` forwards ``test.permutation`` to permutation tests."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.common import frames
from gulfstream.detection.stat_tests import (
    run_energy_distance_test,
    run_mmd_test,
    run_multivariate_cusum_test,
)
from gulfstream.detection.stat_tests import test_breakpoint as run_breakpoint_test

_WINDOW = 20
_BKPT = 40


def _series() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    n = 80
    x = np.empty(n)
    x[0] = 0.0
    for i in range(1, n):
        x[i] = 0.8 * x[i - 1] + float(rng.normal())
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": x,
            "f1": rng.normal(size=n),
        }
    )


def _windows(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    return (
        frames.slice_rows(df, _BKPT - _WINDOW, _BKPT),
        frames.slice_rows(df, _BKPT, _BKPT + _WINDOW),
    )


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


def _direct(choice: str, left: pl.DataFrame, right: pl.DataFrame, **perm: object):
    if choice in {"mmd_no_ts", "mmd_ts"}:
        return run_mmd_test(
            left, right, n_permutations=50, significance_level=0.05, **perm
        )
    if choice == "mmd_perm":
        return run_mmd_test(
            left, right, n_permutations=100, significance_level=0.05, **perm
        )
    if choice == "mmd_unbiased":
        return run_mmd_test(
            left,
            right,
            n_permutations=50,
            significance_level=0.05,
            unbiased=True,
            **perm,
        )
    if choice == "mmd_linear":
        return run_mmd_test(
            left,
            right,
            n_permutations=50,
            significance_level=0.05,
            linear=True,
            **perm,
        )
    if choice == "energy_distance":
        return run_energy_distance_test(
            left, right, n_permutations=50, significance_level=0.05, **perm
        )
    if choice == "multivariate_cusum":
        return run_multivariate_cusum_test(
            left, right, n_permutations=50, significance_level=0.05, **perm
        )
    raise AssertionError(choice)


@pytest.mark.parametrize(
    "choice",
    [
        "mmd_no_ts",
        "mmd_ts",
        "mmd_perm",
        "mmd_unbiased",
        "mmd_linear",
        "energy_distance",
        "multivariate_cusum",
    ],
)
def test_breakpoint_threads_block_scheme(choice: str) -> None:
    df = _series()
    left, right = _windows(df)
    permutation = {"scheme": "block", "block_length": 3}
    got = run_breakpoint_test(df, _BKPT, _params(choice, permutation))
    expected = _direct(choice, left, right, scheme="block", block_length=3)
    assert got == expected


@pytest.mark.parametrize(
    "choice", ["mmd_no_ts", "energy_distance", "multivariate_cusum"]
)
def test_breakpoint_omitted_permutation_matches_iid_runner(choice: str) -> None:
    df = _series()
    left, right = _windows(df)
    got = run_breakpoint_test(df, _BKPT, _params(choice, None))
    explicit = run_breakpoint_test(
        df, _BKPT, _params(choice, {"scheme": "iid", "block_length": "auto"})
    )
    expected = _direct(choice, left, right)
    assert got == explicit == expected


@pytest.mark.parametrize("choice", ["hotelling_t2", "ks_pca"])
def test_analytic_tests_ignore_permutation_settings(choice: str) -> None:
    df = _series()
    plain = run_breakpoint_test(df, _BKPT, _params(choice, None))
    blocked = run_breakpoint_test(
        df, _BKPT, _params(choice, {"scheme": "block", "block_length": 3})
    )
    assert plain == blocked
    assert np.isfinite(plain[0])
    assert np.isfinite(plain[1])
