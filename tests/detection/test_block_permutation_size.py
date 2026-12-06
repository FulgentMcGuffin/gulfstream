"""False-positive rate of the default MMD test under an AR(1) null."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.detection.stat_tests import test_breakpoint as run_breakpoint_test

_WINDOW = 40
_LAG = 5
_N_SEEDS = 150
_ALPHA = 0.05


def _ar1(seed: int, rho: float, n: int) -> np.ndarray:
    """Stationary Gaussian AR(1). ``seed`` fixes the whole path."""
    rng = np.random.default_rng(seed)
    values = np.empty(n)
    values[0] = float(rng.normal())
    scale = math.sqrt(max(0.0, 1.0 - rho * rho))
    shocks = rng.normal(size=n - 1)
    for i in range(1, n):
        values[i] = rho * values[i - 1] + scale * float(shocks[i - 1])
    return values


def _frame(values: np.ndarray) -> pl.DataFrame:
    start = datetime(2020, 1, 1)
    n = len(values)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": values,
        }
    )


def _rejection_rate(rho: float, scheme: str) -> float:
    """Share of null series on which ``mmd_no_ts`` accepts the midpoint."""
    n = 2 * (_WINDOW + _LAG) + 2
    bkpt = n // 2
    params = {
        "choice": "mmd_no_ts",
        "lag": {"lag": _LAG},
        "window": {"window": _WINDOW},
        "significance_level": _ALPHA,
        "permutation": {"scheme": scheme, "block_length": "auto"},
    }
    hits = 0
    for seed in range(_N_SEEDS):
        accepted = run_breakpoint_test(_frame(_ar1(seed, rho, n)), bkpt, params)[2]
        hits += int(accepted)
    return hits / _N_SEEDS


@pytest.mark.slow
def test_block_permutation_calibrates_ar1_mmd_null() -> None:
    """iid MMD over-rejects persistent AR(1); block auto brings the rate down.

    Series length is ``2 * (window + lag) + 2`` with the shipped window 40 and
    lag 5, so both windows sit fully inside the sample around the midpoint.
    """
    rates = {
        (rho, scheme): _rejection_rate(rho, scheme)
        for rho in (0.8, 0.0)
        for scheme in ("iid", "block")
    }
    assert rates[(0.8, "iid")] > 0.30, rates
    assert rates[(0.8, "block")] <= 0.12, rates
    assert rates[(0.0, "iid")] <= 0.10, rates
    assert rates[(0.0, "block")] <= 0.10, rates
