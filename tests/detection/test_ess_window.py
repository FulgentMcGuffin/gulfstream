"""ESS window selection reads the series, so an AR(1) is not stuck at 40."""

from __future__ import annotations

import numpy as np
import polars as pl

from gulfstream.common import frames
from gulfstream.detection.hyperparams import select_hyperparameters

_N = 1000
_RHO = 0.5
# Seed 0, default_rng AR(1): ρ̂ 0.5030994012213383, ESS 330.58399090233604.
_WINDOW = 41


def _ar1() -> pl.DataFrame:
    """Gaussian AR(1) with ρ = 0.5, n = 1000, innovations from ``default_rng(0)``."""
    rng = np.random.default_rng(0)
    shocks = rng.normal(size=_N)
    series = np.empty(_N, dtype=float)
    series[0] = shocks[0]
    for t in range(1, _N):
        series[t] = _RHO * series[t - 1] + shocks[t]
    return frames.from_numpy(series, columns=["f0"])


def test_ess_window_on_ar1_rho_half_is_42_plus_or_minus_3() -> None:
    """``ess_fraction`` 0.25 on this AR(1) selects a window of 42 ± 3.

    A missing frame still returns 40, so the assertion fails if ``df`` is dropped.
    """
    params = {
        "test": {
            "window": {
                "method": "ess",
                "ess_fraction": 0.25,
                "min_window": 10,
                "max_window": 200,
            }
        }
    }
    selected = select_hyperparameters(params, date="2020-01-01", df=_ar1())
    window = selected.window["window"]
    assert abs(window - 42) <= 3
    assert window == _WINDOW
    assert selected.window["window_days"] == _WINDOW
