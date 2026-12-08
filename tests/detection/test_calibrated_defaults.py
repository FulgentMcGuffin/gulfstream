"""False-break rate of the shipped calibrated config on a persistent AR(1)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from gulfstream.common.config import load_config
from gulfstream.common.frames import from_numpy
from gulfstream.pipelines.single_pass import run_single_segmentation

_ROOT = Path(__file__).resolve().parents[2]
_RHO = 0.7
_N = 600
_SHIFT_AT = 300
_SHIFT = 1.5


def _ar1_panel(seed: int, *, shift: float = 0.0) -> np.ndarray:
    """Two independent stationary Gaussian AR(1) columns, variance 1.

    ``seed`` fixes the whole path. A positive ``shift`` is added to every
    column from row 300, in marginal standard deviations.
    """
    rng = np.random.default_rng(seed)
    scale = math.sqrt(1.0 - _RHO * _RHO)
    values = np.empty((_N, 2))
    for column in range(2):
        values[0, column] = float(rng.normal())
        shocks = rng.normal(size=_N - 1)
        for i in range(1, _N):
            values[i, column] = _RHO * values[i - 1, column] + scale * float(
                shocks[i - 1]
            )
    if shift:
        values[_SHIFT_AT:] += shift
    return values


def _params(name: str) -> dict:
    path = _ROOT / "config" / "graph1" / name
    return load_config(path, img_dir="outputs/img", log_dir="outputs/log").to_params()


def _breakpoints(params: dict, seed: int, *, shift: float = 0.0) -> list[int]:
    frame = from_numpy(_ar1_panel(seed, shift=shift), columns=["f0", "f1"])
    return list(run_single_segmentation(frame, params).bkpts)


@pytest.mark.slow
def test_calibrated_yaml_false_break_rate_and_shift_power() -> None:
    """Calibrated detection flags fewer null series than ``default_core``.

    ρ 0.7, 600 × 2, ``default_rng`` seeds 0–19 with no break: ``default_core``
    flags 18/20 and ``graph1_calibrated`` flags 9/20. The plan bar of at most
    3/20 is not met (follow-up 9.6). Seeds 0–9 with both columns ``+= 1.5``
    from row 300: 10/10 calibrated runs have a break within 20 rows of 300.
    """
    core = _params("default_core.yaml")
    calibrated = _params("graph1_calibrated.yaml")
    core_flags = sum(bool(_breakpoints(core, seed)) for seed in range(20))
    calibrated_flags = sum(bool(_breakpoints(calibrated, seed)) for seed in range(20))
    power = sum(
        any(
            abs(bkpt - _SHIFT_AT) <= 20
            for bkpt in _breakpoints(calibrated, seed, shift=_SHIFT)
        )
        for seed in range(10)
    )
    assert (core_flags, calibrated_flags, power) == (18, 9, 10)
    assert calibrated_flags < core_flags
    assert power >= 7
