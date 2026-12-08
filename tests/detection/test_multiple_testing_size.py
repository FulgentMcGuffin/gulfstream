"""False-positive share of default Graph 1, with and without BH."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from gulfstream.common.config import load_config
from gulfstream.common.frames import from_numpy
from gulfstream.pipelines.single_pass import run_single_segmentation

_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _ROOT / "config" / "graph1" / "default_core.yaml"
_SEEDS = range(1000, 1040)
_N = 600
_COLUMNS = ["f0", "f1", "f2", "f3"]
_BREAK = 300


def _params(mode: str) -> dict:
    cfg = load_config(_CONFIG, img_dir="outputs/img", log_dir="outputs/log")
    params = cfg.to_params()
    params["test"]["multiple_testing"] = mode
    return params


def _frame(seed: int, *, shift: float = 0.0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(_N, len(_COLUMNS)))
    if shift:
        values[_BREAK:, :] += shift
    return from_numpy(values, columns=_COLUMNS)


def _breakpoints(seed: int, mode: str, *, shift: float = 0.0) -> list[int]:
    """One default-core pass. RFF uses ``algo.random_state``; the global seed covers the rest."""
    np.random.seed(seed)
    result = run_single_segmentation(_frame(seed, shift=shift), _params(mode))
    return list(result.bkpts)


def _share(mode: str) -> float:
    hits = sum(bool(_breakpoints(seed, mode)) for seed in _SEEDS)
    return hits / len(_SEEDS)


@pytest.mark.slow
def test_bh_null_share_is_no_higher_and_clear_break_remains() -> None:
    """Report the share of pure-noise runs with a break; BH must not exceed it.

    Forty 600×4 standard-normal series, seeds 1000–1039, ``default_core.yaml``
    (depth 2). The clear break is a 2σ mean shift on every column from row 300.
    """
    none_share = _share("none")
    bh_share = _share("bh")
    print(f"break share none={none_share:.3f} bh={bh_share:.3f}")
    assert bh_share <= none_share, f"none={none_share:.3f} bh={bh_share:.3f}"
    assert _BREAK in _breakpoints(1000, "bh", shift=2.0)
