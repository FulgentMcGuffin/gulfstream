"""Graph 2 stop rule: absolute score units, or a multiple of the median cell."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from gulfstream.api import refine_regimes
from gulfstream.common.config import RetrainConfig, load_config
from gulfstream.common.results import SegmentResults
from gulfstream.pipelines.graph2.loop import _exceeds_retrain_threshold

_ROOT = Path(__file__).resolve().parents[2]
_MATRIX = np.array([[1.0, 3.0], [5.0, 7.0]])
_WORST = (1, 1)


def test_absolute_compares_the_worst_cell_with_the_threshold() -> None:
    assert _exceeds_retrain_threshold(_MATRIX, _WORST, 6.0, "absolute")
    assert not _exceeds_retrain_threshold(_MATRIX, _WORST, 7.0, "absolute")


def test_relative_compares_the_worst_cell_with_threshold_times_median() -> None:
    # median of 1, 3, 5, 7 is 4; 1.25 * 4 = 5 and 7 is above it; 2 * 4 = 8 is not.
    assert _exceeds_retrain_threshold(_MATRIX, _WORST, 1.25, "relative")
    assert not _exceeds_retrain_threshold(_MATRIX, _WORST, 2.0, "relative")


def test_unknown_threshold_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="threshold_mode"):
        _exceeds_retrain_threshold(_MATRIX, _WORST, 1.0, "noise")


def test_default_mode_is_absolute_and_shipped_graph2_is_relative() -> None:
    assert RetrainConfig().threshold_mode == "absolute"
    assert RetrainConfig().threshold == 0.01
    with pytest.raises(ValidationError):
        RetrainConfig(threshold_mode="noise")
    cfg = load_config(
        _ROOT / "config" / "graph2" / "full_graph2.yaml",
        img_dir="outputs/img",
        log_dir="outputs/log",
    )
    assert cfg.retrain is not None
    assert cfg.retrain.threshold_mode == "relative"
    assert cfg.retrain.threshold == 1.25


def _section_12_2_frame(*, shift: bool) -> pl.DataFrame:
    """600 days, 20 unit-variance features (manual §12.2, seed 5).

    With ``shift``, every column rises by 1.5 from row 400, and ``f0`` and
    ``f1`` rise by 1.0 on rows 200–399.
    """
    n = 600
    rng = np.random.default_rng(5)
    values = rng.normal(0.0, 1.0, size=(n, 20))
    if shift:
        values[400:, :] += 1.5
        values[200:400, 0] += 1.0
        values[200:400, 1] += 1.0
    start = date(2020, 1, 1)
    columns: dict[str, object] = {
        "date": [start + timedelta(days=i) for i in range(n)],
    }
    for j in range(20):
        columns[f"f{j}"] = values[:, j]
    return pl.DataFrame(columns)


def _relative_retrain_config(tmp_path: Path) -> dict:
    """``relative`` 1.25 with ``max_iter`` above 1, so the stop is the threshold."""
    return {
        "algo": {
            "dimred": ["raw"],
            "depth": [1],
            "search_method": ["dynp"],
            "detection_backend": ["kernel_ruptures"],
            "feature_map_approx_method": ["raw"],
            "num_mappings": [1],
            "ruptures_kernel_params": [{"kernel": "linear"}],
            "post_processing_method": ["nopost_processing"],
            "min_regime_length": [20],
            "random_state": [5],
        },
        "test": {
            "choice": ["hotelling_t2"],
            "lag": [{}],
            "window": [{"method": "user_specified", "window": 40}],
            "sample_size": [{}],
            "significance_level": [0.05],
        },
        "metrics": {
            "mode": "off",
            "plot": False,
            "dir": str(tmp_path / "metrics"),
        },
        "log": {"dir": str(tmp_path / "logs"), "level": "ERROR"},
        "robustness": {"enabled": False},
        "stability": {"enabled": False},
        "retrain": {
            "interactive": False,
            "features": ["__auto__"],
            "num_worst_features": 3,
            "score_method": "mse_to_mean",
            "threshold_mode": "relative",
            "threshold": 1.25,
            "max_iter": 5,
        },
    }


def test_relative_threshold_one_iteration_on_section_12_2_and_zero_on_noise(
    tmp_path: Path,
) -> None:
    """Manual §12.2: relative 1.25 refines once; pure noise never enters the loop.

    The seed break at 400 is Graph 1's global step. The hidden shift in ``f0``
    and ``f1`` on days 200–399 is the one slice the relative cutoff still requests.
    """
    hidden = refine_regimes(
        _section_12_2_frame(shift=True),
        _relative_retrain_config(tmp_path / "shift"),
        seed=SegmentResults(bkpts=[400], hierarchy={400: 1}),
    )
    assert hidden is not None
    assert hidden.bkpts == [200, 400]
    assert set(hidden.plots) == {"retrain_iteration_0", "retrain_iteration_1"}

    noise = refine_regimes(
        _section_12_2_frame(shift=False),
        _relative_retrain_config(tmp_path / "noise"),
    )
    assert noise is not None
    assert noise.bkpts == []
    assert set(noise.plots) == {"retrain_iteration_0"}


def test_refining_inside_a_level_1_regime_records_the_new_break_as_level_2(
    tmp_path: Path,
) -> None:
    """Manual §12.6: a break found inside a level-1 regime is stored one level down.

    The seed break at 400 is level 1. The slice on regime 0 is bounded by that
    break and the series start, so the new break at 200 is level 2.
    """
    result = refine_regimes(
        _section_12_2_frame(shift=True),
        _relative_retrain_config(tmp_path),
        seed=SegmentResults(bkpts=[400], hierarchy={400: 1}),
    )
    assert result is not None
    assert result.bkpts == [200, 400]
    assert result.hierarchy == {200: 2, 400: 1}
