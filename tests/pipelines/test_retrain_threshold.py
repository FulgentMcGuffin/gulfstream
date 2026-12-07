"""Graph 2 stop rule: absolute score units, or a multiple of the median cell."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from gulfstream.common.config import RetrainConfig, load_config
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
