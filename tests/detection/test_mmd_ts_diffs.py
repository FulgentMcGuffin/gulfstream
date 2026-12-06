"""``mmd_ts`` tests the first-difference map; ``mmd_no_ts`` stays on levels."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.common import frames
from gulfstream.detection.algorithm import find_and_test_bkpts
from gulfstream.detection.stat_tests import test_breakpoint as run_breakpoint_test

_N = 80
_MID = 40
_WINDOW = 40
_N_PERM = 50
# Seed 0, increment scale ×3 from row 40, historical level-series MMD.
_LEVEL_RESULT = (1.1799603008894999, 0.0196078431372549, True)
# Same series, first-difference map (height 79), same window and count.
_DIFF_RESULT = (0.3372798263021187, 0.0196078431372549, True)


def _random_walk() -> pl.DataFrame:
    """Gaussian random walk whose increments change scale at the midpoint."""
    rng = np.random.default_rng(0)
    increments = rng.normal(size=_N)
    increments[_MID:] *= 3.0
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(_N)],
            "f0": np.cumsum(increments),
        }
    )


def _first_differences(df: pl.DataFrame) -> pl.DataFrame:
    """Same drop-null difference frame ``kernel_map._get_diffs_if_needed`` builds."""
    columns = frames.feature_columns(df)
    return df.with_columns([pl.col(name).diff() for name in columns]).drop_nulls()


def _params(choice: str) -> dict:
    return {
        "choice": choice,
        "lag": {"method": "user_specified", "lag": 0},
        "window": {"method": "user_specified", "window": _WINDOW},
        "sample_size": {"method": "user_specified", "num_samples": _WINDOW},
        "significance_level": 0.05,
        "n_permutations": _N_PERM,
    }


def test_mmd_ts_rejects_increment_variance_change() -> None:
    """A variance shift in the increments rejects under ``mmd_ts`` only via diffs.

    ``mmd_no_ts`` on the levels stays at the pre-change result.
    """
    df = _random_walk()
    diffs = _first_differences(df)
    level = run_breakpoint_test(df, _MID, _params("mmd_no_ts"), mapped_df=df)
    differenced = run_breakpoint_test(
        df,
        _MID,
        _params("mmd_ts"),
        mapped_df=df,
        mapped_df_diff=diffs,
    )
    assert level[0] == pytest.approx(_LEVEL_RESULT[0])
    assert level[1] == pytest.approx(_LEVEL_RESULT[1])
    assert level[2] is _LEVEL_RESULT[2]
    assert differenced[0] == pytest.approx(_DIFF_RESULT[0])
    assert differenced[1] == pytest.approx(_DIFF_RESULT[1])
    assert differenced[2] is True
    assert differenced[0] != pytest.approx(level[0])


def test_find_and_test_passes_the_diff_segment_for_mmd_ts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recursion tests ``mmd_ts`` on the sliced difference map."""
    df = _random_walk()
    diffs = _first_differences(df)

    def candidates(*_args, **_kwargs) -> list[int]:
        return [_MID]

    monkeypatch.setattr(
        "gulfstream.detection.algorithm.candidate_breakpoints",
        candidates,
    )
    result = find_and_test_bkpts(
        df,
        [df],
        {"test": _params("mmd_ts"), "algo": {"depth": 1}},
        [str(i) for i in range(_N)],
        mapped_df_diffs=[diffs],
    )
    stat, p_value = result.stats[_MID]
    assert stat == pytest.approx(_DIFF_RESULT[0])
    assert p_value == pytest.approx(_DIFF_RESULT[1])
    assert _MID in result.bkpts
