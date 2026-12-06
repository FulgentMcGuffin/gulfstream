"""``mmd_no_ts`` and ``mmd_perm`` stay on the level series.

Locked on the seed-0 mean-shift fixture from the i.i.d. permutation
regression: n=80, ``f0 += 0.3`` from row 40, window 20 at index 40.
A supplied difference frame must not change either result.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.detection.algorithm import find_and_test_bkpts
from gulfstream.detection.stat_tests import test_breakpoint as run_breakpoint_test

_N = 80
_BKPT = 40
_WINDOW = 20
# Biased RBF MMD on the level windows. Both choices share the statistic;
# ``mmd_perm`` uses 100 permutations, so its p-value is 8/101 rather than 7/51.
_STATISTIC = 0.0826395089853662
_LEVEL_RESULT = {
    "mmd_no_ts": (_STATISTIC, 7 / 51, False),
    "mmd_perm": (_STATISTIC, 8 / 101, False),
}


def _frame() -> pl.DataFrame:
    """80-row Gaussian series, seed 0, mean shift +0.3 on ``f0`` from row 40."""
    rng = np.random.default_rng(0)
    f0 = rng.normal(size=_N)
    f0[_BKPT:] += 0.3
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(_N)],
            "f0": f0,
            "f1": rng.normal(size=_N),
        }
    )


def _zero_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Same index as ``df`` with every feature set to zero."""
    return df.with_columns([pl.lit(0.0).alias(name) for name in ("f0", "f1")])


def _params(choice: str) -> dict:
    return {
        "choice": choice,
        "lag": {"method": "user_specified", "lag": 0},
        "window": {"method": "user_specified", "window": _WINDOW},
        "significance_level": 0.05,
    }


@pytest.mark.parametrize("choice", list(_LEVEL_RESULT))
def test_level_outputs_match_historical_and_ignore_diff_frame(choice: str) -> None:
    """The recorded level result is unchanged when a difference frame is passed."""
    df = _frame()
    params = _params(choice)
    level = run_breakpoint_test(df, _BKPT, params)
    with_diff = run_breakpoint_test(
        df,
        _BKPT,
        params,
        mapped_df=df,
        mapped_df_diff=_zero_frame(df),
    )
    expected = _LEVEL_RESULT[choice]
    assert level == with_diff
    assert level[0] == expected[0]
    assert level[1] == expected[1]
    assert level[2] is expected[2]


@pytest.mark.parametrize("choice", list(_LEVEL_RESULT))
def test_find_and_test_keeps_the_level_statistic(
    choice: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search records the level statistic when a difference map is available."""
    df = _frame()

    def candidates(*_args, **_kwargs) -> list[int]:
        return [_BKPT]

    monkeypatch.setattr(
        "gulfstream.detection.algorithm.candidate_breakpoints",
        candidates,
    )
    result = find_and_test_bkpts(
        df,
        [df],
        {"test": _params(choice), "algo": {"depth": 1}},
        [str(i) for i in range(_N)],
        mapped_df_diffs=[_zero_frame(df)],
    )
    stat, p_value = result.stats[_BKPT]
    expected = _LEVEL_RESULT[choice]
    assert stat == expected[0]
    assert p_value == expected[1]
    assert _BKPT not in result.bkpts
