"""Circular block permutation inside ``_permutation_test``."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.detection import stat_tests
from gulfstream.detection.stat_tests import (
    _PERSISTENT_BLOCK_FLOOR,
    _PERSISTENT_RHO,
    _RHO_UPPER_Z,
    _auto_block_length,
    _auto_block_length_wanted,
    _circular_block_permute,
    _lag1_autocorr,
    _permutation_test,
    run_mmd_test,
)
from gulfstream.detection.stat_tests import test_breakpoint as run_breakpoint_test


@pytest.fixture(autouse=True)
def _clear_few_block_warnings() -> None:
    stat_tests._warned_few_blocks.clear()


def _zero_statistic(left: np.ndarray, right: np.ndarray, gamma: float | None) -> float:
    del left, right, gamma
    return 0.0


def test_auto_block_length_uses_lag1_and_clips() -> None:
    column = np.random.default_rng(0).normal(size=80)
    n_left = 40

    def side_rho(window: np.ndarray) -> float:
        rho = _lag1_autocorr(window - window.mean())
        return min(1.0, max(-1.0, rho + (1.0 + 3.0 * rho) / window.size))

    def side_se(window: np.ndarray, rho: float) -> float:
        centered = window - window.mean()
        if float(centered @ centered) == 0.0:
            return 0.0
        return math.sqrt(max(0.0, 1.0 - rho * rho) / window.size)

    left, right = column[:n_left], column[n_left:]
    rho_left, rho_right = side_rho(left), side_rho(right)
    se = 0.5 * math.sqrt(side_se(left, rho_left) ** 2 + side_se(right, rho_right) ** 2)
    rho = min(1.0, 0.5 * (rho_left + rho_right) + _RHO_UPPER_Z * se)
    upper = 80 // 4
    expected = upper if rho >= 1.0 else math.ceil((1.0 + rho) / (1.0 - rho))
    if rho >= _PERSISTENT_RHO:
        expected = max(expected, _PERSISTENT_BLOCK_FLOOR)
    expected = int(min(upper, max(1, expected)))
    assert _auto_block_length(column.reshape(-1, 1), n_left) == expected
    np.testing.assert_allclose(
        _lag1_autocorr(column), np.corrcoef(column[:-1], column[1:])[0, 1]
    )

    trending = np.linspace(0.0, 1.0, 80)
    assert _lag1_autocorr(trending) > 0.99
    assert _auto_block_length(trending.reshape(-1, 1), n_left) == 20

    assert _auto_block_length(np.zeros((40, 2)), 20) == 1


def test_persistent_upper_bound_floors_the_block_length() -> None:
    """A ρ = 0.95 window is not left on a block length below 16."""
    rng = np.random.default_rng(0)
    rho = 0.95
    n = 40
    scale = math.sqrt(1.0 - rho * rho)

    def draw() -> np.ndarray:
        values = np.empty(n)
        values[0] = float(rng.normal())
        shocks = rng.normal(size=n - 1)
        for i in range(1, n):
            values[i] = rho * values[i - 1] + scale * float(shocks[i - 1])
        return values

    pooled = np.concatenate([draw(), draw()]).reshape(-1, 1)
    assert _auto_block_length(pooled, n) >= 16


def test_auto_block_length_median_on_iid_shift_is_at_most_two() -> None:
    """A 2σ mean shift on i.i.d. windows must not inflate the auto length."""
    lengths = np.empty(60, dtype=int)
    for seed in range(60):
        rng = np.random.default_rng(seed)
        left = rng.normal(size=(40, 3))
        right = rng.normal(size=(40, 3)) + 2.0
        lengths[seed] = _auto_block_length(np.vstack([left, right]), 40)
    assert float(np.median(lengths)) <= 2.0


def _rotated_blocks(n: int, length: int, offset: int) -> list[tuple[float, ...]]:
    rotated = np.roll(np.arange(n, dtype=float), offset)
    return [
        tuple(rotated[start : start + length].tolist()) for start in range(0, n, length)
    ]


def test_circular_block_permute_rotates_then_keeps_whole_blocks() -> None:
    pooled = np.arange(10, dtype=float).reshape(10, 1)
    length = 4
    out = _circular_block_permute(pooled, length, np.random.default_rng(1))
    probe = np.random.default_rng(1)
    offset = int(probe.integers(0, length))
    blocks = _rotated_blocks(10, length, offset)
    order = probe.permutation(len(blocks))
    expected = tuple(value for index in order for value in blocks[int(index)])
    assert tuple(out[:, 0].tolist()) == expected
    assert offset != 0


def test_block_scheme_splits_at_n_left_and_uses_auto_length() -> None:
    seen: list[np.ndarray] = []

    def statistic(left: np.ndarray, right: np.ndarray, gamma: float | None) -> float:
        del gamma
        seen.append(np.vstack([left, right])[:, 0].copy())
        return float(left[:, 0].mean() - right[:, 0].mean())

    left = np.arange(6, dtype=float).reshape(6, 1)
    right = np.arange(6, 10, dtype=float).reshape(4, 1)
    _permutation_test(
        left,
        right,
        statistic,
        gamma=None,
        n_permutations=6,
        significance_level=0.05,
        scheme="block",
        block_length="auto",
    )
    # Observed statistic, then one row per replicate. rho of 0..9 is 1, so L = n/4 = 2.
    # Each replicate draws its own offset before the block shuffle. None of these
    # six draws rebuilds the original windows, so no redraw is consumed.
    assert len(seen) == 7
    length = 2
    probe = np.random.default_rng(0)
    offsets: list[int] = []
    for replicate in seen[1:]:
        offset = int(probe.integers(0, length))
        offsets.append(offset)
        blocks = _rotated_blocks(10, length, offset)
        order = probe.permutation(len(blocks))
        expected = tuple(value for index in order for value in blocks[int(index)])
        assert tuple(replicate.tolist()) == expected
    assert any(offset != 0 for offset in offsets)


def test_iid_scheme_matches_the_historical_row_shuffle() -> None:
    left = np.arange(8, dtype=float).reshape(8, 1)
    right = np.arange(8, 16, dtype=float).reshape(8, 1)

    def statistic(x: np.ndarray, y: np.ndarray, gamma: float | None) -> float:
        del gamma
        return float(np.abs(x.mean() - y.mean()))

    got = _permutation_test(
        left,
        right,
        statistic,
        gamma=None,
        n_permutations=20,
        significance_level=0.05,
    )
    pooled = np.vstack([left, right])
    stat = statistic(left, right, None)
    count = 0
    rng = np.random.default_rng(0)
    for _ in range(20):
        rng.shuffle(pooled)
        if statistic(pooled[:8], pooled[8:], None) >= stat:
            count += 1
    expected_p = (count + 1) / 21
    assert got[0] == stat
    assert got[1] == expected_p


def test_few_blocks_warns_once_per_test_and_length(
    caplog: pytest.LogCaptureFixture,
) -> None:
    left = np.zeros((10, 1))
    right = np.ones((10, 1))
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        _permutation_test(
            left,
            right,
            _zero_statistic,
            gamma=None,
            n_permutations=1,
            significance_level=0.05,
            scheme="block",
            block_length=10,
            test_name="mmd_no_ts",
        )
        _permutation_test(
            left,
            right,
            _zero_statistic,
            gamma=None,
            n_permutations=1,
            significance_level=0.05,
            scheme="block",
            block_length=10,
            test_name="mmd_no_ts",
        )
        _permutation_test(
            left,
            right,
            _zero_statistic,
            gamma=None,
            n_permutations=1,
            significance_level=0.05,
            scheme="block",
            block_length=10,
            test_name="energy_distance",
        )
        _permutation_test(
            left,
            right,
            _zero_statistic,
            gamma=None,
            n_permutations=1,
            significance_level=0.05,
            scheme="block",
            block_length=5,
            test_name="mmd_no_ts",
        )
    assert len(caplog.records) == 3
    assert "mmd_no_ts" in caplog.records[0].message
    assert "L=10" in caplog.records[0].message
    assert "Power is limited" in caplog.records[0].message
    assert "test.window" in caplog.records[0].message
    assert "energy_distance" in caplog.records[1].message
    assert "L=5" in caplog.records[2].message


def test_eight_blocks_and_iid_do_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    left = np.zeros((8, 1))
    right = np.ones((8, 1))
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        _permutation_test(
            left,
            right,
            _zero_statistic,
            gamma=None,
            n_permutations=1,
            significance_level=0.05,
            scheme="block",
            block_length=2,
            test_name="mmd_no_ts",
        )
        _permutation_test(
            left,
            right,
            _zero_statistic,
            gamma=None,
            n_permutations=1,
            significance_level=0.05,
            scheme="iid",
            block_length=10,
            test_name="mmd_no_ts",
        )
    assert caplog.records == []


def test_breakpoint_names_the_test_in_the_few_blocks_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    n = 24
    start = datetime(2020, 1, 1)
    frame = pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": np.arange(n, dtype=float),
        }
    )
    params = {
        "choice": "mmd_no_ts",
        "window": {"window": 10},
        "significance_level": 0.99,
        "n_permutations": 1,
        "permutation": {"scheme": "block", "block_length": 10},
    }
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        run_breakpoint_test(frame, 12, params)
    few = [record for record in caplog.records if "Power is limited" in record.message]
    assert len(few) == 1
    assert "mmd_no_ts" in few[0].message
    assert "test.window" in few[0].message


def test_hotelling_ignores_a_short_block_length(
    caplog: pytest.LogCaptureFixture,
) -> None:
    n = 24
    start = datetime(2020, 1, 1)
    frame = pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": np.arange(n, dtype=float),
        }
    )
    params = {
        "choice": "hotelling_t2",
        "window": {"window": 10},
        "significance_level": 0.05,
        "permutation": {"scheme": "block", "block_length": 10},
    }
    with caplog.at_level(logging.WARNING, logger="gulfstream.detection.stat_tests"):
        run_breakpoint_test(frame, 12, params)
    assert caplog.records == []


@pytest.mark.slow
def test_block_mmd_accepts_a_large_shift_at_every_fixed_length() -> None:
    """Acceptance at α = 0.05 stays at least 0.9 for every block length 1..20.

    Forty trials of two 40×3 N(0, 1) windows, right window shifted by +5,
    drawn from ``default_rng(0)``. Replicates that rebuild either original
    window are redrawn, including the length-20 atom (four blocks on the split).
    """
    rng = np.random.default_rng(0)
    trials = []
    for _ in range(40):
        left = rng.normal(size=(40, 3))
        right = rng.normal(size=(40, 3)) + 5.0
        trials.append((left, right))
    for length in range(1, 21):
        accepted = sum(
            int(run_mmd_test(left, right, scheme="block", block_length=length)[2])
            for left, right in trials
        )
        assert accepted / len(trials) >= 0.9, (length, accepted, len(trials))


def test_auto_block_length_wanted_reports_unclipped() -> None:
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal(80)).reshape(-1, 1)
    got = _auto_block_length_wanted(x, 40)
    assert got.length == _auto_block_length(x, 40) == 20
    assert got.wanted > got.length
    iid = rng.standard_normal((400, 1))
    got = _auto_block_length_wanted(iid, 200)
    assert got.length == got.wanted
