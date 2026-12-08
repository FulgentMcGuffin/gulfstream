"""Circular block permutation inside ``_permutation_test``."""

from __future__ import annotations

import math

import numpy as np

from gulfstream.detection.stat_tests import (
    _auto_block_length,
    _circular_block_permute,
    _lag1_autocorr,
    _permutation_test,
)


def test_auto_block_length_uses_lag1_and_clips() -> None:
    column = np.random.default_rng(0).normal(size=80)
    n_left = 40

    def side_rho(window: np.ndarray) -> float:
        rho = _lag1_autocorr(window - window.mean())
        return min(1.0, max(-1.0, rho + (1.0 + 3.0 * rho) / window.size))

    rho = 0.5 * (side_rho(column[:n_left]) + side_rho(column[n_left:]))
    expected = int(min(80 // 4, max(1, math.ceil((1.0 + rho) / (1.0 - rho)))))
    assert _auto_block_length(column.reshape(-1, 1), n_left) == expected
    np.testing.assert_allclose(
        _lag1_autocorr(column), np.corrcoef(column[:-1], column[1:])[0, 1]
    )

    trending = np.linspace(0.0, 1.0, 80)
    assert _lag1_autocorr(trending) > 0.99
    assert _auto_block_length(trending.reshape(-1, 1), n_left) == 20

    assert _auto_block_length(np.zeros((40, 2)), 20) == 1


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
    # Each replicate draws its own offset before the block shuffle.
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
