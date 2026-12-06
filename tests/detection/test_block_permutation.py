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


def _partition_into(seq: tuple[float, ...], blocks: list[tuple[float, ...]]) -> bool:
    remaining = list(blocks)
    index = 0
    while index < len(seq):
        matched = False
        for block in remaining:
            width = len(block)
            if seq[index : index + width] == block:
                remaining.remove(block)
                index += width
                matched = True
                break
        if not matched:
            return False
    return index == len(seq) and not remaining


def test_auto_block_length_uses_lag1_and_clips() -> None:
    column = np.random.default_rng(0).normal(size=80)
    rho = _lag1_autocorr(column)
    expected = int(min(80 // 4, max(1, math.ceil((1.0 + rho) / (1.0 - rho)))))
    assert _auto_block_length(column.reshape(-1, 1)) == expected
    np.testing.assert_allclose(rho, np.corrcoef(column[:-1], column[1:])[0, 1])

    trending = np.linspace(0.0, 1.0, 80)
    assert _lag1_autocorr(trending) > 0.99
    assert _auto_block_length(trending.reshape(-1, 1)) == 20

    assert _auto_block_length(np.zeros((40, 2))) == 1


def test_circular_block_permute_keeps_whole_blocks() -> None:
    pooled = np.arange(10, dtype=float).reshape(10, 1)
    out = _circular_block_permute(pooled, 4, np.random.default_rng(1))
    seq = tuple(out[:, 0].tolist())
    assert _partition_into(seq, [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9)])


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
    assert len(seen) == 7
    blocks = [(float(i), float(i + 1)) for i in range(0, 10, 2)]
    for replicate in seen[1:]:
        assert len(replicate) == 10
        assert _partition_into(tuple(replicate.tolist()), blocks)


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
