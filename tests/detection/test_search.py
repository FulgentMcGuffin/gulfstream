"""MOSUM (moving-sum scanner), KCP, and Dynp candidate search."""
import numpy as np
import pytest
import ruptures as rpt

from gulfstream.detection.algorithm import candidate_breakpoints
from gulfstream.detection.search import moving_sum_scanner


def _two_regime_signal(n_per_regime: int = 60, gap: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    regime0 = rng.normal(loc=0.0, scale=0.1, size=n_per_regime)
    regime1 = rng.normal(loc=gap, scale=0.1, size=n_per_regime)
    return np.concatenate([regime0, regime1])


def _three_regime_signal(n_per_regime: int = 60, gap: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(1)
    regime0 = rng.normal(loc=0.0, scale=0.1, size=n_per_regime)
    regime1 = rng.normal(loc=gap, scale=0.1, size=n_per_regime)
    regime2 = rng.normal(loc=0.0, scale=0.1, size=n_per_regime)
    return np.concatenate([regime0, regime1, regime2])


def test_moving_sum_scanner_detects_two_regime_break():
    signal = _two_regime_signal()
    n = signal.shape[0]
    candidates = moving_sum_scanner(signal, bandwidth=15, n_bkps=1)
    assert len(candidates) == 1
    assert abs(candidates[0] - n // 2) <= 15


def test_moving_sum_scanner_short_signal_returns_empty():
    assert moving_sum_scanner(np.zeros(10), bandwidth=20) == []


def test_moving_sum_scanner_respects_n_bkps_cap():
    signal = _three_regime_signal()
    candidates = moving_sum_scanner(signal, bandwidth=15, n_bkps=1)
    assert len(candidates) <= 1
    candidates_many = moving_sum_scanner(signal, bandwidth=15, n_bkps=5)
    assert len(candidates_many) <= 5
    assert candidates_many == sorted(candidates_many)


def test_candidate_breakpoints_dispatches_mosum():
    signal = _three_regime_signal()
    bkpts = candidate_breakpoints(
        signal,
        {"kernel": "rbf", "gamma": 1.0},
        search_method="mosum",
        min_size=10,
        algo_params={"mosum_bandwidth": [15]},
        n_bkps=2,
    )
    assert 0 < len(bkpts) <= 2
    assert bkpts == sorted(bkpts)


def test_candidate_breakpoints_dispatches_kcp():
    signal = _three_regime_signal()
    bkpts = candidate_breakpoints(
        signal,
        {"kernel": "rbf", "gamma": 1.0},
        search_method="kcp",
        min_size=10,
        algo_params={},
        n_bkps=2,
    )
    assert len(bkpts) == 2
    assert bkpts == sorted(bkpts)
    n = signal.shape[0]
    # Both true breaks (~n/3, ~2n/3) should be recovered within a loose tolerance.
    assert any(abs(b - n // 3) <= 15 for b in bkpts)
    assert any(abs(b - 2 * n // 3) <= 15 for b in bkpts)


def test_one_break_named_searches_disagree_on_a_two_break_signal():
    """PELT, WBS, BOCPD, and MOSUM with ``n_bkps=1`` are not one shared Dynp split.

    Seed 1, n=180, rows 60:120 shifted by 3, cost ``l2``, ``min_size`` 10.
    """
    rng = np.random.default_rng(1)
    signal = rng.normal(size=(180, 1))
    signal[60:120] += 3.0
    found = {
        method: candidate_breakpoints(
            signal,
            {"kernel": "l2"},
            search_method=method,
            min_size=10,
            n_bkps=1,
        )
        for method in ("pelt", "wbs", "bocpd", "mosum")
    }
    assert found == {
        "pelt": [120],
        "wbs": [60],
        "bocpd": [24],
        "mosum": [121],
    }
    assert len({tuple(locations) for locations in found.values()}) >= 2


def test_candidate_breakpoints_dynp_matches_ruptures_dynp():
    """``search_method: dynp`` is ``ruptures.Dynp`` for the requested break count."""
    rng = np.random.default_rng(1)
    signal = rng.normal(size=(180, 1))
    signal[60:120] += 3.0
    bkpts = candidate_breakpoints(
        signal,
        {"kernel": "l2"},
        search_method="dynp",
        min_size=10,
        n_bkps=1,
    )
    direct = rpt.Dynp(model="l2", min_size=10, jump=5).fit_predict(signal, n_bkps=1)
    kept = [int(b) for b in direct if 0 < int(b) < len(signal) - 1]
    assert bkpts == kept == [120]


def test_candidate_breakpoints_kcp_single_break_matches_dynp_quality():
    signal = _two_regime_signal()
    n = signal.shape[0]
    bkpts = candidate_breakpoints(
        signal,
        {"kernel": "rbf", "gamma": 1.0},
        search_method="kcp",
        min_size=10,
        algo_params={},
        n_bkps=1,
    )
    assert len(bkpts) == 1
    assert abs(bkpts[0] - n // 2) <= 5
