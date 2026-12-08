"""MOSUM (moving-sum scanner), KCP, and Dynp candidate search."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
import ruptures as rpt

from gulfstream.detection.algorithm import (
    _cost_and_params,
    candidate_breakpoints,
    find_and_test_bkpts,
)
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


def _historical_one_break_pelt(
    signal: np.ndarray,
    kernel_params: dict,
    *,
    search_method: str = "pelt",
    min_size: int = 10,
    algo_params: dict | None = None,
    n_bkps: int | None = None,
) -> list[int]:
    """One-break ``pelt`` before the search fix: ``ruptures.Dynp``.

    That branch ignored the PELT penalty and called
    ``Dynp(..., min_size, jump=5).fit_predict(..., n_bkps=1)``.
    """
    del algo_params
    assert str(search_method).lower() == "pelt"
    assert n_bkps == 1
    cost, cost_params = _cost_and_params(kernel_params)
    series = np.asarray(signal, dtype=float)
    n = len(series)
    bkpts = rpt.Dynp(
        model=cost, params=cost_params, min_size=min_size, jump=5
    ).fit_predict(series, n_bkps=1)
    return [int(b) for b in bkpts if 0 < int(b) < n - 1]


def test_dynp_recursion_matches_historical_one_break_pelt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``search_method: dynp`` matches the old one-break ``pelt`` recursion.

    Seed 0, n=120, ``f0 += 2`` from row 60, ``f1`` from the same generator,
    cost ``l2``, depth 2, Hotelling T², window 20. The historical ``pelt``
    call at each split was ``ruptures.Dynp``.
    """
    n = 120
    rng = np.random.default_rng(0)
    f0 = rng.normal(size=n)
    f1 = rng.normal(size=n)
    f0[60:] += 2.0
    start = datetime(2020, 1, 1)
    df = pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": f0,
            "f1": f1,
        }
    )
    dates = [str(i) for i in range(n)]
    case = {
        "test": {
            "choice": "hotelling_t2",
            "lag": {"method": "user_specified", "lag": 0},
            "window": {"method": "user_specified", "window": 20},
            "significance_level": 0.05,
        },
        "algo": {
            "depth": 2,
            "search_method": "dynp",
            "ruptures_kernel_params": {"kernel": "l2"},
        },
    }
    dynp = find_and_test_bkpts(df, [df], case, dates)
    monkeypatch.setattr(
        "gulfstream.detection.algorithm.candidate_breakpoints",
        _historical_one_break_pelt,
    )
    historical = find_and_test_bkpts(
        df,
        [df],
        {
            **case,
            "algo": {**case["algo"], "search_method": "pelt"},
        },
        dates,
    )
    expected_stats = {
        60: (31.693532779253292, 1.3394782487964729e-05),
        40: (3.571978536703196, 0.18975083302659201),
        110: (5.769828693687758, 0.07970651959131077),
    }
    assert dynp.bkpts == historical.bkpts == [60]
    assert dynp.invalid_bkpts == historical.invalid_bkpts == [40, 110]
    assert dynp.stats == historical.stats == expected_stats
    assert dynp.hierarchy == historical.hierarchy == {60: 1, 40: 2, 110: 2}
    assert dynp.labels == historical.labels == [0] * 60 + [1] * 60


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
