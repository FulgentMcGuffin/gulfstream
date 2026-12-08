"""Elbow-method breakpoint-count selection: cost curve and end-to-end sanity checks."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.detection.bkpt_selection import (
    apply_bkpt_selection,
    elbow_breakpoint_count,
    lasso_breakpoint_candidates,
    segment_l2_cost,
    select_breakpoint_count,
)
from gulfstream.pipelines.single_pass import run_single_segmentation


def _two_regime_signal(n_per_regime: int = 40, gap: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    regime0 = rng.normal(loc=0.0, scale=0.1, size=n_per_regime)
    regime1 = rng.normal(loc=gap, scale=0.1, size=n_per_regime)
    return np.concatenate([regime0, regime1])


def _two_regime_polars_df(n_per_regime: int = 40, n_features: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    regime0 = rng.normal(0.0, 0.1, size=(n_per_regime, n_features))
    regime1 = rng.normal(10.0, 0.1, size=(n_per_regime, n_features))
    values = np.vstack([regime0, regime1])
    n = values.shape[0]
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": pl.date_range(start, start + timedelta(days=n - 1), eager=True),
            **{f"f{i}": values[:, i] for i in range(n_features)},
        }
    )


def test_segment_l2_cost_zero_at_true_breakpoint():
    signal = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    assert segment_l2_cost(signal, [3]) == pytest.approx(0.0)


def test_segment_l2_cost_ignores_leading_zero_and_trailing_n():
    signal = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    # 0 and len(signal) should be no-ops whether present or not.
    assert segment_l2_cost(signal, [0, 3, 6]) == segment_l2_cost(signal, [3])


def test_segment_l2_cost_no_breakpoints_equals_whole_series_variance():
    signal = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    assert segment_l2_cost(signal, []) == pytest.approx(150.0)


def test_elbow_breakpoint_count_picks_true_single_breakpoint():
    signal = _two_regime_signal()
    n = signal.shape[0]
    # k=1 candidate finds the true break; k=2, k=3 add spurious breaks that
    # barely reduce the already-near-zero cost.
    breakpoints_by_count = [[n // 2], [n // 2, n // 4], [n // 2, n // 4, 3 * n // 4]]
    selected = elbow_breakpoint_count(signal, breakpoints_by_count, nu=0.05)
    assert selected == [n // 2]


def test_elbow_breakpoint_count_rejects_empty_input():
    with pytest.raises(ValueError):
        elbow_breakpoint_count(np.zeros(10), [])


def test_lasso_breakpoint_candidates_returns_bounded_nonempty_set():
    signal = _two_regime_signal()
    candidates = lasso_breakpoint_candidates(signal, k_max=5)
    n = signal.shape[0]
    assert 0 < len(candidates) <= 5
    assert len(candidates) == len(set(candidates))
    assert all(0 <= b < n - 1 for b in candidates)
    assert abs(candidates[0] - n // 2) <= 3


def test_lasso_breakpoint_candidates_short_signal_returns_empty():
    assert lasso_breakpoint_candidates(np.array([1.0, 2.0]), k_max=5) == []


def test_lasso_two_step_signal_candidates_near_60_and_140():
    signal = np.zeros(200)
    signal[60:] = 1.0
    signal[140:] = 2.0
    candidates = lasso_breakpoint_candidates(signal, k_max=2)
    assert len(candidates) >= 2
    assert abs(candidates[0] - 60) <= 3
    assert abs(candidates[1] - 140) <= 3


def test_select_breakpoint_count_finds_true_break_near_midpoint():
    signal = _two_regime_signal(n_per_regime=40)
    n = signal.shape[0]
    # Loose nu: with a real ruptures cost curve over noisy data, additional
    # breakpoints can still shave off a few percent of cost, so don't require
    # an exact single-breakpoint elbow — just that the true break is found.
    selected = select_breakpoint_count(signal, k_max=5, nu=0.2)
    non_trailing = [b for b in selected if b < n]
    assert any(abs(b - n // 2) <= 2 for b in non_trailing)


def test_apply_bkpt_selection_noop_when_disabled():
    df = _two_regime_polars_df()
    params = {"algo": {"regimes": [3]}, "bkpt_selection": {"enabled": False}}
    assert apply_bkpt_selection(df, params) is params


def test_apply_bkpt_selection_noop_when_section_missing():
    df = _two_regime_polars_df()
    params = {"algo": {"regimes": [3]}}
    assert apply_bkpt_selection(df, params) is params


def test_apply_bkpt_selection_overrides_regimes_when_enabled():
    df = _two_regime_polars_df()
    params = {
        "algo": {"regimes": [3]},
        "bkpt_selection": {"enabled": True, "method": "elbow", "k_max": 5, "nu": 0.2},
    }
    out = apply_bkpt_selection(df, params)
    assert out is not params
    assert params["algo"]["regimes"] == [3]  # original untouched
    assert out["algo"]["regimes"] == [2]
    assert out["algo"]["max_breaks"] == [1]
    assert out["bkpt_selection"]["suggested_regimes"] == 2
    assert out["bkpt_selection"]["suggested_breakpoints"] == 1


def _four_break_frame() -> pl.DataFrame:
    """Steps of +4 at rows 40, 80, 120, and 160. Seed 0, n=200."""
    n = 200
    rng = np.random.default_rng(0)
    levels = np.zeros(n)
    for bkpt in (40, 80, 120, 160):
        levels[bkpt:] += 4.0
    values = rng.normal(scale=0.15, size=(n, 2)) + levels[:, None]
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": pl.date_range(start, start + timedelta(days=n - 1), eager=True),
            "f0": values[:, 0],
            "f1": values[:, 1],
        }
    )


def _kernel_params() -> dict:
    return {
        "algo": {
            "dimred": ["raw"],
            "depth": [4],
            "search_method": ["dynp"],
            "detection_backend": ["kernel_ruptures"],
            "feature_map_approx_method": ["raw"],
            "post_processing_method": ["nopost_processing"],
            "min_regime_length": [20],
            "ruptures_kernel_params": [{"kernel": "linear"}],
        },
        "test": {
            "choice": ["hotelling_t2"],
            "window": [{"method": "user_specified", "window": 15}],
            "significance_level": [0.05],
        },
        "metrics": {"mode": "off", "plot": False},
    }


def test_learned_two_regimes_cap_a_four_break_kernel_run():
    """Elbow learning of one break writes ``max_breaks`` 1.

    ``nu`` 0.8 stops after the first cost drop, so the kernel search keeps
    at most that break. The same depth-4 search without selection keeps all
    four breaks. ``algo.regimes`` is the state count (2) and is not the cap.
    Setting ``max_breaks`` by hand with selection off applies the same cap.
    """
    df = _four_break_frame()
    params = {
        **_kernel_params(),
        "bkpt_selection": {"enabled": True, "method": "elbow", "k_max": 5, "nu": 0.8},
    }
    selected = apply_bkpt_selection(df, params)
    assert selected["algo"]["regimes"] == [2]
    assert selected["algo"]["max_breaks"] == [1]
    assert selected["bkpt_selection"]["suggested_regimes"] == 2
    assert selected["bkpt_selection"]["suggested_breakpoints"] == 1

    capped = run_single_segmentation(df, selected)
    assert len(capped.bkpts) <= 1
    assert capped.bkpts == [120]

    uncapped = run_single_segmentation(df, _kernel_params())
    assert uncapped.bkpts == [40, 80, 120, 160]

    hand = _kernel_params()
    hand["algo"]["max_breaks"] = [1]
    hand["bkpt_selection"] = {"enabled": False}
    assert apply_bkpt_selection(df, hand) is hand
    manual = run_single_segmentation(df, hand)
    assert len(manual.bkpts) <= 1
    assert manual.bkpts == [120]
