"""Kernel search caps accepted breaks with ``algo.max_breaks`` only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from gulfstream.common.config import load_config
from gulfstream.common.frames import from_numpy
from gulfstream.detection.algorithm import (
    _dimred_regime_mismatch,
    find_and_test_bkpts,
    late_algo_param_combos,
)
from gulfstream.pipelines.single_pass import run_single_segmentation

_ROOT = Path(__file__).resolve().parents[2]
_GRAPH1 = _ROOT / "config" / "graph1"


def _frame(n: int = 200) -> tuple[pl.DataFrame, list[str]]:
    df = pl.DataFrame(
        {
            "date": [f"2020-01-{i:03d}" for i in range(n)],
            "row": list(range(n)),
            "f0": np.zeros(n),
        }
    )
    return df, [str(i) for i in range(n)]


def _case(
    *,
    regimes: list[int] | None = None,
    max_breaks: list[int] | None = None,
) -> dict:
    algo: dict = {
        "depth": 2,
        "search_method": "dynp",
        "ruptures_kernel_params": {"kernel": "linear"},
    }
    if regimes is not None:
        algo["regimes"] = regimes
    if max_breaks is not None:
        algo["max_breaks"] = max_breaks
    return {
        "test": {
            "choice": "hotelling_t2",
            "lag": {"method": "user_specified", "lag": 0},
            "window": {"method": "user_specified", "window": 20},
            "significance_level": 0.05,
        },
        "algo": algo,
    }


def _install_known_splits(monkeypatch) -> None:
    """One midpoint candidate per segment, with fixed p-values.

    Root split 100 has p=0.01. The left child 50 has p=0.04. The right
    child 150 has p=0.001. A depth-first walk would keep 50 before 150.
    """

    def _midpoint(signal, *_args, **_kwargs):
        return [int(signal.shape[0] // 2)]

    def _fixed_test(df, bkpt, _test_params, **_kwargs):
        absolute = int(df["row"][bkpt])
        stat, pval = {
            100: (5.0, 0.01),
            50: (10.0, 0.04),
            150: (1.0, 0.001),
        }[absolute]
        return stat, pval, True

    monkeypatch.setattr(
        "gulfstream.detection.algorithm.candidate_breakpoints",
        _midpoint,
    )
    monkeypatch.setattr(
        "gulfstream.detection.algorithm.bkpt_stat_tests.test_breakpoint",
        _fixed_test,
    )


def test_unset_regimes_keeps_every_accepted_split(monkeypatch) -> None:
    _install_known_splits(monkeypatch)
    df, dates = _frame()
    result = find_and_test_bkpts(df, [df], _case(regimes=None), dates)
    assert result.bkpts == [50, 100, 150]


def test_max_breaks_keeps_lowest_p_then_stops(monkeypatch) -> None:
    """``max_breaks`` 2 accepts at most 2 breaks, best p-value first.

    After the root split, the right-hand p=0.001 is kept and the left-hand
    p=0.04 is not, and the search does not continue past the cap.
    """
    _install_known_splits(monkeypatch)
    df, dates = _frame()
    result = find_and_test_bkpts(df, [df], _case(max_breaks=[2]), dates)
    assert result.bkpts == [100, 150]
    assert 50 in result.invalid_bkpts
    assert 50 not in result.bkpts


def test_max_breaks_one_accepts_only_the_root_split(monkeypatch) -> None:
    _install_known_splits(monkeypatch)
    df, dates = _frame()
    result = find_and_test_bkpts(df, [df], _case(max_breaks=[1]), dates)
    assert result.bkpts == [100]


def test_max_breaks_zero_accepts_nothing(monkeypatch) -> None:
    _install_known_splits(monkeypatch)
    df, dates = _frame()
    result = find_and_test_bkpts(df, [df], _case(max_breaks=[0]), dates)
    assert result.bkpts == []


def test_regimes_does_not_cap_the_kernel_search(monkeypatch) -> None:
    """A state count, including 1, leaves the depth-first search uncapped."""
    _install_known_splits(monkeypatch)
    df, dates = _frame()
    for regimes in ([1], [3]):
        result = find_and_test_bkpts(df, [df], _case(regimes=regimes), dates)
        assert result.bkpts == [50, 100, 150]


def test_late_algo_param_combos_yields_each_regime_count() -> None:
    combos = list(
        late_algo_param_combos(
            {
                "algo": {
                    "depth": [1],
                    "search_method": ["dynp"],
                    "regimes": [2, 4],
                }
            }
        )
    )
    assert [combo["regimes"] for combo in combos] == [2, 4]


def test_late_algo_param_combos_omits_an_empty_regime_list() -> None:
    combos = list(
        late_algo_param_combos({"algo": {"depth": [2], "search_method": ["dynp"]}})
    )
    assert len(combos) == 1
    assert "regimes" not in combos[0]
    assert "max_breaks" not in combos[0]


def test_late_algo_param_combos_sweeps_max_breaks() -> None:
    combos = list(
        late_algo_param_combos(
            {
                "algo": {
                    "depth": [1],
                    "search_method": ["dynp"],
                    "regimes": [2, 4],
                    "max_breaks": [0, 3],
                }
            }
        )
    )
    assert [(combo["regimes"], combo["max_breaks"]) for combo in combos] == [
        (2, 0),
        (2, 3),
        (4, 0),
        (4, 3),
    ]


def _abc_return_frame() -> pl.DataFrame:
    """Four 200-row blocks, means 0, 2, -2, 0. Breaks at 200, 400 and 600."""
    rng = np.random.default_rng(3)
    blocks = [rng.normal(size=(200, 4)) + mean for mean in (0.0, 2.0, -2.0, 0.0)]
    return from_numpy(np.vstack(blocks), columns=["f0", "f1", "f2", "f3"])


def _graph1_params(name: str) -> dict:
    cfg = load_config(
        _GRAPH1 / name,
        img_dir="outputs/img",
        log_dir="outputs/log",
    )
    return cfg.to_params()


@pytest.mark.slow
def test_kmeans_regimes_three_keeps_three_breaks_and_default_core_does_too() -> None:
    """``regimes: [3]`` is a k-means state count, not a two-break cap.

    ``default_core.yaml`` sets ``random_state: [42]``, so the RFF map does not
    follow the global RNG. Seed 0 still fixes any other unseeded draw.
    """
    df = _abc_return_frame()
    expected = [200, 400, 600]
    np.random.seed(0)
    kmeans = run_single_segmentation(df, _graph1_params("graph1_kmeans_dimred.yaml"))
    assert kmeans.bkpts == expected
    np.random.seed(0)
    core = run_single_segmentation(df, _graph1_params("default_core.yaml"))
    assert core.bkpts == expected


def test_dimred_regime_mismatch_skips_the_other_sweep_value() -> None:
    """K-means already drew one regime count; don't cross it with the sweep."""
    dimred = {"rank": 3, "rank_selection_method": "regimes"}
    assert _dimred_regime_mismatch(dimred, {"regimes": 2}) is True
    assert _dimred_regime_mismatch(dimred, {"regimes": 3}) is False
    assert (
        _dimred_regime_mismatch(
            {"rank": 2, "rank_selection_method": "variance"}, {"regimes": 3}
        )
        is False
    )
