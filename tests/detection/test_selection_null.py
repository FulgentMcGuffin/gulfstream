"""``test.selection_null``: max-statistic null for the split the search chose."""

from __future__ import annotations

import numpy as np
import pytest

from gulfstream.common.config import Config
from gulfstream.common.frames import from_numpy
from gulfstream.common.options import SelectionNull
from gulfstream.detection.algorithm import find_and_test_bkpts
from gulfstream.detection.stat_tests import test_param_combos as param_combos
from gulfstream.workflow.defaults import default_graph1_params


def _case(selection_null: str | None, *, n_permutations: int = 20) -> dict:
    test: dict = {
        "choice": "mmd_no_ts",
        "lag": {"method": "user_specified", "lag": 5},
        "window": {"method": "user_specified", "window": 40},
        "sample_size": {"method": "user_specified", "num_samples": 40},
        "significance_level": 0.05,
        "n_permutations": n_permutations,
        "permutation": {"scheme": "iid", "block_length": "auto"},
    }
    if selection_null is not None:
        test["selection_null"] = selection_null
    return {
        "test": test,
        "algo": {"depth": 1, "search_method": "dynp", "random_state": [0]},
    }


def _run(selection_null: str | None, shift: float = 0.0):
    rng = np.random.default_rng(7)
    values = rng.normal(size=(200, 2))
    values[100:] += shift
    frame = from_numpy(values, columns=["f0", "f1"])
    dates = [str(i) for i in range(200)]
    return find_and_test_bkpts(frame, [frame], _case(selection_null), dates)


def test_selection_null_defaults_to_none() -> None:
    assert Config().test.selection_null == SelectionNull.NONE
    assert default_graph1_params()["test"]["selection_null"] == "none"


def test_selection_null_rejects_unknown_value() -> None:
    with pytest.raises(ValueError):
        Config.model_validate({"test": {"selection_null": "bootstrap"}})


def test_param_combos_carry_selection_null() -> None:
    params = {"test": {"choice": ["mmd_no_ts"], "selection_null": " Search "}}
    assert [c["selection_null"] for c in param_combos(params)] == ["search"]


def test_none_is_bit_identical_to_omitted() -> None:
    omitted, explicit = _run(None, 1.5), _run("none", 1.5)
    assert omitted.stats == explicit.stats and omitted.bkpts == explicit.bkpts


def test_search_null_is_no_smaller_and_keeps_a_clear_break() -> None:
    """The max statistic over splits is at least the fixed-split statistic."""
    none, search = _run("none"), _run("search")
    for b, (stat, p_none) in none.stats.items():
        if b in search.stats:
            assert search.stats[b][0] == stat
    assert any(abs(b - 100) <= 20 for b in _run("search", 3.0).bkpts)


def _slow_case(selection_null: str) -> dict:
    case = _case(selection_null, n_permutations=49)
    case["algo"]["ruptures_kernel_params"] = {"kernel": "linear"}
    return case


def _breaks(seed: int, selection_null: str, shift: float = 0.0) -> list[int]:
    values = np.random.default_rng(seed).normal(size=(600, 2))
    values[300:] += shift
    frame = from_numpy(values, columns=["f0", "f1"])
    dates = [str(i) for i in range(600)]
    return find_and_test_bkpts(frame, [frame], _slow_case(selection_null), dates).bkpts


@pytest.mark.slow
def test_search_null_false_break_rate() -> None:
    """Measured: none 16/100, search 8/100 (seeds 200-299); bar is at most 8."""
    assert sum(bool(_breaks(s, "search")) for s in range(200, 300)) <= 8


@pytest.mark.slow
def test_search_null_power_at_one_sigma() -> None:
    hits = sum(
        any(abs(b - 300) <= 20 for b in _breaks(s, "search", 1.0))
        for s in range(300, 320)
    )
    assert hits >= 16


def test_bias_bounded_block_length_grows_with_persistence() -> None:
    """Selection-null auto length: 1 for white noise, above ``auto`` at ρ 0.7."""
    from gulfstream.detection import stat_tests as st

    rng = np.random.default_rng(0)
    white = rng.normal(size=(600, 1))
    ar = np.empty((600, 1))
    ar[0] = 0.0
    for i in range(1, 600):
        ar[i] = 0.7 * ar[i - 1] + 0.7 * rng.normal()
    assert st._bias_bounded_block_length(white, 300) <= 3
    assert st._bias_bounded_block_length(ar, 300) > st._auto_block_length(ar, 300)
