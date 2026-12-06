"""``test.multiple_testing`` filters accepted breakpoints with Benjamini–Hochberg."""

from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest
from pydantic import ValidationError

from gulfstream.common.config import Config
from gulfstream.common.options import MultipleTesting
from gulfstream.detection.algorithm import find_and_test_bkpts
from gulfstream.detection.stat_tests import test_param_combos as param_combos
from gulfstream.workflow.defaults import default_graph1_params

_N = 80
_CANDIDATES = [20, 30, 40, 50]


def test_multiple_testing_defaults_to_none() -> None:
    cfg = Config.model_validate({})
    assert cfg.test.multiple_testing == MultipleTesting.NONE
    dumped = cfg.to_params()["test"]["multiple_testing"]
    assert dumped == "none"
    assert default_graph1_params()["test"]["multiple_testing"] == "none"


def test_multiple_testing_accepts_bh_with_surrounding_space() -> None:
    cfg = Config.model_validate({"test": {"multiple_testing": " BH "}})
    assert cfg.test.multiple_testing == MultipleTesting.BH


def test_multiple_testing_rejects_unknown_method() -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({"test": {"multiple_testing": "bonferroni"}})


def test_param_combos_carry_multiple_testing_on_every_combo() -> None:
    params = {
        "test": {
            "choice": ["mmd_no_ts", "energy_distance"],
            "lag": [{}],
            "window": [{}],
            "sample_size": [{}],
            "significance_level": [0.05, 0.01],
            "multiple_testing": "bh",
        }
    }
    combos = list(param_combos(params))
    assert len(combos) == 4
    assert all(combo["multiple_testing"] == "bh" for combo in combos)


def test_param_combos_default_multiple_testing_when_omitted() -> None:
    combos = list(
        param_combos(
            {
                "test": {
                    "choice": ["mmd_no_ts"],
                    "significance_level": [0.05],
                }
            }
        )
    )
    assert combos[0]["multiple_testing"] == "none"


def _frame() -> pl.DataFrame:
    return pl.DataFrame({"f0": [0.0] * _N, "f1": [0.0] * _N})


def _case(mode: str | None) -> dict:
    test = {
        "choice": "mmd_no_ts",
        "significance_level": 0.05,
        "lag": {"method": "user_specified", "lag": 1},
        "window": {"method": "user_specified", "window": 10},
        "sample_size": {"method": "user_specified", "num_samples": 10},
    }
    if mode is not None:
        test["multiple_testing"] = mode
    return {"test": test, "algo": {"depth": 1}}


def _patch_search(monkeypatch: pytest.MonkeyPatch, pvalues: dict[int, float]) -> None:
    def candidates(*_args, **_kwargs) -> list[int]:
        return list(pvalues)

    def hyp(*_args, **_kwargs) -> SimpleNamespace:
        return SimpleNamespace(lag=None, window=None, sample_size=None)

    def test_one(_df, bkpt, _params, mapped_df=None) -> tuple[float, float, bool]:
        p_value = pvalues[int(bkpt)]
        return 1.0, p_value, p_value < 0.05

    monkeypatch.setattr(
        "gulfstream.detection.algorithm.candidate_breakpoints", candidates
    )
    monkeypatch.setattr(
        "gulfstream.detection.algorithm.hyperparameter_selection.select_hyperparameters",
        hyp,
    )
    monkeypatch.setattr(
        "gulfstream.detection.algorithm.bkpt_stat_tests.test_breakpoint",
        test_one,
    )


def test_none_keeps_the_best_individually_accepted_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pvalues = {loc: 0.04 for loc in _CANDIDATES}
    _patch_search(monkeypatch, pvalues)
    result = find_and_test_bkpts(
        _frame(),
        [_frame()],
        _case("none"),
        [str(i) for i in range(_N)],
    )
    assert result.bkpts == [20]
    assert 20 not in result.invalid_bkpts


def test_omitted_multiple_testing_matches_none(monkeypatch: pytest.MonkeyPatch) -> None:
    pvalues = {loc: 0.04 for loc in _CANDIDATES}
    _patch_search(monkeypatch, pvalues)
    omitted = find_and_test_bkpts(
        _frame(),
        [_frame()],
        _case(None),
        [str(i) for i in range(_N)],
    )
    explicit = find_and_test_bkpts(
        _frame(),
        [_frame()],
        _case("none"),
        [str(i) for i in range(_N)],
    )
    assert omitted.bkpts == explicit.bkpts == [20]
    assert omitted.invalid_bkpts == explicit.invalid_bkpts


def test_bh_moves_candidates_that_fail_fdr_to_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A marginal p=0.04 among three nulls fails BH (rank-1 threshold 0.0125)."""
    pvalues = {20: 0.04, 30: 0.20, 40: 0.40, 50: 0.80}
    _patch_search(monkeypatch, pvalues)
    result = find_and_test_bkpts(
        _frame(),
        [_frame()],
        _case("bh"),
        [str(i) for i in range(_N)],
    )
    assert result.bkpts == []
    assert 20 in result.invalid_bkpts
    assert result.labels == [0] * _N


def _recorded_permutation_count(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    *,
    n_permutations: int | None = None,
) -> object:
    seen: list[object] = []

    def candidates(*_args, **_kwargs) -> list[int]:
        return [40]

    def hyp(*_args, **_kwargs) -> SimpleNamespace:
        return SimpleNamespace(lag=None, window=None, sample_size=None)

    def test_one(_df, _bkpt, params, mapped_df=None) -> tuple[float, float, bool]:
        seen.append(params.get("n_permutations"))
        return 1.0, 0.5, False

    monkeypatch.setattr(
        "gulfstream.detection.algorithm.candidate_breakpoints", candidates
    )
    monkeypatch.setattr(
        "gulfstream.detection.algorithm.hyperparameter_selection.select_hyperparameters",
        hyp,
    )
    monkeypatch.setattr(
        "gulfstream.detection.algorithm.bkpt_stat_tests.test_breakpoint",
        test_one,
    )
    case = _case(mode)
    case["algo"]["depth"] = 2
    if n_permutations is not None:
        case["test"]["n_permutations"] = n_permutations
    find_and_test_bkpts(
        _frame(),
        [_frame()],
        case,
        [str(i) for i in range(_N)],
    )
    assert len(seen) == 1
    return seen[0]


def test_bh_depth2_unset_count_meets_rank1_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Depth 2 tests at most 3 candidates; unset N becomes ceil(3/0.05)-1 = 59."""
    assert _recorded_permutation_count(monkeypatch, "bh") == 59


def test_bh_leaves_an_explicit_permutation_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _recorded_permutation_count(monkeypatch, "bh", n_permutations=40) == 40


def test_none_does_not_rewrite_the_permutation_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _recorded_permutation_count(monkeypatch, "none") is None


def test_bh_keeps_a_single_clear_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_search(monkeypatch, {40: 0.01})
    result = find_and_test_bkpts(
        _frame(),
        [_frame()],
        _case("bh"),
        [str(i) for i in range(_N)],
    )
    assert result.bkpts == [40]
    assert 40 not in result.invalid_bkpts
