"""Sticky HDP-HMM retries a non-positive-definite covariance before giving up."""

from __future__ import annotations

import numpy as np
import pytest

from gulfstream.common.results import AlgoResults
from gulfstream.detectors import CLASSICAL_METHODS
from gulfstream.detectors import sticky_hdp_hmm as hdp
from gulfstream.pipelines.classical import run_classical_algo


class _ScriptedHMM:
    """Stand-in for ``GaussianHMM``. ``fit`` fails until ``succeed_at`` attempts."""

    calls: list[tuple[int, float]] = []
    succeed_at: int | None = None
    error: BaseException | None = None
    predict_errors_remaining: int = 0

    def __init__(
        self,
        *,
        n_components: int,
        n_iter: int,
        covariance_type: str,
        min_covar: float,
        init_params: str,
        params: str,
        random_state: int | None,
    ) -> None:
        self.n_components = n_components
        self.min_covar = min_covar
        self.means_ = np.zeros((n_components, 2))
        _ScriptedHMM.calls.append((n_components, float(min_covar)))

    def fit(self, X: np.ndarray) -> _ScriptedHMM:
        attempt = len(_ScriptedHMM.calls)
        succeed_at = _ScriptedHMM.succeed_at
        if succeed_at is None or attempt < succeed_at:
            error = _ScriptedHMM.error
            raise (
                error
                if error is not None
                else ValueError(
                    "component 0 of 'full' covars must be symmetric, positive-definite"
                )
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if _ScriptedHMM.predict_errors_remaining > 0:
            _ScriptedHMM.predict_errors_remaining -= 1
            raise ValueError("'covars' must be symmetric, positive-definite")
        return np.zeros(len(X), dtype=int)


def _patch_hmm(monkeypatch: pytest.MonkeyPatch) -> None:
    _ScriptedHMM.calls = []
    _ScriptedHMM.succeed_at = None
    _ScriptedHMM.error = None
    _ScriptedHMM.predict_errors_remaining = 0
    monkeypatch.setattr(hdp.hmm, "GaussianHMM", _ScriptedHMM)


def _frame() -> np.ndarray:
    return np.zeros((12, 2))


def test_npd_raises_min_covar_tenfold_then_halves_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_hmm(monkeypatch)
    _ScriptedHMM.succeed_at = 3

    result = hdp.sticky_hdp_hmm_predict_regimes(
        _frame(), hdp_max_states=8, hmm_n_iter=5, random_state=0
    )

    components = [k for k, _ in _ScriptedHMM.calls]
    covars = [c for _, c in _ScriptedHMM.calls]
    assert components == [8, 8, 4]
    assert covars[0] == pytest.approx(1e-2)
    assert covars[1] == pytest.approx(1e-1)
    assert covars[2] == pytest.approx(1e-1)
    assert result.params == {
        "hdp_retries": [
            {
                "action": "raise_min_covar",
                "min_covar": pytest.approx(0.1),
                "hdp_max_states": 8,
            },
            {
                "action": "halve_hdp_max_states",
                "min_covar": pytest.approx(0.1),
                "hdp_max_states": 4,
            },
        ],
        "hdp_min_covar": pytest.approx(0.1),
        "hdp_max_states": 4,
    }
    assert result.labels is not None
    assert len(result.labels) == 12


def test_first_fit_records_no_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_hmm(monkeypatch)
    _ScriptedHMM.succeed_at = 1

    result = hdp.sticky_hdp_hmm_predict_regimes(
        _frame(), hdp_max_states=8, hmm_n_iter=5, random_state=0
    )

    assert len(_ScriptedHMM.calls) == 1
    assert _ScriptedHMM.calls[0][0] == 8
    assert _ScriptedHMM.calls[0][1] == pytest.approx(1e-2)
    assert result.params is not None
    assert result.params["hdp_retries"] == []
    assert result.params["hdp_min_covar"] == pytest.approx(1e-2)
    assert result.params["hdp_max_states"] == 8


def test_predict_npd_raises_min_covar_and_refits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decode-time covariance error is the same retry as a fit-time one."""
    _patch_hmm(monkeypatch)
    _ScriptedHMM.succeed_at = 1
    _ScriptedHMM.predict_errors_remaining = 1

    result = hdp.sticky_hdp_hmm_predict_regimes(
        _frame(), hdp_max_states=8, hmm_n_iter=5, random_state=0
    )

    assert [k for k, _ in _ScriptedHMM.calls] == [8, 8]
    assert _ScriptedHMM.calls[1][1] == pytest.approx(0.1)
    assert result.params is not None
    assert result.params["hdp_retries"][0]["action"] == "raise_min_covar"
    assert result.params["hdp_max_states"] == 8
    assert len(result.labels) == 12


def test_unrelated_fit_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_hmm(monkeypatch)
    _ScriptedHMM.error = ValueError("n_components must be a positive integer")

    with pytest.raises(ValueError, match="positive integer"):
        hdp.sticky_hdp_hmm_predict_regimes(
            _frame(), hdp_max_states=8, hmm_n_iter=5, random_state=0
        )

    assert len(_ScriptedHMM.calls) == 1


def test_retries_stop_at_two_states(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_hmm(monkeypatch)

    with pytest.raises(ValueError, match="positive-definite"):
        hdp.sticky_hdp_hmm_predict_regimes(
            _frame(), hdp_max_states=8, hmm_n_iter=5, random_state=0
        )

    assert [k for k, _ in _ScriptedHMM.calls] == [8, 8, 4, 2]


def test_run_classical_algo_keeps_hdp_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = {
        "hdp_retries": [
            {"action": "raise_min_covar", "min_covar": 0.1, "hdp_max_states": 8}
        ],
        "hdp_min_covar": 0.1,
        "hdp_max_states": 4,
    }

    def handler(df: np.ndarray, **kwargs: object) -> AlgoResults:
        return AlgoResults(bkpts=[], labels=[0], params=recorded)

    monkeypatch.setitem(CLASSICAL_METHODS, "sticky_hdp_hmm", handler)
    params = {
        "algo": {"hdp_max_states": 8, "regime_detection_algorithm": "sticky_hdp_hmm"}
    }
    res = run_classical_algo("sticky_hdp_hmm", _frame(), params)

    assert res.params is params
    assert params["algo"]["hdp_max_states"] == 8
    assert params["algo"]["hdp_max_states_fit"] == 4
    assert params["algo"]["hdp_min_covar"] == 0.1
    assert params["algo"]["hdp_retries"] == recorded["hdp_retries"]
