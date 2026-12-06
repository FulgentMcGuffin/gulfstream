"""Markov-switching VAR(1) is the default ``ms_var`` likelihood."""

from __future__ import annotations

import numpy as np
import pytest

from gulfstream.common.config import AlgoConfig
from gulfstream.common.options import MsVarMethod
from gulfstream.detectors.regime_extras import (
    ms_var_param_generator,
    ms_var_predict_regimes,
)


def _rotation(n: int, break_at: int, seed: int) -> np.ndarray:
    """Oscillation then drift: ρ 0.95/θ 0.35, then ρ 0.97/θ 0.04."""
    rng = np.random.default_rng(seed)
    series = np.zeros((n, 2))
    series[0] = rng.normal(size=2)
    for t in range(1, n):
        rho, theta = (0.95, 0.35) if t < break_at else (0.97, 0.04)
        cosine, sine = np.cos(theta), np.sin(theta)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        series[t] = rho * (rotation @ series[t - 1]) + rng.normal(size=2)
    return series


def _correct_side(labels: np.ndarray, break_at: int) -> float:
    """Share of rows whose label matches the majority label of their true side."""
    labels = np.asarray(labels, dtype=int)
    left = int(np.bincount(labels[:break_at]).argmax())
    right = int(np.bincount(labels[break_at:]).argmax())
    if left == right:
        return float(max(break_at, len(labels) - break_at) / len(labels))
    hits = int((labels[:break_at] == left).sum() + (labels[break_at:] == right).sum())
    return hits / len(labels)


def test_default_method_is_hamilton() -> None:
    assert AlgoConfig().ms_var_method == [MsVarMethod.HAMILTON]


def test_generator_defaults_to_hamilton_and_can_select_stacked_hmm() -> None:
    base = {
        "algo": {
            "regime_detection_algorithm": ["ms_var"],
            "regimes": [2],
            "random_state": [3],
        }
    }
    assert list(ms_var_param_generator(base))[0]["ms_var_method"] == "hamilton"
    empty = {"algo": {**base["algo"], "ms_var_method": []}}
    assert list(ms_var_param_generator(empty))[0]["ms_var_method"] == "hamilton"
    selected = {"algo": {**base["algo"], "ms_var_method": ["stacked_hmm"]}}
    assert list(ms_var_param_generator(selected))[0]["ms_var_method"] == "stacked_hmm"


def test_unknown_method_is_rejected() -> None:
    series = np.zeros((12, 2))
    with pytest.raises(ValueError, match="ms_var_method"):
        ms_var_predict_regimes(series, regimes=2, ms_var_n_pc=2, ms_var_method="nope")


def test_stacked_hmm_fits_a_diagonal_gaussian_hmm(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    class _FakeHMM:
        def __init__(self, **kwargs: object) -> None:
            seen.update(kwargs)

        def fit(self, design: np.ndarray) -> _FakeHMM:
            seen["width"] = design.shape[1]
            return self

        def predict(self, design: np.ndarray) -> np.ndarray:
            return np.zeros(len(design), dtype=int)

    monkeypatch.setattr("hmmlearn.hmm.GaussianHMM", _FakeHMM)
    series = np.random.default_rng(0).normal(size=(30, 2))
    result = ms_var_predict_regimes(
        series,
        regimes=2,
        ms_var_n_pc=2,
        ms_var_lags=1,
        ms_var_method="stacked_hmm",
        random_state=0,
    )
    assert seen["covariance_type"] == "diag"
    assert seen["width"] == 4
    assert len(result.labels) == 30


def test_hamilton_does_not_fit_a_gaussian_hmm(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("hamilton must not construct GaussianHMM")

    monkeypatch.setattr("hmmlearn.hmm.GaussianHMM", _boom)
    series = np.random.default_rng(0).normal(size=(6, 2))
    result = ms_var_predict_regimes(
        series, regimes=2, ms_var_n_pc=2, random_state=0
    )
    assert len(result.labels) == 6


def test_hamilton_labels_a_rotation_change_on_the_correct_side() -> None:
    """A lag-stacked diagonal HMM cannot see this rotation; the VAR(1) can."""
    break_at = 100
    series = _rotation(200, break_at, seed=6)
    result = ms_var_predict_regimes(
        series, regimes=2, ms_var_n_pc=2, ms_var_lags=1, random_state=6
    )
    assert _correct_side(np.asarray(result.labels), break_at) >= 0.8


@pytest.mark.slow
def test_hamilton_labels_the_manual_oscillation_drift_series() -> None:
    """Manual §11.8: ρ 0.95/θ 0.35 then ρ 0.97/θ 0.04, n=600, break 300, seed 6."""
    break_at = 300
    series = _rotation(600, break_at, seed=6)
    result = ms_var_predict_regimes(
        series, regimes=2, ms_var_n_pc=2, ms_var_lags=1, random_state=6
    )
    assert _correct_side(np.asarray(result.labels), break_at) >= 0.8
