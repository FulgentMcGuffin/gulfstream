"""Markov-switching VAR(1) is the default ``ms_var`` likelihood."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from gulfstream.common.config import AlgoConfig
from gulfstream.common.options import MsVarMethod
from gulfstream.detectors.ms_var import MsVarFit, _spd, fit_hamilton_ms_var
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


def test_stacked_hmm_fits_a_diagonal_gaussian_hmm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    result = ms_var_predict_regimes(series, regimes=2, ms_var_n_pc=2, random_state=0)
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


def _two_state_path(n: int, seed: int) -> np.ndarray:
    """Two-state MS-VAR(1): stay 0.98 (state 0) and 0.95 (state 1)."""
    rng = np.random.default_rng(seed)
    trans = np.array([[0.98, 0.02], [0.05, 0.95]])
    intercepts = np.array([[0.0, 0.0], [1.0, -1.0]])
    coefs = np.array([0.5 * np.eye(2), -0.3 * np.eye(2)])
    scales = np.array([1.0, 0.5])
    series = np.zeros((n, 2))
    state = 0
    for t in range(1, n):
        state = rng.choice(2, p=trans[state])
        mean = intercepts[state] + coefs[state] @ series[t - 1]
        series[t] = mean + np.sqrt(scales[state]) * rng.normal(size=2)
    return series


def _forward_filter_last(obs: np.ndarray, lag: np.ndarray, fit: MsVarFit) -> np.ndarray:
    """Hamilton filter over the same parameters; returns the last filtered row."""
    log_eta = np.column_stack(
        [
            multivariate_normal.logpdf(
                obs - (fit.intercepts[s] + lag @ fit.coefficients[s].T),
                mean=np.zeros(obs.shape[1]),
                cov=_spd(fit.covariances[s]),
            )
            for s in range(fit.transitions.shape[0])
        ]
    )
    prob = np.full(fit.transitions.shape[0], 1.0 / fit.transitions.shape[0])
    for t in range(obs.shape[0]):
        if t > 0:
            prob = prob @ fit.transitions
        joint = prob * np.exp(log_eta[t] - log_eta[t].max())
        prob = joint / joint.sum()
    return prob


@pytest.mark.slow
def test_last_probabilities_match_direct_forward_filter() -> None:
    """Last row equals a direct Hamilton filter under the returned params, to 1e-10."""
    series = _two_state_path(600, seed=0)
    fit = fit_hamilton_ms_var(series, 2, random_state=0)
    assert fit.last_probabilities is not None
    assert fit.last_probabilities.sum() == pytest.approx(1.0, abs=1e-12)
    direct = _forward_filter_last(series[1:], series[:-1], fit)
    np.testing.assert_allclose(fit.last_probabilities, direct, atol=1e-10)


def test_export_flag_defaults_off() -> None:
    assert AlgoConfig().ms_var_export_model == [False]
    base = {"algo": {"regime_detection_algorithm": ["ms_var"], "regimes": [2]}}
    assert list(ms_var_param_generator(base))[0]["ms_var_export_model"] is False


def test_export_on_short_series_is_a_fallback_with_no_matrix() -> None:
    series = np.random.default_rng(0).normal(size=(6, 2))
    model = ms_var_predict_regimes(
        series, regimes=2, ms_var_n_pc=2, ms_var_export_model=True
    ).regime_model
    assert model is not None
    assert model["fallback"] is True
    assert model["transitions"] is None
    assert model["last_probabilities"] is None


@pytest.mark.slow
def test_export_model_recovers_planted_stay_probabilities() -> None:
    """Flag off leaves labels unchanged. Flag on: rows sum to 1, state_ids match labels, stay within 0.03."""
    series = _two_state_path(600, seed=0)
    off = ms_var_predict_regimes(series, regimes=2, ms_var_n_pc=2, random_state=0)
    on = ms_var_predict_regimes(
        series, regimes=2, ms_var_n_pc=2, random_state=0, ms_var_export_model=True
    )
    assert off.regime_model is None
    assert on.labels == off.labels and on.bkpts == off.bkpts
    model = on.regime_model
    assert model is not None and model["fallback"] is False
    trans = np.asarray(model["transitions"])
    np.testing.assert_allclose(trans.sum(axis=1), 1.0, atol=1e-12)
    assert set(model["state_ids"]) == set(on.labels)
    for i, sid in enumerate(model["state_ids"]):
        coef = np.trace(np.asarray(model["coefficients"][i])) / 2
        planted = 0.98 if coef > 0.1 else 0.95  # planted coef 0.5 → stay 0.98
        assert abs(trans[i, i] - planted) <= 0.03, (sid, trans[i, i], planted)
