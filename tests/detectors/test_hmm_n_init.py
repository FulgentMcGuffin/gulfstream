"""Gaussian HMM restarts use seed ``random_state + i`` and keep the highest score."""

from __future__ import annotations

from datetime import date, timedelta

import hmmlearn.hmm as hmmlearn_hmm
import numpy as np
import polars as pl
import pytest

from gulfstream.common import frames, utils
from gulfstream.common.config import AlgoConfig
from gulfstream.detection.postprocess import algo_results_to_segment
from gulfstream.detection.time_index import convert_results
from gulfstream.detectors import hmm as hmm_det
from gulfstream.dimred.model_based.hmm import _hmm_dimred


class _FakeHMM:
    """Records constructor seeds. ``score`` increases with the seed."""

    built: list[_FakeHMM] = []
    predicted: list[int | None] = []

    def __init__(
        self,
        *,
        n_components: int,
        n_iter: int,
        covariance_type: str,
        min_covar: float,
        random_state: int | None,
    ) -> None:
        self.n_components = n_components
        self.n_iter = n_iter
        self.covariance_type = covariance_type
        self.min_covar = min_covar
        self.random_state = random_state
        _FakeHMM.built.append(self)

    def fit(self, X: np.ndarray) -> _FakeHMM:
        self.n_rows = len(X)
        return self

    def score(self, X: np.ndarray) -> float:
        if self.random_state is None:
            return 0.0
        return float(self.random_state)

    def predict(self, X: np.ndarray) -> np.ndarray:
        _FakeHMM.predicted.append(self.random_state)
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        _FakeHMM.predicted.append(self.random_state)
        probs = np.full((len(X), self.n_components), 0.1)
        probs[:, 0] = 0.9
        return probs


def _frame(n: int = 4) -> pl.DataFrame:
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": [float(i % 2) for i in range(n)],
            "f1": [float((i + 1) % 2) for i in range(n)],
        }
    )


def _patch(monkeypatch) -> type[_FakeHMM]:
    _FakeHMM.built = []
    _FakeHMM.predicted = []
    monkeypatch.setattr(hmm_det.hmm, "GaussianHMM", _FakeHMM)
    return _FakeHMM


def test_default_init_is_one_unseeded_fit(monkeypatch) -> None:
    fake = _patch(monkeypatch)
    hmm_det.gaussian_hmm_predict_regimes(_frame(), regimes=2)
    assert [model.random_state for model in fake.built] == [None]
    assert fake.predicted == [None]


def test_restarts_use_base_plus_offset_and_keep_highest_score(monkeypatch) -> None:
    fake = _patch(monkeypatch)
    hmm_det.gaussian_hmm_predict_regimes(
        _frame(), regimes=2, hmm_n_init=2, random_state=10
    )
    assert [model.random_state for model in fake.built] == [10, 11]
    assert fake.predicted == [11]


def test_omitted_seed_with_several_restarts_starts_at_zero(monkeypatch) -> None:
    fake = _patch(monkeypatch)
    hmm_det.gaussian_hmm_predict_regimes(_frame(), regimes=2, hmm_n_init=3)
    assert [model.random_state for model in fake.built] == [0, 1, 2]
    assert fake.predicted == [2]


def test_dimred_keeps_the_same_highest_scoring_restart(monkeypatch) -> None:
    fake = _patch(monkeypatch)
    result = _hmm_dimred(_frame(), regimes=2, hmm_n_init=2, random_state=10)
    assert [model.random_state for model in fake.built] == [10, 11]
    assert fake.predicted == [11]
    assert result.df.height == 4
    assert [col for col in result.df.columns if col.startswith("hmm_")] == [
        "hmm_0",
        "hmm_1",
    ]
    assert result.model is fake.built[1]


def test_param_generator_defaults_to_one_unseeded_start() -> None:
    params = {"algo": {"regimes": [3], "hmm_emissions": ["gaussian"]}}
    combos = list(hmm_det.gaussian_hmm_param_generator(params))
    assert combos == [
        {
            "regime_detection_algorithm": "hmm",
            "hmm_emissions": "gaussian",
            "regimes": 3,
            "hmm_n_iter": 100,
            "hmm_n_init": 1,
            "random_state": None,
        }
    ]


def test_empty_hmm_n_init_means_one_start() -> None:
    assert AlgoConfig().hmm_n_init == []
    params = {
        "algo": {
            "regimes": [2],
            "hmm_emissions": ["gaussian"],
            "hmm_n_init": [],
            "random_state": [4],
        }
    }
    combos = list(hmm_det.gaussian_hmm_param_generator(params))
    assert len(combos) == 1
    assert combos[0]["hmm_n_init"] == 1
    assert combos[0]["random_state"] == 4


def test_validator_rejects_non_positive_hmm_n_init() -> None:
    assert (
        hmm_det.gaussian_hmm_input_validator(
            {"regimes": [2], "hmm_n_init": [0], "hmm_emissions": ["gaussian"]}
        )
        is False
    )
    assert (
        hmm_det.gaussian_hmm_input_validator(
            {"regimes": [2], "hmm_n_init": [1], "hmm_emissions": ["gaussian"]}
        )
        is True
    )


def test_single_unseeded_fit_matches_historical_gaussian_hmm() -> None:
    """``hmm_n_init`` 1 and no seed is one ``GaussianHMM`` fit on the global RNG."""
    rng = np.random.default_rng(0)
    n = 40
    values = np.concatenate([rng.normal(0.0, 0.2, n), rng.normal(2.0, 0.2, n)])
    frame = _frame(2 * n)
    frame = frame.with_columns(pl.Series("f0", values))
    X = frames.to_numpy(frame)

    np.random.seed(0)
    direct = hmmlearn_hmm.GaussianHMM(
        n_components=2, n_iter=25, covariance_type="full", min_covar=1e-2
    )
    direct.fit(X)
    direct_labels = utils._map_labels_to_ordered_integers(direct.predict(X))

    np.random.seed(0)
    result = hmm_det.gaussian_hmm_predict_regimes(
        frame, regimes=2, hmm_n_iter=25, hmm_n_init=1
    )
    assert result.labels == direct_labels


def _figure_11_1_frame() -> pl.DataFrame:
    """A→B→A→C series from manual Figure 11.1.

    700 rows, ``default_rng(41)``, σ 0.8, true breaks at 200, 350 and 500.
    Means sit on an equilateral triangle of side 1.6. A side of 0.8 (one σ)
    leaves the highest 3-state likelihood with five breaks, so five restarts
    cannot return three. Side 1.6 is the separation whose k-means flicker
    (314 breaks, ``random_state`` 0) matches the manual's 312.
    """
    rng = np.random.default_rng(41)
    side = 1.6
    means = np.array([[0.0, 0.0], [side, 0.0], [side / 2.0, side * np.sqrt(3) / 2.0]])
    segments = ((0, 200, 0), (200, 350, 1), (350, 500, 0), (500, 700, 2))
    values = np.zeros((700, 2))
    for start, end, state in segments:
        values[start:end] = rng.normal(0.0, 0.8, size=(end - start, 2)) + means[state]
    origin = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [origin + timedelta(days=i) for i in range(700)],
            "f0": values[:, 0],
            "f1": values[:, 1],
        }
    )


@pytest.mark.slow
def test_five_restarts_find_three_breaks_on_figure_11_1() -> None:
    """``hmm_n_init`` 5 returns three breaks on Figure 11.1 for 10 base seeds."""
    frame = _figure_11_1_frame()
    for base in range(10):
        result = hmm_det.gaussian_hmm_predict_regimes(
            frame, regimes=3, hmm_n_init=5, random_state=base
        )
        assert result.bkpts == [199, 349, 499]


@pytest.mark.slow
def test_figure_11_1_hmm_reuses_state_label_for_both_a_periods() -> None:
    """Both A stretches share one HMM state id; run ids stay contiguous.

    True A is rows ``[0, 200)`` and ``[350, 500)``. Five restarts place the
    edges at 199, 349 and 499, so the compared stretches are ``[0, 199)``
    and ``[349, 499)``.
    """
    frame = _figure_11_1_frame()
    raw = hmm_det.gaussian_hmm_predict_regimes(
        frame, regimes=3, hmm_n_init=5, random_state=0
    )
    segment = algo_results_to_segment(convert_results(raw, frame.height))
    states = segment.state_labels
    assert states is not None
    first_a = states[0:199]
    second_a = states[349:499]
    assert len(set(first_a)) == 1
    assert set(second_a) == set(first_a)
    assert segment.labels is not None
    assert segment.labels[0] != segment.labels[349]


def test_seeded_restarts_repeat() -> None:
    rng = np.random.default_rng(1)
    n = 40
    values = np.concatenate([rng.normal(0.0, 0.2, n), rng.normal(2.0, 0.2, n)])
    frame = _frame(2 * n).with_columns(pl.Series("f0", values))
    kwargs = {"regimes": 2, "hmm_n_iter": 25, "hmm_n_init": 2, "random_state": 3}
    first = hmm_det.gaussian_hmm_predict_regimes(frame, **kwargs)
    second = hmm_det.gaussian_hmm_predict_regimes(frame, **kwargs)
    assert first.labels == second.labels
    assert first.bkpts == second.bkpts
