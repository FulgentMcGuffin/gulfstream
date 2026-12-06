"""``hdp_fix_transitions`` holds the sticky transition prior during EM."""

from __future__ import annotations

import numpy as np
import pytest

from gulfstream.common.config import AlgoConfig
from gulfstream.detectors import sticky_hdp_hmm as hdp


def _series() -> np.ndarray:
    rng = np.random.default_rng(0)
    left = rng.normal(0.0, 0.3, size=(30, 2))
    right = rng.normal(3.0, 0.3, size=(30, 2))
    return np.vstack([left, right])


def _capture(monkeypatch: pytest.MonkeyPatch) -> dict:
    seen: dict = {}
    real = hdp.hmm.GaussianHMM

    class _RecordingHMM(real):
        def fit(self, X, lengths=None):
            seen["params"] = self.params
            seen["before"] = np.array(self.transmat_, copy=True)
            fitted = super().fit(X, lengths)
            seen["after"] = np.array(self.transmat_, copy=True)
            return fitted

    monkeypatch.setattr(hdp.hmm, "GaussianHMM", _RecordingHMM)
    return seen


def test_default_em_still_updates_the_transition_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _capture(monkeypatch)
    hdp.sticky_hdp_hmm_predict_regimes(
        _series(), hdp_max_states=2, hmm_n_iter=5, random_state=0
    )
    assert seen["params"] == "stmc"
    assert not np.array_equal(seen["before"], seen["after"])


def test_explicit_false_matches_the_omitted_flag() -> None:
    kwargs = {"hdp_max_states": 2, "hmm_n_iter": 5, "random_state": 0}
    omitted = hdp.sticky_hdp_hmm_predict_regimes(_series(), **kwargs)
    explicit = hdp.sticky_hdp_hmm_predict_regimes(
        _series(), hdp_fix_transitions=False, **kwargs
    )
    assert explicit.bkpts == omitted.bkpts
    assert explicit.labels == omitted.labels


def test_true_holds_the_sticky_prior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _capture(monkeypatch)
    hdp.sticky_hdp_hmm_predict_regimes(
        _series(),
        hdp_max_states=2,
        hmm_n_iter=5,
        random_state=0,
        hdp_fix_transitions=True,
    )
    assert seen["params"] == "smc"
    np.testing.assert_array_equal(seen["before"], seen["after"])


def test_generator_defaults_the_flag_off_and_yields_an_explicit_true() -> None:
    base = {
        "algo": {
            "regime_detection_algorithm": ["sticky_hdp_hmm"],
            "hdp_max_states": [2],
            "hmm_n_iter": [5],
            "random_state": [0],
        }
    }
    omitted = list(hdp.sticky_hdp_hmm_param_generator(base))
    assert len(omitted) == 1
    assert omitted[0]["hdp_fix_transitions"] is False

    flagged = {
        "algo": {**base["algo"], "hdp_fix_transitions": [True]},
    }
    yielded = list(hdp.sticky_hdp_hmm_param_generator(flagged))
    assert yielded[0]["hdp_fix_transitions"] is True


def test_config_default_is_false() -> None:
    assert AlgoConfig().hdp_fix_transitions == [False]
