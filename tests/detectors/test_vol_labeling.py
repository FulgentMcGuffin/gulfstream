"""``vol_labeling`` selects quantile thresholds or a Gaussian-HMM Viterbi path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gulfstream.common.config import AlgoConfig, load_config
from gulfstream.common.options import VolLabeling
from gulfstream.detectors.garch_regimes import (
    garch_param_generator,
    garch_predict_regimes,
    viterbi_log_vol_labels,
)
from gulfstream.detectors.regime_extras import (
    stochastic_vol_param_generator,
    stochastic_vol_predict_regimes,
)
from gulfstream.gui.spec import ALL_SPECS
from gulfstream.gui.widgets.factory import _dependency_satisfied


def _levels(n: int = 60, seed: int = 0) -> np.ndarray:
    return np.cumsum(np.random.default_rng(seed).normal(size=n))


_VOL_CONFIGS = (
    Path(__file__).resolve().parents[2] / "config" / "graph1" / "classical_garch.yaml",
    Path(__file__).resolve().parents[2]
    / "config"
    / "graph1"
    / "classical_stochastic_vol.yaml",
)


@pytest.mark.parametrize("path", _VOL_CONFIGS, ids=["garch", "stochastic_vol"])
def test_shipped_vol_configs_load_hmm(path: Path) -> None:
    cfg = load_config(path, img_dir="outputs/img", log_dir="outputs/log")
    assert cfg.algo.vol_labeling == [VolLabeling.HMM]


def test_default_labeling_is_quantile() -> None:
    assert AlgoConfig().vol_labeling == [VolLabeling.QUANTILE]
    assert AlgoConfig(vol_labeling="hmm").vol_labeling == [VolLabeling.HMM]


def test_generators_default_to_quantile_and_can_select_hmm() -> None:
    garch = {
        "algo": {
            "regime_detection_algorithm": ["garch"],
            "regimes": [2],
            "random_state": [3],
        }
    }
    assert list(garch_param_generator(garch))[0]["vol_labeling"] == "quantile"
    empty = {"algo": {**garch["algo"], "vol_labeling": []}}
    assert list(garch_param_generator(empty))[0]["vol_labeling"] == "quantile"
    selected = {"algo": {**garch["algo"], "vol_labeling": ["hmm"]}}
    assert list(garch_param_generator(selected))[0]["vol_labeling"] == "hmm"

    sv = {
        "algo": {
            "regime_detection_algorithm": ["stochastic_vol"],
            "regimes": [2],
            "random_state": [3],
        }
    }
    assert list(stochastic_vol_param_generator(sv))[0]["vol_labeling"] == "quantile"
    both = {"algo": {**sv["algo"], "vol_labeling": ["quantile", "hmm"]}}
    assert [row["vol_labeling"] for row in stochastic_vol_param_generator(both)] == [
        "quantile",
        "hmm",
    ]


def test_unknown_labeling_is_rejected() -> None:
    series = _levels(12)
    with pytest.raises(ValueError, match="vol_labeling"):
        garch_predict_regimes(series, regimes=2, vol_labeling="nope")
    with pytest.raises(ValueError, match="vol_labeling"):
        stochastic_vol_predict_regimes(series, regimes=2, vol_labeling="nope")


def test_omitted_labeling_matches_explicit_quantile() -> None:
    series = _levels()
    omitted = stochastic_vol_predict_regimes(series, regimes=2, random_state=1)
    named = stochastic_vol_predict_regimes(
        series, regimes=2, random_state=1, vol_labeling="quantile"
    )
    assert omitted.bkpts == named.bkpts
    garch_omitted = garch_predict_regimes(series, regimes=2, random_state=1)
    garch_named = garch_predict_regimes(
        series, regimes=2, random_state=1, vol_labeling="quantile"
    )
    assert garch_omitted.bkpts == garch_named.bkpts


def test_viterbi_fits_a_univariate_gaussian_hmm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class _Model:
        def predict(self, design: np.ndarray) -> np.ndarray:
            captured["predict_shape"] = design.shape
            return np.zeros(len(design), dtype=int)

    def _fake(design: np.ndarray, **kwargs: object) -> _Model:
        captured["design"] = design
        captured["kwargs"] = kwargs
        return _Model()

    monkeypatch.setattr("gulfstream.detectors.hmm.fit_best_gaussian_hmm", _fake)
    labels = viterbi_log_vol_labels(np.log(np.linspace(1.0, 2.0, 12)), 2, 7)
    design = captured["design"]
    kwargs = captured["kwargs"]
    assert isinstance(design, np.ndarray)
    assert design.shape == (12, 1)
    assert isinstance(kwargs, dict)
    assert kwargs["n_components"] == 2
    assert kwargs["covariance_type"] == "diag"
    assert kwargs["random_state"] == 7
    assert captured["predict_shape"] == (12, 1)
    assert len(labels) == 12


def test_hmm_viterbi_is_dwell_smoothed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _flicker(
        log_sigma: np.ndarray, n_states: int, random_state: int | None
    ) -> np.ndarray:
        labels = np.zeros(len(log_sigma), dtype=int)
        labels[30:35] = 1
        assert n_states == 3
        assert random_state == 0
        return labels

    monkeypatch.setattr(
        "gulfstream.detectors.garch_regimes.viterbi_log_vol_labels", _flicker
    )
    monkeypatch.setattr(
        "gulfstream.detectors.regime_extras.viterbi_log_vol_labels", _flicker
    )
    series = _levels(80)
    garch = garch_predict_regimes(
        series, regimes=3, vol_labeling="hmm", garch_min_dwell=10, random_state=0
    )
    sv = stochastic_vol_predict_regimes(
        series, regimes=3, vol_labeling="hmm", sv_min_dwell=10, random_state=0
    )
    assert garch.bkpts == []
    assert sv.bkpts == []


def _calm_stressed_calm(n: int = 900, seed: int = 43) -> np.ndarray:
    """Price levels whose increments have volatility ×3 on rows 300:600."""
    rng = np.random.default_rng(seed)
    scale = np.ones(n)
    scale[300:600] *= 3.0
    return np.cumsum(rng.normal(size=n) * scale)


def _assert_stress_edges(bkpts: list[int]) -> None:
    """Exactly two breaks, one within 20 rows of 300 and one of 600."""
    assert len(bkpts) == 2
    assert abs(bkpts[0] - 300) <= 20
    assert abs(bkpts[1] - 600) <= 20


@pytest.mark.slow
def test_hmm_breaks_track_the_calm_stressed_calm_edges() -> None:
    """Two-state HMM labeling recovers the unequal calm/stress/calm blocks.

    Quantile cuts assume equal regime sizes, so they chatter. The plan's
    quoted quantile list is not what this series returns under the current
    dwell smoother.
    """
    series = _calm_stressed_calm()
    garch = garch_predict_regimes(
        series, regimes=2, random_state=43, vol_labeling="hmm"
    )
    stochastic = stochastic_vol_predict_regimes(
        series, regimes=2, random_state=43, vol_labeling="hmm", sv_window=20
    )
    _assert_stress_edges(list(garch.bkpts))
    _assert_stress_edges(list(stochastic.bkpts))


def test_field_shows_for_garch_and_stochastic_vol() -> None:
    spec = next(item for item in ALL_SPECS if item.path == "algo.vol_labeling")
    assert _dependency_satisfied(spec, ["garch"])
    assert _dependency_satisfied(spec, ["stochastic_vol"])
    assert not _dependency_satisfied(spec, ["hmm"])
    assert _dependency_satisfied(spec, ["kmeans", "garch"])
