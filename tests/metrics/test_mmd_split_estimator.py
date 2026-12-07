"""Default ``retrain.score.mmd_estimator`` for the Graph 2 MMD split scorer."""

from datetime import date, timedelta

import numpy as np
import polars as pl

from gulfstream.metrics.regime_scores import score_feature_regime


def _mean_shift_frame() -> pl.DataFrame:
    """Seed 0, n=80: ``f0`` steps by +2 at row 40; ``f1`` stays N(0, 1)."""
    rng = np.random.default_rng(0)
    values = rng.normal(size=(80, 2))
    values[40:, 0] += 2.0
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(80)],
            "f0": values[:, 0],
            "f1": values[:, 1],
        }
    )


def _score(**kwargs: object) -> np.ndarray:
    return score_feature_regime(
        _mean_shift_frame(),
        [],
        "mmd_split",
        n_splits=5,
        min_side=10,
        max_rows=80,
        **kwargs,
    )


def test_omitted_mmd_estimator_matches_biased_not_linear() -> None:
    omitted = _score()
    biased = _score(mmd_estimator="biased")
    linear = _score(mmd_estimator="linear")
    np.testing.assert_allclose(omitted, biased)
    assert not np.allclose(omitted, linear)
    # The mean-step column outranks the untouched column under the biased default.
    assert omitted[0, 0] > omitted[1, 0]
