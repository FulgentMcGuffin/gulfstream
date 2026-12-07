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


def _figure_12_2_frame() -> pl.DataFrame:
    """One 300-day regime from manual Figure 12.2 (seed 0).

    Four panel columns share a factor (idiosyncratic scale 0.3). ``decoupled``
    leaves that factor at row 150. ``iid`` is N(0, 1). ``random_walk`` is a
    slow cumsum (increment scale 0.14). ``mean_step`` jumps by +1.25 at row
    150. ``volatility`` doubles from that row. ``outliers`` multiplies six
    rows by 8.
    """
    rng = np.random.default_rng(0)
    n = 300
    half = n // 2
    factor = rng.normal(size=n)
    panel = factor[:, None] + 0.3 * rng.normal(size=(n, 4))
    decoupled = factor + 0.3 * rng.normal(size=n)
    decoupled[half:] = rng.normal(size=n - half)
    iid = rng.normal(size=n)
    random_walk = np.cumsum(rng.normal(scale=0.14, size=n))
    mean_step = rng.normal(size=n)
    mean_step[half:] += 1.25
    volatility = rng.normal(size=n)
    volatility[half:] *= 2.0
    outliers = rng.normal(size=n)
    outliers[rng.choice(n, 6, replace=False)] *= 8.0
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "panel0": panel[:, 0],
            "panel1": panel[:, 1],
            "panel2": panel[:, 2],
            "panel3": panel[:, 3],
            "decoupled": decoupled,
            "iid": iid,
            "random_walk": random_walk,
            "mean_step": mean_step,
            "volatility": volatility,
            "outliers": outliers,
        }
    )


def test_default_mmd_split_ranks_step_and_volatility_above_iid() -> None:
    """Manual Figure 12.2: biased MMD ranks the step and the vol change over noise."""
    df = _figure_12_2_frame()
    scores = score_feature_regime(df, [], "mmd_split")[:, 0]
    by_name = dict(zip((c for c in df.columns if c != "date"), scores, strict=True))
    assert by_name["mean_step"] > by_name["iid"]
    assert by_name["volatility"] > by_name["iid"]
    np.testing.assert_allclose(
        [by_name["mean_step"], by_name["volatility"], by_name["iid"]],
        [0.195988925930487, 0.14033504635343774, 0.06822194258162928],
    )
