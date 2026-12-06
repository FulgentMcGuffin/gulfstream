"""Sticky HDP-HMM finishes on the Figure 11.1 fixture at the default truncation."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.detectors.sticky_hdp_hmm import sticky_hdp_hmm_predict_regimes


def _figure_11_1_frame() -> pl.DataFrame:
    """A→B→A→C series from manual Figure 11.1.

    Same construction as ``tests/detectors/test_hmm_n_init.py``: 700 rows,
    ``default_rng(41)``, σ 0.8, breaks at 200, 350 and 500, equilateral means
    of side 1.6.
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
def test_figure_11_1_ten_seeds_at_truncation_8_return_a_result() -> None:
    """Seeds 0–9 with ``hdp_max_states`` 8 each return labels of length 700.

    Seed 0 used to raise ``ValueError`` from ``predict`` after a non-converged
    ``fit``. The retry now drops that seed to 4 states at ``min_covar`` 0.1.
    """
    frame = _figure_11_1_frame()
    for seed in range(10):
        result = sticky_hdp_hmm_predict_regimes(
            frame, hdp_max_states=8, random_state=seed
        )
        assert result.labels is not None
        assert len(result.labels) == 700
        assert result.bkpts is not None
        assert result.params is not None
        assert result.params["hdp_max_states"] >= 2
