"""Regime-aware z-vector whitening: shapes, normalization, and sanity checks."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.metrics.regime_zscores import (
    covariance_aware_z_vectors,
    mixture_z_vectors,
    pooled_z_vectors,
    regime_mahalanobis_weights,
)

N_PER_REGIME = 30
N_FEATURES = 3
BKPTS = [N_PER_REGIME]


def _two_regime_df() -> pl.DataFrame:
    """Two well-separated Gaussian regimes, small within-regime variance."""
    rng = np.random.default_rng(42)
    regime0 = rng.normal(loc=0.0, scale=0.5, size=(N_PER_REGIME, N_FEATURES))
    regime1 = rng.normal(loc=10.0, scale=0.5, size=(N_PER_REGIME, N_FEATURES))
    values = np.vstack([regime0, regime1])
    n = values.shape[0]
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": pl.date_range(start, start + timedelta(days=n - 1), eager=True),
            **{f"f{i}": values[:, i] for i in range(N_FEATURES)},
        }
    )


def test_covariance_aware_z_vectors_whitens_to_near_identity():
    df = _two_regime_df()
    regime0 = df.slice(0, N_PER_REGIME)
    z = covariance_aware_z_vectors(regime0)

    assert z.shape == (N_PER_REGIME, N_FEATURES)
    cov = np.cov(z, rowvar=False)
    np.testing.assert_allclose(cov, np.eye(N_FEATURES), atol=0.6)


def test_regime_mahalanobis_weights_rows_sum_to_one_and_favor_own_regime():
    df = _two_regime_df()
    weights = regime_mahalanobis_weights(df, BKPTS)

    assert weights.shape == (2 * N_PER_REGIME, 2)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-8)
    # A row deep inside regime 0 should weight regime 0 highest, and vice versa.
    assert np.argmax(weights[5]) == 0
    assert np.argmax(weights[-5]) == 1


def test_mixture_z_vectors_shape_and_default_weights():
    df = _two_regime_df()
    z = mixture_z_vectors(df, BKPTS)
    assert z.shape == (2 * N_PER_REGIME, N_FEATURES)


def test_mixture_z_vectors_rejects_mismatched_regime_weights():
    df = _two_regime_df()
    with pytest.raises(ValueError):
        mixture_z_vectors(df, BKPTS, regime_weights=np.array([0.5, 0.3, 0.2]))


def test_mixture_covariance_first_diagonal_is_within_plus_between():
    """Equal-length regimes, sample variance 1, means ±2: mixture variance is 5.

    Two rows per regime make ``np.cov`` (ddof 1) exactly 1 and the mean exact.
    A one-dimensional ridge is a no-op, so ``((x - mean) / z)^2`` is the
    mixture covariance's first diagonal: within 1 plus between ``0.5*4 + 0.5*4``.
    """
    half = 1.0 / np.sqrt(2.0)
    values = np.array([2.0 - half, 2.0 + half, -2.0 - half, -2.0 + half])
    df = pl.DataFrame({"f0": values})
    z = mixture_z_vectors(df, [2])
    recovered = (values / z[:, 0]) ** 2
    np.testing.assert_allclose(recovered, np.full(4, 1.0 + 4.0))


def test_pooled_z_vectors_shape_and_global_centering():
    df = _two_regime_df()
    z = pooled_z_vectors(df, BKPTS)
    assert z.shape == (2 * N_PER_REGIME, N_FEATURES)
    np.testing.assert_allclose(z.mean(axis=0), np.zeros(N_FEATURES), atol=1e-8)
