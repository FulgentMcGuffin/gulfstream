"""KS-PCA reports a Bonferroni p-value across the tested components."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from sklearn.decomposition import PCA

from gulfstream.detection.stat_tests import run_ks_pca_test

_N = 40
_DIM = 3
_N_SEEDS = 300
_ALPHA = 0.05


def _component_min_p(
    left: np.ndarray, right: np.ndarray, n_components: int
) -> tuple[int, float]:
    """Smallest raw two-sample KS p-value and the component count ``k``."""
    pooled = np.vstack([left, right])
    n_comp = max(1, min(n_components, left.shape[1], pooled.shape[0] - 1))
    scores = PCA(n_components=n_comp).fit_transform(pooled)
    n_left = len(left)
    min_p = 1.0
    for j in range(scores.shape[1]):
        res = stats.ks_2samp(
            scores[:n_left, j],
            scores[n_left:, j],
            alternative="two-sided",
            method="auto",
        )
        min_p = min(min_p, float(res.pvalue))
    return scores.shape[1], min_p


def test_reported_p_value_is_bonferroni_across_components() -> None:
    """Reported p is ``min(1, k * min_p)``, not the smallest component p."""
    rng = np.random.default_rng(0)
    left = rng.normal(size=(_N, _DIM))
    right = rng.normal(size=(_N, _DIM))
    right[:, 0] += 0.35
    k, min_p = _component_min_p(left, right, n_components=_DIM)
    expected = min(1.0, k * min_p)
    _, p_value, _ = run_ks_pca_test(left, right, significance_level=_ALPHA)
    assert k == _DIM
    assert 0.0 < min_p < expected <= 1.0
    assert p_value == pytest.approx(expected)


@pytest.mark.slow
def test_null_rejection_rate_is_at_most_0_07() -> None:
    """Under an i.i.d. Gaussian null, 40 v 40 in 3-D, the 5% rate stays ≤ 0.07."""
    hits = 0
    for seed in range(_N_SEEDS):
        rng = np.random.default_rng(seed)
        left = rng.normal(size=(_N, _DIM))
        right = rng.normal(size=(_N, _DIM))
        rejected = run_ks_pca_test(left, right, significance_level=_ALPHA)[2]
        hits += int(rejected)
    rate = hits / _N_SEEDS
    assert rate <= 0.07, f"{hits}/{_N_SEEDS} = {rate}"
