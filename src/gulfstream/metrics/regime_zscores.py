"""Regime-aware z-scores via Mahalanobis whitening.

Ported from ``represent/src/zscore_regime.py`` ("Babis' note on regime-aware
z-scores") and rewritten for gulfstream's polars frames + index-based
breakpoint convention (``bkpts`` matching
:attr:`gulfstream.common.results.SegmentResults.bkpts`).

Each function returns a "z-vector" per row rather than a scalar z-score;
the squared row-norm (``(z**2).sum(axis=1)``) behaves like a per-row z-score
that accounts for the covariance structure of the regime(s) the row belongs
to.
"""

from __future__ import annotations

import logging

import numpy as np
import polars as pl
from scipy.linalg import cholesky, solve_triangular

from gulfstream.common import frames
from gulfstream.common.results import SegmentResults
from gulfstream.metrics.evaluation import _regime_edges

logger = logging.getLogger(__name__)

DEFAULT_REG = 1e-8


def _whitening_operator_from_cov(
    cov: np.ndarray, reg: float = DEFAULT_REG
) -> np.ndarray:
    """Return ``L^-1`` where ``L @ L.T`` is the ridge-shrunk ``cov``."""
    cov = np.atleast_2d(cov)
    tau = np.trace(cov) / len(cov)
    sigma = (1 - reg) * cov + reg * tau * np.eye(cov.shape[0])
    L = cholesky(sigma, lower=True)
    return solve_triangular(L, np.eye(L.shape[0]), lower=True)


def _whitening_operator(X: np.ndarray, reg: float = DEFAULT_REG) -> np.ndarray:
    """Return ``L^-1`` where ``L @ L.T`` is the ridge-regularized covariance of ``X``.

    Args:
        X: Shape ``(n_samples, n_features)``.
        reg: Ridge shrinkage toward the average-variance diagonal, in ``[0, 1)``.

    Returns:
        Lower-triangular inverse Cholesky factor, shape ``(n_features, n_features)``.
        Falls back to the identity (no whitening) when ``X`` has fewer than 2
        rows, since sample covariance is undefined there.
    """
    if X.shape[0] < 2:
        logger.warning("Segment has < 2 rows; skipping whitening (identity operator).")
        return np.eye(X.shape[1])
    return _whitening_operator_from_cov(np.cov(X, rowvar=False), reg)


def _regime_slices(n: int, bkpts: list[int]) -> list[tuple[int, int]]:
    edges = _regime_edges(bkpts, n)
    return list(zip(edges[:-1], edges[1:]))


def covariance_aware_z_vectors(
    df: pl.DataFrame, reg: float = DEFAULT_REG
) -> np.ndarray:
    """Whiten ``df`` by its own covariance ("z-vectors" instead of z-scores).

    Args:
        df: Feature frame for a single regime slice (date column excluded
            from whitening).
        reg: Ridge shrinkage passed to :func:`_whitening_operator`.

    Returns:
        Array shaped like ``df``'s feature columns. Squared row-norm is
        intended to be used like a z-score for that row.
    """
    X = frames.to_numpy(df)
    W = _whitening_operator(X, reg)
    mean = X.mean(axis=0, keepdims=True)
    return (X - mean) @ W.T


def regime_mahalanobis_weights(
    df: pl.DataFrame,
    bkpts: list[int],
    reg: float = DEFAULT_REG,
) -> np.ndarray:
    """Row-normalized weights from each row's Mahalanobis distance to every regime.

    Args:
        df: Feature frame spanning (at least) all regimes in ``bkpts``.
        bkpts: Breakpoint indices delimiting regimes, as in ``SegmentResults.bkpts``.
        reg: Ridge shrinkage for each regime's covariance.

    Returns:
        Shape ``(df.height, n_regimes)``; each row sums to 1. Column ``j``
        is the weight row ``i`` gives to regime ``j`` — closer regimes (in
        Mahalanobis distance) get more weight.

    Notes:
        The source ``represent`` implementation used ``exp(+distance**2)``,
        which gives the *farthest* regime the most weight — inconsistent
        with its own docstring ("weights based on Mahalanobis distance").
        This port uses ``exp(-distance**2)`` (a standard Gaussian-kernel
        similarity), the reading consistent with the docstring. Flag if the
        positive exponent was intentional in Babis' note.
    """
    X = frames.to_numpy(df)
    n = X.shape[0]
    slices = _regime_slices(n, bkpts)
    neg_sq_dist = np.empty((n, len(slices)), dtype=float)
    for j, (a, b) in enumerate(slices):
        seg = X[a:b]
        mean = seg.mean(axis=0, keepdims=True)
        inv_L = _whitening_operator(seg, reg)
        sigma_inv = inv_L.T @ inv_L
        diff = X - mean
        neg_sq_dist[:, j] = -np.einsum("ij,jk,ik->i", diff, sigma_inv, diff)
    weights = np.exp(neg_sq_dist - neg_sq_dist.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def mixture_z_vectors(
    df: pl.DataFrame,
    bkpts: list[int],
    regime_weights: np.ndarray | None = None,
    reg: float = DEFAULT_REG,
) -> np.ndarray:
    """Z-vectors against a single pooled Gaussian mixture of all regimes.

    The mixture mean is the weighted average of the regime means. The mixture
    covariance is the law of total covariance: the weighted within-regime
    covariances plus the between-regime term
    ``Σ_j w_j (μ_j − μ̄)(μ_j − μ̄)ᵀ``. Every row of ``df`` is then whitened
    against that shared mixture.

    Args:
        df: Feature frame spanning all regimes in ``bkpts``.
        bkpts: Breakpoint indices delimiting regimes.
        regime_weights: Per-regime mixing proportions, shape ``(n_regimes,)``,
            should sum to 1. Defaults to each regime's share of total rows
            (regime duration as a fraction of the series).
        reg: Ridge shrinkage for the mixture covariance.

    Returns:
        Array shaped like ``df``'s feature columns; squared row-norm is a
        mixture-aware z-score.

    Notes:
        The source ``represent`` implementation indexed the per-sample
        Mahalanobis weight matrix by regime index (``weights[j]``), which is
        shape-inconsistent with its own docstring (weights described as
        per-sample, shape ``(n_samples, n_regimes)``). This port instead
        takes one scalar weight per regime (a mixing proportion), defaulting
        to regime-duration fractions — the natural reading of "mixture
        distribution of regimes".
    """
    X = frames.to_numpy(df)
    n, n_features = X.shape
    slices = _regime_slices(n, bkpts)
    n_regimes = len(slices)

    if regime_weights is None:
        regime_weights = np.array([b - a for a, b in slices], dtype=float)
        regime_weights = regime_weights / regime_weights.sum()
    else:
        regime_weights = np.asarray(regime_weights, dtype=float)
        if regime_weights.shape != (n_regimes,):
            raise ValueError(
                f"regime_weights must have shape ({n_regimes},), got {regime_weights.shape}"
            )

    means = np.vstack([X[a:b].mean(axis=0) for a, b in slices])
    mixture_mean = regime_weights @ means
    mixture_cov = np.zeros((n_features, n_features))
    for w, mu, (a, b) in zip(regime_weights, means, slices, strict=True):
        seg = X[a:b]
        if seg.shape[0] >= 2:
            mixture_cov += w * np.atleast_2d(np.cov(seg, rowvar=False))
        delta = mu - mixture_mean
        mixture_cov += w * np.outer(delta, delta)

    W = _whitening_operator_from_cov(mixture_cov, reg)
    return (X - mixture_mean) @ W.T


def pooled_z_vectors(
    df: pl.DataFrame, bkpts: list[int], reg: float = DEFAULT_REG
) -> np.ndarray:
    """Two-stage whitening: within-regime, then globally across the pooled result.

    Each row is first whitened using its own regime's covariance, then the
    whole (now regime-normalized) series is whitened a second time globally.

    Args:
        df: Feature frame spanning all regimes in ``bkpts``.
        bkpts: Breakpoint indices delimiting regimes.
        reg: Ridge shrinkage for both whitening stages.

    Returns:
        Array shaped like ``df``'s feature columns; squared row-norm is a
        pooling-aware z-score.
    """
    X = frames.to_numpy(df)
    n = X.shape[0]
    slices = _regime_slices(n, bkpts)

    z_once = np.empty_like(X, dtype=float)
    for a, b in slices:
        seg = X[a:b]
        if seg.shape[0] == 0:
            continue
        mean = seg.mean(axis=0, keepdims=True)
        W = _whitening_operator(seg, reg)
        z_once[a:b] = (seg - mean) @ W.T

    z_centered = z_once - z_once.mean(axis=0, keepdims=True)
    W2 = _whitening_operator(z_centered, reg)
    return z_centered @ W2.T


def evaluate_regime_zscores(
    df: pl.DataFrame,
    params: dict,
    baseline: SegmentResults,
) -> SegmentResults:
    """Attach regime-aware Mahalanobis z-vectors to ``baseline`` (``zscore`` section).

    Opt-in via ``zscore.enabled`` (see
    :class:`gulfstream.common.config.ZScoreConfig`); returns ``baseline``
    unchanged otherwise. Wired into
    :func:`gulfstream.pipelines._shared.produce_all_metrics`, so it runs
    for both Graph 1 and Graph 2 whenever enabled.

    Args:
        df: Feature frame the segmentation was computed on.
        params: Coerced params dict (post ``coerce_params``).
        baseline: Segmentation result to annotate in place.

    Returns:
        ``baseline`` with ``regime_zscores`` set to a dict keyed by
        ``"method"`` plus either ``{"z", "row_scores"}``
        (covariance_aware / mixture / pooled — squared row-norm is a
        per-row z-score) or ``{"weights"}`` (mahalanobis_weights — a
        ``(n_samples, n_regimes)`` similarity matrix, not a z-score).
    """
    cfg = params.get("zscore") or {}
    if not cfg.get("enabled", False):
        return baseline
    if df.height == 0 or not list(baseline.bkpts or []):
        logger.warning("zscore stage: empty df or no breakpoints; skipping.")
        return baseline

    method = str(cfg.get("method", "pooled")).lower()
    reg = float(cfg.get("reg", DEFAULT_REG))
    bkpts = list(baseline.bkpts)

    if method == "mahalanobis_weights":
        weights = regime_mahalanobis_weights(df, bkpts, reg=reg)
        baseline.regime_zscores = {"method": method, "weights": weights, "reg": reg}
        return baseline

    if method == "covariance_aware":
        z = covariance_aware_z_vectors(df, reg=reg)
    elif method == "mixture":
        z = mixture_z_vectors(df, bkpts, reg=reg)
    else:
        method = "pooled"
        z = pooled_z_vectors(df, bkpts, reg=reg)

    row_scores = np.square(z).sum(axis=1)
    baseline.regime_zscores = {
        "method": method,
        "z": z,
        "row_scores": row_scores,
        "reg": reg,
    }
    return baseline
