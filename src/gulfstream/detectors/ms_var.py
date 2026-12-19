"""Markov-switching VAR(1), fitted by EM.

Emission ``y_t | y_{t-1}, s_t ~ N(c_s + A_s y_{t-1}, Σ_s)``. The E-step is a
Hamilton filter and a Kim smoother. The M-step is weighted least squares.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)

_MAX_ITER = 15
_TOL = 1e-5
_MIN_SHARE = 0.02
_TRANS_PRIOR = 0.5


@dataclass(frozen=True)
class MsVarFit:
    """One EM fit. ``labels`` has one entry per row of ``y``, including ``y_0``."""

    labels: np.ndarray
    intercepts: np.ndarray
    coefficients: np.ndarray
    covariances: np.ndarray
    transitions: np.ndarray
    loglik: float
    last_probabilities: np.ndarray | None


@dataclass
class _Params:
    intercepts: np.ndarray
    coefficients: np.ndarray
    covariances: np.ndarray
    transitions: np.ndarray
    initial: np.ndarray


def fit_hamilton_ms_var(
    y: np.ndarray,
    n_states: int,
    *,
    random_state: int | None = 42,
    max_iter: int = _MAX_ITER,
) -> MsVarFit:
    """Fit a ``n_states`` Markov-switching VAR(1) and return the smoothed path.

    Rows of ``y`` are the reduced series. The label at row 0 copies the
    smoothed state of the first transition, ``y_1 | y_0``.
    """
    series = np.asarray(y, dtype=float)
    n, k = series.shape
    states = max(2, int(n_states))
    if k < 1 or n < max(8, 2 * (k + 2)):
        return _empty_fit(_kmeans_labels(series, states, random_state), states, k)

    obs = series[1:]
    lag = series[:-1]
    best = _best_em(
        obs, lag, _primary_weights(obs, lag, states, random_state), max_iter
    )
    if best is None:
        best = _best_em(
            obs, lag, _fallback_weights(obs, states, random_state), max_iter
        )
    if best is None:
        logger.warning("MS-VAR EM did not return a fit; using k-means on the PCs.")
        return _empty_fit(_kmeans_labels(series, states, random_state), states, k)
    return best


def _run_em(
    obs: np.ndarray,
    lag: np.ndarray,
    weights: np.ndarray,
    *,
    max_iter: int,
) -> MsVarFit | None:
    """EM from a ``(T, K)`` responsibility matrix. ``None`` if a step is singular."""
    try:
        counts = _hard_counts(weights)
        smooth = weights
        loglik = float("-inf")
        params = _m_step(obs, lag, smooth, counts)
        for _ in range(max_iter):
            smooth, counts, new_ll = _e_step(obs, lag, params)
            if new_ll - loglik < _TOL * (1.0 + abs(loglik)) and np.isfinite(loglik):
                loglik = new_ll
                break
            loglik = new_ll
            params = _m_step(obs, lag, smooth, counts)
        share = smooth.mean(axis=0)
        if np.any(share < _MIN_SHARE) or not np.isfinite(loglik):
            return None
        # Filter under the returned params: the loop may end on an M-step
        # that the smoothed path above does not reflect.
        last = _e_step(obs, lag, params)[0][-1]
    except np.linalg.LinAlgError:
        return None
    return MsVarFit(
        labels=_labels_from_smooth(smooth),
        intercepts=params.intercepts,
        coefficients=params.coefficients,
        covariances=params.covariances,
        transitions=params.transitions,
        loglik=loglik,
        last_probabilities=last,
    )


def _e_step(
    obs: np.ndarray, lag: np.ndarray, params: _Params
) -> tuple[np.ndarray, np.ndarray, float]:
    """Hamilton filter and Kim smoother.

    Returns smoothed responsibilities ``(T, K)``, expected transition counts
    ``(K, K)``, and the log-likelihood.
    """
    log_eta = _log_emissions(obs, lag, params)
    n_obs, states = log_eta.shape
    log_trans = _log_rows(params.transitions)
    log_init = _log_rows(params.initial.reshape(1, -1))[0]

    log_filt = np.empty((n_obs, states))
    log_pred = np.empty((n_obs, states))
    log_pred[0] = log_init
    loglik = 0.0
    for t in range(n_obs):
        log_joint = log_pred[t] + log_eta[t]
        log_norm = float(logsumexp(log_joint))
        loglik += log_norm
        log_filt[t] = log_joint - log_norm
        if t + 1 < n_obs:
            log_pred[t + 1] = logsumexp(log_filt[t][:, None] + log_trans, axis=0)

    log_smooth = np.empty_like(log_filt)
    log_smooth[-1] = log_filt[-1]
    for t in range(n_obs - 2, -1, -1):
        log_ratio = log_smooth[t + 1] - log_pred[t + 1]
        log_ratio = np.where(np.isfinite(log_ratio), log_ratio, -np.inf)
        log_smooth[t] = log_filt[t] + logsumexp(log_trans + log_ratio[None, :], axis=1)
        log_smooth[t] -= logsumexp(log_smooth[t])

    if n_obs >= 2:
        log_xi = (
            log_smooth[1:, None, :]
            + log_filt[:-1, :, None]
            + log_trans[None, :, :]
            - log_pred[1:, None, :]
        )
        log_xi = np.where(np.isfinite(log_xi), log_xi, -np.inf)
        log_xi -= logsumexp(log_xi, axis=(1, 2), keepdims=True)
        counts = np.exp(log_xi).sum(axis=0)
    else:
        counts = np.zeros((states, states))
    return np.exp(log_smooth), counts, loglik


def _log_emissions(obs: np.ndarray, lag: np.ndarray, params: _Params) -> np.ndarray:
    """Gaussian log-density of ``y_t | y_{t-1}, s`` for every time and state."""
    n_obs, k = obs.shape
    states = params.intercepts.shape[0]
    out = np.empty((n_obs, states))
    const = k * np.log(2.0 * np.pi)
    for s in range(states):
        mean = params.intercepts[s] + lag @ params.coefficients[s].T
        resid = obs - mean
        cov = _spd(params.covariances[s])
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0 or not np.isfinite(logdet):
            out[:, s] = -1e6
            continue
        solved = np.linalg.solve(cov, resid.T).T
        quad = np.einsum("ij,ij->i", resid, solved)
        out[:, s] = -0.5 * (const + logdet + quad)
    return out


def _m_step(
    obs: np.ndarray, lag: np.ndarray, weights: np.ndarray, counts: np.ndarray
) -> _Params:
    """Weighted VAR(1) and row-stochastic transitions."""
    n_obs, k = obs.shape
    states = weights.shape[1]
    intercepts = np.zeros((states, k))
    coefficients = np.zeros((states, k, k))
    covariances = np.repeat(np.eye(k)[None, :, :], states, axis=0)
    design = np.column_stack([np.ones(n_obs), lag])
    width = design.shape[1]
    scale = float(np.mean(np.var(obs, axis=0))) + 1e-6
    for s in range(states):
        w = weights[:, s]
        total = float(w.sum())
        if total < 1e-8:
            continue
        gram = design.T @ (design * w[:, None])
        gram.flat[:: width + 1] += 1e-6 * scale
        coef = np.linalg.solve(gram, design.T @ (obs * w[:, None]))
        intercepts[s] = coef[0]
        coefficients[s] = coef[1:].T
        resid = obs - design @ coef
        cov = (resid * w[:, None]).T @ resid / total
        covariances[s] = _spd(cov, floor=1e-4 * scale)

    transitions = counts + _TRANS_PRIOR
    transitions /= transitions.sum(axis=1, keepdims=True)
    initial = weights[0] + 1e-8
    initial /= initial.sum()
    return _Params(intercepts, coefficients, covariances, transitions, initial)


def _best_em(
    obs: np.ndarray,
    lag: np.ndarray,
    starts: list[np.ndarray],
    max_iter: int,
) -> MsVarFit | None:
    best: MsVarFit | None = None
    for weights in starts:
        fitted = _run_em(obs, lag, weights, max_iter=max_iter)
        if fitted is None:
            continue
        if best is None or fitted.loglik > best.loglik:
            best = fitted
    return best


def _primary_weights(
    obs: np.ndarray,
    lag: np.ndarray,
    states: int,
    random_state: int | None,
) -> list[np.ndarray]:
    """One start: k-means on rolling VAR(1) coefficients."""
    rolling = _rolling_hard_labels(obs, lag, states, random_state)
    if rolling is None:
        return []
    return [_one_hot(rolling, states)]


def _fallback_weights(
    obs: np.ndarray, states: int, random_state: int | None
) -> list[np.ndarray]:
    """Contiguous two-regime splits, or k-means on the levels when ``K > 2``."""
    n_obs = len(obs)
    if states == 2:
        starts: list[np.ndarray] = []
        for frac in (0.35, 0.5, 0.65):
            cut = min(n_obs - 2, max(2, int(frac * n_obs)))
            hard = np.zeros(n_obs, dtype=int)
            hard[cut:] = 1
            starts.append(_one_hot(hard, states))
        return starts
    hard = KMeans(n_clusters=states, n_init=10, random_state=random_state).fit_predict(
        obs
    )
    return [_one_hot(np.asarray(hard, dtype=int), states)]


def _rolling_hard_labels(
    obs: np.ndarray,
    lag: np.ndarray,
    states: int,
    random_state: int | None,
) -> np.ndarray | None:
    """Cluster short-window VAR(1) coefficients. ``None`` when the sample is short."""
    n_obs, k = obs.shape
    window = min(n_obs, max(4 * (k + 1), 30))
    n_windows = n_obs - window + 1
    if window < k + 2 or n_windows < states:
        return None
    feats: list[np.ndarray] = []
    for end in range(window - 1, n_obs):
        sl = slice(end - window + 1, end + 1)
        design = np.column_stack([np.ones(window), lag[sl]])
        coef, _, _, _ = np.linalg.lstsq(design, obs[sl], rcond=None)
        feats.append(np.asarray(coef, dtype=float).ravel())
    feat = np.vstack(feats)
    feat = (feat - feat.mean(axis=0)) / (feat.std(axis=0) + 1e-8)
    clustered = KMeans(
        n_clusters=states, n_init=10, random_state=random_state
    ).fit_predict(feat)
    hard = np.empty(n_obs, dtype=int)
    hard[: window - 1] = int(clustered[0])
    hard[window - 1 :] = clustered.astype(int)
    return hard


def _hard_counts(weights: np.ndarray) -> np.ndarray:
    states = weights.shape[1]
    counts = np.zeros((states, states))
    labels = np.argmax(weights, axis=1)
    np.add.at(counts, (labels[:-1], labels[1:]), 1.0)
    return counts


def _one_hot(labels: np.ndarray, states: int) -> np.ndarray:
    out = np.full((len(labels), states), 1e-3)
    out[np.arange(len(labels)), labels] += 1.0
    out /= out.sum(axis=1, keepdims=True)
    return out


def _labels_from_smooth(smooth: np.ndarray) -> np.ndarray:
    path = np.argmax(smooth, axis=1).astype(int)
    labels = np.empty(path.shape[0] + 1, dtype=int)
    labels[0] = path[0]
    labels[1:] = path
    return labels


def _log_rows(mat: np.ndarray) -> np.ndarray:
    floored = np.maximum(mat, 1e-12)
    floored = floored / floored.sum(axis=-1, keepdims=True)
    return np.log(floored)


def _spd(cov: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Symmetrise ``cov`` and add a ridge until it is positive definite."""
    sym = 0.5 * (cov + cov.T)
    k = sym.shape[0]
    sym = sym + (floor + 1e-8) * np.eye(k)
    for _ in range(3):
        sign, logdet = np.linalg.slogdet(sym)
        if sign > 0 and np.isfinite(logdet):
            return sym
        sym = sym + 10.0 * max(floor, 1e-6) * np.eye(k)
    return sym


def _kmeans_labels(y: np.ndarray, states: int, random_state: int | None) -> np.ndarray:
    if len(y) == 0 or y.shape[1] == 0:
        return np.zeros(len(y), dtype=int)
    clusters = min(states, len(y))
    labels = KMeans(
        n_clusters=clusters, n_init=10, random_state=random_state
    ).fit_predict(y)
    return np.asarray(labels, dtype=int)


def _empty_fit(labels: np.ndarray, states: int, k: int) -> MsVarFit:
    dim = max(k, 1)
    return MsVarFit(
        labels=labels,
        intercepts=np.zeros((states, dim)),
        coefficients=np.zeros((states, dim, dim)),
        covariances=np.repeat(np.eye(dim)[None, :, :], states, axis=0),
        transitions=np.full((states, states), 1.0 / states),
        loglik=float("-inf"),
        last_probabilities=None,
    )
