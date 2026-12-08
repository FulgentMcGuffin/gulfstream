"""Statistical tests for accepting/rejecting candidate breakpoints.

Registered tests (``test.choice``):

- ``mmd_no_ts`` / ``mmd_ts`` / ``mmd_perm`` — biased squared MMD with an RBF
  kernel and a permutation p-value (``mmd_perm`` uses more permutations).
  ``mmd_ts`` tests ``mapped_df_diff`` when that segment is passed, and the
  level series otherwise.
- ``mmd_unbiased`` — unbiased MMD² estimator (U-statistic), permutation p-value.
- ``mmd_linear`` — Gretton linear-time MMD² (O(n) pairs), permutation p-value.
- ``energy_distance`` — Székely–Rizzo energy distance, permutation p-value.
- ``hotelling_t2`` — two-sample Hotelling's T² on window means (F / chi² p-value).
- ``multivariate_cusum`` — Crosier-style MCUSUM of Mahalanobis residuals vs the
  left-window mean; permutation p-value.
- ``ks_pca`` — Kolmogorov–Smirnov on leading PCA scores of the pooled windows.
  The reported p-value is Bonferroni: ``min(1, k * min_p)`` over ``k`` components.
"""

from __future__ import annotations

import itertools
import logging
import math
from typing import Callable, Iterator, NamedTuple

import numpy as np
import polars as pl
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import pairwise_distances, rbf_kernel

from gulfstream.common import frames
from gulfstream.common.options import OnFewBlocks, PermutationScheme, StatTest

logger = logging.getLogger(__name__)

MMD_TESTS = (
    StatTest.MMD_NO_TS,
    StatTest.MMD_TS,
    StatTest.MMD_PERM,
    StatTest.MMD_UNBIASED,
    StatTest.MMD_LINEAR,
)

# Tests whose p-value is (count + 1) / (n_permutations + 1).
PERMUTATION_TESTS = frozenset(
    MMD_TESTS + (StatTest.ENERGY_DISTANCE, StatTest.MULTIVARIATE_CUSUM)
)

# One warning per (test, explicit count, alpha). Candidate search calls the
# resolver once per breakpoint.
_warned_permutation_floors: set[tuple[str, int, float]] = set()

# One warning per (test, block length). Fewer than this many blocks in the
# pooled sample leaves the block null with little power.
_MIN_BLOCKS = 8
_warned_widened: set[tuple[str, int]] = set()
_BLOCK_REDRAW_CAP = 32
_warned_few_blocks: set[tuple[str, int]] = set()

# One-sided 95% normal quantile. Bartlett's variance for a lag-1
# autocorrelation is ``(1 - rho^2) / n``.
_RHO_UPPER_Z = float(stats.norm.ppf(0.95))
# On 40-versus-40 windows, a plug-in length of 9–15 still rejects a ρ = 0.9
# null more than 10% of the time. When the upper bound is already at least
# 0.8, a floor of 16 (five blocks on 80 rows) brings that rate to 14/150.
# A 1σ shift at ρ = 0.8 is still accepted in 63/150 series. ``n/4`` clips it.
_PERSISTENT_RHO = 0.8
_PERSISTENT_BLOCK_FLOOR = 16

DEFAULT_STATS = {choice: (0.0, 1.0) for choice in StatTest}

STAT_COLUMN_NAMES = {
    StatTest.MMD_NO_TS: ["mmd_stat", "mmd_pvalue"],
    StatTest.MMD_TS: ["mmd_stat", "mmd_pvalue"],
    StatTest.MMD_PERM: ["mmd_stat", "mmd_pvalue"],
    StatTest.MMD_UNBIASED: ["mmd_stat", "mmd_pvalue"],
    StatTest.MMD_LINEAR: ["mmd_stat", "mmd_pvalue"],
    StatTest.ENERGY_DISTANCE: ["energy_stat", "energy_pvalue"],
    StatTest.HOTELLING_T2: ["hotelling_stat", "hotelling_pvalue"],
    StatTest.MULTIVARIATE_CUSUM: ["cusum_stat", "cusum_pvalue"],
    StatTest.KS_PCA: ["ks_stat", "ks_pvalue"],
}

STAT_DTYPES = {choice: [float, float] for choice in StatTest}

PARAM_FORMATTERS = {
    choice: (lambda: {"lag": "lag", "window": "window", "sample_size": "sample_size"})
    for choice in StatTest
}


def _multiple_testing_mode(test: dict) -> str:
    """``test.multiple_testing`` as ``none`` or ``bh``. Missing means ``none``."""
    raw = test.get("multiple_testing", "none")
    if raw is None or raw == "":
        return "none"
    return str(raw).strip().lower()


def _permutation_setting(test: dict) -> dict:
    """Copy ``test.permutation`` onto each combo.

    Missing keys keep the ``PermutationConfig`` defaults (``iid``, ``"auto"``).
    """
    raw = test.get("permutation") or {}
    if not isinstance(raw, dict):
        raw = {}
    scheme = raw.get("scheme", "iid")
    block_length = raw.get("block_length", "auto")
    if scheme is None or scheme == "":
        scheme = "iid"
    if block_length is None or block_length == "":
        block_length = "auto"
    on_few = str(raw.get("on_few_blocks") or "warn").strip().lower()
    return {
        "scheme": str(scheme),
        "block_length": block_length,
        "on_few_blocks": on_few,
    }


def _selection_null_mode(test: dict) -> str:
    """``test.selection_null`` as ``none`` or ``search``. Missing means ``none``."""
    raw = test.get("selection_null", "none")
    if raw is None or raw == "":
        return "none"
    return str(raw).strip().lower()


def test_param_combos(params: dict) -> Iterator[dict]:
    """Yield single-combo test parameter dicts."""
    test = params["test"]
    choices = test["choice"]
    lag_opts = test.get("lag", [{}])
    window_opts = test.get("window", [{}])
    sample_opts = test.get("sample_size", [{}])
    sig_opts = test.get("significance_level", [0.05])
    permutation = _permutation_setting(test)
    n_permutations = _configured_n_permutations(test)
    multiple_testing = _multiple_testing_mode(test)
    selection_null = _selection_null_mode(test)

    for choice, lag, window, sample_size, sig in itertools.product(
        choices, lag_opts, window_opts, sample_opts, sig_opts
    ):
        yield {
            "choice": choice,
            "lag": lag,
            "window": window,
            "sample_size": sample_size,
            "significance_level": sig,
            "permutation": permutation,
            "n_permutations": n_permutations,
            "multiple_testing": multiple_testing,
            "selection_null": selection_null,
        }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _biased_mmd2(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    """Biased squared MMD with RBF kernel."""
    kxx = rbf_kernel(x, x, gamma=gamma)
    kyy = rbf_kernel(y, y, gamma=gamma)
    kxy = rbf_kernel(x, y, gamma=gamma)
    return float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean())


def _unbiased_mmd2(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    """Unbiased squared MMD (U-statistic): diagonal terms excluded."""
    n, m = len(x), len(y)
    if n < 2 or m < 2:
        return 0.0
    kxx = rbf_kernel(x, x, gamma=gamma)
    kyy = rbf_kernel(y, y, gamma=gamma)
    kxy = rbf_kernel(x, y, gamma=gamma)
    sum_xx = (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
    sum_yy = (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
    return float(sum_xx + sum_yy - 2.0 * kxy.mean())


def _linear_mmd2(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    """Gretton linear-time MMD² (O(n) kernel evaluations via paired blocks).

    Uses equal-length paired samples; truncates to ``2 * floor(min(n, m) / 2)``.
    """
    n = min(len(x), len(y))
    n_pairs = n // 2
    if n_pairs < 1:
        return 0.0
    x = x[: 2 * n_pairs]
    y = y[: 2 * n_pairs]
    # h((x,y),(x',y')) = k(x,x') + k(y,y') - k(x,y') - k(x',y)
    total = 0.0
    for i in range(n_pairs):
        xa, xb = x[2 * i : 2 * i + 1], x[2 * i + 1 : 2 * i + 2]
        ya, yb = y[2 * i : 2 * i + 1], y[2 * i + 1 : 2 * i + 2]
        total += float(
            rbf_kernel(xa, xb, gamma=gamma)[0, 0]
            + rbf_kernel(ya, yb, gamma=gamma)[0, 0]
            - rbf_kernel(xa, yb, gamma=gamma)[0, 0]
            - rbf_kernel(xb, ya, gamma=gamma)[0, 0]
        )
    return float(total / n_pairs)


def _energy_distance(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """Székely–Rizzo energy distance between samples (gamma unused)."""
    dxy = pairwise_distances(x, y).mean()
    dxx = pairwise_distances(x, x).mean()
    dyy = pairwise_distances(y, y).mean()
    return float(2.0 * dxy - dxx - dyy)


def _median_gamma(x: np.ndarray, y: np.ndarray) -> float:
    combo = np.vstack([x, y])
    med = float(np.median(pairwise_distances(combo)))
    return 1.0 / (2 * max(med, 1e-8) ** 2)


def _as_2d(a: pl.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(a, pl.DataFrame):
        arr = frames.to_numpy(a)
    else:
        arr = np.asarray(a, dtype=float)
    return arr.reshape(-1, 1) if arr.ndim == 1 else arr


def _pooled_cov(x: np.ndarray, y: np.ndarray, *, ridge: float = 1e-6) -> np.ndarray:
    """Pooled covariance with a small ridge for invertibility."""
    n, m = len(x), len(y)
    p = x.shape[1]
    if n + m <= p + 1:
        return np.eye(p) * max(ridge, 1.0)
    sx = np.cov(x, rowvar=False) if n > 1 else np.zeros((p, p))
    sy = np.cov(y, rowvar=False) if m > 1 else np.zeros((p, p))
    if np.ndim(sx) == 0:
        sx = np.array([[float(sx)]])
        sy = np.array([[float(sy)]])
    pooled = ((n - 1) * sx + (m - 1) * sy) / max(n + m - 2, 1)
    return pooled + ridge * np.eye(p)


def _maybe_pca_reduce(
    x: np.ndarray, y: np.ndarray, *, max_dim: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Project to a few PCs when dimension is large relative to sample size."""
    n, m = len(x), len(y)
    p = x.shape[1]
    target = min(max_dim, p, n + m - 2, max(n - 1, 1), max(m - 1, 1))
    if p <= target or target < 1:
        return x, y
    pca = PCA(n_components=target)
    pooled = np.vstack([x, y])
    scores = pca.fit_transform(pooled)
    return scores[:n], scores[n:]


def _hotelling_t2_stat(
    x: np.ndarray, y: np.ndarray, gamma: float | None = None
) -> float:
    """Two-sample Hotelling T² statistic (gamma unused)."""
    x, y = _maybe_pca_reduce(x, y)
    n, m = len(x), len(y)
    if n < 2 or m < 2:
        return 0.0
    diff = x.mean(axis=0) - y.mean(axis=0)
    cov = _pooled_cov(x, y)
    try:
        inv = np.linalg.pinv(cov)
    except np.linalg.LinAlgError:
        return 0.0
    t2 = float((n * m) / (n + m) * diff @ inv @ diff)
    return max(t2, 0.0)


def _hotelling_t2_pvalue(t2: float, n: int, m: int, p: int) -> float:
    """Convert Hotelling T² to an F-based upper-tail p-value."""
    df1 = p
    df2 = n + m - p - 1
    if df2 <= 0 or t2 <= 0:
        return 1.0
    f_stat = (df2 / (df1 * max(n + m - 2, 1))) * t2
    return float(stats.f.sf(f_stat, df1, df2))


def _mcusum_stat(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """Crosier-style multivariate CUSUM max magnitude.

    Treats ``x`` as in-control (reference mean/cov) and accumulates whitened
    residuals over ``[x; y]``. Larger max ||C|| suggests a mean shift.
    """
    if len(x) < 2 or len(y) < 1:
        return 0.0
    mu = x.mean(axis=0)
    cov = _pooled_cov(x, x)
    try:
        # Whitening: Σ^{-1/2} via eigh of covariance.
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.clip(eigvals, 1e-8, None)
        whitener = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    except np.linalg.LinAlgError:
        return 0.0
    stream = np.vstack([x, y])
    c = np.zeros(x.shape[1], dtype=float)
    max_mag = 0.0
    k = 0.5
    for row in stream:
        z = whitener @ (row - mu)
        cand = c + z
        mag = float(np.linalg.norm(cand))
        if mag <= k:
            c = np.zeros_like(c)
        else:
            c = (1.0 - k / mag) * cand
            max_mag = max(max_mag, float(np.linalg.norm(c)))
    return max_mag


def _ks_pca_stat(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """Max two-sample KS statistic across leading PCA scores of the pool."""
    return _ks_pca_test_arrays(x, y)[0]


def _ks_pca_test_arrays(
    x: np.ndarray, y: np.ndarray, *, n_components: int | None = None
) -> tuple[float, float]:
    """Return (max KS statistic, Bonferroni p-value) over PCA score coordinates.

    The p-value is ``min(1, k * min_p)``, where ``k`` is the number of components
    tested and ``min_p`` is the smallest two-sample KS p-value among them.
    """
    n, m = len(x), len(y)
    p = x.shape[1]
    if n < 2 or m < 2:
        return 0.0, 1.0
    pooled = np.vstack([x, y])
    n_comp = n_components or min(3, p, pooled.shape[0] - 1)
    n_comp = max(1, n_comp)
    pca = PCA(n_components=n_comp)
    scores = pca.fit_transform(pooled)
    sx, sy = scores[:n], scores[n:]
    best_stat = 0.0
    best_p = 1.0
    for j in range(scores.shape[1]):
        res = stats.ks_2samp(sx[:, j], sy[:, j], alternative="two-sided", method="auto")
        if res.statistic > best_stat:
            best_stat = float(res.statistic)
        best_p = min(best_p, float(res.pvalue))
    k = int(scores.shape[1])
    return best_stat, min(1.0, k * best_p)


def _lag1_autocorr(column: np.ndarray) -> float:
    """Pearson lag-1 autocorrelation of one column. Non-finite values become 0."""
    series = np.asarray(column, dtype=float).reshape(-1)
    if series.size < 2:
        return 0.0
    left = series[:-1]
    right = series[1:]
    left = left - left.mean()
    right = right - right.mean()
    denom = math.sqrt(float(left @ left) * float(right @ right))
    if denom == 0.0 or not math.isfinite(denom):
        return 0.0
    rho = float(left @ right) / denom
    if not math.isfinite(rho):
        return 0.0
    return min(1.0, max(-1.0, rho))


def _window_lag1(column: np.ndarray) -> float:
    """Lag-1 autocorrelation of one window after subtracting its own mean.

    A constant level does not enter ``rho``. The Pearson estimate on a short
    window is biased down by about ``(1 + 3 rho) / n`` for an AR(1) (Kendall
    1954); that correction is added so two half-samples are not shorter blocks
    than the same series estimated in one piece. Fewer than two rows returns 0.
    """
    series = np.asarray(column, dtype=float).reshape(-1)
    n = int(series.size)
    if n < 2:
        return 0.0
    centered = series - float(series.mean())
    if float(centered @ centered) == 0.0:
        return 0.0
    rho = _lag1_autocorr(centered)
    corrected = rho + (1.0 + 3.0 * rho) / n
    if not math.isfinite(corrected):
        return 0.0
    return min(1.0, max(-1.0, corrected))


def _lag1_standard_error(column: np.ndarray, rho: float) -> float:
    """Bartlett standard error ``sqrt((1 - rho^2) / n)`` of one window.

    A constant window has no sampling error. :func:`_window_lag1` returns 0
    there, and the standard error is 0 so the upper bound does not invent
    persistence. Fewer than two rows returns 0.
    """
    series = np.asarray(column, dtype=float).reshape(-1)
    n = int(series.size)
    if n < 2:
        return 0.0
    centered = series - float(series.mean())
    if float(centered @ centered) == 0.0:
        return 0.0
    if not math.isfinite(rho):
        return 0.0
    return math.sqrt(max(0.0, 1.0 - rho * rho) / n)


def _rho_upper_bound(pooled: np.ndarray, n_left: int) -> float:
    """One-sided 95% upper bound on the mean lag-1 autocorrelation of column 0.

    Each side of ``n_left`` is demeaned on its own, so a mean shift at the
    split does not count as persistence. Capped at 1.
    """
    column = pooled[:, 0] if pooled.ndim == 2 and pooled.shape[1] else pooled
    column = np.asarray(column, dtype=float).reshape(-1)
    split = min(max(int(n_left), 0), column.size)
    left, right = column[:split], column[split:]
    rho_left, rho_right = _window_lag1(left), _window_lag1(right)
    rho = 0.5 * (rho_left + rho_right)
    se = 0.5 * math.hypot(
        _lag1_standard_error(left, rho_left), _lag1_standard_error(right, rho_right)
    )
    return min(1.0, rho + _RHO_UPPER_Z * se) if math.isfinite(se) else rho


def _bias_bounded_block_length(
    pooled: np.ndarray, n_left: int, max_bias: float = 0.3
) -> int:
    """Block length whose circular-block variance bias is at most ``max_bias``.

    For an AR(1) the block null understates the variance of a window mean by
    ``2 rho / (1 - rho^2) / L`` (the lag-weighted autocovariance over the
    long-run variance, divided by ``L``). ``L = ceil(that ratio / max_bias)``,
    never below :func:`_auto_block_length`, clipped to ``[1, n/4]``. ``rho``
    is the bound of :func:`_rho_upper_bound`, clipped to ``[0, 0.98]``.
    """
    n = int(pooled.shape[0])
    rho = min(0.98, max(0.0, _rho_upper_bound(pooled, n_left)))
    wanted = math.ceil(2.0 * rho / (1.0 - rho * rho) / max_bias)
    return int(min(max(1, n // 4), max(_auto_block_length(pooled, n_left), wanted)))


class BlockLength(NamedTuple):
    """Automatic block length: ``length`` clipped to ``[1, n/4]``, ``wanted`` unclipped."""

    length: int
    wanted: int


def _auto_block_length(pooled: np.ndarray, n_left: int) -> int:
    """Clipped length of :func:`_auto_block_length_wanted`."""
    return _auto_block_length_wanted(pooled, n_left).length


def _auto_block_length_wanted(pooled: np.ndarray, n_left: int) -> BlockLength:
    """``L = ceil((1 + rho) / (1 - rho))``, clipped to ``[1, n/4]``.

    ``rho`` is a one-sided 95% upper bound on the average lag-1 autocorrelation
    of the first column on the left window ``[:n_left]`` and the right window
    ``[n_left:]``, each after subtracting its own mean. A mean shift at the
    split therefore does not count as persistence. The bound uses Bartlett's
    standard error of the average of the two window estimates. ``L`` is the
    integrated autocorrelation time of an AR(1) at that bound. When the bound
    is at least 0.8, ``L`` is at least :data:`_PERSISTENT_BLOCK_FLOOR` so a
    short window does not under-block. ``rho >= 1`` wants ``n`` (the upper
    clip applies to ``length`` only; ``wanted`` is the unclipped value).
    """
    n = int(pooled.shape[0])
    upper = max(1, n // 4)
    column = pooled[:, 0] if pooled.ndim == 2 and pooled.shape[1] else pooled
    column = np.asarray(column, dtype=float).reshape(-1)
    split = min(max(int(n_left), 0), column.size)
    left = column[:split]
    right = column[split:]
    rho_left = _window_lag1(left)
    rho_right = _window_lag1(right)
    rho = 0.5 * (rho_left + rho_right)
    se_left = _lag1_standard_error(left, rho_left)
    se_right = _lag1_standard_error(right, rho_right)
    se = 0.5 * math.sqrt(se_left * se_left + se_right * se_right)
    if math.isfinite(se):
        rho = min(1.0, rho + _RHO_UPPER_Z * se)
    if rho >= 1.0:
        length = n
    else:
        length = math.ceil((1.0 + rho) / (1.0 - rho))
    if rho >= _PERSISTENT_RHO:
        length = max(length, _PERSISTENT_BLOCK_FLOOR)
    length = max(1, length)
    return BlockLength(int(min(upper, length)), int(length))


def _resolve_block_length(
    pooled: np.ndarray, block_length: int | str, n_left: int
) -> int:
    """Return a block length in ``[1, n]``. ``"auto"`` uses :func:`_auto_block_length`."""
    n = int(pooled.shape[0])
    if isinstance(block_length, str):
        text = block_length.strip().lower()
        if text in {"", "auto"}:
            return _auto_block_length(pooled, n_left)
        if text.isdigit():
            block_length = int(text)
        else:
            raise ValueError(
                "block_length must be a positive integer or 'auto', "
                f"got {block_length!r}"
            )
    if isinstance(block_length, bool) or not isinstance(
        block_length, (int, np.integer)
    ):
        raise ValueError(
            "block_length must be a positive integer or 'auto', "
            f"got {block_length!r}"
        )
    if int(block_length) < 1:
        raise ValueError("block_length must be a positive integer or 'auto'")
    return min(int(block_length), max(1, n))


def _normalise_scheme(scheme: str | PermutationScheme) -> PermutationScheme:
    if isinstance(scheme, PermutationScheme):
        return scheme
    text = str(scheme).strip().lower()
    if text in {"", PermutationScheme.IID}:
        return PermutationScheme.IID
    if text == PermutationScheme.BLOCK:
        return PermutationScheme.BLOCK
    if text == PermutationScheme.AR1:
        return PermutationScheme.AR1
    raise ValueError(f"Unknown permutation scheme {scheme!r}")


def _pooled_block_count(n: int, length: int) -> int:
    """How many blocks :func:`_circular_block_permute` cuts from ``n`` rows.

    A remainder shorter than ``length`` is its own block, so the count is
    ``ceil(n / L)``.
    """
    if n <= 0:
        return 0
    step = max(1, min(int(length), n))
    return (n + step - 1) // step


def _warn_few_blocks(test_name: str, n: int, length: int) -> None:
    """Warn once per test and length when the pooled sample has fewer than 8 blocks.

    The i.i.d. scheme never calls this. The length is not changed.
    """
    blocks = _pooled_block_count(n, length)
    if blocks >= _MIN_BLOCKS:
        return
    key = (str(test_name), int(length))
    if key in _warned_few_blocks:
        return
    _warned_few_blocks.add(key)
    logger.warning(
        "Block permutation for %s uses L=%s on %s rows (%s blocks). "
        "Power is limited when fewer than 8 blocks remain; raise test.window.",
        test_name,
        int(length),
        int(n),
        blocks,
    )


def _block_index_order(n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    """Row order after one circular block shuffle of ``n`` positions.

    ``r`` is drawn in ``[0, length)``. The identity ``0 .. n-1`` is rotated by
    ``r`` and cut into contiguous blocks. A short tail is its own block.
    """
    offset = int(rng.integers(0, length))
    rotated = np.roll(np.arange(n), offset)
    blocks = [rotated[start : start + length] for start in range(0, n, length)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[int(i)] for i in order])


def _rebuilt_split(order: np.ndarray, n_left: int) -> bool:
    """True when the left side is exactly one of the two original windows."""
    left = np.sort(order[:n_left])
    if left.size != n_left:
        return False
    if np.array_equal(left, np.arange(n_left)):
        return True
    return np.array_equal(left, np.arange(n_left, order.size))


def _ar1_bootstrap(
    pooled: np.ndarray, n_left: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw a stationary Gaussian AR(1) null with ``pooled``'s shape.

    Per column, ``rho`` is the 95% upper bound of :func:`_window_lag1` averaged
    over the two windows (each demeaned, so a mean shift is not persistence),
    clipped to ``[0, 0.99]``. The marginal sd is that of the window-demeaned
    rows. The draw has mean 0 and no break; a translation-invariant statistic
    does not see the level.
    """
    n, k = pooled.shape[0], pooled.shape[1] if pooled.ndim == 2 else 1
    cols = pooled.reshape(n, k)
    split = min(max(int(n_left), 0), n)
    rho = np.empty(k)
    sd = np.empty(k)
    for j in range(k):
        left, right = cols[:split, j], cols[split:, j]
        r_l, r_r = _window_lag1(left), _window_lag1(right)
        se_l, se_r = _lag1_standard_error(left, r_l), _lag1_standard_error(right, r_r)
        bound = 0.5 * (r_l + r_r) + _RHO_UPPER_Z * 0.5 * math.hypot(se_l, se_r)
        rho[j] = min(0.99, max(0.0, bound))
        sd[j] = float(cols[:, j].std())
    noise = rng.standard_normal((n, k)) * sd * np.sqrt(1.0 - rho * rho)
    noise[0] = rng.standard_normal(k) * sd
    out = np.empty((n, k))
    out[0] = noise[0]
    for t in range(1, n):
        out[t] = rho * out[t - 1] + noise[t]
    return out.reshape(pooled.shape)


def _circular_block_permute(
    pooled: np.ndarray,
    length: int,
    rng: np.random.Generator,
    n_left: int | None = None,
) -> np.ndarray:
    """Shuffle consecutive blocks of a random rotation of ``pooled``.

    ``r`` is drawn in ``[0, length)`` from ``rng`` and the rows are rotated by
    ``r`` (``np.roll``) before the cut, so block edges do not stay aligned with
    the caller's split. Blocks do not overlap. When ``length`` does not divide
    ``n``, the tail (``n % length`` rows) is its own block, so every row is
    used once. Row order inside a block is unchanged.

    When ``n_left`` is set, a draw whose left-hand rows are exactly the
    original left window, or exactly the original right window, is discarded
    and drawn again. That arrangement is the aligned-offset atom: the mean
    shift is still intact, the statistic ties the observation, and power
    collapses once several replicates land on it. At most ``_BLOCK_REDRAW_CAP``
    redraws are tried.
    """
    n = int(pooled.shape[0])
    if n == 0:
        return pooled.copy()
    length = max(1, min(int(length), n))
    order = _block_index_order(n, length, rng)
    if n_left is not None and 0 < int(n_left) < n:
        split = int(n_left)
        for _ in range(_BLOCK_REDRAW_CAP):
            if not _rebuilt_split(order, split):
                break
            order = _block_index_order(n, length, rng)
    return pooled[order]


def _permutation_test(
    x: np.ndarray,
    y: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray, float | None], float],
    *,
    gamma: float | None,
    n_permutations: int,
    significance_level: float,
    scheme: str | PermutationScheme = PermutationScheme.IID,
    block_length: int | str = "auto",
    test_name: str = "permutation",
) -> tuple[float, float, bool]:
    """Shared permutation harness: (statistic, p_value, accept).

    ``scheme="iid"`` (the default) shuffles pooled rows independently, matching
    the historical null. ``scheme="block"`` rotates ``[left; right]`` by a
    fresh offset in ``[0, L)``, cuts that rotation into consecutive blocks of
    length ``L``, and shuffles those blocks before splitting at ``n_left``.
    A replicate that puts exactly one original window on the left is drawn
    again, so an aligned offset cannot keep a mean shift intact.
    ``block_length="auto"`` sets ``L = ceil((1 + rho) / (1 - rho))``, clipped
    to ``[1, n/4]``. ``rho`` is a one-sided 95% upper bound on the average
    lag-1 autocorrelation of the first column on each side of ``n_left``,
    after that side's mean is removed. When that bound is at least 0.8,
    ``L`` is at least 16.
    When that ``L`` leaves fewer than 8 blocks, a warning is logged once per
    ``test_name`` and ``L``.
    """
    stat = statistic(x, y, gamma)
    pooled = np.vstack([x, y])
    n_x = len(x)
    count = 0
    rng = np.random.default_rng(0)
    scheme = _normalise_scheme(scheme)
    block_mode = scheme is PermutationScheme.BLOCK
    ar1_mode = scheme is PermutationScheme.AR1
    if block_mode:
        # Each replicate cuts the original temporal order, not the previous draw.
        source = pooled.copy()
        length = _resolve_block_length(source, block_length, n_x)
        _warn_few_blocks(test_name, int(source.shape[0]), length)
    else:
        source = pooled
        length = 1
    for _ in range(n_permutations):
        if ar1_mode:
            sample = _ar1_bootstrap(pooled, n_x, rng)
        elif block_mode:
            sample = _circular_block_permute(source, length, rng, n_x)
        else:
            rng.shuffle(source)
            sample = source
        stat_p = statistic(sample[:n_x], sample[n_x:], gamma)
        if stat_p >= stat:
            count += 1
    p_value = (count + 1) / (n_permutations + 1)
    return stat, p_value, p_value < significance_level


def run_mmd_test(
    left: pl.DataFrame | np.ndarray,
    right: pl.DataFrame | np.ndarray,
    *,
    gamma: float | None = None,
    n_permutations: int = 50,
    significance_level: float = 0.05,
    unbiased: bool = False,
    linear: bool = False,
    scheme: str | PermutationScheme = PermutationScheme.IID,
    block_length: int | str = "auto",
    test_name: str | None = None,
) -> tuple[float, float, bool]:
    """Return (statistic, p_value, accept_breakpoint).

    Accept means distributions differ enough to treat the candidate as a breakpoint.
    ``scheme`` and ``block_length`` select the permutation null (default: i.i.d. rows).
    """
    if test_name is None:
        if linear:
            test_name = str(StatTest.MMD_LINEAR)
        elif unbiased:
            test_name = str(StatTest.MMD_UNBIASED)
        else:
            test_name = str(StatTest.MMD_NO_TS)
    x, y = _as_2d(left), _as_2d(right)
    if gamma is None:
        gamma = _median_gamma(x, y)
    if linear:
        statistic = _linear_mmd2
    elif unbiased:
        statistic = _unbiased_mmd2
    else:
        statistic = _biased_mmd2
    return _permutation_test(
        x,
        y,
        statistic,
        gamma=gamma,
        n_permutations=n_permutations,
        significance_level=significance_level,
        scheme=scheme,
        block_length=block_length,
        test_name=test_name,
    )


def run_energy_distance_test(
    left: pl.DataFrame | np.ndarray,
    right: pl.DataFrame | np.ndarray,
    *,
    n_permutations: int = 50,
    significance_level: float = 0.05,
    scheme: str | PermutationScheme = PermutationScheme.IID,
    block_length: int | str = "auto",
    test_name: str | None = None,
) -> tuple[float, float, bool]:
    """Energy-distance two-sample test with a permutation p-value."""
    x, y = _as_2d(left), _as_2d(right)
    return _permutation_test(
        x,
        y,
        _energy_distance,
        gamma=None,
        n_permutations=n_permutations,
        significance_level=significance_level,
        scheme=scheme,
        block_length=block_length,
        test_name=test_name or str(StatTest.ENERGY_DISTANCE),
    )


def run_hotelling_t2_test(
    left: pl.DataFrame | np.ndarray,
    right: pl.DataFrame | np.ndarray,
    *,
    significance_level: float = 0.05,
) -> tuple[float, float, bool]:
    """Two-sample Hotelling T² with an F-distribution p-value."""
    x, y = _maybe_pca_reduce(_as_2d(left), _as_2d(right))
    t2 = _hotelling_t2_stat(x, y)
    # Recompute on already-reduced arrays without a second PCA pass.
    n, m, p = len(x), len(y), x.shape[1]
    if n < 2 or m < 2:
        return 0.0, 1.0, False
    diff = x.mean(axis=0) - y.mean(axis=0)
    cov = _pooled_cov(x, y)
    try:
        inv = np.linalg.pinv(cov)
    except np.linalg.LinAlgError:
        return 0.0, 1.0, False
    t2 = float((n * m) / (n + m) * diff @ inv @ diff)
    p_value = _hotelling_t2_pvalue(max(t2, 0.0), n, m, p)
    return max(t2, 0.0), p_value, p_value < significance_level


def run_multivariate_cusum_test(
    left: pl.DataFrame | np.ndarray,
    right: pl.DataFrame | np.ndarray,
    *,
    n_permutations: int = 50,
    significance_level: float = 0.05,
    scheme: str | PermutationScheme = PermutationScheme.IID,
    block_length: int | str = "auto",
    test_name: str | None = None,
) -> tuple[float, float, bool]:
    """Multivariate CUSUM max-magnitude test with a permutation p-value."""
    x, y = _maybe_pca_reduce(_as_2d(left), _as_2d(right))
    return _permutation_test(
        x,
        y,
        _mcusum_stat,
        gamma=None,
        n_permutations=n_permutations,
        significance_level=significance_level,
        scheme=scheme,
        block_length=block_length,
        test_name=test_name or str(StatTest.MULTIVARIATE_CUSUM),
    )


def run_ks_pca_test(
    left: pl.DataFrame | np.ndarray,
    right: pl.DataFrame | np.ndarray,
    *,
    significance_level: float = 0.05,
    n_components: int | None = None,
) -> tuple[float, float, bool]:
    """KS test on leading PCA scores, with a Bonferroni p-value across components."""
    x, y = _as_2d(left), _as_2d(right)
    stat, p_value = _ks_pca_test_arrays(x, y, n_components=n_components)
    return stat, p_value, p_value < significance_level


def _configured_n_permutations(test: dict) -> int | None:
    """Raw ``test.n_permutations``. Missing, blank, or null means unset."""
    if "n_permutations" not in test:
        return None
    raw = test["n_permutations"]
    if raw is None or raw == "":
        return None
    return int(raw)


def _historical_n_permutations(choice: str) -> int:
    """Today's count: 100 for ``mmd_perm``, 50 for every other permutation test."""
    return 100 if choice == StatTest.MMD_PERM else 50


def _warn_explicit_permutation_floor(
    choice: str,
    significance_level: float,
    n_permutations: int,
) -> None:
    """Warn once when an explicit count cannot reject at ``significance_level``.

    Hotelling T² and KS-PCA ignore the count. Unset counts are raised before
    they reach this function, so they never warn.
    """
    if choice not in PERMUTATION_TESTS:
        return
    alpha = float(significance_level)
    if not math.isfinite(alpha) or alpha <= 0.0:
        return
    floor = 1.0 / (n_permutations + 1)
    if floor < alpha:
        return
    key = (str(choice), n_permutations, alpha)
    if key in _warned_permutation_floors:
        return
    _warned_permutation_floors.add(key)
    logger.warning(
        "Explicit n_permutations=%s for %s cannot reach significance_level=%s: "
        "the permutation p-value floor is 1/(%s+1)=%.6g.",
        n_permutations,
        choice,
        alpha,
        n_permutations,
        floor,
    )


def _resolve_n_permutations(
    choice: str,
    significance_level: float,
    configured: int | None,
) -> int:
    """Permutation count for one test.

    An explicit count is used as given. When that count leaves
    ``1 / (N + 1) >= alpha`` on a permutation test, a warning is logged once.
    ``None`` means the historical default, raised to
    ``max(default, ceil(2 / alpha) - 1)`` so ``1 / (N + 1) < alpha``.
    """
    default = _historical_n_permutations(choice)
    if configured is not None:
        _warn_explicit_permutation_floor(choice, significance_level, configured)
        return configured
    alpha = float(significance_level)
    if not math.isfinite(alpha) or alpha <= 0.0:
        return default
    needed = math.ceil(2.0 / alpha) - 1
    return max(default, needed)


def _bh_family_cap(depth: int, n_bkps: int) -> int:
    """Most candidates one ``find_and_test_bkpts`` call can test.

    A single-split search contributes one location per segment. Asking for
    more splits can fill the 40-candidate subsample on every segment. Depth
    ``d`` visits at most ``2**d - 1`` segments.
    """
    segments = (1 << max(int(depth), 1)) - 1
    per_segment = 1 if int(n_bkps) == 1 else 40
    return segments * per_segment


def _raise_unset_permutations_for_bh(
    test: dict,
    *,
    depth: int,
    n_bkps: int,
) -> None:
    """Make the rank-1 Benjamini–Hochberg line attainable when the count is unset.

    With ``M`` tested candidates the smallest threshold is ``alpha / M``.
    An unset count becomes ``max(default, ceil(M / alpha) - 1)`` so
    ``1 / (N + 1) <= alpha / M``. An explicit count is left alone. ``none``
    does not change the count.
    """
    if _multiple_testing_mode(test) != "bh":
        return
    if _configured_n_permutations(test) is not None:
        return
    choice = test.get("choice", StatTest.MMD_NO_TS)
    if isinstance(choice, (list, tuple)):
        choice = choice[0] if choice else StatTest.MMD_NO_TS
    raw_alpha = test.get("significance_level", 0.05)
    if isinstance(raw_alpha, (list, tuple)):
        raw_alpha = raw_alpha[0] if raw_alpha else 0.05
    alpha = 0.05 if raw_alpha is None else float(raw_alpha)
    base = _resolve_n_permutations(choice, alpha, None)
    family = _bh_family_cap(depth, n_bkps)
    if family <= 1 or not math.isfinite(alpha) or alpha <= 0.0:
        test["n_permutations"] = base
        return
    needed = math.ceil(family / float(alpha)) - 1
    test["n_permutations"] = max(base, needed)


def _blocks_short(pooled: np.ndarray, n_left: int, block_length: int | str) -> bool:
    """True when the block null has fewer than 8 blocks or clips the wanted length."""
    n = int(pooled.shape[0])
    auto = isinstance(block_length, str) and block_length.strip().lower() in {
        "",
        "auto",
    }
    if auto:
        got = _auto_block_length_wanted(pooled, n_left)
        return got.wanted > n // 4 or _pooled_block_count(n, got.length) < _MIN_BLOCKS
    return (
        _pooled_block_count(n, _resolve_block_length(pooled, block_length, n_left))
        < _MIN_BLOCKS
    )


def _cap_block_length(
    left: pl.DataFrame, right: pl.DataFrame, block_length: int | str
) -> int:
    """Block length capped at ``n // 8`` so 8 blocks fit once widening has stopped."""
    pooled = np.vstack([frames.to_numpy(left), frames.to_numpy(right)])
    length = _resolve_block_length(pooled, block_length, left.height)
    return max(1, min(length, pooled.shape[0] // _MIN_BLOCKS))


def _window_pair(
    series: pl.DataFrame, bkpt: int, lag: int, window: int, sample_size: int
) -> tuple[pl.DataFrame, pl.DataFrame] | None:
    """Left and right test samples, or ``None`` when either has under 5 rows."""
    left_end, right_start = bkpt - lag, bkpt + lag
    left_start = max(0, left_end - window)
    right_end = min(series.height, right_start + window)
    if left_end - left_start < 5 or right_end - right_start < 5:
        return None
    left = frames.slice_rows(series, left_start, left_end)
    right = frames.slice_rows(series, right_start, right_end)
    if sample_size < left.height:
        left = frames.slice_rows(left, left.height - sample_size, left.height)
    if sample_size < right.height:
        right = frames.slice_rows(right, 0, sample_size)
    return left, right


def _widen_windows(
    series: pl.DataFrame,
    bkpt: int,
    lag: int,
    window: int,
    sample_size: int,
    perm: dict,
    test_name: str,
) -> tuple[int, int]:
    """Grow ``window`` and ``sample_size`` symmetrically until 8 blocks fit.

    Growth stops at the nearer segment edge (``series`` is the segment). The
    final window is logged once per test and size.
    """
    room = min(bkpt - lag, series.height - bkpt - lag)
    start = window
    while True:
        pair = _window_pair(series, bkpt, lag, window, sample_size)
        if pair is None:
            return window, sample_size
        pooled = np.vstack([frames.to_numpy(f) for f in pair])
        if not _blocks_short(pooled, pair[0].height, perm["block_length"]):
            break
        grown = min(window + max(1, window // 4), room)
        if grown <= window:
            break
        sample_size += grown - window
        window = grown
    if window != start and (test_name, window) not in _warned_widened:
        _warned_widened.add((test_name, window))
        logger.info(
            "Block null for %s widened test window %s -> %s", test_name, start, window
        )
    return window, sample_size


def test_breakpoint(
    df: pl.DataFrame,
    bkpt: int,
    test_params: dict,
    *,
    mapped_df: pl.DataFrame | None = None,
    mapped_df_diff: pl.DataFrame | None = None,
    statistic_only: bool = False,
) -> tuple[float, float, bool]:
    """Test a candidate breakpoint using the configured statistical test.

    ``statistic_only`` runs no permutations and returns the statistic with
    p-value 1 (used by the ``selection_null: search`` replicates).

    ``mmd_ts`` uses ``mapped_df_diff`` (the first-difference map, in the same
    row coordinates as ``bkpt``) when it is provided. Every other choice, and
    ``mmd_ts`` without that frame, keeps testing the level series.
    """
    choice = test_params["choice"]
    lag = int(test_params.get("lag", {}).get("lag", 0) or 0)
    window = int(test_params.get("window", {}).get("window", 40) or 40)
    sample_size = int(
        test_params.get("sample_size", {}).get("num_samples", window) or window
    )
    sig = float(test_params.get("significance_level", 0.05) or 0.05)
    perm = _permutation_setting(test_params)
    n_perm = (
        0
        if statistic_only
        else _resolve_n_permutations(
            choice, sig, _configured_n_permutations(test_params)
        )
    )

    series = mapped_df if mapped_df is not None else df
    if choice == StatTest.MMD_TS and mapped_df_diff is not None:
        series = mapped_df_diff
    if (
        _normalise_scheme(perm["scheme"]) is PermutationScheme.BLOCK
        and perm["on_few_blocks"] == OnFewBlocks.WIDEN
    ):
        window, sample_size = _widen_windows(
            series, bkpt, lag, window, sample_size, perm, str(choice)
        )
    pair = _window_pair(series, bkpt, lag, window, sample_size)
    if pair is None:
        return 0.0, 1.0, False
    left, right = pair
    block_length = perm["block_length"]
    if (
        _normalise_scheme(perm["scheme"]) is PermutationScheme.BLOCK
        and perm["on_few_blocks"] == OnFewBlocks.WIDEN
    ):
        block_length = _cap_block_length(left, right, block_length)

    if choice in (StatTest.MMD_NO_TS, StatTest.MMD_TS, StatTest.MMD_PERM):
        return run_mmd_test(
            left,
            right,
            n_permutations=n_perm,
            significance_level=sig,
            scheme=perm["scheme"],
            block_length=block_length,
            test_name=str(choice),
        )
    if choice == StatTest.MMD_UNBIASED:
        return run_mmd_test(
            left,
            right,
            n_permutations=n_perm,
            significance_level=sig,
            unbiased=True,
            scheme=perm["scheme"],
            block_length=block_length,
            test_name=str(choice),
        )
    if choice == StatTest.MMD_LINEAR:
        return run_mmd_test(
            left,
            right,
            n_permutations=n_perm,
            significance_level=sig,
            linear=True,
            scheme=perm["scheme"],
            block_length=block_length,
            test_name=str(choice),
        )
    if choice == StatTest.ENERGY_DISTANCE:
        return run_energy_distance_test(
            left,
            right,
            n_permutations=n_perm,
            significance_level=sig,
            scheme=perm["scheme"],
            block_length=block_length,
            test_name=str(choice),
        )
    if choice == StatTest.HOTELLING_T2:
        return run_hotelling_t2_test(left, right, significance_level=sig)
    if choice == StatTest.MULTIVARIATE_CUSUM:
        return run_multivariate_cusum_test(
            left,
            right,
            n_permutations=n_perm,
            significance_level=sig,
            scheme=perm["scheme"],
            block_length=block_length,
            test_name=str(choice),
        )
    if choice == StatTest.KS_PCA:
        return run_ks_pca_test(left, right, significance_level=sig)
    raise ValueError(f"Unknown test choice {choice}")
