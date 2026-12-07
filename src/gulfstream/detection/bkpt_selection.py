"""Breakpoint-count selection: elbow method over segmentation cost curves.

Ported from ``represent/src/learn_number_of_regimes_bps.py``. Given a
sequence of candidate breakpoint sets for increasing breakpoint counts
(typically ``ruptures.Dynp`` solved for ``n_bkps = 1, 2, ..., k_max``), picks
the smallest count past which additional breakpoints stop meaningfully
reducing segmentation cost — an elbow / "knee" heuristic. This is additive
to (not a replacement for) the WBS / BOCPD threshold-based candidate search
in :mod:`gulfstream.detection.search`.
"""
from __future__ import annotations

import copy
import logging

import numpy as np
import polars as pl

from gulfstream.common import frames

logger = logging.getLogger(__name__)

DEFAULT_NU = 0.05
# Prefix columns of the step design are collinear, so LARS leaves roundoff
# coefficients on the path. An entry is a coefficient above this fraction of
# the largest magnitude on the path.
_LARS_ENTRY_SCALE = 1e-8


def segment_l2_cost(signal: np.ndarray, bkpts: list[int]) -> float:
    """Total within-segment L2 cost to the segment mean.

    Args:
        signal: Shape ``(n_samples,)`` or ``(n_samples, n_features)``.
        bkpts: Breakpoint indices delimiting segments. Leading ``0`` and/or
            trailing ``n_samples`` may or may not be present; both are
            handled.

    Returns:
        Sum over segments of ``sum((x - segment_mean) ** 2)``.
    """
    X = np.asarray(signal, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n = X.shape[0]
    edges = [0] + sorted(b for b in bkpts if 0 < b < n) + [n]
    cost = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = X[a:b]
        cost += float(np.sum((seg - seg.mean(axis=0, keepdims=True)) ** 2))
    return cost


def elbow_breakpoint_count(
    signal: np.ndarray,
    breakpoints_by_count: list[list[int]],
    nu: float = DEFAULT_NU,
) -> list[int]:
    """Pick the smallest breakpoint set past which cost stops meaningfully dropping.

    Args:
        signal: Shape ``(n_samples,)`` or ``(n_samples, n_features)``.
        breakpoints_by_count: Candidate breakpoint sets for increasing
            breakpoint counts, e.g. ``[algo.predict(n_bkps=k) for k in range(1, k_max + 1)]``.
            Must be non-empty and ordered by increasing breakpoint count.
        nu: Minimum required relative cost drop (``1 - cost[k] / cost[k - 1]``)
            to justify keeping the extra breakpoint. Larger ``nu`` favors
            fewer breakpoints.

    Returns:
        The selected breakpoint set from ``breakpoints_by_count``.

    Raises:
        ValueError: If ``breakpoints_by_count`` is empty.
    """
    if not breakpoints_by_count:
        raise ValueError("breakpoints_by_count must be non-empty.")
    costs = [segment_l2_cost(signal, bkpts) for bkpts in breakpoints_by_count]
    for k in range(1, len(costs)):
        prev = costs[k - 1]
        rho_k = costs[k] / prev if prev > 0 else 1.0
        if rho_k >= 1 - nu:
            return breakpoints_by_count[k - 1]
    return breakpoints_by_count[-1]


def lasso_breakpoint_candidates(signal: np.ndarray, k_max: int = 10) -> list[int]:
    """LASSO-path change-point candidates (Harchaoui & Levy-Leduc style).

    Fits a piecewise-constant LASSO (step-function design matrix) and reads
    off breakpoint candidates in the order their coefficients enter the
    regularization path — a cheap way to bound the search space before
    running exact/approximate segmentation.

    Args:
        signal: Shape ``(n_samples,)``. Univariate only — the LARS design
            matrix is ``O(n**2)``; project multivariate signals to a scalar
            score first (e.g. leading PCA component) before calling this.
        k_max: Maximum number of candidate breakpoints to return.

    Returns:
        Candidate breakpoint indices in the order their columns first enter
        the LARS path, length at most ``k_max``. Column ``n - 1`` is the
        all-ones level and is omitted.
    """
    from sklearn.linear_model import lars_path

    x = np.asarray(signal, dtype=float).ravel()
    n = x.shape[0]
    if n < 3 or k_max < 1:
        return []
    design = np.triu(np.ones((n, n)))
    _, _, coefs = lars_path(design, x, method="lasso")
    scale = float(np.max(np.abs(coefs)))
    if scale == 0.0:
        return []
    entered = np.abs(coefs) > _LARS_ENTRY_SCALE * scale
    present = entered.any(axis=1)
    present[n - 1] = False
    entered_at = np.flatnonzero(present)
    if entered_at.size == 0:
        return []
    first_step = np.argmax(entered, axis=1)
    order = entered_at[np.argsort(first_step[entered_at], kind="stable")]
    return [int(i) for i in order[: int(k_max)]]


def select_breakpoint_count(
    signal: np.ndarray,
    k_max: int = 10,
    nu: float = DEFAULT_NU,
    cost_model: str = "l2",
) -> list[int]:
    """Learn the number of breakpoints via exact segmentation + elbow selection.

    Solves exact segmentation (``ruptures.Dynp``) for every breakpoint count
    from 1 to ``k_max``, then applies :func:`elbow_breakpoint_count` to pick
    the count past which additional breaks stop paying for themselves.

    Args:
        signal: Shape ``(n_samples,)`` or ``(n_samples, n_features)``.
        k_max: Largest breakpoint count to consider.
        nu: Elbow sensitivity, forwarded to :func:`elbow_breakpoint_count`.
        cost_model: ``ruptures`` cost model name (``"l2"``, ``"rbf"``, ...).

    Returns:
        Selected breakpoint indices (ruptures convention: includes the
        trailing ``n_samples`` index).
    """
    import ruptures as rpt

    X = np.asarray(signal, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n = X.shape[0]
    k_max = max(1, min(int(k_max), n - 1))
    algo = rpt.Dynp(model=cost_model, jump=5).fit(X)
    breakpoints_by_count = [algo.predict(n_bkps=k) for k in range(1, k_max + 1)]
    return elbow_breakpoint_count(X, breakpoints_by_count, nu=nu)


def _leading_signal(df: pl.DataFrame) -> np.ndarray:
    """Project a (possibly multivariate) feature frame to its leading PCA component."""
    X = frames.to_numpy(df)
    if X.shape[1] <= 1:
        return X.ravel()
    from sklearn.decomposition import PCA

    return PCA(n_components=1, random_state=42).fit_transform(X).ravel()


def apply_bkpt_selection(df: pl.DataFrame, params: dict) -> dict:
    """Override ``algo.regimes`` via elbow/LASSO breakpoint-count learning.

    Opt-in via the ``bkpt_selection.enabled`` config section (see
    :class:`gulfstream.common.config.BkptSelectionConfig`); returns ``params``
    unchanged when disabled, so default Graph 1 / Graph 2 execution is
    unaffected. When enabled, projects ``df`` to its leading principal
    component, learns a breakpoint count, and writes the resulting regime
    count into ``algo.regimes`` — the knob the classical backend (kmeans,
    HMM, MS-VAR, etc.) reads directly. This does not currently affect the
    kernel_ruptures backend: its grid/case-param assembly does not thread a
    global breakpoint-count override through to
    :func:`gulfstream.detection.algorithm.find_and_test_bkpts` (a pre-existing
    gap in the grid plumbing, unrelated to this feature).

    Args:
        df: Feature frame Graph 1 / Graph 2 is about to run on.
        params: Coerced params dict (post ``coerce_params``).

    Returns:
        ``params`` with ``algo.regimes`` overridden and a
        ``bkpt_selection.suggested_regimes`` / ``suggested_breakpoints``
        note attached (a deep copy); the same object, unmodified, when the
        stage is disabled.
    """
    cfg = params.get("bkpt_selection") or {}
    if not cfg.get("enabled", False):
        return params

    method = str(cfg.get("method", "elbow")).lower()
    k_max = int(cfg.get("k_max", 10))
    nu = float(cfg.get("nu", DEFAULT_NU))

    signal = _leading_signal(df)
    n = signal.shape[0]
    if method == "lasso":
        candidates = lasso_breakpoint_candidates(signal, k_max=k_max)
        n_bkpts = len(candidates)
    else:
        selected = select_breakpoint_count(signal, k_max=k_max, nu=nu)
        n_bkpts = len([b for b in selected if 0 < b < n])

    n_regimes = max(1, n_bkpts + 1)
    out = copy.deepcopy(params)
    algo = out.setdefault("algo", {})
    algo["regimes"] = [n_regimes]
    out["bkpt_selection"] = {
        **cfg,
        "suggested_regimes": n_regimes,
        "suggested_breakpoints": n_bkpts,
    }
    logger.info(
        "bkpt_selection (%s): suggested %d breakpoints -> algo.regimes=[%d].",
        method,
        n_bkpts,
        n_regimes,
    )
    return out
