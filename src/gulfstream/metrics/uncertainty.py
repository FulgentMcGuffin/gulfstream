"""Calibrated uncertainty bands on breakpoints from ensemble samples."""

from __future__ import annotations

import copy
import logging

import numpy as np
import polars as pl

from gulfstream.common import frames
from gulfstream.common.options import BootstrapScheme, ProfileVariance
from gulfstream.common.results import SegmentResults
from gulfstream.metrics import evaluation as evaluation_tools
from gulfstream.metrics import robustness as robustness_mod
from gulfstream.pipelines import single_pass as single_run

logger = logging.getLogger(__name__)

# Hansen (2000) likelihood-ratio inversion. The 90% and 95% points are the
# tabulated critical values; other levels are the line through those two.
_PROFILE_LEVEL_LO = 0.90
_PROFILE_LEVEL_HI = 0.95
_PROFILE_CRIT_90 = 5.94
_PROFILE_CRIT_95 = 7.35
_PROFILE_MARGIN = 10
# Robustness perturbations plus a Hansen profile band. Bootstrap stays opt-in:
# ``within_regime`` replicates contain the baseline break by construction.
_DEFAULT_SOURCES = ("robustness", "profile")


def _slim_params(params: dict) -> dict:
    out = copy.deepcopy(params)
    metrics = out.get("metrics") or {}
    out["metrics"] = {**metrics, "plot": False, "mode": metrics.get("mode", "write")}
    out["robustness"] = {"enabled": False}
    out["stability"] = {"enabled": False}
    out["streaming"] = {"enabled": False}
    out["panel"] = {"enabled": False}
    out["uncertainty"] = {"enabled": False}
    return out


def _bootstrap_scheme(value: object) -> BootstrapScheme:
    """Return a scheme. An omitted value is ``within_regime``."""
    if value is None or value == "":
        return BootstrapScheme.WITHIN_REGIME
    if isinstance(value, BootstrapScheme):
        return value
    try:
        return BootstrapScheme(str(value).strip().lower())
    except ValueError as exc:
        raise ValueError(
            "bootstrap_scheme must be 'circular' or 'within_regime', " f"got {value!r}"
        ) from exc


def _regime_bounds(n: int, bkpts: list[int] | None) -> list[tuple[int, int]]:
    """Half-open baseline regimes. Breaks outside ``(0, n)`` are ignored."""
    edges = [0]
    for raw in sorted(int(b) for b in (bkpts or [])):
        if 0 < raw < n and raw != edges[-1]:
            edges.append(raw)
    if edges[-1] != n:
        edges.append(n)
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def _circular_block_indices(
    n: int,
    block: int,
    rng: np.random.Generator,
) -> list[int]:
    """Circular block-bootstrap indices of length ``n``."""
    if n <= 0:
        return []
    block = max(2, min(int(block), n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx: list[int] = []
    for s in starts:
        for j in range(block):
            idx.append(int((int(s) + j) % n))
            if len(idx) >= n:
                return idx
    return idx[:n]


def _bootstrap_row_indices(
    n: int,
    block: int,
    rng: np.random.Generator,
    *,
    scheme: BootstrapScheme | str = BootstrapScheme.WITHIN_REGIME,
    bkpts: list[int] | None = None,
) -> list[int]:
    """Row indices for one bootstrap replicate.

    ``within_regime`` resamples each baseline regime on its own and
    concatenates them in order. ``circular`` resamples the whole series.
    """
    chosen = _bootstrap_scheme(scheme)
    if chosen is BootstrapScheme.CIRCULAR or n <= 0:
        return _circular_block_indices(n, block, rng)
    idx: list[int] = []
    for start, end in _regime_bounds(n, bkpts):
        local = _circular_block_indices(end - start, block, rng)
        idx.extend(start + i for i in local)
    return idx


def _block_bootstrap(
    df: pl.DataFrame,
    block: int,
    rng: np.random.Generator,
    *,
    scheme: BootstrapScheme | str = BootstrapScheme.WITHIN_REGIME,
    bkpts: list[int] | None = None,
) -> pl.DataFrame:
    """Block bootstrap that keeps the date column in place.

    ``within_regime`` (the default) resamples blocks only inside each
    baseline regime and leaves the regimes in order. ``circular`` is the
    whole-series wrap.
    """
    n = df.height
    idx = _bootstrap_row_indices(n, block, rng, scheme=scheme, bkpts=bkpts)
    feat = frames.to_numpy(df)
    return frames.with_same_dates(feat[idx], df)


def _collect_robustness_samples(
    df: pl.DataFrame,
    params: dict,
) -> list[list[int]]:
    pipeline_params = params.get("_pipeline_params") or params
    cfg = params.get("robustness") or {}
    perturbations = robustness_mod.omit_unattainable_significance_levels(
        cfg.get("perturbations")
        or {
            "depth": [1, 2],
            "significance_level": [0.01, 0.05],
            "min_regime_length": [10, 20],
        },
        pipeline_params,
    )
    runs = robustness_mod._one_at_a_time_perturbations(pipeline_params, perturbations)
    samples: list[list[int]] = []
    slim_base = _slim_params(pipeline_params)
    for label, p in runs:
        try:
            # merge slim flags onto perturbation params
            p = {
                **slim_base,
                **p,
                "algo": p.get("algo", slim_base["algo"]),
                "test": p.get("test", slim_base["test"]),
            }
            p["metrics"] = slim_base["metrics"]
            p["robustness"] = {"enabled": False}
            p["stability"] = {"enabled": False}
            p["uncertainty"] = {"enabled": False}
            res = single_run.run_single_segmentation(df, p)
            samples.append(list(res.bkpts))
            logger.info("Uncertainty robustness sample %s → %s", label, res.bkpts)
        except Exception:
            logger.exception("Uncertainty robustness sample %s failed", label)
    return samples


def _collect_bootstrap_samples(
    df: pl.DataFrame,
    params: dict,
    *,
    n_bootstrap: int,
    bootstrap_block: int,
    seed: int = 42,
    scheme: BootstrapScheme | str = BootstrapScheme.WITHIN_REGIME,
    bkpts: list[int] | None = None,
) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    slim = _slim_params(params)
    chosen = _bootstrap_scheme(scheme)
    samples: list[list[int]] = []
    for i in range(max(0, int(n_bootstrap))):
        try:
            boot = _block_bootstrap(
                df,
                bootstrap_block,
                rng,
                scheme=chosen,
                bkpts=bkpts,
            )
            res = single_run.run_single_segmentation(boot, slim)
            samples.append(list(res.bkpts))
            logger.info("Uncertainty bootstrap %s → %s", i, res.bkpts)
        except Exception:
            logger.exception("Uncertainty bootstrap %s failed", i)
    return samples


def _profile_critical_value(level: float) -> float:
    """Hansen critical value at ``level``, interpolated between 0.90 and 0.95."""
    span = _PROFILE_LEVEL_HI - _PROFILE_LEVEL_LO
    weight = (float(level) - _PROFILE_LEVEL_LO) / span
    return _PROFILE_CRIT_90 + weight * (_PROFILE_CRIT_95 - _PROFILE_CRIT_90)


def _two_segment_sse(y: np.ndarray) -> np.ndarray:
    """Two-mean ℓ2 cost for every split ``k`` in ``1 .. n - 1``.

    Entry ``k - 1`` is the cost of ``y[:k]`` and ``y[k:]``.
    """
    series = np.asarray(y, dtype=float).reshape(-1)
    n = int(series.size)
    if n < 2:
        return np.empty(0, dtype=float)
    cumulative = np.cumsum(series)
    cumulative_sq = np.cumsum(series * series)
    k = np.arange(1, n)
    left_sum = cumulative[k - 1]
    left_sse = cumulative_sq[k - 1] - (left_sum * left_sum) / k
    right_n = n - k
    right_sum = cumulative[-1] - left_sum
    right_sse = (cumulative_sq[-1] - cumulative_sq[k - 1]) - (
        right_sum * right_sum
    ) / right_n
    return np.maximum(left_sse + right_sse, 0.0)


def _break_neighbourhoods(n: int, bkpts: list[int]) -> list[tuple[int, int, int]]:
    """``(left_edge, break, right_edge)`` for each baseline break inside ``(0, n)``."""
    edges = [0]
    for raw in sorted(int(b) for b in bkpts):
        if 0 < raw < n and raw != edges[-1]:
            edges.append(raw)
    if edges[-1] != n:
        edges.append(n)
    return [(edges[i - 1], edges[i], edges[i + 1]) for i in range(1, len(edges) - 1)]


def _mapped_search_matrix(df: pl.DataFrame, params: dict) -> np.ndarray:
    """Rows of the frame the ruptures search minimises.

    That frame is the column-wise concatenation of the feature maps on the
    first dimensionality-reduction embedding. An embedding whose length is
    not the original series (DMD windows) is not aligned with baseline
    breaks, so the original feature columns are used instead. With no
    ``algo.dimred`` entry the original columns are the search frame.
    """
    from gulfstream.detection.algorithm import _search_and_test_frames
    from gulfstream.dimred import dispatcher as dimension_reduction
    from gulfstream.features import kernel_map as kernel_feature_mapping

    algo = params.get("algo") or {}
    reduced = df
    if algo.get("dimred"):
        reduced = next(dimension_reduction.dimred_generator(df, params)).df
    search = reduced
    if algo.get("feature_map_approx_method"):
        try:
            mapped = next(kernel_feature_mapping.feature_map_generator(reduced, params))
        except StopIteration:
            mapped = None
        if mapped is not None and mapped.dfs:
            search, _tested = _search_and_test_frames(list(mapped.dfs), reduced)
    if search.height != df.height:
        logger.info(
            "Profile search frame has length %s; using the %s-row feature frame.",
            search.height,
            df.height,
        )
        search = df
    return frames.to_numpy(search)


def _lrv_factor(projected: np.ndarray, split: int) -> float:
    """``(1 + rho) / (1 - rho)`` for the lag-1 autocorrelation of split residuals.

    Residuals are taken around the two segment means at ``split``;
    ``rho`` is clipped to ``[0, 0.98]``.
    """
    resid = projected.astype(float).copy()
    resid[:split] -= resid[:split].mean()
    resid[split:] -= resid[split:].mean()
    denom = float(resid @ resid)
    rho = float(resid[1:] @ resid[:-1]) / denom if denom > 0.0 else 0.0
    rho = min(max(rho, 0.0), 0.98)
    return (1.0 + rho) / (1.0 - rho)


def _profile_band_on_segment(
    segment: np.ndarray,
    origin: int,
    break_at: int,
    *,
    level: float,
    margin: int = _PROFILE_MARGIN,
    variance: ProfileVariance | str = ProfileVariance.LONG_RUN,
    info: dict | None = None,
) -> tuple[int, int] | None:
    """Smallest and largest split whose likelihood ratio stays within ``level``.

    ``segment`` is the search frame on ``[origin, origin + n)``. The split
    direction is the unit difference of the means on either side of
    ``break_at``. ``SSE`` is the two-segment ℓ2 cost of the projected series,
    ``sigma2 = min SSE / (n - 2)``, and ``LR = (SSE - min SSE) / sigma2``.
    Splits run over local indices ``[margin, n - margin]``. With
    ``variance="long_run"`` ``sigma2`` is multiplied by ``_lrv_factor`` at the
    best split; that factor is stored in ``info["profile_lrv_factor"]``
    (``1.0`` for ``iid``).
    """
    values = np.asarray(segment, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    n = int(values.shape[0])
    local_break = int(break_at) - int(origin)
    if n < 2 or values.shape[1] == 0 or not 0 < local_break < n:
        return None
    delta = values[local_break:].mean(axis=0) - values[:local_break].mean(axis=0)
    norm = float(np.linalg.norm(delta))
    k_lo = int(margin)
    k_hi = n - int(margin)
    if k_lo > k_hi or k_lo < 1 or k_hi > n - 1:
        return None
    if not np.isfinite(norm) or norm == 0.0:
        return origin + k_lo, origin + k_hi
    projected = values @ (delta / norm)
    costs = _two_segment_sse(projected)
    window = costs[k_lo - 1 : k_hi]
    if window.size == 0 or not np.isfinite(window).all():
        return None
    min_sse = float(np.min(window))
    sigma2 = min_sse / (n - 2)
    factor = 1.0
    if ProfileVariance(variance) is ProfileVariance.LONG_RUN:
        factor = _lrv_factor(projected, k_lo + int(np.argmin(window)))
        sigma2 *= factor
    if info is not None:
        info["profile_lrv_factor"] = factor
    if not np.isfinite(sigma2) or sigma2 <= 0.0:
        keep = np.flatnonzero(np.isclose(window, min_sse))
    else:
        likelihood_ratio = (window - min_sse) / sigma2
        keep = np.flatnonzero(likelihood_ratio <= _profile_critical_value(level))
    if keep.size == 0:
        return None
    return origin + k_lo + int(keep[0]), origin + k_lo + int(keep[-1])


def _profile_bands(
    df: pl.DataFrame,
    params: dict,
    bkpts: list[int],
    *,
    level: float,
    variance: ProfileVariance | str = ProfileVariance.LONG_RUN,
    factors: dict[int, float] | None = None,
) -> dict[int, tuple[int, int]]:
    """Hansen profile band for each baseline break. The band need not contain it.

    ``factors``, when given, receives ``profile_lrv_factor`` per break.
    """
    if not bkpts or df.height == 0:
        return {}
    matrix = _mapped_search_matrix(df, params)
    n = int(matrix.shape[0])
    bands: dict[int, tuple[int, int]] = {}
    for left, break_at, right in _break_neighbourhoods(n, bkpts):
        info: dict = {}
        band = _profile_band_on_segment(
            matrix[left:right],
            left,
            break_at,
            level=level,
            variance=variance,
            info=info,
        )
        if band is not None:
            bands[break_at] = band
            if factors is not None and "profile_lrv_factor" in info:
                factors[break_at] = info["profile_lrv_factor"]
    return bands


def _bands_from_samples(
    baseline_bkpts: list[int],
    samples: list[list[int]],
    *,
    level: float,
    tolerance: int,
    length: int,
) -> dict[int, tuple[int, int]]:
    if not baseline_bkpts:
        return {}
    alpha = (1.0 - float(level)) / 2.0
    ci: dict[int, tuple[int, int]] = {}
    for b in baseline_bkpts:
        locs: list[int] = []
        for alt in samples:
            if not alt:
                continue
            mapping = evaluation_tools.match_breakpoints([b], alt)
            matched, dist = mapping.get(b, (None, float("inf")))
            if matched is not None and dist <= tolerance:
                locs.append(int(matched))
            else:
                # nearest alt break as soft evidence
                nearest = min(alt, key=lambda x: abs(int(x) - b))
                if abs(int(nearest) - b) <= 2 * tolerance:
                    locs.append(int(nearest))
        if not locs:
            ci[b] = (max(1, b - tolerance), min(length - 2, b + tolerance))
        else:
            lo = int(np.quantile(locs, alpha))
            hi = int(np.quantile(locs, 1.0 - alpha))
            lo = max(0, min(lo, b))
            hi = min(length - 1, max(hi, b))
            ci[b] = (lo, hi)
    return ci


def evaluate_uncertainty(
    df: pl.DataFrame,
    params: dict,
    baseline: SegmentResults,
) -> SegmentResults:
    """Attach calibrated ``bkpt_ci`` bands.

    ``robustness`` and ``bootstrap`` are percentile bands of ensemble
    breakpoints. ``profile`` is a Hansen likelihood-ratio band on the
    mapped search frame and is not expanded to contain the baseline break.
    When both are present, the profile interval is the reported band.
    A baseline break that falls outside its own profile band is appended to
    ``low_confidence_bkpts``. The default sources are robustness and profile.
    """
    cfg = params.get("uncertainty") or {}
    if not cfg.get("enabled", False):
        return baseline

    level = float(cfg.get("level", 0.9))
    tolerance = int(cfg.get("match_tolerance", 5))
    sources = [str(s).lower() for s in (cfg.get("sources") or _DEFAULT_SOURCES)]
    samples: list[list[int]] = []
    profile_ci: dict[int, tuple[int, int]] = {}

    variance = ProfileVariance(
        str(cfg.get("profile_variance") or ProfileVariance.LONG_RUN).lower()
    )
    lrv_factors: dict[int, float] = {}
    if "profile" in sources:
        profile_ci = _profile_bands(
            df,
            params,
            list(baseline.bkpts),
            level=level,
            variance=variance,
            factors=lrv_factors,
        )
    if "robustness" in sources:
        samples.extend(_collect_robustness_samples(df, params))
    scheme = _bootstrap_scheme(
        cfg.get("bootstrap_scheme", BootstrapScheme.WITHIN_REGIME)
    )
    if "bootstrap" in sources:
        samples.extend(
            _collect_bootstrap_samples(
                df,
                params,
                n_bootstrap=int(cfg.get("n_bootstrap", 8)),
                bootstrap_block=int(cfg.get("bootstrap_block", 20)),
                seed=int(cfg.get("random_state", 42)),
                scheme=scheme,
                bkpts=list(baseline.bkpts),
            )
        )

    ci: dict[int, tuple[int, int]] = {}
    if samples:
        ci = _bands_from_samples(
            list(baseline.bkpts),
            samples,
            level=level,
            tolerance=tolerance,
            length=df.height,
        )
    if profile_ci:
        ci.update(profile_ci)
    if not ci:
        logger.warning("Uncertainty enabled but no ensemble samples collected.")
        return baseline

    # Low confidence: wide bands, or a profile band that misses its own break.
    width_thresh = max(tolerance * 3, int(0.02 * df.height))
    low = [b for b, (lo, hi) in ci.items() if (hi - lo) > width_thresh]
    missed = [b for b, (lo, hi) in profile_ci.items() if b < lo or b > hi]
    low = sorted(set(list(baseline.low_confidence_bkpts or []) + low + missed))

    logger.info("Uncertainty bands (level=%.2f): %s", level, ci)
    return SegmentResults(
        bkpts=list(baseline.bkpts),
        invalid_bkpts=list(baseline.invalid_bkpts),
        stats={
            **dict(baseline.stats or {}),
            "_uncertainty": {
                "level": level,
                "n_samples": len(samples),
                "sources": sources,
                "bootstrap_scheme": str(scheme),
                **(
                    {
                        "profile_crit": _profile_critical_value(level),
                        "profile_variance": str(variance),
                        "profile_lrv_factor": dict(lrv_factors),
                    }
                    if "profile" in sources
                    else {}
                ),
            },
        },
        hierarchy=dict(baseline.hierarchy or {}),
        labels=baseline.labels,
        params=baseline.params,
        persistence=dict(baseline.persistence or {}),
        low_confidence_bkpts=low,
        stability_score=baseline.stability_score,
        bkpt_ci=ci,
        panel_support=dict(baseline.panel_support or {}),
    )
