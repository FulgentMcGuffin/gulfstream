"""Robustness / persistence of breakpoints under hyperparameter perturbations."""

from __future__ import annotations

import logging
import math
import os

import polars as pl

from gulfstream.common import plotting, utils
from gulfstream.common.results import SegmentResults
from gulfstream.detection.stat_tests import (
    PERMUTATION_TESTS,
    _configured_n_permutations,
    _historical_n_permutations,
)
from gulfstream.metrics import evaluation as evaluation_tools
from gulfstream.pipelines import single_pass as single_run

logger = logging.getLogger(__name__)

# One log line per dropped (alpha, blocking tests and counts).
_logged_unattainable_significance: set[tuple[float, tuple[tuple[str, int], ...]]] = (
    set()
)


def _effective_n_permutations(choice: str, alpha: float, configured: int | None) -> int:
    """Permutation count the breakpoint test will use.

    Mirrors ``_resolve_n_permutations`` without its explicit-floor warning:
    an explicit count is kept, and an unset count is raised so
    ``1 / (N + 1) < alpha``.
    """
    if configured is not None:
        return int(configured)
    default = _historical_n_permutations(choice)
    if not math.isfinite(alpha) or alpha <= 0.0:
        return default
    return max(default, math.ceil(2.0 / alpha) - 1)


def _configured_choices(test: dict) -> list[str]:
    raw = test.get("choice", "mmd_no_ts")
    if isinstance(raw, str):
        return [raw]
    return [str(item) for item in raw]


def omit_unattainable_significance_levels(
    perturbations: dict,
    pipeline_params: dict,
) -> dict:
    """Drop significance levels a configured permutation test cannot reject at.

    ``N`` is the explicit ``test.n_permutations``, or the unset count raised
    so ``1 / (N + 1) < alpha``. A level is removed when ``1 / (N + 1) >= alpha``
    for any configured permutation test. Hotelling T² and KS-PCA keep every
    level. Each dropped level is logged once. The input mapping is not mutated.
    """
    if not perturbations or "significance_level" not in perturbations:
        return perturbations
    values = perturbations.get("significance_level") or []
    test = (pipeline_params.get("test") or {}) if pipeline_params else {}
    choices = _configured_choices(test)
    if not any(choice in PERMUTATION_TESTS for choice in choices):
        return perturbations

    configured = _configured_n_permutations(test)
    kept: list = []
    for val in values:
        alpha = float(val)
        blocked: list[tuple[str, int, float]] = []
        for choice in choices:
            if choice not in PERMUTATION_TESTS:
                continue
            n_perm = _effective_n_permutations(choice, alpha, configured)
            floor = 1.0 / (n_perm + 1)
            if not math.isfinite(alpha) or alpha <= 0.0 or floor >= alpha:
                blocked.append((str(choice), n_perm, floor))
        if not blocked:
            kept.append(val)
            continue
        key = (alpha, tuple(sorted((choice, n_perm) for choice, n_perm, _ in blocked)))
        if key not in _logged_unattainable_significance:
            _logged_unattainable_significance.add(key)
            detail = ", ".join(
                f"{choice} N={n_perm} floor={floor:.6g}"
                for choice, n_perm, floor in blocked
            )
            logger.warning(
                "Dropping robustness significance_level=%s; the permutation "
                "p-value floor is not below alpha (%s).",
                alpha,
                detail,
            )
    if len(kept) == len(list(values)):
        return perturbations
    updated = dict(perturbations)
    if kept:
        updated["significance_level"] = kept
    else:
        del updated["significance_level"]
    return updated


def _one_at_a_time_perturbations(
    base_params: dict, perturbations: dict
) -> list[tuple[str, dict]]:
    """Yield (label, params) for one-at-a-time perturbations around the baseline."""
    import copy as _copy

    slim = {
        "algo": _copy.deepcopy(base_params.get("algo", {})),
        "test": _copy.deepcopy(base_params.get("test", {})),
        "metrics": {
            "mode": "write",
            "plot": False,
            "dir": (base_params.get("metrics") or {}).get("dir", "."),
        },
        "log": {
            "dir": (base_params.get("log") or {}).get("dir", "."),
            "level": "WARNING",
        },
    }

    out = []
    for key, values in (perturbations or {}).items():
        for val in values:
            p = _copy.deepcopy(slim)
            if key == "depth":
                p["algo"]["depth"] = [int(val)]
            elif key == "significance_level":
                p["test"]["significance_level"] = [float(val)]
            elif key == "min_regime_length":
                p["algo"]["min_regime_length"] = [int(val)]
            elif key == "num_features":
                p["algo"]["num_features"] = [int(val)]
            else:
                logger.warning("Unknown robustness perturbation key %s; skipping.", key)
                continue
            out.append((f"{key}={val}", p))
    return out


def annotate_persistence(
    baseline: SegmentResults,
    scores: dict[int, float],
    *,
    threshold: float,
) -> SegmentResults:
    low = [b for b, s in scores.items() if s < threshold]
    return SegmentResults(
        bkpts=list(baseline.bkpts),
        invalid_bkpts=list(baseline.invalid_bkpts),
        stats=dict(baseline.stats),
        hierarchy=dict(baseline.hierarchy),
        labels=baseline.labels,
        params=baseline.params,
        persistence=dict(scores),
        low_confidence_bkpts=low,
        stability_score=baseline.stability_score,
        bkpt_ci=dict(baseline.bkpt_ci or {}),
        panel_support=dict(baseline.panel_support or {}),
    )


def _plot_persistence(
    scores: dict[int, float],
    *,
    threshold: float,
    img_dir: str | None,
    mode: str,
) -> None:
    if not scores:
        return
    bkpts = sorted(scores.keys())
    vals = [scores[b] for b in bkpts]
    plot = plotting.ggplot_threshold_bars(
        [str(b) for b in bkpts],
        vals,
        threshold=threshold,
        title="Breakpoint persistence under HP perturbations",
        ylab="Persistence",
        xlab="Breakpoint index",
        above_color="#2ca02c",
        below_color="#d62728",
    )
    path = None
    if img_dir:
        os.makedirs(img_dir, exist_ok=True)
        path = os.path.join(
            img_dir, utils.img_gallery_filename("persistence_summary").lstrip("/")
        )
        pl.DataFrame({"bkpt": bkpts, "persistence": vals}).write_csv(
            os.path.join(img_dir, "persistence_report.csv")
        )
    plotting.emit_ggplot(
        plot, path=path, mode=mode, width=8, height=4, log_label="persistence summary"
    )


def evaluate_robustness(
    df: pl.DataFrame,
    params: dict,
    baseline: SegmentResults,
) -> SegmentResults:
    """Perturb hyperparameters, score bkpt persistence, annotate baseline results."""
    cfg = params.get("robustness") or {}
    if not cfg.get("enabled", False):
        return baseline

    tolerance = int(cfg.get("match_tolerance", 5))
    threshold = float(cfg.get("low_persistence_threshold", 0.5))
    pipeline_params = params.get("_pipeline_params") or params
    perturbations = omit_unattainable_significance_levels(
        cfg.get("perturbations")
        or {
            "depth": [1, 2, 3],
            "significance_level": [0.01, 0.05, 0.1],
            "min_regime_length": [10, 20, 40],
        },
        pipeline_params,
    )
    runs = _one_at_a_time_perturbations(pipeline_params, perturbations)
    if not runs:
        return baseline

    recoveries = {b: 0 for b in baseline.bkpts}
    n_ok = 0
    for label, p in runs:
        try:
            res = single_run.run_single_segmentation(df, p)
            n_ok += 1
            rate_map = evaluation_tools._match(baseline.bkpts, res.bkpts)
            for b, (matched, dist) in rate_map.items():
                if matched is not None and dist <= tolerance:
                    recoveries[b] = recoveries.get(b, 0) + 1
            logger.info(
                "Robustness run %s → bkpts=%s recovery=%.2f",
                label,
                res.bkpts,
                evaluation_tools.recovery_rate(
                    baseline.bkpts, res.bkpts, tolerance=tolerance
                ),
            )
        except Exception:
            logger.exception("Robustness perturbation %s failed", label)

    denom = max(n_ok, 1)
    scores = {b: recoveries.get(b, 0) / denom for b in baseline.bkpts}
    annotated = annotate_persistence(baseline, scores, threshold=threshold)

    metrics = params.get("metrics", {})
    _plot_persistence(
        scores,
        threshold=threshold,
        img_dir=metrics.get("image_dir") or metrics.get("dir"),
        mode=metrics.get("mode", "write"),
    )
    logger.info(
        "Persistence scores=%s low_confidence=%s",
        scores,
        annotated.low_confidence_bkpts,
    )
    return annotated
