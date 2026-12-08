"""Hansen profile bands do not contain a baseline break by construction."""

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

from gulfstream.common.config import UncertaintyConfig, load_config
from gulfstream.common.results import SegmentResults
from gulfstream.metrics.uncertainty import (
    _DEFAULT_SOURCES,
    _two_segment_sse,
    evaluate_uncertainty,
)

_ROOT = Path(__file__).resolve().parents[2]
_BANDS = _ROOT / "config" / "graph1" / "graph1_uncertainty_bands.yaml"


def _frame(values: np.ndarray) -> pl.DataFrame:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    n = int(matrix.shape[0])
    columns: dict[str, list] = {
        "date": [date(2000, 1, 1) + timedelta(days=i) for i in range(n)],
    }
    for j in range(matrix.shape[1]):
        columns[f"f{j}"] = matrix[:, j].tolist()
    return pl.DataFrame(columns)


def _profile_params() -> dict:
    return {
        "uncertainty": {"enabled": True, "sources": ["profile"], "level": 0.9},
        "algo": {},
    }


def _detected_break(series: np.ndarray) -> int:
    """One-break l2 estimate on the same interior the profile scans."""
    costs = _two_segment_sse(series)
    n = int(np.asarray(series).shape[0])
    window = costs[9 : n - 10]
    return 10 + int(np.argmin(window))


def test_default_sources_are_robustness_and_profile() -> None:
    assert list(UncertaintyConfig().sources) == ["robustness", "profile"]
    assert _DEFAULT_SOURCES == ("robustness", "profile")
    loaded = load_config(_BANDS, img_dir="outputs/img", log_dir="outputs/log")
    assert loaded.uncertainty.sources == ["robustness", "profile"]


def test_omitted_sources_call_profile_and_skip_bootstrap() -> None:
    seen: list[str] = []
    df = _frame(np.zeros((30, 1)))
    baseline = SegmentResults(bkpts=[15])

    def _profile(*_args, **_kwargs):
        seen.append("profile")
        return {15: (12, 18)}

    def _robustness(*_args, **_kwargs):
        seen.append("robustness")
        return []

    def _bootstrap(*_args, **_kwargs):
        seen.append("bootstrap")
        return []

    with (
        patch("gulfstream.metrics.uncertainty._profile_bands", _profile),
        patch(
            "gulfstream.metrics.uncertainty._collect_robustness_samples", _robustness
        ),
        patch("gulfstream.metrics.uncertainty._collect_bootstrap_samples", _bootstrap),
    ):
        out = evaluate_uncertainty(df, {"uncertainty": {"enabled": True}}, baseline)

    assert seen == ["profile", "robustness"]
    assert out.bkpt_ci[15] == (12, 18)
    assert 15 not in out.low_confidence_bkpts


def test_misplaced_break_profile_covers_the_shift_and_is_low_confidence() -> None:
    rng = np.random.default_rng(5)
    values = rng.normal(0, 1, (600, 4))
    values[300:] += 0.5
    out = evaluate_uncertainty(
        _frame(values),
        _profile_params(),
        SegmentResults(bkpts=[380]),
    )
    lo, hi = out.bkpt_ci[380]
    assert lo <= 300 <= hi
    assert 380 in out.low_confidence_bkpts


def test_unit_shift_profile_band_contains_the_break_and_is_narrow() -> None:
    rng = np.random.default_rng(5)
    values = rng.normal(0, 1, (600, 4))
    values[300:] += 1.0
    out = evaluate_uncertainty(
        _frame(values),
        _profile_params(),
        SegmentResults(bkpts=[300]),
    )
    lo, hi = out.bkpt_ci[300]
    assert lo <= 300 <= hi
    assert hi - lo <= 30
    assert 300 not in out.low_confidence_bkpts


@pytest.mark.slow
def test_profile_band_covers_the_true_break_on_most_seeds() -> None:
    hits = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        series = rng.normal(0, 1, 600)
        series[300:] += 1.0
        detected = _detected_break(series)
        out = evaluate_uncertainty(
            _frame(series),
            _profile_params(),
            SegmentResults(bkpts=[detected]),
        )
        lo, hi = out.bkpt_ci[detected]
        hits += int(lo <= 300 <= hi)
    assert hits >= 80


def test_iid_profile_band_matches_plain_residual_variance_reference() -> None:
    """``iid`` is the pre-``long_run`` band: ``sigma2 = min SSE / (n - 2)``."""
    from gulfstream.metrics.uncertainty import (
        _PROFILE_MARGIN,
        _profile_band_on_segment,
        _profile_critical_value,
    )

    rng = np.random.default_rng(0)
    y = rng.standard_normal(300)
    y[150:] += 1.0
    costs = _two_segment_sse(y)
    lo, hi = _PROFILE_MARGIN, y.size - _PROFILE_MARGIN
    window = costs[lo - 1 : hi]
    lr = (window - window.min()) / (window.min() / (y.size - 2))
    keep = np.flatnonzero(lr <= _profile_critical_value(0.9))
    expected = (lo + int(keep[0]), lo + int(keep[-1]))
    info: dict = {}
    got = _profile_band_on_segment(y, 0, 150, level=0.9, variance="iid", info=info)
    assert got == expected
    assert info["profile_lrv_factor"] == 1.0


def test_long_run_band_widens_under_ar1_noise() -> None:
    """AR(1) rho 0.8: ``long_run`` band >= 3x the ``iid`` band, factor in [5, 15]."""
    from gulfstream.metrics.uncertainty import _profile_band_on_segment

    rng = np.random.default_rng(0)
    eps = rng.standard_normal(600)
    y = np.empty(600)
    y[0] = eps[0]
    for t in range(1, 600):
        y[t] = 0.8 * y[t - 1] + eps[t]
    y[300:] += 1.0
    info: dict = {}
    iid = _profile_band_on_segment(y, 0, 300, level=0.9, variance="iid")
    lr = _profile_band_on_segment(y, 0, 300, level=0.9, variance="long_run", info=info)
    assert iid is not None and lr is not None
    assert lr[1] - lr[0] >= 3 * (iid[1] - iid[0])
    assert 5 <= info["profile_lrv_factor"] <= 15


def _ar1_band_coverage(
    rho: float, shift: float, seeds: int = 300
) -> tuple[float, float]:
    """Coverage of row 300 and median width of the 90 % band at the best split."""
    from gulfstream.metrics.uncertainty import _profile_band_on_segment

    hits, widths = 0, []
    for seed in range(seeds):
        eps = np.random.default_rng(seed).standard_normal(600)
        y = np.empty(600)
        y[0] = eps[0] / np.sqrt(1.0 - rho**2)
        for t in range(1, 600):
            y[t] = rho * y[t - 1] + eps[t]
        y[300:] += shift
        best = int(np.argmin(_two_segment_sse(y))) + 1
        band = _profile_band_on_segment(y, 0, best, level=0.9, variance="long_run")
        assert band is not None
        hits += int(band[0] <= 300 <= band[1])
        widths.append(band[1] - band[0])
    return hits / seeds, float(np.median(widths))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("rho", "shift", "min_cov", "max_width"),
    [
        (0.0, 1.0, 0.88, 16),
        (0.5, 1.0, 0.85, None),
        (0.8, 1.0, 0.80, None),
        (0.0, 0.5, 0.0, None),
        (0.5, 0.5, 0.0, None),
        (0.8, 0.5, 0.0, None),
    ],
)
def test_long_run_band_coverage_ar1(rho, shift, min_cov, max_width) -> None:
    """``long_run`` 90 % band coverage of the true date (manual §14.4 setup)."""
    cov, width = _ar1_band_coverage(rho, shift)
    print(f"rho={rho} shift={shift} coverage={cov:.3f} median_width={width}")
    assert cov >= min_cov
    if max_width is not None:
        assert width <= max_width
