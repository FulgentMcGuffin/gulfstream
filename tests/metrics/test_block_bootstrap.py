"""Block bootstrap schemes for uncertainty bands."""

from datetime import date, datetime, timedelta
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

from gulfstream.common.config import UncertaintyConfig
from gulfstream.common.options import BootstrapScheme
from gulfstream.metrics.uncertainty import (
    _block_bootstrap,
    _bootstrap_row_indices,
    _bootstrap_scheme,
    _collect_bootstrap_samples,
    evaluate_uncertainty,
)
from gulfstream.pipelines.single_pass import run_single_segmentation

_CIRCULAR_SEED_0 = [
    25,
    26,
    27,
    28,
    29,
    0,
    1,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    9,
    10,
]


def _dated_ids(n: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": pl.date_range(
                date(2020, 1, 1),
                date(2020, 1, n),
                eager=True,
            ),
            "row_id": [float(i) for i in range(n)],
        }
    )


def test_default_scheme_is_within_regime() -> None:
    assert UncertaintyConfig().bootstrap_scheme is BootstrapScheme.WITHIN_REGIME
    assert _bootstrap_scheme(None) is BootstrapScheme.WITHIN_REGIME
    assert _bootstrap_scheme("") is BootstrapScheme.WITHIN_REGIME


def test_unknown_scheme_is_rejected() -> None:
    with pytest.raises(ValueError, match="bootstrap_scheme"):
        _bootstrap_scheme("iid")
    with pytest.raises(ValueError):
        UncertaintyConfig(bootstrap_scheme="iid")


def test_circular_indices_match_the_historical_wrap() -> None:
    idx = _bootstrap_row_indices(
        30,
        7,
        np.random.default_rng(0),
        scheme="circular",
        bkpts=[10, 22],
    )
    assert idx == _CIRCULAR_SEED_0


def test_within_regime_keeps_each_baseline_regime_in_place() -> None:
    n = 30
    bounds = [(0, 10), (10, 22), (22, n)]
    idx = _bootstrap_row_indices(
        n,
        6,
        np.random.default_rng(0),
        scheme="within_regime",
        bkpts=[22, 10, 10],
    )
    assert len(idx) == n
    for start, end in bounds:
        assert all(start <= i < end for i in idx[start:end])


def test_within_regime_frame_keeps_source_rows_and_dates() -> None:
    n = 12
    df = _dated_ids(n)
    boot = _block_bootstrap(
        df,
        20,
        np.random.default_rng(1),
        bkpts=[3],
    )
    ids = boot["c0"].to_list()
    assert boot.height == n
    assert boot["date"].to_list() == df["date"].to_list()
    assert all(i < 3 for i in ids[:3])
    assert all(i >= 3 for i in ids[3:])


def _clear_break_at_300() -> pl.DataFrame:
    """Seed-0 Gaussian series, both columns shifted by +3 from row 300."""
    n = 600
    rng = np.random.default_rng(0)
    f0 = rng.normal(size=n)
    f1 = rng.normal(size=n)
    f0[300:] += 3.0
    f1[300:] += 3.0
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": f0,
            "f1": f1,
        }
    )


def _clear_break_params() -> dict:
    """Depth-1 Hotelling pass. Uncertainty uses bootstrap replicates only."""
    return {
        "algo": {
            "dimred": ["raw"],
            "depth": [1],
            "search_method": ["dynp"],
            "feature_map_approx_method": ["raw"],
            "post_processing_method": ["nopost_processing"],
            "min_regime_length": [20],
            "ruptures_kernel_params": [{"kernel": "l2"}],
        },
        "test": {
            "choice": ["hotelling_t2"],
            "window": [{"method": "user_specified", "window": 20}],
            "significance_level": [0.05],
        },
        "metrics": {"mode": "off", "plot": False},
        "uncertainty": {
            "enabled": True,
            "sources": ["bootstrap"],
            "bootstrap_scheme": "within_regime",
            "n_bootstrap": 8,
            "bootstrap_block": 20,
            "level": 0.9,
            "random_state": 0,
        },
    }


def test_within_regime_clear_break_stays_inside_ten_rows() -> None:
    """A break at 300 stays within ±10 on every within-regime replicate.

    The 90% band from those replicates is at most 20 rows wide. Robustness
    samples are left out so the band is the bootstrap ensemble.
    """
    df = _clear_break_at_300()
    params = _clear_break_params()
    baseline = run_single_segmentation(df, params)
    assert baseline.bkpts == [300]

    seen: dict[str, object] = {}

    def _record(*args: object, **kwargs: object) -> list[list[int]]:
        seen["scheme"] = kwargs["scheme"]
        seen["bkpts"] = kwargs["bkpts"]
        samples = _collect_bootstrap_samples(*args, **kwargs)
        seen["samples"] = samples
        return samples

    with patch(
        "gulfstream.metrics.uncertainty._collect_bootstrap_samples",
        _record,
    ):
        banded = evaluate_uncertainty(df, params, baseline)

    samples = seen["samples"]
    assert seen["scheme"] is BootstrapScheme.WITHIN_REGIME
    assert seen["bkpts"] == [300]
    assert isinstance(samples, list)
    assert len(samples) == 8
    for replicate in samples:
        assert replicate == [300]
        assert abs(replicate[0] - 300) <= 10
    lo, hi = banded.bkpt_ci[300]
    assert hi - lo <= 20


def test_one_regime_matches_circular() -> None:
    kwargs = {"scheme": "within_regime", "bkpts": []}
    within = _bootstrap_row_indices(30, 7, np.random.default_rng(0), **kwargs)
    circular = _bootstrap_row_indices(
        30,
        7,
        np.random.default_rng(0),
        scheme="circular",
    )
    assert within == circular == _CIRCULAR_SEED_0
